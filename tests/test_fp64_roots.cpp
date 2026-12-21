#include <ulpgrad/fp64/detail/fp64_bits.h>
#include <ulpgrad/fp64/roots.h>
#include <ulpgrad/fp64/rsqrt.h>
#include <ulpgrad/fp64/tables64.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "measurement64.h"

namespace {

using ulpgrad::fp64::detail::bit_pattern_to_double;
using ulpgrad::fp64::detail::double_to_bit_pattern;
using ulpgrad::fp64::detail::ulp_distance64;
using ulpgrad_measure64::bucket_of;
using ulpgrad_measure64::is_nan_bits;

constexpr int kBucketCount = ulpgrad::fp64::sqrt_error_bounds_count;
static_assert(ulpgrad::fp64::rsqrt_error_bounds_count == kBucketCount &&
                  ulpgrad::fp64::cbrt_error_bounds_count == kBucketCount,
              "the root functions must be bucketed the same way");

struct Point {
    std::uint64_t input;
    std::uint64_t expected;
};

struct Stats {
    std::uint64_t max_ulp = 0;
    std::uint64_t worst_input = 0;
    long long measured = 0;
    long long exact = 0;
    long long nan_inputs = 0;
    long long nan_outputs = 0;
    long long nan_mismatches = 0;
    std::uint64_t bucket_max[kBucketCount] = {};
    long long bucket_points[kBucketCount] = {};
};

std::vector<Point> read_golden(const std::string& path, std::string* error) {
    ulpgrad_reference::File64 file;
    std::vector<Point> points;
    if (!ulpgrad_reference::read64(path, &file, error)) {
        return points;
    }
    if (file.arity != 1 || file.outputs != 1) {
        *error = path + " declares arity " + std::to_string(file.arity) + " and " +
                 std::to_string(file.outputs) + " outputs, this suite compares one of each";
        return points;
    }
    points.reserve(file.rows());
    for (std::size_t row = 0; row < file.rows(); ++row) {
        points.push_back(Point{file.input(row, 0), file.output(row, 0)});
    }
    return points;
}

Stats measure(const std::vector<Point>& points, double (*function)(double)) {
    Stats stats;
    for (const Point& point : points) {
        const double x = bit_pattern_to_double(point.input);
        const double got = function(x);
        const std::uint64_t got_bits = double_to_bit_pattern(got);
        if (is_nan_bits(point.input) || is_nan_bits(point.expected)) {
            if (is_nan_bits(point.input)) {
                ++stats.nan_inputs;
            } else {
                ++stats.nan_outputs;
            }
            if (got_bits != point.expected) {
                ++stats.nan_mismatches;
            }
            continue;
        }
        const std::uint64_t distance =
            ulp_distance64(got, bit_pattern_to_double(point.expected));
        ++stats.measured;
        if (distance == 0ull) {
            ++stats.exact;
        }
        if (distance > stats.max_ulp) {
            stats.max_ulp = distance;
            stats.worst_input = point.input;
        }
        const int bucket = bucket_of(point.input & 0x7FFFFFFFFFFFFFFFull);
        ++stats.bucket_points[bucket];
        if (distance > stats.bucket_max[bucket]) {
            stats.bucket_max[bucket] = distance;
        }
    }
    return stats;
}

void check_golden(const char* name, double (*function)(double),
                  const ulpgrad::fp64::ErrorBound* bounds, int declared_max_ulp,
                  long long expected_points, long long expected_nan_inputs,
                  long long expected_nan_outputs) {
    std::string error;
    const std::vector<Point> points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference64/" + name + ".csv", &error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_FALSE(points.empty());

    const Stats stats = measure(points, function);
    SCOPED_TRACE(std::string(name) + ", golden points " + std::to_string(points.size()));
    EXPECT_EQ(points.size(), static_cast<std::size_t>(expected_points));
    EXPECT_EQ(stats.nan_inputs, expected_nan_inputs);
    EXPECT_EQ(stats.nan_outputs, expected_nan_outputs);
    EXPECT_EQ(stats.nan_mismatches, 0);
    EXPECT_EQ(stats.measured + stats.nan_inputs + stats.nan_outputs,
              static_cast<long long>(points.size()));
    EXPECT_LE(stats.max_ulp, static_cast<std::uint64_t>(declared_max_ulp))
        << "worst input 0x" << std::hex << stats.worst_input << std::dec << ", measured "
        << stats.max_ulp << " ULP against a declared " << declared_max_ulp;
    EXPECT_GT(stats.measured, 5000);
    for (int bucket = 0; bucket < kBucketCount; ++bucket) {
        EXPECT_EQ(stats.bucket_points[bucket], bounds[bucket].points)
            << name << " bucket " << bounds[bucket].range;
        EXPECT_GT(bounds[bucket].points, 0) << name << " bucket " << bounds[bucket].range;
        EXPECT_LE(stats.bucket_max[bucket], static_cast<std::uint64_t>(bounds[bucket].max_ulp))
            << name << " bucket " << bounds[bucket].range;
    }
}

constexpr std::uint64_t kPosZero = 0x0000000000000000ull;
constexpr std::uint64_t kNegZero = 0x8000000000000000ull;
constexpr std::uint64_t kPosInf = 0x7FF0000000000000ull;
constexpr std::uint64_t kNegInf = 0xFFF0000000000000ull;
constexpr std::uint64_t kQuietNan = 0x7FF8000000000000ull;
constexpr std::uint64_t kMinSubnormal = 0x0000000000000001ull;
constexpr std::uint64_t kMaxFinite = 0x7FEFFFFFFFFFFFFFull;

double from_bits(std::uint64_t bits) { return bit_pattern_to_double(bits); }

std::uint64_t bits_of(double value) { return double_to_bit_pattern(value); }

void expect_bits(double actual, std::uint64_t expected) {
    EXPECT_EQ(bits_of(actual), expected)
        << "got 0x" << std::hex << bits_of(actual) << ", expected 0x" << expected << std::dec;
}

std::uint64_t next_random(std::uint64_t* state) {
    *state = *state * 6364136223846793005ull + 1442695040888963407ull;
    return *state;
}

}  // namespace

TEST(Fp64Sqrt, GoldenReferenceWithinDeclaredBoundAndBuckets) {
    check_golden("sqrt", &ulpgrad::fp64::sqrt, ulpgrad::fp64::sqrt_error_bounds,
                 ulpgrad::fp64::sqrt_max_ulp, 11164, 17, 821);
    EXPECT_EQ(ulpgrad::fp64::sqrt_max_ulp, 0);
}

TEST(Fp64Rsqrt, GoldenReferenceWithinDeclaredBoundAndBuckets) {
    check_golden("rsqrt", &ulpgrad::fp64::rsqrt, ulpgrad::fp64::rsqrt_error_bounds,
                 ulpgrad::fp64::rsqrt_max_ulp, 11164, 17, 821);
    EXPECT_EQ(ulpgrad::fp64::rsqrt_max_ulp, 1);
}

TEST(Fp64Cbrt, GoldenReferenceWithinDeclaredBoundAndBuckets) {
    check_golden("cbrt", &ulpgrad::fp64::cbrt, ulpgrad::fp64::cbrt_error_bounds,
                 ulpgrad::fp64::cbrt_max_ulp, 10664, 17, 0);
    EXPECT_EQ(ulpgrad::fp64::cbrt_max_ulp, 1);
}

TEST(Fp64Sqrt, SpecialValuesPayloadsAndSubnormals) {
    expect_bits(ulpgrad::fp64::sqrt(from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::fp64::sqrt(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::sqrt(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::fp64::sqrt(from_bits(kNegInf)), kQuietNan);
    expect_bits(ulpgrad::fp64::sqrt(-1.0), kQuietNan);
    expect_bits(ulpgrad::fp64::sqrt(from_bits(0x7FF8000000000001ull)), 0x7FF8000000000001ull);
    expect_bits(ulpgrad::fp64::sqrt(from_bits(0xFFF123456789ABCDull)), 0xFFF123456789ABCDull);
    expect_bits(ulpgrad::fp64::sqrt(4.0), 0x4000000000000000ull);
    expect_bits(ulpgrad::fp64::sqrt(2.0), bits_of(std::sqrt(2.0)));
    expect_bits(ulpgrad::fp64::sqrt(from_bits(kMinSubnormal)),
                bits_of(std::sqrt(from_bits(kMinSubnormal))));
    expect_bits(ulpgrad::fp64::sqrt(from_bits(kMaxFinite)),
                bits_of(std::sqrt(from_bits(kMaxFinite))));
}

TEST(Fp64Sqrt, HardwareStepIsBitExactOnExponentAndMantissaSamples) {
    std::uint64_t state = 0x5EED1234CAFEF00Dull;
    for (int field = 1; field < 2047; field += 7) {
        for (int i = 0; i < 8; ++i) {
            const std::uint64_t bits =
                (static_cast<std::uint64_t>(field) << 52) | (next_random(&state) &
                                                              0x000FFFFFFFFFFFFFull);
            const double x = from_bits(bits);
            expect_bits(ulpgrad::fp64::sqrt(x), bits_of(std::sqrt(x)));
        }
    }
    for (int i = 0; i < 4000; ++i) {
        const std::uint64_t bits = (next_random(&state) & 0x000FFFFFFFFFFFFFull) | 1ull;
        const double x = from_bits(bits);
        expect_bits(ulpgrad::fp64::sqrt(x), bits_of(std::sqrt(x)));
    }
}

TEST(Fp64Rsqrt, SpecialValuesPayloadsAndSubnormals) {
    expect_bits(ulpgrad::fp64::rsqrt(from_bits(kPosZero)), kPosInf);
    expect_bits(ulpgrad::fp64::rsqrt(from_bits(kNegZero)), kNegInf);
    expect_bits(ulpgrad::fp64::rsqrt(from_bits(kPosInf)), kPosZero);
    expect_bits(ulpgrad::fp64::rsqrt(from_bits(kNegInf)), kQuietNan);
    expect_bits(ulpgrad::fp64::rsqrt(-1.0), kQuietNan);
    expect_bits(ulpgrad::fp64::rsqrt(from_bits(0x7FF8000000000001ull)), 0x7FF8000000000001ull);
    expect_bits(ulpgrad::fp64::rsqrt(from_bits(kMinSubnormal)), 0x6180000000000000ull);
    EXPECT_LE(ulp_distance64(ulpgrad::fp64::rsqrt(4.0), 0.5),
              static_cast<std::uint64_t>(ulpgrad::fp64::rsqrt_max_ulp));
    EXPECT_LE(ulp_distance64(ulpgrad::fp64::rsqrt(1.0), 1.0),
              static_cast<std::uint64_t>(ulpgrad::fp64::rsqrt_max_ulp));
}

TEST(Fp64Rsqrt, SubnormalArgumentsAreNormalAndScaleWithEvenExponents) {
    std::uint64_t state = 0x123456789ABCDEF0ull;
    for (int i = 0; i < 5000; ++i) {
        const std::uint64_t bits = (next_random(&state) & 0x000FFFFFFFFFFFFFull) | 1ull;
        const double x = from_bits(bits);
        const double got = ulpgrad::fp64::rsqrt(x);
        EXPECT_TRUE((bits_of(got) & 0x7FF0000000000000ull) != 0ull);
        EXPECT_TRUE(got > 0.0);
        // 600 is even, so the reduced mantissa is the same and only the power of two moves.
        expect_bits(std::ldexp(ulpgrad::fp64::rsqrt(std::ldexp(x, 600)), 300), bits_of(got));
        if (i < 64) {
            const double expected = 1.0 / std::sqrt(x);
            EXPECT_LE(ulp_distance64(got, expected), 2ull);
        }
    }
}

TEST(Fp64Cbrt, SpecialValuesPayloadsAndOddSymmetry) {
    expect_bits(ulpgrad::fp64::cbrt(from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::fp64::cbrt(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::cbrt(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::fp64::cbrt(from_bits(kNegInf)), kNegInf);
    expect_bits(ulpgrad::fp64::cbrt(from_bits(0x7FF8000000000001ull)), 0x7FF8000000000001ull);
    EXPECT_LE(ulp_distance64(ulpgrad::fp64::cbrt(8.0), 2.0),
              static_cast<std::uint64_t>(ulpgrad::fp64::cbrt_max_ulp));
    EXPECT_LE(ulp_distance64(ulpgrad::fp64::cbrt(-27.0), -3.0),
              static_cast<std::uint64_t>(ulpgrad::fp64::cbrt_max_ulp));
    const std::uint64_t samples[] = {kMinSubnormal, 0x000FFFFFFFFFFFFFull,
                                     0x0010000000000000ull, 0x3FF0000000000000ull,
                                     0x4000000000000000ull, 0x7FEFFFFFFFFFFFFFull};
    for (const std::uint64_t bits : samples) {
        const double x = from_bits(bits);
        const double got = ulpgrad::fp64::cbrt(x);
        expect_bits(ulpgrad::fp64::cbrt(-x), bits_of(got) | 0x8000000000000000ull);
        EXPECT_TRUE((bits_of(got) & 0x7FF0000000000000ull) != 0ull)
            << "a cbrt result is always normal: input 0x" << std::hex << bits;
    }
}

TEST(Fp64Cbrt, SubnormalArgumentsAreNormalAndScaleWithMultiplesOfThree) {
    std::uint64_t state = 0x0C8E7A11ull;
    for (int i = 0; i < 2000; ++i) {
        const std::uint64_t magnitude = (next_random(&state) & 0x000FFFFFFFFFFFFFull) | 1ull;
        const std::uint64_t sign = (next_random(&state) & 1ull) != 0ull ? kNegZero : 0ull;
        const double x = from_bits(magnitude | sign);
        const double got = ulpgrad::fp64::cbrt(x);
        EXPECT_TRUE((bits_of(got) & 0x7FF0000000000000ull) != 0ull);
        // 300 is a multiple of 3, so the reduced mantissa is the same and only the scale moves.
        expect_bits(std::ldexp(ulpgrad::fp64::cbrt(std::ldexp(x, 300)), -100), bits_of(got));
        expect_bits(ulpgrad::fp64::cbrt(-x), bits_of(got) ^ 0x8000000000000000ull);
        if (i < 64) {
            // Loose sanity check only: libm is not a binary64 oracle on subnormals (glibc
            // measured 3 ULP apart); the golden reference owns the declared bound.
            const double expected = std::cbrt(x);
            EXPECT_LE(ulp_distance64(got, expected), 4ull) << "input 0x" << std::hex
                << (magnitude | sign);
        }
    }
}
