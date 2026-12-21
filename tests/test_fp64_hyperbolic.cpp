#include <ulpgrad/fp64/detail/coefficients64.h>
#include <ulpgrad/fp64/detail/fp64_bits.h>
#include <ulpgrad/fp64/hyperbolic.h>
#include <ulpgrad/fp64/inverse_hyperbolic.h>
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

constexpr int kBucketCount = ulpgrad::fp64::sinh_error_bounds_count;
static_assert(ulpgrad::fp64::cosh_error_bounds_count == kBucketCount &&
                  ulpgrad::fp64::tanh_error_bounds_count == kBucketCount &&
                  ulpgrad::fp64::asinh_error_bounds_count == kBucketCount &&
                  ulpgrad::fp64::acosh_error_bounds_count == kBucketCount &&
                  ulpgrad::fp64::atanh_error_bounds_count == kBucketCount,
              "the hyperbolic functions must be bucketed the same way");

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
        const double got = function(bit_pattern_to_double(point.input));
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
                  long long expected_nan_outputs, bool bounded_domain = false) {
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
        if (!bounded_domain) {
            EXPECT_GT(bounds[bucket].points, 0) << name << " bucket " << bounds[bucket].range;
        }
        EXPECT_LE(stats.bucket_max[bucket], static_cast<std::uint64_t>(bounds[bucket].max_ulp))
            << name << " bucket " << bounds[bucket].range;
    }
}

constexpr std::uint64_t kPosZero = 0x0000000000000000ull;
constexpr std::uint64_t kNegZero = 0x8000000000000000ull;
constexpr std::uint64_t kPosInf = 0x7FF0000000000000ull;
constexpr std::uint64_t kNegInf = 0xFFF0000000000000ull;
constexpr std::uint64_t kQuietNan = 0x7FF8000000000000ull;
constexpr std::uint64_t kOne = 0x3FF0000000000000ull;
constexpr std::uint64_t kMinusOne = 0xBFF0000000000000ull;

double from_bits(std::uint64_t bits) { return bit_pattern_to_double(bits); }

std::uint64_t bits_of(double value) { return double_to_bit_pattern(value); }

void expect_bits(double actual, std::uint64_t expected) {
    EXPECT_EQ(bits_of(actual), expected)
        << "got 0x" << std::hex << bits_of(actual) << ", expected 0x" << expected << std::dec;
}

}  // namespace

TEST(Fp64Hyperbolic, SinhGoldenReferenceWithinDeclaredBoundAndBuckets) {
    check_golden("sinh", &ulpgrad::fp64::sinh, ulpgrad::fp64::sinh_error_bounds,
                 ulpgrad::fp64::sinh_max_ulp, 12028, 33, 0);
    EXPECT_EQ(ulpgrad::fp64::sinh_max_ulp, 2);
}

TEST(Fp64Hyperbolic, CoshGoldenReferenceWithinDeclaredBoundAndBuckets) {
    check_golden("cosh", &ulpgrad::fp64::cosh, ulpgrad::fp64::cosh_error_bounds,
                 ulpgrad::fp64::cosh_max_ulp, 12028, 33, 0);
    EXPECT_EQ(ulpgrad::fp64::cosh_max_ulp, 1);
}

TEST(Fp64Hyperbolic, TanhGoldenReferenceWithinDeclaredBoundAndBuckets) {
    check_golden("tanh", &ulpgrad::fp64::tanh, ulpgrad::fp64::tanh_error_bounds,
                 ulpgrad::fp64::tanh_max_ulp, 12028, 33, 0);
    EXPECT_EQ(ulpgrad::fp64::tanh_max_ulp, 2);
}

TEST(Fp64Hyperbolic, AsinhGoldenReferenceWithinDeclaredBoundAndBuckets) {
    check_golden("asinh", &ulpgrad::fp64::asinh, ulpgrad::fp64::asinh_error_bounds,
                 ulpgrad::fp64::asinh_max_ulp, 16004, 33, 0);
    EXPECT_EQ(ulpgrad::fp64::asinh_max_ulp, 2);
}

TEST(Fp64Hyperbolic, AcoshGoldenReferenceWithinDeclaredBoundAndBuckets) {
    check_golden("acosh", &ulpgrad::fp64::acosh, ulpgrad::fp64::acosh_error_bounds,
                 ulpgrad::fp64::acosh_max_ulp, 12804, 33, 4421, true);
    EXPECT_EQ(ulpgrad::fp64::acosh_max_ulp, 2);
}

TEST(Fp64Hyperbolic, AtanhGoldenReferenceWithinDeclaredBoundAndBuckets) {
    check_golden("atanh", &ulpgrad::fp64::atanh, ulpgrad::fp64::atanh_error_bounds,
                 ulpgrad::fp64::atanh_max_ulp, 12504, 33, 1955, true);
    EXPECT_EQ(ulpgrad::fp64::atanh_max_ulp, 2);
}

TEST(Fp64Hyperbolic, SpecialValuesPayloadsAndDomains) {
    expect_bits(ulpgrad::fp64::sinh(from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::fp64::sinh(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::sinh(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::fp64::sinh(from_bits(kNegInf)), kNegInf);
    expect_bits(ulpgrad::fp64::sinh(from_bits(0x7FF8000000000001ull)), 0x7FF8000000000001ull);
    expect_bits(ulpgrad::fp64::cosh(from_bits(kPosZero)), bits_of(1.0));
    expect_bits(ulpgrad::fp64::cosh(from_bits(kNegZero)), bits_of(1.0));
    expect_bits(ulpgrad::fp64::cosh(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::fp64::cosh(from_bits(kNegInf)), kPosInf);
    expect_bits(ulpgrad::fp64::cosh(from_bits(0xFFF123456789ABCDull)), 0xFFF123456789ABCDull);
    expect_bits(ulpgrad::fp64::tanh(from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::fp64::tanh(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::tanh(from_bits(kPosInf)), bits_of(1.0));
    expect_bits(ulpgrad::fp64::tanh(from_bits(kNegInf)), bits_of(-1.0));
    expect_bits(ulpgrad::fp64::tanh(from_bits(0x7FF8000000000001ull)), 0x7FF8000000000001ull);

    expect_bits(ulpgrad::fp64::asinh(from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::fp64::asinh(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::asinh(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::fp64::asinh(from_bits(kNegInf)), kNegInf);
    expect_bits(ulpgrad::fp64::asinh(from_bits(0x7FF8000000000001ull)), 0x7FF8000000000001ull);
    expect_bits(ulpgrad::fp64::acosh(from_bits(kPosZero)), kQuietNan);
    expect_bits(ulpgrad::fp64::acosh(from_bits(kNegZero)), kQuietNan);
    expect_bits(ulpgrad::fp64::acosh(from_bits(kOne)), kPosZero);
    expect_bits(ulpgrad::fp64::acosh(from_bits(kMinusOne)), kQuietNan);
    expect_bits(ulpgrad::fp64::acosh(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::fp64::acosh(from_bits(kNegInf)), kQuietNan);
    expect_bits(ulpgrad::fp64::acosh(0.5), kQuietNan);
    expect_bits(ulpgrad::fp64::acosh(from_bits(0xFFF123456789ABCDull)), 0xFFF123456789ABCDull);
    expect_bits(ulpgrad::fp64::atanh(from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::fp64::atanh(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::atanh(from_bits(kOne)), kPosInf);
    expect_bits(ulpgrad::fp64::atanh(from_bits(kMinusOne)), kNegInf);
    expect_bits(ulpgrad::fp64::atanh(2.0), kQuietNan);
    expect_bits(ulpgrad::fp64::atanh(-2.0), kQuietNan);
    expect_bits(ulpgrad::fp64::atanh(from_bits(kPosInf)), kQuietNan);
    expect_bits(ulpgrad::fp64::atanh(from_bits(0x7FF8000000000001ull)), 0x7FF8000000000001ull);

    const double small = std::ldexp(1.0, -40);
    expect_bits(ulpgrad::fp64::sinh(small), bits_of(small));
    expect_bits(ulpgrad::fp64::sinh(-small), bits_of(-small));
    expect_bits(ulpgrad::fp64::cosh(small), bits_of(1.0));
    expect_bits(ulpgrad::fp64::tanh(small), bits_of(small));
    expect_bits(ulpgrad::fp64::asinh(small), bits_of(small));
    expect_bits(ulpgrad::fp64::atanh(small), bits_of(small));
    expect_bits(ulpgrad::fp64::sinh(from_bits(1ull)), 1ull);
    expect_bits(ulpgrad::fp64::asinh(from_bits(1ull)), 1ull);
    expect_bits(ulpgrad::fp64::atanh(from_bits(1ull)), 1ull);
}

TEST(Fp64Hyperbolic, OverflowAndSaturationEdges) {
    namespace hyperbolic = ulpgrad::fp64::detail::hyperbolic_coeffs;
    const double below_sinh = from_bits(hyperbolic::sinh_overflow_bits - 1);
    const double at_sinh = from_bits(hyperbolic::sinh_overflow_bits);
    EXPECT_TRUE(std::isfinite(ulpgrad::fp64::sinh(below_sinh)));
    EXPECT_TRUE(std::isfinite(ulpgrad::fp64::sinh(-below_sinh)));
    expect_bits(ulpgrad::fp64::sinh(at_sinh), kPosInf);
    expect_bits(ulpgrad::fp64::sinh(-at_sinh), kNegInf);
    const double below_cosh = from_bits(hyperbolic::cosh_overflow_bits - 1);
    const double at_cosh = from_bits(hyperbolic::cosh_overflow_bits);
    EXPECT_TRUE(std::isfinite(ulpgrad::fp64::cosh(below_cosh)));
    expect_bits(ulpgrad::fp64::cosh(at_cosh), kPosInf);
    const double below_tanh = from_bits(hyperbolic::tanh_saturation_bits - 1);
    const double at_tanh = from_bits(hyperbolic::tanh_saturation_bits);
    // The golden row for saturation-1 is the previous double; one ULP apart is the bound here.
    EXPECT_LE(ulp_distance64(ulpgrad::fp64::tanh(below_tanh), from_bits(0x3FEFFFFFFFFFFFFFull)),
              1ull);
    expect_bits(ulpgrad::fp64::tanh(at_tanh), bits_of(1.0));
    expect_bits(ulpgrad::fp64::tanh(-at_tanh), bits_of(-1.0));
}

TEST(Fp64Hyperbolic, OddAndEvenSymmetry) {
    const double values[] = {0.25, 1.0, 3.5, 19.5, 25.0};
    for (const double x : values) {
        expect_bits(ulpgrad::fp64::sinh(-x),
                    bits_of(ulpgrad::fp64::sinh(x)) ^ 0x8000000000000000ull);
        expect_bits(ulpgrad::fp64::cosh(-x), bits_of(ulpgrad::fp64::cosh(x)));
        expect_bits(ulpgrad::fp64::tanh(-x),
                    bits_of(ulpgrad::fp64::tanh(x)) ^ 0x8000000000000000ull);
        expect_bits(ulpgrad::fp64::asinh(-x),
                    bits_of(ulpgrad::fp64::asinh(x)) ^ 0x8000000000000000ull);
    }
    const double fractions[] = {0.25, 0.5, 0.9, 0.9999999999999999};
    for (const double x : fractions) {
        expect_bits(ulpgrad::fp64::atanh(-x),
                    bits_of(ulpgrad::fp64::atanh(x)) ^ 0x8000000000000000ull);
    }
}
