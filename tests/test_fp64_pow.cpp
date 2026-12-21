#include <ulpgrad/fp64/detail/coefficients64.h>
#include <ulpgrad/fp64/detail/fp64_bits.h>
#include <ulpgrad/fp64/pow.h>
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

constexpr int kBucketCount = ulpgrad::fp64::pow_error_bounds_count;

struct Point {
    std::uint64_t base;
    std::uint64_t exponent;
    std::uint64_t expected;
};

struct Stats {
    std::uint64_t max_ulp = 0;
    std::uint64_t worst_base = 0;
    std::uint64_t worst_exponent = 0;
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
    if (file.arity != 2 || file.outputs != 1) {
        *error = path + " declares arity " + std::to_string(file.arity) + " and " +
                 std::to_string(file.outputs) + " outputs, this suite compares two and one";
        return points;
    }
    points.reserve(file.rows());
    for (std::size_t row = 0; row < file.rows(); ++row) {
        points.push_back(Point{file.input(row, 0), file.input(row, 1), file.output(row, 0)});
    }
    return points;
}

Stats measure(const std::vector<Point>& points, double (*function)(double, double)) {
    Stats stats;
    for (const Point& point : points) {
        const double got = function(bit_pattern_to_double(point.base),
                                    bit_pattern_to_double(point.exponent));
        const std::uint64_t got_bits = double_to_bit_pattern(got);
        const bool argument_is_nan = is_nan_bits(point.base) || is_nan_bits(point.exponent);
        if (argument_is_nan || is_nan_bits(point.expected)) {
            if (argument_is_nan) {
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
            stats.worst_base = point.base;
            stats.worst_exponent = point.exponent;
        }
        const std::uint64_t base_magnitude = point.base & 0x7FFFFFFFFFFFFFFFull;
        const std::uint64_t exponent_magnitude = point.exponent & 0x7FFFFFFFFFFFFFFFull;
        const int bucket = bucket_of(base_magnitude > exponent_magnitude ? base_magnitude
                                                                          : exponent_magnitude);
        ++stats.bucket_points[bucket];
        if (distance > stats.bucket_max[bucket]) {
            stats.bucket_max[bucket] = distance;
        }
    }
    return stats;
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

double fpow(double x, double y) { return ulpgrad::fp64::pow(x, y); }

}  // namespace

TEST(Fp64Pow, GoldenReferenceWithinDeclaredBoundAndBuckets) {
    std::string error;
    const std::vector<Point> points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference64/pow.csv", &error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_FALSE(points.empty());
    const Stats stats = measure(points, &ulpgrad::fp64::pow);
    EXPECT_EQ(points.size(), 15568u);
    EXPECT_EQ(stats.nan_inputs, 92);
    EXPECT_EQ(stats.nan_outputs, 1229);
    EXPECT_EQ(stats.nan_mismatches, 0);
    EXPECT_EQ(stats.measured + stats.nan_inputs + stats.nan_outputs,
              static_cast<long long>(points.size()));
    EXPECT_LE(stats.max_ulp, static_cast<std::uint64_t>(ulpgrad::fp64::pow_max_ulp))
        << "worst input 0x" << std::hex << stats.worst_base << " " << stats.worst_exponent
        << std::dec << ", measured " << stats.max_ulp << " ULP against a declared "
        << ulpgrad::fp64::pow_max_ulp;
    EXPECT_EQ(ulpgrad::fp64::pow_max_ulp, 1);
    EXPECT_GT(stats.measured, 5000);
    for (int bucket = 0; bucket < kBucketCount; ++bucket) {
        EXPECT_EQ(stats.bucket_points[bucket], ulpgrad::fp64::pow_error_bounds[bucket].points)
            << "pow bucket " << ulpgrad::fp64::pow_error_bounds[bucket].range;
        EXPECT_GT(ulpgrad::fp64::pow_error_bounds[bucket].points, 0)
            << "pow bucket " << ulpgrad::fp64::pow_error_bounds[bucket].range;
        EXPECT_LE(stats.bucket_max[bucket],
                  static_cast<std::uint64_t>(ulpgrad::fp64::pow_error_bounds[bucket].max_ulp))
            << "pow bucket " << ulpgrad::fp64::pow_error_bounds[bucket].range;
    }
}

TEST(Fp64Pow, ZeroAndOneRulesRunBeforeNanPropagation) {
    const std::uint64_t bases[] = {kQuietNan, 0xFFF123456789ABCDull, kPosInf, kNegInf,
                                   kPosZero, kNegZero, kMinusOne, 0x4000000000000000ull};
    for (const std::uint64_t base : bases) {
        expect_bits(fpow(from_bits(base), 0.0), kOne);
        expect_bits(fpow(from_bits(base), -0.0), kOne);
    }
    expect_bits(fpow(1.0, from_bits(0x7FF8000000000001ull)), kOne);
    expect_bits(fpow(1.0, from_bits(0xFFF123456789ABCDull)), kOne);
    expect_bits(fpow(-1.0, from_bits(kPosInf)), kOne);
    expect_bits(fpow(-1.0, from_bits(kNegInf)), kOne);
    expect_bits(fpow(from_bits(0x7FF8000000000001ull), 2.5), 0x7FF8000000000001ull);
    expect_bits(fpow(2.0, from_bits(0xFFF123456789ABCDull)), 0xFFF123456789ABCDull);
    // Both NaN: the base payload wins, as the argument order says.
    expect_bits(fpow(from_bits(0x7FF8000000000001ull), from_bits(0xFFF123456789ABCDull)),
                0x7FF8000000000001ull);
}

TEST(Fp64Pow, InfinitiesAndZeros) {
    expect_bits(fpow(from_bits(kPosInf), 2.0), kPosInf);
    expect_bits(fpow(from_bits(kPosInf), -2.0), kPosZero);
    expect_bits(fpow(from_bits(kPosInf), 2.5), kPosInf);
    expect_bits(fpow(from_bits(kPosInf), -2.5), kPosZero);
    expect_bits(fpow(from_bits(kNegInf), 3.0), kNegInf);
    expect_bits(fpow(from_bits(kNegInf), 2.0), kPosInf);
    expect_bits(fpow(from_bits(kNegInf), 2.5), kPosInf);
    expect_bits(fpow(from_bits(kNegInf), -3.0), kNegZero);
    expect_bits(fpow(from_bits(kNegInf), -2.0), kPosZero);
    expect_bits(fpow(from_bits(kNegInf), 0.5), kPosInf);
    expect_bits(fpow(from_bits(kPosInf), from_bits(kPosInf)), kPosInf);
    expect_bits(fpow(from_bits(kPosInf), from_bits(kNegInf)), kPosZero);
    expect_bits(fpow(from_bits(kNegInf), from_bits(kPosInf)), kPosInf);
    expect_bits(fpow(from_bits(kNegInf), from_bits(kNegInf)), kPosZero);
    expect_bits(fpow(0.5, from_bits(kPosInf)), kPosZero);
    expect_bits(fpow(2.0, from_bits(kPosInf)), kPosInf);
    expect_bits(fpow(0.5, from_bits(kNegInf)), kPosInf);
    expect_bits(fpow(2.0, from_bits(kNegInf)), kPosZero);
    expect_bits(fpow(from_bits(kPosZero), 2.0), kPosZero);
    expect_bits(fpow(from_bits(kPosZero), -2.0), kPosInf);
    expect_bits(fpow(from_bits(kNegZero), 3.0), kNegZero);
    expect_bits(fpow(from_bits(kNegZero), 2.0), kPosZero);
    expect_bits(fpow(from_bits(kNegZero), -3.0), kNegInf);
    expect_bits(fpow(from_bits(kNegZero), -2.0), kPosInf);
    expect_bits(fpow(from_bits(kNegZero), 0.5), kPosZero);
    expect_bits(fpow(from_bits(kNegZero), -0.5), kPosInf);
}

TEST(Fp64Pow, NegativeBaseNeedsAnIntegerExponentAndItsParity) {
    expect_bits(fpow(-1.0, 3.0), kMinusOne);
    expect_bits(fpow(-1.0, 2.0), kOne);
    expect_bits(fpow(-1.0, 9007199254740991.0), kMinusOne);   // 2^53 - 1, odd
    expect_bits(fpow(-1.0, 9007199254740992.0), kOne);        // 2^53, even
    expect_bits(fpow(-1.0, 0.5), kQuietNan);
    expect_bits(fpow(-2.0, 0.5), kQuietNan);
    expect_bits(fpow(-2.0, 2.5), kQuietNan);
    expect_bits(fpow(-2.0, 3.0), bits_of(-8.0));
    expect_bits(fpow(-2.0, 2.0), bits_of(4.0));
    expect_bits(fpow(-2.0, -3.0), bits_of(-0.125));
    expect_bits(fpow(-2.0, -2.0), bits_of(0.25));
    expect_bits(fpow(-2.0, 1e300), kPosInf);
    expect_bits(fpow(-2.0, -1e300), kPosZero);
    expect_bits(fpow(-0.5, 1e300), kPosZero);
    // Odd integer exponent on a negative base: the underflow keeps the sign.
    expect_bits(fpow(-0.5, 9007199254740991.0), kNegZero);
}

TEST(Fp64Pow, PowersOfTwoOverflowAndTheSubnormalGrid) {
    expect_bits(fpow(2.0, 10.0), 0x4090000000000000ull);
    expect_bits(fpow(2.0, -10.0), 0x3F50000000000000ull);
    expect_bits(fpow(2.0, 1023.0), 0x7FE0000000000000ull);
    expect_bits(fpow(2.0, 1024.0), kPosInf);
    expect_bits(fpow(2.0, -1022.0), 0x0010000000000000ull);
    expect_bits(fpow(2.0, -1073.0), 2ull);
    expect_bits(fpow(2.0, -1074.0), 1ull);
    expect_bits(fpow(2.0, -1075.0), kPosZero);
    expect_bits(fpow(2.0, -1076.0), kPosZero);
    expect_bits(fpow(2.0, -2000.0), kPosZero);
}

TEST(Fp64Pow, ExactIdentitiesWithinOneUlp) {
    const double bases[] = {0.25, 0.5, 1.5, 2.0, 3.0, 10.0, 1e10, 1e-10, 7.3, 0.9999999999999999};
    for (const double x : bases) {
        EXPECT_LE(ulp_distance64(fpow(x, 2.0), x * x), 1ull) << "x = " << x;
        EXPECT_LE(ulp_distance64(fpow(x, -1.0), 1.0 / x), 1ull) << "x = " << x;
        EXPECT_LE(ulp_distance64(fpow(x, 1.0), x), 1ull) << "x = " << x;
        EXPECT_LE(ulp_distance64(fpow(x, 0.5), std::sqrt(x)), 1ull) << "x = " << x;
    }
    // Reciprocals: 0.5^y and 2^-y are the same real number, each within the bound.
    const double exponents[] = {-3.5, -1.0, 0.3, 2.0, 7.25};
    for (const double y : exponents) {
        const double forward = fpow(0.5, y);
        const double inverse = fpow(2.0, -y);
        EXPECT_LE(ulp_distance64(forward, inverse), 2ull) << "y = " << y;
    }
}

TEST(Fp64Pow, MonotoneInTheExponent) {
    // x^y is monotone in y for x > 1: no jump across the reduction boundaries.
    double previous = fpow(2.0, 0.0);
    for (int step = 1; step <= 400; ++step) {
        const double y = 0.01 * step;
        const double value = fpow(2.0, y);
        EXPECT_GE(value, previous) << "y = " << y;
        previous = value;
    }
}
