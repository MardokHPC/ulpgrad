#include <ulpgrad/fp64/detail/coefficients64.h>
#include <ulpgrad/fp64/detail/fp64_bits.h>
#include <ulpgrad/fp64/erf.h>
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

constexpr int kBucketCount = ulpgrad::fp64::erf_error_bounds_count;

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

constexpr std::uint64_t kPosZero = 0x0000000000000000ull;
constexpr std::uint64_t kNegZero = 0x8000000000000000ull;
constexpr std::uint64_t kPosInf = 0x7FF0000000000000ull;
constexpr std::uint64_t kNegInf = 0xFFF0000000000000ull;
constexpr std::uint64_t kOne = 0x3FF0000000000000ull;
constexpr std::uint64_t kMinusOne = 0xBFF0000000000000ull;

double from_bits(std::uint64_t bits) { return bit_pattern_to_double(bits); }

std::uint64_t bits_of(double value) { return double_to_bit_pattern(value); }

void expect_bits(double actual, std::uint64_t expected) {
    EXPECT_EQ(bits_of(actual), expected)
        << "got 0x" << std::hex << bits_of(actual) << ", expected 0x" << expected << std::dec;
}

}  // namespace

TEST(Fp64Erf, GoldenReferenceWithinDeclaredBoundAndBuckets) {
    std::string error;
    const std::vector<Point> points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference64/erf.csv", &error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_FALSE(points.empty());
    const Stats stats = measure(points, &ulpgrad::fp64::erf);
    EXPECT_EQ(points.size(), 15662u);
    EXPECT_EQ(stats.nan_inputs, 25);
    EXPECT_EQ(stats.nan_outputs, 0);
    EXPECT_EQ(stats.nan_mismatches, 0);
    EXPECT_EQ(stats.measured + stats.nan_inputs + stats.nan_outputs,
              static_cast<long long>(points.size()));
    EXPECT_LE(stats.max_ulp, static_cast<std::uint64_t>(ulpgrad::fp64::erf_max_ulp))
        << "worst input 0x" << std::hex << stats.worst_input << std::dec << ", measured "
        << stats.max_ulp << " ULP against a declared " << ulpgrad::fp64::erf_max_ulp;
    EXPECT_EQ(ulpgrad::fp64::erf_max_ulp, 1);
    EXPECT_GT(stats.measured, 5000);
    for (int bucket = 0; bucket < kBucketCount; ++bucket) {
        EXPECT_EQ(stats.bucket_points[bucket], ulpgrad::fp64::erf_error_bounds[bucket].points)
            << "erf bucket " << ulpgrad::fp64::erf_error_bounds[bucket].range;
        EXPECT_GT(ulpgrad::fp64::erf_error_bounds[bucket].points, 0)
            << "erf bucket " << ulpgrad::fp64::erf_error_bounds[bucket].range;
        EXPECT_LE(stats.bucket_max[bucket],
                  static_cast<std::uint64_t>(ulpgrad::fp64::erf_error_bounds[bucket].max_ulp))
            << "erf bucket " << ulpgrad::fp64::erf_error_bounds[bucket].range;
    }
}

TEST(Fp64Erf, SpecialValuesPayloadsAndSigns) {
    expect_bits(ulpgrad::fp64::erf(from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::fp64::erf(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::erf(from_bits(kPosInf)), kOne);
    expect_bits(ulpgrad::fp64::erf(from_bits(kNegInf)), kMinusOne);
    expect_bits(ulpgrad::fp64::erf(from_bits(0x7FF8000000000001ull)), 0x7FF8000000000001ull);
    expect_bits(ulpgrad::fp64::erf(from_bits(0xFFF123456789ABCDull)), 0xFFF123456789ABCDull);
    // The smallest subnormal scales by 2/sqrt(pi) and rounds back to itself.
    expect_bits(ulpgrad::fp64::erf(from_bits(1ull)), 1ull);
    expect_bits(ulpgrad::fp64::erf(from_bits(0x8000000000000001ull)), 0x8000000000000001ull);
    // Past the saturation a huge argument is exactly +-1.
    expect_bits(ulpgrad::fp64::erf(1e300), kOne);
    expect_bits(ulpgrad::fp64::erf(-1e300), kMinusOne);
}

TEST(Fp64Erf, SaturationEdge) {
    namespace erf_coeffs = ulpgrad::fp64::detail::erf_coeffs;
    const double below = from_bits(erf_coeffs::saturation_bits - 1);
    const double at = from_bits(erf_coeffs::saturation_bits);
    expect_bits(ulpgrad::fp64::erf(at), kOne);
    expect_bits(ulpgrad::fp64::erf(from_bits(erf_coeffs::saturation_bits | (1ull << 63))),
                kMinusOne);
    EXPECT_LE(ulpgrad::fp64::erf(below), 1.0);
    // The golden row for saturation-1 is the previous double, one ULP from the ceiling.
    EXPECT_LE(ulp_distance64(ulpgrad::fp64::erf(below), from_bits(0x3FEFFFFFFFFFFFFFull)), 1ull);
}

TEST(Fp64Erf, OddAndMonotoneAcrossTheBranchAtOne) {
    const double values[] = {1e-300, 1e-80, 0.25, 0.5, 0.9999999999999999, 1.5, 2.0, 3.5, 5.9};
    for (const double x : values) {
        expect_bits(ulpgrad::fp64::erf(-x),
                    bits_of(ulpgrad::fp64::erf(x)) ^ 0x8000000000000000ull);
    }
    // The steps straddle 1 by more than 100 ULP of the result, so two roundings of the
    // bound cannot invert the order; adjacent patterns across the branch could.
    const double steps[] = {1.0 - std::ldexp(1.0, -40), 1.0 - std::ldexp(1.0, -45),
                            1.0 - std::ldexp(1.0, -50), 1.0, 1.0 + std::ldexp(1.0, -50),
                            1.0 + std::ldexp(1.0, -45), 1.0 + std::ldexp(1.0, -40)};
    double previous = ulpgrad::fp64::erf(steps[0]);
    for (const double x : steps) {
        const double value = ulpgrad::fp64::erf(x);
        EXPECT_GE(value, previous) << "x = " << x;
        previous = value;
    }
}
