#include <ulpgrad/fp64/detail/fp64_bits.h>
#include <ulpgrad/fp64/exp.h>
#include <ulpgrad/fp64/tables64.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "reference_csv.h"

// The fp64 exp: the golden bound, and the contract at the edges of the range.
//
// The golden file is data/reference64/exp.csv, schema 3, written by
// experiments/m3_fit/gen_golden.py --precision float64 at 70 decimal digits and
// rounded to binary64 directly on the significand. The declared bound comes from
// include/ulpgrad/fp64/tables64.h, never from a number typed here.

namespace {

using ulpgrad::fp64::detail::bit_pattern_to_double;
using ulpgrad::fp64::detail::double_to_bit_pattern;
using ulpgrad::fp64::detail::ulp_distance64;

constexpr int kBucketCount = ulpgrad::fp64::exp_error_bounds_count;
constexpr std::uint64_t kInf = 0x7FF0000000000000ull;
constexpr std::uint64_t kZero = 0x0000000000000000ull;

int bucket_of(double x) {
    const std::uint64_t magnitude = double_to_bit_pattern(x) & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t field = magnitude >> 52;
    if (field == 0x7FFull) {
        return kBucketCount - 1;
    }
    const int exponent = static_cast<int>(field) - 1023;
    if (exponent < 0) {
        return 0;
    }
    const int index = exponent + 1;
    return index < kBucketCount ? index : kBucketCount - 1;
}

bool is_nan_bits(std::uint64_t bits) {
    return (bits & 0x7FF0000000000000ull) == 0x7FF0000000000000ull &&
           (bits & 0x000FFFFFFFFFFFFFull) != 0ull;
}

struct Point {
    std::uint64_t input;
    std::uint64_t expected;
};

struct Stats {
    std::uint64_t max_ulp = 0;
    std::uint64_t worst_input = 0;
    long long measured = 0;
    long long nan_inputs = 0;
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
    if (file.schema != ulpgrad_reference::kSchema64) {
        *error = path + " is schema " + std::to_string(file.schema) + ", the fp64 reader wants " +
                 std::to_string(ulpgrad_reference::kSchema64);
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
        if (is_nan_bits(point.input)) {
            ++stats.nan_inputs;
            if (double_to_bit_pattern(got) != point.expected) {
                ++stats.nan_mismatches;
            }
            continue;
        }
        const std::uint64_t distance =
            ulp_distance64(got, bit_pattern_to_double(point.expected));
        ++stats.measured;
        if (distance > stats.max_ulp) {
            stats.max_ulp = distance;
            stats.worst_input = point.input;
        }
        const int bucket = bucket_of(x);
        ++stats.bucket_points[bucket];
        if (distance > stats.bucket_max[bucket]) {
            stats.bucket_max[bucket] = distance;
        }
    }
    return stats;
}

}  // namespace

TEST(Fp64Exp, GoldenReferenceUlpIsWithinDeclaredBound) {
    std::string error;
    const std::vector<Point> points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference64/exp.csv", &error);
    ASSERT_TRUE(error.empty()) << error << " (regenerate with experiments/m3_fit/gen_golden.py "
                                          "--precision float64 --function exp)";
    ASSERT_FALSE(points.empty());

    const Stats stats = measure(points, &ulpgrad::fp64::exp);
    SCOPED_TRACE("golden points: " + std::to_string(points.size()));
    EXPECT_EQ(stats.nan_inputs, 5);
    EXPECT_EQ(stats.nan_mismatches, 0) << "a NaN input must come back with its own payload";
    EXPECT_EQ(stats.measured, static_cast<long long>(points.size()) - stats.nan_inputs);
    EXPECT_LE(stats.max_ulp, static_cast<std::uint64_t>(ulpgrad::fp64::exp_max_ulp))
        << "worst input 0x" << std::hex << stats.worst_input << " ("
        << bit_pattern_to_double(stats.worst_input) << "), measured " << stats.max_ulp
        << " ULP against a declared " << ulpgrad::fp64::exp_max_ulp;
    EXPECT_GT(stats.measured, 20000) << "a sample that small is not the measurement";
}

TEST(Fp64Exp, GoldenReferenceUlpIsWithinTheDeclaredBoundOfEveryBucket) {
    std::string error;
    const std::vector<Point> points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference64/exp.csv", &error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_FALSE(points.empty());

    const Stats stats = measure(points, &ulpgrad::fp64::exp);
    for (int bucket = 0; bucket < kBucketCount; ++bucket) {
        const ulpgrad::fp64::ErrorBound& bound = ulpgrad::fp64::exp_error_bounds[bucket];
        EXPECT_EQ(stats.bucket_points[bucket], bound.points)
            << "bucket " << bound.range
            << ": the test and tools/measure_bounds_fp64.cpp disagree on which points land here";
        EXPECT_GT(bound.points, 0) << "bucket " << bound.range << " measured nothing";
        EXPECT_LE(stats.bucket_max[bucket], static_cast<std::uint64_t>(bound.max_ulp))
            << "bucket " << bound.range << " measured " << stats.bucket_max[bucket]
            << " ULP against a declared " << bound.max_ulp;
    }
}

TEST(Fp64Exp, SpecialArgumentsFollowTheContract) {
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_EQ(double_to_bit_pattern(ulpgrad::fp64::exp(0.0)), 0x3FF0000000000000ull);
    EXPECT_EQ(double_to_bit_pattern(ulpgrad::fp64::exp(-0.0)), 0x3FF0000000000000ull);
    EXPECT_EQ(double_to_bit_pattern(ulpgrad::fp64::exp(inf)), kInf);
    EXPECT_EQ(double_to_bit_pattern(ulpgrad::fp64::exp(-inf)), kZero) << "never -0";
    const double quiet_nan = std::nan("");
    EXPECT_EQ(double_to_bit_pattern(ulpgrad::fp64::exp(quiet_nan)),
              double_to_bit_pattern(quiet_nan))
        << "a NaN comes back with the payload it arrived with";

    // A payload that is not canonical survives, because the guard returns the
    // argument and touches no arithmetic.
    const std::uint64_t payload = 0x7FF8000000000123ull;
    EXPECT_EQ(double_to_bit_pattern(ulpgrad::fp64::exp(bit_pattern_to_double(payload))), payload);
}

TEST(Fp64Exp, TheOverflowAndUnderflowThresholdsAreTheOnesTheGeneratorBisected) {
    // Above the overflow threshold the answer is +inf; one pattern below it is a
    // finite number, not DBL_MAX: exp is so steep there that one ULP of the
    // argument is worth a couple of hundred ULPs of the result, which the golden
    // bound of the whole range still covers.
    const double threshold = ulpgrad::fp64::detail::exp_coeffs::overflow_threshold;
    EXPECT_EQ(double_to_bit_pattern(ulpgrad::fp64::exp(threshold)), kInf);
    const double below =
        ulpgrad::fp64::exp(bit_pattern_to_double(double_to_bit_pattern(threshold) - 1ull));
    EXPECT_LT(below, std::numeric_limits<double>::infinity());
    EXPECT_GT(below, 1.7e308) << "one pattern below the threshold is still near DBL_MAX";

    // Below the underflow threshold the answer is +0, and the band just above it
    // is the subnormal grid: every pattern there answers 0 or the smallest
    // subnormal and never anything larger.
    const double underflow = ulpgrad::fp64::detail::exp_coeffs::underflow_threshold;
    EXPECT_EQ(double_to_bit_pattern(ulpgrad::fp64::exp(underflow)), kZero);
    double previous = 0.0;
    for (int step = 1; step <= 64; ++step) {
        const double argument =
            bit_pattern_to_double(double_to_bit_pattern(underflow) + static_cast<std::uint64_t>(step));
        const double got = ulpgrad::fp64::exp(argument);
        EXPECT_TRUE(double_to_bit_pattern(got) == kZero ||
                    double_to_bit_pattern(got) == 0x0000000000000001ull)
            << "step " << step << " answered 0x" << std::hex << double_to_bit_pattern(got);
        EXPECT_GE(got, previous) << "the band must be monotone";
        previous = got;
    }
}

TEST(Fp64Exp, ResultsInTheSubnormalBandArePositiveSubnormals) {
    // exp(-708.5) = 2^-1022.2..., below the smallest normal: the scaling path has
    // to round once on the subnormal grid, and it must never return a zero here.
    const double argument = -708.5;
    const double result = ulpgrad::fp64::exp(argument);
    EXPECT_GT(result, 0.0);
    EXPECT_LT(result, std::numeric_limits<double>::min());
    EXPECT_EQ(ulp_distance64(result, std::exp(argument)), 0ull)
        << "the platform's exp agrees on a subnormal result";
}

TEST(Fp64Exp, IsMonotoneAndNeverNegative) {
    double previous = 0.0;
    for (int i = -700; i <= 700; ++i) {
        const double x = i * 0.1;
        const double got = ulpgrad::fp64::exp(x);
        ASSERT_GT(got, 0.0) << "exp(" << x << ") must be positive";
        ASSERT_GE(got, previous) << "exp is not monotone at " << x;
        previous = got;
    }
    // exp(-x) * exp(x) is 1 up to the two roundings: a four-ULP window catches a
    // broken reduction on either side without pretending to be a proof.
    for (int i = 1; i <= 60; i += 7) {
        const double x = i * 0.5;
        EXPECT_LE(ulp_distance64(ulpgrad::fp64::exp(-x) * ulpgrad::fp64::exp(x), 1.0), 4ull)
            << "x = " << x;
    }
}
