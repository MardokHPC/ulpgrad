#include <ulpgrad/fp64/detail/fp64_bits.h>
#include <ulpgrad/fp64/log.h>
#include <ulpgrad/fp64/tables64.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "reference_csv.h"

// The fp64 log: the golden bound, and the four places the formula can be wrong --
// the halving branch at m = sqrt(2), the subnormal reduction, one and its
// neighbours, and the whole negative domain.
//
// The golden file is data/reference64/log.csv, schema 3, at 70 decimal digits.
// The declared bound comes from include/ulpgrad/fp64/tables64.h.

namespace {

using ulpgrad::fp64::detail::bit_pattern_to_double;
using ulpgrad::fp64::detail::double_to_bit_pattern;
using ulpgrad::fp64::detail::ulp_distance64;

constexpr int kBucketCount = ulpgrad::fp64::log_error_bounds_count;
constexpr std::uint64_t kMinusInf = 0xFFF0000000000000ull;
constexpr std::uint64_t kInf = 0x7FF0000000000000ull;
constexpr std::uint64_t kCanonicalNan = 0x7FF8000000000000ull;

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
    long long nan_results = 0;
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
        if (is_nan_bits(point.input)) {
            ++stats.nan_inputs;
            if (double_to_bit_pattern(got) != point.expected) {
                ++stats.nan_mismatches;
            }
            continue;
        }
        if (is_nan_bits(point.expected)) {
            // A NaN for a real argument: the domain contract, compared on the bits.
            ++stats.nan_results;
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

TEST(Fp64Log, GoldenReferenceUlpIsWithinDeclaredBound) {
    std::string error;
    const std::vector<Point> points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference64/log.csv", &error);
    ASSERT_TRUE(error.empty()) << error << " (regenerate with experiments/m3_fit/gen_golden.py "
                                          "--precision float64 --function log)";
    ASSERT_FALSE(points.empty());

    const Stats stats = measure(points, &ulpgrad::fp64::log);
    SCOPED_TRACE("golden points: " + std::to_string(points.size()));
    EXPECT_EQ(stats.nan_inputs, 10);
    EXPECT_EQ(stats.nan_results, 56) << "log of a negative argument is a NaN by contract";
    EXPECT_EQ(stats.nan_mismatches, 0) << "the payload wins, and the canonical NaN is the one "
                                          "the header promises";
    EXPECT_EQ(stats.measured, static_cast<long long>(points.size()) - stats.nan_inputs -
                                  stats.nan_results);
    EXPECT_LE(stats.max_ulp, static_cast<std::uint64_t>(ulpgrad::fp64::log_max_ulp))
        << "worst input 0x" << std::hex << stats.worst_input << " ("
        << bit_pattern_to_double(stats.worst_input) << "), measured " << stats.max_ulp
        << " ULP against a declared " << ulpgrad::fp64::log_max_ulp;
    EXPECT_GT(stats.measured, 15000) << "a sample that small is not the measurement";
}

TEST(Fp64Log, GoldenReferenceUlpIsWithinTheDeclaredBoundOfEveryBucket) {
    std::string error;
    const std::vector<Point> points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference64/log.csv", &error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_FALSE(points.empty());

    const Stats stats = measure(points, &ulpgrad::fp64::log);
    for (int bucket = 0; bucket < kBucketCount; ++bucket) {
        const ulpgrad::fp64::ErrorBound& bound = ulpgrad::fp64::log_error_bounds[bucket];
        EXPECT_EQ(stats.bucket_points[bucket], bound.points)
            << "bucket " << bound.range
            << ": the test and tools/measure_bounds_fp64.cpp disagree on which points land here";
        EXPECT_GT(bound.points, 0) << "bucket " << bound.range << " measured nothing";
        EXPECT_LE(stats.bucket_max[bucket], static_cast<std::uint64_t>(bound.max_ulp))
            << "bucket " << bound.range << " measured " << stats.bucket_max[bucket]
            << " ULP against a declared " << bound.max_ulp;
    }
}

TEST(Fp64Log, SpecialArgumentsFollowTheContract) {
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_EQ(double_to_bit_pattern(ulpgrad::fp64::log(0.0)), kMinusInf);
    EXPECT_EQ(double_to_bit_pattern(ulpgrad::fp64::log(-0.0)), kMinusInf);
    EXPECT_EQ(double_to_bit_pattern(ulpgrad::fp64::log(inf)), kInf);
    EXPECT_EQ(double_to_bit_pattern(ulpgrad::fp64::log(-1.0)), kCanonicalNan);
    EXPECT_EQ(double_to_bit_pattern(ulpgrad::fp64::log(-std::numeric_limits<double>::min())),
              kCanonicalNan);
    const double quiet_nan = std::nan("");
    EXPECT_EQ(double_to_bit_pattern(ulpgrad::fp64::log(quiet_nan)),
              double_to_bit_pattern(quiet_nan))
        << "a NaN comes back with the payload it arrived with";
}

TEST(Fp64Log, OneIsExactlyZeroAndPowersOfTwoAreExactIntegersTimesLn2) {
    EXPECT_EQ(double_to_bit_pattern(ulpgrad::fp64::log(1.0)), 0ull);
    for (int k = -1022; k <= 1023; k += 17) {
        const double x = std::ldexp(1.0, k);
        const double got = ulpgrad::fp64::log(x);
        const double expected = k * ulpgrad::fp64::detail::log_coeffs::ln2_hi +
                                k * ulpgrad::fp64::detail::log_coeffs::ln2_lo;
        EXPECT_LE(ulp_distance64(got, expected), 2ull)
            << "log(2^" << k << ") should be k*ln2 up to the reduction's own rounding";
    }
}

TEST(Fp64Log, TheHalvingBranchAgreesAcrossTheSqrtTwoBoundary) {
    // Two arguments one pattern apart but on opposite sides of the branch: the
    // answers must differ by the derivative's own step (about four ULPs of a
    // result near ln(sqrt2) = 0.3466), never by a factor of two.
    const std::uint64_t threshold = ulpgrad::fp64::detail::log_coeffs::sqrt2_fraction;
    const double below = bit_pattern_to_double((1023ull << 52) | threshold);
    const double above = bit_pattern_to_double((1023ull << 52) | (threshold + 1ull));
    ASSERT_LT(below, above);
    const std::uint64_t step = ulp_distance64(ulpgrad::fp64::log(below), ulpgrad::fp64::log(above));
    EXPECT_GE(step, 1ull) << "a monotone function must move";
    EXPECT_LE(step, 8ull) << "the two branches disagree on the same argument: " << step << " ULP";
}

TEST(Fp64Log, SubnormalArgumentsReduceThroughTheBits) {
    // The smallest subnormal and its neighbours: the exponent field is zero, so
    // the reduction renormalises on the pattern. Reference values are built from
    // the identity log(x * 2^1000) = log(x) + 1000*ln2 evaluated at a normal x.
    const std::uint64_t patterns[] = {0x0000000000000001ull, 0x0000000000000002ull,
                                      0x000FFFFFFFFFFFFFull};
    const double ln2 = std::log(2.0);
    for (std::uint64_t pattern : patterns) {
        const double x = bit_pattern_to_double(pattern);
        const double scaled = ulpgrad::fp64::log(std::ldexp(x, 1000));
        const double expected = scaled - 1000.0 * ln2;
        EXPECT_LE(ulp_distance64(ulpgrad::fp64::log(x), expected), 64ull)
            << "pattern 0x" << std::hex << pattern
            << ": the identity holds to the cancellation's own error, not to a bit";
        EXPECT_LT(ulpgrad::fp64::log(x), -708.0) << "log of a subnormal is around -744";
    }
}

TEST(Fp64Log, IsMonotoneOnBothSidesOfOne) {
    double previous = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < 2000; ++i) {
        // Geometric sweep across one, where the atanh series is shortest.
        const double x = std::pow(1.001, i - 1000);
        const double got = ulpgrad::fp64::log(x);
        ASSERT_GT(got, previous) << "log is not monotone at " << x;
        previous = got;
    }
}
