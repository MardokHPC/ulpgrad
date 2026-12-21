#include <ulpgrad/fp64/detail/coefficients64.h>
#include <ulpgrad/fp64/detail/fp64_bits.h>
#include <ulpgrad/fp64/inverse_trig.h>
#include <ulpgrad/fp64/tables64.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "measurement64.h"

namespace {

using ulpgrad::fp64::detail::bit_pattern_to_double;
using ulpgrad::fp64::detail::double_to_bit_pattern;
using ulpgrad::fp64::detail::ulp_distance64;
using ulpgrad_measure64::bucket_of;
using ulpgrad_measure64::is_nan_bits;

constexpr int kBucketCount = ulpgrad::fp64::atan_error_bounds_count;
static_assert(ulpgrad::fp64::atan2_error_bounds_count == kBucketCount &&
                  ulpgrad::fp64::asin_error_bounds_count == kBucketCount &&
                  ulpgrad::fp64::acos_error_bounds_count == kBucketCount,
              "the inverse trig functions must be bucketed the same way");

struct Point {
    std::uint64_t input;
    std::uint64_t expected;
};

struct Point2 {
    std::uint64_t first;
    std::uint64_t second;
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

std::vector<Point2> read_golden_pairs(const std::string& path, std::string* error) {
    ulpgrad_reference::File64 file;
    std::vector<Point2> points;
    if (!ulpgrad_reference::read64(path, &file, error)) {
        return points;
    }
    if (file.arity != 2 || file.outputs != 1) {
        *error = path + " declares arity " + std::to_string(file.arity) + " and " +
                 std::to_string(file.outputs) + " outputs, this suite compares pairs";
        return points;
    }
    points.reserve(file.rows());
    for (std::size_t row = 0; row < file.rows(); ++row) {
        points.push_back(Point2{file.input(row, 0), file.input(row, 1), file.output(row, 0)});
    }
    return points;
}

void record_point(Stats* stats, std::uint64_t input_bits, std::uint64_t expected_bits,
                  std::uint64_t got_bits, std::uint64_t magnitude) {
    if (is_nan_bits(input_bits) || is_nan_bits(expected_bits)) {
        if (is_nan_bits(input_bits)) {
            ++stats->nan_inputs;
        } else {
            ++stats->nan_outputs;
        }
        if (got_bits != expected_bits) {
            ++stats->nan_mismatches;
        }
        return;
    }
    const std::uint64_t distance =
        ulp_distance64(bit_pattern_to_double(got_bits), bit_pattern_to_double(expected_bits));
    ++stats->measured;
    if (distance == 0ull) {
        ++stats->exact;
    }
    if (distance > stats->max_ulp) {
        stats->max_ulp = distance;
        stats->worst_input = input_bits;
    }
    const int bucket = bucket_of(magnitude);
    ++stats->bucket_points[bucket];
    if (distance > stats->bucket_max[bucket]) {
        stats->bucket_max[bucket] = distance;
    }
}

Stats measure(const std::vector<Point>& points, double (*function)(double)) {
    Stats stats;
    for (const Point& point : points) {
        const double got = function(bit_pattern_to_double(point.input));
        record_point(&stats, point.input, point.expected, double_to_bit_pattern(got),
                     point.input & 0x7FFFFFFFFFFFFFFFull);
    }
    return stats;
}

Stats measure_pairs(const std::vector<Point2>& points, double (*function)(double, double)) {
    Stats stats;
    for (const Point2& point : points) {
        const double got =
            function(bit_pattern_to_double(point.first), bit_pattern_to_double(point.second));
        const std::uint64_t got_bits = double_to_bit_pattern(got);
        const bool argument_is_nan = is_nan_bits(point.first) || is_nan_bits(point.second);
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
        const std::uint64_t first_magnitude = point.first & 0x7FFFFFFFFFFFFFFFull;
        const std::uint64_t second_magnitude = point.second & 0x7FFFFFFFFFFFFFFFull;
        const std::uint64_t magnitude =
            first_magnitude > second_magnitude ? first_magnitude : second_magnitude;
        if (distance > stats.max_ulp) {
            stats.max_ulp = distance;
            stats.worst_input = point.first;
        }
        const int bucket = bucket_of(magnitude);
        ++stats.bucket_points[bucket];
        if (distance > stats.bucket_max[bucket]) {
            stats.bucket_max[bucket] = distance;
        }
    }
    return stats;
}

void check_stats(const char* name, const Stats& stats, std::size_t points,
                 const ulpgrad::fp64::ErrorBound* bounds, int declared_max_ulp,
                 long long expected_points, long long expected_nan_inputs,
                 long long expected_nan_outputs, bool bounded_domain = false) {
    SCOPED_TRACE(std::string(name) + ", golden points " + std::to_string(points));
    EXPECT_EQ(points, static_cast<std::size_t>(expected_points));
    EXPECT_EQ(stats.nan_inputs, expected_nan_inputs);
    EXPECT_EQ(stats.nan_outputs, expected_nan_outputs);
    EXPECT_EQ(stats.nan_mismatches, 0);
    EXPECT_EQ(stats.measured + stats.nan_inputs + stats.nan_outputs,
              static_cast<long long>(points));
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
    check_stats(name, stats, points.size(), bounds, declared_max_ulp, expected_points,
                expected_nan_inputs, expected_nan_outputs, bounded_domain);
}

void check_golden_pairs(const char* name, double (*function)(double, double),
                        const ulpgrad::fp64::ErrorBound* bounds, int declared_max_ulp,
                        long long expected_points, long long expected_nan_inputs,
                        long long expected_nan_outputs) {
    std::string error;
    const std::vector<Point2> points =
        read_golden_pairs(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference64/" + name + ".csv",
                          &error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_FALSE(points.empty());
    const Stats stats = measure_pairs(points, function);
    check_stats(name, stats, points.size(), bounds, declared_max_ulp, expected_points,
                expected_nan_inputs, expected_nan_outputs);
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

using ulpgrad::fp64::detail::inverse_trig_coeffs::pi;
using ulpgrad::fp64::detail::inverse_trig_coeffs::pi_over_four;
using ulpgrad::fp64::detail::inverse_trig_coeffs::pi_over_two_hi;
using ulpgrad::fp64::detail::inverse_trig_coeffs::three_pi_over_four;

}  // namespace

TEST(Fp64InverseTrig, AtanGoldenReferenceWithinDeclaredBoundAndBuckets) {
    check_golden("atan", &ulpgrad::fp64::atan, ulpgrad::fp64::atan_error_bounds,
                 ulpgrad::fp64::atan_max_ulp, 15456, 33, 0);
    EXPECT_EQ(ulpgrad::fp64::atan_max_ulp, 1);
}

TEST(Fp64InverseTrig, Atan2GoldenReferenceWithinDeclaredBoundAndBuckets) {
    check_golden_pairs("atan2", &ulpgrad::fp64::atan2, ulpgrad::fp64::atan2_error_bounds,
                       ulpgrad::fp64::atan2_max_ulp, 22668, 51, 0);
    EXPECT_EQ(ulpgrad::fp64::atan2_max_ulp, 2);
}

TEST(Fp64InverseTrig, AsinGoldenReferenceWithinDeclaredBoundAndBuckets) {
    check_golden("asin", &ulpgrad::fp64::asin, ulpgrad::fp64::asin_error_bounds,
                 ulpgrad::fp64::asin_max_ulp, 10188, 33, 39, true);
    EXPECT_EQ(ulpgrad::fp64::asin_max_ulp, 2);
}

TEST(Fp64InverseTrig, AcosGoldenReferenceWithinDeclaredBoundAndBuckets) {
    check_golden("acos", &ulpgrad::fp64::acos, ulpgrad::fp64::acos_error_bounds,
                 ulpgrad::fp64::acos_max_ulp, 10188, 33, 39, true);
    EXPECT_EQ(ulpgrad::fp64::acos_max_ulp, 1);
}

TEST(Fp64InverseTrig, AtanSpecialValuesPayloadsAndSmallArguments) {
    expect_bits(ulpgrad::fp64::atan(from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::fp64::atan(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::atan(from_bits(kPosInf)), bits_of(pi_over_two_hi));
    expect_bits(ulpgrad::fp64::atan(from_bits(kNegInf)),
                bits_of(-pi_over_two_hi));
    expect_bits(ulpgrad::fp64::atan(from_bits(0x7FF8000000000001ull)), 0x7FF8000000000001ull);
    expect_bits(ulpgrad::fp64::atan(from_bits(0xFFF123456789ABCDull)), 0xFFF123456789ABCDull);
    expect_bits(ulpgrad::fp64::atan(1.0), bits_of(pi_over_four));
    expect_bits(ulpgrad::fp64::atan(-1.0), bits_of(-pi_over_four));
    const double small = std::ldexp(1.0, -40);
    expect_bits(ulpgrad::fp64::atan(small), bits_of(small));
    expect_bits(ulpgrad::fp64::atan(-small), bits_of(-small));
    expect_bits(ulpgrad::fp64::atan(from_bits(1ull)), 1ull);
    EXPECT_EQ(bits_of(ulpgrad::fp64::atan(1.0e300)), bits_of(pi_over_two_hi));
    EXPECT_EQ(bits_of(ulpgrad::fp64::atan(-1.0e300)), bits_of(-pi_over_two_hi));
}

TEST(Fp64InverseTrig, AsinAndAcosBoundaryValues) {
    expect_bits(ulpgrad::fp64::asin(from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::fp64::asin(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::asin(1.0), bits_of(pi_over_two_hi));
    expect_bits(ulpgrad::fp64::asin(-1.0), bits_of(-pi_over_two_hi));
    expect_bits(ulpgrad::fp64::asin(from_bits(0x7FF0000000000001ull)), 0x7FF0000000000001ull);
    expect_bits(ulpgrad::fp64::asin(from_bits(kPosInf)), kQuietNan);
    expect_bits(ulpgrad::fp64::asin(from_bits(kNegInf)), kQuietNan);
    expect_bits(ulpgrad::fp64::asin(1.0000000000000002), kQuietNan);
    expect_bits(ulpgrad::fp64::acos(1.0), kPosZero);
    expect_bits(ulpgrad::fp64::acos(-1.0), bits_of(pi));
    expect_bits(ulpgrad::fp64::acos(from_bits(kPosZero)), bits_of(pi_over_two_hi));
    expect_bits(ulpgrad::fp64::acos(from_bits(kNegZero)), bits_of(pi_over_two_hi));
    expect_bits(ulpgrad::fp64::acos(from_bits(0xFFF123456789ABCDull)), 0xFFF123456789ABCDull);
    expect_bits(ulpgrad::fp64::acos(from_bits(kNegInf)), kQuietNan);
    expect_bits(ulpgrad::fp64::acos(-1.0000000000000002), kQuietNan);
    const double small = std::ldexp(1.0, -40);
    expect_bits(ulpgrad::fp64::asin(small), bits_of(small));
    expect_bits(ulpgrad::fp64::asin(-small), bits_of(-small));
    EXPECT_LE(ulp_distance64(ulpgrad::fp64::asin(0.5), 0.5235987755982989), 2ull);
    EXPECT_LE(ulp_distance64(ulpgrad::fp64::acos(0.5), 1.0471975511965979), 2ull);
}

TEST(Fp64InverseTrig, Atan2BoundariesAndPayloads) {
    expect_bits(ulpgrad::fp64::atan2(from_bits(kPosZero), from_bits(kOne)), kPosZero);
    expect_bits(ulpgrad::fp64::atan2(from_bits(kNegZero), from_bits(kOne)), kNegZero);
    expect_bits(ulpgrad::fp64::atan2(from_bits(kPosZero), from_bits(kMinusOne)), bits_of(pi));
    expect_bits(ulpgrad::fp64::atan2(from_bits(kNegZero), from_bits(kMinusOne)),
                bits_of(-pi));
    expect_bits(ulpgrad::fp64::atan2(from_bits(kOne), from_bits(kPosZero)),
                bits_of(pi_over_two_hi));
    expect_bits(ulpgrad::fp64::atan2(from_bits(kMinusOne), from_bits(kPosZero)),
                bits_of(-pi_over_two_hi));
    expect_bits(ulpgrad::fp64::atan2(from_bits(kPosInf), from_bits(kOne)),
                bits_of(pi_over_two_hi));
    expect_bits(ulpgrad::fp64::atan2(from_bits(kNegInf), from_bits(kOne)),
                bits_of(-pi_over_two_hi));
    expect_bits(ulpgrad::fp64::atan2(from_bits(kOne), from_bits(kPosInf)), kPosZero);
    expect_bits(ulpgrad::fp64::atan2(from_bits(kMinusOne), from_bits(kPosInf)), kNegZero);
    expect_bits(ulpgrad::fp64::atan2(from_bits(kOne), from_bits(kNegInf)), bits_of(pi));
    expect_bits(ulpgrad::fp64::atan2(from_bits(kMinusOne), from_bits(kNegInf)),
                bits_of(-pi));
    expect_bits(ulpgrad::fp64::atan2(from_bits(kPosInf), from_bits(kPosInf)),
                bits_of(pi_over_four));
    expect_bits(ulpgrad::fp64::atan2(from_bits(kNegInf), from_bits(kPosInf)),
                bits_of(-pi_over_four));
    expect_bits(ulpgrad::fp64::atan2(from_bits(kPosInf), from_bits(kNegInf)),
                bits_of(three_pi_over_four));
    expect_bits(ulpgrad::fp64::atan2(from_bits(kNegInf), from_bits(kNegInf)),
                bits_of(-three_pi_over_four));
    expect_bits(ulpgrad::fp64::atan2(from_bits(0x7FF8000000000001ull), from_bits(kOne)),
                0x7FF8000000000001ull);
    expect_bits(ulpgrad::fp64::atan2(from_bits(kOne), from_bits(0xFFF123456789ABCDull)),
                0xFFF123456789ABCDull);
    expect_bits(ulpgrad::fp64::atan2(from_bits(0x7FF8000000000001ull),
                                     from_bits(0xFFF123456789ABCDull)),
                0x7FF8000000000001ull);
    EXPECT_LE(ulp_distance64(ulpgrad::fp64::atan2(1.0, 1.0), pi_over_four), 1ull);
    EXPECT_LE(ulp_distance64(ulpgrad::fp64::atan2(-1.0, 1.0), -pi_over_four), 1ull);
    EXPECT_LE(ulp_distance64(ulpgrad::fp64::atan2(1.0, -1.0), three_pi_over_four), 1ull);
    EXPECT_LE(ulp_distance64(ulpgrad::fp64::atan2(-1.0, -1.0), -three_pi_over_four), 1ull);
}

TEST(Fp64InverseTrig, OddSymmetryOfAtanAndAsin) {
    const double values[] = {0.25, 1.0, 2.5, 1.0e6, 1.0e40};
    for (const double x : values) {
        expect_bits(ulpgrad::fp64::atan(-x), bits_of(ulpgrad::fp64::atan(x)) ^
                                                 0x8000000000000000ull);
    }
    const double asin_values[] = {0.25, 0.5, 0.9, 0.9999999999999999};
    for (const double x : asin_values) {
        expect_bits(ulpgrad::fp64::asin(-x), bits_of(ulpgrad::fp64::asin(x)) ^
                                                 0x8000000000000000ull);
    }
    expect_bits(ulpgrad::fp64::atan2(-2.0, 3.0), bits_of(ulpgrad::fp64::atan2(2.0, 3.0)) ^
                                                     0x8000000000000000ull);
    expect_bits(ulpgrad::fp64::atan2(2.0, -3.0), bits_of(ulpgrad::fp64::atan2(-2.0, -3.0)) ^
                                                     0x8000000000000000ull);
}
