#include <ulpgrad/fp64/detail/fp64_bits.h>
#include <ulpgrad/fp64/log.h>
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

constexpr int kBucketCount = ulpgrad::fp64::log2_error_bounds_count;
static_assert(ulpgrad::fp64::log10_error_bounds_count == kBucketCount,
              "log2 and log10 must be bucketed the same way");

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
                  const ulpgrad::fp64::ErrorBound* bounds, int declared_max_ulp) {
    std::string error;
    const std::vector<Point> points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference64/" + name + ".csv", &error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_FALSE(points.empty());

    const Stats stats = measure(points, function);
    SCOPED_TRACE(std::string(name) + ", golden points " + std::to_string(points.size()));
    EXPECT_EQ(points.size(), 24177u);
    EXPECT_EQ(stats.nan_inputs, 7);
    EXPECT_EQ(stats.nan_outputs, 2);
    EXPECT_EQ(stats.nan_mismatches, 0);
    EXPECT_EQ(stats.measured + stats.nan_inputs + stats.nan_outputs,
              static_cast<long long>(points.size()));
    EXPECT_LE(stats.max_ulp, static_cast<std::uint64_t>(declared_max_ulp))
        << "worst input 0x" << std::hex << stats.worst_input << std::dec << ", measured "
        << stats.max_ulp << " ULP against a declared " << declared_max_ulp;
    EXPECT_GT(stats.measured, 20000);
    EXPECT_GT(stats.exact, 15000);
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

double from_bits(std::uint64_t bits) { return bit_pattern_to_double(bits); }

std::uint64_t bits_of(double value) { return double_to_bit_pattern(value); }

void expect_bits(double actual, std::uint64_t expected) {
    EXPECT_EQ(bits_of(actual), expected)
        << "got 0x" << std::hex << bits_of(actual) << ", expected 0x" << expected << std::dec;
}

}  // namespace

TEST(Fp64Log2, GoldenReferenceWithinDeclaredBoundAndBuckets) {
    check_golden("log2", &ulpgrad::fp64::log2, ulpgrad::fp64::log2_error_bounds,
                 ulpgrad::fp64::log2_max_ulp);
    EXPECT_EQ(ulpgrad::fp64::log2_max_ulp, 1);
}

TEST(Fp64Log10, GoldenReferenceWithinDeclaredBoundAndBuckets) {
    check_golden("log10", &ulpgrad::fp64::log10, ulpgrad::fp64::log10_error_bounds,
                 ulpgrad::fp64::log10_max_ulp);
    EXPECT_EQ(ulpgrad::fp64::log10_max_ulp, 1);
}

TEST(Fp64LogScaled, SpecialValuesPayloadsAndInfinities) {
    expect_bits(ulpgrad::fp64::log2(from_bits(kPosZero)), bits_of(-INFINITY));
    expect_bits(ulpgrad::fp64::log2(from_bits(kNegZero)), bits_of(-INFINITY));
    expect_bits(ulpgrad::fp64::log2(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::fp64::log2(from_bits(kNegInf)), kQuietNan);
    expect_bits(ulpgrad::fp64::log2(-1.0), kQuietNan);
    expect_bits(ulpgrad::fp64::log2(from_bits(0x7FF8000000000001ull)), 0x7FF8000000000001ull);
    expect_bits(ulpgrad::fp64::log10(from_bits(kPosZero)), bits_of(-INFINITY));
    expect_bits(ulpgrad::fp64::log10(from_bits(kNegZero)), bits_of(-INFINITY));
    expect_bits(ulpgrad::fp64::log10(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::fp64::log10(from_bits(kNegInf)), kQuietNan);
    expect_bits(ulpgrad::fp64::log10(-1.0), kQuietNan);
    expect_bits(ulpgrad::fp64::log10(from_bits(0x7FF8000000000001ull)), 0x7FF8000000000001ull);
}

TEST(Fp64LogScaled, PowersOfTwoAreExactAndNearOneIsOrdered) {
    const int exponents[] = {-1074, -1022, -52, -1, 0, 1, 10, 52, 1023};
    for (const int exponent : exponents) {
        const double x = std::ldexp(1.0, exponent);
        expect_bits(ulpgrad::fp64::log2(x), bits_of(static_cast<double>(exponent)));
        if (exponent == 0) {
            expect_bits(ulpgrad::fp64::log10(x), kPosZero);
        }
    }
    EXPECT_LE(ulp_distance64(ulpgrad::fp64::log10(10.0), 1.0),
              static_cast<std::uint64_t>(ulpgrad::fp64::log10_max_ulp));
    EXPECT_LE(ulp_distance64(ulpgrad::fp64::log10(100.0), 2.0),
              static_cast<std::uint64_t>(ulpgrad::fp64::log10_max_ulp));
    EXPECT_LE(ulp_distance64(ulpgrad::fp64::log10(0.1), -1.0),
              static_cast<std::uint64_t>(ulpgrad::fp64::log10_max_ulp));

    double previous = -INFINITY;
    for (int i = -2000; i <= 2000; ++i) {
        const double x = 1.0 + i * 1.0e-12;
        const double got = ulpgrad::fp64::log2(x);
        EXPECT_GE(got, previous) << "log2 is not monotone at " << x;
        previous = got;
    }
}
