#include <ulpgrad/gelu.h>
#include <ulpgrad/tables.h>
#include <ulpgrad/detail/bits.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "reference_csv.h"

namespace {

// Same |x| split as tools/measure_bounds.cpp: bucket i covers [2^(i-1), 2^i),
// bucket 0 also covers every subnormal magnitude, and the last bucket is
// open-ended. The counts below are compared with the declared table, so a
// classifier that disagreed with the tool's would fail on arithmetic, not on a
// comment nobody reads.
constexpr int kBucketCount = ulpgrad::gelu_tanh_error_bounds_count;

int bucket_of(float x) {
    const std::uint32_t magnitude = ulpgrad::detail::float_to_bit_pattern(x) & 0x7FFFFFFFu;
    const std::uint32_t field = magnitude >> 23;
    if (field == 0xFFu) {
        return kBucketCount - 1;
    }
    const int exponent = static_cast<int>(field) - 127;
    if (exponent < 0) {
        return 0;
    }
    const int index = exponent + 1;
    return index < kBucketCount ? index : kBucketCount - 1;
}

bool is_nan_bits(std::uint32_t bits) {
    return (bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u;
}

struct Point {
    std::uint32_t input;
    std::uint32_t expected;
};

struct Stats {
    unsigned max_ulp = 0;
    std::uint32_t worst_input = 0;
    long long measured = 0;
    long long nan_inputs = 0;
    long long nan_mismatches = 0;
    unsigned bucket_max[kBucketCount] = {};
    long long bucket_points[kBucketCount] = {};
};

// Reads a golden file through tools/reference_csv.h, the one reader of the format.
// These suites compare one argument against one result, so a file that declares
// anything else is refused here instead of being read as if it were single-valued.
std::vector<Point> read_golden(const std::string& path, std::string* error) {
    ulpgrad_reference::File file;
    std::vector<Point> points;
    if (!ulpgrad_reference::read(path, &file, error)) {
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

Stats measure(const std::vector<Point>& points, float (*function)(float)) {
    Stats stats;
    for (const Point& point : points) {
        const float x = ulpgrad::detail::bit_pattern_to_float(point.input);
        const float got = function(x);
        if (is_nan_bits(point.input)) {
            ++stats.nan_inputs;
            if (ulpgrad::detail::float_to_bit_pattern(got) != point.expected) {
                ++stats.nan_mismatches;
            }
            continue;
        }
        const unsigned distance = ulpgrad::detail::ulp_distance(
            got, ulpgrad::detail::bit_pattern_to_float(point.expected));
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

void expect_bucket_counts_match(const Stats& stats, const ulpgrad::ErrorBound* bounds) {
    for (int bucket = 0; bucket < kBucketCount; ++bucket) {
        EXPECT_EQ(stats.bucket_points[bucket], bounds[bucket].points)
            << "bucket " << bounds[bucket].range
            << ": the test and tools/measure_bounds.cpp disagree on which points land here";
    }
}

std::vector<Point> golden_or_die() {
    std::string error;
    const std::vector<Point> points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference/gelu_tanh.csv", &error);
    EXPECT_TRUE(error.empty()) << error << " (the golden reference is committed: regenerate it "
                                          "with experiments/m3_fit/gen_golden.py)";
    EXPECT_FALSE(points.empty());
    return points;
}

}  // namespace

// ----------------------------------------------------------------------------- //
// Gelu tanh-approximation
// ----------------------------------------------------------------------------- //

TEST(GeluTanh, GoldenReferenceUlpIsWithinDeclaredBound) {
    const std::vector<Point> points = golden_or_die();
    if (points.empty()) {
        return;
    }

    const Stats stats = measure(points, &ulpgrad::gelu_tanh);
    SCOPED_TRACE("golden points: " + std::to_string(points.size()));
    EXPECT_EQ(stats.nan_inputs, 3);
    EXPECT_EQ(stats.nan_mismatches, 0) << "a NaN input must come back with its own payload";
    EXPECT_LE(stats.max_ulp, static_cast<unsigned>(ulpgrad::gelu_tanh_max_ulp))
        << "worst input 0x" << std::hex << stats.worst_input << std::dec << " ("
        << ulpgrad::detail::bit_pattern_to_float(stats.worst_input) << "), measured "
        << stats.max_ulp << " ULP against a declared " << ulpgrad::gelu_tanh_max_ulp;
    // A test that measures nothing is a bug, not a pass.
    EXPECT_GT(stats.measured, 5000);
}

TEST(GeluTanh, GoldenReferenceUlpIsWithinTheDeclaredBoundOfEveryBucket) {
    const std::vector<Point> points = golden_or_die();
    if (points.empty()) {
        return;
    }

    const Stats stats = measure(points, &ulpgrad::gelu_tanh);
    expect_bucket_counts_match(stats, ulpgrad::gelu_tanh_error_bounds);
    for (int bucket = 0; bucket < kBucketCount; ++bucket) {
        const ulpgrad::ErrorBound& bound = ulpgrad::gelu_tanh_error_bounds[bucket];
        EXPECT_GT(bound.points, 0) << "bucket " << bound.range << " measured nothing";
        EXPECT_LE(stats.bucket_max[bucket], static_cast<unsigned>(bound.max_ulp))
            << "bucket " << bound.range << " measured " << stats.bucket_max[bucket]
            << " ULP against a declared " << bound.max_ulp;
    }
}

TEST(GeluTanh, IsNonDecreasingAndBoundedByXForNonNegativeArguments) {
    // On x >= 0 the exact function is increasing and lies in [0, x]: sigma(2z) is
    // in [0.5, 1), so g(x) = x*sigma(2z) is at most x and at least x/2 there.
    // The two bounds catch a wrong branch or a sign error that the golden sample
    // could in principle miss.
    float previous = ulpgrad::gelu_tanh(0.0f);
    for (float x = 0.0f; x <= 20.0f; x += 0.25f) {
        const float value = ulpgrad::gelu_tanh(x);
        EXPECT_GE(value, previous) << "x = " << x;
        EXPECT_GE(value, 0.0f) << "x = " << x;
        EXPECT_LE(value, x) << "x = " << x;
        previous = value;
    }
}

TEST(GeluTanh, NegativeTailApproachesZeroFromBelow) {
    // g is not monotone on the whole line: it has a minimum near x = -0.75 and it
    // approaches 0 from below as x falls. On the tail (x <= -5) it is monotone
    // decreasing in x, every value is below zero, and the last step is a negative
    // zero: the result underflows there, and the sign has to survive it.
    const std::uint32_t negative_zero = 0x80000000u;
    EXPECT_EQ(ulpgrad::detail::float_to_bit_pattern(ulpgrad::gelu_tanh(-12.0f)), negative_zero);

    float previous = ulpgrad::gelu_tanh(-12.0f);
    for (float x = -12.0f; x <= -5.0f; x += 0.005f) {
        const float value = ulpgrad::gelu_tanh(x);
        EXPECT_LE(value, 0.0f) << "x = " << x;
        EXPECT_LE(value, previous) << "x = " << x << ": the tail must not turn back up";
        previous = value;
    }
    // Just above the cut the answer is a few 1e-8 in magnitude, still negative and
    // still below the first tail value: the branch boundary is not a jump.
    EXPECT_LT(ulpgrad::gelu_tanh(-5.01462030f), -1.9e-7f);
    EXPECT_GT(ulpgrad::gelu_tanh(-5.01462030f), -2.3e-7f);
}
