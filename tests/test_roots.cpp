#include <ulpgrad/detail/bits.h>
#include <ulpgrad/roots.h>
#include <ulpgrad/tables.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "reference_csv.h"

namespace {

// Same |x| split as tools/measurement.h: bucket i covers [2^(i-1), 2^i),
// bucket 0 covers every subnormal magnitude, the last one is open-ended.
constexpr int kBucketCount = ulpgrad::sqrt_error_bounds_count;

static_assert(ulpgrad::cbrt_error_bounds_count == kBucketCount,
              "sqrt and cbrt must be bucketed the same way for one classifier to be valid");

using ulpgrad::detail::bit_pattern_to_float;
using ulpgrad::detail::float_to_bit_pattern;
using ulpgrad::detail::ulp_distance;

int bucket_of(std::uint32_t bits) {
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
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
    long long nan_outputs = 0;
    long long nan_mismatches = 0;
    unsigned bucket_max[kBucketCount] = {};
    long long bucket_points[kBucketCount] = {};
};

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
        const float x = bit_pattern_to_float(point.input);
        const float got = function(x);
        const std::uint32_t got_bits = float_to_bit_pattern(got);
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
        const unsigned distance = ulp_distance(got, bit_pattern_to_float(point.expected));
        ++stats.measured;
        if (distance > stats.max_ulp) {
            stats.max_ulp = distance;
            stats.worst_input = point.input;
        }
        const int bucket = bucket_of(point.input);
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

std::uint32_t next_random(std::uint32_t* state) {
    *state = *state * 1664525u + 1013904223u;
    return *state;
}

}  // namespace

// ----------------------------------------------------------------------------- //
// Sqrt
// ----------------------------------------------------------------------------- //

TEST(Sqrt, GoldenReferenceIsCorrectlyRounded) {
    std::string error;
    const std::vector<Point> points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference/sqrt.csv", &error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_FALSE(points.empty());

    const Stats stats = measure(points, &ulpgrad::sqrt);
    SCOPED_TRACE("golden points: " + std::to_string(points.size()));
    EXPECT_EQ(stats.nan_inputs, 3);
    EXPECT_GT(stats.nan_outputs, 0) << "no negative argument was measured";
    EXPECT_EQ(stats.nan_mismatches, 0) << "NaN results must be bit-identical to the reference";
    EXPECT_LE(stats.max_ulp, static_cast<unsigned>(ulpgrad::sqrt_max_ulp))
        << "worst input 0x" << std::hex << stats.worst_input << std::dec << ", measured "
        << stats.max_ulp << " ULP against a declared " << ulpgrad::sqrt_max_ulp;
    EXPECT_GT(stats.measured, 5000);
}

TEST(Sqrt, GoldenReferenceUlpIsWithinTheDeclaredBoundOfEveryBucket) {
    std::string error;
    const std::vector<Point> points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference/sqrt.csv", &error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_FALSE(points.empty());

    const Stats stats = measure(points, &ulpgrad::sqrt);
    expect_bucket_counts_match(stats, ulpgrad::sqrt_error_bounds);
    for (int bucket = 0; bucket < kBucketCount; ++bucket) {
        const ulpgrad::ErrorBound& bound = ulpgrad::sqrt_error_bounds[bucket];
        EXPECT_GT(bound.points, 0) << "bucket " << bound.range << " measured nothing";
        EXPECT_LE(stats.bucket_max[bucket], static_cast<unsigned>(bound.max_ulp))
            << "bucket " << bound.range << " measured " << stats.bucket_max[bucket]
            << " ULP against a declared " << bound.max_ulp;
    }
}

TEST(Sqrt, EveryExponentFieldStaysWithinTheBound) {
    constexpr std::uint32_t kStride = 2048;
    unsigned worst = 0;
    std::uint32_t worst_bits = 0;
    long long seen = 0;
    for (std::uint32_t field = 1u; field < 0xFFu; ++field) {
        for (std::uint32_t fraction = 0u; fraction < 0x00800000u; fraction += kStride) {
            const std::uint32_t bits = (field << 23) | fraction;
            const float x = bit_pattern_to_float(bits);
            const float expected = static_cast<float>(std::sqrt(static_cast<double>(x)));
            const unsigned distance = ulp_distance(ulpgrad::sqrt(x), expected);
            ++seen;
            if (distance > worst) {
                worst = distance;
                worst_bits = bits;
            }
        }
    }
    EXPECT_GT(seen, 1000000);
    EXPECT_LE(worst, static_cast<unsigned>(ulpgrad::sqrt_max_ulp))
        << "worst input 0x" << std::hex << worst_bits << std::dec << ", measured " << worst
        << " ULP against a declared " << ulpgrad::sqrt_max_ulp;
}

TEST(Sqrt, SubnormalArgumentsStayWithinTheBound) {
    std::uint32_t state = 0x5EED1234u;
    unsigned worst = 0;
    std::uint32_t worst_bits = 0;
    for (int i = 0; i < 200000; ++i) {
        const std::uint32_t magnitude = (next_random(&state) & 0x007FFFFFu) | 1u;
        const float x = bit_pattern_to_float(magnitude);
        const float expected = static_cast<float>(std::sqrt(static_cast<double>(x)));
        const unsigned distance = ulp_distance(ulpgrad::sqrt(x), expected);
        if (distance > worst) {
            worst = distance;
            worst_bits = magnitude;
        }
    }
    EXPECT_LE(worst, static_cast<unsigned>(ulpgrad::sqrt_max_ulp))
        << "worst input 0x" << std::hex << worst_bits << std::dec << ", measured " << worst
        << " ULP against a declared " << ulpgrad::sqrt_max_ulp;
}

// ----------------------------------------------------------------------------- //
// Cbrt
// ----------------------------------------------------------------------------- //

TEST(Cbrt, GoldenReferenceUlpIsWithinDeclaredBound) {
    std::string error;
    const std::vector<Point> points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference/cbrt.csv", &error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_FALSE(points.empty());

    const Stats stats = measure(points, &ulpgrad::cbrt);
    SCOPED_TRACE("golden points: " + std::to_string(points.size()));
    EXPECT_EQ(stats.nan_inputs, 3);
    EXPECT_EQ(stats.nan_outputs, 0);
    EXPECT_EQ(stats.nan_mismatches, 0) << "a NaN must come back with its own payload";
    EXPECT_LE(stats.max_ulp, static_cast<unsigned>(ulpgrad::cbrt_max_ulp))
        << "worst input 0x" << std::hex << stats.worst_input << std::dec << " ("
        << bit_pattern_to_float(stats.worst_input) << "), measured " << stats.max_ulp
        << " ULP against a declared " << ulpgrad::cbrt_max_ulp;
    EXPECT_GT(stats.measured, 5000);
}

TEST(Cbrt, GoldenReferenceUlpIsWithinTheDeclaredBoundOfEveryBucket) {
    std::string error;
    const std::vector<Point> points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference/cbrt.csv", &error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_FALSE(points.empty());

    const Stats stats = measure(points, &ulpgrad::cbrt);
    expect_bucket_counts_match(stats, ulpgrad::cbrt_error_bounds);
    for (int bucket = 0; bucket < kBucketCount; ++bucket) {
        const ulpgrad::ErrorBound& bound = ulpgrad::cbrt_error_bounds[bucket];
        EXPECT_GT(bound.points, 0) << "bucket " << bound.range << " measured nothing";
        EXPECT_LE(stats.bucket_max[bucket], static_cast<unsigned>(bound.max_ulp))
            << "bucket " << bound.range << " measured " << stats.bucket_max[bucket]
            << " ULP against a declared " << bound.max_ulp;
    }
}

TEST(Cbrt, EveryExponentFieldStaysWithinTheBound) {
    constexpr std::uint32_t kStride = 2048;
    unsigned worst = 0;
    std::uint32_t worst_bits = 0;
    long long seen = 0;
    for (std::uint32_t field = 1u; field < 0xFFu; ++field) {
        for (std::uint32_t fraction = 0u; fraction < 0x00800000u; fraction += kStride) {
            const std::uint32_t bits = (field << 23) | fraction;
            const float x = bit_pattern_to_float(bits);
            const float expected = static_cast<float>(std::cbrt(static_cast<double>(x)));
            const unsigned distance = ulp_distance(ulpgrad::cbrt(x), expected);
            ++seen;
            if (distance > worst) {
                worst = distance;
                worst_bits = bits;
            }
        }
    }
    EXPECT_GT(seen, 1000000);
    EXPECT_LE(worst, static_cast<unsigned>(ulpgrad::cbrt_max_ulp))
        << "worst input 0x" << std::hex << worst_bits << std::dec << ", measured " << worst
        << " ULP against a declared " << ulpgrad::cbrt_max_ulp;
}

TEST(Cbrt, SubnormalArgumentsAreNormalAndWithinTheBound) {
    std::uint32_t state = 0x5EED1234u;
    unsigned worst = 0;
    std::uint32_t worst_bits = 0;
    for (int i = 0; i < 200000; ++i) {
        const std::uint32_t magnitude = (next_random(&state) & 0x007FFFFFu) | 1u;
        const std::uint32_t sign = (next_random(&state) & 1u) != 0u ? 0x80000000u : 0u;
        const float x = bit_pattern_to_float(magnitude | sign);
        const float expected = static_cast<float>(std::cbrt(static_cast<double>(x)));
        const float got = ulpgrad::cbrt(x);
        const unsigned distance = ulp_distance(got, expected);
        if (distance > worst) {
            worst = distance;
            worst_bits = magnitude | sign;
        }
        EXPECT_NE(float_to_bit_pattern(got) & 0x7F800000u, 0u)
            << "a cbrt result must never be zero or subnormal: input 0x" << std::hex << magnitude;
    }
    EXPECT_LE(worst, static_cast<unsigned>(ulpgrad::cbrt_max_ulp))
        << "worst input 0x" << std::hex << worst_bits << std::dec << ", measured " << worst
        << " ULP against a declared " << ulpgrad::cbrt_max_ulp;
}

TEST(Cbrt, IsOddAndAgreesWithBinary64) {
    const std::uint32_t samples[] = {0x00000001u, 0x39000000u, 0x3F800000u, 0x40000000u,
                                     0x41000000u, 0x43000000u, 0x4B800000u, 0x5F000000u,
                                     0x7F7FFFFFu};
    for (const std::uint32_t bits : samples) {
        const float x = bit_pattern_to_float(bits);
        const float expected = static_cast<float>(std::cbrt(static_cast<double>(x)));
        EXPECT_LE(ulp_distance(ulpgrad::cbrt(x), expected),
                  static_cast<unsigned>(ulpgrad::cbrt_max_ulp))
            << "x = 0x" << std::hex << bits;
        EXPECT_EQ(float_to_bit_pattern(ulpgrad::cbrt(-x)),
                  float_to_bit_pattern(ulpgrad::cbrt(x)) ^ 0x80000000u)
            << "x = 0x" << std::hex << bits;
    }
}
