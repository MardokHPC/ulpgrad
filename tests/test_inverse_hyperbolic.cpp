#include <ulpgrad/detail/bits.h>
#include <ulpgrad/inverse_hyperbolic.h>
#include <ulpgrad/tables.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "reference_csv.h"

namespace {

// Same |x| split as tools/measurement.h: bucket 0 covers every magnitude below 1
// (subnormals included), bucket i covers [2^(i-1), 2^i), the last one open-ended.
constexpr int kBucketCount = ulpgrad::asinh_error_bounds_count;

static_assert(ulpgrad::acosh_error_bounds_count == kBucketCount,
              "acosh must be bucketed like asinh for one classifier to be valid");
static_assert(ulpgrad::atanh_error_bounds_count == kBucketCount,
              "atanh must be bucketed like asinh for one classifier to be valid");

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

void expect_golden_bounds(const char* name, float (*function)(float), int declared,
                          const ulpgrad::ErrorBound* bounds, bool expects_domain_nans) {
    std::string error;
    const std::vector<Point> points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference/" + name + ".csv", &error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_FALSE(points.empty());

    const Stats stats = measure(points, function);
    SCOPED_TRACE(std::string(name) + ", golden points " + std::to_string(points.size()));
    EXPECT_EQ(stats.nan_inputs, 3);
    EXPECT_EQ(stats.nan_mismatches, 0) << "a NaN must come back with its own payload, or the "
                                          "canonical quiet NaN for a domain result";
    if (expects_domain_nans) {
        EXPECT_GT(stats.nan_outputs, 0) << "the sample lost its out-of-domain arguments";
    } else {
        EXPECT_EQ(stats.nan_outputs, 0);
    }
    EXPECT_EQ(stats.measured,
              static_cast<long long>(points.size()) - stats.nan_inputs - stats.nan_outputs);
    EXPECT_LE(stats.max_ulp, static_cast<unsigned>(declared))
        << "worst input 0x" << std::hex << stats.worst_input << std::dec << " ("
        << bit_pattern_to_float(stats.worst_input) << "), measured " << stats.max_ulp
        << " ULP against a declared " << declared;
    EXPECT_GT(stats.measured, 5000);
    expect_bucket_counts_match(stats, bounds);
    for (int bucket = 0; bucket < kBucketCount; ++bucket) {
        EXPECT_LE(stats.bucket_max[bucket], static_cast<unsigned>(bounds[bucket].max_ulp))
            << "bucket " << bounds[bucket].range << " measured " << stats.bucket_max[bucket]
            << " ULP against a declared " << bounds[bucket].max_ulp;
    }
}

}  // namespace

TEST(Asinh, GoldenReferenceUlpIsWithinDeclaredBound) {
    expect_golden_bounds("asinh", &ulpgrad::asinh, ulpgrad::asinh_max_ulp,
                         ulpgrad::asinh_error_bounds, false);
}

TEST(Acosh, GoldenReferenceUlpIsWithinDeclaredBound) {
    expect_golden_bounds("acosh", &ulpgrad::acosh, ulpgrad::acosh_max_ulp,
                         ulpgrad::acosh_error_bounds, true);
}

TEST(Atanh, GoldenReferenceUlpIsWithinDeclaredBound) {
    expect_golden_bounds("atanh", &ulpgrad::atanh, ulpgrad::atanh_max_ulp,
                         ulpgrad::atanh_error_bounds, true);
}

TEST(InverseHyperbolic, AsinhIsOddAndAgreesWithBinary64) {
    const std::uint32_t samples[] = {0x00000001u, 0x39800000u, 0x3F000000u, 0x3F800000u,
                                     0x40000000u, 0x41200000u, 0x4F800000u, 0x5F000000u,
                                     0x7F7FFFFFu};
    for (const std::uint32_t bits : samples) {
        const float x = bit_pattern_to_float(bits);
        const float expected = static_cast<float>(std::asinh(static_cast<double>(x)));
        EXPECT_LE(ulp_distance(ulpgrad::asinh(x), expected),
                  static_cast<unsigned>(ulpgrad::asinh_max_ulp))
            << "x = 0x" << std::hex << bits;
        EXPECT_EQ(float_to_bit_pattern(ulpgrad::asinh(-x)),
                  float_to_bit_pattern(ulpgrad::asinh(x)) ^ 0x80000000u)
            << "x = 0x" << std::hex << bits;
    }
}

TEST(InverseHyperbolic, AcoshMatchesBinary64AboveOne) {
    const std::uint32_t samples[] = {0x3F800001u, 0x3FC00000u, 0x40000000u, 0x41200000u,
                                     0x42C80000u, 0x4F800000u, 0x5F000000u, 0x7F7FFFFFu};
    for (const std::uint32_t bits : samples) {
        const float x = bit_pattern_to_float(bits);
        const float expected = static_cast<float>(std::acosh(static_cast<double>(x)));
        EXPECT_LE(ulp_distance(ulpgrad::acosh(x), expected),
                  static_cast<unsigned>(ulpgrad::acosh_max_ulp))
            << "x = 0x" << std::hex << bits;
    }
}

TEST(InverseHyperbolic, AtanhIsOddAndAgreesWithBinary64InsideTheDomain) {
    const std::uint32_t samples[] = {0x00000001u, 0x39000000u, 0x3E800000u, 0x3F000000u,
                                     0x3F400000u, 0x3F700000u, 0x3F7FFFFFu};
    for (const std::uint32_t bits : samples) {
        const float x = bit_pattern_to_float(bits);
        const float expected = static_cast<float>(std::atanh(static_cast<double>(x)));
        EXPECT_LE(ulp_distance(ulpgrad::atanh(x), expected),
                  static_cast<unsigned>(ulpgrad::atanh_max_ulp))
            << "x = 0x" << std::hex << bits;
        EXPECT_EQ(float_to_bit_pattern(ulpgrad::atanh(-x)),
                  float_to_bit_pattern(ulpgrad::atanh(x)) ^ 0x80000000u)
            << "x = 0x" << std::hex << bits;
    }
}
