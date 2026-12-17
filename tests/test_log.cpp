#include <ulpgrad/log.h>
#include <ulpgrad/tables.h>
#include <ulpgrad/detail/bits.h>

#include <gtest/gtest.h>

#include <cmath>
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
constexpr int kBucketCount = ulpgrad::log_error_bounds_count;

static_assert(ulpgrad::log2_error_bounds_count == kBucketCount,
              "both logarithms must be bucketed the same way for one classifier to be valid");
static_assert(ulpgrad::log1p_error_bounds_count == kBucketCount,
              "log1p must be bucketed the same way too");
static_assert(ulpgrad::log10_error_bounds_count == kBucketCount,
              "log10 must be bucketed the same way too");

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

constexpr std::uint32_t kPosZero = 0x00000000u;
constexpr std::uint32_t kNegZero = 0x80000000u;
constexpr std::uint32_t kPosInf = 0x7F800000u;
constexpr std::uint32_t kNegInf = 0xFF800000u;
constexpr std::uint32_t kQuietNan = 0x7FC00000u;
constexpr std::uint32_t kOne = 0x3F800000u;

float from_bits(std::uint32_t bits) { return ulpgrad::detail::bit_pattern_to_float(bits); }

void expect_bits(float actual, std::uint32_t expected) {
    EXPECT_EQ(ulpgrad::detail::float_to_bit_pattern(actual), expected);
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

// Mirrors tools/measure_bounds.cpp: a NaN at either end of the comparison is
// checked on the payload, because `log(-1)` has no ULP distance to anything.
Stats measure(const std::vector<Point>& points, float (*function)(float)) {
    Stats stats;
    for (const Point& point : points) {
        const float x = ulpgrad::detail::bit_pattern_to_float(point.input);
        const float got = function(x);
        const std::uint32_t got_bits = ulpgrad::detail::float_to_bit_pattern(got);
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

// One golden file, two assertions: the overall bound and the per-bucket bound.
void expect_golden_bounds(const char* name, float (*function)(float), int declared,
                          const ulpgrad::ErrorBound* bounds) {
    std::string error;
    const std::vector<Point> points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference/" + name + ".csv", &error);
    ASSERT_TRUE(error.empty()) << error << " (the golden reference is committed: regenerate it "
                                          "with experiments/m3_fit/gen_golden.py)";
    ASSERT_FALSE(points.empty());

    const Stats stats = measure(points, function);
    SCOPED_TRACE(std::string("golden points: ") + std::to_string(points.size()));
    EXPECT_EQ(stats.nan_inputs, 3);
    EXPECT_EQ(stats.nan_mismatches, 0) << "a NaN result must match the reference pattern exactly";
    EXPECT_LE(stats.max_ulp, static_cast<unsigned>(declared))
        << "worst input 0x" << std::hex << stats.worst_input << std::dec << " ("
        << ulpgrad::detail::bit_pattern_to_float(stats.worst_input) << "), measured "
        << stats.max_ulp << " ULP against a declared " << declared;
    // A test that measures nothing is a bug, not a pass.
    EXPECT_GT(stats.measured, 5000);

    expect_bucket_counts_match(stats, bounds);
    for (int bucket = 0; bucket < kBucketCount; ++bucket) {
        EXPECT_LE(stats.bucket_max[bucket], static_cast<unsigned>(bounds[bucket].max_ulp))
            << "bucket " << bounds[bucket].range << " measured " << stats.bucket_max[bucket]
            << " ULP against a declared " << bounds[bucket].max_ulp;
    }
}

}  // namespace

// ----------------------------------------------------------------------------- //
// Log
// ----------------------------------------------------------------------------- //

TEST(Log, GoldenReferenceUlpIsWithinDeclaredBound) {
    expect_golden_bounds("log", &ulpgrad::log, ulpgrad::log_max_ulp, ulpgrad::log_error_bounds);
}

TEST(Log, NegativeArgumentsProduceTheCanonicalNan) {
    // The golden sample carries them as NaN outputs; this pins the payload the
    // header promises, which the ULP metric alone cannot check.
    std::string error;
    const std::vector<Point> points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference/log.csv", &error);
    ASSERT_TRUE(error.empty()) << error;
    const Stats stats = measure(points, &ulpgrad::log);
    EXPECT_GT(stats.nan_outputs, 200) << "the sample lost its negative arguments";
}

// ----------------------------------------------------------------------------- //
// Log2
// ----------------------------------------------------------------------------- //

TEST(Log2, GoldenReferenceUlpIsWithinDeclaredBound) {
    expect_golden_bounds("log2", &ulpgrad::log2, ulpgrad::log2_max_ulp,
                         ulpgrad::log2_error_bounds);
}

TEST(Log2, PowersOfTwoAreExactlyRepresentable) {
    // The separate fit exists for this: `log2(2^k) == k` exactly, and `log(x) *
    // log2(e)` loses that on most of them.
    for (int exponent = -149; exponent <= 127; ++exponent) {
        const float x = std::ldexp(1.0f, exponent);
        const float expected = static_cast<float>(exponent);
        EXPECT_EQ(ulpgrad::detail::ulp_distance(ulpgrad::log2(x), expected), 0u)
            << "log2(2^" << exponent << ") = " << ulpgrad::log2(x);
    }
}

// ----------------------------------------------------------------------------- //
// Log10
// ----------------------------------------------------------------------------- //

TEST(Log10, GoldenReferenceUlpIsWithinDeclaredBound) {
    expect_golden_bounds("log10", &ulpgrad::log10, ulpgrad::log10_max_ulp,
                         ulpgrad::log10_error_bounds);
}

TEST(Log10, DomainEdgesAndPowersOfTen) {
    expect_bits(ulpgrad::log10(0.0f), kNegInf);
    expect_bits(ulpgrad::log10(from_bits(kNegZero)), kNegInf);
    expect_bits(ulpgrad::log10(1.0f), kPosZero);
    expect_bits(ulpgrad::log10(-1.0f), kQuietNan);
    expect_bits(ulpgrad::log10(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::log10(from_bits(kNegInf)), kQuietNan);
    expect_bits(ulpgrad::log10(10.0f), kOne);
    expect_bits(ulpgrad::log10(100.0f), 0x40000000u);  // 2
    for (int exponent = -44; exponent <= 38; ++exponent) {
        const float x = static_cast<float>(std::pow(10.0, exponent));
        if (x == 0.0f || !std::isfinite(x)) {
            continue;
        }
        const float expected = static_cast<float>(std::log10(static_cast<double>(x)));
        EXPECT_LE(ulpgrad::detail::ulp_distance(ulpgrad::log10(x), expected),
                  static_cast<unsigned>(ulpgrad::log10_max_ulp))
            << "x = " << x;
    }
}

// ----------------------------------------------------------------------------- //
// Log1p
// ----------------------------------------------------------------------------- //

TEST(Log1p, GoldenReferenceUlpIsWithinDeclaredBound) {
    expect_golden_bounds("log1p", &ulpgrad::log1p, ulpgrad::log1p_max_ulp,
                         ulpgrad::log1p_error_bounds);
}

TEST(Log1p, SmallArgumentsAreReturnedExactly) {
    // The whole point of the function: log(1 + x) loses every bit of x below
    // 2^-24, and log1p must not. The guard is at 2^-25, so this walks every
    // binade from there down, plus the subnormals, where the answer is x itself.
    for (int exponent = -25; exponent >= -149; --exponent) {
        const float x = std::ldexp(1.0f, exponent);
        EXPECT_EQ(ulpgrad::detail::ulp_distance(ulpgrad::log1p(x), x), 0u)
            << "log1p(2^" << exponent << ") moved";
        EXPECT_EQ(ulpgrad::detail::ulp_distance(ulpgrad::log1p(-x), -x), 0u)
            << "log1p(-2^" << exponent << ") moved";
    }
}
