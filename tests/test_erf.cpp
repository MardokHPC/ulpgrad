#include <ulpgrad/erf.h>
#include <ulpgrad/tables.h>
#include <ulpgrad/detail/bits.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {

// Same |x| split as tools/measure_bounds.cpp: bucket i covers [2^(i-1), 2^i),
// bucket 0 also covers every subnormal magnitude, and the last bucket is
// open-ended. The counts below are compared with the declared table, so a
// classifier that disagreed with the tool's would fail on arithmetic, not on a
// comment nobody reads.
constexpr int kBucketCount = ulpgrad::erf_error_bounds_count;

static_assert(ulpgrad::erfc_error_bounds_count == kBucketCount,
              "both functions must be bucketed the same way for one classifier to be valid");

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

// Hex field parser that cannot throw and rejects trailing garbage: the golden
// file is committed data, and a typo in it has to be reported, not crash.
bool parse_hex(const std::string& text, std::uint32_t* value) {
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(text.c_str(), &end, 16);
    if (end == text.c_str() || *end != '\0' || parsed > 0xFFFFFFFFul) {
        return false;
    }
    *value = static_cast<std::uint32_t>(parsed);
    return true;
}

struct Stats {
    unsigned max_ulp = 0;
    std::uint32_t worst_input = 0;
    long long measured = 0;
    long long nan_inputs = 0;
    long long nan_mismatches = 0;
    unsigned bucket_max[kBucketCount] = {};
    long long bucket_points[kBucketCount] = {};
};

// Reads a golden file. A missing or malformed file sets `error` and returns an
// empty vector: the caller turns that into a failure, never into a skip.
std::vector<Point> read_golden(const std::string& path, std::string* error) {
    std::vector<Point> points;
    std::ifstream stream(path);
    if (!stream) {
        *error = "cannot open the golden reference " + path;
        return points;
    }
    std::string line;
    while (std::getline(stream, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty() || line[0] == '#') {
            continue;
        }
        const std::size_t comma = line.find(',');
        std::uint32_t input = 0;
        std::uint32_t expected = 0;
        if (comma == std::string::npos || !parse_hex(line.substr(0, comma), &input) ||
            !parse_hex(line.substr(comma + 1), &expected)) {
            *error = "malformed record '" + line + "' in " + path;
            return std::vector<Point>();
        }
        points.push_back(Point{input, expected});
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

struct FunctionUnderTest {
    const char* name;
    float (*evaluate)(float);
    unsigned declared;
    const ulpgrad::ErrorBound* bounds;
};

const FunctionUnderTest kFunctions[] = {
    {"erf", &ulpgrad::erf, static_cast<unsigned>(ulpgrad::erf_max_ulp),
     ulpgrad::erf_error_bounds},
    {"erfc", &ulpgrad::erfc, static_cast<unsigned>(ulpgrad::erfc_max_ulp),
     ulpgrad::erfc_error_bounds},
};

std::vector<Point> golden_or_die(const std::string& name) {
    std::string error;
    const std::vector<Point> points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference/" + name + ".csv", &error);
    EXPECT_TRUE(error.empty()) << error << " (the golden reference is committed: regenerate it "
                                          "with experiments/m3_fit/gen_golden.py)";
    EXPECT_FALSE(points.empty());
    return points;
}

float from_bits(std::uint32_t bits) { return ulpgrad::detail::bit_pattern_to_float(bits); }

std::uint32_t bits_of(float value) { return ulpgrad::detail::float_to_bit_pattern(value); }

}  // namespace

// ----------------------------------------------------------------------------- //
// Golden reference, per function and per bucket
// ----------------------------------------------------------------------------- //

TEST(ErfErfc, GoldenReferenceUlpIsWithinTheDeclaredBound) {
    for (const FunctionUnderTest& function : kFunctions) {
        SCOPED_TRACE(function.name);
        const std::vector<Point> points = golden_or_die(function.name);
        if (points.empty()) {
            continue;
        }
        const Stats stats = measure(points, function.evaluate);
        SCOPED_TRACE("golden points: " + std::to_string(points.size()));
        EXPECT_EQ(stats.nan_inputs, 3);
        EXPECT_EQ(stats.nan_mismatches, 0) << "a NaN input must come back with its own payload";
        EXPECT_LE(stats.max_ulp, function.declared)
            << "worst input 0x" << std::hex << stats.worst_input << std::dec << " ("
            << ulpgrad::detail::bit_pattern_to_float(stats.worst_input) << "), measured "
            << stats.max_ulp << " ULP against a declared " << function.declared;
        // A test that measures nothing is a bug, not a pass.
        EXPECT_GT(stats.measured, 9000);
    }
}

TEST(ErfErfc, GoldenReferenceUlpIsWithinTheDeclaredBoundOfEveryBucket) {
    for (const FunctionUnderTest& function : kFunctions) {
        SCOPED_TRACE(function.name);
        const std::vector<Point> points = golden_or_die(function.name);
        if (points.empty()) {
            continue;
        }
        const Stats stats = measure(points, function.evaluate);
        expect_bucket_counts_match(stats, function.bounds);
        for (int bucket = 0; bucket < kBucketCount; ++bucket) {
            const ulpgrad::ErrorBound& bound = function.bounds[bucket];
            EXPECT_GT(bound.points, 0) << "bucket " << bound.range << " measured nothing";
            EXPECT_LE(stats.bucket_max[bucket], static_cast<unsigned>(bound.max_ulp))
                << "bucket " << bound.range << " measured " << stats.bucket_max[bucket]
                << " ULP against a declared " << bound.max_ulp;
        }
    }
}

// ----------------------------------------------------------------------------- //
// Shape of the two functions
// ----------------------------------------------------------------------------- //

TEST(Erf, IsOddToTheBitAndNonDecreasing) {
    // The parity is structural: the polynomial branch is x*P(x^2), whose product
    // rounds symmetrically, and the upper branch takes the magnitude and applies
    // the sign afterwards. A test on values would miss a sign that only exists in
    // the pattern, so this compares patterns.
    for (float x = 0.0f; x <= 4.0f; x += 0.001f) {
        EXPECT_EQ(bits_of(ulpgrad::erf(-x)), bits_of(-ulpgrad::erf(x)))
            << "x = " << x;
    }
    float previous = ulpgrad::erf(-4.0f);
    for (float x = -4.0f; x <= 4.0f; x += 0.0005f) {
        const float value = ulpgrad::erf(x);
        EXPECT_LE(previous, value) << "x = " << x << ": erf must not decrease";
        previous = value;
    }
}

TEST(Erfc, IsNonIncreasingAcrossEveryRangeIncludingTheSubnormalTail) {
    // The tail is where a wrong hi+lo shows up as a value that turns back up, and
    // where consecutive float32 inputs share a subnormal result, so the check is
    // non-strict by construction.
    float previous = ulpgrad::erfc(-4.0f);
    for (float x = -4.0f; x <= 10.06f; x += 0.0005f) {
        const float value = ulpgrad::erfc(x);
        EXPECT_LE(value, previous) << "x = " << x << ": erfc must not increase";
        EXPECT_GE(value, 0.0f) << "x = " << x;
        EXPECT_LE(value, 2.0f) << "x = " << x;
        previous = value;
    }
}

TEST(Erfc, DoesNotPayTheComplementWhereItWouldCancel) {
    // erfc(2) is 0.00468: computing it as 1 - erf(2) would subtract two numbers
    // that agree in eight bits, and one ULP of erf would land as ~107 ULP here.
    // This spot check fails loudly if the header ever takes that shortcut, while
    // the golden reference catches it anyway on every point.
    const float x = 2.0f;
    const float got = ulpgrad::erfc(x);
    const float reference = 0.00467773498f;
    EXPECT_LE(ulpgrad::detail::ulp_distance(got, reference),
              static_cast<unsigned>(ulpgrad::erfc_max_ulp))
        << "erfc(2) = " << got;

    // The identity is still the contract, just not the implementation: the two
    // bounds add, because both approximations are wrong by at most their own.
    const unsigned sum_bound =
        static_cast<unsigned>(ulpgrad::erf_max_ulp + ulpgrad::erfc_max_ulp);
    for (float value = 0.0f; value <= 4.0f; value += 0.001f) {
        const float sum = ulpgrad::erf(value) + ulpgrad::erfc(value);
        EXPECT_LE(ulpgrad::detail::ulp_distance(sum, 1.0f), sum_bound)
            << "erf + erfc at x = " << value;
    }
}

TEST(Erfc, TailStaysPositiveUntilTheZeroThresholdAndThenIsExactlyZero) {
    // The subnormal window: the result is positive, decreasing, and has to keep
    // the grid it rounds on instead of being amplified by x^2.
    const float onset = from_bits(0x41131CE0u);       // smallest float32 with a subnormal erfc
    const float zero = from_bits(0x4120DDFCu);        // smallest float32 whose erfc is +0
    float previous = ulpgrad::erfc(onset);
    EXPECT_GT(previous, 0.0f);
    EXPECT_LT(previous, from_bits(0x00800000u));      // below the smallest normal
    for (float x = onset; x < zero; x += 0.0002f) {
        const float value = ulpgrad::erfc(x);
        EXPECT_GT(value, 0.0f) << "x = " << x << ": the tail must not flush early";
        EXPECT_LE(value, previous) << "x = " << x;
        previous = value;
    }
    EXPECT_EQ(bits_of(ulpgrad::erfc(zero)), 0x00000000u);
    EXPECT_EQ(bits_of(ulpgrad::erfc(10.5f)), 0x00000000u);
    EXPECT_EQ(bits_of(ulpgrad::erfc(1.0e38f)), 0x00000000u);
}

TEST(Erfc, ReachesExactlyTwoOnTheNegativeSide) {
    // 2 - erfc(-x) stops being distinguishable from 2 at |x| = 3.8325, found by
    // bisection against the reference. Above it the subtraction is the answer.
    const float border = from_bits(0xC07547CBu);      // least negative x with erfc == 2
    EXPECT_EQ(bits_of(ulpgrad::erfc(border)), 0x40000000u);
    EXPECT_LT(ulpgrad::erfc(from_bits(0xC07547CAu)), 2.0f);   // one step towards zero
    EXPECT_EQ(bits_of(ulpgrad::erfc(from_bits(0xC07547CCu))), 0x40000000u);
    EXPECT_EQ(bits_of(ulpgrad::erfc(-4.0f)), 0x40000000u);
    EXPECT_EQ(bits_of(ulpgrad::erfc(-1.0e30f)), 0x40000000u);
}
