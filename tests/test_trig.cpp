#include <ulpgrad/detail/bits.h>
#include <ulpgrad/tables.h>
#include <ulpgrad/trig.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "reference_csv.h"

namespace {

// Same |x| split as tools/measure_bounds.cpp and tools/measurement.h: bucket 0
// covers every magnitude below 1 (subnormals included), bucket i covers
// [2^(i-1), 2^i), and the last one is open-ended.
constexpr int kBucketCount = ulpgrad::sin_error_bounds_count;

static_assert(ulpgrad::cos_error_bounds_count == kBucketCount,
              "sin and cos must be bucketed the same way for one classifier to be valid");
static_assert(ulpgrad::sincos_out0_error_bounds_count == kBucketCount,
              "sincos output 0 must be bucketed like sin");
static_assert(ulpgrad::sincos_out1_error_bounds_count == kBucketCount,
              "sincos output 1 must be bucketed like cos");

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

struct Record {
    std::uint32_t input;
    std::uint32_t expected[ulpgrad_reference::kMaxOutputs];
};

struct Stats {
    unsigned max_ulp = 0;
    std::uint32_t worst_input = 0;
    long long measured = 0;
    long long nan_inputs = 0;
    long long nan_results = 0;
    long long nan_mismatches = 0;
    unsigned bucket_max[kBucketCount] = {};
    long long bucket_points[kBucketCount] = {};
};

// Reads a golden file through tools/reference_csv.h, the one reader of the
// format. `outputs` is what the suite expects to find, not what the file says:
// a one-output suite on a two-output file would read the sine as the cosine.
std::vector<Record> read_golden(const std::string& path, int outputs, std::string* error) {
    ulpgrad_reference::File file;
    std::vector<Record> points;
    if (!ulpgrad_reference::read(path, &file, error)) {
        return points;
    }
    if (file.arity != 1 || file.outputs != outputs) {
        *error = path + " declares arity " + std::to_string(file.arity) + " and " +
                 std::to_string(file.outputs) + " outputs, this suite compares 1 and " +
                 std::to_string(outputs);
        return points;
    }
    points.reserve(file.rows());
    for (std::size_t row = 0; row < file.rows(); ++row) {
        Record record{};
        record.input = file.input(row, 0);
        for (int o = 0; o < outputs; ++o) {
            record.expected[o] = file.output(row, o);
        }
        points.push_back(record);
    }
    return points;
}

using Evaluate = void (*)(float x, float* out);

Stats measure(const std::vector<Record>& points, int output, Evaluate evaluate) {
    Stats stats;
    for (const Record& point : points) {
        const float x = bit_pattern_to_float(point.input);
        float results[ulpgrad_reference::kMaxOutputs] = {};
        evaluate(x, results);
        // Same rule as tools/measurement.h: a NaN at either end has no position
        // on the ULP order, so it is compared bit for bit and kept out of the
        // buckets, or the bucket counts below would not match the table.
        if (is_nan_bits(point.input) || is_nan_bits(point.expected[output])) {
            if (is_nan_bits(point.input)) {
                ++stats.nan_inputs;
            } else {
                ++stats.nan_results;
            }
            if (float_to_bit_pattern(results[output]) != point.expected[output]) {
                ++stats.nan_mismatches;
            }
            continue;
        }
        const unsigned distance =
            ulp_distance(results[output], bit_pattern_to_float(point.expected[output]));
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

void sin_of(float x, float* out) { ulpgrad::sincos(x, &out[0], &out[1]); }
void cos_of(float x, float* out) { ulpgrad::sincos(x, &out[0], &out[1]); }
void sin_only(float x, float* out) { out[0] = ulpgrad::sin(x); }
void cos_only(float x, float* out) { out[0] = ulpgrad::cos(x); }
void tan_only(float x, float* out) { out[0] = ulpgrad::tan(x); }

// One check per (function, output): the bound, the sample size, the NaN
// contract and the bucket classification all at once.
void check_golden(const char* name, const char* file, int outputs, int output, Evaluate evaluate,
                  const ulpgrad::ErrorBound* bounds, int declared_max_ulp) {
    std::string error;
    const std::vector<Record> points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference/" + file, outputs, &error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_FALSE(points.empty());

    const Stats stats = measure(points, output, evaluate);
    SCOPED_TRACE(std::string(name) + " output " + std::to_string(output) + ", golden points " +
                 std::to_string(points.size()));
    EXPECT_EQ(stats.nan_inputs, 3);
    EXPECT_EQ(stats.nan_results, 2) << "the two infinities are the only real arguments whose "
                                       "results are NaN";
    EXPECT_EQ(stats.nan_mismatches, 0) << "a NaN input must come back with its own payload";
    EXPECT_EQ(stats.measured,
              static_cast<long long>(points.size()) - stats.nan_inputs - stats.nan_results);
    EXPECT_LE(stats.max_ulp, static_cast<unsigned>(declared_max_ulp))
        << "worst input 0x" << std::hex << stats.worst_input << std::dec << " ("
        << bit_pattern_to_float(stats.worst_input) << "), measured " << stats.max_ulp
        << " ULP against a declared " << declared_max_ulp;
    EXPECT_GT(stats.measured, 5000);
    for (int bucket = 0; bucket < kBucketCount; ++bucket) {
        EXPECT_EQ(stats.bucket_points[bucket], bounds[bucket].points)
            << "bucket " << bounds[bucket].range
            << ": the test and tools/measure_bounds.cpp disagree on which points land here";
        EXPECT_GT(bounds[bucket].points, 0) << "bucket " << bounds[bucket].range << " is empty";
        EXPECT_LE(stats.bucket_max[bucket], static_cast<unsigned>(bounds[bucket].max_ulp))
            << "bucket " << bounds[bucket].range << " measured " << stats.bucket_max[bucket]
            << " ULP against a declared " << bounds[bucket].max_ulp;
    }
}

}  // namespace

// ----------------------------------------------------------------------------- //
// Sin, cos and sincos against the golden reference
// ----------------------------------------------------------------------------- //

TEST(Sin, GoldenReferenceUlpIsWithinDeclaredBound) {
    check_golden("sin", "sin.csv", 1, 0, &sin_only, ulpgrad::sin_error_bounds,
                 ulpgrad::sin_max_ulp);
}

TEST(Cos, GoldenReferenceUlpIsWithinDeclaredBound) {
    check_golden("cos", "cos.csv", 1, 0, &cos_only, ulpgrad::cos_error_bounds,
                 ulpgrad::cos_max_ulp);
}

TEST(Sincos, BothOutputsStayWithinTheirOwnDeclaredBound) {
    check_golden("sincos", "sincos.csv", 2, 0, &sin_of, ulpgrad::sincos_out0_error_bounds,
                 ulpgrad::sincos_out0_max_ulp);
    check_golden("sincos", "sincos.csv", 2, 1, &cos_of, ulpgrad::sincos_out1_error_bounds,
                 ulpgrad::sincos_out1_max_ulp);
}

TEST(Tan, GoldenReferenceUlpIsWithinDeclaredBound) {
    check_golden("tan", "tan.csv", 1, 0, &tan_only, ulpgrad::tan_error_bounds,
                 ulpgrad::tan_max_ulp);
}

TEST(Sincos, BitsAgreeWithSinAndCosOnEveryGoldenPoint) {
    // The one-reduction form is an optimisation only if it is invisible: a caller
    // that computes sincos and a caller that calls sin and cos separately must
    // get the same bits, or the library has two answers for one question.
    std::string error;
    const std::vector<Record> points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference/sincos.csv", 2, &error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_FALSE(points.empty());
    for (const Record& point : points) {
        const float x = bit_pattern_to_float(point.input);
        float sine = 0.0f;
        float cosine = 0.0f;
        ulpgrad::sincos(x, &sine, &cosine);
        EXPECT_EQ(float_to_bit_pattern(sine), float_to_bit_pattern(ulpgrad::sin(x)))
            << "x = 0x" << std::hex << point.input;
        EXPECT_EQ(float_to_bit_pattern(cosine), float_to_bit_pattern(ulpgrad::cos(x)))
            << "x = 0x" << std::hex << point.input;
    }
}

// ----------------------------------------------------------------------------- //
// Contract and structure
// ----------------------------------------------------------------------------- //

TEST(Trig, ZerosKeepTheirSignInTheSineAndNotInTheCosine) {
    const float positive_zero = bit_pattern_to_float(0x00000000u);
    const float negative_zero = bit_pattern_to_float(0x80000000u);
    float sine = 0.0f;
    float cosine = 0.0f;

    ulpgrad::sincos(positive_zero, &sine, &cosine);
    EXPECT_EQ(float_to_bit_pattern(sine), 0x00000000u);
    EXPECT_EQ(float_to_bit_pattern(cosine), 0x3F800000u);
    ulpgrad::sincos(negative_zero, &sine, &cosine);
    EXPECT_EQ(float_to_bit_pattern(sine), 0x80000000u);
    EXPECT_EQ(float_to_bit_pattern(cosine), 0x3F800000u);
}

TEST(Trig, InfinitiesAndNanFollowTheContract) {
    const std::uint32_t nan_patterns[] = {0x7FC00001u, 0x7F800001u, 0xFFC00000u};
    for (const std::uint32_t bits : nan_patterns) {
        const float x = bit_pattern_to_float(bits);
        float sine = 0.0f;
        float cosine = 0.0f;
        ulpgrad::sincos(x, &sine, &cosine);
        EXPECT_EQ(float_to_bit_pattern(sine), bits) << "the payload reaches the sine";
        EXPECT_EQ(float_to_bit_pattern(cosine), bits) << "the payload reaches the cosine";
    }
    for (const std::uint32_t bits : {0x7F800000u, 0xFF800000u}) {
        const float x = bit_pattern_to_float(bits);
        EXPECT_EQ(float_to_bit_pattern(ulpgrad::sin(x)), 0x7FC00000u);
        EXPECT_EQ(float_to_bit_pattern(ulpgrad::cos(x)), 0x7FC00000u);
    }
}

TEST(Trig, IsOddInTheSineAndEvenInTheCosine) {
    // Both reduction stages decide the quadrant from the sign of the argument, so
    // a sign lost in one of them shows up as a value that is not the mirror.
    const std::uint32_t samples[] = {0x00000001u, 0x39000000u, 0x3F800000u, 0x40490FDBu,
                                     0x4B7FFFFFu, 0x4B800000u, 0x5F000000u, 0x7F7FFFFFu};
    for (const std::uint32_t bits : samples) {
        const float x = bit_pattern_to_float(bits);
        const float negative = bit_pattern_to_float(bits | 0x80000000u);
        EXPECT_EQ(float_to_bit_pattern(ulpgrad::sin(negative)),
                  float_to_bit_pattern(ulpgrad::sin(x)) ^ 0x80000000u)
            << "x = 0x" << std::hex << bits;
        EXPECT_EQ(float_to_bit_pattern(ulpgrad::cos(negative)),
                  float_to_bit_pattern(ulpgrad::cos(x)))
            << "x = 0x" << std::hex << bits;
    }
}

TEST(Trig, StaysInsideMinusOneAndOne) {
    for (std::uint64_t bits = 0x00000001u; bits < 0x7F7FFFFFu; bits = bits * 5u + 3u) {
        const float x = bit_pattern_to_float(static_cast<std::uint32_t>(bits));
        const float sine = ulpgrad::sin(x);
        const float cosine = ulpgrad::cos(x);
        EXPECT_LE(sine, 1.0f) << "x = " << x;
        EXPECT_GE(sine, -1.0f) << "x = " << x;
        EXPECT_LE(cosine, 1.0f) << "x = " << x;
        EXPECT_GE(cosine, -1.0f) << "x = " << x;
    }
}

TEST(Tan, ZerosInfinitiesNanAndTheSmallGuard) {
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::tan(0.0f)), 0x00000000u);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::tan(bit_pattern_to_float(0x80000000u))), 0x80000000u);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::tan(bit_pattern_to_float(0x7F800000u))),
              0x7FC00000u);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::tan(bit_pattern_to_float(0xFF800000u))),
              0x7FC00000u);
    for (const std::uint32_t payload : {0x7FC00001u, 0x7F800001u, 0xFFC00000u}) {
        EXPECT_EQ(float_to_bit_pattern(ulpgrad::tan(bit_pattern_to_float(payload))), payload);
    }
    for (const std::uint32_t bits : {0x00000001u, 0x80000001u, 0x00000003u, 0x38FFFFFFu}) {
        EXPECT_EQ(float_to_bit_pattern(ulpgrad::tan(bit_pattern_to_float(bits))), bits)
            << "0x" << std::hex << bits;
    }
}

TEST(Tan, IsOddAndFiniteAtThePoles) {
    const std::uint32_t samples[] = {0x00000001u, 0x39000000u, 0x3F800000u, 0x40490FDBu,
                                     0x3FC90FDBu, 0x402DF854u, 0x4B800000u, 0x5F000000u};
    for (const std::uint32_t bits : samples) {
        const float x = bit_pattern_to_float(bits);
        const float tangent = ulpgrad::tan(x);
        EXPECT_EQ(float_to_bit_pattern(ulpgrad::tan(-x)),
                  float_to_bit_pattern(tangent) ^ 0x80000000u)
            << "x = 0x" << std::hex << bits;
        if (std::isfinite(ulpgrad::tan(x))) {
            const float expected = static_cast<float>(std::tan(static_cast<double>(x)));
            EXPECT_LE(ulp_distance(tangent, expected),
                      static_cast<unsigned>(ulpgrad::tan_max_ulp))
                << "x = 0x" << std::hex << bits;
        }
        EXPECT_FALSE(std::isnan(tangent)) << "x = 0x" << std::hex << bits;
    }
}

TEST(Trig, TheStageBoundaryIsContinuousInTheBound) {
    // 2^24 is where the Cody-Waite stage hands over to Payne-Hanek, and the two
    // are separate code paths: a value that jumps at the boundary is a wrong
    // reduction on one side. The reference here is binary64, which is exact
    // enough at 2^24 (the reduction of a double at 1.7e7 is 2^-29 accurate).
    const float boundary = 16777216.0f;  // 2^24
    float x = std::nextafter(boundary, 0.0f);
    for (int step = 0; step < 8; ++step) {
        const double reference_sine = std::sin(static_cast<double>(x));
        const double reference_cosine = std::cos(static_cast<double>(x));
        EXPECT_LE(ulp_distance(ulpgrad::sin(x), static_cast<float>(reference_sine)),
                  static_cast<unsigned>(ulpgrad::sin_max_ulp) + 1u)
            << "x = " << x;
        EXPECT_LE(ulp_distance(ulpgrad::cos(x), static_cast<float>(reference_cosine)),
                  static_cast<unsigned>(ulpgrad::cos_max_ulp) + 1u)
            << "x = " << x;
        x = std::nextafter(x, 2.0f * boundary);
    }
    // The small-argument guard, where |x| < 2^-13 must come back unchanged.
    const float tiny = std::ldexp(1.0f, -13);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::sin(tiny)), float_to_bit_pattern(tiny));
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::sin(-tiny)), 0x80000000u | float_to_bit_pattern(tiny));
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::cos(tiny)), 0x3F800000u);
    // Just above it the polynomial runs, and the answer is the argument itself
    // only while x^3/6 is below half an ULP; further up it must still agree with
    // the binary64 sine within the declared bound.
    for (int step = 1; step < 4; ++step) {
        const float above = std::ldexp(1.0f, -13 + step);
        const float expected = static_cast<float>(std::sin(static_cast<double>(above)));
        EXPECT_LE(ulp_distance(ulpgrad::sin(above), expected),
                  static_cast<unsigned>(ulpgrad::sin_max_ulp))
            << "x = " << above;
    }
}
