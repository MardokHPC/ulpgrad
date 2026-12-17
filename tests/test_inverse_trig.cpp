#include <ulpgrad/detail/bits.h>
#include <ulpgrad/inverse_trig.h>
#include <ulpgrad/tables.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "reference_csv.h"

namespace {

// Same |x| split as tools/measurement.h: bucket 0 covers every magnitude below 1
// (subnormals included), bucket i covers [2^(i-1), 2^i), and the last one is
// open-ended. A two-argument point is bucketed by the larger magnitude, which is
// the one that can carry the error.
constexpr int kBucketCount = ulpgrad::atan2_error_bounds_count;

static_assert(ulpgrad::acos_error_bounds_count == kBucketCount,
              "acos must be bucketed like atan2 for one classifier to be valid");
static_assert(ulpgrad::asin_error_bounds_count == kBucketCount,
              "asin must be bucketed like atan2 for one classifier to be valid");

using ulpgrad::detail::bit_pattern_to_float;
using ulpgrad::detail::float_to_bit_pattern;
using ulpgrad::detail::ulp_distance;

int bucket_of(std::uint32_t magnitude) {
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
    std::uint32_t inputs[ulpgrad_reference::kMaxArity];
    std::uint32_t expected;
};

struct Stats {
    unsigned max_ulp = 0;
    std::uint32_t worst_inputs[ulpgrad_reference::kMaxArity] = {};
    long long measured = 0;
    long long nan_inputs = 0;
    long long nan_results = 0;
    long long nan_mismatches = 0;
    unsigned bucket_max[kBucketCount] = {};
    long long bucket_points[kBucketCount] = {};
};

// Reads a golden file through tools/reference_csv.h, the one reader of the
// format. `arity` is what the suite expects to find, not what the file says.
std::vector<Record> read_golden(const std::string& path, int arity, std::string* error) {
    ulpgrad_reference::File file;
    std::vector<Record> points;
    if (!ulpgrad_reference::read(path, &file, error)) {
        return points;
    }
    if (file.arity != arity || file.outputs != 1) {
        *error = path + " declares arity " + std::to_string(file.arity) + " and " +
                 std::to_string(file.outputs) + " outputs, this suite compares " +
                 std::to_string(arity) + " and 1";
        return points;
    }
    points.reserve(file.rows());
    for (std::size_t row = 0; row < file.rows(); ++row) {
        Record record{};
        for (int a = 0; a < arity; ++a) {
            record.inputs[a] = file.input(row, a);
        }
        record.expected = file.output(row, 0);
        points.push_back(record);
    }
    return points;
}

using Evaluate = void (*)(const float* arguments, float* result);

Stats measure(const std::vector<Record>& points, int arity, Evaluate evaluate) {
    Stats stats;
    for (const Record& point : points) {
        float arguments[ulpgrad_reference::kMaxArity] = {};
        std::uint32_t magnitude = 0;
        bool argument_is_nan = false;
        for (int a = 0; a < arity; ++a) {
            arguments[a] = bit_pattern_to_float(point.inputs[a]);
            argument_is_nan = argument_is_nan || is_nan_bits(point.inputs[a]);
            const std::uint32_t absolute = point.inputs[a] & 0x7FFFFFFFu;
            magnitude = absolute > magnitude ? absolute : magnitude;
        }
        float result = 0.0f;
        evaluate(arguments, &result);
        // Same rule as tools/measurement.h: a NaN at either end has no position
        // on the ULP order, so it is compared bit for bit and kept out of the
        // buckets.
        if (argument_is_nan || is_nan_bits(point.expected)) {
            if (argument_is_nan) {
                ++stats.nan_inputs;
            } else {
                ++stats.nan_results;
            }
            if (float_to_bit_pattern(result) != point.expected) {
                ++stats.nan_mismatches;
            }
            continue;
        }
        const unsigned distance = ulp_distance(result, bit_pattern_to_float(point.expected));
        ++stats.measured;
        if (distance > stats.max_ulp) {
            stats.max_ulp = distance;
            for (int a = 0; a < arity; ++a) {
                stats.worst_inputs[a] = point.inputs[a];
            }
        }
        const int bucket = bucket_of(magnitude);
        ++stats.bucket_points[bucket];
        if (distance > stats.bucket_max[bucket]) {
            stats.bucket_max[bucket] = distance;
        }
    }
    return stats;
}

void check_golden(const char* name, const char* file, int arity, Evaluate evaluate,
                  const ulpgrad::ErrorBound* bounds, int declared_max_ulp,
                  long long expected_nan_inputs) {
    std::string error;
    const std::vector<Record> points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference/" + file, arity, &error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_FALSE(points.empty());

    const Stats stats = measure(points, arity, evaluate);
    SCOPED_TRACE(std::string(name) + ", golden points " + std::to_string(points.size()));
    EXPECT_EQ(stats.nan_inputs, expected_nan_inputs)
        << "the NaN arguments of the sample moved: a payload row is a contract";
    EXPECT_EQ(stats.nan_mismatches, 0) << "a NaN must come back with its own payload, or the "
                                          "canonical quiet NaN for a domain result";
    EXPECT_EQ(stats.measured,
              static_cast<long long>(points.size()) - stats.nan_inputs - stats.nan_results);
    EXPECT_LE(stats.max_ulp, static_cast<unsigned>(declared_max_ulp))
        << "worst input 0x" << std::hex << stats.worst_inputs[0] << " 0x"
        << stats.worst_inputs[1] << std::dec << ", measured " << stats.max_ulp
        << " ULP against a declared " << declared_max_ulp;
    EXPECT_GT(stats.measured, 5000);
    for (int bucket = 0; bucket < kBucketCount; ++bucket) {
        EXPECT_EQ(stats.bucket_points[bucket], bounds[bucket].points)
            << "bucket " << bounds[bucket].range
            << ": the test and tools/measure_bounds.cpp disagree on which points land here";
        EXPECT_LE(stats.bucket_max[bucket], static_cast<unsigned>(bounds[bucket].max_ulp))
            << "bucket " << bounds[bucket].range << " measured " << stats.bucket_max[bucket]
            << " ULP against a declared " << bounds[bucket].max_ulp;
    }
}

void acos_of(const float* in, float* out) { out[0] = ulpgrad::acos(in[0]); }
void asin_of(const float* in, float* out) { out[0] = ulpgrad::asin(in[0]); }
void atan_of(const float* in, float* out) { out[0] = ulpgrad::atan(in[0]); }
void atan2_of(const float* in, float* out) { out[0] = ulpgrad::atan2(in[0], in[1]); }

constexpr std::uint32_t kPosZero = 0x00000000u;
constexpr std::uint32_t kNegZero = 0x80000000u;
constexpr std::uint32_t kPosInf = 0x7F800000u;
constexpr std::uint32_t kNegInf = 0xFF800000u;
constexpr std::uint32_t kQuietNan = 0x7FC00000u;
constexpr std::uint32_t kPi = 0x40490FDBu;
constexpr std::uint32_t kPiOverTwo = 0x3FC90FDBu;
constexpr std::uint32_t kPiOverFour = 0x3F490FDBu;
constexpr std::uint32_t kThreePiOverFour = 0x4016CBE4u;
constexpr std::uint32_t kMinSubnormal = 0x00000001u;

}  // namespace

// ----------------------------------------------------------------------------- //
// The three functions against the golden reference
// ----------------------------------------------------------------------------- //

TEST(Acos, GoldenReferenceUlpIsWithinDeclaredBound) {
    check_golden("acos", "acos.csv", 1, &acos_of, ulpgrad::acos_error_bounds,
                 ulpgrad::acos_max_ulp, 3);
}

TEST(Asin, GoldenReferenceUlpIsWithinDeclaredBound) {
    check_golden("asin", "asin.csv", 1, &asin_of, ulpgrad::asin_error_bounds,
                 ulpgrad::asin_max_ulp, 3);
}

TEST(Atan, GoldenReferenceUlpIsWithinDeclaredBound) {
    check_golden("atan", "atan.csv", 1, &atan_of, ulpgrad::atan_error_bounds,
                 ulpgrad::atan_max_ulp, 3);
}

TEST(Atan2, GoldenReferenceUlpIsWithinDeclaredBound) {
    check_golden("atan2", "atan2.csv", 2, &atan2_of, ulpgrad::atan2_error_bounds,
                 ulpgrad::atan2_max_ulp, 51);
}

// ----------------------------------------------------------------------------- //
// Contract and structure
// ----------------------------------------------------------------------------- //

TEST(InverseTrig, NanArgumentsKeepTheirPayloadAndTheDomainReturnsTheCanonicalNaN) {
    const std::uint32_t payloads[] = {0x7FC00001u, 0x7F800001u, 0xFFC00000u};
    for (const std::uint32_t bits : payloads) {
        const float x = bit_pattern_to_float(bits);
        EXPECT_EQ(float_to_bit_pattern(ulpgrad::asin(x)), bits);
        EXPECT_EQ(float_to_bit_pattern(ulpgrad::acos(x)), bits);
        EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan2(x, 1.0f)), bits);
        EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan2(1.0f, x)), bits);
        EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan2(x, x)), bits);
    }
    // The first NaN in argument order wins: two different payloads, one answer.
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan2(bit_pattern_to_float(0x7FC00001u),
                                                  bit_pattern_to_float(0xFFC00002u))),
              0x7FC00001u);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan2(bit_pattern_to_float(0x3F800000u),
                                                  bit_pattern_to_float(0xFFC00002u))),
              0xFFC00002u);
    // Outside the domain there is no real result and the answer is canonical.
    for (const std::uint32_t bits : {0x3F800001u, 0xBF800001u, 0x7F800000u, 0xFF800000u,
                                     0x7F7FFFFFu, 0xFF7FFFFFu}) {
        const float x = bit_pattern_to_float(bits);
        EXPECT_EQ(float_to_bit_pattern(ulpgrad::asin(x)), kQuietNan) << std::hex << bits;
        EXPECT_EQ(float_to_bit_pattern(ulpgrad::acos(x)), kQuietNan) << std::hex << bits;
    }
}

TEST(InverseTrig, AtanIsOddKeepsZeroSignAndSaturatesAtHalfPi) {
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan(0.0f)), kPosZero);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan(bit_pattern_to_float(kNegZero))), kNegZero);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan(bit_pattern_to_float(kPosInf))), kPiOverTwo);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan(bit_pattern_to_float(kNegInf))), 0xBFC90FDBu);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan(1.0f)), kPiOverFour);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan(-1.0f)), 0xBF490FDBu);
    for (const std::uint32_t sign : {0u, 0x80000000u}) {
        const std::uint32_t bits = kMinSubnormal | sign;
        EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan(bit_pattern_to_float(bits))), bits);
    }
    const std::uint32_t saturation = ulpgrad::detail::inverse_trig_coeffs::atan_saturation_bits;
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan(bit_pattern_to_float(saturation))), kPiOverTwo);
    EXPECT_EQ(ulpgrad::detail::float_to_bit_pattern(
                  ulpgrad::atan(bit_pattern_to_float(saturation | 0x80000000u))),
              0xBFC90FDBu);
    EXPECT_LE(ulp_distance(ulpgrad::atan(bit_pattern_to_float(saturation - 1u)),
                           bit_pattern_to_float(0x3FC90FDAu)),
              static_cast<unsigned>(ulpgrad::atan_max_ulp));
    const std::uint32_t samples[] = {0x00000001u, 0x39000000u, 0x3E000000u, 0x3F800000u,
                                     0x40490FDBu, 0x4B800000u, 0x5F000000u, 0x7F7FFFFFu};
    for (const std::uint32_t bits : samples) {
        const float x = bit_pattern_to_float(bits);
        EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan(-x)),
                  float_to_bit_pattern(ulpgrad::atan(x)) ^ 0x80000000u)
            << "x = 0x" << std::hex << bits;
        const float expected = static_cast<float>(std::atan(static_cast<double>(x)));
        EXPECT_LE(ulp_distance(ulpgrad::atan(x), expected),
                  static_cast<unsigned>(ulpgrad::atan_max_ulp))
            << "x = 0x" << std::hex << bits;
    }
}

TEST(InverseTrig, AsinAndAcosAreExactOnTheirBoundaries) {
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::asin(0.0f)), kPosZero);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::asin(bit_pattern_to_float(kNegZero))), kNegZero);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::asin(1.0f)), kPiOverTwo);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::asin(-1.0f)), 0xBFC90FDBu);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::acos(1.0f)), kPosZero);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::acos(-1.0f)), kPi);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::acos(0.0f)), kPiOverTwo);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::acos(bit_pattern_to_float(kNegZero))), kPiOverTwo);
    // pi/6 and pi/3, the two values the split at 0.5 must agree on.
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::asin(0.5f)), 0x3F060A92u);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::acos(0.5f)), 0x3F860A92u);
}

TEST(InverseTrig, SubnormalArgumentsAreNotFlushed) {
    for (const std::uint32_t sign : {0u, 0x80000000u}) {
        const std::uint32_t bits = kMinSubnormal | sign;
        const float x = bit_pattern_to_float(bits);
        EXPECT_EQ(float_to_bit_pattern(ulpgrad::asin(x)), bits) << "asin(x) is x below 2^-13";
        EXPECT_EQ(float_to_bit_pattern(ulpgrad::acos(x)), kPiOverTwo);
        EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan2(x, 1.0f)), bits)
            << "atan2(x, 1) is x for a subnormal x";
    }
}

TEST(Atan2, SignedZerosFollowTheQuadrants) {
    const float positive_zero = bit_pattern_to_float(kPosZero);
    const float negative_zero = bit_pattern_to_float(kNegZero);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan2(positive_zero, positive_zero)), kPosZero);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan2(negative_zero, positive_zero)), kNegZero);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan2(positive_zero, negative_zero)), kPi);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan2(negative_zero, negative_zero)), 0xC0490FDBu);

    for (const float x : {1.0f, 3.0f, bit_pattern_to_float(kPosInf), bit_pattern_to_float(kNegInf)}) {
        const std::uint32_t expected = float_to_bit_pattern(x) == kNegInf ? kPi : kPosZero;
        EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan2(positive_zero, x)), expected);
        EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan2(negative_zero, x)), expected ^ 0x80000000u);
    }
    for (const float y : {1.0f, -1.0f, bit_pattern_to_float(kPosInf),
                          bit_pattern_to_float(kNegInf)}) {
        const std::uint32_t expected = (float_to_bit_pattern(y) & 0x80000000u) != 0u
                                           ? 0xBFC90FDBu
                                           : kPiOverTwo;
        EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan2(y, positive_zero)), expected);
        EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan2(y, negative_zero)), expected);
    }
}

TEST(Atan2, InfinitiesFollowTheLimits) {
    const float positive_inf = bit_pattern_to_float(kPosInf);
    const float negative_inf = bit_pattern_to_float(kNegInf);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan2(positive_inf, positive_inf)), kPiOverFour);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan2(negative_inf, positive_inf)), 0xBF490FDBu);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan2(positive_inf, negative_inf)), kThreePiOverFour);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan2(negative_inf, negative_inf)), 0xC016CBE4u);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan2(positive_inf, 2.0f)), kPiOverTwo);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan2(negative_inf, 2.0f)), 0xBFC90FDBu);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan2(2.0f, positive_inf)), kPosZero);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan2(-2.0f, positive_inf)), kNegZero);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan2(2.0f, negative_inf)), kPi);
    EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan2(-2.0f, negative_inf)), 0xC0490FDBu);
}

TEST(Atan2, IsOddInYAndStaysInRange) {
    // atan2(-y, x) = -atan2(y, x): a sign lost on any branch shows up here.
    const std::uint32_t magnitudes[] = {0x00000001u, 0x39000000u, 0x3F000000u, 0x3F800000u,
                                        0x40490FDBu, 0x4B800000u, 0x5F000000u, 0x7F7FFFFFu};
    for (const std::uint32_t magnitude : magnitudes) {
        const float y = bit_pattern_to_float(magnitude);
        const float negative_y = bit_pattern_to_float(magnitude | 0x80000000u);
        for (const std::uint32_t x_bits : {magnitude, magnitude | 0x80000000u, 0x3F800000u,
                                           0xBF800000u}) {
            const float x = bit_pattern_to_float(x_bits);
            const float angle = ulpgrad::atan2(y, x);
            EXPECT_EQ(float_to_bit_pattern(ulpgrad::atan2(negative_y, x)),
                      float_to_bit_pattern(angle) ^ 0x80000000u)
                << "y = 0x" << std::hex << magnitude << " x = 0x" << x_bits;
            EXPECT_LE(angle, 3.14159274f);
            EXPECT_GE(angle, -3.14159274f);
        }
    }
}

TEST(Atan2, TheAngleAgreesWithTheQuadrant) {
    // A sample per quadrant: the sign bit of the result is y's (the -0 included),
    // and the branch on |y| vs |x| decides whether the magnitude is above or
    // below pi/4.
    const std::uint32_t values[] = {0x00000001u, 0x00800000u, 0x3F000000u, 0x3F800000u,
                                    0x40000000u, 0x4B800000u, 0x7F7FFFFFu};
    for (const std::uint32_t y_magnitude : values) {
        for (const std::uint32_t x_magnitude : values) {
            for (const std::uint32_t sy : {0u, 0x80000000u}) {
                for (const std::uint32_t sx : {0u, 0x80000000u}) {
                    const float y = bit_pattern_to_float(y_magnitude | sy);
                    const float x = bit_pattern_to_float(x_magnitude | sx);
                    const std::uint32_t angle_bits = float_to_bit_pattern(ulpgrad::atan2(y, x));
                    const float angle = bit_pattern_to_float(angle_bits);
                    EXPECT_EQ(angle_bits & 0x80000000u, sy)
                        << "the sign of y is lost: y = 0x" << std::hex
                        << (y_magnitude | sy) << " x = 0x" << (x_magnitude | sx);
                    const float magnitude = std::fabs(angle);
                    const bool negative_x = sx != 0u;
                    if (y_magnitude <= x_magnitude) {
                        if (negative_x) {
                            EXPECT_GE(magnitude, 2.35619426f) << std::hex << y_magnitude
                                                              << " " << x_magnitude;
                            EXPECT_LE(magnitude, 3.14159322f);
                        } else {
                            EXPECT_LE(magnitude, 0.78539825f) << std::hex << y_magnitude << " "
                                                              << x_magnitude;
                        }
                    } else {
                        if (negative_x) {
                            EXPECT_GE(magnitude, 1.57079625f) << std::hex << y_magnitude
                                                              << " " << x_magnitude;
                            EXPECT_LE(magnitude, 2.35619497f);
                        } else {
                            EXPECT_GE(magnitude, 0.78539813f) << std::hex << y_magnitude
                                                              << " " << x_magnitude;
                            EXPECT_LE(magnitude, 1.57079649f);
                        }
                    }
                }
            }
        }
    }
}
