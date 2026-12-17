#include <ulpgrad/detail/bits.h>
#include <ulpgrad/remainder.h>
#include <ulpgrad/tables.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "reference_csv.h"

namespace {

// Same |x| split as tools/measurement.h: a two-argument point is bucketed by the
// larger magnitude, which is the one that can carry the error.
constexpr int kBucketCount = ulpgrad::fmod_error_bounds_count;

static_assert(ulpgrad::remainder_error_bounds_count == kBucketCount,
              "fmod and remainder must be bucketed the same way");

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
    long long exact = 0;
    long long nan_inputs = 0;
    long long nan_results = 0;
    long long nan_mismatches = 0;
    unsigned bucket_max[kBucketCount] = {};
    long long bucket_points[kBucketCount] = {};
};

std::vector<Record> read_golden(const std::string& path, const char* name, std::string* error) {
    ulpgrad_reference::File file;
    std::vector<Record> points;
    if (!ulpgrad_reference::read(path, &file, error)) {
        return points;
    }
    if (file.arity != 2 || file.outputs != 1) {
        *error = path + " declares arity " + std::to_string(file.arity) + " and " +
                 std::to_string(file.outputs) + " outputs, " + name + " is 2 and 1";
        return points;
    }
    points.reserve(file.rows());
    for (std::size_t row = 0; row < file.rows(); ++row) {
        Record record{};
        record.inputs[0] = file.input(row, 0);
        record.inputs[1] = file.input(row, 1);
        record.expected = file.output(row, 0);
        points.push_back(record);
    }
    return points;
}

Stats measure(const std::vector<Record>& points, float (*apply)(float, float)) {
    Stats stats;
    for (const Record& point : points) {
        const float x = bit_pattern_to_float(point.inputs[0]);
        const float y = bit_pattern_to_float(point.inputs[1]);
        const bool argument_is_nan = is_nan_bits(point.inputs[0]) || is_nan_bits(point.inputs[1]);
        const float result = apply(x, y);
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
        if (distance == 0u) {
            ++stats.exact;
        }
        if (distance > stats.max_ulp) {
            stats.max_ulp = distance;
            stats.worst_inputs[0] = point.inputs[0];
            stats.worst_inputs[1] = point.inputs[1];
        }
        const std::uint32_t x_magnitude = point.inputs[0] & 0x7FFFFFFFu;
        const std::uint32_t y_magnitude = point.inputs[1] & 0x7FFFFFFFu;
        const std::uint32_t magnitude =
            x_magnitude > y_magnitude ? x_magnitude : y_magnitude;
        const int bucket = bucket_of(magnitude);
        ++stats.bucket_points[bucket];
        if (distance > stats.bucket_max[bucket]) {
            stats.bucket_max[bucket] = distance;
        }
    }
    return stats;
}

void check_golden(const char* name, float (*apply)(float, float),
                  const ulpgrad::ErrorBound* bounds, int declared_max_ulp,
                  long long expected_nan_inputs, long long expected_nan_results) {
    std::string error;
    const std::vector<Record> points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference/" + name + ".csv", name,
                    &error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_FALSE(points.empty());

    const Stats stats = measure(points, apply);
    SCOPED_TRACE(std::string(name) + ", golden points " + std::to_string(points.size()));
    EXPECT_EQ(stats.nan_inputs, expected_nan_inputs)
        << "the NaN arguments of the sample moved: a payload row is a contract";
    EXPECT_EQ(stats.nan_results, expected_nan_results);
    EXPECT_EQ(stats.nan_mismatches, 0) << "a NaN must come back with its own payload";
    EXPECT_EQ(stats.measured + stats.nan_inputs + stats.nan_results,
              static_cast<long long>(points.size()));
    EXPECT_EQ(stats.exact, stats.measured) << "fmod and remainder are exact";
    EXPECT_LE(stats.max_ulp, static_cast<unsigned>(declared_max_ulp))
        << "worst input 0x" << std::hex << stats.worst_inputs[0] << " 0x"
        << stats.worst_inputs[1] << std::dec << ", measured " << stats.max_ulp
        << " ULP against a declared " << declared_max_ulp;
    EXPECT_GT(stats.measured, 10000);
    for (int bucket = 0; bucket < kBucketCount; ++bucket) {
        EXPECT_EQ(stats.bucket_points[bucket], bounds[bucket].points)
            << "bucket " << bounds[bucket].range
            << ": the test and tools/measure_bounds.cpp disagree on which points land here";
        EXPECT_GT(bounds[bucket].points, 0) << "bucket " << bounds[bucket].range
                                            << " measured nothing";
        EXPECT_EQ(stats.bucket_max[bucket], 0u) << "bucket " << bounds[bucket].range;
        EXPECT_LE(stats.bucket_max[bucket], static_cast<unsigned>(bounds[bucket].max_ulp))
            << "bucket " << bounds[bucket].range << " measured " << stats.bucket_max[bucket]
            << " ULP against a declared " << bounds[bucket].max_ulp;
    }
}

constexpr std::uint32_t kPosZero = 0x00000000u;
constexpr std::uint32_t kNegZero = 0x80000000u;
constexpr std::uint32_t kPosInf = 0x7F800000u;
constexpr std::uint32_t kNegInf = 0xFF800000u;
constexpr std::uint32_t kPosOne = 0x3F800000u;
constexpr std::uint32_t kNegOne = 0xBF800000u;
constexpr std::uint32_t kQuietNan = 0x7FC00000u;
constexpr std::uint32_t kMinSubnormal = 0x00000001u;
constexpr std::uint32_t kNegMinSubnormal = 0x80000001u;

float from_bits(std::uint32_t bits) { return bit_pattern_to_float(bits); }

std::uint32_t bits_of(float value) { return float_to_bit_pattern(value); }

void expect_bits(float actual, std::uint32_t expected) {
    EXPECT_EQ(bits_of(actual), expected)
        << "got 0x" << std::hex << bits_of(actual) << ", expected 0x" << expected << std::dec;
}

std::uint32_t next_random(std::uint32_t* state) {
    *state = *state * 1664525u + 1013904223u;
    return *state;
}

// The golden reference files, exact on all eight buckets.
TEST(Fmod, GoldenReferenceExactAndBuckets) {
    check_golden("fmod", &ulpgrad::fmod, ulpgrad::fmod_error_bounds,
                 ulpgrad::fmod_max_ulp, 51, 24);
}

TEST(Remainder, GoldenReferenceExactAndBuckets) {
    check_golden("remainder", &ulpgrad::remainder, ulpgrad::remainder_error_bounds,
                 ulpgrad::remainder_max_ulp, 51, 24);
}

// Binary64 fmod/remainder on float32 values is exact and the result fits float32,
// so it is an independent oracle for the bit-integer path on random finite pairs.
TEST(Fmod, AgreesWithBinary64OnRandomFinitePairs) {
    std::uint32_t state = 0x13579BDFu;
    for (int i = 0; i < 100000; ++i) {
        const std::uint32_t xb = next_random(&state);
        const std::uint32_t yb = next_random(&state);
        if ((xb & 0x7F800000u) == 0x7F800000u || (yb & 0x7F800000u) == 0x7F800000u ||
            (yb & 0x7FFFFFFFu) == 0u) {
            continue;
        }
        const float x = from_bits(xb);
        const float y = from_bits(yb);
        const float expected =
            static_cast<float>(std::fmod(static_cast<double>(x), static_cast<double>(y)));
        EXPECT_EQ(bits_of(ulpgrad::fmod(x, y)), bits_of(expected))
            << "x=0x" << std::hex << xb << " y=0x" << yb << std::dec;
    }
}

TEST(Remainder, AgreesWithBinary64OnRandomFinitePairs) {
    std::uint32_t state = 0x2468ACE1u;
    for (int i = 0; i < 100000; ++i) {
        const std::uint32_t xb = next_random(&state);
        const std::uint32_t yb = next_random(&state);
        if ((xb & 0x7F800000u) == 0x7F800000u || (yb & 0x7F800000u) == 0x7F800000u ||
            (yb & 0x7FFFFFFFu) == 0u) {
            continue;
        }
        const float x = from_bits(xb);
        const float y = from_bits(yb);
        const float expected =
            static_cast<float>(std::remainder(static_cast<double>(x), static_cast<double>(y)));
        EXPECT_EQ(bits_of(ulpgrad::remainder(x, y)), bits_of(expected))
            << "x=0x" << std::hex << xb << " y=0x" << yb << std::dec;
    }
}

TEST(Fmod, SpecialTableZerosInfinitiesAndPayloads) {
    expect_bits(ulpgrad::fmod(from_bits(kPosZero), 2.0f), kPosZero);
    expect_bits(ulpgrad::fmod(from_bits(kNegZero), 2.0f), kNegZero);
    expect_bits(ulpgrad::fmod(from_bits(kNegZero), -2.0f), kNegZero);
    expect_bits(ulpgrad::fmod(3.0f, from_bits(kPosZero)), kQuietNan);
    expect_bits(ulpgrad::fmod(3.0f, from_bits(kNegZero)), kQuietNan);
    expect_bits(ulpgrad::fmod(from_bits(kPosInf), 2.0f), kQuietNan);
    expect_bits(ulpgrad::fmod(from_bits(kNegInf), 2.0f), kQuietNan);
    expect_bits(ulpgrad::fmod(from_bits(kPosInf), from_bits(kPosInf)), kQuietNan);
    expect_bits(ulpgrad::fmod(3.0f, from_bits(kPosInf)), 0x40400000u);
    expect_bits(ulpgrad::fmod(from_bits(kNegOne), from_bits(kNegInf)), kNegOne);
    expect_bits(ulpgrad::fmod(from_bits(0x7FC00001u), 2.0f), 0x7FC00001u);
    expect_bits(ulpgrad::fmod(2.0f, from_bits(0xFFA12345u)), 0xFFA12345u);
    expect_bits(ulpgrad::fmod(from_bits(0x7FC00001u), from_bits(kPosZero)), 0x7FC00001u);
    expect_bits(ulpgrad::fmod(from_bits(kPosInf), from_bits(0xFFA12345u)), 0xFFA12345u);
}

TEST(Fmod, SignAndSubnormalResults) {
    expect_bits(ulpgrad::fmod(6.0f, 2.0f), kPosZero);
    expect_bits(ulpgrad::fmod(-6.0f, 2.0f), kNegZero);
    expect_bits(ulpgrad::fmod(-6.0f, -2.0f), kNegZero);
    expect_bits(ulpgrad::fmod(3.0f, -2.0f), kPosOne);
    expect_bits(ulpgrad::fmod(-3.0f, 2.0f), kNegOne);
    // 1.0 / (3 * 2^-149) leaves 2 * 2^-149: a subnormal result on the bits.
    expect_bits(ulpgrad::fmod(1.0f, from_bits(0x00000003u)), 0x00000002u);
    // The dividend's sign is the result's sign even for subnormal arguments.
    expect_bits(ulpgrad::fmod(from_bits(0x80000003u), 1.0f), bits_of(from_bits(0x80000003u)));
    expect_bits(ulpgrad::fmod(from_bits(kMinSubnormal), from_bits(0x00000003u)),
                kMinSubnormal);
}

TEST(Remainder, SpecialTableZerosInfinitiesAndPayloads) {
    expect_bits(ulpgrad::remainder(from_bits(kPosZero), 2.0f), kPosZero);
    expect_bits(ulpgrad::remainder(from_bits(kNegZero), 2.0f), kNegZero);
    expect_bits(ulpgrad::remainder(3.0f, from_bits(kPosZero)), kQuietNan);
    expect_bits(ulpgrad::remainder(3.0f, from_bits(kNegZero)), kQuietNan);
    expect_bits(ulpgrad::remainder(from_bits(kPosInf), 2.0f), kQuietNan);
    expect_bits(ulpgrad::remainder(from_bits(kNegInf), 2.0f), kQuietNan);
    expect_bits(ulpgrad::remainder(from_bits(kPosInf), from_bits(kPosInf)), kQuietNan);
    expect_bits(ulpgrad::remainder(3.0f, from_bits(kPosInf)), 0x40400000u);
    expect_bits(ulpgrad::remainder(from_bits(kNegOne), from_bits(kNegInf)), kNegOne);
    expect_bits(ulpgrad::remainder(from_bits(0x7FC00001u), 2.0f), 0x7FC00001u);
    expect_bits(ulpgrad::remainder(2.0f, from_bits(0xFFA12345u)), 0xFFA12345u);
    expect_bits(ulpgrad::remainder(from_bits(0x7FC00001u), from_bits(kPosZero)), 0x7FC00001u);
    expect_bits(ulpgrad::remainder(from_bits(kPosInf), from_bits(0xFFA12345u)), 0xFFA12345u);
}

TEST(Remainder, TiesToEvenSignsAndSubnormalResults) {
    // 3/2 = 1.5 ties between 1 (odd) and 2 (even): quotient 2, remainder -1.
    expect_bits(ulpgrad::remainder(3.0f, 2.0f), kNegOne);
    // 5/2 = 2.5 ties between 2 (even) and 3 (odd): quotient 2, remainder +1.
    expect_bits(ulpgrad::remainder(5.0f, 2.0f), kPosOne);
    expect_bits(ulpgrad::remainder(-5.0f, 2.0f), kNegOne);
    expect_bits(ulpgrad::remainder(3.0f, -2.0f), kNegOne);
    // 1/2 = 0.5 ties between 0 (even) and 1 (odd): quotient 0, remainder x.
    expect_bits(ulpgrad::remainder(1.0f, 2.0f), kPosOne);
    expect_bits(ulpgrad::remainder(-1.0f, 2.0f), kNegOne);
    expect_bits(ulpgrad::remainder(-4.0f, 2.0f), kNegZero);
    expect_bits(ulpgrad::remainder(4.0f, -2.0f), kPosZero);
    // 1.0 / (3 * 2^-149) has quotient remainder 2/3, nearest quotient up, -2^-149.
    expect_bits(ulpgrad::remainder(1.0f, from_bits(0x00000003u)), kNegMinSubnormal);
    expect_bits(ulpgrad::remainder(-1.0f, from_bits(0x00000003u)), kMinSubnormal);
}

}  // namespace
