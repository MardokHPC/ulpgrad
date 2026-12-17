#include <ulpgrad/detail/bits.h>
#include <ulpgrad/fma.h>
#include <ulpgrad/tables.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "reference_csv.h"

namespace {

// Same |x| split as tools/measurement.h: a three-argument point is bucketed by
// the largest of the three magnitudes.
constexpr int kBucketCount = ulpgrad::fma_error_bounds_count;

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

std::vector<Record> read_golden(const std::string& path, std::string* error) {
    ulpgrad_reference::File file;
    std::vector<Record> points;
    if (!ulpgrad_reference::read(path, &file, error)) {
        return points;
    }
    if (file.arity != 3 || file.outputs != 1) {
        *error = path + " declares arity " + std::to_string(file.arity) + " and " +
                 std::to_string(file.outputs) + " outputs, fma is 3 and 1";
        return points;
    }
    points.reserve(file.rows());
    for (std::size_t row = 0; row < file.rows(); ++row) {
        Record record{};
        record.inputs[0] = file.input(row, 0);
        record.inputs[1] = file.input(row, 1);
        record.inputs[2] = file.input(row, 2);
        record.expected = file.output(row, 0);
        points.push_back(record);
    }
    return points;
}

Stats measure(const std::vector<Record>& points) {
    Stats stats;
    for (const Record& point : points) {
        const float x = bit_pattern_to_float(point.inputs[0]);
        const float y = bit_pattern_to_float(point.inputs[1]);
        const float z = bit_pattern_to_float(point.inputs[2]);
        const bool argument_is_nan = is_nan_bits(point.inputs[0]) ||
                                     is_nan_bits(point.inputs[1]) ||
                                     is_nan_bits(point.inputs[2]);
        const float result = ulpgrad::fma(x, y, z);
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
            stats.worst_inputs[2] = point.inputs[2];
        }
        const std::uint32_t x_magnitude = point.inputs[0] & 0x7FFFFFFFu;
        const std::uint32_t y_magnitude = point.inputs[1] & 0x7FFFFFFFu;
        const std::uint32_t z_magnitude = point.inputs[2] & 0x7FFFFFFFu;
        std::uint32_t magnitude = x_magnitude > y_magnitude ? x_magnitude : y_magnitude;
        magnitude = magnitude > z_magnitude ? magnitude : z_magnitude;
        const int bucket = bucket_of(magnitude);
        ++stats.bucket_points[bucket];
        if (distance > stats.bucket_max[bucket]) {
            stats.bucket_max[bucket] = distance;
        }
    }
    return stats;
}

constexpr std::uint32_t kPosZero = 0x00000000u;
constexpr std::uint32_t kNegZero = 0x80000000u;
constexpr std::uint32_t kPosOne = 0x3F800000u;
constexpr std::uint32_t kNegOne = 0xBF800000u;
constexpr std::uint32_t kPosInf = 0x7F800000u;
constexpr std::uint32_t kNegInf = 0xFF800000u;
constexpr std::uint32_t kQuietNan = 0x7FC00000u;
constexpr std::uint32_t kMinSubnormal = 0x00000001u;
constexpr std::uint32_t kMinNormal = 0x00800000u;
constexpr std::uint32_t kMaxFinite = 0x7F7FFFFFu;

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

// The golden reference: every measured point is exact, all eight buckets present.
TEST(Fma, GoldenReferenceExactAndBuckets) {
    std::string error;
    const std::vector<Record> points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference/fma.csv", &error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_FALSE(points.empty());

    const Stats stats = measure(points);
    SCOPED_TRACE("fma, golden points " + std::to_string(points.size()));
    EXPECT_EQ(points.size(), 12468u);
    EXPECT_EQ(stats.nan_inputs, 737);
    EXPECT_EQ(stats.nan_results, 112);
    EXPECT_EQ(stats.nan_mismatches, 0);
    EXPECT_EQ(stats.measured + stats.nan_inputs + stats.nan_results,
              static_cast<long long>(points.size()));
    EXPECT_EQ(stats.exact, stats.measured) << "fma is correctly rounded";
    EXPECT_LE(stats.max_ulp, static_cast<unsigned>(ulpgrad::fma_max_ulp))
        << "worst input 0x" << std::hex << stats.worst_inputs[0] << " 0x"
        << stats.worst_inputs[1] << " 0x" << stats.worst_inputs[2];
    EXPECT_GT(stats.measured, 10000);
    for (int bucket = 0; bucket < kBucketCount; ++bucket) {
        EXPECT_EQ(stats.bucket_points[bucket], ulpgrad::fma_error_bounds[bucket].points)
            << "bucket " << ulpgrad::fma_error_bounds[bucket].range;
        EXPECT_GT(ulpgrad::fma_error_bounds[bucket].points, 0);
        EXPECT_EQ(stats.bucket_max[bucket], 0u)
            << "bucket " << ulpgrad::fma_error_bounds[bucket].range;
        EXPECT_LE(stats.bucket_max[bucket],
                  static_cast<unsigned>(ulpgrad::fma_error_bounds[bucket].max_ulp));
    }
}

TEST(Fma, AgreesWithCorrectlyRoundedBinary64FmaOnRandomFiniteTriples) {
    std::uint32_t state = 0x51F15EEDu;
    for (int i = 0; i < 100000; ++i) {
        const std::uint32_t xb = next_random(&state);
        const std::uint32_t yb = next_random(&state);
        const std::uint32_t zb = next_random(&state);
        if ((xb & 0x7F800000u) == 0x7F800000u ||
            (yb & 0x7F800000u) == 0x7F800000u ||
            (zb & 0x7F800000u) == 0x7F800000u) {
            continue;
        }
        const float x = from_bits(xb);
        const float y = from_bits(yb);
        const float z = from_bits(zb);
        const float expected = std::fmaf(x, y, z);
        EXPECT_EQ(bits_of(ulpgrad::fma(x, y, z)), bits_of(expected))
            << "x=0x" << std::hex << xb << " y=0x" << yb << " z=0x" << zb << std::dec;
    }
}

TEST(Fma, SpecialTableInvalidProductsPayloadsAndInfinities) {
    expect_bits(ulpgrad::fma(from_bits(kPosZero), from_bits(kPosInf), from_bits(kQuietNan)),
                kQuietNan);
    expect_bits(ulpgrad::fma(from_bits(kNegInf), from_bits(kNegZero), from_bits(0xFFA12345u)),
                kQuietNan);
    expect_bits(ulpgrad::fma(from_bits(kPosOne), from_bits(kNegInf), from_bits(kPosInf)),
                kQuietNan);
    expect_bits(ulpgrad::fma(from_bits(kPosInf), from_bits(kPosOne), from_bits(kNegInf)),
                kQuietNan);
    expect_bits(ulpgrad::fma(from_bits(kPosInf), from_bits(kPosOne), from_bits(kPosOne)),
                kPosInf);
    expect_bits(ulpgrad::fma(from_bits(kNegOne), from_bits(kNegInf), from_bits(kPosInf)),
                kPosInf);
    expect_bits(ulpgrad::fma(from_bits(kNegOne), from_bits(kPosInf), from_bits(kNegInf)),
                kNegInf);
    expect_bits(ulpgrad::fma(from_bits(kPosOne), from_bits(kPosOne), from_bits(kNegInf)),
                kNegInf);
    expect_bits(ulpgrad::fma(from_bits(kPosZero), from_bits(kPosZero), from_bits(kNegInf)),
                kNegInf);
    expect_bits(ulpgrad::fma(from_bits(0x7FC00001u), from_bits(kMinSubnormal), from_bits(kPosInf)),
                0x7FC00001u);
    expect_bits(ulpgrad::fma(from_bits(kPosOne), from_bits(0x7F800001u), from_bits(kPosOne)),
                0x7F800001u);
    expect_bits(ulpgrad::fma(from_bits(kPosOne), from_bits(kPosOne), from_bits(0xFFA12345u)),
                0xFFA12345u);
    expect_bits(ulpgrad::fma(from_bits(0x7FC00001u), from_bits(0x7F800001u),
                             from_bits(0xFFA12345u)),
                0x7FC00001u);
}

TEST(Fma, SignedZerosAndExactCancellation) {
    expect_bits(ulpgrad::fma(from_bits(kPosZero), from_bits(kPosOne), from_bits(kPosZero)),
                kPosZero);
    expect_bits(ulpgrad::fma(from_bits(kNegZero), from_bits(kPosOne), from_bits(kNegZero)),
                kNegZero);
    expect_bits(ulpgrad::fma(from_bits(kNegZero), from_bits(kPosOne), from_bits(kPosZero)),
                kPosZero);
    expect_bits(ulpgrad::fma(from_bits(kPosZero), from_bits(kNegOne), from_bits(kNegZero)),
                kNegZero);
    expect_bits(ulpgrad::fma(from_bits(kPosOne), from_bits(kPosOne), from_bits(kNegOne)),
                kPosZero);
    expect_bits(ulpgrad::fma(from_bits(kNegOne), from_bits(kPosOne), from_bits(kPosOne)),
                kPosZero);
    expect_bits(ulpgrad::fma(from_bits(kNegZero), from_bits(kPosOne), from_bits(kPosOne)),
                kPosOne);
    expect_bits(ulpgrad::fma(from_bits(kPosZero), from_bits(kNegOne), from_bits(0x40400000u)),
                0x40400000u);
}

TEST(Fma, TiesSubnormalResultsAndExactFallbacks) {
    // 1 + 2^-24 is the midpoint between 1 and 1 + 2^-23: ties to even, 1.
    expect_bits(ulpgrad::fma(1.0f, 1.0f, from_bits(0x33800000u)), kPosOne);
    // 1 + 3*2^-24 is the midpoint between 1 + 2^-23 and 1 + 2^-22: ties to even, the latter.
    expect_bits(ulpgrad::fma(1.0f, 1.0f, from_bits(0x34400000u)), 0x3F800002u);
    // 1 - 2^-25 is the midpoint between 1 - 2^-24 and 1: ties to even, 1.
    expect_bits(ulpgrad::fma(1.0f, 1.0f, from_bits(0x33000000u)), kPosOne);
    // 2^-126 * (1 + 2^-23) - 2^-126 is exactly the smallest subnormal.
    expect_bits(ulpgrad::fma(from_bits(kMinNormal), from_bits(0x3F800001u),
                             from_bits(kMinNormal | 0x80000000u)),
                kMinSubnormal);
    // 2 * FLT_MAX - FLT_MAX: the exact product is outside float32, the sum is finite.
    expect_bits(ulpgrad::fma(from_bits(kMaxFinite), 2.0f, from_bits(kMaxFinite | 0x80000000u)),
                kMaxFinite);
    expect_bits(ulpgrad::fma(from_bits(kMaxFinite), 2.0f, 0.0f), kPosInf);
    expect_bits(ulpgrad::fma(from_bits(kMaxFinite | 0x80000000u), 2.0f, 0.0f), kNegInf);
    // Underflow and the subnormal rounding grid.
    expect_bits(ulpgrad::fma(from_bits(kMinSubnormal), 0.5f, 0.0f), kPosZero);
    expect_bits(ulpgrad::fma(from_bits(kMinSubnormal), 0.5f, from_bits(kMinSubnormal)),
                0x00000002u);
    expect_bits(ulpgrad::fma(from_bits(kMinSubnormal), from_bits(kMinSubnormal), 0.0f),
                kPosZero);
    expect_bits(ulpgrad::fma(from_bits(kMinSubnormal), from_bits(kMinSubnormal | 0x80000000u),
                             0.0f),
                kNegZero);
    expect_bits(ulpgrad::fma(3.0f, 4.0f, -12.0f), kPosZero);
}

}  // namespace
