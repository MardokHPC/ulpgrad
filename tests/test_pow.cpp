#include <ulpgrad/detail/bits.h>
#include <ulpgrad/pow.h>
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
constexpr int kBucketCount = ulpgrad::pow_error_bounds_count;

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

// Reads a golden file through tools/reference_csv.h, the one reader of the format.
std::vector<Record> read_golden(const std::string& path, std::string* error) {
    ulpgrad_reference::File file;
    std::vector<Record> points;
    if (!ulpgrad_reference::read(path, &file, error)) {
        return points;
    }
    if (file.arity != 2 || file.outputs != 1) {
        *error = path + " declares arity " + std::to_string(file.arity) + " and " +
                 std::to_string(file.outputs) + " outputs, pow is 2 and 1";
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

Stats measure(const std::vector<Record>& points) {
    Stats stats;
    for (const Record& point : points) {
        const float x = bit_pattern_to_float(point.inputs[0]);
        const float y = bit_pattern_to_float(point.inputs[1]);
        const bool argument_is_nan = is_nan_bits(point.inputs[0]) || is_nan_bits(point.inputs[1]);
        const float result = ulpgrad::pow(x, y);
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

void check_golden(long long expected_nan_inputs) {
    std::string error;
    const std::vector<Record> points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference/pow.csv", &error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_FALSE(points.empty());

    const Stats stats = measure(points);
    SCOPED_TRACE("pow, golden points " + std::to_string(points.size()));
    EXPECT_EQ(stats.nan_inputs, expected_nan_inputs)
        << "the NaN arguments of the sample moved: a payload row is a contract";
    EXPECT_EQ(stats.nan_mismatches, 0) << "a NaN must round-trip and the 9.2.1 rules must win";
    EXPECT_EQ(stats.measured,
              static_cast<long long>(points.size()) - stats.nan_inputs - stats.nan_results);
    EXPECT_LE(stats.max_ulp, static_cast<unsigned>(ulpgrad::pow_max_ulp))
        << "worst input 0x" << std::hex << stats.worst_inputs[0] << " 0x"
        << stats.worst_inputs[1] << std::dec << ", measured " << stats.max_ulp
        << " ULP against a declared " << ulpgrad::pow_max_ulp;
    EXPECT_GT(stats.measured, 5000);
    for (int bucket = 0; bucket < kBucketCount; ++bucket) {
        EXPECT_EQ(stats.bucket_points[bucket], ulpgrad::pow_error_bounds[bucket].points)
            << "bucket " << ulpgrad::pow_error_bounds[bucket].range
            << ": the test and tools/measure_bounds.cpp disagree on which points land here";
        EXPECT_LE(stats.bucket_max[bucket],
                  static_cast<unsigned>(ulpgrad::pow_error_bounds[bucket].max_ulp))
            << "bucket " << ulpgrad::pow_error_bounds[bucket].range << " measured "
            << stats.bucket_max[bucket] << " ULP against a declared "
            << ulpgrad::pow_error_bounds[bucket].max_ulp;
    }
}

std::uint32_t bits_of(float value) { return float_to_bit_pattern(value); }

float from_bits(std::uint32_t bits) { return bit_pattern_to_float(bits); }

constexpr std::uint32_t kPosZero = 0x00000000u;
constexpr std::uint32_t kNegZero = 0x80000000u;
constexpr std::uint32_t kPosInf = 0x7F800000u;
constexpr std::uint32_t kNegInf = 0xFF800000u;
constexpr std::uint32_t kOne = 0x3F800000u;
constexpr std::uint32_t kMinSubnormal = 0x00000001u;
constexpr std::uint32_t kMinNormal = 0x00800000u;
constexpr std::uint32_t kLargestFinite = 0x7F7FFFFFu;
constexpr std::uint32_t kQuietNan = 0x7FC00000u;

}  // namespace

// ----------------------------------------------------------------------------- //
// The function against the golden reference
// ----------------------------------------------------------------------------- //

TEST(Pow, GoldenReferenceUlpIsWithinDeclaredBound) { check_golden(51); }

// ----------------------------------------------------------------------------- //
// Contract and structure
// ----------------------------------------------------------------------------- //

TEST(Pow, PowersOfTwoLandOnTheExactPattern) {
    // 2^k is exact across the normal range and on the subnormal grid; the tie at
    // k = -150 is the one point allowed to sit one ULP either side of zero.
    for (int k = -126; k <= 127; ++k) {
        const std::uint32_t expected = static_cast<std::uint32_t>(k + 127) << 23;
        EXPECT_EQ(bits_of(ulpgrad::pow(2.0f, static_cast<float>(k))), expected)
            << "2^" << k;
    }
    for (int k = -149; k < -126; ++k) {
        const std::uint32_t expected = 1u << (k + 149);
        EXPECT_EQ(bits_of(ulpgrad::pow(2.0f, static_cast<float>(k))), expected)
            << "2^" << k;
    }
    EXPECT_LE(ulp_distance(ulpgrad::pow(2.0f, -150.0f), 0.0f),
              static_cast<unsigned>(ulpgrad::pow_max_ulp));
    EXPECT_EQ(bits_of(ulpgrad::pow(2.0f, 128.0f)), kPosInf);
    EXPECT_EQ(bits_of(ulpgrad::pow(2.0f, -151.0f)), kPosZero);
}

TEST(Pow, FirstAndSecondPowerAndReciprocalStayInsideTheBound) {
    const std::uint32_t patterns[] = {
        kMinSubnormal, 0x00000002u, 0x007FFFFFu, kMinNormal, 0x3F000000u,
        0x3F800001u, 0x3F7FFFFFu, 0x3FC00000u, 0x40000000u, 0x40400000u,
        0x5F000000u, kLargestFinite,
    };
    for (const std::uint32_t bits : patterns) {
        const float x = from_bits(bits);
        SCOPED_TRACE("x = 0x" + std::to_string(bits));
        EXPECT_EQ(bits_of(ulpgrad::pow(x, 1.0f)), bits) << "x^1 is x";
        const float reciprocal = 1.0f / x;
        EXPECT_LE(ulp_distance(ulpgrad::pow(x, -1.0f), reciprocal),
                  static_cast<unsigned>(ulpgrad::pow_max_ulp))
            << "x^-1 against the correctly rounded reciprocal";
        const float squared = static_cast<float>(static_cast<double>(x) *
                                                 static_cast<double>(x));
        EXPECT_LE(ulp_distance(ulpgrad::pow(x, 2.0f), squared),
                  static_cast<unsigned>(ulpgrad::pow_max_ulp))
            << "x^2 against the single-rounded product";
        EXPECT_LE(ulp_distance(ulpgrad::pow(-x, 1.0f), -x),
                  static_cast<unsigned>(ulpgrad::pow_max_ulp));
    }
    // Exact squares: sqrt(4) = 2, sqrt(9) = 3, sqrt(0.25) = 0.5.
    EXPECT_EQ(bits_of(ulpgrad::pow(4.0f, 0.5f)), bits_of(2.0f));
    EXPECT_EQ(bits_of(ulpgrad::pow(9.0f, 0.5f)), bits_of(3.0f));
    EXPECT_EQ(bits_of(ulpgrad::pow(0.25f, 0.5f)), bits_of(0.5f));
    EXPECT_EQ(bits_of(ulpgrad::pow(1024.0f, 0.5f)), bits_of(32.0f));
}

TEST(Pow, SubnormalArgumentsAndResultsAreNotFlushed) {
    // The base is subnormal: y = 1 returns it exactly, y = 2 underflows to +0.
    EXPECT_EQ(bits_of(ulpgrad::pow(from_bits(kMinSubnormal), 1.0f)), kMinSubnormal);
    EXPECT_EQ(bits_of(ulpgrad::pow(from_bits(kMinSubnormal | 0x80000000u), 1.0f)),
              kMinSubnormal | 0x80000000u);
    EXPECT_EQ(bits_of(ulpgrad::pow(from_bits(kMinSubnormal), 2.0f)), kPosZero);
    EXPECT_EQ(bits_of(ulpgrad::pow(from_bits(kMinSubnormal | 0x80000000u), 2.0f)),
              kPosZero);
    EXPECT_EQ(bits_of(ulpgrad::pow(from_bits(kMinSubnormal | 0x80000000u), 3.0f)),
              kNegZero);
    EXPECT_EQ(bits_of(ulpgrad::pow(from_bits(kMinSubnormal), -1.0f)), kPosInf);
    // The square root of the smallest subnormal is a normal float32.
    const float root = ulpgrad::pow(from_bits(kMinSubnormal), 0.5f);
    const float expected_root =
        static_cast<float>(std::sqrt(static_cast<double>(from_bits(kMinSubnormal))));
    EXPECT_LE(ulp_distance(root, expected_root),
              static_cast<unsigned>(ulpgrad::pow_max_ulp));
    // A subnormal exponent is non-zero: 2^(2^-149) rounds to 1 exactly.
    EXPECT_EQ(bits_of(ulpgrad::pow(2.0f, from_bits(kMinSubnormal))), kOne);
    EXPECT_EQ(bits_of(ulpgrad::pow(2.0f, from_bits(kMinSubnormal | 0x80000000u))), kOne);
    // A subnormal exponent with a negative base is not an integer.
    EXPECT_EQ(bits_of(ulpgrad::pow(-2.0f, from_bits(kMinSubnormal))), kQuietNan);
}

TEST(Pow, ResultSignFollowsAnOddNegativeBase) {
    // For a negative base and an integer exponent the magnitude is the same as
    // for the positive base; only the sign bit differs, and only for odd y.
    const std::uint32_t magnitudes[] = {0x3F000000u, 0x3FC00000u, 0x40000000u,
                                        0x40400000u, 0x40800000u, 0x41200000u};
    for (const std::uint32_t bits : magnitudes) {
        const float x = from_bits(bits);
        const float positive = ulpgrad::pow(x, 3.0f);
        const std::uint32_t negative = bits_of(ulpgrad::pow(-x, 3.0f));
        EXPECT_EQ(negative, bits_of(positive) | 0x80000000u)
            << "odd exponent keeps the magnitude and sets the sign";
        const std::uint32_t even = bits_of(ulpgrad::pow(-x, 2.0f));
        EXPECT_EQ(even, bits_of(ulpgrad::pow(x, 2.0f)))
            << "even exponent clears the sign";
    }
    // Very large integer exponents are even, so the sign is positive.
    EXPECT_EQ(bits_of(ulpgrad::pow(-2.0f, 1.0e30f)), kPosInf);
    EXPECT_EQ(bits_of(ulpgrad::pow(-2.0f, -1.0e30f)), kPosZero);
    EXPECT_EQ(bits_of(ulpgrad::pow(-2.0f, 129.0f)), kNegInf);
    EXPECT_EQ(bits_of(ulpgrad::pow(-2.0f, 130.0f)), kPosInf);
    EXPECT_EQ(bits_of(ulpgrad::pow(-2.0f, -201.0f)), kNegZero);
    EXPECT_EQ(bits_of(ulpgrad::pow(-2.0f, -202.0f)), kPosZero);
}

TEST(Pow, BinadeSweepStaysInsideTheDeclaredBoundAgainstAGoldenSubset) {
    // The committed golden file carries the measurement; here a coarse grid of
    // exponents repeats the square root identity and the parity sign on points
    // the sample does not share.
    for (std::uint32_t field = 1; field < 255; field += 7) {
        for (const std::uint32_t fraction : {0x000000u, 0x200000u, 0x400000u, 0x600000u}) {
            const std::uint32_t magnitude = (field << 23) | fraction;
            const float x = from_bits(magnitude);
            const float squared = ulpgrad::pow(x, 2.0f);
            const float product = static_cast<float>(static_cast<double>(x) *
                                                      static_cast<double>(x));
            EXPECT_LE(ulp_distance(squared, product),
                      static_cast<unsigned>(ulpgrad::pow_max_ulp))
                << "0x" << std::hex << magnitude << " squared";
            const float root = ulpgrad::pow(x, 0.5f);
            const float expected_root = static_cast<float>(std::sqrt(static_cast<double>(x)));
            EXPECT_LE(ulp_distance(root, expected_root),
                      static_cast<unsigned>(ulpgrad::pow_max_ulp))
                << "0x" << std::hex << magnitude << " square root";
            const float negative = ulpgrad::pow(-x, 3.0f);
            const float positive = ulpgrad::pow(x, 3.0f);
            EXPECT_EQ(bits_of(negative), bits_of(positive) | 0x80000000u)
                << "0x" << std::hex << magnitude << " cubed";
        }
    }
}

TEST(Pow, OneUlpBucketsDocumentTheirWorstGoldenPoints) {
    // The seven buckets where the float32 double-float core reaches 1 ULP: the
    // golden reference bit and the bucket the point lands in (max |x|, |y|).
    struct Case {
        std::uint32_t x;
        std::uint32_t y;
        std::uint32_t reference;
        int bucket;
    };
    const Case cases[] = {
        {0x3E3A77AEu, 0xBE1708F3u, 0x3FA48E21u, 0},  // [0, 1)
        {0x2BF34F86u, 0xBFB003ACu, 0x5A5456D6u, 1},  // [1, 2)
        {0x2A259EECu, 0x40427EC0u, 0x000AF411u, 2},  // [2, 4), subnormal result
        {0x3F6C69DCu, 0xC0B0B3F7u, 0x3FC6A6BFu, 3},  // [4, 8)
        {0x3C6367C9u, 0x419929CFu, 0x0467AE71u, 5},  // [16, 32)
        {0x41200000u, 0xC217B81Bu, 0x007FFF2Bu, 6},  // [32, 64)
        {0x531715A6u, 0xC04E8FB0u, 0x0051D5EDu, 7},  // [64, inf), subnormal result
    };
    for (const Case& c : cases) {
        const unsigned distance =
            ulp_distance(ulpgrad::pow(from_bits(c.x), from_bits(c.y)), from_bits(c.reference));
        EXPECT_EQ(distance, 1u) << "0x" << std::hex << c.x << " 0x" << c.y;
        EXPECT_LE(distance, static_cast<unsigned>(ulpgrad::pow_error_bounds[c.bucket].max_ulp))
            << "bucket " << ulpgrad::pow_error_bounds[c.bucket].range;
    }
    // The sqrt near-tie just below 1 rounds up: one ULP in the [0, 1) bucket.
    EXPECT_EQ(bits_of(ulpgrad::pow(from_bits(0x3F7FFFFFu), 0.5f)), 0x3F800000u);
    EXPECT_EQ(static_cast<unsigned>(ulpgrad::pow_error_bounds[0].max_ulp), 1u);
}
