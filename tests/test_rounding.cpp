#include <ulpgrad/detail/bits.h>
#include <ulpgrad/rounding.h>
#include <ulpgrad/tables.h>

#include <gtest/gtest.h>

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "reference_csv.h"

namespace {

using ulpgrad::detail::bit_pattern_to_float;
using ulpgrad::detail::float_to_bit_pattern;

constexpr int kBucketCount = ulpgrad::ceil_error_bounds_count;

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

float from_bits(std::uint32_t bits) { return bit_pattern_to_float(bits); }

// Keep a signalling NaN out of MSVC's constant pool: constant-folding a
// signalling pattern into a float literal quiets it before the call.
float from_bits_opaque(std::uint32_t bits) {
    volatile std::uint32_t stored = bits;
    return bit_pattern_to_float(stored);
}

void expect_bits(float actual, std::uint32_t expected) {
    EXPECT_EQ(float_to_bit_pattern(actual), expected)
        << "got 0x" << std::hex << float_to_bit_pattern(actual) << ", expected 0x" << expected
        << std::dec;
}

struct FloatRounding {
    const char* name;
    float (*evaluate)(float);
    const ulpgrad::ErrorBound* bounds;
    int count;
    int max_ulp;
};

constexpr FloatRounding kFloatFunctions[] = {
    {"ceil", &ulpgrad::ceil, ulpgrad::ceil_error_bounds, ulpgrad::ceil_error_bounds_count,
     ulpgrad::ceil_max_ulp},
    {"floor", &ulpgrad::floor, ulpgrad::floor_error_bounds, ulpgrad::floor_error_bounds_count,
     ulpgrad::floor_max_ulp},
    {"trunc", &ulpgrad::trunc, ulpgrad::trunc_error_bounds, ulpgrad::trunc_error_bounds_count,
     ulpgrad::trunc_max_ulp},
    {"round", &ulpgrad::round, ulpgrad::round_error_bounds, ulpgrad::round_error_bounds_count,
     ulpgrad::round_max_ulp},
};

struct IntegerRounding {
    const char* name;
    long long (*evaluate)(float);
    const ulpgrad::ExactBound* bounds;
    int count;
    int max_mismatches;
};

long long lround_value(float x) { return static_cast<long long>(ulpgrad::lround(x)); }

constexpr IntegerRounding kIntegerFunctions[] = {
    {"lround", &lround_value, ulpgrad::lround_exact_bounds, ulpgrad::lround_exact_bounds_count,
     ulpgrad::lround_max_mismatches},
    {"llround", &ulpgrad::llround, ulpgrad::llround_exact_bounds,
     ulpgrad::llround_exact_bounds_count, ulpgrad::llround_max_mismatches},
};

struct ModeGuard {
    ~ModeGuard() { std::fesetround(FE_TONEAREST); }
};

}  // namespace

TEST(Rounding, FloatGoldenReferenceExactAndAllBuckets) {
    for (const FloatRounding& function : kFloatFunctions) {
        SCOPED_TRACE(function.name);
        const std::string path =
            std::string(ULPGRAD_TEST_DATA_DIR) + "/reference/" + function.name + ".csv";
        ulpgrad_reference::File file;
        std::string error;
        ASSERT_TRUE(ulpgrad_reference::read(path, &file, &error)) << error;
        ASSERT_EQ(file.arity, 1);
        ASSERT_EQ(file.outputs, 1);
        ASSERT_EQ(file.output_type(0), ulpgrad_reference::OutputType::kBinary32);
        EXPECT_EQ(function.max_ulp, 0);
        EXPECT_EQ(function.count, kBucketCount);
        ASSERT_GT(file.rows(), 5000u);

        long long bucket_points[kBucketCount] = {};
        for (std::size_t row = 0; row < file.rows(); ++row) {
            const std::uint32_t input = file.input(row, 0);
            const std::uint32_t expected = file.output(row, 0);
            const float actual = function.evaluate(from_bits(input));
            EXPECT_EQ(float_to_bit_pattern(actual), expected)
                << function.name << " row " << row << " input 0x" << std::hex << input
                << ", expected 0x" << expected << ", got 0x" << float_to_bit_pattern(actual)
                << std::dec;
            if (!is_nan_bits(input)) {
                ++bucket_points[bucket_of(input & 0x7FFFFFFFu)];
            }
        }
        for (int bucket = 0; bucket < kBucketCount; ++bucket) {
            EXPECT_EQ(bucket_points[bucket], function.bounds[bucket].points)
                << function.name << " bucket " << function.bounds[bucket].range;
            EXPECT_GT(bucket_points[bucket], 0)
                << function.name << " bucket " << function.bounds[bucket].range;
            EXPECT_EQ(function.bounds[bucket].max_ulp, 0);
        }
    }
}

TEST(Rounding, IntegerGoldenReferenceExactAndAllBuckets) {
    for (const IntegerRounding& function : kIntegerFunctions) {
        SCOPED_TRACE(function.name);
        const std::string path =
            std::string(ULPGRAD_TEST_DATA_DIR) + "/reference/" + function.name + ".csv";
        ulpgrad_reference::File file;
        std::string error;
        ASSERT_TRUE(ulpgrad_reference::read(path, &file, &error)) << error;
        ASSERT_EQ(file.arity, 1);
        ASSERT_EQ(file.outputs, 1);
        ASSERT_EQ(file.output_type(0), ulpgrad_reference::OutputType::kInt64);
        EXPECT_EQ(function.max_mismatches, 0);
        EXPECT_EQ(function.count, kBucketCount);
        ASSERT_GT(file.rows(), 5000u);

        long long bucket_points[kBucketCount] = {};
        for (std::size_t row = 0; row < file.rows(); ++row) {
            const std::uint32_t input = file.input(row, 0);
            const long long expected = file.output_int64(row, 0);
            const long long actual = function.evaluate(from_bits(input));
            EXPECT_EQ(actual, expected) << function.name << " row " << row << " input 0x"
                                        << std::hex << input << std::dec;
            ++bucket_points[bucket_of(input & 0x7FFFFFFFu)];
        }
        for (int bucket = 0; bucket < kBucketCount; ++bucket) {
            EXPECT_EQ(bucket_points[bucket], function.bounds[bucket].points)
                << function.name << " bucket " << function.bounds[bucket].range;
            EXPECT_GT(bucket_points[bucket], 0)
                << function.name << " bucket " << function.bounds[bucket].range;
            EXPECT_EQ(function.bounds[bucket].max_mismatches, 0);
        }
    }
}

TEST(Rounding, SpecialValuesAndSignedZeros) {
    constexpr std::uint32_t kPosZero = 0x00000000u;
    constexpr std::uint32_t kNegZero = 0x80000000u;
    constexpr std::uint32_t kPosInf = 0x7F800000u;
    constexpr std::uint32_t kNegInf = 0xFF800000u;
    constexpr std::uint32_t kOne = 0x3F800000u;
    constexpr std::uint32_t kNegOne = 0xBF800000u;
    constexpr std::uint32_t kHalf = 0x3F000000u;
    constexpr std::uint32_t kNegHalf = 0xBF000000u;
    constexpr std::uint32_t kNan = 0x7FC00001u;
    constexpr std::uint32_t kNegNan = 0xFFA12345u;

    expect_bits(ulpgrad::ceil(from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::ceil(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::ceil(from_bits(kHalf)), kOne);
    expect_bits(ulpgrad::ceil(from_bits(kNegHalf)), kNegZero);
    expect_bits(ulpgrad::ceil(from_bits(0x00000001u)), kOne);
    expect_bits(ulpgrad::ceil(from_bits(0x80000001u)), kNegZero);
    expect_bits(ulpgrad::ceil(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::ceil(from_bits(kNegInf)), kNegInf);
    expect_bits(ulpgrad::ceil(from_bits(kNan)), kNan);
    expect_bits(ulpgrad::ceil(from_bits_opaque(kNegNan)), kNegNan);

    expect_bits(ulpgrad::floor(from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::floor(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::floor(from_bits(kHalf)), kPosZero);
    expect_bits(ulpgrad::floor(from_bits(kNegHalf)), kNegOne);
    expect_bits(ulpgrad::floor(from_bits(0x00000001u)), kPosZero);
    expect_bits(ulpgrad::floor(from_bits(0x80000001u)), kNegOne);
    expect_bits(ulpgrad::floor(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::floor(from_bits(kNegInf)), kNegInf);
    expect_bits(ulpgrad::floor(from_bits(kNan)), kNan);

    expect_bits(ulpgrad::trunc(from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::trunc(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::trunc(from_bits(kHalf)), kPosZero);
    expect_bits(ulpgrad::trunc(from_bits(kNegHalf)), kNegZero);
    expect_bits(ulpgrad::trunc(from_bits(0x00000001u)), kPosZero);
    expect_bits(ulpgrad::trunc(from_bits(0x80000001u)), kNegZero);
    expect_bits(ulpgrad::trunc(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::trunc(from_bits(kNegInf)), kNegInf);
    expect_bits(ulpgrad::trunc(from_bits(kNan)), kNan);

    expect_bits(ulpgrad::round(from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::round(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::round(from_bits(kHalf)), kOne);
    expect_bits(ulpgrad::round(from_bits(kNegHalf)), kNegOne);
    expect_bits(ulpgrad::round(from_bits(0x3FC00000u)), 0x40000000u);  // 1.5 -> 2
    expect_bits(ulpgrad::round(from_bits(0xBFC00000u)), 0xC0000000u);  // -1.5 -> -2
    expect_bits(ulpgrad::round(from_bits(0x40200000u)), 0x40400000u);  // 2.5 -> 3
    expect_bits(ulpgrad::round(from_bits(0xC0200000u)), 0xC0400000u);  // -2.5 -> -3
    expect_bits(ulpgrad::round(from_bits(0x00000001u)), kPosZero);
    expect_bits(ulpgrad::round(from_bits(0x80000001u)), kNegZero);
    expect_bits(ulpgrad::round(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::round(from_bits(kNegInf)), kNegInf);
    expect_bits(ulpgrad::round(from_bits(kNan)), kNan);
}

TEST(Rounding, HalfwayAwayFromZeroAndLargeIntegerBoundaries) {
    expect_bits(ulpgrad::round(0.49999997f), 0x00000000u);
    expect_bits(ulpgrad::round(-0.49999997f), 0x80000000u);
    expect_bits(ulpgrad::round(8388607.5f), 0x4B000000u);   // 2^23
    expect_bits(ulpgrad::round(-8388607.5f), 0xCB000000u);
    expect_bits(ulpgrad::round(8388608.0f), 0x4B000000u);   // already integral
    expect_bits(ulpgrad::ceil(8388607.5f), 0x4B000000u);
    expect_bits(ulpgrad::floor(-8388607.5f), 0xCB000000u);
    expect_bits(ulpgrad::trunc(-8388607.5f), float_to_bit_pattern(-8388607.0f));
    expect_bits(ulpgrad::ceil(1.0e30f), float_to_bit_pattern(1.0e30f));

    EXPECT_EQ(lround_value(0.5f), 1);
    EXPECT_EQ(lround_value(-0.5f), -1);
    EXPECT_EQ(lround_value(1.5f), 2);
    EXPECT_EQ(lround_value(-1.5f), -2);
    EXPECT_EQ(lround_value(2.5f), 3);
    EXPECT_EQ(lround_value(-2.5f), -3);
    EXPECT_EQ(lround_value(2147483520.0f), 2147483520LL);
    EXPECT_EQ(lround_value(-2147483648.0f), -2147483648LL);

    const float below_two_63 = std::nextafter(std::ldexp(1.0f, 63), 0.0f);
    const long long below_expected = static_cast<long long>(below_two_63);
    EXPECT_EQ(ulpgrad::llround(below_two_63), below_expected);
    EXPECT_EQ(ulpgrad::llround(std::ldexp(1.0f, 63)), std::numeric_limits<long long>::min());
    EXPECT_EQ(ulpgrad::llround(-std::ldexp(1.0f, 63)), std::numeric_limits<long long>::min());
    EXPECT_EQ(ulpgrad::llround(1.0e30f), std::numeric_limits<long long>::min());
    EXPECT_EQ(ulpgrad::llround(from_bits(0x7F800000u)), std::numeric_limits<long long>::min());
    EXPECT_EQ(ulpgrad::llround(from_bits(0xFF800000u)), std::numeric_limits<long long>::min());
    EXPECT_EQ(ulpgrad::llround(from_bits(0x7FC00001u)), std::numeric_limits<long long>::min());
}

TEST(Rounding, LroundFollowsLongWidthAndReturnsLongMinOutOfRange) {
    const long long long_min = std::numeric_limits<long>::min();
    EXPECT_EQ(lround_value(1.0e30f), long_min);
    EXPECT_EQ(lround_value(from_bits(0x7F800000u)), long_min);
    EXPECT_EQ(lround_value(from_bits(0xFF800000u)), long_min);
    EXPECT_EQ(lround_value(from_bits(0x7FC00001u)), long_min);
    if constexpr (sizeof(long) == 4) {
        EXPECT_EQ(lround_value(2147483648.0f), long_min);
        EXPECT_EQ(lround_value(-2147483904.0f), long_min);
    } else {
        ASSERT_EQ(sizeof(long), 8u);
        EXPECT_EQ(lround_value(2147483648.0f), 2147483648LL);
        EXPECT_EQ(lround_value(-2147483904.0f), -2147483904LL);
        EXPECT_EQ(lround_value(std::ldexp(1.0f, 63)), long_min);
    }
}

TEST(Rounding, IndependentOfTheFloatingPointRoundingMode) {
    ModeGuard guard;
    const std::uint32_t patterns[] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007FFFFFu, 0x807FFFFFu,
        0x3F000000u, 0xBF000000u, 0x3FC00000u, 0xBFC00000u, 0x40200000u, 0xC0200000u,
        0x4AFFFF80u, 0xCAFFFF80u, 0x4B000000u, 0x4F000000u, 0xCF000000u, 0x5F000000u,
        0x7F7FFFFFu, 0xFF7FFFFFu, 0x7F800000u, 0xFF800000u, 0x7FC00001u, 0xFFA12345u,
    };
    float baseline_float[sizeof patterns / sizeof patterns[0]][4];
    long long baseline_int[sizeof patterns / sizeof patterns[0]][2];
    ASSERT_EQ(std::fesetround(FE_TONEAREST), 0);
    for (std::size_t i = 0; i < sizeof patterns / sizeof patterns[0]; ++i) {
        const float x = from_bits(patterns[i]);
        baseline_float[i][0] = ulpgrad::ceil(x);
        baseline_float[i][1] = ulpgrad::floor(x);
        baseline_float[i][2] = ulpgrad::trunc(x);
        baseline_float[i][3] = ulpgrad::round(x);
        baseline_int[i][0] = lround_value(x);
        baseline_int[i][1] = ulpgrad::llround(x);
    }
    const int modes[] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
    for (const int mode : modes) {
        const int was_set = std::fesetround(mode);
        ASSERT_EQ(was_set, 0) << "fesetround(" << mode << ") failed";
        EXPECT_EQ(std::fegetround(), mode);
        for (std::size_t i = 0; i < sizeof patterns / sizeof patterns[0]; ++i) {
            const float x = from_bits(patterns[i]);
            EXPECT_EQ(float_to_bit_pattern(ulpgrad::ceil(x)),
                      float_to_bit_pattern(baseline_float[i][0]))
                << "mode " << mode << " ceil 0x" << std::hex << patterns[i];
            EXPECT_EQ(float_to_bit_pattern(ulpgrad::floor(x)),
                      float_to_bit_pattern(baseline_float[i][1]))
                << "mode " << mode << " floor 0x" << std::hex << patterns[i];
            EXPECT_EQ(float_to_bit_pattern(ulpgrad::trunc(x)),
                      float_to_bit_pattern(baseline_float[i][2]))
                << "mode " << mode << " trunc 0x" << std::hex << patterns[i];
            EXPECT_EQ(float_to_bit_pattern(ulpgrad::round(x)),
                      float_to_bit_pattern(baseline_float[i][3]))
                << "mode " << mode << " round 0x" << std::hex << patterns[i];
            EXPECT_EQ(lround_value(x), baseline_int[i][0])
                << "mode " << mode << " lround 0x" << std::hex << patterns[i];
            EXPECT_EQ(ulpgrad::llround(x), baseline_int[i][1])
                << "mode " << mode << " llround 0x" << std::hex << patterns[i];
        }
    }
    ASSERT_EQ(std::fesetround(FE_TONEAREST), 0);
}
