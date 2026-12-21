#include <ulpgrad/fp64/detail/fp64_bits.h>
#include <ulpgrad/fp64/rounding.h>
#include <ulpgrad/fp64/tables64.h>

#include <gtest/gtest.h>

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "measurement64.h"

namespace {

using ulpgrad::fp64::detail::bit_pattern_to_double;
using ulpgrad::fp64::detail::double_to_bit_pattern;
using ulpgrad_measure64::bucket_of;
using ulpgrad_measure64::is_nan_bits;

constexpr int kBucketCount = ulpgrad::fp64::ceil_error_bounds_count;

double from_bits(std::uint64_t bits) { return bit_pattern_to_double(bits); }

// Keep a signalling NaN out of MSVC's constant pool: constant-folding a
// signalling pattern into a double literal quiets it before the call.
double from_bits_opaque(std::uint64_t bits) {
    volatile std::uint64_t stored = bits;
    return bit_pattern_to_double(stored);
}

void expect_bits(double actual, std::uint64_t expected) {
    const std::uint64_t got = double_to_bit_pattern(actual);
    EXPECT_EQ(got, expected) << "got 0x" << std::hex << got << ", expected 0x" << expected
                             << std::dec;
}

struct DoubleRounding {
    const char* name;
    double (*evaluate)(double);
    const ulpgrad::fp64::ErrorBound* bounds;
    int count;
    int max_ulp;
};

constexpr DoubleRounding kDoubleFunctions[] = {
    {"ceil", &ulpgrad::fp64::ceil, ulpgrad::fp64::ceil_error_bounds,
     ulpgrad::fp64::ceil_error_bounds_count, ulpgrad::fp64::ceil_max_ulp},
    {"floor", &ulpgrad::fp64::floor, ulpgrad::fp64::floor_error_bounds,
     ulpgrad::fp64::floor_error_bounds_count, ulpgrad::fp64::floor_max_ulp},
    {"trunc", &ulpgrad::fp64::trunc, ulpgrad::fp64::trunc_error_bounds,
     ulpgrad::fp64::trunc_error_bounds_count, ulpgrad::fp64::trunc_max_ulp},
    {"round", &ulpgrad::fp64::round, ulpgrad::fp64::round_error_bounds,
     ulpgrad::fp64::round_error_bounds_count, ulpgrad::fp64::round_max_ulp},
};

struct IntegerRounding {
    const char* name;
    long long (*evaluate)(double);
    const ulpgrad::fp64::ExactBound* bounds;
    int count;
    int max_mismatches;
};

long long lround_value(double x) { return static_cast<long long>(ulpgrad::fp64::lround(x)); }

constexpr IntegerRounding kIntegerFunctions[] = {
    {"lround", &lround_value, ulpgrad::fp64::lround_exact_bounds,
     ulpgrad::fp64::lround_exact_bounds_count, ulpgrad::fp64::lround_max_mismatches},
    {"llround", &ulpgrad::fp64::llround, ulpgrad::fp64::llround_exact_bounds,
     ulpgrad::fp64::llround_exact_bounds_count, ulpgrad::fp64::llround_max_mismatches},
};

struct ModeGuard {
    ~ModeGuard() { std::fesetround(FE_TONEAREST); }
};

}  // namespace

TEST(Fp64Rounding, DoubleGoldenReferenceExactAndAllBuckets) {
    for (const DoubleRounding& function : kDoubleFunctions) {
        SCOPED_TRACE(function.name);
        const std::string path =
            std::string(ULPGRAD_TEST_DATA_DIR) + "/reference64/" + function.name + ".csv";
        ulpgrad_reference::File64 file;
        std::string error;
        ASSERT_TRUE(ulpgrad_reference::read64(path, &file, &error)) << error;
        ASSERT_EQ(file.arity, 1);
        ASSERT_EQ(file.outputs, 1);
        ASSERT_EQ(file.output_type(0), ulpgrad_reference::OutputType::kBinary64);
        EXPECT_EQ(function.max_ulp, 0);
        EXPECT_EQ(function.count, kBucketCount);
        ASSERT_GT(file.rows(), 5000u);

        long long bucket_points[kBucketCount] = {};
        for (std::size_t row = 0; row < file.rows(); ++row) {
            const std::uint64_t input = file.input(row, 0);
            const std::uint64_t expected = file.output(row, 0);
            const double actual = function.evaluate(from_bits(input));
            EXPECT_EQ(double_to_bit_pattern(actual), expected)
                << function.name << " row " << row << " input 0x" << std::hex << input
                << ", expected 0x" << expected << ", got 0x" << double_to_bit_pattern(actual)
                << std::dec;
            if (!is_nan_bits(input)) {
                ++bucket_points[bucket_of(input & 0x7FFFFFFFFFFFFFFFull)];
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

TEST(Fp64Rounding, IntegerGoldenReferenceExactAndAllBuckets) {
    for (const IntegerRounding& function : kIntegerFunctions) {
        SCOPED_TRACE(function.name);
        const std::string path =
            std::string(ULPGRAD_TEST_DATA_DIR) + "/reference64/" + function.name + ".csv";
        ulpgrad_reference::File64 file;
        std::string error;
        ASSERT_TRUE(ulpgrad_reference::read64(path, &file, &error)) << error;
        ASSERT_EQ(file.arity, 1);
        ASSERT_EQ(file.outputs, 1);
        ASSERT_EQ(file.output_type(0), ulpgrad_reference::OutputType::kInt64);
        EXPECT_EQ(function.max_mismatches, 0);
        EXPECT_EQ(function.count, kBucketCount);
        ASSERT_GT(file.rows(), 5000u);

        long long bucket_points[kBucketCount] = {};
        for (std::size_t row = 0; row < file.rows(); ++row) {
            const std::uint64_t input = file.input(row, 0);
            const long long expected = file.output_int64(row, 0);
            const long long actual = function.evaluate(from_bits(input));
            EXPECT_EQ(actual, expected) << function.name << " row " << row << " input 0x"
                                        << std::hex << input << std::dec;
            ++bucket_points[bucket_of(input & 0x7FFFFFFFFFFFFFFFull)];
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

TEST(Fp64Rounding, SpecialValuesAndSignedZeros) {
    constexpr std::uint64_t kPosZero = 0x0000000000000000ull;
    constexpr std::uint64_t kNegZero = 0x8000000000000000ull;
    constexpr std::uint64_t kPosInf = 0x7FF0000000000000ull;
    constexpr std::uint64_t kNegInf = 0xFFF0000000000000ull;
    constexpr std::uint64_t kOne = 0x3FF0000000000000ull;
    constexpr std::uint64_t kNegOne = 0xBFF0000000000000ull;
    constexpr std::uint64_t kHalf = 0x3FE0000000000000ull;
    constexpr std::uint64_t kNegHalf = 0xBFE0000000000000ull;
    constexpr std::uint64_t kNan = 0x7FF8000000000001ull;
    constexpr std::uint64_t kNegNan = 0xFFF123456789ABCDull;

    expect_bits(ulpgrad::fp64::ceil(from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::fp64::ceil(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::ceil(from_bits(kHalf)), kOne);
    expect_bits(ulpgrad::fp64::ceil(from_bits(kNegHalf)), kNegZero);
    expect_bits(ulpgrad::fp64::ceil(from_bits(0x0000000000000001ull)), kOne);
    expect_bits(ulpgrad::fp64::ceil(from_bits(0x8000000000000001ull)), kNegZero);
    expect_bits(ulpgrad::fp64::ceil(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::fp64::ceil(from_bits(kNegInf)), kNegInf);
    expect_bits(ulpgrad::fp64::ceil(from_bits(kNan)), kNan);
    expect_bits(ulpgrad::fp64::ceil(from_bits_opaque(kNegNan)), kNegNan);

    expect_bits(ulpgrad::fp64::floor(from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::fp64::floor(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::floor(from_bits(kHalf)), kPosZero);
    expect_bits(ulpgrad::fp64::floor(from_bits(kNegHalf)), kNegOne);
    expect_bits(ulpgrad::fp64::floor(from_bits(0x0000000000000001ull)), kPosZero);
    expect_bits(ulpgrad::fp64::floor(from_bits(0x8000000000000001ull)), kNegOne);
    expect_bits(ulpgrad::fp64::floor(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::fp64::floor(from_bits(kNegInf)), kNegInf);
    expect_bits(ulpgrad::fp64::floor(from_bits(kNan)), kNan);

    expect_bits(ulpgrad::fp64::trunc(from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::fp64::trunc(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::trunc(from_bits(kHalf)), kPosZero);
    expect_bits(ulpgrad::fp64::trunc(from_bits(kNegHalf)), kNegZero);
    expect_bits(ulpgrad::fp64::trunc(from_bits(0x0000000000000001ull)), kPosZero);
    expect_bits(ulpgrad::fp64::trunc(from_bits(0x8000000000000001ull)), kNegZero);
    expect_bits(ulpgrad::fp64::trunc(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::fp64::trunc(from_bits(kNegInf)), kNegInf);
    expect_bits(ulpgrad::fp64::trunc(from_bits(kNan)), kNan);

    expect_bits(ulpgrad::fp64::round(from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::fp64::round(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::round(from_bits(kHalf)), kOne);
    expect_bits(ulpgrad::fp64::round(from_bits(kNegHalf)), kNegOne);
    expect_bits(ulpgrad::fp64::round(from_bits(0x3FF8000000000000ull)), 0x4000000000000000ull);
    expect_bits(ulpgrad::fp64::round(from_bits(0xBFF8000000000000ull)), 0xC000000000000000ull);
    expect_bits(ulpgrad::fp64::round(from_bits(0x4004000000000000ull)), 0x4008000000000000ull);
    expect_bits(ulpgrad::fp64::round(from_bits(0xC004000000000000ull)), 0xC008000000000000ull);
    expect_bits(ulpgrad::fp64::round(from_bits(0x0000000000000001ull)), kPosZero);
    expect_bits(ulpgrad::fp64::round(from_bits(0x8000000000000001ull)), kNegZero);
    expect_bits(ulpgrad::fp64::round(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::fp64::round(from_bits(kNegInf)), kNegInf);
    expect_bits(ulpgrad::fp64::round(from_bits(kNan)), kNan);
}

TEST(Fp64Rounding, HalfwayAwayFromZeroAndLargeIntegerBoundaries) {
    expect_bits(ulpgrad::fp64::round(from_bits(0x3FDFFFFFFFFFFFFFull)), 0x0000000000000000ull);
    expect_bits(ulpgrad::fp64::round(from_bits(0xBFDFFFFFFFFFFFFFull)), 0x8000000000000000ull);
    // 2^52 - 0.5: the largest double below 2^52, halfway and away from zero to 2^52.
    expect_bits(ulpgrad::fp64::round(from_bits(0x432FFFFFFFFFFFFFull)), 0x4330000000000000ull);
    expect_bits(ulpgrad::fp64::round(from_bits(0xC32FFFFFFFFFFFFFull)), 0xC330000000000000ull);
    expect_bits(ulpgrad::fp64::ceil(from_bits(0x432FFFFFFFFFFFFFull)), 0x4330000000000000ull);
    expect_bits(ulpgrad::fp64::floor(from_bits(0xC32FFFFFFFFFFFFFull)), 0xC330000000000000ull);
    expect_bits(ulpgrad::fp64::trunc(from_bits(0xC32FFFFFFFFFFFFFull)), 0xC32FFFFFFFFFFFFEull);
    expect_bits(ulpgrad::fp64::ceil(from_bits(0x4330000000000000ull)), 0x4330000000000000ull);
    expect_bits(ulpgrad::fp64::ceil(1e300), double_to_bit_pattern(1e300));

    EXPECT_EQ(lround_value(0.5), 1);
    EXPECT_EQ(lround_value(-0.5), -1);
    EXPECT_EQ(lround_value(1.5), 2);
    EXPECT_EQ(lround_value(-1.5), -2);
    EXPECT_EQ(lround_value(2.5), 3);
    EXPECT_EQ(lround_value(-2.5), -3);
    EXPECT_EQ(lround_value(2147483647.0), 2147483647LL);
    EXPECT_EQ(lround_value(-2147483648.0), -2147483648LL);

    const double below_two_63 = std::nextafter(std::ldexp(1.0, 63), 0.0);
    const long long below_expected = static_cast<long long>(below_two_63);
    EXPECT_EQ(ulpgrad::fp64::llround(below_two_63), below_expected);
    EXPECT_EQ(ulpgrad::fp64::llround(std::ldexp(1.0, 63)), std::numeric_limits<long long>::min());
    EXPECT_EQ(ulpgrad::fp64::llround(-std::ldexp(1.0, 63)), std::numeric_limits<long long>::min());
    EXPECT_EQ(ulpgrad::fp64::llround(1.0e300), std::numeric_limits<long long>::min());
    EXPECT_EQ(ulpgrad::fp64::llround(from_bits(0x7FF0000000000000ull)),
              std::numeric_limits<long long>::min());
    EXPECT_EQ(ulpgrad::fp64::llround(from_bits(0xFFF0000000000000ull)),
              std::numeric_limits<long long>::min());
    EXPECT_EQ(ulpgrad::fp64::llround(from_bits(0x7FF8000000000001ull)),
              std::numeric_limits<long long>::min());
}

TEST(Fp64Rounding, LroundFollowsLongWidthAndReturnsLongMinOutOfRange) {
    const long long long_min = std::numeric_limits<long>::min();
    EXPECT_EQ(lround_value(1.0e30), long_min);
    EXPECT_EQ(lround_value(from_bits(0x7FF0000000000000ull)), long_min);
    EXPECT_EQ(lround_value(from_bits(0xFFF0000000000000ull)), long_min);
    EXPECT_EQ(lround_value(from_bits(0x7FF8000000000001ull)), long_min);
    if constexpr (sizeof(long) == 4) {
        EXPECT_EQ(lround_value(2147483648.0), long_min);
        EXPECT_EQ(lround_value(2147483647.5), long_min);
        EXPECT_EQ(lround_value(-2147483648.5), long_min);
    } else {
        ASSERT_EQ(sizeof(long), 8u);
        EXPECT_EQ(lround_value(2147483648.0), 2147483648LL);
        EXPECT_EQ(lround_value(2147483647.5), 2147483648LL);
        EXPECT_EQ(lround_value(-2147483648.5), -2147483649LL);
        EXPECT_EQ(lround_value(std::ldexp(1.0, 63)), long_min);
    }
}

TEST(Fp64Rounding, IndependentOfTheFloatingPointRoundingMode) {
    ModeGuard guard;
    const std::uint64_t patterns[] = {
        0x0000000000000000ull, 0x8000000000000000ull, 0x0000000000000001ull,
        0x8000000000000001ull, 0x000FFFFFFFFFFFFFull, 0x800FFFFFFFFFFFFFull,
        0x3FE0000000000000ull, 0xBFE0000000000000ull, 0x3FF8000000000000ull,
        0xBFF8000000000000ull, 0x4004000000000000ull, 0xC004000000000000ull,
        0x3FDFFFFFFFFFFFFFull, 0xBFDFFFFFFFFFFFFFull, 0x432FFFFFFFFFFFFFull,
        0xC32FFFFFFFFFFFFFull, 0x4330000000000000ull, 0x41E0000000000000ull,
        0xC1E0000000000000ull, 0x43E0000000000000ull, 0xC3E0000000000000ull,
        0x7FEFFFFFFFFFFFFFull, 0xFFEFFFFFFFFFFFFFull, 0x7FF0000000000000ull,
        0xFFF0000000000000ull, 0x7FF8000000000001ull, 0xFFF123456789ABCDull,
    };
    double baseline_float[sizeof patterns / sizeof patterns[0]][4];
    long long baseline_int[sizeof patterns / sizeof patterns[0]][2];
    ASSERT_EQ(std::fesetround(FE_TONEAREST), 0);
    for (std::size_t i = 0; i < sizeof patterns / sizeof patterns[0]; ++i) {
        const double x = from_bits(patterns[i]);
        baseline_float[i][0] = ulpgrad::fp64::ceil(x);
        baseline_float[i][1] = ulpgrad::fp64::floor(x);
        baseline_float[i][2] = ulpgrad::fp64::trunc(x);
        baseline_float[i][3] = ulpgrad::fp64::round(x);
        baseline_int[i][0] = lround_value(x);
        baseline_int[i][1] = ulpgrad::fp64::llround(x);
    }
    const int modes[] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
    for (const int mode : modes) {
        const int was_set = std::fesetround(mode);
        ASSERT_EQ(was_set, 0) << "fesetround(" << mode << ") failed";
        EXPECT_EQ(std::fegetround(), mode);
        for (std::size_t i = 0; i < sizeof patterns / sizeof patterns[0]; ++i) {
            const double x = from_bits(patterns[i]);
            EXPECT_EQ(double_to_bit_pattern(ulpgrad::fp64::ceil(x)),
                      double_to_bit_pattern(baseline_float[i][0]))
                << "mode " << mode << " ceil 0x" << std::hex << patterns[i];
            EXPECT_EQ(double_to_bit_pattern(ulpgrad::fp64::floor(x)),
                      double_to_bit_pattern(baseline_float[i][1]))
                << "mode " << mode << " floor 0x" << std::hex << patterns[i];
            EXPECT_EQ(double_to_bit_pattern(ulpgrad::fp64::trunc(x)),
                      double_to_bit_pattern(baseline_float[i][2]))
                << "mode " << mode << " trunc 0x" << std::hex << patterns[i];
            EXPECT_EQ(double_to_bit_pattern(ulpgrad::fp64::round(x)),
                      double_to_bit_pattern(baseline_float[i][3]))
                << "mode " << mode << " round 0x" << std::hex << patterns[i];
            EXPECT_EQ(lround_value(x), baseline_int[i][0])
                << "mode " << mode << " lround 0x" << std::hex << patterns[i];
            EXPECT_EQ(ulpgrad::fp64::llround(x), baseline_int[i][1])
                << "mode " << mode << " llround 0x" << std::hex << patterns[i];
        }
    }
    ASSERT_EQ(std::fesetround(FE_TONEAREST), 0);
}
