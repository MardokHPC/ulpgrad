#include <ulpgrad/detail/bits.h>
#include <ulpgrad/minmax.h>
#include <ulpgrad/tables.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <string>

#include "measurement.h"
#include "reference_csv.h"

namespace {

using ulpgrad::detail::bit_pattern_to_float;
using ulpgrad::detail::float_to_bit_pattern;
using ulpgrad_measure::bucket_of;
using ulpgrad_measure::is_nan_bits;

constexpr int kBucketCount = ulpgrad::min_error_bounds_count;
static_assert(ulpgrad::max_error_bounds_count == kBucketCount,
              "min and max must be bucketed the same way");

float from_bits(std::uint32_t bits) { return bit_pattern_to_float(bits); }

void expect_bits(float actual, std::uint32_t expected) {
    EXPECT_EQ(float_to_bit_pattern(actual), expected)
        << "got 0x" << std::hex << float_to_bit_pattern(actual) << ", expected 0x" << expected
        << std::dec;
}

struct MinMax {
    const char* name;
    float (*evaluate)(float, float);
    const ulpgrad::ErrorBound* bounds;
    int count;
    int max_ulp;
};

constexpr MinMax kFunctions[] = {
    {"min", &ulpgrad::min, ulpgrad::min_error_bounds, ulpgrad::min_error_bounds_count,
     ulpgrad::min_max_ulp},
    {"max", &ulpgrad::max, ulpgrad::max_error_bounds, ulpgrad::max_error_bounds_count,
     ulpgrad::max_max_ulp},
};

}  // namespace

TEST(MinMax, GoldenReferenceExactAndAllBuckets) {
    for (const MinMax& function : kFunctions) {
        SCOPED_TRACE(function.name);
        const std::string path =
            std::string(ULPGRAD_TEST_DATA_DIR) + "/reference/" + function.name + ".csv";
        ulpgrad_reference::File file;
        std::string error;
        ASSERT_TRUE(ulpgrad_reference::read(path, &file, &error)) << error;
        ASSERT_EQ(file.arity, 2);
        ASSERT_EQ(file.outputs, 1);
        ASSERT_EQ(file.output_type(0), ulpgrad_reference::OutputType::kBinary32);
        EXPECT_EQ(function.max_ulp, 0);
        EXPECT_EQ(function.count, kBucketCount);
        ASSERT_GT(file.rows(), 5000u);

        long long bucket_points[kBucketCount] = {};
        for (std::size_t row = 0; row < file.rows(); ++row) {
            const std::uint32_t x = file.input(row, 0);
            const std::uint32_t y = file.input(row, 1);
            const std::uint32_t expected = file.output(row, 0);
            const std::uint32_t got =
                float_to_bit_pattern(function.evaluate(from_bits(x), from_bits(y)));
            EXPECT_EQ(got, expected) << function.name << " row " << row << " inputs 0x"
                                     << std::hex << x << " 0x" << y << ", expected 0x" << expected
                                     << ", got 0x" << got << std::dec;
            if (!is_nan_bits(x) && !is_nan_bits(y)) {
                const std::uint32_t mx = x & 0x7FFFFFFFu;
                const std::uint32_t my = y & 0x7FFFFFFFu;
                ++bucket_points[bucket_of(mx > my ? mx : my)];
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

TEST(MinMax, NanSelectsTheOtherOperandAndBothNanKeepFirstBits) {
    const std::uint32_t nans[] = {0x7FC00000u, 0x7FC00001u, 0x7F800001u, 0xFFC00000u,
                                  0xFFA12345u};
    const std::uint32_t values[] = {0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u,
                                    0x3F800000u, 0xBF800000u, 0x7F800000u, 0xFF800000u,
                                    0x7F7FFFFFu, 0xFF7FFFFFu};
    for (const std::uint32_t nan : nans) {
        for (const std::uint32_t value : values) {
            SCOPED_TRACE("nan 0x" + std::to_string(nan) + " value 0x" + std::to_string(value));
            expect_bits(ulpgrad::min(from_bits(nan), from_bits(value)), value);
            expect_bits(ulpgrad::min(from_bits(value), from_bits(nan)), value);
            expect_bits(ulpgrad::max(from_bits(nan), from_bits(value)), value);
            expect_bits(ulpgrad::max(from_bits(value), from_bits(nan)), value);
        }
        for (const std::uint32_t other : nans) {
            SCOPED_TRACE("nan 0x" + std::to_string(nan) + " other 0x" + std::to_string(other));
            expect_bits(ulpgrad::min(from_bits(nan), from_bits(other)), nan);
            expect_bits(ulpgrad::max(from_bits(nan), from_bits(other)), nan);
        }
    }
}

TEST(MinMax, SignedZerosAndSubnormalsAreOrderedOnTheBits) {
    constexpr std::uint32_t kPosZero = 0x00000000u;
    constexpr std::uint32_t kNegZero = 0x80000000u;
    constexpr std::uint32_t kPosSub = 0x00000001u;
    constexpr std::uint32_t kNegSub = 0x80000001u;
    constexpr std::uint32_t kPosInf = 0x7F800000u;
    constexpr std::uint32_t kNegInf = 0xFF800000u;
    constexpr std::uint32_t kOne = 0x3F800000u;
    constexpr std::uint32_t kNegOne = 0xBF800000u;

    expect_bits(ulpgrad::min(from_bits(kPosZero), from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::min(from_bits(kNegZero), from_bits(kPosZero)), kNegZero);
    expect_bits(ulpgrad::min(from_bits(kPosZero), from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::min(from_bits(kNegZero), from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::max(from_bits(kPosZero), from_bits(kNegZero)), kPosZero);
    expect_bits(ulpgrad::max(from_bits(kNegZero), from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::max(from_bits(kPosZero), from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::max(from_bits(kNegZero), from_bits(kNegZero)), kNegZero);

    expect_bits(ulpgrad::min(from_bits(kNegSub), from_bits(kPosSub)), kNegSub);
    expect_bits(ulpgrad::min(from_bits(kPosSub), from_bits(kNegSub)), kNegSub);
    expect_bits(ulpgrad::max(from_bits(kNegSub), from_bits(kPosSub)), kPosSub);
    expect_bits(ulpgrad::max(from_bits(kPosSub), from_bits(kNegSub)), kPosSub);
    expect_bits(ulpgrad::min(from_bits(kNegSub), from_bits(kNegZero)), kNegSub);
    expect_bits(ulpgrad::max(from_bits(kNegSub), from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::min(from_bits(kPosSub), from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::max(from_bits(kPosSub), from_bits(kPosZero)), kPosSub);

    expect_bits(ulpgrad::min(from_bits(kNegZero), from_bits(kOne)), kNegZero);
    expect_bits(ulpgrad::min(from_bits(kOne), from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::max(from_bits(kNegZero), from_bits(kNegOne)), kNegZero);
    expect_bits(ulpgrad::max(from_bits(kNegOne), from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::min(from_bits(kNegInf), from_bits(kPosInf)), kNegInf);
    expect_bits(ulpgrad::min(from_bits(kPosInf), from_bits(kNegInf)), kNegInf);
    expect_bits(ulpgrad::max(from_bits(kNegInf), from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::max(from_bits(kPosInf), from_bits(kNegInf)), kPosInf);
    expect_bits(ulpgrad::min(from_bits(kNegOne), from_bits(kOne)), kNegOne);
    expect_bits(ulpgrad::max(from_bits(kNegOne), from_bits(kOne)), kOne);
    expect_bits(ulpgrad::min(from_bits(kPosInf), from_bits(kOne)), kOne);
    expect_bits(ulpgrad::max(from_bits(kNegInf), from_bits(kNegOne)), kNegOne);
}
