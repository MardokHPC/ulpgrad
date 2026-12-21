#include <ulpgrad/fp64/detail/fp64_bits.h>
#include <ulpgrad/fp64/minmax.h>
#include <ulpgrad/fp64/tables64.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <string>

#include "measurement64.h"
#include "reference_csv.h"

namespace {

using ulpgrad::fp64::detail::bit_pattern_to_double;
using ulpgrad::fp64::detail::double_to_bit_pattern;
using ulpgrad_measure64::bucket_of;
using ulpgrad_measure64::is_nan_bits;

constexpr int kBucketCount = ulpgrad::fp64::min_error_bounds_count;
static_assert(ulpgrad::fp64::max_error_bounds_count == kBucketCount,
              "min and max must be bucketed the same way");

double from_bits(std::uint64_t bits) { return bit_pattern_to_double(bits); }

void expect_bits(double actual, std::uint64_t expected) {
    const std::uint64_t got = double_to_bit_pattern(actual);
    EXPECT_EQ(got, expected) << "got 0x" << std::hex << got << ", expected 0x" << expected
                             << std::dec;
}

struct MinMax {
    const char* name;
    double (*evaluate)(double, double);
    const ulpgrad::fp64::ErrorBound* bounds;
    int count;
    int max_ulp;
};

constexpr MinMax kFunctions[] = {
    {"min", &ulpgrad::fp64::min, ulpgrad::fp64::min_error_bounds,
     ulpgrad::fp64::min_error_bounds_count, ulpgrad::fp64::min_max_ulp},
    {"max", &ulpgrad::fp64::max, ulpgrad::fp64::max_error_bounds,
     ulpgrad::fp64::max_error_bounds_count, ulpgrad::fp64::max_max_ulp},
};

}  // namespace

TEST(Fp64MinMax, GoldenReferenceExactAndAllBuckets) {
    for (const MinMax& function : kFunctions) {
        SCOPED_TRACE(function.name);
        const std::string path =
            std::string(ULPGRAD_TEST_DATA_DIR) + "/reference64/" + function.name + ".csv";
        ulpgrad_reference::File64 file;
        std::string error;
        ASSERT_TRUE(ulpgrad_reference::read64(path, &file, &error)) << error;
        ASSERT_EQ(file.arity, 2);
        ASSERT_EQ(file.outputs, 1);
        ASSERT_EQ(file.output_type(0), ulpgrad_reference::OutputType::kBinary64);
        EXPECT_EQ(function.max_ulp, 0);
        EXPECT_EQ(function.count, kBucketCount);
        ASSERT_GT(file.rows(), 5000u);

        long long bucket_points[kBucketCount] = {};
        for (std::size_t row = 0; row < file.rows(); ++row) {
            const std::uint64_t x = file.input(row, 0);
            const std::uint64_t y = file.input(row, 1);
            const std::uint64_t expected = file.output(row, 0);
            const std::uint64_t got =
                double_to_bit_pattern(function.evaluate(from_bits(x), from_bits(y)));
            EXPECT_EQ(got, expected) << function.name << " row " << row << " inputs 0x"
                                     << std::hex << x << " 0x" << y << ", expected 0x" << expected
                                     << ", got 0x" << got << std::dec;
            if (!is_nan_bits(x) && !is_nan_bits(y)) {
                const std::uint64_t mx = x & 0x7FFFFFFFFFFFFFFFull;
                const std::uint64_t my = y & 0x7FFFFFFFFFFFFFFFull;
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

TEST(Fp64MinMax, NanSelectsTheOtherOperandAndBothNanKeepFirstBits) {
    const std::uint64_t nans[] = {0x7FF8000000000000ull, 0x7FF8000000000001ull,
                                  0x7FF0000000000001ull, 0xFFF8000000000000ull,
                                  0xFFF123456789ABCDull};
    const std::uint64_t values[] = {0x0000000000000000ull, 0x8000000000000000ull,
                                    0x0000000000000001ull, 0x8000000000000001ull,
                                    0x3FF0000000000000ull, 0xBFF0000000000000ull,
                                    0x7FF0000000000000ull, 0xFFF0000000000000ull,
                                    0x7FEFFFFFFFFFFFFFull, 0xFFEFFFFFFFFFFFFFull};
    for (const std::uint64_t nan : nans) {
        for (const std::uint64_t value : values) {
            SCOPED_TRACE("nan 0x" + std::to_string(nan) + " value 0x" + std::to_string(value));
            expect_bits(ulpgrad::fp64::min(from_bits(nan), from_bits(value)), value);
            expect_bits(ulpgrad::fp64::min(from_bits(value), from_bits(nan)), value);
            expect_bits(ulpgrad::fp64::max(from_bits(nan), from_bits(value)), value);
            expect_bits(ulpgrad::fp64::max(from_bits(value), from_bits(nan)), value);
        }
        for (const std::uint64_t other : nans) {
            SCOPED_TRACE("nan 0x" + std::to_string(nan) + " other 0x" + std::to_string(other));
            expect_bits(ulpgrad::fp64::min(from_bits(nan), from_bits(other)), nan);
            expect_bits(ulpgrad::fp64::max(from_bits(nan), from_bits(other)), nan);
        }
    }
}

TEST(Fp64MinMax, SignedZerosAndSubnormalsAreOrderedOnTheBits) {
    constexpr std::uint64_t kPosZero = 0x0000000000000000ull;
    constexpr std::uint64_t kNegZero = 0x8000000000000000ull;
    constexpr std::uint64_t kPosSub = 0x0000000000000001ull;
    constexpr std::uint64_t kNegSub = 0x8000000000000001ull;
    constexpr std::uint64_t kPosInf = 0x7FF0000000000000ull;
    constexpr std::uint64_t kNegInf = 0xFFF0000000000000ull;
    constexpr std::uint64_t kOne = 0x3FF0000000000000ull;
    constexpr std::uint64_t kNegOne = 0xBFF0000000000000ull;

    expect_bits(ulpgrad::fp64::min(from_bits(kPosZero), from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::min(from_bits(kNegZero), from_bits(kPosZero)), kNegZero);
    expect_bits(ulpgrad::fp64::min(from_bits(kPosZero), from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::fp64::min(from_bits(kNegZero), from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::max(from_bits(kPosZero), from_bits(kNegZero)), kPosZero);
    expect_bits(ulpgrad::fp64::max(from_bits(kNegZero), from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::fp64::max(from_bits(kPosZero), from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::fp64::max(from_bits(kNegZero), from_bits(kNegZero)), kNegZero);

    expect_bits(ulpgrad::fp64::min(from_bits(kNegSub), from_bits(kPosSub)), kNegSub);
    expect_bits(ulpgrad::fp64::min(from_bits(kPosSub), from_bits(kNegSub)), kNegSub);
    expect_bits(ulpgrad::fp64::max(from_bits(kNegSub), from_bits(kPosSub)), kPosSub);
    expect_bits(ulpgrad::fp64::max(from_bits(kPosSub), from_bits(kNegSub)), kPosSub);
    expect_bits(ulpgrad::fp64::min(from_bits(kNegSub), from_bits(kNegZero)), kNegSub);
    expect_bits(ulpgrad::fp64::max(from_bits(kNegSub), from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::min(from_bits(kPosSub), from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::fp64::max(from_bits(kPosSub), from_bits(kPosZero)), kPosSub);

    expect_bits(ulpgrad::fp64::min(from_bits(kNegZero), from_bits(kOne)), kNegZero);
    expect_bits(ulpgrad::fp64::min(from_bits(kOne), from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::max(from_bits(kNegZero), from_bits(kNegOne)), kNegZero);
    expect_bits(ulpgrad::fp64::max(from_bits(kNegOne), from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::min(from_bits(kNegInf), from_bits(kPosInf)), kNegInf);
    expect_bits(ulpgrad::fp64::min(from_bits(kPosInf), from_bits(kNegInf)), kNegInf);
    expect_bits(ulpgrad::fp64::max(from_bits(kNegInf), from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::fp64::max(from_bits(kPosInf), from_bits(kNegInf)), kPosInf);
    expect_bits(ulpgrad::fp64::min(from_bits(kNegOne), from_bits(kOne)), kNegOne);
    expect_bits(ulpgrad::fp64::max(from_bits(kNegOne), from_bits(kOne)), kOne);
    expect_bits(ulpgrad::fp64::min(from_bits(kPosInf), from_bits(kOne)), kOne);
    expect_bits(ulpgrad::fp64::max(from_bits(kNegInf), from_bits(kNegOne)), kNegOne);
}
