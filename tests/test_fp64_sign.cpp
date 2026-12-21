#include <ulpgrad/fp64/detail/fp64_bits.h>
#include <ulpgrad/fp64/sign.h>
#include <ulpgrad/fp64/tables64.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "measurement64.h"

namespace {

using ulpgrad::fp64::detail::bit_pattern_to_double;
using ulpgrad::fp64::detail::double_to_bit_pattern;
using ulpgrad_measure64::bucket_of;
using ulpgrad_measure64::is_nan_bits;

constexpr int kBucketCount = ulpgrad::fp64::abs_error_bounds_count;
static_assert(ulpgrad::fp64::copysign_error_bounds_count == kBucketCount,
              "abs and copysign must be bucketed the same way");

struct Point {
    std::uint64_t inputs[ulpgrad_reference::kMaxArity] = {};
    std::uint64_t expected = 0;
};

std::vector<Point> read_golden(const char* name, int arity, std::string* error) {
    const std::string path = std::string(ULPGRAD_TEST_DATA_DIR) + "/reference64/" + name + ".csv";
    ulpgrad_reference::File64 file;
    std::vector<Point> points;
    if (!ulpgrad_reference::read64(path, &file, error)) {
        return points;
    }
    if (file.arity != arity || file.outputs != 1) {
        *error = path + " declares arity " + std::to_string(file.arity) + " and " +
                 std::to_string(file.outputs) + " outputs, expected " + std::to_string(arity) +
                 " and 1";
        return points;
    }
    if (file.output_type(0) != ulpgrad_reference::OutputType::kBinary64) {
        *error = path + " does not declare a binary64 result";
        return points;
    }
    points.reserve(file.rows());
    for (std::size_t row = 0; row < file.rows(); ++row) {
        Point point;
        for (int a = 0; a < arity; ++a) {
            point.inputs[a] = file.input(row, a);
        }
        point.expected = file.output(row, 0);
        points.push_back(point);
    }
    return points;
}

void expect_bits(double actual, std::uint64_t expected) {
    const std::uint64_t got = double_to_bit_pattern(actual);
    EXPECT_EQ(got, expected) << "got 0x" << std::hex << got << ", expected 0x" << expected
                             << std::dec;
}

double from_bits(std::uint64_t bits) { return bit_pattern_to_double(bits); }

std::uint64_t next_random(std::uint64_t* state) {
    *state = *state * 6364136223846793005ull + 1442695040888963407ull;
    return *state;
}

}  // namespace

TEST(Fp64Sign, AbsGoldenReferenceExactAndAllBuckets) {
    std::string error;
    const std::vector<Point> points = read_golden("abs", 1, &error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_FALSE(points.empty());

    long long bucket_points[kBucketCount] = {};
    for (const Point& point : points) {
        const std::uint64_t got = double_to_bit_pattern(ulpgrad::fp64::abs(from_bits(point.inputs[0])));
        EXPECT_EQ(got, point.expected) << "input 0x" << std::hex << point.inputs[0]
                                      << ", got 0x" << got << ", expected 0x" << point.expected
                                      << std::dec;
        if (!is_nan_bits(point.inputs[0]) && !is_nan_bits(point.expected)) {
            const int bucket = bucket_of(point.inputs[0] & 0x7FFFFFFFFFFFFFFFull);
            ++bucket_points[bucket];
        }
    }
    EXPECT_EQ(ulpgrad::fp64::abs_max_ulp, 0);
    for (int bucket = 0; bucket < kBucketCount; ++bucket) {
        EXPECT_EQ(bucket_points[bucket],
                  ulpgrad::fp64::abs_error_bounds[bucket].points)
            << "bucket " << ulpgrad::fp64::abs_error_bounds[bucket].range;
        EXPECT_GT(bucket_points[bucket], 0)
            << "bucket " << ulpgrad::fp64::abs_error_bounds[bucket].range;
        EXPECT_EQ(ulpgrad::fp64::abs_error_bounds[bucket].max_ulp, 0);
    }
    EXPECT_GT(points.size(), 5000u);
}

TEST(Fp64Sign, CopysignGoldenReferenceExactAndAllBuckets) {
    std::string error;
    const std::vector<Point> points = read_golden("copysign", 2, &error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_FALSE(points.empty());

    long long bucket_points[kBucketCount] = {};
    for (const Point& point : points) {
        const std::uint64_t got = double_to_bit_pattern(
            ulpgrad::fp64::copysign(from_bits(point.inputs[0]), from_bits(point.inputs[1])));
        EXPECT_EQ(got, point.expected) << "inputs 0x" << std::hex << point.inputs[0] << " 0x"
                                      << point.inputs[1] << ", got 0x" << got << ", expected 0x"
                                      << point.expected << std::dec;
        if (!is_nan_bits(point.inputs[0]) && !is_nan_bits(point.inputs[1]) &&
            !is_nan_bits(point.expected)) {
            const std::uint64_t x_magnitude = point.inputs[0] & 0x7FFFFFFFFFFFFFFFull;
            const std::uint64_t y_magnitude = point.inputs[1] & 0x7FFFFFFFFFFFFFFFull;
            const std::uint64_t magnitude =
                x_magnitude > y_magnitude ? x_magnitude : y_magnitude;
            ++bucket_points[bucket_of(magnitude)];
        }
    }
    EXPECT_EQ(ulpgrad::fp64::copysign_max_ulp, 0);
    for (int bucket = 0; bucket < kBucketCount; ++bucket) {
        EXPECT_EQ(bucket_points[bucket],
                  ulpgrad::fp64::copysign_error_bounds[bucket].points)
            << "bucket " << ulpgrad::fp64::copysign_error_bounds[bucket].range;
        EXPECT_GT(bucket_points[bucket], 0)
            << "bucket " << ulpgrad::fp64::copysign_error_bounds[bucket].range;
        EXPECT_EQ(ulpgrad::fp64::copysign_error_bounds[bucket].max_ulp, 0);
    }
    EXPECT_GT(points.size(), 5000u);
}

TEST(Fp64Sign, AbsSpecialBitsPreservePayloadAndSubnormals) {
    expect_bits(ulpgrad::fp64::abs(from_bits(0x0000000000000000ull)), 0x0000000000000000ull);
    expect_bits(ulpgrad::fp64::abs(from_bits(0x8000000000000000ull)), 0x0000000000000000ull);
    expect_bits(ulpgrad::fp64::abs(from_bits(0x3FF0000000000000ull)), 0x3FF0000000000000ull);
    expect_bits(ulpgrad::fp64::abs(from_bits(0xBFF0000000000000ull)), 0x3FF0000000000000ull);
    expect_bits(ulpgrad::fp64::abs(from_bits(0x7FF0000000000000ull)), 0x7FF0000000000000ull);
    expect_bits(ulpgrad::fp64::abs(from_bits(0xFFF0000000000000ull)), 0x7FF0000000000000ull);
    expect_bits(ulpgrad::fp64::abs(from_bits(0x0000000000000001ull)), 0x0000000000000001ull);
    expect_bits(ulpgrad::fp64::abs(from_bits(0x8000000000000001ull)), 0x0000000000000001ull);
    expect_bits(ulpgrad::fp64::abs(from_bits(0x7FEFFFFFFFFFFFFFull)), 0x7FEFFFFFFFFFFFFFull);
    expect_bits(ulpgrad::fp64::abs(from_bits(0xFFEFFFFFFFFFFFFFull)), 0x7FEFFFFFFFFFFFFFull);
    expect_bits(ulpgrad::fp64::abs(from_bits(0x7FF8000000000001ull)), 0x7FF8000000000001ull);
    expect_bits(ulpgrad::fp64::abs(from_bits(0xFFF8000000000000ull)), 0x7FF8000000000000ull);
    expect_bits(ulpgrad::fp64::abs(from_bits(0x7FF0000000000001ull)), 0x7FF0000000000001ull);
    expect_bits(ulpgrad::fp64::abs(from_bits(0xFFF0000000000001ull)), 0x7FF0000000000001ull);
    expect_bits(ulpgrad::fp64::abs(from_bits(0xFFF123456789ABCDull)), 0x7FF123456789ABCDull);
}

TEST(Fp64Sign, CopysignSpecialBitsTakeMagnitudeAndSign) {
    expect_bits(ulpgrad::fp64::copysign(from_bits(0x3FF0000000000000ull),
                                        from_bits(0x8000000000000000ull)),
                0xBFF0000000000000ull);
    expect_bits(ulpgrad::fp64::copysign(from_bits(0xBFF0000000000000ull),
                                        from_bits(0x0000000000000000ull)),
                0x3FF0000000000000ull);
    expect_bits(ulpgrad::fp64::copysign(from_bits(0xBFF0000000000000ull),
                                        from_bits(0x8000000000000000ull)),
                0xBFF0000000000000ull);
    expect_bits(ulpgrad::fp64::copysign(from_bits(0x0000000000000000ull),
                                        from_bits(0x8000000000000000ull)),
                0x8000000000000000ull);
    expect_bits(ulpgrad::fp64::copysign(from_bits(0x8000000000000000ull),
                                        from_bits(0x0000000000000000ull)),
                0x0000000000000000ull);
    expect_bits(ulpgrad::fp64::copysign(from_bits(0x7FF0000000000000ull),
                                        from_bits(0xFFF0000000000000ull)),
                0xFFF0000000000000ull);
    expect_bits(ulpgrad::fp64::copysign(from_bits(0xFFF0000000000000ull),
                                        from_bits(0x7FF0000000000000ull)),
                0x7FF0000000000000ull);
    expect_bits(ulpgrad::fp64::copysign(from_bits(0x0000000000000001ull),
                                        from_bits(0xBFF0000000000000ull)),
                0x8000000000000001ull);
    expect_bits(ulpgrad::fp64::copysign(from_bits(0x8000000000000001ull),
                                        from_bits(0x3FF0000000000000ull)),
                0x0000000000000001ull);
    expect_bits(ulpgrad::fp64::copysign(from_bits(0x7FF123456789ABCDull),
                                        from_bits(0xBFF0000000000000ull)),
                0xFFF123456789ABCDull);
    expect_bits(ulpgrad::fp64::copysign(from_bits(0xFFF123456789ABCDull),
                                        from_bits(0x3FF0000000000000ull)),
                0x7FF123456789ABCDull);
    expect_bits(ulpgrad::fp64::copysign(from_bits(0x3FF0000000000000ull),
                                        from_bits(0x7FF0000000000001ull)),
                0x3FF0000000000000ull);
    expect_bits(ulpgrad::fp64::copysign(from_bits(0x3FF0000000000000ull),
                                        from_bits(0xFFF0000000000001ull)),
                0xBFF0000000000000ull);
    expect_bits(ulpgrad::fp64::copysign(from_bits(0x7FF8000000000001ull),
                                        from_bits(0xFFF8000000000000ull)),
                0xFFF8000000000001ull);
}

TEST(Fp64Sign, AbsAndCopysignFollowTheBitFormulaOnRandomPatterns) {
    std::uint64_t state = 0x51A7C0DECAFEF00Dull;
    for (int i = 0; i < 200000; ++i) {
        const std::uint64_t x = next_random(&state);
        const std::uint64_t y = next_random(&state);
        expect_bits(ulpgrad::fp64::abs(from_bits(x)), x & 0x7FFFFFFFFFFFFFFFull);
        expect_bits(ulpgrad::fp64::copysign(from_bits(x), from_bits(y)),
                    (x & 0x7FFFFFFFFFFFFFFFull) | (y & 0x8000000000000000ull));
    }
}
