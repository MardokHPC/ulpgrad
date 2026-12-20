#include <ulpgrad/detail/bits.h>
#include <ulpgrad/sign.h>
#include <ulpgrad/tables.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "reference_csv.h"

namespace {

constexpr int kBucketCount = ulpgrad::abs_error_bounds_count;
static_assert(ulpgrad::copysign_error_bounds_count == kBucketCount,
              "abs and copysign must be bucketed the same way");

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

struct Point {
    std::uint32_t inputs[ulpgrad_reference::kMaxArity] = {};
    std::uint32_t expected = 0;
};

std::vector<Point> read_golden(const char* name, int arity, std::string* error) {
    const std::string path = std::string(ULPGRAD_TEST_DATA_DIR) + "/reference/" + name + ".csv";
    ulpgrad_reference::File file;
    std::vector<Point> points;
    if (!ulpgrad_reference::read(path, &file, error)) {
        return points;
    }
    if (file.arity != arity || file.outputs != 1) {
        *error = path + " declares arity " + std::to_string(file.arity) + " and " +
                 std::to_string(file.outputs) + " outputs, expected " + std::to_string(arity) +
                 " and 1";
        return points;
    }
    if (file.output_type(0) != ulpgrad_reference::OutputType::kBinary32) {
        *error = path + " does not declare a binary32 result";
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

void expect_bits(float actual, std::uint32_t expected) {
    EXPECT_EQ(ulpgrad::detail::float_to_bit_pattern(actual), expected)
        << "got 0x" << std::hex << ulpgrad::detail::float_to_bit_pattern(actual)
        << ", expected 0x" << expected << std::dec;
}

float from_bits(std::uint32_t bits) {
    return ulpgrad::detail::bit_pattern_to_float(bits);
}

std::uint32_t next_random(std::uint32_t* state) {
    *state = *state * 1664525u + 1013904223u;
    return *state;
}

}  // namespace

TEST(Sign, AbsGoldenReferenceExactAndAllBuckets) {
    std::string error;
    const std::vector<Point> points = read_golden("abs", 1, &error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_FALSE(points.empty());

    long long bucket_points[kBucketCount] = {};
    for (const Point& point : points) {
        const std::uint32_t got = ulpgrad::detail::float_to_bit_pattern(
            ulpgrad::abs(ulpgrad::detail::bit_pattern_to_float(point.inputs[0])));
        EXPECT_EQ(got, point.expected) << "input 0x" << std::hex << point.inputs[0]
                                      << ", got 0x" << got << ", expected 0x" << point.expected
                                      << std::dec;
        if (!is_nan_bits(point.inputs[0]) && !is_nan_bits(point.expected)) {
            const int bucket = bucket_of(point.inputs[0] & 0x7FFFFFFFu);
            ++bucket_points[bucket];
        }
    }
    EXPECT_EQ(ulpgrad::abs_max_ulp, 0);
    for (int bucket = 0; bucket < kBucketCount; ++bucket) {
        EXPECT_EQ(bucket_points[bucket], ulpgrad::abs_error_bounds[bucket].points)
            << "bucket " << ulpgrad::abs_error_bounds[bucket].range;
        EXPECT_GT(bucket_points[bucket], 0) << "bucket " << ulpgrad::abs_error_bounds[bucket].range;
        EXPECT_EQ(ulpgrad::abs_error_bounds[bucket].max_ulp, 0);
    }
    EXPECT_GT(points.size(), 5000u);
}

TEST(Sign, CopysignGoldenReferenceExactAndAllBuckets) {
    std::string error;
    const std::vector<Point> points = read_golden("copysign", 2, &error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_FALSE(points.empty());

    long long bucket_points[kBucketCount] = {};
    for (const Point& point : points) {
        const std::uint32_t got = ulpgrad::detail::float_to_bit_pattern(
            ulpgrad::copysign(ulpgrad::detail::bit_pattern_to_float(point.inputs[0]),
                              ulpgrad::detail::bit_pattern_to_float(point.inputs[1])));
        EXPECT_EQ(got, point.expected) << "inputs 0x" << std::hex << point.inputs[0] << " 0x"
                                      << point.inputs[1] << ", got 0x" << got << ", expected 0x"
                                      << point.expected << std::dec;
        if (!is_nan_bits(point.inputs[0]) && !is_nan_bits(point.inputs[1]) &&
            !is_nan_bits(point.expected)) {
            const std::uint32_t x_magnitude = point.inputs[0] & 0x7FFFFFFFu;
            const std::uint32_t y_magnitude = point.inputs[1] & 0x7FFFFFFFu;
            const std::uint32_t magnitude =
                x_magnitude > y_magnitude ? x_magnitude : y_magnitude;
            ++bucket_points[bucket_of(magnitude)];
        }
    }
    EXPECT_EQ(ulpgrad::copysign_max_ulp, 0);
    for (int bucket = 0; bucket < kBucketCount; ++bucket) {
        EXPECT_EQ(bucket_points[bucket], ulpgrad::copysign_error_bounds[bucket].points)
            << "bucket " << ulpgrad::copysign_error_bounds[bucket].range;
        EXPECT_GT(bucket_points[bucket], 0)
            << "bucket " << ulpgrad::copysign_error_bounds[bucket].range;
        EXPECT_EQ(ulpgrad::copysign_error_bounds[bucket].max_ulp, 0);
    }
    EXPECT_GT(points.size(), 5000u);
}

TEST(Sign, AbsSpecialBitsPreservePayloadAndSubnormals) {
    expect_bits(ulpgrad::abs(from_bits(0x00000000u)), 0x00000000u);
    expect_bits(ulpgrad::abs(from_bits(0x80000000u)), 0x00000000u);
    expect_bits(ulpgrad::abs(from_bits(0x3F800000u)), 0x3F800000u);
    expect_bits(ulpgrad::abs(from_bits(0xBF800000u)), 0x3F800000u);
    expect_bits(ulpgrad::abs(from_bits(0x7F800000u)), 0x7F800000u);
    expect_bits(ulpgrad::abs(from_bits(0xFF800000u)), 0x7F800000u);
    expect_bits(ulpgrad::abs(from_bits(0x00000001u)), 0x00000001u);
    expect_bits(ulpgrad::abs(from_bits(0x80000001u)), 0x00000001u);
    expect_bits(ulpgrad::abs(from_bits(0x7F7FFFFFu)), 0x7F7FFFFFu);
    expect_bits(ulpgrad::abs(from_bits(0xFF7FFFFFu)), 0x7F7FFFFFu);
    expect_bits(ulpgrad::abs(from_bits(0x7FC00001u)), 0x7FC00001u);
    expect_bits(ulpgrad::abs(from_bits(0xFFC00000u)), 0x7FC00000u);
    expect_bits(ulpgrad::abs(from_bits(0x7F800001u)), 0x7F800001u);
    expect_bits(ulpgrad::abs(from_bits(0xFF800001u)), 0x7F800001u);
    expect_bits(ulpgrad::abs(from_bits(0xFFA12345u)), 0x7FA12345u);
}

TEST(Sign, CopysignSpecialBitsTakeMagnitudeAndSign) {
    expect_bits(ulpgrad::copysign(from_bits(0x3F800000u), from_bits(0x80000000u)), 0xBF800000u);
    expect_bits(ulpgrad::copysign(from_bits(0xBF800000u), from_bits(0x00000000u)), 0x3F800000u);
    expect_bits(ulpgrad::copysign(from_bits(0xBF800000u), from_bits(0x80000000u)), 0xBF800000u);
    expect_bits(ulpgrad::copysign(from_bits(0x00000000u), from_bits(0x80000000u)), 0x80000000u);
    expect_bits(ulpgrad::copysign(from_bits(0x80000000u), from_bits(0x00000000u)), 0x00000000u);
    expect_bits(ulpgrad::copysign(from_bits(0x7F800000u), from_bits(0xFF800000u)), 0xFF800000u);
    expect_bits(ulpgrad::copysign(from_bits(0xFF800000u), from_bits(0x7F800000u)), 0x7F800000u);
    expect_bits(ulpgrad::copysign(from_bits(0x00000001u), from_bits(0xBF800000u)), 0x80000001u);
    expect_bits(ulpgrad::copysign(from_bits(0x80000001u), from_bits(0x3F800000u)), 0x00000001u);
    expect_bits(ulpgrad::copysign(from_bits(0x7FA12345u), from_bits(0xBF800000u)), 0xFFA12345u);
    expect_bits(ulpgrad::copysign(from_bits(0xFFA12345u), from_bits(0x3F800000u)), 0x7FA12345u);
    expect_bits(ulpgrad::copysign(from_bits(0x3F800000u), from_bits(0x7F800001u)), 0x3F800000u);
    expect_bits(ulpgrad::copysign(from_bits(0x3F800000u), from_bits(0xFF800001u)), 0xBF800000u);
    expect_bits(ulpgrad::copysign(from_bits(0x7FC00001u), from_bits(0xFFC00000u)), 0xFFC00001u);
}

TEST(Sign, AbsAndCopysignFollowTheBitFormulaOnRandomPatterns) {
    std::uint32_t state = 0x51A7C0DEu;
    for (int i = 0; i < 200000; ++i) {
        const std::uint32_t x = next_random(&state);
        const std::uint32_t y = next_random(&state);
        expect_bits(ulpgrad::abs(from_bits(x)), x & 0x7FFFFFFFu);
        expect_bits(ulpgrad::copysign(from_bits(x), from_bits(y)),
                    (x & 0x7FFFFFFFu) | (y & 0x80000000u));
    }
}
