#include <ulpgrad/detail/bits.h>
#include <ulpgrad/predicates.h>
#include <ulpgrad/tables.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <string>

#include "reference_csv.h"

namespace {

constexpr int kBucketCount = ulpgrad::isnan_exact_bounds_count;
static_assert(ulpgrad::isinf_exact_bounds_count == kBucketCount &&
                  ulpgrad::isfinite_exact_bounds_count == kBucketCount,
              "the three predicates must be bucketed the same way");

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

float from_bits(std::uint32_t bits) {
    return ulpgrad::detail::bit_pattern_to_float(bits);
}

void check_golden(const char* name, bool (*predicate)(float), const ulpgrad::ExactBound* bounds,
                  int declared_max_mismatches) {
    const std::string path = std::string(ULPGRAD_TEST_DATA_DIR) + "/reference/" + name + ".csv";
    ulpgrad_reference::File file;
    std::string error;
    ASSERT_TRUE(ulpgrad_reference::read(path, &file, &error)) << error;
    ASSERT_EQ(file.arity, 1);
    ASSERT_EQ(file.outputs, 1);
    ASSERT_EQ(file.output_type(0), ulpgrad_reference::OutputType::kBool);
    EXPECT_EQ(declared_max_mismatches, 0);
    EXPECT_GT(file.rows(), 5000u);

    long long bucket_points[kBucketCount] = {};
    long long true_count = 0;
    long long false_count = 0;
    long long mismatches = 0;
    for (std::size_t row = 0; row < file.rows(); ++row) {
        const std::uint32_t input = file.input(row, 0);
        const bool expected = file.output_bool(row, 0);
        const bool got = predicate(ulpgrad::detail::bit_pattern_to_float(input));
        if (got != expected) {
            ++mismatches;
            ADD_FAILURE() << name << " row " << row << " input 0x" << std::hex << input
                          << ": got " << got << ", expected " << expected << std::dec;
        }
        if (expected) {
            ++true_count;
        } else {
            ++false_count;
        }
        ++bucket_points[bucket_of(input & 0x7FFFFFFFu)];
    }
    EXPECT_EQ(mismatches, 0);
    EXPECT_GT(true_count, 0) << name << " sample never returns true";
    EXPECT_GT(false_count, 0) << name << " sample never returns false";
    for (int bucket = 0; bucket < kBucketCount; ++bucket) {
        EXPECT_EQ(bucket_points[bucket], bounds[bucket].points)
            << name << " bucket " << bounds[bucket].range;
        EXPECT_GT(bucket_points[bucket], 0) << name << " bucket " << bounds[bucket].range;
        EXPECT_EQ(bounds[bucket].max_mismatches, 0) << name << " bucket " << bounds[bucket].range;
    }
}

}  // namespace

TEST(Predicates, IsnanGoldenReferenceAndAllBuckets) {
    check_golden("isnan", &ulpgrad::isnan, ulpgrad::isnan_exact_bounds,
                 ulpgrad::isnan_max_mismatches);
}

TEST(Predicates, IsinfGoldenReferenceAndAllBuckets) {
    check_golden("isinf", &ulpgrad::isinf, ulpgrad::isinf_exact_bounds,
                 ulpgrad::isinf_max_mismatches);
}

TEST(Predicates, IsfiniteGoldenReferenceAndAllBuckets) {
    check_golden("isfinite", &ulpgrad::isfinite, ulpgrad::isfinite_exact_bounds,
                 ulpgrad::isfinite_max_mismatches);
}

TEST(Predicates, SpecialBitPatterns) {
    const std::uint32_t nans[] = {0x7FC00000u, 0x7FC00001u, 0x7F800001u, 0xFFC00000u,
                                  0xFFA12345u};
    for (const std::uint32_t bits : nans) {
        const float x = from_bits(bits);
        EXPECT_TRUE(ulpgrad::isnan(x)) << "0x" << std::hex << bits;
        EXPECT_FALSE(ulpgrad::isinf(x)) << "0x" << std::hex << bits;
        EXPECT_FALSE(ulpgrad::isfinite(x)) << "0x" << std::hex << bits;
    }
    const std::uint32_t infinities[] = {0x7F800000u, 0xFF800000u};
    for (const std::uint32_t bits : infinities) {
        const float x = from_bits(bits);
        EXPECT_FALSE(ulpgrad::isnan(x));
        EXPECT_TRUE(ulpgrad::isinf(x));
        EXPECT_FALSE(ulpgrad::isfinite(x));
    }
    const std::uint32_t finite[] = {0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u,
                                    0x00800000u, 0x80800000u, 0x3F800000u, 0xBF800000u,
                                    0x7F7FFFFFu, 0xFF7FFFFFu};
    for (const std::uint32_t bits : finite) {
        const float x = from_bits(bits);
        EXPECT_FALSE(ulpgrad::isnan(x)) << "0x" << std::hex << bits;
        EXPECT_FALSE(ulpgrad::isinf(x)) << "0x" << std::hex << bits;
        EXPECT_TRUE(ulpgrad::isfinite(x)) << "0x" << std::hex << bits;
    }
}

TEST(Predicates, EveryExponentClassAgreesWithTheBitRule) {
    const std::uint32_t fractions[] = {0x000000u, 0x000001u, 0x400000u, 0x7FFFFFu};
    for (std::uint32_t field = 0; field <= 0xFFu; ++field) {
        for (const std::uint32_t fraction : fractions) {
            for (const std::uint32_t sign : {0x00000000u, 0x80000000u}) {
                const std::uint32_t bits =
                    sign | (field << 23) | fraction;
                const float x = ulpgrad::detail::bit_pattern_to_float(bits);
                const bool expected_inf = field == 0xFFu && fraction == 0u;
                const bool expected_nan = field == 0xFFu && fraction != 0u;
                const bool expected_finite = field != 0xFFu;
                EXPECT_EQ(ulpgrad::isnan(x), expected_nan) << "0x" << std::hex << bits;
                EXPECT_EQ(ulpgrad::isinf(x), expected_inf) << "0x" << std::hex << bits;
                EXPECT_EQ(ulpgrad::isfinite(x), expected_finite) << "0x" << std::hex << bits;
            }
        }
    }
}
