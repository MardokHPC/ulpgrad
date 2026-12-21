#include <ulpgrad/fp64/detail/fp64_bits.h>
#include <ulpgrad/fp64/predicates.h>
#include <ulpgrad/fp64/tables64.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <string>

#include "measurement64.h"

namespace {

using ulpgrad::fp64::detail::bit_pattern_to_double;
using ulpgrad_measure64::bucket_of;

constexpr int kBucketCount = ulpgrad::fp64::isnan_exact_bounds_count;
static_assert(ulpgrad::fp64::isinf_exact_bounds_count == kBucketCount &&
                  ulpgrad::fp64::isfinite_exact_bounds_count == kBucketCount,
              "the three predicates must be bucketed the same way");

double from_bits(std::uint64_t bits) { return bit_pattern_to_double(bits); }

void check_golden(const char* name, bool (*predicate)(double),
                  const ulpgrad::fp64::ExactBound* bounds, int declared_max_mismatches) {
    const std::string path = std::string(ULPGRAD_TEST_DATA_DIR) + "/reference64/" + name + ".csv";
    ulpgrad_reference::File64 file;
    std::string error;
    ASSERT_TRUE(ulpgrad_reference::read64(path, &file, &error)) << error;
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
        const std::uint64_t input = file.input(row, 0);
        const bool expected = file.output_bool(row, 0);
        const bool got = predicate(from_bits(input));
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
        ++bucket_points[bucket_of(input & 0x7FFFFFFFFFFFFFFFull)];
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

TEST(Fp64Predicates, IsnanGoldenReferenceAndAllBuckets) {
    check_golden("isnan", &ulpgrad::fp64::isnan, ulpgrad::fp64::isnan_exact_bounds,
                 ulpgrad::fp64::isnan_max_mismatches);
}

TEST(Fp64Predicates, IsinfGoldenReferenceAndAllBuckets) {
    check_golden("isinf", &ulpgrad::fp64::isinf, ulpgrad::fp64::isinf_exact_bounds,
                 ulpgrad::fp64::isinf_max_mismatches);
}

TEST(Fp64Predicates, IsfiniteGoldenReferenceAndAllBuckets) {
    check_golden("isfinite", &ulpgrad::fp64::isfinite, ulpgrad::fp64::isfinite_exact_bounds,
                 ulpgrad::fp64::isfinite_max_mismatches);
}

TEST(Fp64Predicates, SpecialBitPatterns) {
    const std::uint64_t nans[] = {0x7FF8000000000000ull, 0x7FF8000000000001ull,
                                  0x7FF0000000000001ull, 0xFFF8000000000000ull,
                                  0xFFF123456789ABCDull};
    for (const std::uint64_t bits : nans) {
        const double x = from_bits(bits);
        EXPECT_TRUE(ulpgrad::fp64::isnan(x)) << "0x" << std::hex << bits;
        EXPECT_FALSE(ulpgrad::fp64::isinf(x)) << "0x" << std::hex << bits;
        EXPECT_FALSE(ulpgrad::fp64::isfinite(x)) << "0x" << std::hex << bits;
    }
    const std::uint64_t infinities[] = {0x7FF0000000000000ull, 0xFFF0000000000000ull};
    for (const std::uint64_t bits : infinities) {
        const double x = from_bits(bits);
        EXPECT_FALSE(ulpgrad::fp64::isnan(x));
        EXPECT_TRUE(ulpgrad::fp64::isinf(x));
        EXPECT_FALSE(ulpgrad::fp64::isfinite(x));
    }
    const std::uint64_t finite[] = {0x0000000000000000ull, 0x8000000000000000ull,
                                    0x0000000000000001ull, 0x8000000000000001ull,
                                    0x0010000000000000ull, 0x8010000000000000ull,
                                    0x3FF0000000000000ull, 0xBFF0000000000000ull,
                                    0x7FEFFFFFFFFFFFFFull, 0xFFEFFFFFFFFFFFFFull};
    for (const std::uint64_t bits : finite) {
        const double x = from_bits(bits);
        EXPECT_FALSE(ulpgrad::fp64::isnan(x)) << "0x" << std::hex << bits;
        EXPECT_FALSE(ulpgrad::fp64::isinf(x)) << "0x" << std::hex << bits;
        EXPECT_TRUE(ulpgrad::fp64::isfinite(x)) << "0x" << std::hex << bits;
    }
}

TEST(Fp64Predicates, EveryExponentClassAgreesWithTheBitRule) {
    const std::uint64_t fractions[] = {0x0000000000000ull, 0x0000000000001ull,
                                       0x8000000000000ull, 0xFFFFFFFFFFFFFull};
    for (std::uint32_t field = 0; field <= 0x7FFu; ++field) {
        for (const std::uint64_t fraction : fractions) {
            for (const std::uint64_t sign : {0x0000000000000000ull, 0x8000000000000000ull}) {
                const std::uint64_t bits =
                    sign | (static_cast<std::uint64_t>(field) << 52) | fraction;
                const double x = from_bits(bits);
                const bool expected_inf = field == 0x7FFu && fraction == 0ull;
                const bool expected_nan = field == 0x7FFu && fraction != 0ull;
                const bool expected_finite = field != 0x7FFu;
                EXPECT_EQ(ulpgrad::fp64::isnan(x), expected_nan) << "0x" << std::hex << bits;
                EXPECT_EQ(ulpgrad::fp64::isinf(x), expected_inf) << "0x" << std::hex << bits;
                EXPECT_EQ(ulpgrad::fp64::isfinite(x), expected_finite) << "0x" << std::hex << bits;
            }
        }
    }
}
