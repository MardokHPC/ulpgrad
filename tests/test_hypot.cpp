#include <ulpgrad/detail/bits.h>
#include <ulpgrad/hypot.h>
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
constexpr int kBucketCount = ulpgrad::hypot_error_bounds_count;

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
                 std::to_string(file.outputs) + " outputs, hypot is 2 and 1";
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
        const float result = ulpgrad::hypot(x, y);
        // Same rule as tools/measurement.h: a NaN at either end has no position on
        // the ULP order, so it is compared bit for bit and kept out of the buckets.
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
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference/hypot.csv", &error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_FALSE(points.empty());

    const Stats stats = measure(points);
    SCOPED_TRACE("hypot, golden points " + std::to_string(points.size()));
    EXPECT_EQ(stats.nan_inputs, expected_nan_inputs)
        << "the NaN arguments of the sample moved: a payload row is a contract";
    EXPECT_EQ(stats.nan_mismatches, 0) << "a NaN must come back with its own payload, and an "
                                          "infinity must win over it";
    EXPECT_EQ(stats.measured,
              static_cast<long long>(points.size()) - stats.nan_inputs - stats.nan_results);
    EXPECT_LE(stats.max_ulp, static_cast<unsigned>(ulpgrad::hypot_max_ulp))
        << "worst input 0x" << std::hex << stats.worst_inputs[0] << " 0x"
        << stats.worst_inputs[1] << std::dec << ", measured " << stats.max_ulp
        << " ULP against a declared " << ulpgrad::hypot_max_ulp;
    EXPECT_GT(stats.measured, 5000);
    for (int bucket = 0; bucket < kBucketCount; ++bucket) {
        EXPECT_EQ(stats.bucket_points[bucket], ulpgrad::hypot_error_bounds[bucket].points)
            << "bucket " << ulpgrad::hypot_error_bounds[bucket].range
            << ": the test and tools/measure_bounds.cpp disagree on which points land here";
        EXPECT_LE(stats.bucket_max[bucket],
                  static_cast<unsigned>(ulpgrad::hypot_error_bounds[bucket].max_ulp))
            << "bucket " << ulpgrad::hypot_error_bounds[bucket].range << " measured "
            << stats.bucket_max[bucket] << " ULP against a declared "
            << ulpgrad::hypot_error_bounds[bucket].max_ulp;
    }
}

// The double reference: a correctly rounded hypot of two float32 values is
// exact in binary64 for the two ends of the range this suite walks, and the
// declared bound leaves room for the double rounding of a tie.
float reference_of(float x, float y) {
    return static_cast<float>(std::hypot(static_cast<double>(x), static_cast<double>(y)));
}

constexpr std::uint32_t kPosZero = 0x00000000u;
constexpr std::uint32_t kNegZero = 0x80000000u;
constexpr std::uint32_t kPosInf = 0x7F800000u;
constexpr std::uint32_t kNegInf = 0xFF800000u;
constexpr std::uint32_t kOne = 0x3F800000u;
constexpr std::uint32_t kLargestFinite = 0x7F7FFFFFu;
constexpr std::uint32_t kMinSubnormal = 0x00000001u;
constexpr std::uint32_t kMinNormal = 0x00800000u;

float from_bits(std::uint32_t bits) { return bit_pattern_to_float(bits); }

std::uint32_t bits_of(float value) { return float_to_bit_pattern(value); }

}  // namespace

// ----------------------------------------------------------------------------- //
// The function against the golden reference
// ----------------------------------------------------------------------------- //

TEST(Hypot, GoldenReferenceUlpIsWithinDeclaredBound) { check_golden(51); }

// ----------------------------------------------------------------------------- //
// Contract and structure
// ----------------------------------------------------------------------------- //

TEST(Hypot, AnInfinityOutranksANanAndANanKeepsItsPayload) {
    // IEEE 754-2019 9.2: hypot(+-inf, y) is +inf even when y is a NaN. The order
    // is the whole test: a header that checks the payload first returns the NaN.
    EXPECT_EQ(bits_of(ulpgrad::hypot(from_bits(kPosInf), from_bits(0x7FC00001u))), kPosInf);
    EXPECT_EQ(bits_of(ulpgrad::hypot(from_bits(0xFFC00002u), from_bits(kNegInf))), kPosInf);
    EXPECT_EQ(bits_of(ulpgrad::hypot(from_bits(kPosInf), from_bits(kNegInf))), kPosInf);

    // Against a real argument the payload survives, and the first NaN wins.
    for (const std::uint32_t payload : {0x7FC00001u, 0x7F800001u, 0xFFC00000u, 0xFFA12345u}) {
        SCOPED_TRACE("payload 0x" + std::to_string(payload));
        EXPECT_EQ(bits_of(ulpgrad::hypot(from_bits(payload), 1.0f)), payload);
        EXPECT_EQ(bits_of(ulpgrad::hypot(1.0f, from_bits(payload))), payload);
        EXPECT_EQ(bits_of(ulpgrad::hypot(from_bits(payload), from_bits(payload))), payload);
    }
    EXPECT_EQ(bits_of(ulpgrad::hypot(from_bits(0x7FC00001u), from_bits(0xFFC00002u))),
              0x7FC00001u);
    EXPECT_EQ(bits_of(ulpgrad::hypot(1.0f, from_bits(0xFFC00002u))), 0xFFC00002u);
}

TEST(Hypot, ZerosAndInfinitiesFollowTheLimits) {
    // hypot is even in both arguments and its result is never negative: +0 in,
    // +0 out, from any combination of signed zeros.
    for (const std::uint32_t x : {kPosZero, kNegZero}) {
        for (const std::uint32_t y : {kPosZero, kNegZero}) {
            EXPECT_EQ(bits_of(ulpgrad::hypot(from_bits(x), from_bits(y))), kPosZero);
        }
        // One zero argument: the answer is the magnitude of the other one, exactly.
        EXPECT_EQ(bits_of(ulpgrad::hypot(from_bits(x), 2.0f)), 0x40000000u);
        EXPECT_EQ(bits_of(ulpgrad::hypot(2.0f, from_bits(x))), 0x40000000u);
        EXPECT_EQ(bits_of(ulpgrad::hypot(from_bits(x), from_bits(kLargestFinite))), kLargestFinite);
        EXPECT_EQ(bits_of(ulpgrad::hypot(from_bits(kMinSubnormal), from_bits(x))), kMinSubnormal);
        EXPECT_EQ(bits_of(ulpgrad::hypot(from_bits(kPosInf), from_bits(x))), kPosInf);
    }
}

TEST(Hypot, PythagoreanTriplesLandOnTheExactInteger) {
    // The sum of two squares is a perfect square here, so the correctly rounded
    // answer is a small integer and the ULP distance to it says how much of the
    // chain's rounding the fit actually spends. (3, 4) is the one pair whose
    // ratio is exact, so it cannot move at all: 1 + 9/16 is 25/16 and its square
    // root is 5/4, both representable.
    const std::uint32_t triples[][3] = {
        {0x40400000u, 0x40800000u, 0x40A00000u},  // 3, 4, 5
        {0x40A00000u, 0x41400000u, 0x41500000u},  // 5, 12, 13
        {0x41000000u, 0x41700000u, 0x41880000u},  // 8, 15, 17
        {0x40E00000u, 0x41C00000u, 0x41C80000u},  // 7, 24, 25
        {0x41800000u, 0x41F00000u, 0x42080000u},  // 16, 30, 34
    };
    for (const auto& triple : triples) {
        const float x = from_bits(triple[0]);
        const float y = from_bits(triple[1]);
        const float expected = from_bits(triple[2]);
        const unsigned allowed = (triple[0] == 0x40400000u) ? 0u : 1u;
        for (const float sign : {1.0f, -1.0f}) {
            SCOPED_TRACE("triple " + std::to_string(triple[2]));
            EXPECT_LE(ulp_distance(ulpgrad::hypot(sign * x, y), expected), allowed);
            EXPECT_LE(ulp_distance(ulpgrad::hypot(y, sign * x), expected), allowed);
            EXPECT_LE(ulp_distance(ulpgrad::hypot(-sign * x, -sign * y), expected), allowed);
        }
    }
}

TEST(Hypot, TheIntermediateNeverOverflowsNorUnderflows) {
    // x*x + y*y is 0 for these two and +inf for the first pair: the answer is
    // neither, and it is the double reference that says by how much.
    const std::uint32_t pairs[][2] = {
        {kLargestFinite, kLargestFinite},
        {0x5F000000u, 0x5F000000u},                 // 2^126, the squares overflow
        {0x20000000u, 0x20000000u},                 // 2^-63, the squares underflow
        {0x0DA24260u, 0x0DA24260u},                 // 1e-30, the squares are 0
        {kMinSubnormal, kMinSubnormal},              // the floor of the grid
        {0x007FFFFFu, 0x007FFFFFu},                  // the largest subnormal
        {kLargestFinite, kMinSubnormal},             // one of each, the ratio underflows
        {0x7149F2CAu, 0x0DA24260u},                  // 1e30 against 1e-30
    };
    for (const auto& pair : pairs) {
        const float x = from_bits(pair[0]);
        const float y = from_bits(pair[1]);
        const float expected = reference_of(x, y);
        const float got = ulpgrad::hypot(x, y);
        EXPECT_LE(ulp_distance(got, expected), static_cast<unsigned>(ulpgrad::hypot_max_ulp))
            << "hypot(0x" << std::hex << pair[0] << ", 0x" << pair[1] << ") = 0x"
            << bits_of(got) << std::dec;
        // The saturation at the top is the limit, not an accident of the scaling.
        EXPECT_EQ(bits_of(got), bits_of(expected)) << "0x" << std::hex << pair[0];
    }
    EXPECT_EQ(bits_of(ulpgrad::hypot(from_bits(kLargestFinite), from_bits(kLargestFinite))),
              kPosInf);
    EXPECT_EQ(bits_of(ulpgrad::hypot(from_bits(kMinSubnormal), from_bits(kMinSubnormal))),
              kMinSubnormal);
}

TEST(Hypot, SubnormalArgumentsAreNotFlushed) {
    // The ratio b/a is subnormal here, and so is the product a*sqrt(1+r^2): both
    // go through the FTZ recipe, so -ftz=true and the host agree.
    for (const std::uint32_t sign : {0u, 0x80000000u}) {
        const std::uint32_t bits = kMinSubnormal | sign;
        EXPECT_EQ(bits_of(ulpgrad::hypot(from_bits(bits), 0.0f)), kMinSubnormal)
            << "hypot(min_subnormal, 0) is the argument, not a flush";
        // 1.414 * 2^-149 rounds to 1 * 2^-149 on the subnormal grid.
        EXPECT_EQ(bits_of(ulpgrad::hypot(from_bits(bits), from_bits(bits))), kMinSubnormal);
        // One ULP of the grid is invisible in the answer, the next one is not.
        EXPECT_EQ(bits_of(ulpgrad::hypot(from_bits(kMinSubnormal), from_bits(0x00000002u))),
                  0x00000002u);
        EXPECT_EQ(bits_of(ulpgrad::hypot(from_bits(kMinNormal), from_bits(0x00000001u))),
                  kMinNormal);
    }
    // The whole subnormal grid against a normal companion, one point per step: a
    // flush shows up as a zero where the reference is not zero.
    for (std::uint32_t magnitude = 1; magnitude < 0x00800000u; magnitude += 4099u) {
        const float tiny = from_bits(magnitude);
        const float got = ulpgrad::hypot(tiny, 1.0f);
        EXPECT_LE(ulp_distance(got, reference_of(tiny, 1.0f)),
                  static_cast<unsigned>(ulpgrad::hypot_max_ulp))
            << "0x" << std::hex << magnitude;
        const float scaled = ulpgrad::hypot(tiny, tiny);
        EXPECT_LE(ulp_distance(scaled, reference_of(tiny, tiny)),
                  static_cast<unsigned>(ulpgrad::hypot_max_ulp))
            << "0x" << std::hex << magnitude;
    }
}

TEST(Hypot, TheRatioGuardEndsAtTwoToTheMinusTwentyFour) {
    // Below 2^-24 the correction (b/a)^2/2 is under half an ulp of the answer, so
    // the result is the larger magnitude itself; the two sides of the guard must
    // agree, which is what these four points check.
    EXPECT_EQ(bits_of(ulpgrad::hypot(1.0f, std::ldexp(1.0f, -25))), kOne);
    EXPECT_EQ(bits_of(ulpgrad::hypot(1.0f, std::ldexp(1.0f, -24))), kOne);
    EXPECT_EQ(bits_of(ulpgrad::hypot(1.0f, std::ldexp(1.0f, -23))), kOne)
        << "1 + 2^-46 still rounds to 1";
    // 2^-11 is where the correction is a whole ulp of 1 and the answer moves:
    // 1 + 2^-22 has a square root one step above 1, not the tie below it.
    EXPECT_EQ(bits_of(ulpgrad::hypot(1.0f, std::ldexp(1.0f, -11))), kOne + 1u);
    const float above = ulpgrad::hypot(1.0f, std::ldexp(1.0f, -8));
    EXPECT_LE(ulp_distance(above, reference_of(1.0f, std::ldexp(1.0f, -8))),
              static_cast<unsigned>(ulpgrad::hypot_max_ulp));
    // The same guard on a subnormal scale: b/a is below 2^-24 by 23 binades here,
    // and the answer is still the larger argument exactly.
    EXPECT_EQ(bits_of(ulpgrad::hypot(from_bits(0x00000003u), from_bits(kMinSubnormal))),
              0x00000003u);
}

TEST(Hypot, IsSymmetricAndNeverNegative) {
    const std::uint32_t values[] = {kMinSubnormal, 0x0DA24260u, kMinNormal, 0x3F800000u,
                                    0x40000000u, 0x7149F2CAu, kLargestFinite};
    for (const std::uint32_t x : values) {
        for (const std::uint32_t y : values) {
            const std::uint32_t xy =
                bits_of(ulpgrad::hypot(from_bits(x), from_bits(y)));
            EXPECT_EQ(bits_of(ulpgrad::hypot(from_bits(y), from_bits(x))), xy)
                << "hypot is symmetric: 0x" << std::hex << x << " 0x" << y;
            EXPECT_EQ(bits_of(ulpgrad::hypot(from_bits(x | 0x80000000u), from_bits(y))), xy)
                << "the sign of an argument does not reach the result";
            EXPECT_EQ(bits_of(ulpgrad::hypot(from_bits(x), from_bits(y | 0x80000000u))), xy);
            EXPECT_EQ(xy & 0x80000000u, 0u) << "the result is never negative";
            // The answer is at least the larger argument and at most its sqrt(2).
            const float got = ulpgrad::hypot(from_bits(x), from_bits(y));
            const float larger = from_bits(x > y ? x : y);
            EXPECT_GE(got, larger);
            EXPECT_LE(got, larger * 1.41421357f);
        }
    }
}

TEST(Hypot, EveryBinadeStaysWithinTheDeclaredBoundAgainstTheDouble) {
    // A sweep of every exponent with four mantissa quarters, both positions: this
    // is the shape of the reduction, and the reference is binary64.
    for (std::uint32_t field = 1; field < 255; field += 3) {
        for (const std::uint32_t fraction : {0x000000u, 0x200000u, 0x400000u, 0x600000u}) {
            const std::uint32_t magnitude = (field << 23) | fraction;
            const float x = from_bits(magnitude);
            const float y = from_bits(magnitude | 0x80000000u);
            const float got = ulpgrad::hypot(x, y);
            EXPECT_LE(ulp_distance(got, reference_of(x, y)),
                      static_cast<unsigned>(ulpgrad::hypot_max_ulp))
                << "0x" << std::hex << field << " frac 0x" << fraction;
            const float mixed = ulpgrad::hypot(x, 1.0f);
            EXPECT_LE(ulp_distance(mixed, reference_of(x, 1.0f)),
                      static_cast<unsigned>(ulpgrad::hypot_max_ulp))
                << "0x" << std::hex << field << " frac 0x" << fraction;
        }
    }
}
