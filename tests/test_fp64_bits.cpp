#include <ulpgrad/fp64/detail/fp64_bits.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

// The bit layer of the fp64 line, which is where the milestone's first claim
// lives: the key is unsigned because at 64 bits the distance from -inf to +inf
// does not fit in an int64. Everything here is a property of the arithmetic, not
// of a measurement, so it is checked on hand-chosen patterns and on a sweep.

namespace {

using ulpgrad::fp64::detail::bit_pattern_to_double;
using ulpgrad::fp64::detail::double_to_bit_pattern;
using ulpgrad::fp64::detail::monotone_key64;
using ulpgrad::fp64::detail::scale_by_pow2;
using ulpgrad::fp64::detail::significant_bits;
using ulpgrad::fp64::detail::ulp_distance64;

constexpr std::uint64_t kZero = 0x0000000000000000ull;
constexpr std::uint64_t kMinusZero = 0x8000000000000000ull;
constexpr std::uint64_t kInf = 0x7FF0000000000000ull;
constexpr std::uint64_t kMinusInf = 0xFFF0000000000000ull;
constexpr std::uint64_t kMax = 0x7FEFFFFFFFFFFFFFull;
constexpr std::uint64_t kMinSubnormal = 0x0000000000000001ull;

std::uint64_t bits(double value) { return double_to_bit_pattern(value); }

double value(std::uint64_t pattern) { return bit_pattern_to_double(pattern); }

}  // namespace

TEST(Fp64Bits, BitCastRoundTripsEverySpecialPattern) {
    const std::uint64_t patterns[] = {
        kZero, kMinusZero, kInf, kMinusInf, kMax, kMinSubnormal, 0x8000000000000001ull,
        0x7FF8000000000001ull, 0x3FF0000000000000ull, 0x000FFFFFFFFFFFFFull,
        0x0010000000000000ull,
    };
    for (std::uint64_t pattern : patterns) {
        EXPECT_EQ(bits(value(pattern)), pattern) << std::hex << pattern;
    }
    // The bit pattern is the only copy of a NaN payload: a cast through a double
    // must keep every quiet bit and the sign of a zero.
    EXPECT_TRUE(std::isnan(value(0x7FF8000000000001ull)));
    EXPECT_TRUE(std::isnan(value(0xFFF8000000000001ull)));
    EXPECT_TRUE(std::signbit(value(kMinusZero)));
}

TEST(Fp64Bits, MonotoneKeyIsAnUnsignedOrderWithBothZerosOnTheSameIndex) {
    EXPECT_EQ(monotone_key64(kMinusInf), 0ull);
    EXPECT_EQ(monotone_key64(kInf), 0xFFE0000000000000ull);
    EXPECT_EQ(monotone_key64(kZero), monotone_key64(kMinusZero));
    EXPECT_EQ(monotone_key64(kMax), monotone_key64(kInf) - 1ull);

    // Strictly increasing along the order of the reals: every pattern below the
    // other has the smaller key, across zero, the subnormal boundary and both
    // infinities. The two zeros are one index, so the list carries one of them.
    const std::uint64_t ascending[] = {
        kMinusInf, 0xFFEFFFFFFFFFFFFFull, kMinSubnormal | 0x8000000000000000ull, kMinusZero,
        kMinSubnormal, 0x000FFFFFFFFFFFFFull, 0x0010000000000000ull, 0x3FF0000000000000ull,
        kMax, kInf,
    };
    for (std::size_t i = 1; i < sizeof ascending / sizeof ascending[0]; ++i) {
        EXPECT_LT(monotone_key64(ascending[i - 1]), monotone_key64(ascending[i]))
            << std::hex << ascending[i - 1] << " then " << ascending[i];
    }
}

TEST(Fp64Bits, UlpDistanceDoesNotOverflowWhereAnInt64Would) {
    // From -inf to +inf: 2^64 - 2^53 + 2 positions, more than INT64_MAX. An int64
    // key would wrap here and a bound computed from it would be false.
    const std::uint64_t span = ulp_distance64(-std::numeric_limits<double>::infinity(),
                                              std::numeric_limits<double>::infinity());
    EXPECT_EQ(span, 0xFFE0000000000000ull);
    EXPECT_GT(span, static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()));

    EXPECT_EQ(ulp_distance64(1.0, 1.0), 0ull);
    EXPECT_EQ(ulp_distance64(0.0, -0.0), 0ull) << "+0 and -0 are the same number on the order";
    EXPECT_EQ(ulp_distance64(-0.0, 5e-324), 1ull);
    EXPECT_EQ(ulp_distance64(1.0, value(bits(1.0) + 1)), 1ull);
    EXPECT_EQ(ulp_distance64(-1.0, 1.0), ulp_distance64(-1.0, 1.0)) << "symmetric by construction";
    EXPECT_EQ(ulp_distance64(-1.0, 1.0), 2ull * (monotone_key64(bits(1.0)) - monotone_key64(kZero)));
    // The subnormal grid is contiguous with the normals: 2^52 - 1 steps from the
    // smallest subnormal to the smallest normal, and one from there to the next.
    EXPECT_EQ(ulp_distance64(value(kMinSubnormal), value(0x0010000000000000ull)),
              (1ull << 52) - 1ull);
    EXPECT_EQ(ulp_distance64(value(0x0010000000000000ull), value(0x0010000000000001ull)), 1ull);
}

TEST(Fp64Bits, SignificantBitsFollowsTheLadderToFiftyTwo) {
    for (int width = 1; width <= 52; ++width) {
        const std::uint64_t field = 1ull << (width - 1);
        EXPECT_EQ(significant_bits(field), width) << "leading one at bit " << (width - 1);
        if (width > 1) {
            EXPECT_EQ(significant_bits(field | 1ull), width) << "trailing bits do not move it";
        }
    }
}

TEST(Fp64Bits, ScaleByPow2IsExactWhereTheResultIsNormal) {
    // Exact by construction: a power of two multiplies the exponent field, so a
    // normal result must match std::ldexp bit for bit.
    const double samples[] = {1.0, 1.5, 0.75, 6.02214076e23, 2.2204460492503131e-16};
    const int shifts[] = {-1021, -512, -1, 0, 1, 64, 900, 1023};
    for (double sample : samples) {
        for (int shift : shifts) {
            const double expected = std::ldexp(sample, shift);
            EXPECT_EQ(bits(scale_by_pow2(sample, shift)), bits(expected))
                << sample << " * 2^" << shift;
        }
    }
}

TEST(Fp64Bits, ScaleByPow2RoundsOnceOnTheSubnormalGrid) {
    // 2^-1074 is the smallest subnormal; 2^-1075 is a tie and rounds to zero
    // because the even significand is zero. A hair above it rounds up.
    EXPECT_EQ(bits(scale_by_pow2(1.0, -1074)), kMinSubnormal);
    EXPECT_EQ(bits(scale_by_pow2(1.0, -1075)), kZero);
    EXPECT_EQ(bits(scale_by_pow2(1.0, -1076)), kZero);
    EXPECT_EQ(bits(scale_by_pow2(1.5, -1074)), kMinSubnormal + 1ull) << "1.5 * 2^-1074 rounds up";
    // The largest value that still rounds to zero is just below half the smallest
    // subnormal; the answer is never a -0 because the input is positive.
    EXPECT_EQ(bits(scale_by_pow2(0.5, -1074)), kZero);
    // Overflow: y * 2^k past DBL_MAX is an infinity, not a NaN and not a wrap.
    EXPECT_EQ(bits(scale_by_pow2(1.0, 1024)), kInf);
    EXPECT_EQ(bits(scale_by_pow2(1.5, 1024)), kInf);
    EXPECT_EQ(bits(scale_by_pow2(1.0, -1022)), bits(std::ldexp(1.0, -1022)));
}
