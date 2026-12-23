#include <ulpgrad/complex.h>
#include <ulpgrad/erf.h>
#include <ulpgrad/exp.h>
#include <ulpgrad/fma.h>
#include <ulpgrad/gelu.h>
#include <ulpgrad/hyperbolic.h>
#include <ulpgrad/hypot.h>
#include <ulpgrad/inverse_hyperbolic.h>
#include <ulpgrad/inverse_trig.h>
#include <ulpgrad/log.h>
#include <ulpgrad/minmax.h>
#include <ulpgrad/pow.h>
#include <ulpgrad/predicates.h>
#include <ulpgrad/remainder.h>
#include <ulpgrad/roots.h>
#include <ulpgrad/rounding.h>
#include <ulpgrad/rsqrt.h>
#include <ulpgrad/sigmoid.h>
#include <ulpgrad/sign.h>
#include <ulpgrad/silu.h>
#include <ulpgrad/tables.h>
#include <ulpgrad/tanh.h>
#include <ulpgrad/trig.h>
#include <ulpgrad/detail/bits.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <utility>

namespace {

constexpr std::uint32_t kPosInf = 0x7F800000u;
constexpr std::uint32_t kNegInf = 0xFF800000u;
constexpr std::uint32_t kPosZero = 0x00000000u;
constexpr std::uint32_t kNegZero = 0x80000000u;
constexpr std::uint32_t kOne = 0x3F800000u;
constexpr std::uint32_t kLargestFinite = 0x7F7FFFFFu;
constexpr std::uint32_t kMinSubnormal = 0x00000001u;
constexpr std::uint32_t kMinNormal = 0x00800000u;
constexpr std::uint32_t kQuietNan = 0x7FC00000u;

// Contracts the callers rely on and the compiler can prove.
static_assert(noexcept(ulpgrad::erf(0.0f)), "erf cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::erfc(0.0f)), "erfc cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::exp(0.0f)), "exp cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::exp2(0.0f)), "exp2 cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::expm1(0.0f)), "expm1 cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::fma(1.0f, 1.0f, 1.0f)), "fma cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::rsqrt(0.0f)), "rsqrt cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::log(1.0f)), "log cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::log2(1.0f)), "log2 cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::log1p(1.0f)), "log1p cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::tanh(1.0f)), "tanh cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::sigmoid(1.0f)), "sigmoid cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::silu(1.0f)), "silu cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::gelu_tanh(1.0f)), "gelu_tanh cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::sin(1.0f)), "sin cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::cos(1.0f)), "cos cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::asin(1.0f)), "asin cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::acos(1.0f)), "acos cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::atan2(1.0f, 1.0f)), "atan2 cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::hypot(1.0f, 1.0f)), "hypot cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::pow(1.0f, 1.0f)), "pow cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::fmod(1.0f, 1.0f)), "fmod cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::remainder(1.0f, 1.0f)),
              "remainder cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::sqrt(1.0f)), "sqrt cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::log10(1.0f)), "log10 cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::atan(1.0f)), "atan cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::tan(1.0f)), "tan cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::sinh(1.0f)), "sinh cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::cosh(1.0f)), "cosh cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::asinh(1.0f)), "asinh cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::acosh(1.0f)), "acosh cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::atanh(1.0f)), "atanh cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::cbrt(1.0f)), "cbrt cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::abs(1.0f)), "abs cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::copysign(1.0f, 1.0f)),
              "copysign cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::isnan(1.0f)), "isnan cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::isinf(1.0f)), "isinf cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::isfinite(1.0f)), "isfinite cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::ceil(1.0f)), "ceil cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::floor(1.0f)), "floor cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::trunc(1.0f)), "trunc cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::round(1.0f)), "round cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::lround(1.0f)), "lround cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::llround(1.0f)), "llround cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::min(1.0f, 1.0f)), "min cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::max(1.0f, 1.0f)), "max cannot fail, so it cannot throw");

float from_bits(std::uint32_t bits) { return ulpgrad::detail::bit_pattern_to_float(bits); }

std::uint32_t bits_of(float value) { return ulpgrad::detail::float_to_bit_pattern(value); }

// Compares bit patterns, not values: -0 and +0 compare equal but are different
// results, and the payload of a NaN is only visible in the pattern.
void expect_bits(float actual, std::uint32_t expected) {
    EXPECT_EQ(bits_of(actual), expected)
        << "got 0x" << std::hex << bits_of(actual) << " (" << actual << "), expected 0x"
        << expected << " (" << from_bits(expected) << ")" << std::dec;
}

}  // namespace

// ----------------------------------------------------------------------------- //
// SpecialCases
// ----------------------------------------------------------------------------- //

TEST(SpecialCases, NanKeepsItsPayloadOrSelectsTheOtherOperand) {
    // A NaN argument keeps its payload on unary functions and min/max select the
    // other operand; both are stronger than "the result is a NaN".
    const std::uint32_t patterns[] = {
        0x7FC00000u,  // quiet NaN, zero payload
        0x7FC00001u,  // quiet NaN, non-zero payload
        0x7F800001u,  // signalling NaN
        0xFFC00000u,  // negative quiet NaN
        0xFFA12345u,  // negative quiet NaN with a payload
    };
    for (const std::uint32_t bits : patterns) {
        SCOPED_TRACE("pattern 0x" + std::to_string(bits));
        expect_bits(ulpgrad::erf(from_bits(bits)), bits);
        expect_bits(ulpgrad::erfc(from_bits(bits)), bits);
        expect_bits(ulpgrad::exp(from_bits(bits)), bits);
        expect_bits(ulpgrad::exp2(from_bits(bits)), bits);
        expect_bits(ulpgrad::expm1(from_bits(bits)), bits);
        expect_bits(ulpgrad::rsqrt(from_bits(bits)), bits);
        expect_bits(ulpgrad::log(from_bits(bits)), bits);
        expect_bits(ulpgrad::log2(from_bits(bits)), bits);
        expect_bits(ulpgrad::log1p(from_bits(bits)), bits);
        expect_bits(ulpgrad::tanh(from_bits(bits)), bits);
        expect_bits(ulpgrad::sigmoid(from_bits(bits)), bits);
        expect_bits(ulpgrad::silu(from_bits(bits)), bits);
        expect_bits(ulpgrad::gelu_tanh(from_bits(bits)), bits);
        expect_bits(ulpgrad::sin(from_bits(bits)), bits);
        expect_bits(ulpgrad::cos(from_bits(bits)), bits);
        float sine = 0.0f;
        float cosine = 0.0f;
        ulpgrad::sincos(from_bits(bits), &sine, &cosine);
        expect_bits(sine, bits);
        expect_bits(cosine, bits);
        expect_bits(ulpgrad::asin(from_bits(bits)), bits);
        expect_bits(ulpgrad::acos(from_bits(bits)), bits);
        expect_bits(ulpgrad::atan2(from_bits(bits), 1.0f), bits);
        expect_bits(ulpgrad::atan2(1.0f, from_bits(bits)), bits);
        expect_bits(ulpgrad::sqrt(from_bits(bits)), bits);
        expect_bits(ulpgrad::log10(from_bits(bits)), bits);
        expect_bits(ulpgrad::atan(from_bits(bits)), bits);
        expect_bits(ulpgrad::tan(from_bits(bits)), bits);
        expect_bits(ulpgrad::sinh(from_bits(bits)), bits);
        expect_bits(ulpgrad::cosh(from_bits(bits)), bits);
        expect_bits(ulpgrad::asinh(from_bits(bits)), bits);
        expect_bits(ulpgrad::acosh(from_bits(bits)), bits);
        expect_bits(ulpgrad::atanh(from_bits(bits)), bits);
        expect_bits(ulpgrad::cbrt(from_bits(bits)), bits);
        expect_bits(ulpgrad::fma(from_bits(bits), 1.0f, 0.0f), bits);
        expect_bits(ulpgrad::fma(1.0f, from_bits(bits), 0.0f), bits);
        expect_bits(ulpgrad::fma(1.0f, 1.0f, from_bits(bits)), bits);
        expect_bits(ulpgrad::fmod(from_bits(bits), 1.0f), bits);
        expect_bits(ulpgrad::fmod(1.0f, from_bits(bits)), bits);
        expect_bits(ulpgrad::remainder(from_bits(bits), 1.0f), bits);
        expect_bits(ulpgrad::remainder(1.0f, from_bits(bits)), bits);
        expect_bits(ulpgrad::ceil(from_bits(bits)), bits);
        expect_bits(ulpgrad::floor(from_bits(bits)), bits);
        expect_bits(ulpgrad::trunc(from_bits(bits)), bits);
        expect_bits(ulpgrad::round(from_bits(bits)), bits);
        expect_bits(ulpgrad::min(from_bits(bits), from_bits(kOne)), kOne);
        expect_bits(ulpgrad::min(from_bits(kOne), from_bits(bits)), kOne);
        expect_bits(ulpgrad::max(from_bits(bits), from_bits(kOne)), kOne);
        expect_bits(ulpgrad::max(from_bits(kOne), from_bits(bits)), kOne);
    }
}

TEST(SpecialCases, InfinitiesSaturateInTheCorrectDirection) {
    expect_bits(ulpgrad::exp(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::exp(from_bits(kNegInf)), kPosZero);  // +0, never -0
    expect_bits(ulpgrad::exp2(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::exp2(from_bits(kNegInf)), kPosZero);
    expect_bits(ulpgrad::expm1(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::expm1(from_bits(kNegInf)), 0xBF800000u);  // -1
}

TEST(SpecialCases, Expm1ZerosKeepTheirSign) {
    // expm1 is one of the functions where -0 in and -0 out is the whole contract.
    expect_bits(ulpgrad::expm1(0.0f), kPosZero);
    expect_bits(ulpgrad::expm1(from_bits(kNegZero)), kNegZero);
}

TEST(SpecialCases, BothZerosReturnExactlyOne) {
    // exp(+-0) is exactly 1.0, and the sign of the zero does not leak: the
    // result has to be 0x3F800000 from either argument.
    expect_bits(ulpgrad::exp(0.0f), kOne);
    expect_bits(ulpgrad::exp(from_bits(kNegZero)), kOne);
    expect_bits(ulpgrad::exp2(0.0f), kOne);
    expect_bits(ulpgrad::exp2(from_bits(kNegZero)), kOne);
}

TEST(SpecialCases, LargestFiniteArgumentOverflows) {
    expect_bits(ulpgrad::exp(from_bits(kLargestFinite)), kPosInf);
    expect_bits(ulpgrad::exp2(from_bits(kLargestFinite)), kPosInf);
    expect_bits(ulpgrad::expm1(from_bits(kLargestFinite)), kPosInf);
    expect_bits(ulpgrad::expm1(from_bits(kLargestFinite | 0x80000000u)), 0xBF800000u);
}

TEST(SpecialCases, OverflowThresholdIsExactOnBothSides) {
    // 0x42B17218 is the smallest float32 whose correctly rounded exp is +inf,
    // computed by bisection against the 40-digit reference. The guard therefore
    // cannot be off by one: the neighbour below still has a finite result.
    expect_bits(ulpgrad::exp(from_bits(0x42B17218u)), kPosInf);
    expect_bits(ulpgrad::exp(from_bits(0x42B17217u)), 0x7F7FFF84u);
    expect_bits(ulpgrad::exp(from_bits(0x42B17219u)), kPosInf);

    // 128.0 is the smallest float32 whose rounded 2^x is +inf, and no float32
    // exists between 128.0 and the exact real threshold, so the guard is exact.
    expect_bits(ulpgrad::exp2(128.0f), kPosInf);
    expect_bits(ulpgrad::exp2(from_bits(0x42FFFFFFu)), 0x7F7FFFA7u);
}

TEST(SpecialCases, UnderflowThresholdIsExactOnBothSides) {
    // 0xC2CFF1B5 is the largest float32 whose correctly rounded exp is +0; the
    // neighbour above it lands on the smallest subnormal, i.e. the rounding
    // boundary between "zero" and "one unit in the last place" is here.
    expect_bits(ulpgrad::exp(from_bits(0xC2CFF1B5u)), kPosZero);
    expect_bits(ulpgrad::exp(from_bits(0xC2CFF1B4u)), kMinSubnormal);
    expect_bits(ulpgrad::exp(from_bits(0xC2CFF1B6u)), kPosZero);

    // -150 is exactly half the smallest subnormal, which rounds to zero, so
    // -150 itself is the threshold and the neighbour above is not.
    expect_bits(ulpgrad::exp2(-150.0f), kPosZero);
    expect_bits(ulpgrad::exp2(from_bits(0xC315FFFFu)), kMinSubnormal);
}

TEST(SpecialCases, SubnormalResultsStartAtTheRightArgument) {
    // The first argument whose exp is subnormal still produces a large
    // subnormal; the transition into 0x00800000 is not reachable from a float32
    // argument, which is why the carry is implemented but untested here.
    expect_bits(ulpgrad::exp(from_bits(0xC2AEAC50u)), 0x007FFFE6u);

    // 2^-126 is exactly representable and is the last normal result of exp2;
    // one ULP further down the argument leaves the normal range by about 90
    // subnormal ULP, because one float32 step of the argument is a 1.19e-7
    // relative step of the result and the subnormal grid is 2^-149 wide.
    expect_bits(ulpgrad::exp2(-126.0f), kMinNormal);
    expect_bits(ulpgrad::exp2(from_bits(0xC2FC0001u)), 0x007FFFD4u);
}

TEST(SpecialCases, SubnormalArgumentsReturnExactlyOne) {
    // exp(x) for |x| < 2^-126 is within one ULP of 1.0 from both sides, so the
    // correct answer is 1.0 and the polynomial path never sees the subnormal.
    expect_bits(ulpgrad::exp(from_bits(kMinSubnormal)), kOne);
    expect_bits(ulpgrad::exp(from_bits(0x807FFFFFu)), kOne);
    expect_bits(ulpgrad::exp2(from_bits(kMinSubnormal)), kOne);
    expect_bits(ulpgrad::exp2(from_bits(0x807FFFFFu)), kOne);
}

// ----------------------------------------------------------------------------- //
// Rsqrt
// ----------------------------------------------------------------------------- //

TEST(Rsqrt, ZerosAndInfinitiesFollowTheDivisionContract) {
    // 1/sqrt(x) is a division, and a division by a signed zero has a sign:
    // 1/sqrt(-0) is -inf, not +inf. Getting this from 1.0f/sqrtf(x) would be
    // correct on both targets, but the function never divides, so the sign is
    // carried in the bit pattern explicitly.
    expect_bits(ulpgrad::rsqrt(from_bits(kPosZero)), kPosInf);
    expect_bits(ulpgrad::rsqrt(from_bits(kNegZero)), kNegInf);
    expect_bits(ulpgrad::rsqrt(from_bits(kPosInf)), kPosZero);
    expect_bits(ulpgrad::rsqrt(from_bits(kNegInf)), kQuietNan);
}

TEST(Rsqrt, NegativeArgumentReturnsTheCanonicalQuietNan) {
    // The pattern is written into the bits rather than produced by an invalid
    // operation, because the NaN an invalid operation yields is the target's
    // choice: x86 hands back -nan and CUDA hands back +nan, and the parity
    // claim would break on a bit that the library never promised.
    expect_bits(ulpgrad::rsqrt(from_bits(kOne | 0x80000000u)), kQuietNan);
    expect_bits(ulpgrad::rsqrt(-2.0f), kQuietNan);
    expect_bits(ulpgrad::rsqrt(from_bits(kMinSubnormal | 0x80000000u)), kQuietNan);
    expect_bits(ulpgrad::rsqrt(from_bits(kLargestFinite | 0x80000000u)), kQuietNan);
}

TEST(Rsqrt, PowersOfFourAreExact) {
    // An even exponent means the reduction hands Newton M = 1, and the iterate
    // converges to the exact answer rather than to within an ULP of it. These
    // are the points where a 1 ULP bound is not good enough to hide behind.
    expect_bits(ulpgrad::rsqrt(1.0f), kOne);
    expect_bits(ulpgrad::rsqrt(4.0f), 0x3F000000u);    // 0.5
    expect_bits(ulpgrad::rsqrt(0.25f), 0x40000000u);   // 2.0
    expect_bits(ulpgrad::rsqrt(0.0625f), 0x40800000u);  // 4.0
    expect_bits(ulpgrad::rsqrt(1024.0f), 0x3D000000u);  // 0.03125
}

TEST(Rsqrt, SubnormalArgumentIsRenormalisedNotFlushed) {
    // The smallest normal argument is a power of two, so the reduction hands
    // Newton M = 1 and the answer is 2^63 exactly. A subnormal input is the case
    // that separates this implementation from one that scales the float:
    // 2^-149 * 2^24 is exact on the host and flushed to zero under -ftz=true on
    // the device, so the renormalisation is done with integer shifts on both.
    expect_bits(ulpgrad::rsqrt(from_bits(kMinNormal)), 0x5F000000u);

    // The irrational answers are checked against binary64 with a single
    // rounding. That cannot land on a tie: 1/sqrt(m) is rational only when m is
    // the square of a dyadic rational, and then it is a power of two and lands
    // in the exact case above.
    const std::uint32_t patterns[] = {kMinSubnormal, 0x00000002u, 0x00000003u, 0x00400000u,
                                      0x007FFFFFu, kLargestFinite};
    for (const std::uint32_t bits : patterns) {
        const float x = from_bits(bits);
        const float expected = static_cast<float>(1.0 / std::sqrt(static_cast<double>(x)));
        EXPECT_LE(ulpgrad::detail::ulp_distance(ulpgrad::rsqrt(x), expected),
                  static_cast<unsigned>(ulpgrad::rsqrt_max_ulp))
            << "input 0x" << std::hex << bits << std::dec;
    }
    // The largest finite argument is the smallest result, and it is still
    // normal: no output of rsqrt can be subnormal, which is why the scaling step
    // never rounds.
    expect_bits(ulpgrad::rsqrt(from_bits(kLargestFinite)), 0x1F800000u);
}

// ----------------------------------------------------------------------------- //
// Log, Log2, Log1p
// ----------------------------------------------------------------------------- //

TEST(Log, ZerosLandOnMinusInfinityAndOneIsExact) {
    // log(+-0) is -inf: the sign of the zero does not survive a logarithm, and
    // log(1.0f +- 0) is the one input whose answer the series can give exactly,
    // which is why the reduction's `m - 1` has to be exact for it.
    expect_bits(ulpgrad::log(0.0f), kNegInf);
    expect_bits(ulpgrad::log(from_bits(kNegZero)), kNegInf);
    expect_bits(ulpgrad::log(1.0f), kPosZero);
    expect_bits(ulpgrad::log(from_bits(kOne)), kPosZero);
    expect_bits(ulpgrad::log(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::log(from_bits(kNegInf)), kQuietNan);
}

TEST(Log, NegativeArgumentReturnsTheCanonicalQuietNan) {
    expect_bits(ulpgrad::log(-1.0f), kQuietNan);
    expect_bits(ulpgrad::log(from_bits(kMinSubnormal | 0x80000000u)), kQuietNan);
    expect_bits(ulpgrad::log(from_bits(kLargestFinite | 0x80000000u)), kQuietNan);
    expect_bits(ulpgrad::log2(-1.0f), kQuietNan);
    expect_bits(ulpgrad::log2(from_bits(kNegInf)), kQuietNan);
}

TEST(Log, SubnormalArgumentsAreRenormalised) {
    // The smallest subnormal is 2^-149, so its logarithm is exactly
    // -149*ln2 = -103.27893; the reduction finds that exponent with integer
    // shifts, since scaling the float would be flushed by -ftz=true.
    expect_bits(ulpgrad::log(from_bits(kMinSubnormal)), 0xC2CE8ED0u);
    expect_bits(ulpgrad::log(from_bits(kMinNormal)), 0xC2AEAC50u);  // -126*ln2
    expect_bits(ulpgrad::log(from_bits(kLargestFinite)), 0x42B17218u);
    // One ULP either side of 1: the answer is tiny, and a reduction that lost
    // the exactness of `m - 1` would return zero for both. These two are not
    // exact answers -- with e = 0 the whole result comes from the series -- so
    // they are checked against the 40-digit reference within the declared bound.
    const float below = ulpgrad::log(from_bits(0x3F7FFFFFu));
    const float above = ulpgrad::log(from_bits(0x3F800001u));
    EXPECT_NE(below, 0.0f);
    EXPECT_NE(above, 0.0f);
    EXPECT_LE(ulpgrad::detail::ulp_distance(below, from_bits(0xB3800000u)),
              static_cast<unsigned>(ulpgrad::log_max_ulp));
    EXPECT_LE(ulpgrad::detail::ulp_distance(above, from_bits(0x33FFFFFFu)),
              static_cast<unsigned>(ulpgrad::log_max_ulp));
}

TEST(Log2, PowersOfTwoAreTheExactInteger) {
    // What the separate fit buys, spot-checked on the three ends of the range.
    expect_bits(ulpgrad::log2(1.0f), kPosZero);
    expect_bits(ulpgrad::log2(1024.0f), 0x41200000u);                 // 10
    expect_bits(ulpgrad::log2(0.5f), 0xBF800000u);                    // -1
    expect_bits(ulpgrad::log2(from_bits(kMinNormal)), 0xC2FC0000u);   // -126
    expect_bits(ulpgrad::log2(from_bits(kMinSubnormal)), 0xC3150000u);  // -149
    expect_bits(ulpgrad::log2(from_bits(kLargestFinite)), 0x43000000u);  // rounds to 128
    expect_bits(ulpgrad::log2(0.0f), kNegInf);
    expect_bits(ulpgrad::log2(from_bits(kNegZero)), kNegInf);
}

TEST(Log1p, DomainEdgesAreHandledWithoutArithmetic) {
    // -1 has no logarithm: it is the pole, and the guard is a comparison rather
    // than a division that would hand the answer to the target's infinity.
    expect_bits(ulpgrad::log1p(-1.0f), kNegInf);
    expect_bits(ulpgrad::log1p(-1.0000001f), kQuietNan);
    expect_bits(ulpgrad::log1p(from_bits(kNegInf)), kQuietNan);
    expect_bits(ulpgrad::log1p(from_bits(kPosInf)), kPosInf);
    // Both zeros, with their signs: log1p is one of the functions where -0 in
    // and -0 out is the whole contract.
    expect_bits(ulpgrad::log1p(0.0f), kPosZero);
    expect_bits(ulpgrad::log1p(from_bits(kNegZero)), kNegZero);
}

TEST(Log1p, ValuesBelowTheGuardAreReturnedUnchanged) {
    // 1e-30 and 1e-38 are the reason the function exists: log(1.0f + x) rounds
    // both of them to zero, while the correct answer is x to within an ULP. The
    // subnormals are covered by the same guard, so no arithmetic ever sees them
    // and -ftz=true cannot change the answer on the device.
    expect_bits(ulpgrad::log1p(1.0e-30f), bits_of(1.0e-30f));
    expect_bits(ulpgrad::log1p(1.0e-38f), bits_of(1.0e-38f));
    expect_bits(ulpgrad::log1p(from_bits(kMinSubnormal)), kMinSubnormal);
    expect_bits(ulpgrad::log1p(from_bits(kMinSubnormal | 0x80000000u)),
                kMinSubnormal | 0x80000000u);
    // Just above the guard the series takes over and must still agree with `x`
    // to within the declared bound.
    const float tiny = std::ldexp(1.0f, -24);
    EXPECT_LE(ulpgrad::detail::ulp_distance(ulpgrad::log1p(tiny), tiny),
              static_cast<unsigned>(ulpgrad::log1p_max_ulp));
}

// ----------------------------------------------------------------------------- //
// Tanh
// ----------------------------------------------------------------------------- //

TEST(Tanh, ZerosKeepTheirSignAndInfinitiesSaturate) {
    // tanh is one of the few functions where -0 in and -0 out is a contract: the
    // polynomial is x plus a correction, and -0 + -0 is -0.
    expect_bits(ulpgrad::tanh(0.0f), kPosZero);
    expect_bits(ulpgrad::tanh(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::tanh(from_bits(kPosInf)), kOne);
    expect_bits(ulpgrad::tanh(from_bits(kNegInf)), 0xBF800000u);
}

TEST(Tanh, SaturationThresholdIsExactOnBothSides) {
    // 0x41102CB4 is the smallest float32 whose correctly rounded tanh is 1.0,
    // found by bisection against the 40-digit reference. One pattern below it the
    // exp2 branch runs and still returns 1.0 -- that is the point: the guard is a
    // shortcut, not the thing that produces the value.
    expect_bits(ulpgrad::tanh(from_bits(0x41102CB4u)), kOne);
    expect_bits(ulpgrad::tanh(from_bits(0x41102CB5u)), kOne);
    expect_bits(ulpgrad::tanh(from_bits(0x41102CB3u)), kOne);
    expect_bits(ulpgrad::tanh(from_bits(0x41102CB4u | 0x80000000u)), 0xBF800000u);
    // The largest finite argument is saturated in both directions.
    expect_bits(ulpgrad::tanh(from_bits(kLargestFinite)), kOne);
    expect_bits(ulpgrad::tanh(from_bits(kLargestFinite | 0x80000000u)), 0xBF800000u);
}

TEST(Tanh, TinyArgumentsComeBackUnchanged) {
    // |x| < 2^-25 puts x^3*R(x^2) below half an ULP of x, so the correction cannot
    // move the result -- including on the device, where -ftz=true flushes x*x to
    // zero for these arguments and the correction becomes exactly zero instead of
    // a denormal.
    expect_bits(ulpgrad::tanh(from_bits(kMinSubnormal)), kMinSubnormal);
    expect_bits(ulpgrad::tanh(from_bits(kMinSubnormal | 0x80000000u)),
                kMinSubnormal | 0x80000000u);
    const float tiny = std::ldexp(1.0f, -30);
    expect_bits(ulpgrad::tanh(tiny), bits_of(tiny));
    expect_bits(ulpgrad::tanh(-tiny), bits_of(-tiny));
    // Just above that the polynomial takes over and the answer is still within
    // the declared bound of x itself.
    const float borderline = std::ldexp(1.0f, -12);
    EXPECT_LE(ulpgrad::detail::ulp_distance(ulpgrad::tanh(borderline), borderline),
              static_cast<unsigned>(ulpgrad::tanh_max_ulp));
}

TEST(Tanh, IsBoundedByOne) {
    // tanh never leaves [-1, 1], which the whole branch structure has to respect:
    // a wrong sign in the exp2 branch would show up as a value above the bound.
    for (std::uint32_t bits = 0x00000001u; bits < 0x7F7FFFFFu; bits = bits * 3u + 7u) {
        const float x = from_bits(bits);
        if (!(x < 1.0e30f)) {
            continue;
        }
        const float value = ulpgrad::tanh(x);
        EXPECT_LE(value, 1.0f) << "x = " << x;
        EXPECT_GE(value, -1.0f) << "x = " << x;
    }
}

// ----------------------------------------------------------------------------- //
// Sigmoid and Silu
// ----------------------------------------------------------------------------- //

TEST(Sigmoid, ZerosAreOneHalfAndInfinitiesSaturate) {
    expect_bits(ulpgrad::sigmoid(0.0f), 0x3F000000u);                 // 0.5
    expect_bits(ulpgrad::sigmoid(from_bits(kNegZero)), 0x3F000000u);  // 0.5, no sign leak
    expect_bits(ulpgrad::sigmoid(from_bits(kPosInf)), kOne);
    expect_bits(ulpgrad::sigmoid(from_bits(kNegInf)), kPosZero);
}

TEST(Sigmoid, StaysInsideTheUnitInterval) {
    // The branch structure has to keep the result in [0, 1]; a wrong sign in the
    // negative branch would show up as a value outside it.
    for (std::uint32_t bits = 0x00000001u; bits < 0x7F7FFFFFu; bits = bits * 3u + 7u) {
        const float value = ulpgrad::sigmoid(from_bits(bits));
        EXPECT_LE(value, 1.0f) << "x = " << from_bits(bits);
        EXPECT_GE(value, 0.0f) << "x = " << from_bits(bits);
    }
}

TEST(Silu, ZerosKeepTheirSignAndInfinitiesFollowTheLimit) {
    expect_bits(ulpgrad::silu(0.0f), kPosZero);
    expect_bits(ulpgrad::silu(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::silu(from_bits(kPosInf)), kPosInf);
    // silu(-inf) is the limit of x*sigmoid(x): a negative zero, not -inf*0 = NaN.
    expect_bits(ulpgrad::silu(from_bits(kNegInf)), kNegZero);
}

TEST(Silu, DeepNegativeTailRoundsToNegativeZero) {
    // The magnitude falls under half the smallest subnormal, and the sign still has
    // to be the argument's. -1e30 and -FLT_MAX are the points whose x*inv_ln2 has no
    // int to land in: the tail answers a signed zero before that cast can see them.
    expect_bits(ulpgrad::silu(-200.0f), kNegZero);
    expect_bits(ulpgrad::silu(-1.0e30f), kNegZero);
    expect_bits(ulpgrad::silu(from_bits(kLargestFinite | 0x80000000u)), kNegZero);
    expect_bits(ulpgrad::silu(from_bits(kNegInf)), kNegZero);
}

TEST(Silu, UnderflowBoundaryIsExactOnBothSides) {
    // 0x42D95214 is the first magnitude whose x*e^x sits under half the smallest
    // subnormal, so it rounds to zero to even; one pattern below it is exactly one
    // quantum of the subnormal grid: the two answers are the whole tail, split.
    expect_bits(ulpgrad::silu(from_bits(0xC2D95214u)), kNegZero);
    expect_bits(ulpgrad::silu(from_bits(0xC2D95213u)), kMinSubnormal | 0x80000000u);
}

// ----------------------------------------------------------------------------- //
// Gelu tanh-approximation
// ----------------------------------------------------------------------------- //

TEST(Gelu, ZerosKeepTheirSignAndInfinitiesFollowTheLimit) {
    // gelu(+-0) is +-0: t is +-0, sigma(0) = 0.5 and the sign rides on the x of
    // x/(1 + e^-t). At +inf the sigmoid is 1, at -inf the limit is a negative zero
    // rather than -inf*0, which is the one NaN this formula can produce.
    expect_bits(ulpgrad::gelu_tanh(0.0f), kPosZero);
    expect_bits(ulpgrad::gelu_tanh(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::gelu_tanh(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::gelu_tanh(from_bits(kNegInf)), kNegZero);
}

TEST(Gelu, LargestFiniteArgumentSaturatesOnBothSides) {
    // |x| = FLT_MAX overflows both x*x and A*x, so t is +-inf before any guard the
    // function could check; the positive side is x and the negative side is a
    // negative zero, and neither is allowed to surface as a NaN.
    expect_bits(ulpgrad::gelu_tanh(from_bits(kLargestFinite)), kLargestFinite);
    expect_bits(ulpgrad::gelu_tanh(from_bits(kLargestFinite | 0x80000000u)), kNegZero);
}

TEST(Gelu, SubnormalArgumentsAreHalvedAndKeepTheirSign) {
    // t is a subnormal times a constant here, sigma(t) is 0.5 to the last bit, and
    // x/2 of the smallest subnormal is exactly the tie at 2^-150: it rounds to zero
    // to even, with the sign of the argument.
    expect_bits(ulpgrad::gelu_tanh(from_bits(kMinSubnormal)), kPosZero);
    expect_bits(ulpgrad::gelu_tanh(from_bits(kMinSubnormal | 0x80000000u)), kNegZero);
    // One step up the grid the answer is a whole quantum in each direction.
    const float positive = from_bits(0x00000003u);  // 3 * 2^-149, x/2 = 1.5 * 2^-149
    EXPECT_EQ(bits_of(ulpgrad::gelu_tanh(positive)), 0x00000002u);
    EXPECT_EQ(bits_of(ulpgrad::gelu_tanh(-positive)), 0x80000002u);
}

// ----------------------------------------------------------------------------- //
// Erf and erfc
// ----------------------------------------------------------------------------- //

TEST(ErfErfc, ZerosAndInfinitiesFollowTheLimits) {
    // erf is odd and keeps the sign of a zero; erfc sends both zeros to 1, +inf to
    // +0 and -inf to exactly 2.
    expect_bits(ulpgrad::erf(0.0f), kPosZero);
    expect_bits(ulpgrad::erf(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::erf(from_bits(kPosInf)), kOne);
    expect_bits(ulpgrad::erf(from_bits(kNegInf)), 0xBF800000u);
    expect_bits(ulpgrad::erfc(0.0f), kOne);
    expect_bits(ulpgrad::erfc(from_bits(kNegZero)), kOne);
    expect_bits(ulpgrad::erfc(from_bits(kPosInf)), kPosZero);      // +0, never -0
    expect_bits(ulpgrad::erfc(from_bits(kNegInf)), 0x40000000u);   // 2
}

TEST(Erf, SaturationThresholdIsExactOnBothSides) {
    // 0x407AD445 is the smallest float32 whose correctly rounded erf is 1.0 -- the
    // point where erfc(x) <= 2^-25, half the ULP of 1. One pattern below it the
    // answer is still one ULP short of 1, which is what "exact on both sides" means.
    expect_bits(ulpgrad::erf(from_bits(0x407AD445u)), kOne);
    expect_bits(ulpgrad::erf(from_bits(0x407AD444u)), 0x3F7FFFFFu);
    expect_bits(ulpgrad::erf(from_bits(0x407AD446u)), kOne);
    expect_bits(ulpgrad::erf(from_bits(0x407AD445u | 0x80000000u)), 0xBF800000u);
    expect_bits(ulpgrad::erf(from_bits(0x407AD444u | 0x80000000u)), 0xBF7FFFFFu);
    expect_bits(ulpgrad::erf(from_bits(kLargestFinite)), kOne);
    expect_bits(ulpgrad::erf(from_bits(kLargestFinite | 0x80000000u)), 0xBF800000u);
}

TEST(Erfc, ZeroThresholdAndSubnormalOnsetAreExactOnBothSides) {
    // 0x4120DDFC is the smallest float32 whose correctly rounded erfc is +0: the
    // value falls under half the smallest subnormal there. The pattern below it is
    // one quantum of the subnormal grid, and that is the whole tail.
    expect_bits(ulpgrad::erfc(from_bits(0x4120DDFCu)), kPosZero);
    expect_bits(ulpgrad::erfc(from_bits(0x4120DDFBu)), kMinSubnormal);
    expect_bits(ulpgrad::erfc(from_bits(0x4120DDFDu)), kPosZero);
    expect_bits(ulpgrad::erfc(from_bits(kLargestFinite)), kPosZero);

    // 0x41131CE0 is the first argument whose erfc is subnormal, so the argument one
    // ULP below it still has a normal result: the boundary the RTNE scaling meets.
    const float first_subnormal = ulpgrad::erfc(from_bits(0x41131CE0u));
    EXPECT_GT(first_subnormal, 0.0f);
    EXPECT_LT(bits_of(first_subnormal), kMinNormal);
    EXPECT_GE(bits_of(ulpgrad::erfc(from_bits(0x41131CDFu))), kMinNormal);
}

TEST(Erf, SubnormalArgumentsFollowTheLinearTerm) {
    // For |x| below 2^-24, erf(x) = x*2/sqrt(pi) to the last bit, and 2/sqrt(pi) is
    // 1.128, so the smallest subnormal maps to one ULP and 3 ULPs map to three.
    // This is the host contract; the golden reference and the device parity cover
    // the same points under the flags the suites run with. Under -ftz=true every
    // fp32 operation, product or fma, flushes a subnormal argument and the answer
    // is zero -- the same as for sigmoid, silu and tanh.
    expect_bits(ulpgrad::erf(from_bits(kMinSubnormal)), kMinSubnormal);
    expect_bits(ulpgrad::erf(from_bits(kMinSubnormal | 0x80000000u)),
                kMinSubnormal | 0x80000000u);
    expect_bits(ulpgrad::erf(from_bits(0x00000003u)), 0x00000003u);
    expect_bits(ulpgrad::erf(from_bits(0x00000003u | 0x80000000u)),
                0x00000003u | 0x80000000u);
    // erfc of a subnormal is 1.0 exactly: the argument's contribution is 1e-45.
    expect_bits(ulpgrad::erfc(from_bits(kMinSubnormal)), kOne);
    expect_bits(ulpgrad::erfc(from_bits(kMinSubnormal | 0x80000000u)), kOne);
}

// ----------------------------------------------------------------------------- //
// Sin, cos, sincos
// ----------------------------------------------------------------------------- //

TEST(Trig, ZerosAndInfinitiesFollowTheLimits) {
    // sin is odd and keeps the sign of a zero; cos maps both zeros to exactly 1.
    expect_bits(ulpgrad::sin(0.0f), kPosZero);
    expect_bits(ulpgrad::sin(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::cos(0.0f), kOne);
    expect_bits(ulpgrad::cos(from_bits(kNegZero)), kOne);
    // An infinite argument has no sine: the canonical quiet NaN, written into the
    // bits so the answer does not depend on the target's invalid-operation NaN.
    expect_bits(ulpgrad::sin(from_bits(kPosInf)), kQuietNan);
    expect_bits(ulpgrad::sin(from_bits(kNegInf)), kQuietNan);
    expect_bits(ulpgrad::cos(from_bits(kPosInf)), kQuietNan);
    expect_bits(ulpgrad::cos(from_bits(kNegInf)), kQuietNan);
    float sine = 0.0f;
    float cosine = 0.0f;
    ulpgrad::sincos(from_bits(kPosInf), &sine, &cosine);
    expect_bits(sine, kQuietNan);
    expect_bits(cosine, kQuietNan);
}

TEST(Trig, SubnormalArgumentsComeBackUnchangedInTheSine) {
    // |x| < 2^-13 is the guard: sin(x) rounds to x itself (x^3/6 is below half an
    // ULP) and cos(x) to 1. The guard also keeps every subnormal argument out of
    // the reduction, so -ftz=true cannot change what comes back.
    expect_bits(ulpgrad::sin(from_bits(kMinSubnormal)), kMinSubnormal);
    expect_bits(ulpgrad::sin(from_bits(kMinSubnormal | 0x80000000u)),
                kMinSubnormal | 0x80000000u);
    expect_bits(ulpgrad::sin(from_bits(0x00000003u)), 0x00000003u);
    expect_bits(ulpgrad::cos(from_bits(kMinSubnormal)), kOne);
    expect_bits(ulpgrad::cos(from_bits(0x807FFFFFu)), kOne);
}

TEST(Trig, TheSmallArgumentGuardEndsAtTwoToTheMinusThirteen) {
    // The last pattern below the guard and the first one above it: both must
    // round to the argument itself in the sine, because x^3/6 is still below
    // half an ULP there; the cosine is 1 on both sides.
    const std::uint32_t last_below = 0x38FFFFFFu;
    const std::uint32_t first_above = 0x39000000u;
    expect_bits(ulpgrad::sin(from_bits(last_below)), last_below);
    expect_bits(ulpgrad::sin(from_bits(first_above)), first_above);
    expect_bits(ulpgrad::cos(from_bits(last_below)), kOne);
    expect_bits(ulpgrad::cos(from_bits(first_above)), kOne);

    // One ULP further up the correction is still invisible in the rounded answer.
    const std::uint32_t next = 0x39000001u;
    EXPECT_EQ(bits_of(ulpgrad::sin(from_bits(next))), next);
}

TEST(Trig, TheLargestFiniteArgumentIsFinite) {
    // Both reduction stages must survive the top of the range: an exponent
    // arithmetic that overflows, or a q that stops being an integer, shows up
    // here as a NaN or an infinity instead of a sine.
    for (const std::uint32_t bits : {kLargestFinite, kLargestFinite | 0x80000000u}) {
        const float sine = ulpgrad::sin(from_bits(bits));
        const float cosine = ulpgrad::cos(from_bits(bits));
        EXPECT_TRUE(std::isfinite(sine)) << "0x" << std::hex << bits;
        EXPECT_TRUE(std::isfinite(cosine)) << "0x" << std::hex << bits;
        EXPECT_LE(std::fabs(sine), 1.0f);
        EXPECT_LE(std::fabs(cosine), 1.0f);
    }
}

// ----------------------------------------------------------------------------- //
// atan2, asin, acos
// ----------------------------------------------------------------------------- //

TEST(Atan2, ZerosAndInfinitiesFollowTheLimits) {
    // The signed zeros are part of the answer, not a rounding of it.
    expect_bits(ulpgrad::atan2(0.0f, 0.0f), kPosZero);
    expect_bits(ulpgrad::atan2(from_bits(kNegZero), 0.0f), kNegZero);
    expect_bits(ulpgrad::atan2(0.0f, from_bits(kNegZero)), 0x40490FDBu);   // +pi
    expect_bits(ulpgrad::atan2(from_bits(kNegZero), from_bits(kNegZero)), 0xC0490FDBu);  // -pi
    expect_bits(ulpgrad::atan2(0.0f, -2.0f), 0x40490FDBu);
    expect_bits(ulpgrad::atan2(from_bits(kNegZero), -2.0f), 0xC0490FDBu);
    expect_bits(ulpgrad::atan2(1.0f, 0.0f), 0x3FC90FDBu);
    expect_bits(ulpgrad::atan2(-1.0f, from_bits(kNegZero)), 0xBFC90FDBu);
    // The infinities: pi/4 and 3pi/4 on the diagonal, pi/2 and 0/pi on the axes.
    expect_bits(ulpgrad::atan2(from_bits(kPosInf), from_bits(kPosInf)), 0x3F490FDBu);
    expect_bits(ulpgrad::atan2(from_bits(kPosInf), from_bits(kNegInf)), 0x4016CBE4u);
    expect_bits(ulpgrad::atan2(from_bits(kNegInf), from_bits(kNegInf)), 0xC016CBE4u);
    expect_bits(ulpgrad::atan2(from_bits(kNegInf), from_bits(kPosInf)), 0xBF490FDBu);
    expect_bits(ulpgrad::atan2(from_bits(kPosInf), 2.0f), 0x3FC90FDBu);
    expect_bits(ulpgrad::atan2(2.0f, from_bits(kPosInf)), kPosZero);
}

TEST(InverseTrig, OutsideTheDomainIsTheCanonicalNan) {
    // A result that does not exist is written into the bits, not left to the
    // target's invalid-operation pattern.
    for (const std::uint32_t bits : {0x3F800001u, 0xBF800001u, kPosInf, kNegInf,
                                     kLargestFinite, kLargestFinite | 0x80000000u}) {
        expect_bits(ulpgrad::asin(from_bits(bits)), kQuietNan);
        expect_bits(ulpgrad::acos(from_bits(bits)), kQuietNan);
    }
}

TEST(InverseTrig, SubnormalArgumentsAreNotFlushed) {
    // Below 2^-13 asin is the argument itself and acos is pi/2; the guard works
    // on the bits, so neither value goes through an fp32 operation that
    // -ftz=true could flush.
    expect_bits(ulpgrad::asin(from_bits(kMinSubnormal)), kMinSubnormal);
    expect_bits(ulpgrad::asin(from_bits(kMinSubnormal | 0x80000000u)),
                kMinSubnormal | 0x80000000u);
    expect_bits(ulpgrad::acos(from_bits(kMinSubnormal)), 0x3FC90FDBu);
    expect_bits(ulpgrad::acos(from_bits(kMinSubnormal | 0x80000000u)), 0x3FC90FDBu);
    expect_bits(ulpgrad::atan2(from_bits(kMinSubnormal), 1.0f), kMinSubnormal);
    expect_bits(ulpgrad::atan2(from_bits(kMinSubnormal | 0x80000000u), 1.0f),
                kMinSubnormal | 0x80000000u);
    expect_bits(ulpgrad::atan2(1.0f, from_bits(kMinSubnormal)), 0x3FC90FDBu);
    expect_bits(ulpgrad::atan2(1.0f, from_bits(kMinSubnormal | 0x80000000u)), 0x3FC90FDBu);
}

// ----------------------------------------------------------------------------- //
// hypot
// ----------------------------------------------------------------------------- //

TEST(Hypot, ZerosAndInfinitiesFollowTheLimits) {
    // The result is never negative, and both zeros of both arguments land on +0.
    expect_bits(ulpgrad::hypot(0.0f, 0.0f), kPosZero);
    expect_bits(ulpgrad::hypot(from_bits(kNegZero), from_bits(kNegZero)), kPosZero);
    expect_bits(ulpgrad::hypot(0.0f, from_bits(kNegZero)), kPosZero);
    // One infinite argument saturates, and it wins over a NaN: IEEE 754-2019 9.2.
    expect_bits(ulpgrad::hypot(from_bits(kPosInf), from_bits(kNegInf)), kPosInf);
    expect_bits(ulpgrad::hypot(from_bits(kNegInf), from_bits(kNegInf)), kPosInf);
    expect_bits(ulpgrad::hypot(from_bits(kPosInf), from_bits(kQuietNan)), kPosInf);
    expect_bits(ulpgrad::hypot(from_bits(kQuietNan), from_bits(kNegInf)), kPosInf);
    // And a NaN against a real argument keeps the payload it carries.
    expect_bits(ulpgrad::hypot(from_bits(kQuietNan), 1.0f), kQuietNan);
    expect_bits(ulpgrad::hypot(1.0f, from_bits(kQuietNan)), kQuietNan);
}

TEST(Hypot, TheLargestFiniteArgumentsOverflowOnlyWhereTheReferenceDoes) {
    // x*x overflows for both of these, but the answer does not: FLT_MAX/sqrt(2)
    // squared is still inside the range, and FLT_MAX squared is not.
    expect_bits(ulpgrad::hypot(from_bits(kLargestFinite), 0.0f), kLargestFinite);
    expect_bits(ulpgrad::hypot(from_bits(kLargestFinite), from_bits(kLargestFinite)), kPosInf);
    expect_bits(ulpgrad::hypot(from_bits(kLargestFinite), from_bits(kMinSubnormal)),
                kLargestFinite);
    // 2^126 on both sides is 2^126*sqrt(2), which is still finite.
    expect_bits(ulpgrad::hypot(from_bits(0x7E52A60Au), from_bits(0x7E52A60Au)), 0x7E94F378u);
}

// ----------------------------------------------------------------------------- //
// pow: IEEE 754-2019 9.2.1
// ----------------------------------------------------------------------------- //

TEST(Pow, ZeroExponentOneBaseAndNegativeOneInfinityRulesBeatNaN) {
    const std::uint32_t naive[] = {
        0x00000000u, 0x80000000u, kPosInf, kNegInf, kOne, 0xBF800000u,
        kMinSubnormal, kMinSubnormal | 0x80000000u, kLargestFinite,
    };
    for (const std::uint32_t x : naive) {
        expect_bits(ulpgrad::pow(from_bits(x), 0.0f), kOne);
        expect_bits(ulpgrad::pow(from_bits(x), from_bits(kNegZero)), kOne);
    }
    for (const std::uint32_t y : naive) {
        expect_bits(ulpgrad::pow(1.0f, from_bits(y)), kOne);
    }
    expect_bits(ulpgrad::pow(-1.0f, from_bits(kPosInf)), kOne);
    expect_bits(ulpgrad::pow(-1.0f, from_bits(kNegInf)), kOne);

    const std::uint32_t payloads[] = {0x7FC00000u, 0x7FC00001u, 0x7F800001u,
                                      0xFFC00000u, 0xFFA12345u};
    for (const std::uint32_t nan : payloads) {
        expect_bits(ulpgrad::pow(from_bits(nan), 0.0f), kOne);
        expect_bits(ulpgrad::pow(from_bits(nan), from_bits(kNegZero)), kOne);
        expect_bits(ulpgrad::pow(1.0f, from_bits(nan)), kOne);
        expect_bits(ulpgrad::pow(from_bits(nan), from_bits(nan)), nan);
        expect_bits(ulpgrad::pow(from_bits(nan), 2.0f), nan);
        expect_bits(ulpgrad::pow(from_bits(nan), -2.0f), nan);
        expect_bits(ulpgrad::pow(from_bits(nan), from_bits(kPosInf)), nan);
        expect_bits(ulpgrad::pow(2.0f, from_bits(nan)), nan);
        expect_bits(ulpgrad::pow(-2.0f, from_bits(nan)), nan);
        expect_bits(ulpgrad::pow(from_bits(0xBF800000u), from_bits(nan)), nan);
    }
    expect_bits(ulpgrad::pow(from_bits(0x7FC00001u), from_bits(0xFFC00002u)), 0x7FC00001u);
}

TEST(Pow, ZeroBaseMatrix) {
    const float odd_positive[] = {1.0f, 3.0f, 5.0f, 8388607.0f, 16777215.0f};
    const float even_or_fractional[] = {
        2.0f, 4.0f, 0.5f, 1.5f, 2.5f, 8388608.0f, 16777216.0f, 1.0e30f,
    };
    for (const float y : odd_positive) {
        expect_bits(ulpgrad::pow(0.0f, y), kPosZero);
        expect_bits(ulpgrad::pow(from_bits(kNegZero), y), kNegZero);
        expect_bits(ulpgrad::pow(from_bits(kNegZero), -y), kNegInf);
    }
    for (const float y : even_or_fractional) {
        expect_bits(ulpgrad::pow(0.0f, y), kPosZero);
        expect_bits(ulpgrad::pow(from_bits(kNegZero), y), kPosZero);
        expect_bits(ulpgrad::pow(from_bits(kNegZero), -y), kPosInf);
    }
    expect_bits(ulpgrad::pow(from_bits(kMinSubnormal), from_bits(kMinSubnormal)), kOne);
    expect_bits(ulpgrad::pow(from_bits(kMinSubnormal | 0x80000000u),
                             from_bits(kMinSubnormal)), kQuietNan);
    // Infinite exponent on a zero base follows |x| < 1 with no sign.
    expect_bits(ulpgrad::pow(0.0f, from_bits(kPosInf)), kPosZero);
    expect_bits(ulpgrad::pow(0.0f, from_bits(kNegInf)), kPosInf);
    expect_bits(ulpgrad::pow(from_bits(kNegZero), from_bits(kPosInf)), kPosZero);
    expect_bits(ulpgrad::pow(from_bits(kNegZero), from_bits(kNegInf)), kPosInf);
}

TEST(Pow, InfinityBaseAndExponentMatrix) {
    const float odd_positive[] = {1.0f, 3.0f, 5.0f, 8388607.0f, 16777215.0f};
    const float even_or_fractional[] = {2.0f, 4.0f, 0.5f, 1.5f, 2.5f,
                                        8388608.0f, 16777216.0f, 1.0e30f};
    for (const float y : odd_positive) {
        expect_bits(ulpgrad::pow(from_bits(kPosInf), y), kPosInf);
        expect_bits(ulpgrad::pow(from_bits(kNegInf), y), kNegInf);
        expect_bits(ulpgrad::pow(from_bits(kPosInf), -y), kPosZero);
        expect_bits(ulpgrad::pow(from_bits(kNegInf), -y), kNegZero);
    }
    for (const float y : even_or_fractional) {
        expect_bits(ulpgrad::pow(from_bits(kPosInf), y), kPosInf);
        expect_bits(ulpgrad::pow(from_bits(kNegInf), y), kPosInf);
        expect_bits(ulpgrad::pow(from_bits(kPosInf), -y), kPosZero);
        expect_bits(ulpgrad::pow(from_bits(kNegInf), -y), kPosZero);
    }
    expect_bits(ulpgrad::pow(from_bits(kPosInf), from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::pow(from_bits(kPosInf), from_bits(kNegInf)), kPosZero);
    expect_bits(ulpgrad::pow(from_bits(kNegInf), from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::pow(from_bits(kNegInf), from_bits(kNegInf)), kPosZero);

    // Finite |x| != 1 with an infinite exponent: |x| < 1 and |x| > 1 disagree.
    const std::uint32_t less_than_one[] = {0x3F000000u, 0x3F400000u, kMinSubnormal};
    const std::uint32_t greater_than_one[] = {0x40000000u, kLargestFinite};
    for (const std::uint32_t magnitude : less_than_one) {
        for (const std::uint32_t sign : {0x00000000u, 0x80000000u}) {
            const float x = from_bits(magnitude | sign);
            expect_bits(ulpgrad::pow(x, from_bits(kPosInf)), kPosZero);
            expect_bits(ulpgrad::pow(x, from_bits(kNegInf)), kPosInf);
        }
    }
    for (const std::uint32_t magnitude : greater_than_one) {
        for (const std::uint32_t sign : {0x00000000u, 0x80000000u}) {
            const float x = from_bits(magnitude | sign);
            expect_bits(ulpgrad::pow(x, from_bits(kPosInf)), kPosInf);
            expect_bits(ulpgrad::pow(x, from_bits(kNegInf)), kPosZero);
        }
    }
}

TEST(Pow, NegativeBaseNeedsAnIntegerExponentAndSignFollowsParity) {
    const float non_integers[] = {0.5f, 1.5f, 2.5f, 0.1f, 1.4012985e-45f};
    for (const float magnitude : non_integers) {
        expect_bits(ulpgrad::pow(-2.0f, magnitude), kQuietNan);
        expect_bits(ulpgrad::pow(-2.0f, -magnitude), kQuietNan);
        expect_bits(ulpgrad::pow(-0.5f, magnitude), kQuietNan);
        expect_bits(ulpgrad::pow(-0.5f, -magnitude), kQuietNan);
    }
    const float integers[] = {1.0f, 2.0f, 3.0f, 4.0f, 8388607.0f, 8388608.0f,
                              8388609.0f, 16777215.0f, 16777216.0f, 1.0e30f};
    for (const float magnitude : integers) {
        const std::uint32_t bits = bits_of(magnitude);
        for (const std::uint32_t sign : {0x00000000u, 0x80000000u}) {
            const float exponent = from_bits(bits | sign);
            const bool odd = magnitude < 16777216.0f &&
                             (static_cast<long long>(magnitude) & 1LL) != 0LL;
            const std::uint32_t negative = bits_of(ulpgrad::pow(-2.0f, exponent));
            const std::uint32_t positive = bits_of(ulpgrad::pow(2.0f, exponent));
            EXPECT_EQ(negative & 0x7FFFFFFFu, positive & 0x7FFFFFFFu);
            EXPECT_EQ(negative & 0x80000000u, odd ? 0x80000000u : 0u);
        }
    }
    // -1 raised to a finite integer is +-1, and to a non-integer is NaN.
    expect_bits(ulpgrad::pow(-1.0f, 2.0f), kOne);
    expect_bits(ulpgrad::pow(-1.0f, 3.0f), 0xBF800000u);
    expect_bits(ulpgrad::pow(-1.0f, 16777215.0f), 0xBF800000u);
    expect_bits(ulpgrad::pow(-1.0f, 16777216.0f), kOne);
    expect_bits(ulpgrad::pow(-1.0f, 1.0e30f), kOne);
    expect_bits(ulpgrad::pow(-1.0f, 0.5f), kQuietNan);
}

TEST(Pow, OverflowAndUnderflowKeepTheSignAndExactPowersOfTwo) {
    expect_bits(ulpgrad::pow(2.0f, 127.0f), 0x7F000000u);
    expect_bits(ulpgrad::pow(2.0f, 128.0f), kPosInf);
    expect_bits(ulpgrad::pow(2.0f, -126.0f), kMinNormal);
    expect_bits(ulpgrad::pow(2.0f, -149.0f), kMinSubnormal);
    expect_bits(ulpgrad::pow(2.0f, -151.0f), kPosZero);
    EXPECT_LE(ulpgrad::detail::ulp_distance(ulpgrad::pow(2.0f, -150.0f), 0.0f),
              static_cast<unsigned>(ulpgrad::pow_max_ulp));
    expect_bits(ulpgrad::pow(from_bits(kLargestFinite), 1.0f), kLargestFinite);
    expect_bits(ulpgrad::pow(from_bits(kLargestFinite), 2.0f), kPosInf);
    expect_bits(ulpgrad::pow(from_bits(kLargestFinite | 0x80000000u), 3.0f), kNegInf);
    expect_bits(ulpgrad::pow(from_bits(kLargestFinite | 0x80000000u), 2.0f), kPosInf);
    expect_bits(ulpgrad::pow(from_bits(kLargestFinite), -2.0f), kPosZero);
    expect_bits(ulpgrad::pow(from_bits(kMinSubnormal), -1.0f), kPosInf);
    expect_bits(ulpgrad::pow(from_bits(kMinSubnormal | 0x80000000u), -3.0f), kNegInf);
    expect_bits(ulpgrad::pow(from_bits(kMinSubnormal | 0x80000000u), -2.0f), kPosInf);
    expect_bits(ulpgrad::pow(from_bits(kMinSubnormal), 2.0f), kPosZero);
    expect_bits(ulpgrad::pow(from_bits(kMinSubnormal | 0x80000000u), 3.0f), kNegZero);
}

// ----------------------------------------------------------------------------- //
// sqrt
// ----------------------------------------------------------------------------- //

TEST(Sqrt, ZerosNegativeArgumentsAndInfinity) {
    expect_bits(ulpgrad::sqrt(0.0f), kPosZero);
    expect_bits(ulpgrad::sqrt(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::sqrt(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::sqrt(from_bits(kNegInf)), kQuietNan);
    for (const std::uint32_t bits : {0xBF800000u, 0xC0800000u, 0xFF7FFFFFu,
                                     kMinSubnormal | 0x80000000u}) {
        expect_bits(ulpgrad::sqrt(from_bits(bits)), kQuietNan);
    }
}

TEST(Sqrt, ExactSquaresAndSubnormalArguments) {
    expect_bits(ulpgrad::sqrt(1.0f), kOne);
    expect_bits(ulpgrad::sqrt(4.0f), 0x40000000u);
    expect_bits(ulpgrad::sqrt(0.25f), 0x3F000000u);
    expect_bits(ulpgrad::sqrt(1024.0f), 0x42000000u);
    // 2^-126 has square root 2^-63 exactly; a subnormal argument is renormalised
    // on the bits before the hardware root sees it.
    expect_bits(ulpgrad::sqrt(from_bits(kMinNormal)), 0x20000000u);
    for (const std::uint32_t bits : {kMinSubnormal, 0x00000002u, 0x00000003u, 0x00400000u,
                                     0x007FFFFFu, kLargestFinite}) {
        const float x = from_bits(bits);
        const float expected = static_cast<float>(std::sqrt(static_cast<double>(x)));
        EXPECT_EQ(bits_of(ulpgrad::sqrt(x)), bits_of(expected))
            << "input 0x" << std::hex << bits;
    }
}

// ----------------------------------------------------------------------------- //
// log10
// ----------------------------------------------------------------------------- //

TEST(Log10, ZerosOneDomainAndPowersOfTen) {
    expect_bits(ulpgrad::log10(0.0f), kNegInf);
    expect_bits(ulpgrad::log10(from_bits(kNegZero)), kNegInf);
    expect_bits(ulpgrad::log10(1.0f), kPosZero);
    expect_bits(ulpgrad::log10(-1.0f), kQuietNan);
    expect_bits(ulpgrad::log10(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::log10(from_bits(kNegInf)), kQuietNan);
    expect_bits(ulpgrad::log10(10.0f), kOne);
    expect_bits(ulpgrad::log10(100.0f), 0x40000000u);
}

TEST(Log10, SubnormalArgumentsStayFiniteAndTight) {
    for (const std::uint32_t bits : {kMinSubnormal, 0x00400000u, 0x007FFFFFu}) {
        const float x = from_bits(bits);
        const float expected = static_cast<float>(std::log10(static_cast<double>(x)));
        EXPECT_LE(ulpgrad::detail::ulp_distance(ulpgrad::log10(x), expected),
                  static_cast<unsigned>(ulpgrad::log10_max_ulp))
            << "input 0x" << std::hex << bits;
    }
}

// ----------------------------------------------------------------------------- //
// atan
// ----------------------------------------------------------------------------- //

TEST(Atan, ZerosInfinitiesSubnormalsAndSaturation) {
    expect_bits(ulpgrad::atan(0.0f), kPosZero);
    expect_bits(ulpgrad::atan(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::atan(from_bits(kPosInf)), 0x3FC90FDBu);
    expect_bits(ulpgrad::atan(from_bits(kNegInf)), 0xBFC90FDBu);
    expect_bits(ulpgrad::atan(1.0f), 0x3F490FDBu);
    expect_bits(ulpgrad::atan(-1.0f), 0xBF490FDBu);
    expect_bits(ulpgrad::atan(from_bits(kMinSubnormal)), kMinSubnormal);
    expect_bits(ulpgrad::atan(from_bits(kMinSubnormal | 0x80000000u)),
                kMinSubnormal | 0x80000000u);
    const std::uint32_t saturation =
        ulpgrad::detail::inverse_trig_coeffs::atan_saturation_bits;
    expect_bits(ulpgrad::atan(from_bits(saturation)), 0x3FC90FDBu);
    expect_bits(ulpgrad::atan(from_bits(saturation | 0x80000000u)), 0xBFC90FDBu);
    expect_bits(ulpgrad::atan(from_bits(kLargestFinite)), 0x3FC90FDBu);
    expect_bits(ulpgrad::atan(from_bits(kLargestFinite | 0x80000000u)), 0xBFC90FDBu);
}

// ----------------------------------------------------------------------------- //
// tan
// ----------------------------------------------------------------------------- //

TEST(Tan, ZerosInfinitiesSubnormalsAndNearPoles) {
    expect_bits(ulpgrad::tan(0.0f), kPosZero);
    expect_bits(ulpgrad::tan(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::tan(from_bits(kPosInf)), kQuietNan);
    expect_bits(ulpgrad::tan(from_bits(kNegInf)), kQuietNan);
    expect_bits(ulpgrad::tan(from_bits(kMinSubnormal)), kMinSubnormal);
    expect_bits(ulpgrad::tan(from_bits(kMinSubnormal | 0x80000000u)),
                kMinSubnormal | 0x80000000u);
    // The float32 nearest to pi/2 sits about 4.4e-8 from the pole; the tangent
    // is large, finite, and must agree with binary64 within the declared bound.
    const float near_pole = from_bits(0x3FC90FDBu);
    const float tangent = ulpgrad::tan(near_pole);
    EXPECT_TRUE(std::isfinite(tangent));
    const float expected = static_cast<float>(std::tan(static_cast<double>(near_pole)));
    EXPECT_LE(ulpgrad::detail::ulp_distance(tangent, expected),
              static_cast<unsigned>(ulpgrad::tan_max_ulp));
    expect_bits(ulpgrad::tan(-near_pole), bits_of(tangent) ^ 0x80000000u);
}

// ----------------------------------------------------------------------------- //
// sinh, cosh
// ----------------------------------------------------------------------------- //

TEST(Sinh, ZerosInfinitiesSubnormalsAndOverflow) {
    expect_bits(ulpgrad::sinh(0.0f), kPosZero);
    expect_bits(ulpgrad::sinh(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::sinh(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::sinh(from_bits(kNegInf)), kNegInf);
    expect_bits(ulpgrad::sinh(from_bits(kMinSubnormal)), kMinSubnormal);
    expect_bits(ulpgrad::sinh(from_bits(kMinSubnormal | 0x80000000u)),
                kMinSubnormal | 0x80000000u);
    expect_bits(ulpgrad::sinh(90.0f), kPosInf);
    expect_bits(ulpgrad::sinh(-90.0f), kNegInf);
    expect_bits(ulpgrad::sinh(from_bits(kLargestFinite)), kPosInf);
    expect_bits(ulpgrad::sinh(from_bits(kLargestFinite | 0x80000000u)), kNegInf);
    const float expected = static_cast<float>(std::sinh(static_cast<double>(3.0f)));
    EXPECT_LE(ulpgrad::detail::ulp_distance(ulpgrad::sinh(3.0f), expected),
              static_cast<unsigned>(ulpgrad::sinh_max_ulp));
}

TEST(Cosh, ZerosInfinitiesSubnormalsAndOverflow) {
    expect_bits(ulpgrad::cosh(0.0f), kOne);
    expect_bits(ulpgrad::cosh(from_bits(kNegZero)), kOne);
    expect_bits(ulpgrad::cosh(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::cosh(from_bits(kNegInf)), kPosInf);
    expect_bits(ulpgrad::cosh(from_bits(kMinSubnormal)), kOne);
    expect_bits(ulpgrad::cosh(from_bits(kMinSubnormal | 0x80000000u)), kOne);
    expect_bits(ulpgrad::cosh(90.0f), kPosInf);
    expect_bits(ulpgrad::cosh(-90.0f), kPosInf);
    expect_bits(ulpgrad::cosh(from_bits(kLargestFinite)), kPosInf);
    expect_bits(ulpgrad::cosh(from_bits(kLargestFinite | 0x80000000u)), kPosInf);
    const float expected = static_cast<float>(std::cosh(static_cast<double>(3.0f)));
    EXPECT_LE(ulpgrad::detail::ulp_distance(ulpgrad::cosh(3.0f), expected),
              static_cast<unsigned>(ulpgrad::cosh_max_ulp));
}

// ----------------------------------------------------------------------------- //
// asinh, acosh, atanh
// ----------------------------------------------------------------------------- //

TEST(Asinh, ZerosInfinitiesSubnormalsAndTail) {
    expect_bits(ulpgrad::asinh(0.0f), kPosZero);
    expect_bits(ulpgrad::asinh(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::asinh(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::asinh(from_bits(kNegInf)), kNegInf);
    expect_bits(ulpgrad::asinh(from_bits(kMinSubnormal)), kMinSubnormal);
    expect_bits(ulpgrad::asinh(from_bits(kMinSubnormal | 0x80000000u)),
                kMinSubnormal | 0x80000000u);
    for (const float x : {2.0f, 100.0f, 1.0e10f, 1.0e30f}) {
        const float expected = static_cast<float>(std::asinh(static_cast<double>(x)));
        EXPECT_LE(ulpgrad::detail::ulp_distance(ulpgrad::asinh(x), expected),
                  static_cast<unsigned>(ulpgrad::asinh_max_ulp))
            << "x = " << x;
    }
}

TEST(Acosh, DomainEdgesAndInfinities) {
    expect_bits(ulpgrad::acosh(1.0f), kPosZero);
    expect_bits(ulpgrad::acosh(0.0f), kQuietNan);
    expect_bits(ulpgrad::acosh(from_bits(kNegZero)), kQuietNan);
    expect_bits(ulpgrad::acosh(-1.0f), kQuietNan);
    expect_bits(ulpgrad::acosh(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::acosh(from_bits(kNegInf)), kQuietNan);
    expect_bits(ulpgrad::acosh(from_bits(0x3F7FFFFFu)), kQuietNan);
    expect_bits(ulpgrad::acosh(from_bits(kMinSubnormal)), kQuietNan);
    expect_bits(ulpgrad::acosh(from_bits(kMinSubnormal | 0x80000000u)), kQuietNan);
    for (const std::uint32_t bits : {0x3F800001u, 0x3FC00000u, 0x40000000u, 0x41200000u,
                                     0x5F000000u, kLargestFinite}) {
        const float x = from_bits(bits);
        const float expected = static_cast<float>(std::acosh(static_cast<double>(x)));
        EXPECT_LE(ulpgrad::detail::ulp_distance(ulpgrad::acosh(x), expected),
                  static_cast<unsigned>(ulpgrad::acosh_max_ulp))
            << "input 0x" << std::hex << bits;
    }
}

TEST(Atanh, DomainEdgesSubnormalsAndNearOne) {
    expect_bits(ulpgrad::atanh(0.0f), kPosZero);
    expect_bits(ulpgrad::atanh(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::atanh(1.0f), kPosInf);
    expect_bits(ulpgrad::atanh(-1.0f), kNegInf);
    expect_bits(ulpgrad::atanh(from_bits(0x3F800001u)), kQuietNan);
    expect_bits(ulpgrad::atanh(from_bits(0xBF800001u)), kQuietNan);
    expect_bits(ulpgrad::atanh(from_bits(kPosInf)), kQuietNan);
    expect_bits(ulpgrad::atanh(from_bits(kNegInf)), kQuietNan);
    expect_bits(ulpgrad::atanh(from_bits(kMinSubnormal)), kMinSubnormal);
    expect_bits(ulpgrad::atanh(from_bits(kMinSubnormal | 0x80000000u)),
                kMinSubnormal | 0x80000000u);
    expect_bits(ulpgrad::atanh(2.0f), kQuietNan);
    expect_bits(ulpgrad::atanh(-2.0f), kQuietNan);
    for (const std::uint32_t bits : {0x39000000u, 0x3F000000u, 0x3F400000u, 0x3F7FFFFFu}) {
        const float x = from_bits(bits);
        const float expected = static_cast<float>(std::atanh(static_cast<double>(x)));
        EXPECT_LE(ulpgrad::detail::ulp_distance(ulpgrad::atanh(x), expected),
                  static_cast<unsigned>(ulpgrad::atanh_max_ulp))
            << "input 0x" << std::hex << bits;
    }
}

// ----------------------------------------------------------------------------- //
// cbrt
// ----------------------------------------------------------------------------- //

TEST(Cbrt, ZerosInfinitiesSubnormalsAndOddness) {
    expect_bits(ulpgrad::cbrt(0.0f), kPosZero);
    expect_bits(ulpgrad::cbrt(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::cbrt(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::cbrt(from_bits(kNegInf)), kNegInf);
    for (const std::pair<float, float>& cube : {std::pair<float, float>{8.0f, 2.0f},
                                                std::pair<float, float>{27.0f, 3.0f},
                                                std::pair<float, float>{-64.0f, -4.0f},
                                                std::pair<float, float>{1000.0f, 10.0f}}) {
        EXPECT_LE(ulpgrad::detail::ulp_distance(ulpgrad::cbrt(cube.first), cube.second),
                  static_cast<unsigned>(ulpgrad::cbrt_max_ulp))
            << "cbrt(" << cube.first << ")";
    }
    for (const std::uint32_t bits : {kMinSubnormal, 0x00000002u, 0x00400000u, 0x007FFFFFu}) {
        const float x = from_bits(bits);
        const float negative = from_bits(bits | 0x80000000u);
        const float expected = static_cast<float>(std::cbrt(static_cast<double>(x)));
        EXPECT_LE(ulpgrad::detail::ulp_distance(ulpgrad::cbrt(x), expected),
                  static_cast<unsigned>(ulpgrad::cbrt_max_ulp))
            << "input 0x" << std::hex << bits;
        expect_bits(ulpgrad::cbrt(negative), bits_of(ulpgrad::cbrt(x)) | 0x80000000u);
        EXPECT_NE(bits_of(ulpgrad::cbrt(x)) & 0x7F800000u, 0u)
            << "a subnormal input has a normal cube root";
    }
}

TEST(Fma, SpecialTableTiesAndSubnormals) {
    expect_bits(ulpgrad::fma(0.0f, from_bits(kPosInf), from_bits(kQuietNan)), kQuietNan);
    expect_bits(ulpgrad::fma(from_bits(0x7FC00001u), 1.0f, 0.0f), 0x7FC00001u);
    expect_bits(ulpgrad::fma(1.0f, from_bits(0x7FC00001u), 0.0f), 0x7FC00001u);
    expect_bits(ulpgrad::fma(1.0f, 0.0f, from_bits(0x7FC00001u)), 0x7FC00001u);
    expect_bits(ulpgrad::fma(from_bits(kPosInf), 1.0f, from_bits(kNegInf)), kQuietNan);
    expect_bits(ulpgrad::fma(0.0f, 1.0f, 0.0f), kPosZero);
    expect_bits(ulpgrad::fma(from_bits(kNegZero), 1.0f, from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fma(1.0f, 1.0f, from_bits(0x33800000u)), kOne);
    expect_bits(ulpgrad::fma(from_bits(0x00800000u), from_bits(0x3F800001u),
                             from_bits(0x80800000u)),
                0x00000001u);
    expect_bits(ulpgrad::fma(from_bits(kMinSubnormal), 0.5f, 0.0f), kPosZero);
    expect_bits(ulpgrad::fma(from_bits(kMinSubnormal), 0.5f, from_bits(kMinSubnormal)),
                0x00000002u);
}

// ----------------------------------------------------------------------------- //
// fmod and remainder
// ----------------------------------------------------------------------------- //

TEST(Fmod, ZerosInfinitiesSubnormalsAndSign) {
    expect_bits(ulpgrad::fmod(0.0f, 2.0f), kPosZero);
    expect_bits(ulpgrad::fmod(from_bits(kNegZero), 2.0f), kNegZero);
    expect_bits(ulpgrad::fmod(1.0f, 0.0f), kQuietNan);
    expect_bits(ulpgrad::fmod(1.0f, from_bits(kNegZero)), kQuietNan);
    expect_bits(ulpgrad::fmod(from_bits(kPosInf), 2.0f), kQuietNan);
    expect_bits(ulpgrad::fmod(from_bits(kNegInf), 2.0f), kQuietNan);
    expect_bits(ulpgrad::fmod(3.0f, from_bits(kPosInf)), 0x40400000u);
    expect_bits(ulpgrad::fmod(from_bits(0xBF800000u), from_bits(kNegInf)), bits_of(-1.0f));
    expect_bits(ulpgrad::fmod(-6.0f, 2.0f), kNegZero);
    expect_bits(ulpgrad::fmod(3.0f, -2.0f), kOne);
    expect_bits(ulpgrad::fmod(-3.0f, 2.0f), bits_of(-1.0f));
    expect_bits(ulpgrad::fmod(1.0f, from_bits(0x00000003u)), 0x00000002u);
    expect_bits(ulpgrad::fmod(from_bits(kMinSubnormal), from_bits(0x00000003u)),
                kMinSubnormal);
}

TEST(Remainder, TiesSignsSubnormalsAndSpecialTable) {
    expect_bits(ulpgrad::remainder(0.0f, 2.0f), kPosZero);
    expect_bits(ulpgrad::remainder(from_bits(kNegZero), 2.0f), kNegZero);
    expect_bits(ulpgrad::remainder(1.0f, 0.0f), kQuietNan);
    expect_bits(ulpgrad::remainder(from_bits(kPosInf), 2.0f), kQuietNan);
    expect_bits(ulpgrad::remainder(3.0f, from_bits(kNegInf)), 0x40400000u);
    expect_bits(ulpgrad::remainder(3.0f, 2.0f), bits_of(-1.0f));
    expect_bits(ulpgrad::remainder(5.0f, 2.0f), kOne);
    expect_bits(ulpgrad::remainder(-5.0f, 2.0f), bits_of(-1.0f));
    expect_bits(ulpgrad::remainder(1.0f, 2.0f), kOne);
    expect_bits(ulpgrad::remainder(-4.0f, 2.0f), kNegZero);
    expect_bits(ulpgrad::remainder(1.0f, from_bits(0x00000003u)), 0x80000001u);
    expect_bits(ulpgrad::remainder(-1.0f, from_bits(0x00000003u)), kMinSubnormal);
    expect_bits(ulpgrad::remainder(from_bits(kMinSubnormal), from_bits(0x00000003u)),
                kMinSubnormal);
}

// ----------------------------------------------------------------------------- //
// abs, copysign and the predicates
// ----------------------------------------------------------------------------- //

TEST(Sign, AbsClearsSignAndKeepsPayloadAndSubnormals) {
    expect_bits(ulpgrad::abs(0.0f), kPosZero);
    expect_bits(ulpgrad::abs(from_bits(kNegZero)), kPosZero);
    expect_bits(ulpgrad::abs(from_bits(kOne | 0x80000000u)), kOne);
    expect_bits(ulpgrad::abs(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::abs(from_bits(kNegInf)), kPosInf);
    expect_bits(ulpgrad::abs(from_bits(kMinSubnormal)), kMinSubnormal);
    expect_bits(ulpgrad::abs(from_bits(kMinSubnormal | 0x80000000u)), kMinSubnormal);
    expect_bits(ulpgrad::abs(from_bits(kQuietNan)), kQuietNan);
    expect_bits(ulpgrad::abs(from_bits(0xFFC00000u)), 0x7FC00000u);
    expect_bits(ulpgrad::abs(from_bits(0xFFA12345u)), 0x7FA12345u);
    expect_bits(ulpgrad::abs(from_bits(0xFF800001u)), 0x7F800001u);
}

TEST(Sign, CopysignTakesMagnitudePayloadAndSign) {
    expect_bits(ulpgrad::copysign(from_bits(kOne), from_bits(kNegZero)), kOne | 0x80000000u);
    expect_bits(ulpgrad::copysign(from_bits(kOne | 0x80000000u), from_bits(kPosZero)), kOne);
    expect_bits(ulpgrad::copysign(from_bits(kNegZero), from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::copysign(from_bits(kPosZero), from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::copysign(from_bits(kNegInf), 1.0f), kPosInf);
    expect_bits(ulpgrad::copysign(from_bits(kPosInf), from_bits(kNegInf)), kNegInf);
    expect_bits(ulpgrad::copysign(from_bits(kMinSubnormal | 0x80000000u), 1.0f),
                kMinSubnormal);
    expect_bits(ulpgrad::copysign(from_bits(0x7FA12345u), from_bits(kNegInf)), 0xFFA12345u);
    expect_bits(ulpgrad::copysign(from_bits(0xFFA12345u), from_bits(kPosInf)), 0x7FA12345u);
    expect_bits(ulpgrad::copysign(from_bits(kOne), from_bits(0x7FC00001u)), kOne);
    expect_bits(ulpgrad::copysign(from_bits(kOne), from_bits(0xFFC00001u)), kOne | 0x80000000u);
}

TEST(Predicates, IsnanIsinfIsfiniteClassifyEverySpecialPattern) {
    for (const std::uint32_t bits : {0x7FC00000u, 0x7FC00001u, 0x7F800001u, 0xFFC00000u,
                                     0xFFA12345u}) {
        const float x = from_bits(bits);
        EXPECT_TRUE(ulpgrad::isnan(x)) << "0x" << std::hex << bits;
        EXPECT_FALSE(ulpgrad::isinf(x)) << "0x" << std::hex << bits;
        EXPECT_FALSE(ulpgrad::isfinite(x)) << "0x" << std::hex << bits;
    }
    for (const std::uint32_t bits : {kPosInf, kNegInf}) {
        const float x = from_bits(bits);
        EXPECT_FALSE(ulpgrad::isnan(x));
        EXPECT_TRUE(ulpgrad::isinf(x));
        EXPECT_FALSE(ulpgrad::isfinite(x));
    }
    for (const std::uint32_t bits : {kPosZero, kNegZero, kMinSubnormal,
                                     kMinSubnormal | 0x80000000u, kMinNormal,
                                     kMinNormal | 0x80000000u, kOne, kOne | 0x80000000u,
                                     kLargestFinite, kLargestFinite | 0x80000000u}) {
        const float x = from_bits(bits);
        EXPECT_FALSE(ulpgrad::isnan(x)) << "0x" << std::hex << bits;
        EXPECT_FALSE(ulpgrad::isinf(x)) << "0x" << std::hex << bits;
        EXPECT_TRUE(ulpgrad::isfinite(x)) << "0x" << std::hex << bits;
    }
}

// ----------------------------------------------------------------------------- //
// complex: componentwise specials
// ----------------------------------------------------------------------------- //

TEST(SpecialCases, ComplexOperatorsKeepComponentwiseSpecialValues) {
    const std::uint32_t payload = 0x7FC00001u;
    const ulpgrad::complex z = ulpgrad::complex{from_bits(payload), from_bits(kOne)};
    const ulpgrad::complex sum = z + ulpgrad::complex{from_bits(kOne), from_bits(kOne)};
    EXPECT_EQ(bits_of(sum.re), payload);
    EXPECT_EQ(bits_of(sum.im), 0x40000000u);
    const ulpgrad::complex negated = -ulpgrad::complex{from_bits(kNegZero), from_bits(kNegZero)};
    EXPECT_EQ(bits_of(negated.re), kPosZero);
    EXPECT_EQ(bits_of(negated.im), kPosZero);
    const ulpgrad::complex conj = ulpgrad::conj(ulpgrad::complex{from_bits(kOne),
                                                                 from_bits(kNegZero)});
    EXPECT_EQ(bits_of(conj.re), kOne);
    EXPECT_EQ(bits_of(conj.im), kPosZero);
    const ulpgrad::complex prod = z * ulpgrad::complex{from_bits(kOne), from_bits(kOne)};
    EXPECT_EQ(bits_of(prod.re), payload);
    EXPECT_EQ(bits_of(prod.im), payload);
    const ulpgrad::complex q = ulpgrad::complex{from_bits(kOne), from_bits(kOne)} /
                               ulpgrad::complex{from_bits(kPosZero), from_bits(kPosZero)};
    EXPECT_EQ(bits_of(q.re), kQuietNan);
    EXPECT_EQ(bits_of(q.im), kQuietNan);
    const ulpgrad::complex z_same{from_bits(payload), from_bits(kOne)};
    const ulpgrad::complex z_zero_first{from_bits(kPosZero), from_bits(kNegZero)};
    const ulpgrad::complex z_zero_other{from_bits(kNegZero), from_bits(kPosZero)};
    EXPECT_FALSE(z == z_same);
    EXPECT_TRUE(z != z_same);
    EXPECT_TRUE(z_zero_first == z_zero_other);
}
