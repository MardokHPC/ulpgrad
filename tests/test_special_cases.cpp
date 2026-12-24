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
static_assert(noexcept(ulpgrad::exp(ulpgrad::complex{0.0f, 0.0f})),
              "complex exp cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::log(ulpgrad::complex{0.0f, 0.0f})),
              "complex log cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::log2(ulpgrad::complex{0.0f, 0.0f})),
              "complex log2 cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::log10(ulpgrad::complex{0.0f, 0.0f})),
              "complex log10 cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::sqrt(ulpgrad::complex{0.0f, 0.0f})),
              "complex sqrt cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::rsqrt(ulpgrad::complex{0.0f, 0.0f})),
              "complex rsqrt cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::pow(ulpgrad::complex{0.0f, 0.0f}, ulpgrad::complex{0.0f, 0.0f})),
              "complex pow cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::sin(ulpgrad::complex{0.0f, 0.0f})),
              "complex sin cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::cos(ulpgrad::complex{0.0f, 0.0f})),
              "complex cos cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::sincos(ulpgrad::complex{0.0f, 0.0f}, nullptr, nullptr)),
              "complex sincos cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::tan(ulpgrad::complex{0.0f, 0.0f})),
              "complex tan cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::asin(ulpgrad::complex{0.0f, 0.0f})),
              "complex asin cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::acos(ulpgrad::complex{0.0f, 0.0f})),
              "complex acos cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::atan(ulpgrad::complex{0.0f, 0.0f})),
              "complex atan cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::sinh(ulpgrad::complex{0.0f, 0.0f})),
              "complex sinh cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::cosh(ulpgrad::complex{0.0f, 0.0f})),
              "complex cosh cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::tanh(ulpgrad::complex{0.0f, 0.0f})),
              "complex tanh cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::asinh(ulpgrad::complex{0.0f, 0.0f})),
              "complex asinh cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::acosh(ulpgrad::complex{0.0f, 0.0f})),
              "complex acosh cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::atanh(ulpgrad::complex{0.0f, 0.0f})),
              "complex atanh cannot fail, so it cannot throw");

float from_bits(std::uint32_t bits) { return ulpgrad::detail::bit_pattern_to_float(bits); }

std::uint32_t bits_of(float value) { return ulpgrad::detail::float_to_bit_pattern(value); }

// Compares bit patterns, not values: -0 and +0 compare equal but are different
// results, and the payload of a NaN is only visible in the pattern.
void expect_bits(float actual, std::uint32_t expected) {
    EXPECT_EQ(bits_of(actual), expected)
        << "got 0x" << std::hex << bits_of(actual) << " (" << actual << "), expected 0x"
        << expected << " (" << from_bits(expected) << ")" << std::dec;
}

void expect_complex_bits(ulpgrad::complex actual, std::uint32_t expected_re,
                         std::uint32_t expected_im, const char* what) {
    SCOPED_TRACE(what);
    expect_bits(actual.re, expected_re);
    expect_bits(actual.im, expected_im);
}

bool is_nan_pattern(std::uint32_t bits) {
    return (bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u;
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

TEST(ComplexFunctionsSpecials, ExponentialLogAndRootsKeepCutsAndInfinity) {
    using ulpgrad::complex;
    const complex exp0 = ulpgrad::exp(complex{0.0f, 0.0f});
    expect_bits(exp0.re, kOne);
    expect_bits(exp0.im, kPosZero);
    const complex exp_m_inf = ulpgrad::exp(complex{from_bits(kNegInf), 0.0f});
    expect_bits(exp_m_inf.re, kPosZero);
    expect_bits(exp_m_inf.im, kPosZero);

    const complex log0 = ulpgrad::log(complex{0.0f, 0.0f});
    expect_bits(log0.re, kNegInf);
    expect_bits(log0.im, kPosZero);
    const complex log_cut_pos = ulpgrad::log(complex{-1.0f, from_bits(kPosZero)});
    expect_bits(log_cut_pos.re, kPosZero);
    expect_bits(log_cut_pos.im, 0x40490FDBu);
    const complex log_cut_neg = ulpgrad::log(complex{-1.0f, from_bits(kNegZero)});
    expect_bits(log_cut_neg.re, kPosZero);
    expect_bits(log_cut_neg.im, 0xC0490FDBu);
    for (const complex one : {complex{1.0f, 0.0f}}) {
        const complex l2 = ulpgrad::log2(one);
        expect_bits(l2.re, kPosZero);
        expect_bits(l2.im, kPosZero);
        const complex l10 = ulpgrad::log10(one);
        expect_bits(l10.re, kPosZero);
        expect_bits(l10.im, kPosZero);
    }

    const complex sqrt_cut_pos = ulpgrad::sqrt(complex{-1.0f, from_bits(kPosZero)});
    expect_bits(sqrt_cut_pos.re, kPosZero);
    expect_bits(sqrt_cut_pos.im, kOne);
    const complex sqrt_cut_neg = ulpgrad::sqrt(complex{-1.0f, from_bits(kNegZero)});
    expect_bits(sqrt_cut_neg.re, kPosZero);
    expect_bits(sqrt_cut_neg.im, 0xBF800000u);
    const complex sqrt_neg_four = ulpgrad::sqrt(complex{-4.0f, 0.0f});
    expect_bits(sqrt_neg_four.re, kPosZero);
    expect_bits(sqrt_neg_four.im, 0x40000000u);

    const complex rsqrt_zero = ulpgrad::rsqrt(complex{0.0f, 0.0f});
    expect_bits(rsqrt_zero.re, kPosInf);
    expect_bits(rsqrt_zero.im, kPosZero);
    const complex rsqrt_one = ulpgrad::rsqrt(complex{1.0f, 0.0f});
    expect_bits(rsqrt_one.re, kOne);
    expect_bits(rsqrt_one.im, kPosZero);
    const complex rsqrt_cut = ulpgrad::rsqrt(complex{-1.0f, 0.0f});
    expect_bits(rsqrt_cut.re, kPosZero);
    expect_bits(rsqrt_cut.im, 0xBF800000u);
}

TEST(ComplexFunctionsSpecials, TrigAndHyperbolicKeepAxesAndOverflow) {
    using ulpgrad::complex;
    const complex sin0 = ulpgrad::sin(complex{0.0f, 0.0f});
    expect_bits(sin0.re, kPosZero);
    expect_bits(sin0.im, kPosZero);
    const complex sin_i = ulpgrad::sin(complex{0.0f, 1.0f});
    expect_bits(sin_i.re, kPosZero);
    expect_bits(sin_i.im, 0x3F966CFEu);
    const complex cos0 = ulpgrad::cos(complex{0.0f, 0.0f});
    expect_bits(cos0.re, kOne);
    expect_bits(cos0.im, kNegZero);
    const complex cos_i = ulpgrad::cos(complex{0.0f, 1.0f});
    expect_bits(cos_i.re, 0x3FC583ABu);
    expect_bits(cos_i.im, kNegZero);

    complex sc_sin{0.0f, 0.0f};
    complex sc_cos{0.0f, 0.0f};
    ulpgrad::sincos(complex{0.0f, 0.0f}, &sc_sin, &sc_cos);
    expect_bits(sc_sin.re, kPosZero);
    expect_bits(sc_sin.im, kPosZero);
    expect_bits(sc_cos.re, kOne);
    expect_bits(sc_cos.im, kNegZero);
    const complex z12{1.0f, 2.0f};
    ulpgrad::sincos(z12, &sc_sin, &sc_cos);
    const complex sin12 = ulpgrad::sin(z12);
    const complex cos12 = ulpgrad::cos(z12);
    expect_bits(sc_sin.re, bits_of(sin12.re));
    expect_bits(sc_sin.im, bits_of(sin12.im));
    expect_bits(sc_cos.re, bits_of(cos12.re));
    expect_bits(sc_cos.im, bits_of(cos12.im));

    const complex tan0 = ulpgrad::tan(complex{0.0f, 0.0f});
    expect_bits(tan0.re, kPosZero);
    expect_bits(tan0.im, kPosZero);
    const complex tan_over = ulpgrad::tan(complex{1.0f, 100.0f});
    expect_bits(tan_over.re, kPosZero);
    expect_bits(tan_over.im, kOne);
    const complex tan_under = ulpgrad::tan(complex{1.0f, -100.0f});
    expect_bits(tan_under.re, kPosZero);
    expect_bits(tan_under.im, 0xBF800000u);

    const complex tanh_neg0 = ulpgrad::tanh(complex{from_bits(kNegZero), 0.0f});
    expect_bits(tanh_neg0.re, kNegZero);
    expect_bits(tanh_neg0.im, kPosZero);
    const complex tanh_sat = ulpgrad::tanh(complex{100.0f, 1.0f});
    expect_bits(tanh_sat.re, kOne);
    expect_bits(tanh_sat.im, kPosZero);

    const complex sinh_over = ulpgrad::sinh(complex{100.0f, 0.0f});
    expect_bits(sinh_over.re, kPosInf);
    expect_bits(sinh_over.im, kPosZero);
    const complex cosh_over = ulpgrad::cosh(complex{100.0f, 0.0f});
    expect_bits(cosh_over.re, kPosInf);
    expect_bits(cosh_over.im, kPosZero);
}

TEST(ComplexFunctionsSpecials, InverseBranchesOnCutsAndInfinity) {
    using ulpgrad::complex;
    const complex asin_pos = ulpgrad::asin(complex{2.0f, 0.0f});
    expect_bits(asin_pos.re, 0x3FC90FDBu);
    expect_bits(asin_pos.im, 0x3FA89214u);
    const complex asin_neg = ulpgrad::asin(complex{2.0f, from_bits(kNegZero)});
    expect_bits(asin_neg.re, 0x3FC90FDBu);
    expect_bits(asin_neg.im, 0xBFA89214u);
    const complex asin_imag = ulpgrad::asin(complex{0.0f, 1.0f});
    expect_bits(asin_imag.re, kPosZero);
    expect_bits(asin_imag.im, 0x3F61A1B3u);
    const complex acos_pos = ulpgrad::acos(complex{2.0f, 0.0f});
    expect_bits(acos_pos.re, kPosZero);
    expect_bits(acos_pos.im, 0xBFA89214u);
    const complex acos_imag = ulpgrad::acos(complex{0.0f, 1.0f});
    expect_bits(acos_imag.re, 0x3FC90FDBu);
    expect_bits(acos_imag.im, 0xBF61A1B3u);

    const complex atan_imag = ulpgrad::atan(complex{0.0f, 2.0f});
    expect_bits(atan_imag.re, 0x3FC90FDBu);
    expect_bits(atan_imag.im, 0x3F0C9F54u);
    const complex atan_neg0 = ulpgrad::atan(complex{from_bits(kNegZero), 0.0f});
    expect_bits(atan_neg0.re, kNegZero);
    expect_bits(atan_neg0.im, kPosZero);

    const complex atanh_pos = ulpgrad::atanh(complex{2.0f, 0.0f});
    expect_bits(atanh_pos.re, 0x3F0C9F54u);
    expect_bits(atanh_pos.im, 0x3FC90FDBu);
    const complex atanh_neg = ulpgrad::atanh(complex{2.0f, from_bits(kNegZero)});
    expect_bits(atanh_neg.re, 0x3F0C9F54u);
    expect_bits(atanh_neg.im, 0xBFC90FDBu);
    const complex atanh_zero = ulpgrad::atanh(complex{0.0f, 0.0f});
    expect_bits(atanh_zero.re, kPosZero);
    expect_bits(atanh_zero.im, kPosZero);

    const complex acosh_neg_pos = ulpgrad::acosh(complex{-2.0f, 0.0f});
    expect_bits(acosh_neg_pos.re, 0x3FA89214u);
    expect_bits(acosh_neg_pos.im, 0x40490FDBu);
    const complex acosh_neg_neg = ulpgrad::acosh(complex{-2.0f, from_bits(kNegZero)});
    expect_bits(acosh_neg_neg.re, 0x3FA89214u);
    expect_bits(acosh_neg_neg.im, 0xC0490FDBu);
    const complex acosh_pos = ulpgrad::acosh(complex{2.0f, 0.0f});
    expect_bits(acosh_pos.re, 0x3FA89214u);
    expect_bits(acosh_pos.im, kPosZero);
}

TEST(ComplexFunctionsSpecials, PowIntegerHalfIntegerAndZeroRules) {
    using ulpgrad::complex;
    const complex zero{0.0f, 0.0f};
    const complex one{1.0f, 0.0f};
    const complex two_three{2.0f, 3.0f};
    const complex p00 = ulpgrad::pow(zero, zero);
    expect_bits(p00.re, kOne);
    expect_bits(p00.im, kPosZero);
    const complex p1 = ulpgrad::pow(one, two_three);
    expect_bits(p1.re, kOne);
    expect_bits(p1.im, kPosZero);
    const complex p_zero_neg = ulpgrad::pow(zero, complex{-1.0f, 0.0f});
    expect_bits(p_zero_neg.re, kPosInf);
    expect_bits(p_zero_neg.im, kPosZero);

    const complex p_m1_2 = ulpgrad::pow(complex{-1.0f, 0.0f}, complex{2.0f, 0.0f});
    expect_bits(p_m1_2.re, kOne);
    expect_bits(p_m1_2.im, kPosZero);
    const complex p_i_2 = ulpgrad::pow(complex{0.0f, 1.0f}, complex{2.0f, 0.0f});
    expect_bits(p_i_2.re, 0xBF800000u);
    expect_bits(p_i_2.im, kPosZero);
    const complex p_i_4 = ulpgrad::pow(complex{0.0f, 1.0f}, complex{4.0f, 0.0f});
    expect_bits(p_i_4.re, kOne);
    expect_bits(p_i_4.im, kPosZero);
    const complex p_1i_2 = ulpgrad::pow(complex{1.0f, 1.0f}, complex{2.0f, 0.0f});
    expect_bits(p_1i_2.re, kPosZero);
    expect_bits(p_1i_2.im, 0x40000000u);

    const complex p_cut = ulpgrad::pow(complex{-4.0f, 0.0f}, complex{0.5f, 0.0f});
    expect_bits(p_cut.re, kPosZero);
    expect_bits(p_cut.im, 0x40000000u);
    const complex p_half_pos = ulpgrad::pow(complex{-1.0f, 0.0f}, complex{0.5f, 0.0f});
    expect_bits(p_half_pos.re, kPosZero);
    expect_bits(p_half_pos.im, kOne);
    const complex p_half_neg =
        ulpgrad::pow(complex{-1.0f, from_bits(kNegZero)}, complex{0.5f, 0.0f});
    expect_bits(p_half_neg.re, kPosZero);
    expect_bits(p_half_neg.im, 0xBF800000u);
    const complex p_quarter = ulpgrad::pow(complex{-1.0f, 0.0f}, complex{0.25f, 0.0f});
    expect_bits(p_quarter.re, 0x3F3504F3u);
    expect_bits(p_quarter.im, 0x3F3504F3u);

    const complex p_eight = ulpgrad::pow(complex{2.0f, 0.0f}, complex{3.0f, 0.0f});
    expect_bits(p_eight.re, 0x41000000u);
    expect_bits(p_eight.im, kPosZero);
}

TEST(ComplexFunctionsSpecials, NaNsPoisonBothComponents) {
    using ulpgrad::complex;
    const std::uint32_t payload = 0x7FC00001u;
    const std::uint32_t payload2 = 0xFFA12345u;
    const complex cases[] = {complex{from_bits(payload), 1.0f},
                             complex{1.0f, from_bits(payload)}};
    for (const complex& z : cases) {
        auto both = [&](complex r, const char* name) {
            EXPECT_EQ(bits_of(r.re), payload) << name << " re";
            EXPECT_EQ(bits_of(r.im), payload) << name << " im";
        };
        both(ulpgrad::exp(z), "exp");
        both(ulpgrad::log(z), "log");
        both(ulpgrad::log2(z), "log2");
        both(ulpgrad::log10(z), "log10");
        both(ulpgrad::sqrt(z), "sqrt");
        both(ulpgrad::rsqrt(z), "rsqrt");
        both(ulpgrad::sin(z), "sin");
        both(ulpgrad::cos(z), "cos");
        both(ulpgrad::tan(z), "tan");
        both(ulpgrad::asin(z), "asin");
        both(ulpgrad::acos(z), "acos");
        both(ulpgrad::atan(z), "atan");
        both(ulpgrad::sinh(z), "sinh");
        both(ulpgrad::cosh(z), "cosh");
        both(ulpgrad::tanh(z), "tanh");
        both(ulpgrad::asinh(z), "asinh");
        both(ulpgrad::acosh(z), "acosh");
        both(ulpgrad::atanh(z), "atanh");
        complex s{0.0f, 0.0f};
        complex c{0.0f, 0.0f};
        ulpgrad::sincos(z, &s, &c);
        both(s, "sincos sin");
        both(c, "sincos cos");
        both(ulpgrad::pow(z, complex{2.0f, 0.0f}), "pow base");
        both(ulpgrad::pow(complex{2.0f, 0.0f}, z), "pow exponent");
    }
    const complex first_nan =
        ulpgrad::pow(complex{2.0f, from_bits(payload)}, complex{from_bits(payload2), 0.0f});
    EXPECT_EQ(bits_of(first_nan.re), payload);
    EXPECT_EQ(bits_of(first_nan.im), payload);
}

TEST(ComplexC11Rows, ExpSinCosTanInfinityTable) {
    using ulpgrad::complex;
    const std::uint32_t S = 0x80000000u;
    const std::uint32_t INF = 0x7F800000u;
    const std::uint32_t Q = 0x7FC00000u;
    const std::uint32_t ONE = 0x3F800000u;
    const float pinf = from_bits(INF);
    const float ninf = from_bits(INF | S);
    const float pz = from_bits(0u);
    const float nz = from_bits(S);

    expect_complex_bits(ulpgrad::exp(complex{pinf, pinf}), INF, Q, "exp(+inf+i inf)");
    expect_complex_bits(ulpgrad::exp(complex{pinf, ninf}), INF, Q, "exp(+inf-i inf)");
    expect_complex_bits(ulpgrad::exp(complex{ninf, pinf}), 0u, 0u, "exp(-inf+i inf)");
    expect_complex_bits(ulpgrad::exp(complex{ninf, ninf}), 0u, S, "exp(-inf-i inf)");
    expect_complex_bits(ulpgrad::exp(complex{1.0f, pinf}), Q, Q, "exp(1+i inf)");
    expect_complex_bits(ulpgrad::exp(complex{pz, pinf}), Q, Q, "exp(0+i inf)");
    expect_complex_bits(ulpgrad::exp(complex{ninf, 2.0f}), S, 0u, "exp(-inf+2i)");
    expect_complex_bits(ulpgrad::exp(complex{ninf, -2.0f}), S, S, "exp(-inf-2i)");
    expect_complex_bits(ulpgrad::exp(complex{pinf, 2.0f}), INF | S, INF, "exp(+inf+2i)");
    expect_complex_bits(ulpgrad::exp(complex{pinf, -2.0f}), INF | S, INF | S,
                        "exp(+inf-2i)");
    expect_complex_bits(ulpgrad::exp(complex{100.0f, 2.0f}), INF | S, INF,
                        "exp(overflow+2i)");
    expect_complex_bits(ulpgrad::exp(complex{pinf, pz}), INF, 0u, "exp(+inf+0)");
    expect_complex_bits(ulpgrad::exp(complex{pinf, nz}), INF, S, "exp(+inf-0)");
    expect_complex_bits(ulpgrad::exp(complex{ninf, pz}), 0u, 0u, "exp(-inf+0)");
    expect_complex_bits(ulpgrad::exp(complex{ninf, nz}), 0u, S, "exp(-inf-0)");

    expect_complex_bits(ulpgrad::sin(complex{pinf, pz}), Q, 0u, "sin(+inf+0)");
    expect_complex_bits(ulpgrad::cos(complex{pinf, pz}), Q, S, "cos(+inf+0)");
    expect_complex_bits(ulpgrad::sin(complex{ninf, pz}), Q, 0u, "sin(-inf+0)");
    expect_complex_bits(ulpgrad::cos(complex{ninf, pz}), Q, 0u, "cos(-inf+0)");
    expect_complex_bits(ulpgrad::sin(complex{pinf, nz}), Q, S, "sin(+inf-0)");
    expect_complex_bits(ulpgrad::cos(complex{pinf, nz}), Q, 0u, "cos(+inf-0)");
    expect_complex_bits(ulpgrad::sin(complex{ninf, nz}), Q, S, "sin(-inf-0)");
    expect_complex_bits(ulpgrad::cos(complex{ninf, nz}), Q, S, "cos(-inf-0)");
    expect_complex_bits(ulpgrad::sin(complex{pinf, 1.0f}), Q, Q, "sin(+inf+1i)");
    expect_complex_bits(ulpgrad::cos(complex{ninf, 1.0f}), Q, Q, "cos(-inf+1i)");
    expect_complex_bits(ulpgrad::sin(complex{pinf, pinf}), Q, INF, "sin(+inf+i inf)");
    expect_complex_bits(ulpgrad::cos(complex{pinf, pinf}), INF, Q, "cos(+inf+i inf)");
    expect_complex_bits(ulpgrad::sin(complex{ninf, ninf}), Q, INF | S, "sin(-inf-i inf)");
    expect_complex_bits(ulpgrad::cos(complex{ninf, ninf}), INF, Q, "cos(-inf-i inf)");
    expect_complex_bits(ulpgrad::sin(complex{pz, pinf}), 0u, INF, "sin(+0+i inf)");
    expect_complex_bits(ulpgrad::cos(complex{pz, pinf}), INF, S, "cos(+0+i inf)");
    expect_complex_bits(ulpgrad::sin(complex{nz, pinf}), S, INF, "sin(-0+i inf)");
    expect_complex_bits(ulpgrad::cos(complex{nz, pinf}), INF, 0u, "cos(-0+i inf)");
    expect_complex_bits(ulpgrad::sin(complex{pz, ninf}), 0u, INF | S, "sin(+0-i inf)");
    expect_complex_bits(ulpgrad::cos(complex{pz, ninf}), INF, 0u, "cos(+0-i inf)");
    expect_complex_bits(ulpgrad::sin(complex{nz, ninf}), S, INF | S, "sin(-0-i inf)");
    expect_complex_bits(ulpgrad::cos(complex{nz, ninf}), INF, S, "cos(-0-i inf)");
    expect_complex_bits(ulpgrad::sin(complex{2.0f, pinf}), INF, INF | S, "sin(2+i inf)");
    expect_complex_bits(ulpgrad::cos(complex{2.0f, pinf}), INF | S, INF | S, "cos(2+i inf)");
    expect_complex_bits(ulpgrad::sin(complex{2.0f, ninf}), INF, INF, "sin(2-i inf)");
    expect_complex_bits(ulpgrad::cos(complex{2.0f, ninf}), INF | S, INF, "cos(2-i inf)");
    complex sc_sin{0.0f, 0.0f};
    complex sc_cos{0.0f, 0.0f};
    ulpgrad::sincos(complex{pinf, pz}, &sc_sin, &sc_cos);
    expect_complex_bits(sc_sin, Q, 0u, "sincos sin(+inf+0)");
    expect_complex_bits(sc_cos, Q, S, "sincos cos(+inf+0)");

    expect_complex_bits(ulpgrad::tan(complex{pinf, pinf}), 0u, ONE, "tan(+inf+i inf)");
    expect_complex_bits(ulpgrad::tan(complex{ninf, pinf}), S, ONE, "tan(-inf+i inf)");
    expect_complex_bits(ulpgrad::tan(complex{pinf, ninf}), 0u, ONE | S, "tan(+inf-i inf)");
    expect_complex_bits(ulpgrad::tan(complex{ninf, ninf}), S, ONE | S, "tan(-inf-i inf)");
    expect_complex_bits(ulpgrad::tan(complex{pinf, pz}), Q, Q, "tan(+inf+0)");
    expect_complex_bits(ulpgrad::tan(complex{ninf, 1.0f}), Q, Q, "tan(-inf+1i)");
    expect_complex_bits(ulpgrad::tan(complex{2.0f, pinf}), S, ONE, "tan(2+i inf)");
    expect_complex_bits(ulpgrad::tan(complex{1.0f, ninf}), 0u, ONE | S, "tan(1-i inf)");
    expect_complex_bits(ulpgrad::tan(complex{pz, pinf}), 0u, ONE, "tan(+0+i inf)");
    expect_complex_bits(ulpgrad::tan(complex{nz, pinf}), S, ONE, "tan(-0+i inf)");
    expect_complex_bits(ulpgrad::tan(complex{1.0f, 100.0f}), 0u, ONE,
                        "tan(1+100i) overflow");
    expect_complex_bits(ulpgrad::tan(complex{1.0f, -100.0f}), 0u, ONE | S,
                        "tan(1-100i) overflow");
    expect_bits(ulpgrad::tan(complex{1.0f, nz}).im, S);
    expect_bits(ulpgrad::tan(complex{nz, 1.0f}).re, S);
    expect_bits(ulpgrad::tan(complex{pz, -1.0f}).re, 0u);
}

TEST(ComplexC11Rows, HyperbolicInfinityTable) {
    using ulpgrad::complex;
    const std::uint32_t S = 0x80000000u;
    const std::uint32_t INF = 0x7F800000u;
    const std::uint32_t Q = 0x7FC00000u;
    const std::uint32_t ONE = 0x3F800000u;
    const float pinf = from_bits(INF);
    const float ninf = from_bits(INF | S);
    const float pz = from_bits(0u);
    const float nz = from_bits(S);

    expect_complex_bits(ulpgrad::sinh(complex{pz, pinf}), 0u, Q, "sinh(+0+i inf)");
    expect_complex_bits(ulpgrad::sinh(complex{nz, ninf}), S, Q, "sinh(-0-i inf)");
    expect_complex_bits(ulpgrad::sinh(complex{pinf, pinf}), INF, Q, "sinh(+inf+i inf)");
    expect_complex_bits(ulpgrad::sinh(complex{ninf, ninf}), INF | S, Q, "sinh(-inf-i inf)");
    expect_complex_bits(ulpgrad::sinh(complex{pinf, pz}), INF, 0u, "sinh(+inf+0)");
    expect_complex_bits(ulpgrad::sinh(complex{pinf, nz}), INF, S, "sinh(+inf-0)");
    expect_complex_bits(ulpgrad::sinh(complex{ninf, pz}), INF | S, 0u, "sinh(-inf+0)");
    expect_complex_bits(ulpgrad::sinh(complex{pinf, 1.0f}), INF, INF, "sinh(+inf+1i)");
    expect_complex_bits(ulpgrad::sinh(complex{pinf, 2.0f}), INF | S, INF, "sinh(+inf+2i)");
    expect_complex_bits(ulpgrad::sinh(complex{ninf, 2.0f}), INF, INF, "sinh(-inf+2i)");
    expect_complex_bits(ulpgrad::sinh(complex{pinf, -2.0f}), INF | S, INF | S,
                        "sinh(+inf-2i)");
    expect_complex_bits(ulpgrad::sinh(complex{1.0f, pinf}), Q, Q, "sinh(1+i inf)");
    expect_complex_bits(ulpgrad::sinh(complex{100.0f, 2.0f}), INF | S, INF,
                        "sinh(100+2i) overflow");
    expect_complex_bits(ulpgrad::sinh(complex{nz, 1.0f}), S, bits_of(ulpgrad::sin(1.0f)),
                        "sinh(-0+i)");
    expect_complex_bits(ulpgrad::sinh(complex{1.0f, nz}), bits_of(ulpgrad::sinh(1.0f)), S,
                        "sinh(1-i0)");

    expect_complex_bits(ulpgrad::cosh(complex{pz, pinf}), Q, 0u, "cosh(+0+i inf)");
    expect_complex_bits(ulpgrad::cosh(complex{nz, pinf}), Q, S, "cosh(-0+i inf)");
    expect_complex_bits(ulpgrad::cosh(complex{pz, ninf}), Q, S, "cosh(+0-i inf)");
    expect_complex_bits(ulpgrad::cosh(complex{nz, ninf}), Q, 0u, "cosh(-0-i inf)");
    expect_complex_bits(ulpgrad::cosh(complex{pinf, pinf}), INF, Q, "cosh(+inf+i inf)");
    expect_complex_bits(ulpgrad::cosh(complex{ninf, ninf}), INF, Q, "cosh(-inf-i inf)");
    expect_complex_bits(ulpgrad::cosh(complex{pinf, pz}), INF, 0u, "cosh(+inf+0)");
    expect_complex_bits(ulpgrad::cosh(complex{pinf, nz}), INF, S, "cosh(+inf-0)");
    expect_complex_bits(ulpgrad::cosh(complex{ninf, pz}), INF, S, "cosh(-inf+0)");
    expect_complex_bits(ulpgrad::cosh(complex{pinf, 1.0f}), INF, INF, "cosh(+inf+1i)");
    expect_complex_bits(ulpgrad::cosh(complex{pinf, 2.0f}), INF | S, INF, "cosh(+inf+2i)");
    expect_complex_bits(ulpgrad::cosh(complex{ninf, 2.0f}), INF | S, INF | S,
                        "cosh(-inf+2i)");
    expect_complex_bits(ulpgrad::cosh(complex{1.0f, pinf}), Q, Q, "cosh(1+i inf)");
    expect_complex_bits(ulpgrad::cosh(complex{100.0f, 2.0f}), INF | S, INF,
                        "cosh(100+2i) overflow");
    expect_complex_bits(ulpgrad::cosh(complex{nz, 4.0f}), bits_of(ulpgrad::cos(4.0f)), 0u,
                        "cosh(-0+4i)");
    expect_complex_bits(ulpgrad::cosh(complex{pz, -4.0f}), bits_of(ulpgrad::cos(4.0f)), 0u,
                        "cosh(+0-4i)");
    expect_complex_bits(ulpgrad::cosh(complex{pz, 4.0f}), bits_of(ulpgrad::cos(4.0f)), S,
                        "cosh(+0+4i)");
    expect_complex_bits(ulpgrad::cosh(complex{nz, -4.0f}), bits_of(ulpgrad::cos(4.0f)), S,
                        "cosh(-0-4i)");
    const float pi = from_bits(0x40490FDBu);
    expect_complex_bits(ulpgrad::cosh(complex{pz, 16.0f}), bits_of(ulpgrad::cos(16.0f)), S,
                        "cosh(+0+16i)");
    expect_complex_bits(ulpgrad::cosh(complex{nz, 16.0f}), bits_of(ulpgrad::cos(16.0f)), 0u,
                        "cosh(-0+16i)");
    expect_complex_bits(ulpgrad::cosh(complex{pz, pi}), bits_of(ulpgrad::cos(pi)), S,
                        "cosh(+0+i pi)");
    expect_complex_bits(ulpgrad::cosh(complex{nz, pi}), bits_of(ulpgrad::cos(pi)), 0u,
                        "cosh(-0+i pi)");
    expect_complex_bits(ulpgrad::cosh(complex{1.0f, nz}), bits_of(ulpgrad::cosh(1.0f)), S,
                        "cosh(1-i0)");
    expect_complex_bits(ulpgrad::cosh(complex{-1.0f, pz}), bits_of(ulpgrad::cosh(1.0f)), S,
                        "cosh(-1+0)");

    expect_complex_bits(ulpgrad::tanh(complex{pinf, pinf}), ONE, 0u, "tanh(+inf+i inf)");
    expect_complex_bits(ulpgrad::tanh(complex{pinf, ninf}), ONE, S, "tanh(+inf-i inf)");
    expect_complex_bits(ulpgrad::tanh(complex{ninf, pinf}), ONE | S, 0u, "tanh(-inf+i inf)");
    expect_complex_bits(ulpgrad::tanh(complex{ninf, ninf}), ONE | S, S, "tanh(-inf-i inf)");
    expect_complex_bits(ulpgrad::tanh(complex{pinf, pz}), ONE, 0u, "tanh(+inf+0)");
    expect_complex_bits(ulpgrad::tanh(complex{pinf, nz}), ONE, S, "tanh(+inf-0)");
    expect_complex_bits(ulpgrad::tanh(complex{ninf, pz}), ONE | S, 0u, "tanh(-inf+0)");
    expect_complex_bits(ulpgrad::tanh(complex{pinf, 1.0f}), ONE, 0u, "tanh(+inf+1i)");
    expect_complex_bits(ulpgrad::tanh(complex{pinf, 2.0f}), ONE, S, "tanh(+inf+2i)");
    expect_complex_bits(ulpgrad::tanh(complex{ninf, 2.0f}), ONE | S, S, "tanh(-inf+2i)");
    expect_complex_bits(ulpgrad::tanh(complex{pz, pinf}), Q, Q, "tanh(+0+i inf)");
    expect_complex_bits(ulpgrad::tanh(complex{-1.0f, ninf}), Q, Q, "tanh(-1-i inf)");
    expect_complex_bits(ulpgrad::tanh(complex{100.0f, 2.0f}), ONE, S,
                        "tanh(100+2i) overflow");
    expect_complex_bits(ulpgrad::tanh(complex{-100.0f, 2.0f}), ONE | S, S,
                        "tanh(-100+2i) overflow");
    expect_complex_bits(ulpgrad::tanh(complex{nz, nz}), S, S, "tanh(-0-i0)");
    expect_bits(ulpgrad::tanh(complex{-0.0f, 1.0f}).re, S);
    expect_bits(ulpgrad::tanh(complex{0.0f, -1.0f}).re, 0u);
}

TEST(ComplexC11Rows, InverseTrigHyperbolicTable) {
    using ulpgrad::complex;
    const std::uint32_t S = 0x80000000u;
    const std::uint32_t INF = 0x7F800000u;
    const std::uint32_t PI = 0x40490FDBu;
    const std::uint32_t PI2 = 0x3FC90FDBu;
    const std::uint32_t PI4 = 0x3F490FDBu;
    const std::uint32_t THREE_PI4 = 0x4016CBE4u;
    const std::uint32_t A2 = 0x3FA89214u;
    const std::uint32_t LOG3_HALF = 0x3F0C9F54u;
    const float pinf = from_bits(INF);
    const float ninf = from_bits(INF | S);
    const float pz = from_bits(0u);
    const float nz = from_bits(S);

    expect_complex_bits(ulpgrad::asin(complex{pz, nz}), 0u, S, "asin(0-0)");
    expect_complex_bits(ulpgrad::asin(complex{2.0f, pz}), PI2, A2, "asin(2+0)");
    expect_complex_bits(ulpgrad::asin(complex{-2.0f, nz}), PI2 | S, A2 | S,
                        "asin(-2-0)");
    expect_complex_bits(ulpgrad::asin(complex{pinf, pz}), PI2, INF, "asin(+inf+0)");
    expect_complex_bits(ulpgrad::asin(complex{ninf, nz}), PI2 | S, INF | S,
                        "asin(-inf-0)");
    expect_complex_bits(ulpgrad::asin(complex{nz, 2.0f}), S,
                        bits_of(ulpgrad::asinh(2.0f)), "asin(-0+2i)");
    expect_complex_bits(ulpgrad::asin(complex{2.0f, pinf}), 0u, INF, "asin(2+i inf)");
    expect_complex_bits(ulpgrad::asin(complex{2.0f, ninf}), 0u, INF | S,
                        "asin(2-i inf)");
    expect_complex_bits(ulpgrad::asin(complex{-2.0f, pinf}), S, INF, "asin(-2+i inf)");
    expect_complex_bits(ulpgrad::asin(complex{nz, ninf}), S, INF | S, "asin(-0-i inf)");
    expect_complex_bits(ulpgrad::asin(complex{pinf, 2.0f}), PI2, INF, "asin(+inf+2i)");
    expect_complex_bits(ulpgrad::asin(complex{ninf, -2.0f}), PI2 | S, INF | S,
                        "asin(-inf-2i)");
    expect_complex_bits(ulpgrad::asin(complex{pinf, pinf}), PI4, INF, "asin(+inf+i inf)");
    expect_complex_bits(ulpgrad::asin(complex{ninf, pinf}), PI4 | S, INF,
                        "asin(-inf+i inf)");
    expect_complex_bits(ulpgrad::asin(complex{pinf, ninf}), PI4, INF | S,
                        "asin(+inf-i inf)");
    expect_complex_bits(ulpgrad::asin(complex{ninf, ninf}), PI4 | S, INF | S,
                        "asin(-inf-i inf)");

    expect_complex_bits(ulpgrad::acos(complex{pinf, pinf}), PI4, INF | S,
                        "acos(+inf+i inf)");
    expect_complex_bits(ulpgrad::acos(complex{ninf, pinf}), THREE_PI4, INF | S,
                        "acos(-inf+i inf)");
    expect_complex_bits(ulpgrad::acos(complex{pinf, ninf}), PI4, INF,
                        "acos(+inf-i inf)");
    expect_complex_bits(ulpgrad::acos(complex{ninf, ninf}), THREE_PI4, INF,
                        "acos(-inf-i inf)");
    expect_complex_bits(ulpgrad::acos(complex{2.0f, pinf}), PI2, INF | S,
                        "acos(2+i inf)");
    expect_complex_bits(ulpgrad::acos(complex{-2.0f, ninf}), PI2, INF,
                        "acos(-2-i inf)");
    expect_complex_bits(ulpgrad::acos(complex{0.5f, pz}),
                        bits_of(ulpgrad::acos(0.5f)), S, "acos(0.5+0)");
    expect_complex_bits(ulpgrad::acos(complex{0.5f, nz}),
                        bits_of(ulpgrad::acos(0.5f)), 0u, "acos(0.5-0)");
    expect_complex_bits(ulpgrad::acos(complex{2.0f, pz}), 0u, A2 | S, "acos(2+0)");
    expect_complex_bits(ulpgrad::acos(complex{2.0f, nz}), 0u, A2, "acos(2-0)");
    expect_complex_bits(ulpgrad::acos(complex{pinf, pz}), 0u, INF | S, "acos(+inf+0)");
    expect_complex_bits(ulpgrad::acos(complex{pinf, nz}), 0u, INF, "acos(+inf-0)");
    expect_complex_bits(ulpgrad::acos(complex{-2.0f, pz}), PI, A2 | S, "acos(-2+0)");
    expect_complex_bits(ulpgrad::acos(complex{-2.0f, nz}), PI, A2, "acos(-2-0)");
    expect_complex_bits(ulpgrad::acos(complex{ninf, pz}), PI, INF | S, "acos(-inf+0)");
    expect_complex_bits(ulpgrad::acos(complex{pz, 1.0f}), PI2,
                        bits_of(ulpgrad::asinh(1.0f)) | S, "acos(0+i)");
    expect_complex_bits(ulpgrad::acos(complex{nz, -2.0f}), PI2,
                        bits_of(ulpgrad::asinh(2.0f)), "acos(-0-2i)");
    expect_complex_bits(ulpgrad::acos(complex{pinf, 2.0f}), 0u, INF | S,
                        "acos(+inf+2i)");
    expect_complex_bits(ulpgrad::acos(complex{pinf, -2.0f}), 0u, INF,
                        "acos(+inf-2i)");
    expect_complex_bits(ulpgrad::acos(complex{ninf, 2.0f}), PI, INF | S,
                        "acos(-inf+2i)");

    expect_complex_bits(ulpgrad::atan(complex{pinf, pz}), PI2, 0u, "atan(+inf+0)");
    expect_complex_bits(ulpgrad::atan(complex{ninf, nz}), PI2 | S, S, "atan(-inf-0)");
    expect_complex_bits(ulpgrad::atan(complex{nz, 2.0f}), PI2 | S, LOG3_HALF,
                        "atan(-0+2i)");
    expect_complex_bits(ulpgrad::atan(complex{pz, 2.0f}), PI2, LOG3_HALF,
                        "atan(+0+2i)");
    expect_complex_bits(ulpgrad::atan(complex{nz, -2.0f}), PI2 | S, LOG3_HALF | S,
                        "atan(-0-2i)");
    expect_complex_bits(ulpgrad::atan(complex{pz, -2.0f}), PI2, LOG3_HALF | S,
                        "atan(+0-2i)");
    expect_complex_bits(ulpgrad::atan(complex{nz, 1.0f}), S, INF, "atan(-0+i)");
    expect_complex_bits(ulpgrad::atan(complex{pz, -1.0f}), 0u, INF | S,
                        "atan(+0-i)");
    expect_complex_bits(ulpgrad::atan(complex{nz, pinf}), PI2 | S, 0u,
                        "atan(-0+i inf)");
    expect_complex_bits(ulpgrad::atan(complex{pz, ninf}), PI2, S, "atan(+0-i inf)");
    expect_complex_bits(ulpgrad::atan(complex{ninf, 1.0f}), PI2 | S, 0u,
                        "atan(-inf+1i)");
    expect_complex_bits(ulpgrad::atan(complex{ninf, -1.0f}), PI2 | S, S,
                        "atan(-inf-1i)");
    expect_complex_bits(ulpgrad::atan(complex{ninf, pinf}), PI2 | S, 0u,
                        "atan(-inf+i inf)");
    expect_complex_bits(ulpgrad::atan(complex{-2.0f, pinf}), PI2 | S, 0u,
                        "atan(-2+i inf)");
    expect_complex_bits(ulpgrad::atan(complex{2.0f, ninf}), PI2, S, "atan(2-i inf)");

    expect_complex_bits(ulpgrad::asinh(complex{ninf, nz}), INF | S, S,
                        "asinh(-inf-0)");
    expect_complex_bits(ulpgrad::asinh(complex{nz, 2.0f}), A2 | S, PI2,
                        "asinh(-0+2i)");
    expect_complex_bits(ulpgrad::asinh(complex{pz, 2.0f}), A2, PI2,
                        "asinh(+0+2i)");
    expect_complex_bits(ulpgrad::asinh(complex{nz, -2.0f}), A2 | S, PI2 | S,
                        "asinh(-0-2i)");
    expect_complex_bits(ulpgrad::asinh(complex{pz, -2.0f}), A2, PI2 | S,
                        "asinh(+0-2i)");
    expect_complex_bits(ulpgrad::asinh(complex{nz, 0.5f}), S,
                        bits_of(ulpgrad::asin(0.5f)), "asinh(-0+0.5i)");
    expect_complex_bits(ulpgrad::asinh(complex{2.0f, pinf}), INF, PI2,
                        "asinh(2+i inf)");
    expect_complex_bits(ulpgrad::asinh(complex{-2.0f, pinf}), INF | S, PI2,
                        "asinh(-2+i inf)");
    expect_complex_bits(ulpgrad::asinh(complex{2.0f, ninf}), INF, PI2 | S,
                        "asinh(2-i inf)");
    expect_complex_bits(ulpgrad::asinh(complex{nz, pinf}), INF | S, PI2,
                        "asinh(-0+i inf)");
    expect_complex_bits(ulpgrad::asinh(complex{pinf, 2.0f}), INF, 0u,
                        "asinh(+inf+2i)");
    expect_complex_bits(ulpgrad::asinh(complex{ninf, -2.0f}), INF | S, S,
                        "asinh(-inf-2i)");
    expect_complex_bits(ulpgrad::asinh(complex{pinf, pinf}), INF, PI4,
                        "asinh(+inf+i inf)");
    expect_complex_bits(ulpgrad::asinh(complex{ninf, pinf}), INF | S, PI4,
                        "asinh(-inf+i inf)");
    expect_complex_bits(ulpgrad::asinh(complex{ninf, ninf}), INF | S, PI4 | S,
                        "asinh(-inf-i inf)");

    expect_complex_bits(ulpgrad::acosh(complex{2.0f, pz}), A2, 0u, "acosh(2+0)");
    expect_complex_bits(ulpgrad::acosh(complex{pinf, nz}), INF, S, "acosh(+inf-0)");
    expect_complex_bits(ulpgrad::acosh(complex{nz, pz}), 0u, PI2, "acosh(-0+0)");
    expect_complex_bits(ulpgrad::acosh(complex{-1.0f, nz}), 0u, PI | S,
                        "acosh(-1-0)");
    expect_complex_bits(ulpgrad::acosh(complex{-2.0f, pz}), A2, PI, "acosh(-2+0)");
    expect_complex_bits(ulpgrad::acosh(complex{-2.0f, nz}), A2, PI | S,
                        "acosh(-2-0)");
    expect_complex_bits(ulpgrad::acosh(complex{ninf, pz}), INF, PI, "acosh(-inf+0)");
    expect_complex_bits(ulpgrad::acosh(complex{pz, 2.0f}),
                        bits_of(ulpgrad::asinh(2.0f)), PI2, "acosh(+0+2i)");
    expect_complex_bits(ulpgrad::acosh(complex{nz, -2.0f}),
                        bits_of(ulpgrad::asinh(2.0f)), PI2 | S, "acosh(-0-2i)");
    expect_complex_bits(ulpgrad::acosh(complex{2.0f, pinf}), INF, PI2,
                        "acosh(2+i inf)");
    expect_complex_bits(ulpgrad::acosh(complex{-1.0f, pinf}), INF, PI2,
                        "acosh(-1+i inf)");
    expect_complex_bits(ulpgrad::acosh(complex{nz, pinf}), INF, PI2,
                        "acosh(-0+i inf)");
    expect_complex_bits(ulpgrad::acosh(complex{pinf, 2.0f}), INF, 0u,
                        "acosh(+inf+2i)");
    expect_complex_bits(ulpgrad::acosh(complex{pinf, -2.0f}), INF, S,
                        "acosh(+inf-2i)");
    expect_complex_bits(ulpgrad::acosh(complex{ninf, 2.0f}), INF, PI,
                        "acosh(-inf+2i)");
    expect_complex_bits(ulpgrad::acosh(complex{ninf, -2.0f}), INF, PI | S,
                        "acosh(-inf-2i)");
    expect_complex_bits(ulpgrad::acosh(complex{pinf, pinf}), INF, PI4,
                        "acosh(+inf+i inf)");
    expect_complex_bits(ulpgrad::acosh(complex{pinf, ninf}), INF, PI4 | S,
                        "acosh(+inf-i inf)");
    expect_complex_bits(ulpgrad::acosh(complex{ninf, pinf}), INF, THREE_PI4,
                        "acosh(-inf+i inf)");
    expect_complex_bits(ulpgrad::acosh(complex{ninf, ninf}), INF, THREE_PI4 | S,
                        "acosh(-inf-i inf)");
}

TEST(ComplexSpecialRows, PowContractTableAndDirectPath) {
    using ulpgrad::complex;
    const std::uint32_t S = 0x80000000u;
    const std::uint32_t INF = 0x7F800000u;
    const std::uint32_t Q = 0x7FC00000u;
    const std::uint32_t ONE = 0x3F800000u;
    const std::uint32_t NAN1 = 0x7FC00001u;
    const std::uint32_t NAN2 = 0xFFC12345u;
    const float pinf = from_bits(INF);
    const float ninf = from_bits(INF | S);
    // P1 precedes NaN and P4.
    expect_complex_bits(ulpgrad::pow(complex{from_bits(NAN1), 1.0f}, complex{0.0f, 0.0f}),
                        ONE, 0u, "pow NaN^0");
    expect_complex_bits(ulpgrad::pow(complex{0.0f, 0.0f}, complex{from_bits(S), from_bits(S)}),
                        ONE, 0u, "pow 0^(-0-i0)");
    // P2 precedes NaN and P7.
    expect_complex_bits(ulpgrad::pow(complex{1.0f, from_bits(S)}, complex{from_bits(NAN1), 1.0f}),
                        ONE, 0u, "pow (1-i0)^NaN");
    expect_complex_bits(ulpgrad::pow(complex{1.0f, 0.0f}, complex{pinf, 0.0f}),
                        ONE, 0u, "pow 1^(+inf)");
    // P3: first NaN in (z.re, z.im, w.re, w.im) order.
    expect_complex_bits(ulpgrad::pow(complex{2.0f, from_bits(NAN1)},
                                     complex{from_bits(NAN2), 0.0f}),
                        NAN1, NAN1, "pow first NaN z.im");
    expect_complex_bits(ulpgrad::pow(complex{2.0f, 0.0f},
                                     complex{1.0f, from_bits(NAN2)}),
                        NAN2, NAN2, "pow NaN w.im");
    // P4 zero base.
    for (const float zr : {0.0f, from_bits(S)}) {
        for (const float zi : {0.0f, from_bits(S)}) {
            expect_complex_bits(ulpgrad::pow(complex{zr, zi}, complex{2.0f, 0.0f}),
                                0u, 0u, "pow zero^positive");
            expect_complex_bits(ulpgrad::pow(complex{zr, zi}, complex{pinf, from_bits(S)}),
                                0u, 0u, "pow zero^(+inf)");
            expect_complex_bits(ulpgrad::pow(complex{zr, zi}, complex{-2.0f, 0.0f}),
                                INF, 0u, "pow zero^negative");
            expect_complex_bits(ulpgrad::pow(complex{zr, zi}, complex{ninf, 0.0f}),
                                INF, 0u, "pow zero^(-inf)");
            expect_complex_bits(ulpgrad::pow(complex{zr, zi}, complex{2.0f, 1.0f}),
                                Q, Q, "pow zero^non-real");
        }
    }
    // P7 extended to +inf base.
    expect_complex_bits(ulpgrad::pow(complex{2.0f, 0.0f}, complex{pinf, 0.0f}), INF, 0u,
                        "pow 2^(+inf)");
    expect_complex_bits(ulpgrad::pow(complex{2.0f, from_bits(S)}, complex{pinf, 0.0f}),
                        INF, S, "pow (2-i0)^(+inf)");
    expect_complex_bits(ulpgrad::pow(complex{2.0f, 0.0f}, complex{ninf, 0.0f}), 0u, S,
                        "pow 2^(-inf)");
    expect_complex_bits(ulpgrad::pow(complex{0.5f, 0.0f}, complex{pinf, 0.0f}), 0u, 0u,
                        "pow 0.5^(+inf)");
    expect_complex_bits(ulpgrad::pow(complex{0.5f, from_bits(S)}, complex{ninf, 0.0f}),
                        INF, 0u, "pow (0.5-i0)^(-inf)");
    expect_complex_bits(ulpgrad::pow(complex{pinf, 0.0f}, complex{pinf, 0.0f}), INF, 0u,
                        "pow (+inf)^(+inf)");
    expect_complex_bits(ulpgrad::pow(complex{pinf, from_bits(S)}, complex{ninf, 0.0f}),
                        0u, 0u, "pow (+inf-i0)^(-inf)");
    // P8 direct with |w| >= 2^119 and a non-real exponent.
    expect_complex_bits(ulpgrad::pow(complex{2.0f, 0.0f},
                                     complex{from_bits(0x7B000000u), 1.0f}),
                        INF, INF, "pow P8 direct large complex exponent");
}

TEST(ComplexSpecialRows, NaNExceptionsPoisonAllComponents) {
    using ulpgrad::complex;
    const std::uint32_t S = 0x80000000u;
    const std::uint32_t INF = 0x7F800000u;
    const std::uint32_t payloads[] = {0x7FC00000u, 0x7FC00001u, 0xFFA12345u};
    const float specials[] = {0.0f, from_bits(S), 1.5f, from_bits(INF), from_bits(INF | S)};
    using Unary = complex (*)(complex);
    struct Entry {
        const char* name;
        Unary fn;
    };
    const Entry functions[] = {
        {"exp", static_cast<Unary>(ulpgrad::exp)},
        {"log", static_cast<Unary>(ulpgrad::log)},
        {"log2", static_cast<Unary>(ulpgrad::log2)},
        {"log10", static_cast<Unary>(ulpgrad::log10)},
        {"sqrt", static_cast<Unary>(ulpgrad::sqrt)},
        {"rsqrt", static_cast<Unary>(ulpgrad::rsqrt)},
        {"sin", static_cast<Unary>(ulpgrad::sin)},
        {"cos", static_cast<Unary>(ulpgrad::cos)},
        {"tan", static_cast<Unary>(ulpgrad::tan)},
        {"asin", static_cast<Unary>(ulpgrad::asin)},
        {"acos", static_cast<Unary>(ulpgrad::acos)},
        {"atan", static_cast<Unary>(ulpgrad::atan)},
        {"sinh", static_cast<Unary>(ulpgrad::sinh)},
        {"cosh", static_cast<Unary>(ulpgrad::cosh)},
        {"tanh", static_cast<Unary>(ulpgrad::tanh)},
        {"asinh", static_cast<Unary>(ulpgrad::asinh)},
        {"acosh", static_cast<Unary>(ulpgrad::acosh)},
        {"atanh", static_cast<Unary>(ulpgrad::atanh)},
    };
    for (const std::uint32_t payload : payloads) {
        const float nan = from_bits(payload);
        for (const Entry& entry : functions) {
            SCOPED_TRACE(std::string(entry.name) + " payload 0x" + std::to_string(payload));
            for (const float other : specials) {
                const complex r1 = entry.fn(complex{nan, other});
                EXPECT_EQ(bits_of(r1.re), payload);
                EXPECT_EQ(bits_of(r1.im), payload);
                const complex r2 = entry.fn(complex{other, nan});
                EXPECT_EQ(bits_of(r2.re), payload);
                EXPECT_EQ(bits_of(r2.im), payload);
            }
            complex s{0.0f, 0.0f};
            complex c{0.0f, 0.0f};
            for (const float other : specials) {
                ulpgrad::sincos(complex{nan, other}, &s, &c);
                EXPECT_EQ(bits_of(s.re), payload);
                EXPECT_EQ(bits_of(s.im), payload);
                EXPECT_EQ(bits_of(c.re), payload);
                EXPECT_EQ(bits_of(c.im), payload);
            }
        }
    }
    const complex p1 = ulpgrad::pow(complex{from_bits(payloads[1]), 2.0f},
                                    complex{2.0f, 1.0f});
    EXPECT_EQ(bits_of(p1.re), payloads[1]);
    EXPECT_EQ(bits_of(p1.im), payloads[1]);
    const complex p2 = ulpgrad::pow(complex{2.0f, 1.0f},
                                    complex{from_bits(payloads[2]), 2.0f});
    EXPECT_EQ(bits_of(p2.re), payloads[2]);
    EXPECT_EQ(bits_of(p2.im), payloads[2]);
}

TEST(ComplexSpecialRows, NoNegativeCanonicalNaNFromNonNaNAndPowP5Canonical) {
    using ulpgrad::complex;
    const std::uint32_t S = 0x80000000u;
    const std::uint32_t INF = 0x7F800000u;
    const float values[] = {0.0f, from_bits(S), 1.0f, -1.0f, 2.0f,
                            from_bits(INF), from_bits(INF | S), 1.0e30f};
    auto check = [](complex r, const char* name) {
        const std::uint32_t re = bits_of(r.re);
        const std::uint32_t im = bits_of(r.im);
        EXPECT_NE(re, 0xFFC00000u) << name << " re";
        EXPECT_NE(im, 0xFFC00000u) << name << " im";
        if (is_nan_pattern(re)) {
            EXPECT_EQ(re, 0x7FC00000u) << name << " re";
        }
        if (is_nan_pattern(im)) {
            EXPECT_EQ(im, 0x7FC00000u) << name << " im";
        }
    };
    for (const float x : values) {
        for (const float y : values) {
            const complex z{x, y};
            check(ulpgrad::exp(z), "exp");
            check(ulpgrad::log(z), "log");
            check(ulpgrad::log2(z), "log2");
            check(ulpgrad::log10(z), "log10");
            check(ulpgrad::sqrt(z), "sqrt");
            check(ulpgrad::rsqrt(z), "rsqrt");
            check(ulpgrad::sin(z), "sin");
            check(ulpgrad::cos(z), "cos");
            check(ulpgrad::tan(z), "tan");
            check(ulpgrad::asin(z), "asin");
            check(ulpgrad::acos(z), "acos");
            check(ulpgrad::atan(z), "atan");
            check(ulpgrad::sinh(z), "sinh");
            check(ulpgrad::cosh(z), "cosh");
            check(ulpgrad::tanh(z), "tanh");
            check(ulpgrad::asinh(z), "asinh");
            check(ulpgrad::acosh(z), "acosh");
            check(ulpgrad::atanh(z), "atanh");
            complex s{0.0f, 0.0f};
            complex c{0.0f, 0.0f};
            ulpgrad::sincos(z, &s, &c);
            check(s, "sincos sin");
            check(c, "sincos cos");
        }
    }
    // P5 overflow/inverse path: computed NaNs stay canonical positive.
    check(ulpgrad::pow(complex{from_bits(1u), from_bits(1u)}, complex{-1.0f, 0.0f}),
          "pow tiny^-1");
    check(ulpgrad::pow(complex{from_bits(INF), 0.0f}, complex{from_bits(0x7B000000u), 0.0f}),
          "pow inf large");
    const complex p = ulpgrad::pow(complex{from_bits(1u), 0.0f}, complex{-3.0f, 0.0f});
    EXPECT_NE(bits_of(p.re), 0xFFC00000u);
    EXPECT_NE(bits_of(p.im), 0xFFC00000u);
}
