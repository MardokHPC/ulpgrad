#include <ulpgrad/fp64/detail/coefficients64.h>
#include <ulpgrad/fp64/detail/fp64_bits.h>
#include <ulpgrad/fp64/erf.h>
#include <ulpgrad/fp64/exp.h>
#include <ulpgrad/fp64/fma.h>
#include <ulpgrad/fp64/hyperbolic.h>
#include <ulpgrad/fp64/inverse_hyperbolic.h>
#include <ulpgrad/fp64/inverse_trig.h>
#include <ulpgrad/fp64/log.h>
#include <ulpgrad/fp64/minmax.h>
#include <ulpgrad/fp64/pow.h>
#include <ulpgrad/fp64/predicates.h>
#include <ulpgrad/fp64/remainder.h>
#include <ulpgrad/fp64/roots.h>
#include <ulpgrad/fp64/rounding.h>
#include <ulpgrad/fp64/rsqrt.h>
#include <ulpgrad/fp64/sign.h>
#include <ulpgrad/fp64/trig.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>

// Contracts the callers rely on and the compiler can prove, plus the special
// patterns of the fp64 line: NaN payloads, infinities and signed zeros.

namespace {

using ulpgrad::fp64::detail::bit_pattern_to_double;
using ulpgrad::fp64::detail::double_to_bit_pattern;

double from_bits(std::uint64_t bits) { return bit_pattern_to_double(bits); }

std::uint64_t bits_of(double value) { return double_to_bit_pattern(value); }

void expect_bits(double actual, std::uint64_t expected) {
    EXPECT_EQ(double_to_bit_pattern(actual), expected)
        << "got 0x" << std::hex << double_to_bit_pattern(actual) << ", expected 0x" << expected
        << std::dec;
}

}  // namespace

static_assert(noexcept(ulpgrad::fp64::exp(0.0)), "exp cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::fp64::log(1.0)), "log cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::fp64::abs(1.0)), "abs cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::fp64::copysign(1.0, 1.0)),
              "copysign cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::fp64::isnan(1.0)), "isnan cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::fp64::isinf(1.0)), "isinf cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::fp64::isfinite(1.0)), "isfinite cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::fp64::ceil(1.0)), "ceil cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::fp64::floor(1.0)), "floor cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::fp64::trunc(1.0)), "trunc cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::fp64::round(1.0)), "round cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::fp64::lround(1.0)), "lround cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::fp64::llround(1.0)), "llround cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::fp64::min(1.0, 1.0)), "min cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::fp64::max(1.0, 1.0)), "max cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::fp64::fma(1.0, 1.0, 1.0)), "fma cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::fp64::fmod(1.0, 1.0)), "fmod cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::fp64::remainder(1.0, 1.0)),
              "remainder cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::fp64::sqrt(1.0)), "sqrt cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::fp64::rsqrt(1.0)), "rsqrt cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::fp64::cbrt(1.0)), "cbrt cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::fp64::log2(1.0)), "log2 cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::fp64::log10(1.0)), "log10 cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::fp64::erf(1.0)), "erf cannot fail, so it cannot throw");
static_assert(noexcept(ulpgrad::fp64::pow(1.0, 2.0)), "pow cannot fail, so it cannot throw");

TEST(Fp64SpecialCases, NanKeepsItsPayloadOrSelectsTheOtherOperand) {
    const std::uint64_t patterns[] = {
        0x7FF8000000000000ull,  // quiet NaN, zero payload
        0x7FF8000000000001ull,  // quiet NaN, non-zero payload
        0x7FF0000000000001ull,  // signalling NaN
        0xFFF8000000000000ull,  // negative quiet NaN
        0xFFF123456789ABCDull,  // negative quiet NaN with a payload
    };
    for (const std::uint64_t bits : patterns) {
        SCOPED_TRACE("pattern 0x" + std::to_string(bits));
        expect_bits(ulpgrad::fp64::exp(from_bits(bits)), bits);
        expect_bits(ulpgrad::fp64::log(from_bits(bits)), bits);
        expect_bits(ulpgrad::fp64::log2(from_bits(bits)), bits);
        expect_bits(ulpgrad::fp64::log10(from_bits(bits)), bits);
        expect_bits(ulpgrad::fp64::sqrt(from_bits(bits)), bits);
        expect_bits(ulpgrad::fp64::rsqrt(from_bits(bits)), bits);
        expect_bits(ulpgrad::fp64::cbrt(from_bits(bits)), bits);
        expect_bits(ulpgrad::fp64::sin(from_bits(bits)), bits);
        expect_bits(ulpgrad::fp64::cos(from_bits(bits)), bits);
        expect_bits(ulpgrad::fp64::tan(from_bits(bits)), bits);
        expect_bits(ulpgrad::fp64::atan(from_bits(bits)), bits);
        expect_bits(ulpgrad::fp64::asin(from_bits(bits)), bits);
        expect_bits(ulpgrad::fp64::acos(from_bits(bits)), bits);
        double sine = 0.0;
        double cosine = 0.0;
        ulpgrad::fp64::sincos(from_bits(bits), &sine, &cosine);
        expect_bits(sine, bits);
        expect_bits(cosine, bits);
        expect_bits(ulpgrad::fp64::sinh(from_bits(bits)), bits);
        expect_bits(ulpgrad::fp64::cosh(from_bits(bits)), bits);
        expect_bits(ulpgrad::fp64::tanh(from_bits(bits)), bits);
        expect_bits(ulpgrad::fp64::asinh(from_bits(bits)), bits);
        expect_bits(ulpgrad::fp64::acosh(from_bits(bits)), bits);
        expect_bits(ulpgrad::fp64::atanh(from_bits(bits)), bits);
        expect_bits(ulpgrad::fp64::erf(from_bits(bits)), bits);
        expect_bits(ulpgrad::fp64::pow(from_bits(bits), 2.0), bits);
        expect_bits(ulpgrad::fp64::pow(2.0, from_bits(bits)), bits);
        expect_bits(ulpgrad::fp64::abs(from_bits(bits)), bits & 0x7FFFFFFFFFFFFFFFull);
        expect_bits(ulpgrad::fp64::ceil(from_bits(bits)), bits);
        expect_bits(ulpgrad::fp64::floor(from_bits(bits)), bits);
        expect_bits(ulpgrad::fp64::trunc(from_bits(bits)), bits);
        expect_bits(ulpgrad::fp64::round(from_bits(bits)), bits);
        EXPECT_TRUE(ulpgrad::fp64::isnan(from_bits(bits)));
        EXPECT_FALSE(ulpgrad::fp64::isinf(from_bits(bits)));
        EXPECT_FALSE(ulpgrad::fp64::isfinite(from_bits(bits)));
        expect_bits(ulpgrad::fp64::min(from_bits(bits), from_bits(0x3FF0000000000000ull)),
                    0x3FF0000000000000ull);
        expect_bits(ulpgrad::fp64::max(from_bits(0x3FF0000000000000ull), from_bits(bits)),
                    0x3FF0000000000000ull);
    }
}

TEST(Fp64SpecialCases, InfinitiesAndZerosFollowTheContract) {
    constexpr std::uint64_t kPosInf = 0x7FF0000000000000ull;
    constexpr std::uint64_t kNegInf = 0xFFF0000000000000ull;
    constexpr std::uint64_t kPosZero = 0x0000000000000000ull;
    constexpr std::uint64_t kNegZero = 0x8000000000000000ull;
    constexpr std::uint64_t kOne = 0x3FF0000000000000ull;

    expect_bits(ulpgrad::fp64::exp(from_bits(kPosZero)), kOne);
    expect_bits(ulpgrad::fp64::exp(from_bits(kNegZero)), kOne);
    expect_bits(ulpgrad::fp64::exp(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::fp64::exp(from_bits(kNegInf)), kPosZero);  // +0, never -0
    expect_bits(ulpgrad::fp64::log(from_bits(kPosZero)), kNegInf);
    expect_bits(ulpgrad::fp64::log(from_bits(kNegZero)), kNegInf);
    expect_bits(ulpgrad::fp64::log(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::fp64::log(from_bits(kNegInf)), 0x7FF8000000000000ull);
    expect_bits(ulpgrad::fp64::log2(from_bits(kPosZero)), kNegInf);
    expect_bits(ulpgrad::fp64::log2(from_bits(kNegZero)), kNegInf);
    expect_bits(ulpgrad::fp64::log2(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::fp64::log2(from_bits(kNegInf)), 0x7FF8000000000000ull);
    expect_bits(ulpgrad::fp64::log10(from_bits(kPosZero)), kNegInf);
    expect_bits(ulpgrad::fp64::log10(from_bits(kNegZero)), kNegInf);
    expect_bits(ulpgrad::fp64::log10(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::fp64::log10(from_bits(kNegInf)), 0x7FF8000000000000ull);
    expect_bits(ulpgrad::fp64::sqrt(from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::fp64::sqrt(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::sqrt(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::fp64::sqrt(from_bits(kNegInf)), 0x7FF8000000000000ull);
    expect_bits(ulpgrad::fp64::rsqrt(from_bits(kPosZero)), kPosInf);
    expect_bits(ulpgrad::fp64::rsqrt(from_bits(kNegZero)), kNegInf);
    expect_bits(ulpgrad::fp64::rsqrt(from_bits(kPosInf)), kPosZero);
    expect_bits(ulpgrad::fp64::rsqrt(from_bits(kNegInf)), 0x7FF8000000000000ull);
    expect_bits(ulpgrad::fp64::cbrt(from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::fp64::cbrt(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::cbrt(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::fp64::cbrt(from_bits(kNegInf)), kNegInf);
    expect_bits(ulpgrad::fp64::sin(from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::fp64::sin(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::cos(from_bits(kPosZero)), kOne);
    expect_bits(ulpgrad::fp64::cos(from_bits(kNegZero)), kOne);
    expect_bits(ulpgrad::fp64::tan(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::sin(from_bits(kPosInf)), 0x7FF8000000000000ull);
    expect_bits(ulpgrad::fp64::cos(from_bits(kNegInf)), 0x7FF8000000000000ull);
    expect_bits(ulpgrad::fp64::tan(from_bits(kPosInf)), 0x7FF8000000000000ull);
    constexpr double kHalfPi = ulpgrad::fp64::detail::inverse_trig_coeffs::pi_over_two_hi;
    expect_bits(ulpgrad::fp64::atan(from_bits(kPosInf)), bits_of(kHalfPi));
    expect_bits(ulpgrad::fp64::atan(from_bits(kNegInf)), bits_of(-kHalfPi));
    expect_bits(ulpgrad::fp64::asin(from_bits(kOne)), bits_of(kHalfPi));
    expect_bits(ulpgrad::fp64::acos(from_bits(kOne)), kPosZero);
    expect_bits(ulpgrad::fp64::acos(from_bits(kNegZero)), bits_of(kHalfPi));
    expect_bits(ulpgrad::fp64::atan2(from_bits(kPosZero), from_bits(kNegInf)),
                bits_of(ulpgrad::fp64::detail::inverse_trig_coeffs::pi));
    expect_bits(ulpgrad::fp64::sinh(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::fp64::sinh(from_bits(kNegInf)), kNegInf);
    expect_bits(ulpgrad::fp64::cosh(from_bits(kNegInf)), kPosInf);
    expect_bits(ulpgrad::fp64::tanh(from_bits(kPosInf)), kOne);
    expect_bits(ulpgrad::fp64::tanh(from_bits(kNegInf)), kOne | 0x8000000000000000ull);
    expect_bits(ulpgrad::fp64::asinh(from_bits(kNegInf)), kNegInf);
    expect_bits(ulpgrad::fp64::acosh(from_bits(kOne)), kPosZero);
    expect_bits(ulpgrad::fp64::acosh(from_bits(0xBFF0000000000000ull)), 0x7FF8000000000000ull);
    expect_bits(ulpgrad::fp64::atanh(from_bits(kOne)), kPosInf);
    expect_bits(ulpgrad::fp64::atanh(from_bits(0xBFF0000000000000ull)), kNegInf);
    expect_bits(ulpgrad::fp64::erf(from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::fp64::erf(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::erf(from_bits(kPosInf)), kOne);
    expect_bits(ulpgrad::fp64::erf(from_bits(kNegInf)), kOne | 0x8000000000000000ull);
    expect_bits(ulpgrad::fp64::pow(from_bits(kPosInf), 2.0), kPosInf);
    expect_bits(ulpgrad::fp64::pow(from_bits(kPosInf), -2.0), kPosZero);
    expect_bits(ulpgrad::fp64::pow(from_bits(kNegInf), 3.0), kNegInf);
    expect_bits(ulpgrad::fp64::pow(from_bits(kPosZero), 2.0), kPosZero);
    expect_bits(ulpgrad::fp64::pow(from_bits(kNegZero), 3.0), kNegZero);
    expect_bits(ulpgrad::fp64::pow(from_bits(kNegZero), -3.0), kNegInf);
    expect_bits(ulpgrad::fp64::pow(2.0, from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::fp64::pow(0.5, from_bits(kNegInf)), kPosInf);
    expect_bits(ulpgrad::fp64::pow(-2.0, 0.5), 0x7FF8000000000000ull);
    expect_bits(ulpgrad::fp64::pow(from_bits(0x7FF8000000000001ull), 0.0), kOne);
    expect_bits(ulpgrad::fp64::pow(1.0, from_bits(0xFFF123456789ABCDull)), kOne);

    expect_bits(ulpgrad::fp64::ceil(from_bits(kPosInf)), kPosInf);
    expect_bits(ulpgrad::fp64::ceil(from_bits(kNegInf)), kNegInf);
    expect_bits(ulpgrad::fp64::floor(from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::fp64::floor(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::trunc(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::round(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::copysign(from_bits(kPosZero), from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::copysign(from_bits(kPosInf), from_bits(kNegZero)), kNegInf);

    EXPECT_EQ(ulpgrad::fp64::isinf(from_bits(kPosInf)), true);
    EXPECT_EQ(ulpgrad::fp64::isinf(from_bits(kNegInf)), true);
    EXPECT_EQ(ulpgrad::fp64::isfinite(from_bits(kPosInf)), false);
    EXPECT_EQ(ulpgrad::fp64::lround(from_bits(kPosInf)),
              std::numeric_limits<long>::min());
    EXPECT_EQ(ulpgrad::fp64::llround(from_bits(kNegInf)),
              std::numeric_limits<long long>::min());
}
