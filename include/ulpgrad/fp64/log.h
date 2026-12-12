// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/fp64/detail/coefficients64.h>
#include <ulpgrad/fp64/detail/fp64_bits.h>

#include <cstdint>

namespace ulpgrad {
namespace fp64 {

// ln(x) in binary64, rounded to nearest; -inf at +-0, +inf at +inf, NaN for x < 0.
[[nodiscard]] ULPGRAD_HD inline double log(double x) noexcept {
    const std::uint64_t bits = detail::double_to_bit_pattern(x);
    if ((bits & 0x7FFFFFFFFFFFFFFFull) > 0x7FF0000000000000ull) {
        return x;  // NaN
    }
    if (bits == 0ull || bits == 0x8000000000000000ull) {
        return detail::bit_pattern_to_double(0xFFF0000000000000ull);  // log(+-0) = -inf
    }
    if ((bits & 0x8000000000000000ull) != 0ull) {
        return detail::bit_pattern_to_double(0x7FF8000000000000ull);  // log of a negative
    }
    if (bits == 0x7FF0000000000000ull) {
        return x;  // log(+inf) = +inf
    }

    // x = m * 2^exponent with m in [sqrt(1/2), sqrt(2)), both exact: the halving
    // branch keeps the interval symmetric, so ln(m) is never formed by the
    // difference of two nearly equal logarithms for x near 1.
    std::uint64_t fraction = bits & 0x000FFFFFFFFFFFFFull;
    int exponent = 0;
    if (bits < 0x0010000000000000ull) {
        // Subnormal: renormalise with integer shifts, never a float scale.
        const int width = detail::significant_bits(bits);
        fraction = (bits << (53 - width)) & 0x000FFFFFFFFFFFFFull;
        exponent = width - 1075;
    } else {
        exponent = static_cast<int>(bits >> 52) - 1023;
    }
    std::uint64_t m_bits = (1023ull << 52) | fraction;
    if (fraction > detail::log_coeffs::sqrt2_fraction) {  // m > sqrt(2)
        ++exponent;
        m_bits = (1022ull << 52) | fraction;
    }
    const double m = detail::bit_pattern_to_double(m_bits);

    // ln(m) = 2 atanh(s), s = t/(2+t), and four roundings are paid back at once:
    // the denominator's, the quotient's, and no cancellation in t = m - 1 (exact).
    const double t = m - 1.0;                      // exact: m in [0.7, 1.42]
    const double h = 2.0 + t;                      // rounded
    const double d = (2.0 - h) + t;                // exact: what the rounding of h dropped
    const double s = t / h;                        // correctly rounded
    const double residual = ULPGRAD_FMA64(s, h, -t);  // exact: h * (s - t/h)
    const double z = s * s;

    double p = detail::log_coeffs::r9;
    p = ULPGRAD_FMA64(p, z, detail::log_coeffs::r8);
    p = ULPGRAD_FMA64(p, z, detail::log_coeffs::r7);
    p = ULPGRAD_FMA64(p, z, detail::log_coeffs::r6);
    p = ULPGRAD_FMA64(p, z, detail::log_coeffs::r5);
    p = ULPGRAD_FMA64(p, z, detail::log_coeffs::r4);
    p = ULPGRAD_FMA64(p, z, detail::log_coeffs::r3);
    p = ULPGRAD_FMA64(p, z, detail::log_coeffs::r2);
    p = ULPGRAD_FMA64(p, z, detail::log_coeffs::r1);
    p = ULPGRAD_FMA64(p, z, detail::log_coeffs::r0);

    const double two_s = s + s;                    // exact
    // fma with a zero addend: a bare product feeding an addition is a contraction
    // candidate, and the fused form would skip the rounding the correction is built from.
    const double series = ULPGRAD_FMA64(two_s * z, p, 0.0);
    // The four roundings the series cannot see, as one correction: the quotient's
    // (residual = h*(s - t/h), exact) and the denominator's (d is what h dropped),
    // subtracted because the series evaluated s and the answer is at t/(2+t).
    const double correction = -2.0 * (residual + ULPGRAD_FMA64(t, d, 0.0) / h) / h;
    const double log_m = two_s + (series + correction);

    const double shift = ULPGRAD_FMA64(static_cast<double>(exponent),
                                       detail::log_coeffs::ln2_lo, 0.0);
    const double small = log_m + shift;
    return ULPGRAD_FMA64(static_cast<double>(exponent), detail::log_coeffs::ln2_hi, small);
}

}  // namespace fp64
}  // namespace ulpgrad
