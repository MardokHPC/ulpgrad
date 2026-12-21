// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/fp64/detail/coefficients64.h>
#include <ulpgrad/fp64/detail/fp64_bits.h>

#include <cstdint>

namespace ulpgrad {
namespace fp64 {

namespace detail {

// x = m * 2^exponent, m in [sqrt(1/2), sqrt(2)), both exact.
struct LogReduction {
    int exponent;
    double mantissa;
};

// Split a positive, finite, non-zero double into mantissa and exponent.
[[nodiscard]] ULPGRAD_HD inline LogReduction reduce_for_log(std::uint64_t bits) noexcept {
    std::uint64_t fraction = bits & 0x000FFFFFFFFFFFFFull;
    int exponent = 0;
    if (bits < 0x0010000000000000ull) {
        // Subnormal: renormalise with integer shifts, never a float scale.
        const int width = significant_bits(bits);
        fraction = (bits << (53 - width)) & 0x000FFFFFFFFFFFFFull;
        exponent = width - 1075;
    } else {
        exponent = static_cast<int>(bits >> 52) - 1023;
    }
    const bool high = fraction > log_coeffs::sqrt2_fraction;  // m > sqrt(2)
    const std::uint64_t m_bits = ((high ? 1022ull : 1023ull) << 52) | fraction;
    LogReduction reduction;
    reduction.exponent = exponent + (high ? 1 : 0);
    reduction.mantissa = bit_pattern_to_double(m_bits);
    return reduction;
}

}  // namespace detail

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

    // The halving branch keeps the interval symmetric, so ln(m) is never formed by
    // the difference of two nearly equal logarithms for x near 1.
    const detail::LogReduction reduction = detail::reduce_for_log(bits);
    const int exponent = reduction.exponent;
    const double m = reduction.mantissa;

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

// log2(x), rounded to nearest; exact integer for powers of two.
[[nodiscard]] ULPGRAD_HD inline double log2(double x) noexcept {
    const std::uint64_t bits = detail::double_to_bit_pattern(x);
    if ((bits & 0x7FFFFFFFFFFFFFFFull) > 0x7FF0000000000000ull) {
        return x;  // NaN
    }
    if (bits == 0ull || bits == 0x8000000000000000ull) {
        return detail::bit_pattern_to_double(0xFFF0000000000000ull);
    }
    if ((bits & 0x8000000000000000ull) != 0ull) {
        return detail::bit_pattern_to_double(0x7FF8000000000000ull);
    }
    if (bits == 0x7FF0000000000000ull) {
        return x;
    }

    // The log reduction and series, with the leading term scaled by log2(e) = hi + lo.
    const detail::LogReduction reduction = detail::reduce_for_log(bits);
    const double t = reduction.mantissa - 1.0;
    const double h = 2.0 + t;
    const double d = (2.0 - h) + t;
    const double s = t / h;
    const double residual = ULPGRAD_FMA64(s, h, -t);
    const double z = ULPGRAD_FMA64(s, s, 0.0);
    double p = detail::log2_coeffs::r9;
    p = ULPGRAD_FMA64(p, z, detail::log2_coeffs::r8);
    p = ULPGRAD_FMA64(p, z, detail::log2_coeffs::r7);
    p = ULPGRAD_FMA64(p, z, detail::log2_coeffs::r6);
    p = ULPGRAD_FMA64(p, z, detail::log2_coeffs::r5);
    p = ULPGRAD_FMA64(p, z, detail::log2_coeffs::r4);
    p = ULPGRAD_FMA64(p, z, detail::log2_coeffs::r3);
    p = ULPGRAD_FMA64(p, z, detail::log2_coeffs::r2);
    p = ULPGRAD_FMA64(p, z, detail::log2_coeffs::r1);
    p = ULPGRAD_FMA64(p, z, detail::log2_coeffs::r0);
    const double two_s = s + s;
    const double series = ULPGRAD_FMA64(two_s * z, p, 0.0);
    const double correction = -2.0 * (residual + ULPGRAD_FMA64(t, d, 0.0) / h) / h;
    // Leading product split into value + fused residual, so its own rounding is not lost.
    const double leading = ULPGRAD_FMA64(two_s, detail::log2_coeffs::log2_e_hi, 0.0);
    const double leading_residual =
        ULPGRAD_FMA64(two_s, detail::log2_coeffs::log2_e_hi, -leading) +
        ULPGRAD_FMA64(two_s, detail::log2_coeffs::log2_e_lo, 0.0);
    const double correction_scaled =
        ULPGRAD_FMA64(correction, detail::log2_coeffs::log2_e_hi, 0.0);
    const double log_m =
        leading + (leading_residual + (series + correction_scaled));
    return static_cast<double>(reduction.exponent) + log_m;
}

// log10(x), rounded to nearest; -inf at +-0, NaN for x < 0, +0 at 1.
[[nodiscard]] ULPGRAD_HD inline double log10(double x) noexcept {
    const std::uint64_t bits = detail::double_to_bit_pattern(x);
    if ((bits & 0x7FFFFFFFFFFFFFFFull) > 0x7FF0000000000000ull) {
        return x;  // NaN
    }
    if (bits == 0ull || bits == 0x8000000000000000ull) {
        return detail::bit_pattern_to_double(0xFFF0000000000000ull);
    }
    if ((bits & 0x8000000000000000ull) != 0ull) {
        return detail::bit_pattern_to_double(0x7FF8000000000000ull);
    }
    if (bits == 0x7FF0000000000000ull) {
        return x;
    }

    // The log reduction and series, with log10(e) and log10(2) as hi + lo pairs.
    const detail::LogReduction reduction = detail::reduce_for_log(bits);
    const double t = reduction.mantissa - 1.0;
    const double h = 2.0 + t;
    const double d = (2.0 - h) + t;
    const double s = t / h;
    const double residual = ULPGRAD_FMA64(s, h, -t);
    const double z = ULPGRAD_FMA64(s, s, 0.0);
    double p = detail::log10_coeffs::r9;
    p = ULPGRAD_FMA64(p, z, detail::log10_coeffs::r8);
    p = ULPGRAD_FMA64(p, z, detail::log10_coeffs::r7);
    p = ULPGRAD_FMA64(p, z, detail::log10_coeffs::r6);
    p = ULPGRAD_FMA64(p, z, detail::log10_coeffs::r5);
    p = ULPGRAD_FMA64(p, z, detail::log10_coeffs::r4);
    p = ULPGRAD_FMA64(p, z, detail::log10_coeffs::r3);
    p = ULPGRAD_FMA64(p, z, detail::log10_coeffs::r2);
    p = ULPGRAD_FMA64(p, z, detail::log10_coeffs::r1);
    p = ULPGRAD_FMA64(p, z, detail::log10_coeffs::r0);
    const double two_s = s + s;
    const double series = ULPGRAD_FMA64(two_s * z, p, 0.0);
    const double correction = -2.0 * (residual + ULPGRAD_FMA64(t, d, 0.0) / h) / h;
    const double leading = ULPGRAD_FMA64(two_s, detail::log10_coeffs::log10_e_hi, 0.0);
    const double leading_residual =
        ULPGRAD_FMA64(two_s, detail::log10_coeffs::log10_e_hi, -leading) +
        ULPGRAD_FMA64(two_s, detail::log10_coeffs::log10_e_lo, 0.0);
    const double correction_scaled =
        ULPGRAD_FMA64(correction, detail::log10_coeffs::log10_e_hi, 0.0);
    const double log_m =
        leading + (leading_residual + (series + correction_scaled));
    // log10(x) = e*log10(2) + log10(m): the exponent folded through a 42-bit hi and a lo.
    const double shift = ULPGRAD_FMA64(static_cast<double>(reduction.exponent),
                                       detail::log10_coeffs::log10_2_lo, 0.0);
    return ULPGRAD_FMA64(static_cast<double>(reduction.exponent),
                         detail::log10_coeffs::log10_2_hi, log_m + shift);
}

}  // namespace fp64
}  // namespace ulpgrad
