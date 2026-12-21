// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/fp64/detail/coefficients64.h>
#include <ulpgrad/fp64/detail/fp64_bits.h>

#include <cstdint>

namespace ulpgrad {
namespace fp64 {

namespace detail {

// e^x - 1 for the non-negative arguments: (2^k - 1) + 2^k * r * S(r), one rounding.
[[nodiscard]] ULPGRAD_HD inline double expm1(double x) noexcept {
    const double k = round_to_nearest_even(x * exp_coeffs::inv_ln2);
    double r = ULPGRAD_FMA64(-k, exp_coeffs::ln2_hi, x);
    r = ULPGRAD_FMA64(-k, exp_coeffs::ln2_lo, r);
    double p = exp_coeffs::c12;
    p = ULPGRAD_FMA64(p, r, exp_coeffs::c11);
    p = ULPGRAD_FMA64(p, r, exp_coeffs::c10);
    p = ULPGRAD_FMA64(p, r, exp_coeffs::c9);
    p = ULPGRAD_FMA64(p, r, exp_coeffs::c8);
    p = ULPGRAD_FMA64(p, r, exp_coeffs::c7);
    p = ULPGRAD_FMA64(p, r, exp_coeffs::c6);
    p = ULPGRAD_FMA64(p, r, exp_coeffs::c5);
    p = ULPGRAD_FMA64(p, r, exp_coeffs::c4);
    p = ULPGRAD_FMA64(p, r, exp_coeffs::c3);
    p = ULPGRAD_FMA64(p, r, exp_coeffs::c2);
    p = ULPGRAD_FMA64(p, r, exp_coeffs::c1);
    p = ULPGRAD_FMA64(p, r, exp_coeffs::c0);
    const int shift = static_cast<int>(k);
    const double leading = scale_by_pow2(1.0, shift) - 1.0;
    return ULPGRAD_FMA64(r, scale_by_pow2(p, shift), leading);
}

// 0.5 * e^x for x >= 20: the factor is folded into the power of two.
[[nodiscard]] ULPGRAD_HD inline double half_exp(double x) noexcept {
    const double k = round_to_nearest_even(x * exp_coeffs::inv_ln2);
    double r = ULPGRAD_FMA64(-k, exp_coeffs::ln2_hi, x);
    r = ULPGRAD_FMA64(-k, exp_coeffs::ln2_lo, r);
    double p = exp_coeffs::c12;
    p = ULPGRAD_FMA64(p, r, exp_coeffs::c11);
    p = ULPGRAD_FMA64(p, r, exp_coeffs::c10);
    p = ULPGRAD_FMA64(p, r, exp_coeffs::c9);
    p = ULPGRAD_FMA64(p, r, exp_coeffs::c8);
    p = ULPGRAD_FMA64(p, r, exp_coeffs::c7);
    p = ULPGRAD_FMA64(p, r, exp_coeffs::c6);
    p = ULPGRAD_FMA64(p, r, exp_coeffs::c5);
    p = ULPGRAD_FMA64(p, r, exp_coeffs::c4);
    p = ULPGRAD_FMA64(p, r, exp_coeffs::c3);
    p = ULPGRAD_FMA64(p, r, exp_coeffs::c2);
    p = ULPGRAD_FMA64(p, r, exp_coeffs::c1);
    p = ULPGRAD_FMA64(p, r, exp_coeffs::c0);
    const double y = ULPGRAD_FMA64(r, p, 1.0);
    return scale_by_pow2(y, static_cast<int>(k) - 1);
}

}  // namespace detail

// hyperbolic sine of a double: odd, +-0 and small arguments come back unchanged.
[[nodiscard]] ULPGRAD_HD inline double sinh(double x) noexcept {
    const std::uint64_t bits = detail::double_to_bit_pattern(x);
    const std::uint64_t magnitude = bits & 0x7FFFFFFFFFFFFFFFull;
    if (magnitude > 0x7FF0000000000000ull) {
        return x;  // NaN keeps its payload
    }
    if (magnitude < detail::hyperbolic_coeffs::small_threshold_bits) {
        return x;  // +-0, subnormals and |x| < 2^-27: sinh(x) rounds to x
    }
    if (magnitude == 0x7FF0000000000000ull) {
        return x;  // +-inf
    }
    const bool negative = (bits & 0x8000000000000000ull) != 0ull;
    const double a = detail::bit_pattern_to_double(magnitude);
    if (magnitude >= detail::hyperbolic_coeffs::sinh_overflow_bits) {
        return detail::bit_pattern_to_double((bits & 0x8000000000000000ull) |
                                             0x7FF0000000000000ull);
    }
    double result = 0.0;
    if (a >= detail::hyperbolic_coeffs::large_threshold) {
        result = detail::half_exp(a);
    } else {
        const double t = detail::expm1(a);
        const double u = t / (1.0 + t);  // 1 - e^-a
        result = 0.5 * (t + u);
    }
    return negative ? -result : result;
}

// hyperbolic cosine of a double: even, never subnormal.
[[nodiscard]] ULPGRAD_HD inline double cosh(double x) noexcept {
    const std::uint64_t bits = detail::double_to_bit_pattern(x);
    const std::uint64_t magnitude = bits & 0x7FFFFFFFFFFFFFFFull;
    if (magnitude > 0x7FF0000000000000ull) {
        return x;  // NaN keeps its payload
    }
    if (magnitude == 0x7FF0000000000000ull) {
        return detail::bit_pattern_to_double(0x7FF0000000000000ull);  // cosh(+-inf) = +inf
    }
    if (magnitude < detail::hyperbolic_coeffs::small_threshold_bits) {
        return 1.0;  // +-0, subnormals and |x| < 2^-27
    }
    const double a = detail::bit_pattern_to_double(magnitude);
    if (magnitude >= detail::hyperbolic_coeffs::cosh_overflow_bits) {
        return detail::bit_pattern_to_double(0x7FF0000000000000ull);
    }
    if (a >= detail::hyperbolic_coeffs::large_threshold) {
        return detail::half_exp(a);
    }
    const double t = detail::expm1(a);
    const double u = t / (1.0 + t);
    return ULPGRAD_FMA64(0.5 * t, u, 1.0);  // 1 + (e^a + e^-a - 2)/2
}

// tanh(x), rounded to nearest; +-1 from the bisected saturation pattern on.
[[nodiscard]] ULPGRAD_HD inline double tanh(double x) noexcept {
    const std::uint64_t bits = detail::double_to_bit_pattern(x);
    const std::uint64_t magnitude = bits & 0x7FFFFFFFFFFFFFFFull;
    if (magnitude > 0x7FF0000000000000ull) {
        return x;  // NaN keeps its payload
    }
    if (magnitude < detail::hyperbolic_coeffs::small_threshold_bits) {
        return x;  // +-0, subnormals and |x| < 2^-27: tanh(x) rounds to x
    }
    const bool negative = (bits & 0x8000000000000000ull) != 0ull;
    if (magnitude >= detail::hyperbolic_coeffs::tanh_saturation_bits) {
        return detail::bit_pattern_to_double((bits & 0x8000000000000000ull) |
                                             0x3FF0000000000000ull);  // +-1
    }
    const double a = detail::bit_pattern_to_double(magnitude);
    const double u = detail::expm1(2.0 * a);
    const double result = u / (u + 2.0);  // (e^(2a) - 1)/(e^(2a) + 1)
    return negative ? -result : result;
}

}  // namespace fp64
}  // namespace ulpgrad
