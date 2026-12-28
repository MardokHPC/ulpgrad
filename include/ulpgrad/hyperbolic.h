// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/detail/bits.h>
#include <ulpgrad/exp.h>

#include <cstdint>

namespace ulpgrad {

namespace detail {

// expm1(a) and expm1(-a) for 2^-13 <= a < 10, sharing the reduction.
ULPGRAD_HD inline void expm1_pair(float a, float* positive, float* negative) noexcept {
    const float kf = round_to_nearest_even(a * exp_coeffs::inv_ln2);
    float r = ULPGRAD_FMA(-kf, exp_coeffs::ln2_hi, a);
    r = ULPGRAD_FMA(-kf, exp_coeffs::ln2_lo, r);
    float p = exp_coeffs::c6;
    p = ULPGRAD_FMA(p, r, exp_coeffs::c5);
    p = ULPGRAD_FMA(p, r, exp_coeffs::c4);
    p = ULPGRAD_FMA(p, r, exp_coeffs::c3);
    p = ULPGRAD_FMA(p, r, exp_coeffs::c2);
    p = ULPGRAD_FMA(p, r, exp_coeffs::c1);
    p = ULPGRAD_FMA(p, r, exp_coeffs::c0);
    const float r_negative = negate(r);
    float q = exp_coeffs::c6;
    q = ULPGRAD_FMA(q, r_negative, exp_coeffs::c5);
    q = ULPGRAD_FMA(q, r_negative, exp_coeffs::c4);
    q = ULPGRAD_FMA(q, r_negative, exp_coeffs::c3);
    q = ULPGRAD_FMA(q, r_negative, exp_coeffs::c2);
    q = ULPGRAD_FMA(q, r_negative, exp_coeffs::c1);
    q = ULPGRAD_FMA(q, r_negative, exp_coeffs::c0);
    const int k = static_cast<int>(kf);
    const std::uint32_t k_bits = static_cast<std::uint32_t>(k) << 23;
    const std::uint32_t nk_bits = static_cast<std::uint32_t>(-k) << 23;
    const float scaled_p = bit_pattern_to_float(float_to_bit_pattern(p) + k_bits);
    const float scaled_q = bit_pattern_to_float(float_to_bit_pattern(q) + nk_bits);
    const float m1_p = bit_pattern_to_float(0x3F800000u + k_bits) - 1.0f;
    const float m1_n = bit_pattern_to_float(0x3F800000u + nk_bits) - 1.0f;
    *positive = ULPGRAD_FMA(r, scaled_p, m1_p);
    *negative = ULPGRAD_FMA(r_negative, scaled_q, m1_n);
}

// exp_times(a, +-0.5) for 10 <= a < 90: exact 0.5*y product, power of two on the bits.
ULPGRAD_HD inline float exp_times_half(float a, std::uint32_t sign) noexcept {
    const float kf = round_to_nearest_even(a * exp_coeffs::inv_ln2);
    float r = ULPGRAD_FMA(-kf, exp_coeffs::ln2_hi, a);
    r = ULPGRAD_FMA(-kf, exp_coeffs::ln2_lo, r);
    float p = exp_coeffs::c6;
    p = ULPGRAD_FMA(p, r, exp_coeffs::c5);
    p = ULPGRAD_FMA(p, r, exp_coeffs::c4);
    p = ULPGRAD_FMA(p, r, exp_coeffs::c3);
    p = ULPGRAD_FMA(p, r, exp_coeffs::c2);
    p = ULPGRAD_FMA(p, r, exp_coeffs::c1);
    p = ULPGRAD_FMA(p, r, exp_coeffs::c0);
    const float y = ULPGRAD_FMA(p, r, 1.0f);
    const int k = static_cast<int>(kf) - 1;
    const std::uint32_t y_bits = float_to_bit_pattern(y);
    const int exponent = static_cast<int>(y_bits >> 23) + k;
    if (static_cast<unsigned>(exponent) - 1u < 254u) {  // normal result
        return bit_pattern_to_float((y_bits + (static_cast<std::uint32_t>(k) << 23)) | sign);
    }
    return bit_pattern_to_float(sign | 0x7F800000u);  // overflow to a signed infinity
}

}  // namespace detail

// hyperbolic sine of a float32: odd, FTZ-safe on the bits.
[[nodiscard]] ULPGRAD_HD inline float sinh(float x) noexcept {
    const std::uint32_t bits = detail::float_to_bit_pattern(x);
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    if (magnitude > 0x7F800000u) {
        return x;  // NaN keeps its payload
    }
    if (magnitude < 0x39000000u) {
        return x;  // +-0, subnormals and |x| < 2^-13: sinh(x) rounds to x
    }
    if (magnitude == 0x7F800000u) {
        return x;  // +-inf
    }
    const bool negative = (bits & 0x80000000u) != 0u;
    const float a = detail::bit_pattern_to_float(magnitude);
    if (magnitude >= 0x42B40000u) {
        return detail::bit_pattern_to_float((bits & 0x80000000u) | 0x7F800000u);  // >= 90
    }
    if (magnitude >= 0x41200000u) {
        return detail::exp_times_half(a, bits & 0x80000000u);  // half exp(|x|), sign on the bits
    }
    float positive = 0.0f;
    float negated = 0.0f;
    detail::expm1_pair(a, &positive, &negated);
    const float difference = positive - negated;
    return negative ? -0.5f * difference : 0.5f * difference;
}

// hyperbolic cosine of a float32: even, never subnormal.
[[nodiscard]] ULPGRAD_HD inline float cosh(float x) noexcept {
    const std::uint32_t bits = detail::float_to_bit_pattern(x);
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    if (magnitude > 0x7F800000u) {
        return x;  // NaN keeps its payload
    }
    if (magnitude == 0x7F800000u) {
        return detail::bit_pattern_to_float(0x7F800000u);  // cosh(+-inf) = +inf
    }
    if (magnitude < 0x39000000u) {
        return 1.0f;  // +-0, subnormals and |x| < 2^-13
    }
    const float a = detail::bit_pattern_to_float(magnitude);
    if (magnitude >= 0x42B40000u) {
        return detail::bit_pattern_to_float(0x7F800000u);  // >= 90 overflows to +inf
    }
    if (magnitude >= 0x41200000u) {
        return detail::exp_times_half(a, 0u);  // half exp(x) for even arguments
    }
    float positive = 0.0f;
    float negated = 0.0f;
    detail::expm1_pair(a, &positive, &negated);
    const float sum = positive + negated;
    return ULPGRAD_FMA(0.5f, sum, 1.0f);
}

}  // namespace ulpgrad
