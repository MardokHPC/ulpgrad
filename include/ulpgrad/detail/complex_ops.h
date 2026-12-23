// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/detail/bits.h>

#include <cstdint>

namespace ulpgrad {
namespace detail {

// True when the pattern is a NaN.
[[nodiscard]] ULPGRAD_HD inline bool complex_is_nan(float x) noexcept {
    return (float_to_bit_pattern(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

// Zero test on the bit pattern: a float compare is flushed under -ftz=true.
[[nodiscard]] ULPGRAD_HD inline bool complex_is_zero(float x) noexcept {
    return (float_to_bit_pattern(x) & 0x7FFFFFFFu) == 0u;
}

[[nodiscard]] ULPGRAD_HD inline std::uint32_t complex_magnitude(float x) noexcept {
    return float_to_bit_pattern(x) & 0x7FFFFFFFu;
}

// First NaN in (a, b, c, d) order, payload kept.
[[nodiscard]] ULPGRAD_HD inline bool complex_first_nan(float a, float b, float c, float d,
                                                       float* value) noexcept {
    if (complex_is_nan(a)) {
        *value = a;
        return true;
    }
    if (complex_is_nan(b)) {
        *value = b;
        return true;
    }
    if (complex_is_nan(c)) {
        *value = c;
        return true;
    }
    if (complex_is_nan(d)) {
        *value = d;
        return true;
    }
    return false;
}

// The real part of a Smith step: (x + y * r) / den with the underflow-safe fallbacks.
[[nodiscard]] ULPGRAD_HD inline float complex_smith_part(float x, float y, float big, float small,
                                                         float r, float den) noexcept {
    if (!complex_is_zero(r)) {
        const float yr = multiply_ieee(y, r, 0);
        if (!complex_is_zero(yr)) {
            return divide_ieee(add_ieee(x, yr), den, 0);
        }
        const float first = divide_ieee(x, den, 0);
        const float second = multiply_ieee(divide_ieee(y, den, 0), r, 0);
        return add_ieee(first, second);
    }
    const float t = multiply_ieee(small, divide_ieee(y, big, 0), 0);
    return divide_ieee(add_ieee(x, t), den, 0);
}

// (a_re + i a_im) * (b_re + i b_im): any NaN poisons both components with the first payload.
ULPGRAD_HD inline void complex_mul(float a_re, float a_im, float b_re, float b_im, float* out_re,
                                   float* out_im) noexcept {
    float nan_value = 0.0f;
    if (complex_first_nan(a_re, a_im, b_re, b_im, &nan_value)) {
        *out_re = nan_value;
        *out_im = nan_value;
        return;
    }
    const float ac = multiply_ieee(a_re, b_re, 0);
    const float bd = multiply_ieee(a_im, b_im, 0);
    *out_re = add_ieee(ac, negate(bd));
    const float ad = multiply_ieee(a_re, b_im, 0);
    const float bc = multiply_ieee(a_im, b_re, 0);
    *out_im = add_ieee(ad, bc);
}

// Prescaling constants of the Baudin-Smith step, on the bit patterns.
constexpr std::uint32_t kComplexOverflowMag = 0x7EFFFFFFu;       // FLT_MAX / 2
constexpr std::uint32_t kComplexUnderflowMag = 0x0C800000u;      // FLT_MIN * 2 / FLT_EPSILON = 2^-102
constexpr int kComplexPrescaleUp = 47;                           // 2 / (FLT_EPSILON * FLT_EPSILON) = 2^47
constexpr std::uint32_t kComplexOneMag = 0x3F800000u;
constexpr std::uint32_t kComplexScaledOverflowMag = 0x677FFFFFu;  // (FLT_MAX / 2) / 2^47

[[nodiscard]] ULPGRAD_HD inline std::uint32_t complex_max_mag(float a, float b) noexcept {
    const std::uint32_t am = complex_magnitude(a);
    const std::uint32_t bm = complex_magnitude(b);
    return am > bm ? am : bm;
}

// (a_re + i a_im) / (b_re + i b_im): Smith on the bits with power-of-two prescaling.
ULPGRAD_HD inline void complex_div(float a_re, float a_im, float b_re, float b_im, float* out_re,
                                   float* out_im) noexcept {
    float nan_value = 0.0f;
    if (complex_first_nan(a_re, a_im, b_re, b_im, &nan_value)) {
        *out_re = nan_value;
        *out_im = nan_value;
        return;
    }
    const std::uint32_t c_mag = complex_magnitude(b_re);
    const std::uint32_t d_mag = complex_magnitude(b_im);
    if (c_mag == 0u && d_mag == 0u) {
        const float q = bit_pattern_to_float(0x7FC00000u);
        *out_re = q;
        *out_im = q;
        return;
    }
    if (d_mag == 0u) {
        *out_re = divide_ieee(a_re, b_re, 0);
        *out_im = divide_ieee(a_im, b_re, 0);
        return;
    }
    if (c_mag == 0u) {
        *out_re = divide_ieee(a_im, b_im, 0);
        *out_im = negate(divide_ieee(a_re, b_im, 0));
        return;
    }
    float a = a_re;
    float b = a_im;
    float c = b_re;
    float d = b_im;
    int scale_exp = 0;
    if (complex_max_mag(a, b) >= kComplexOverflowMag) {
        a = scale_value(a, -1);
        b = scale_value(b, -1);
        scale_exp += 1;
    }
    if (complex_max_mag(c, d) >= kComplexOverflowMag) {
        c = scale_value(c, -1);
        d = scale_value(d, -1);
        scale_exp -= 1;
    }
    if (complex_max_mag(a, b) <= kComplexUnderflowMag) {
        a = scale_value(a, kComplexPrescaleUp);
        b = scale_value(b, kComplexPrescaleUp);
        scale_exp -= kComplexPrescaleUp;
    }
    if (complex_max_mag(c, d) <= kComplexUnderflowMag) {
        c = scale_value(c, kComplexPrescaleUp);
        d = scale_value(d, kComplexPrescaleUp);
        scale_exp += kComplexPrescaleUp;
    }
    if (complex_max_mag(c, d) < kComplexOneMag &&
        complex_max_mag(a, b) < kComplexScaledOverflowMag) {
        a = scale_value(a, kComplexPrescaleUp);
        b = scale_value(b, kComplexPrescaleUp);
        c = scale_value(c, kComplexPrescaleUp);
        d = scale_value(d, kComplexPrescaleUp);
    }
    const bool branch_c = complex_magnitude(d) <= complex_magnitude(c);
    const float big = branch_c ? c : d;
    const float small = branch_c ? d : c;
    const float r = divide_ieee(small, big, 0);
    const float den = add_ieee(big, multiply_ieee(small, r, 0));
    float real = 0.0f;
    float imag = 0.0f;
    if (branch_c) {
        real = complex_smith_part(a, b, big, small, r, den);
        imag = complex_smith_part(b, negate(a), big, small, r, den);
    } else {
        real = complex_smith_part(b, a, big, small, r, den);
        imag = negate(complex_smith_part(a, negate(b), big, small, r, den));
    }
    *out_re = scale_value(real, scale_exp);
    *out_im = scale_value(imag, scale_exp);
}

}  // namespace detail
}  // namespace ulpgrad
