// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/detail/bits.h>
#include <ulpgrad/exp.h>
#include <ulpgrad/hypot.h>
#include <ulpgrad/inverse_trig.h>
#include <ulpgrad/log.h>
#include <ulpgrad/roots.h>
#include <ulpgrad/trig.h>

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

// True when the pattern is an infinity.
[[nodiscard]] ULPGRAD_HD inline bool complex_is_inf(float x) noexcept {
    return (float_to_bit_pattern(x) & 0x7FFFFFFFu) == 0x7F800000u;
}

// True when the pattern is finite: neither an infinity nor a NaN.
[[nodiscard]] ULPGRAD_HD inline bool complex_is_finite(float x) noexcept {
    return (float_to_bit_pattern(x) & 0x7FFFFFFFu) < 0x7F800000u;
}

[[nodiscard]] ULPGRAD_HD inline std::uint32_t complex_magnitude(float x) noexcept {
    return float_to_bit_pattern(x) & 0x7FFFFFFFu;
}

// Magnitude as a float; nvcc 12.8 lowers the plain mask to abs.ftz.f32 on sm_100 and sm_120.
[[nodiscard]] ULPGRAD_HD inline float complex_magnitude_float(float x) noexcept {
#ifdef __CUDA_ARCH__
    // ptx: the and.b32 must be an instruction; an empty asm leaves abs.ftz.f32 in place
    std::uint32_t bits = float_to_bit_pattern(x);
    asm("and.b32 %0, %0, 0x7fffffff;" : "+r"(bits));
    return bit_pattern_to_float(bits);
#else
    return bit_pattern_to_float(complex_magnitude(x));
#endif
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

// pi = hi + mid + lo in three float32 words (residual below 2^-74).
constexpr std::uint32_t kComplexPiHiBits = 0x40490FDBu;
constexpr std::uint32_t kComplexPiMidBits = 0xB3BBBD2Eu;
constexpr std::uint32_t kComplexPiLoBits = 0xA7772CEDu;
constexpr std::uint32_t kComplexPiOverTwoBits = 0x3FC90FDBu;
constexpr std::uint32_t kComplexPiOverTwoLoBits = 0xB33BBD2Eu;
constexpr std::uint32_t kComplexPiOverFourBits = 0x3F490FDBu;
constexpr std::uint32_t kComplexThreePiOverFourBits = 0x4016CBE4u;
constexpr std::uint32_t kComplexLn2Bits = 0x3F317218u;
constexpr std::uint32_t kComplexLog2eHiBits = 0x3FB8AA3Bu;
constexpr std::uint32_t kComplexLog2eLoBits = 0x32A57060u;

// a*b where a zero times an infinity is a signed zero instead of NaN.
[[nodiscard]] ULPGRAD_HD inline float complex_product(float a, float b) noexcept {
    if (complex_is_nan(a)) {
        return a;
    }
    if (complex_is_nan(b)) {
        return b;
    }
    const std::uint32_t ab = float_to_bit_pattern(a);
    const std::uint32_t bb = float_to_bit_pattern(b);
    const std::uint32_t am = ab & 0x7FFFFFFFu;
    const std::uint32_t bm = bb & 0x7FFFFFFFu;
    const std::uint32_t sign = (ab ^ bb) & 0x80000000u;
    if ((am == 0u && bm == 0x7F800000u) || (am == 0x7F800000u && bm == 0u)) {
        return bit_pattern_to_float(sign);
    }
    return multiply_ieee(a, b, 0);
}

// e * t where a zero t keeps its own signed pattern even when e is infinite.
[[nodiscard]] ULPGRAD_HD inline float complex_guard_zero(float e, float t) noexcept {
    if (complex_is_zero(t)) {
        return t;
    }
    return multiply_ieee(e, t, 0);
}

// +0 with the sign bit passed in.
[[nodiscard]] ULPGRAD_HD inline float complex_signed_zero(std::uint32_t sign) noexcept {
    return bit_pattern_to_float(sign & 0x80000000u);
}

// Canonical positive quiet NaN for every computed invalid result.
[[nodiscard]] ULPGRAD_HD inline float complex_positive_qnan() noexcept {
    return bit_pattern_to_float(0x7FC00000u);
}

// Floor log2 of a finite non-zero float, subnormal arguments included.
[[nodiscard]] ULPGRAD_HD inline int complex_exponent_of(float x) noexcept {
    const std::uint32_t magnitude = complex_magnitude(x);
    const std::uint32_t field = magnitude >> 23;
    if (field != 0u) {
        return static_cast<int>(field) - 127;
    }
    return significant_bits(magnitude) - 150;
}

// Unpack a finite non-zero float to a signed significand in [1, 2) and an exponent.
ULPGRAD_HD inline void complex_normalize(float x, float* mantissa, int* exponent) noexcept {
    const std::uint32_t bits = float_to_bit_pattern(x);
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    const std::uint32_t sign = bits & 0x80000000u;
    if (magnitude >= 0x00800000u) {
        *exponent = static_cast<int>(magnitude >> 23) - 127;
        *mantissa = bit_pattern_to_float(sign | 0x3F800000u | (magnitude & 0x007FFFFFu));
        return;
    }
    const int width = significant_bits(magnitude);
    *exponent = width - 150;
    const std::uint32_t fraction = (magnitude << (24 - width)) & 0x007FFFFFu;
    *mantissa = bit_pattern_to_float(sign | 0x3F800000u | fraction);
}

// A two-word float32 value hi + lo.
struct complex_double_double {
    float hi;
    float lo;
};

// Finite product a*b as a double-double, scaled on significands so no subnormal reaches the FMA.
[[nodiscard]] ULPGRAD_HD inline complex_double_double complex_two_prod(float a, float b) noexcept {
    const std::uint32_t ab = float_to_bit_pattern(a);
    const std::uint32_t bb = float_to_bit_pattern(b);
    if ((ab & 0x7FFFFFFFu) == 0u || (bb & 0x7FFFFFFFu) == 0u) {
        return {bit_pattern_to_float((ab ^ bb) & 0x80000000u), 0.0f};
    }
    float ma = 0.0f;
    float mb = 0.0f;
    int ea = 0;
    int eb = 0;
    complex_normalize(a, &ma, &ea);
    complex_normalize(b, &mb, &eb);
    float hi = 0.0f;
    float lo = 0.0f;
    two_prod(ma, mb, &hi, &lo);
    const int exponent = ea + eb;
    return {scale_value(hi, exponent), scale_value(lo, exponent)};
}

// Sum of two double-double pairs, scaled into the normal range before the EFTs run.
[[nodiscard]] ULPGRAD_HD inline complex_double_double complex_dd_add(
        complex_double_double x, complex_double_double y) noexcept {
    const std::uint32_t xh = complex_magnitude(x.hi);
    const std::uint32_t xl = complex_magnitude(x.lo);
    const std::uint32_t yh = complex_magnitude(y.hi);
    const std::uint32_t yl = complex_magnitude(y.lo);
    std::uint32_t maximum = xh;
    if (xl > maximum) {
        maximum = xl;
    }
    if (yh > maximum) {
        maximum = yh;
    }
    if (yl > maximum) {
        maximum = yl;
    }
    if (maximum == 0u) {
        return {add_ieee(x.hi, y.hi), 0.0f};
    }
    if (maximum >= 0x7F800000u) {
        return {add_ieee(x.hi, y.hi), add_ieee(x.lo, y.lo)};
    }
    // Put the largest component at 2^64 so every intermediate stays normal.
    const int shift = 64 - complex_exponent_of(bit_pattern_to_float(maximum));
    const float sxh = scale_value(x.hi, shift);
    const float sxl = scale_value(x.lo, shift);
    const float syh = scale_value(y.hi, shift);
    const float syl = scale_value(y.lo, shift);
    float high = 0.0f;
    float error1 = 0.0f;
    two_sum(sxh, syh, &high, &error1);
    float low_sum = 0.0f;
    float error2 = 0.0f;
    two_sum(sxl, syl, &low_sum, &error2);
    float combined = 0.0f;
    float error3 = 0.0f;
    two_sum(error1, low_sum, &combined, &error3);
    float high2 = 0.0f;
    float low1 = 0.0f;
    two_sum(high, combined, &high2, &low1);
    float rest = 0.0f;
    float dropped = 0.0f;
    two_sum(low1, error3, &rest, &dropped);
    float rest2 = 0.0f;
    float dropped2 = 0.0f;
    two_sum(rest, error2, &rest2, &dropped2);
    (void)dropped;
    (void)dropped2;
    float renormalized_hi = 0.0f;
    float renormalized_lo = 0.0f;
    two_sum(high2, rest2, &renormalized_hi, &renormalized_lo);
    return {scale_value(renormalized_hi, -shift), scale_value(renormalized_lo, -shift)};
}

// Sign flip of both words, on the bits.
[[nodiscard]] ULPGRAD_HD inline complex_double_double complex_dd_negate(
        complex_double_double x) noexcept {
    return {negate(x.hi), negate(x.lo)};
}

// 0.5 * log1p(s_hi + s_lo) in double-double, small-s branch kept linear.
[[nodiscard]] ULPGRAD_HD inline float complex_half_log1p_dd(float s_hi, float s_lo) noexcept {
    if (complex_magnitude(s_hi) < 0x33800000u) {
        return scale_value(add_ieee(s_hi, s_lo), -1);
    }
    const float log_hi = ulpgrad::log1p(s_hi);
    const float denominator = add_ieee(1.0f, s_hi);
    const float correction = divide_ieee(s_lo, denominator, 0);
    return scale_value(add_ieee(log_hi, correction), -1);
}

// (hi + lo)^2 as a double-double.
[[nodiscard]] ULPGRAD_HD inline complex_double_double complex_square_dd(float hi,
                                                                        float lo) noexcept {
    complex_double_double result = complex_two_prod(hi, hi);
    const complex_double_double cross = complex_two_prod(hi, lo);
    result = complex_dd_add(result, complex_dd_add(cross, cross));
    return complex_dd_add(result, complex_two_prod(lo, lo));
}

// L = log|(x, y)| with the near-unit branch in double-double; x, y not NaN.
[[nodiscard]] ULPGRAD_HD inline float complex_log_abs(float x, float y) noexcept {
    const std::uint32_t x_mag = complex_magnitude(x);
    const std::uint32_t y_mag = complex_magnitude(y);
    if (x_mag == 0u && y_mag == 0u) {
        return bit_pattern_to_float(0xFF800000u);
    }
    if (x_mag == 0x7F800000u || y_mag == 0x7F800000u) {
        return bit_pattern_to_float(0x7F800000u);
    }
    const std::uint32_t max_mag = x_mag > y_mag ? x_mag : y_mag;
    if (max_mag >= 0x3F000000u && max_mag <= 0x40000000u) {
        complex_double_double sum =
            complex_dd_add(complex_square_dd(x, 0.0f), complex_square_dd(y, 0.0f));
        sum = complex_dd_add(sum, {-1.0f, 0.0f});
        return complex_half_log1p_dd(sum.hi, sum.lo);
    }
    const float m = bit_pattern_to_float(max_mag);
    const float n = bit_pattern_to_float(x_mag < y_mag ? x_mag : y_mag);
    const float ratio = ratio_in_unit(n, m);
    const float r2 = multiply_ieee(ratio, ratio, 0);
    const float half_correction = scale_value(ulpgrad::log1p(r2), -1);
    return add_ieee(ulpgrad::log(m), half_correction);
}

// (L, theta) = log(x + i y); the first NaN input poisons both outputs.
ULPGRAD_HD inline void complex_log_impl(float x, float y, float* out_re, float* out_im) noexcept {
    if (complex_is_nan(x)) {
        *out_re = x;
        *out_im = x;
        return;
    }
    if (complex_is_nan(y)) {
        *out_re = y;
        *out_im = y;
        return;
    }
    *out_re = complex_log_abs(x, y);
    *out_im = ulpgrad::atan2(y, x);
}

// exp(x + i y): the infinite-y rows follow the C11 table deterministically.
ULPGRAD_HD inline void complex_exp_impl(float x, float y, float* out_re, float* out_im) noexcept {
    if (complex_is_nan(x)) {
        *out_re = x;
        *out_im = x;
        return;
    }
    if (complex_is_nan(y)) {
        *out_re = y;
        *out_im = y;
        return;
    }
    if (complex_is_inf(y)) {
        const std::uint32_t x_bits = float_to_bit_pattern(x);
        const std::uint32_t x_mag = x_bits & 0x7FFFFFFFu;
        const float q = complex_positive_qnan();
        if (x_mag == 0x7F800000u && (x_bits & 0x80000000u) == 0u) {
            *out_re = bit_pattern_to_float(0x7F800000u);
            *out_im = q;
            return;
        }
        if (x_mag == 0x7F800000u) {
            *out_re = complex_signed_zero(0u);
            *out_im = complex_signed_zero(float_to_bit_pattern(y));
            return;
        }
        *out_re = q;
        *out_im = q;
        return;
    }
    const float e = ulpgrad::exp(x);
    float sine = 0.0f;
    float cosine = 0.0f;
    ulpgrad::sincos(y, &sine, &cosine);
    *out_re = complex_guard_zero(e, cosine);
    *out_im = complex_guard_zero(e, sine);
}

// Principal square root on the right half-plane, normalised on the bits.
ULPGRAD_HD inline void complex_sqrt_impl(float x, float y, float* out_re, float* out_im) noexcept {
    if (complex_is_nan(x)) {
        *out_re = x;
        *out_im = x;
        return;
    }
    if (complex_is_nan(y)) {
        *out_re = y;
        *out_im = y;
        return;
    }
    const std::uint32_t x_bits = float_to_bit_pattern(x);
    const std::uint32_t y_bits = float_to_bit_pattern(y);
    const std::uint32_t x_mag = x_bits & 0x7FFFFFFFu;
    const std::uint32_t y_mag = y_bits & 0x7FFFFFFFu;
    if (y_mag == 0x7F800000u) {
        *out_re = bit_pattern_to_float(0x7F800000u);
        *out_im = bit_pattern_to_float(0x7F800000u | (y_bits & 0x80000000u));
        return;
    }
    if (x_mag == 0x7F800000u) {
        if ((x_bits & 0x80000000u) == 0u) {
            *out_re = bit_pattern_to_float(0x7F800000u);
            *out_im = complex_signed_zero(y_bits);
        } else {
            *out_re = complex_signed_zero(0u);
            *out_im = bit_pattern_to_float(0x7F800000u | (y_bits & 0x80000000u));
        }
        return;
    }
    if (x_mag == 0u && y_mag == 0u) {
        *out_re = complex_signed_zero(0u);
        *out_im = y;
        return;
    }
    const std::uint32_t max_mag = x_mag > y_mag ? x_mag : y_mag;
    const int exponent = complex_exponent_of(bit_pattern_to_float(max_mag));
    const int k = exponent / 2;
    const float xs = scale_value(x, -2 * k);
    const float ys = scale_value(y, -2 * k);
    const float u = ulpgrad::hypot(xs, ys);
    const float ax = complex_magnitude_float(xs);
    const float w = ulpgrad::sqrt(add_ieee(scale_value(u, -1), scale_value(ax, -1)));
    float re = 0.0f;
    float im = 0.0f;
    const std::uint32_t xs_bits = float_to_bit_pattern(xs);
    const bool negative_x =
        (xs_bits & 0x80000000u) != 0u && (xs_bits & 0x7FFFFFFFu) != 0u;
    const float two_w = add_ieee(w, w);
    const std::uint32_t ys_bits = float_to_bit_pattern(ys);
    const bool y_precision_lost =
        (ys_bits & 0x7FFFFFFFu) < 0x00800000u && y_mag != 0u;
    if (y_precision_lost) {
        const float scaled_two_w = scale_value(two_w, k);
        const float scaled_w = scale_value(w, k);
        if (!negative_x) {
            *out_re = scaled_w;
            *out_im = divide_ieee(y, scaled_two_w, 0);
        } else {
            *out_re = divide_ieee(complex_magnitude_float(y), scaled_two_w, 0);
            *out_im = bit_pattern_to_float(float_to_bit_pattern(scaled_w) |
                                           (y_bits & 0x80000000u));
        }
        return;
    }
    if (!negative_x) {
        re = w;
        im = divide_ieee(ys, two_w, 0);
    } else {
        re = divide_ieee(complex_magnitude_float(ys), two_w, 0);
        im = bit_pattern_to_float(float_to_bit_pattern(w) |
                                  (float_to_bit_pattern(ys) & 0x80000000u));
    }
    *out_re = scale_value(re, k);
    *out_im = scale_value(im, k);
}

// (sin(pi a), cos(pi a)): three-word pi, exact half-integers, tiny arguments to pi*a.
ULPGRAD_HD inline void complex_sin_cos_pi_real(float a, float* out_sin, float* out_cos) noexcept {
    const std::uint32_t bits = float_to_bit_pattern(a);
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    if (magnitude == 0u) {
        *out_sin = a;
        *out_cos = 1.0f;
        return;
    }
    int exponent = 0;
    std::uint32_t significand = 0u;
    if (magnitude >= 0x00800000u) {
        exponent = static_cast<int>(magnitude >> 23) - 127;
        significand = 0x00800000u | (magnitude & 0x007FFFFFu);
    } else {
        const int width = significant_bits(magnitude);
        exponent = width - 150;
        significand = magnitude << (24 - width);
    }
    if (exponent <= 22) {
        const int shift = 22 - exponent;
        if (shift >= 0 && shift <= 23) {
            const std::uint32_t mask = (1u << shift) - 1u;
            if ((significand & mask) == 0u && ((significand >> shift) & 1u) != 0u) {
                const std::uint32_t odd = significand >> shift;  // 2a
                const std::uint32_t k = (odd - 1u) >> 1;
                const bool flip = ((k & 1u) != 0u) ^ ((bits & 0x80000000u) != 0u);
                *out_sin = bit_pattern_to_float((flip ? 0x80000000u : 0u) | 0x3F800000u);
                *out_cos = complex_signed_zero(0u);
                return;
            }
        }
    }
    if (magnitude < 0x39000000u) {
        const float pi_hi = bit_pattern_to_float(kComplexPiHiBits);
        const float pi_mid = bit_pattern_to_float(kComplexPiMidBits);
        const float pi_lo = bit_pattern_to_float(kComplexPiLoBits);
        const float part_hi = multiply_ieee(a, pi_hi, 0);
        const float part_mid = multiply_ieee(a, pi_mid, 0);
        const float part_lo = multiply_ieee(a, pi_lo, 0);
        *out_sin = add_ieee(add_ieee(part_hi, part_mid), part_lo);
        *out_cos = 1.0f;
        return;
    }
    const float nf = round_to_nearest_even(a);
    const int ni = static_cast<int>(nf);
    const float f = a - nf;  // exact for |a| < 2^22
    const float pi_hi = bit_pattern_to_float(kComplexPiHiBits);
    const float pi_mid = bit_pattern_to_float(kComplexPiMidBits);
    const float pi_lo = bit_pattern_to_float(kComplexPiLoBits);
    float product_hi = 0.0f;
    float product_lo = 0.0f;
    two_prod(f, pi_hi, &product_hi, &product_lo);
    const float mid = ULPGRAD_FMA(f, pi_mid, 0.0f);
    const float tail = ULPGRAD_FMA(f, pi_lo, 0.0f);
    const float correction = add_ieee(mid, tail);
    float u_hi = 0.0f;
    float u_lo1 = 0.0f;
    two_sum(product_hi, correction, &u_hi, &u_lo1);
    const float u_lo = add_ieee(u_lo1, product_lo);
    float sine = 0.0f;
    float cosine = 0.0f;
    ulpgrad::sincos(u_hi, &sine, &cosine);
    const float sine_corrected = ULPGRAD_FMA(u_lo, cosine, sine);
    const float cosine_corrected = ULPGRAD_FMA(negate(u_lo), sine, cosine);
    if ((ni & 1) != 0) {
        *out_sin = negate(sine_corrected);
        *out_cos = negate(cosine_corrected);
    } else {
        *out_sin = sine_corrected;
        *out_cos = cosine_corrected;
    }
}

}  // namespace detail
}  // namespace ulpgrad
