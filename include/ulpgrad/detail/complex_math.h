// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/detail/bits.h>
#include <ulpgrad/detail/complex_ops.h>
#include <ulpgrad/detail/coefficients.h>
#include <ulpgrad/detail/pow_coefficients.h>
#include <ulpgrad/exp.h>
#include <ulpgrad/hyperbolic.h>
#include <ulpgrad/hypot.h>
#include <ulpgrad/inverse_hyperbolic.h>
#include <ulpgrad/inverse_trig.h>
#include <ulpgrad/log.h>
#include <ulpgrad/pow.h>
#include <ulpgrad/roots.h>
#include <ulpgrad/rsqrt.h>
#include <ulpgrad/sign.h>
#include <ulpgrad/tanh.h>
#include <ulpgrad/trig.h>

#include <cstdint>

namespace ulpgrad {
namespace detail {

// Exact float32 to double on the bits, subnormals and the non-finite patterns included.
[[nodiscard]] ULPGRAD_HD inline double complex_float_to_double(float x) noexcept {
    const std::uint32_t bits = float_to_bit_pattern(x);
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    if (magnitude == 0u) {
        return (bits & 0x80000000u) != 0u ? -0.0 : 0.0;
    }
    if (magnitude >= 0x7F800000u) {
        const std::uint64_t sign64 =
            (bits & 0x80000000u) != 0u ? 0x8000000000000000ull : 0ull;
        if (magnitude == 0x7F800000u) {
            return pow_double_from_bits(sign64 | 0x7FF0000000000000ull);
        }
        return pow_double_from_bits(sign64 | 0x7FF8000000000000ull);
    }
    const double value = pow_magnitude_to_double(magnitude);
    return (bits & 0x80000000u) != 0u ? -value : value;
}

// Double square root: sqrt on the device, std::sqrt on the host, both correctly rounded.
[[nodiscard]] ULPGRAD_HD inline double complex_square_root_double(double x) noexcept {
#ifdef __CUDA_ARCH__
    return ::sqrt(x);
#else
    return std::sqrt(x);
#endif
}

// Double to float32 RNE on the bits, signed zero and the subnormal grid included.
[[nodiscard]] ULPGRAD_HD inline std::uint32_t complex_round_double_to_float_bits(
        double value) noexcept {
    const std::uint64_t bits = pow_double_to_bits(value);
    const std::uint32_t sign = static_cast<std::uint32_t>(bits >> 32) & 0x80000000u;
    if ((bits & 0x7FFFFFFFFFFFFFFFull) == 0u) {
        return sign;
    }
    const double magnitude = (bits & 0x8000000000000000ull) != 0u ? -value : value;
    return sign | pow_round_to_float_bits(magnitude);
}

// Split a finite double into a float32 hi + lo pair for the near-unit logs.
ULPGRAD_HD inline void complex_split_double(double value, float* hi, float* lo) noexcept {
    *hi = bit_pattern_to_float(complex_round_double_to_float_bits(value));
    const double residual = value - complex_float_to_double(*hi);
    *lo = bit_pattern_to_float(complex_round_double_to_float_bits(residual));
}

// Double product whose zero keeps the XOR sign even though FMA(x, y, +0) cannot.
[[nodiscard]] ULPGRAD_HD inline double complex_product_double(double a, double b) noexcept {
    const std::uint64_t ab = pow_double_to_bits(a);
    const std::uint64_t bb = pow_double_to_bits(b);
    if ((ab & 0x7FFFFFFFFFFFFFFFull) == 0ull || (bb & 0x7FFFFFFFFFFFFFFFull) == 0ull) {
        return pow_double_from_bits((ab ^ bb) & 0x8000000000000000ull);
    }
    return ULPGRAD_FMA64(a, b, 0.0);
}

[[nodiscard]] ULPGRAD_HD inline double complex_double_log1p(double s) noexcept;
[[nodiscard]] ULPGRAD_HD inline double complex_log_double(double value) noexcept;

// asinh(t) in double: log1p series near zero, log of the surd above 0.5.
[[nodiscard]] ULPGRAD_HD inline double complex_asinh_double(double t) noexcept {
    if (t == 0.0) {
        return t;
    }
    const bool negative = t < 0.0;
    const double a = negative ? -t : t;
    double result = 0.0;
    if (a < 0.5) {
        const double root = complex_square_root_double(ULPGRAD_FMA64(a, a, 1.0));
        const double argument = a + (a * a) / (1.0 + root);
        result = complex_double_log1p(argument);
    } else {
        const double root = complex_square_root_double(ULPGRAD_FMA64(a, a, 1.0));
        result = complex_log_double(a + root);
    }
    return negative ? -result : result;
}

// Core of principal asin(x + i y) in double: sin(u), cos(u) >= 0, and |v|.
ULPGRAD_HD inline void complex_asin_core_double(double xd, double yd, double* out_sin,
                                                 double* out_cos, double* out_v) noexcept {
    const double x2 = ULPGRAD_FMA64(xd, xd, 0.0);
    const double y2 = ULPGRAD_FMA64(yd, yd, 0.0);
    const double xp1 = xd + 1.0;
    const double xm1 = xd - 1.0;
    const double a = complex_square_root_double(ULPGRAD_FMA64(xp1, xp1, y2));
    const double b = complex_square_root_double(ULPGRAD_FMA64(xm1, xm1, y2));
    const double sum_ab = a + b;
    double sin_u = sum_ab == 0.0 ? 0.0 : (2.0 * xd) / sum_ab;
    if (sin_u > 1.0) {
        sin_u = 1.0;
    } else if (sin_u < -1.0) {
        sin_u = -1.0;
    }
    const double b_term = x2 + y2 - 1.0;
    const double p = complex_square_root_double(ULPGRAD_FMA64(b_term, b_term, 4.0 * y2));
    const double a_term = x2 - y2 - 1.0;
    double m = 0.0;
    if (a_term >= 0.0) {
        const double denominator = p + a_term;
        m = denominator == 0.0 ? 0.0 : (4.0 * x2 * y2) / denominator;
    } else {
        m = p - a_term;
    }
    const double d = p + x2 + y2 + 1.0;
    double cos2 = d == 0.0 ? 0.0 : m / d;
    if (cos2 < 0.0) {
        cos2 = 0.0;
    }
    const double cos_u = complex_square_root_double(cos2);
    const double abs_y = yd < 0.0 ? -yd : yd;
    double v_magnitude = 0.0;
    if (cos_u > 0.0) {
        v_magnitude = complex_asinh_double(abs_y / cos_u);
    } else if (abs_y == 0.0) {
        const double ax = xd < 0.0 ? -xd : xd;
        if (ax > 1.0) {
            const double surd = complex_square_root_double((ax - 1.0) * (ax + 1.0));
            v_magnitude = complex_asinh_double(surd);
        }
    }
    *out_sin = sin_u;
    *out_cos = cos_u;
    *out_v = v_magnitude;
}

// ln(1 + s) in double for s in [-0.5, 1]: atanh series with |z| <= 1/3.
[[nodiscard]] ULPGRAD_HD inline double complex_double_log1p(double s) noexcept {
    const double z = s / (2.0 + s);
    const double z2 = ULPGRAD_FMA64(z, z, 0.0);
    double power = z;
    double sum = z;
    for (int k = 1; k <= 14; ++k) {
        power = ULPGRAD_FMA64(power, z2, 0.0);
        sum = ULPGRAD_FMA64(power, 1.0 / static_cast<double>(2 * k + 1), sum);
    }
    return sum + sum;
}

// ln of a positive finite double: mantissa log1p series plus e*ln2 in double.
[[nodiscard]] ULPGRAD_HD inline double complex_log_double(double value) noexcept {
    const std::uint64_t bits = pow_double_to_bits(value);
    const int exponent = static_cast<int>((bits >> 52) & 0x7FFu) - 1023;
    const double mantissa =
        pow_double_from_bits((1023ull << 52) | (bits & 0x000FFFFFFFFFFFFFull));
    const double log_m = complex_double_log1p(mantissa - 1.0);
    const double e = static_cast<double>(exponent);
    const double small = ULPGRAD_FMA64(e, pow_coeffs::ln2_lo, log_m);
    return ULPGRAD_FMA64(e, pow_coeffs::ln2_hi, small);
}

// ln|(x, y)| in double for finite non-zero inputs: no cancellation near |z| = 1.
[[nodiscard]] ULPGRAD_HD inline double complex_double_log_magnitude(float x, float y) noexcept {
    const double xd = complex_float_to_double(x);
    const double yd = complex_float_to_double(y);
    const double r2 = ULPGRAD_FMA64(xd, xd, ULPGRAD_FMA64(yd, yd, 0.0));
    if (r2 >= 0.5 && r2 <= 2.0) {
        return 0.5 * complex_double_log1p(r2 - 1.0);
    }
    return 0.5 * complex_log_double(r2);
}

// e^z in double for the P8 exponent range, coefficients from the pow line.
[[nodiscard]] ULPGRAD_HD inline double complex_exp_double(double z) noexcept {
    if (z > 709.0) {
        return pow_double_from_bits(0x7FF0000000000000ull);
    }
    if (z < -745.0) {
        return 0.0;
    }
    const int k = static_cast<int>(pow_round_to_integer(ULPGRAD_FMA64(z, pow_coeffs::inv_ln2, 0.0)));
    const double kd = static_cast<double>(k);
    double r = ULPGRAD_FMA64(-kd, pow_coeffs::ln2_hi, z);
    r = ULPGRAD_FMA64(-kd, pow_coeffs::ln2_lo, r);
    double p = pow_coeffs::c9;
    p = ULPGRAD_FMA64(p, r, pow_coeffs::c8);
    p = ULPGRAD_FMA64(p, r, pow_coeffs::c7);
    p = ULPGRAD_FMA64(p, r, pow_coeffs::c6);
    p = ULPGRAD_FMA64(p, r, pow_coeffs::c5);
    p = ULPGRAD_FMA64(p, r, pow_coeffs::c4);
    p = ULPGRAD_FMA64(p, r, pow_coeffs::c3);
    p = ULPGRAD_FMA64(p, r, pow_coeffs::c2);
    p = ULPGRAD_FMA64(p, r, pow_coeffs::c1);
    p = ULPGRAD_FMA64(p, r, pow_coeffs::c0);
    const double y = ULPGRAD_FMA64(r, p, 1.0);
    const std::uint64_t bits = pow_double_to_bits(y);
    const int field = static_cast<int>((bits >> 52) & 0x7FFu) + k;
    if (field >= 0x7FF) {
        return pow_double_from_bits(0x7FF0000000000000ull);
    }
    if (field <= 0) {
        return 0.0;
    }
    return pow_double_from_bits((bits & 0x000FFFFFFFFFFFFFull) |
                                (static_cast<std::uint64_t>(field) << 52));
}

// pi in double from the three float32 words.
[[nodiscard]] ULPGRAD_HD inline double complex_pi_double() noexcept {
    const double hi = complex_float_to_double(bit_pattern_to_float(kComplexPiHiBits));
    const double mid = complex_float_to_double(bit_pattern_to_float(kComplexPiMidBits));
    const double lo = complex_float_to_double(bit_pattern_to_float(kComplexPiLoBits));
    return hi + (mid + lo);
}

// atan series on |t| <= 0.5, 32 alternating terms (truncation below 1e-20).
[[nodiscard]] ULPGRAD_HD inline double complex_atan_series_double(double t) noexcept {
    const double t2 = ULPGRAD_FMA64(t, t, 0.0);
    double term = t;
    double sum = t;
    for (int k = 1; k <= 32; ++k) {
        term = ULPGRAD_FMA64(term, t2, 0.0);
        const double add = term / static_cast<double>(2 * k + 1);
        sum = ((k & 1) != 0) ? (sum - add) : (sum + add);
    }
    return sum;
}

// atan(|t|) in double with the pi/4 fold and the reciprocal above one.
[[nodiscard]] ULPGRAD_HD inline double complex_atan_double(double t) noexcept {
    const double pi = complex_pi_double();
    const double a = t < 0.0 ? -t : t;
    double result = 0.0;
    if (a > 1.0) {
        const double r = 1.0 / a;
        if (r > 0.5) {
            const double u = (r - 1.0) / (r + 1.0);
            result = 0.25 * pi + complex_atan_series_double(u);
        } else {
            result = complex_atan_series_double(r);
        }
        result = 0.5 * pi - result;
    } else if (a > 0.5) {
        const double u = (a - 1.0) / (a + 1.0);
        result = 0.25 * pi + complex_atan_series_double(u);
    } else {
        result = complex_atan_series_double(a);
    }
    return t < 0.0 ? -result : result;
}

// atan2(y, x) in double, signed zero and quadrant on the bits.
[[nodiscard]] ULPGRAD_HD inline double complex_atan2_double(double y, double x) noexcept {
    const double pi = complex_pi_double();
    const bool y_negative = (pow_double_to_bits(y) & 0x8000000000000000ull) != 0ull;
    const bool x_negative = (pow_double_to_bits(x) & 0x8000000000000000ull) != 0ull;
    if (y == 0.0) {
        if (x_negative) {
            return y_negative ? -pi : pi;
        }
        return y_negative ? -0.0 : 0.0;
    }
    if (x == 0.0) {
        return y_negative ? -0.5 * pi : 0.5 * pi;
    }
    const double ay = y < 0.0 ? -y : y;
    const double ax = x < 0.0 ? -x : x;
    double angle = 0.0;
    if (ay <= ax) {
        angle = complex_atan_double(ay / ax);
    } else {
        angle = 0.5 * pi - complex_atan_double(ax / ay);
    }
    if (x_negative) {
        angle = pi - angle;
    }
    return y < 0.0 ? -angle : angle;
}

// Round magnitude * factor to float32 with zero and infinity guards kept.
[[nodiscard]] ULPGRAD_HD inline float complex_scaled_product(double magnitude,
                                                              float factor) noexcept {
    if (complex_is_nan(factor)) {
        return factor;
    }
    if (complex_is_zero(factor)) {
        return factor;
    }
    if (magnitude == 0.0) {
        return complex_signed_zero(float_to_bit_pattern(factor) & 0x80000000u);
    }
    const double product = magnitude * complex_float_to_double(factor);
    return bit_pattern_to_float(complex_round_double_to_float_bits(product));
}

// Round magnitude * factor (both double) to float32, keeping signed zeros.
[[nodiscard]] ULPGRAD_HD inline float complex_scaled_product_double(double magnitude,
                                                                     double factor) noexcept {
    if (factor == 0.0 || magnitude == 0.0) {
        const std::uint64_t bits = pow_double_to_bits(factor);
        return complex_signed_zero(static_cast<std::uint32_t>(bits >> 32) & 0x80000000u);
    }
    return bit_pattern_to_float(complex_round_double_to_float_bits(magnitude * factor));
}

// 0.25 * ln(num/den) with num = den + 4y and q = 4y/den: log1p near q = 0.
[[nodiscard]] ULPGRAD_HD inline float complex_quarter_log_ratio(double num, double den,
                                                                  double q) noexcept {
    if (q == 0.0) {
        return 0.0f;
    }
    const double abs_q = q < 0.0 ? -q : q;
    if (abs_q <= 0x1p-25) {
        const double quarter = q * 0.25;
        return bit_pattern_to_float(complex_round_double_to_float_bits(quarter));
    }
    if (abs_q < 0.5) {
        const float qf = bit_pattern_to_float(complex_round_double_to_float_bits(q));
        return scale_value(ulpgrad::log1p(qf), -2);
    }
    const double log_ratio = complex_log_double(num) - complex_log_double(den);
    return bit_pattern_to_float(complex_round_double_to_float_bits(log_ratio * 0.25));
}

// Re(atan(x + i y)) = 0.5*atan2(2x, 1 - x^2 - y^2), arguments scaled together.
[[nodiscard]] ULPGRAD_HD inline float complex_atan_real_part(float x, float y) noexcept {
    const double xd = complex_float_to_double(x);
    const double yd = complex_float_to_double(y);
    const double two_x = xd + xd;  // exact
    const double d = ULPGRAD_FMA64(-yd, yd, ULPGRAD_FMA64(-xd, xd, 1.0));
    const double ax = two_x < 0.0 ? -two_x : two_x;
    const double ad = d < 0.0 ? -d : d;
    const double maximum = ax > ad ? ax : ad;
    if (maximum == 0.0) {
        return 0.0f;
    }
    const std::uint64_t mb = pow_double_to_bits(maximum);
    const int em = static_cast<int>((mb >> 52) & 0x7FFu) - 1023;
    const double scale = pow_double_from_bits(static_cast<std::uint64_t>(1023 - em) << 52);
    const float fy = bit_pattern_to_float(
        complex_round_double_to_float_bits(ULPGRAD_FMA64(two_x, scale, 0.0)));
    const float fx = bit_pattern_to_float(
        complex_round_double_to_float_bits(ULPGRAD_FMA64(d, scale, 0.0)));
    return scale_value(ulpgrad::atan2(fy, fx), -1);
}

// Im(atan(x + i y)) = 0.25*ln(((1+y)^2 + x^2) / ((1-y)^2 + x^2)).
[[nodiscard]] ULPGRAD_HD inline float complex_atan_imag_part(float x, float y) noexcept {
    const double xd = complex_float_to_double(x);
    const double yd = complex_float_to_double(y);
    const double x2 = ULPGRAD_FMA64(xd, xd, 0.0);
    const double plus = 1.0 + yd;
    const double minus = 1.0 - yd;
    const double num = ULPGRAD_FMA64(plus, plus, x2);
    const double den = ULPGRAD_FMA64(minus, minus, x2);
    const double q = (yd * 4.0) / den;
    return complex_quarter_log_ratio(num, den, q);
}

// Re(atanh(x + i y)) = 0.25*ln(((1+x)^2 + y^2) / ((1-x)^2 + y^2)).
[[nodiscard]] ULPGRAD_HD inline float complex_atanh_real_part(float x, float y) noexcept {
    const double xd = complex_float_to_double(x);
    const double yd = complex_float_to_double(y);
    const double y2 = ULPGRAD_FMA64(yd, yd, 0.0);
    const double plus = 1.0 + xd;
    const double minus = 1.0 - xd;
    const double num = ULPGRAD_FMA64(plus, plus, y2);
    const double den = ULPGRAD_FMA64(minus, minus, y2);
    const double q = (xd * 4.0) / den;
    return complex_quarter_log_ratio(num, den, q);
}

// Log scale by log2(e) or log10(e) in hi + lo, signed zeros and infinities kept.
[[nodiscard]] ULPGRAD_HD inline float complex_scale_log(float v, float hi, float lo) noexcept {
    if (complex_is_zero(v) || complex_is_inf(v) || complex_is_nan(v)) {
        if (complex_is_inf(v)) {
            return multiply_ieee(v, hi, 0);
        }
        return v;
    }
    const float total = add_ieee(multiply_ieee(v, hi, 0), multiply_ieee(v, lo, 0));
    if (complex_is_zero(total)) {
        return complex_signed_zero(float_to_bit_pattern(v) & 0x80000000u);
    }
    return total;
}

// log2(x + i y); the first NaN input poisons both outputs.
ULPGRAD_HD inline void complex_log2_impl(float x, float y, float* out_re, float* out_im) noexcept {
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
    float L = 0.0f;
    float theta = 0.0f;
    complex_log_impl(x, y, &L, &theta);
    const float hi = bit_pattern_to_float(kComplexLog2eHiBits);
    const float lo = bit_pattern_to_float(kComplexLog2eLoBits);
    *out_re = complex_scale_log(L, hi, lo);
    *out_im = complex_scale_log(theta, hi, lo);
}

// log10(x + i y); the first NaN input poisons both outputs.
ULPGRAD_HD inline void complex_log10_impl(float x, float y, float* out_re,
                                          float* out_im) noexcept {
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
    float L = 0.0f;
    float theta = 0.0f;
    complex_log_impl(x, y, &L, &theta);
    *out_re = complex_scale_log(L, log10_coeffs::log10_e_hi, log10_coeffs::log10_e_lo);
    *out_im =
        complex_scale_log(theta, log10_coeffs::log10_e_hi, log10_coeffs::log10_e_lo);
}

// 1 / (x + i y): the division table over the principal square root.
ULPGRAD_HD inline void complex_rsqrt_impl(float x, float y, float* out_re,
                                          float* out_im) noexcept {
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
    if (complex_is_zero(x) && complex_is_zero(y)) {
        *out_re = bit_pattern_to_float(0x7F800000u);
        *out_im = complex_signed_zero(0u);
        return;
    }
    float sr = 0.0f;
    float si = 0.0f;
    complex_sqrt_impl(x, y, &sr, &si);
    complex_div(1.0f, 0.0f, sr, si, out_re, out_im);
}

// Negate a real component unless it is a NaN, whose canonical pattern stays positive.
[[nodiscard]] ULPGRAD_HD inline float complex_negate_unless_nan(float x) noexcept {
    return complex_is_nan(x) ? x : negate(x);
}

// sin, cos of a complex on the bits: shared sincos table for the four outputs.
ULPGRAD_HD inline void complex_sincos_impl(float x, float y, float* sin_re, float* sin_im,
                                           float* cos_re, float* cos_im) noexcept {
    if (complex_is_nan(x)) {
        *sin_re = x;
        *sin_im = x;
        *cos_re = x;
        *cos_im = x;
        return;
    }
    if (complex_is_nan(y)) {
        *sin_re = y;
        *sin_im = y;
        *cos_re = y;
        *cos_im = y;
        return;
    }
    const std::uint32_t x_bits = float_to_bit_pattern(x);
    const std::uint32_t y_bits = float_to_bit_pattern(y);
    const std::uint32_t x_mag = x_bits & 0x7FFFFFFFu;
    const std::uint32_t y_mag = y_bits & 0x7FFFFFFFu;
    const std::uint32_t sign = 0x80000000u;
    if (x_mag == 0x7F800000u) {
        const float q = complex_positive_qnan();
        if (y_mag == 0u) {
            *sin_re = q;
            *sin_im = y;
            *cos_re = q;
            *cos_im = complex_signed_zero((x_bits ^ y_bits ^ sign) & sign);
            return;
        }
        if (y_mag == 0x7F800000u) {
            *sin_re = q;
            *sin_im = bit_pattern_to_float(0x7F800000u | (y_bits & sign));
            *cos_re = bit_pattern_to_float(0x7F800000u);
            *cos_im = q;
            return;
        }
        *sin_re = q;
        *sin_im = q;
        *cos_re = q;
        *cos_im = q;
        return;
    }
    float sx = 0.0f;
    float cx = 0.0f;
    ulpgrad::sincos(x, &sx, &cx);
    const float sh = ulpgrad::sinh(y);
    const float ch = ulpgrad::cosh(y);
    *sin_re = complex_product(sx, ch);
    *sin_im = complex_product(cx, sh);
    *cos_re = complex_product(cx, ch);
    *cos_im = complex_negate_unless_nan(complex_product(sx, sh));
}

// sin(x + i y).
ULPGRAD_HD inline void complex_sin_impl(float x, float y, float* out_re, float* out_im) noexcept {
    float unused_re = 0.0f;
    float unused_im = 0.0f;
    complex_sincos_impl(x, y, out_re, out_im, &unused_re, &unused_im);
}

// cos(x + i y).
ULPGRAD_HD inline void complex_cos_impl(float x, float y, float* out_re, float* out_im) noexcept {
    float unused_re = 0.0f;
    float unused_im = 0.0f;
    complex_sincos_impl(x, y, &unused_re, &unused_im, out_re, out_im);
}

// tan(x + i y): C11 infinity rows, y = +-0 axis, overflow, then the stable fraction.
ULPGRAD_HD inline void complex_tan_impl(float x, float y, float* out_re, float* out_im) noexcept {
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
    const std::uint32_t sign = 0x80000000u;
    const float q = complex_positive_qnan();
    if (x_mag == 0x7F800000u) {
        if (y_mag == 0x7F800000u) {
            *out_re = complex_signed_zero(x_bits & sign);
            *out_im = bit_pattern_to_float(0x3F800000u | (y_bits & sign));
        } else {
            *out_re = q;
            *out_im = q;
        }
        return;
    }
    float sx = 0.0f;
    float cx = 0.0f;
    ulpgrad::sincos(x, &sx, &cx);
    if (y_mag == 0x7F800000u) {
        *out_re = complex_signed_zero((float_to_bit_pattern(sx) ^ float_to_bit_pattern(cx)) & sign);
        *out_im = bit_pattern_to_float(0x3F800000u | (y_bits & sign));
        return;
    }
    if (y_mag == 0u) {
        *out_re = divide_ieee(sx, cx, 0);
        *out_im = y;
        return;
    }
    const float sh = ulpgrad::sinh(y);
    const float ch = ulpgrad::cosh(y);
    if (complex_is_inf(sh) || complex_is_inf(ch)) {
        *out_re = complex_signed_zero((float_to_bit_pattern(sx) ^ float_to_bit_pattern(cx)) & sign);
        *out_im = bit_pattern_to_float(0x3F800000u | (y_bits & sign));
        return;
    }
    const double sxd = complex_float_to_double(sx);
    const double cxd = complex_float_to_double(cx);
    const double shd = complex_float_to_double(sh);
    const double chd = complex_float_to_double(ch);
    const double cx2 = ULPGRAD_FMA64(cxd, cxd, 0.0);
    const double sh2 = ULPGRAD_FMA64(shd, shd, 0.0);
    const double den = cx2 + sh2;
    const double real_num = complex_product_double(sxd, cxd);
    const double imag_num = complex_product_double(shd, chd);
    *out_re = bit_pattern_to_float(complex_round_double_to_float_bits(real_num / den));
    *out_im = bit_pattern_to_float(complex_round_double_to_float_bits(imag_num / den));
}

// sinh(x + i y): C11 infinity rows, then the product table.
ULPGRAD_HD inline void complex_sinh_impl(float x, float y, float* out_re, float* out_im) noexcept {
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
    const std::uint32_t sign = 0x80000000u;
    const float q = complex_positive_qnan();
    if (x_mag == 0u && y_mag == 0x7F800000u) {
        *out_re = x;
        *out_im = q;
        return;
    }
    if (x_mag == 0x7F800000u) {
        if (y_mag == 0x7F800000u) {
            *out_re = bit_pattern_to_float(0x7F800000u | (x_bits & sign));
            *out_im = q;
            return;
        }
        if (y_mag == 0u) {
            *out_re = bit_pattern_to_float(0x7F800000u | (x_bits & sign));
            *out_im = complex_signed_zero(y_bits);
            return;
        }
        float sy = 0.0f;
        float cy = 0.0f;
        ulpgrad::sincos(y, &sy, &cy);
        *out_re = bit_pattern_to_float(
            (0x7F800000u | ((x_bits ^ float_to_bit_pattern(cy)) & sign)));
        *out_im = bit_pattern_to_float(
            (0x7F800000u | (float_to_bit_pattern(sy) & sign)));
        return;
    }
    if (y_mag == 0x7F800000u) {
        *out_re = q;
        *out_im = q;
        return;
    }
    float sy = 0.0f;
    float cy = 0.0f;
    ulpgrad::sincos(y, &sy, &cy);
    const float sh = ulpgrad::sinh(x);
    const float ch = ulpgrad::cosh(x);
    if (complex_is_inf(sh) || complex_is_inf(ch)) {
        if (y_mag != 0u) {
            *out_re = bit_pattern_to_float(
                (0x7F800000u | ((x_bits ^ float_to_bit_pattern(cy)) & sign)));
            *out_im = bit_pattern_to_float(
                (0x7F800000u | (float_to_bit_pattern(sy) & sign)));
            return;
        }
    }
    *out_re = complex_product(sh, cy);
    *out_im = complex_product(ch, sy);
}

// cosh(x + i y): C11 infinity rows, then the product table.
ULPGRAD_HD inline void complex_cosh_impl(float x, float y, float* out_re, float* out_im) noexcept {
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
    const std::uint32_t sign = 0x80000000u;
    const float q = complex_positive_qnan();
    if (x_mag == 0u && y_mag == 0x7F800000u) {
        *out_re = q;
        *out_im = complex_signed_zero((x_bits ^ y_bits) & sign);
        return;
    }
    if (x_mag == 0x7F800000u) {
        if (y_mag == 0x7F800000u) {
            *out_re = bit_pattern_to_float(0x7F800000u);
            *out_im = q;
            return;
        }
        if (y_mag == 0u) {
            *out_re = bit_pattern_to_float(0x7F800000u);
            *out_im = complex_signed_zero((x_bits ^ y_bits) & sign);
            return;
        }
        float sy = 0.0f;
        float cy = 0.0f;
        ulpgrad::sincos(y, &sy, &cy);
        *out_re = bit_pattern_to_float(
            (0x7F800000u | (float_to_bit_pattern(cy) & sign)));
        *out_im = bit_pattern_to_float(
            (0x7F800000u | ((x_bits ^ float_to_bit_pattern(sy)) & sign)));
        return;
    }
    if (y_mag == 0x7F800000u) {
        *out_re = q;
        *out_im = q;
        return;
    }
    if (x_mag == 0u) {
        float sy = 0.0f;
        float cy = 0.0f;
        ulpgrad::sincos(y, &sy, &cy);
        *out_re = cy;
        *out_im = complex_signed_zero((x_bits ^ float_to_bit_pattern(sy)) & sign);
        return;
    }
    float sy = 0.0f;
    float cy = 0.0f;
    ulpgrad::sincos(y, &sy, &cy);
    const float sh = ulpgrad::sinh(x);
    const float ch = ulpgrad::cosh(x);
    if (complex_is_inf(sh) || complex_is_inf(ch)) {
        if (y_mag != 0u) {
            *out_re = bit_pattern_to_float(
                (0x7F800000u | (float_to_bit_pattern(cy) & sign)));
            *out_im = bit_pattern_to_float(
                (0x7F800000u | ((x_bits ^ float_to_bit_pattern(sy)) & sign)));
            return;
        }
    }
    *out_re = complex_product(ch, cy);
    *out_im = complex_product(sh, sy);
}

// tanh(x + i y): C11 infinity rows, overflow, y = +-0 axis, then the stable fraction.
ULPGRAD_HD inline void complex_tanh_impl(float x, float y, float* out_re,
                                         float* out_im) noexcept {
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
    const std::uint32_t sign = 0x80000000u;
    const float q = complex_positive_qnan();
    if (x_mag == 0x7F800000u) {
        *out_re = bit_pattern_to_float(0x3F800000u | (x_bits & sign));
        if (y_mag == 0x7F800000u) {
            *out_im = complex_signed_zero(y_bits);
            return;
        }
        float sy = 0.0f;
        float cy = 0.0f;
        ulpgrad::sincos(y, &sy, &cy);
        *out_im = complex_signed_zero((float_to_bit_pattern(sy) ^ float_to_bit_pattern(cy)) &
                                      sign);
        return;
    }
    if (y_mag == 0x7F800000u) {
        *out_re = q;
        *out_im = q;
        return;
    }
    const float sh = ulpgrad::sinh(x);
    const float ch = ulpgrad::cosh(x);
    if (complex_is_inf(sh) || complex_is_inf(ch)) {
        float sy = 0.0f;
        float cy = 0.0f;
        ulpgrad::sincos(y, &sy, &cy);
        *out_re = bit_pattern_to_float(0x3F800000u | (x_bits & sign));
        *out_im = complex_signed_zero((float_to_bit_pattern(sy) ^ float_to_bit_pattern(cy)) &
                                      sign);
        return;
    }
    if (y_mag == 0u) {
        *out_re = divide_ieee(sh, ch, 0);
        *out_im = y;
        return;
    }
    float sy = 0.0f;
    float cy = 0.0f;
    ulpgrad::sincos(y, &sy, &cy);
    const double shd = complex_float_to_double(sh);
    const double chd = complex_float_to_double(ch);
    const double syd = complex_float_to_double(sy);
    const double cyd = complex_float_to_double(cy);
    const double cy2 = ULPGRAD_FMA64(cyd, cyd, 0.0);
    const double sh2 = ULPGRAD_FMA64(shd, shd, 0.0);
    const double den = cy2 + sh2;
    const double real_num = complex_product_double(shd, chd);
    const double imag_num = complex_product_double(syd, cyd);
    *out_re = bit_pattern_to_float(complex_round_double_to_float_bits(real_num / den));
    *out_im = bit_pattern_to_float(complex_round_double_to_float_bits(imag_num / den));
}

// asin(x + i y): C11 rows first, then the double-core branch on finite non-zero inputs.
ULPGRAD_HD inline void complex_asin_impl(float x, float y, float* out_re,
                                         float* out_im) noexcept {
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
    const std::uint32_t sign = 0x80000000u;
    if (y_mag == 0u) {
        if (x_mag <= 0x3F800000u) {
            *out_re = ulpgrad::asin(x);
            *out_im = y;
            return;
        }
        const float ac = ulpgrad::acosh(bit_pattern_to_float(x_mag));
        *out_re = bit_pattern_to_float(kComplexPiOverTwoBits | (x_bits & sign));
        *out_im = bit_pattern_to_float(float_to_bit_pattern(ac) | (y_bits & sign));
        return;
    }
    if (x_mag == 0u) {
        *out_re = x;
        *out_im = ulpgrad::asinh(y);
        return;
    }
    if (y_mag == 0x7F800000u) {
        if (x_mag == 0x7F800000u) {
            *out_re = bit_pattern_to_float(kComplexPiOverFourBits | (x_bits & sign));
        } else {
            *out_re = complex_signed_zero(x_bits);
        }
        *out_im = bit_pattern_to_float(0x7F800000u | (y_bits & sign));
        return;
    }
    if (x_mag == 0x7F800000u) {
        *out_re = bit_pattern_to_float(kComplexPiOverTwoBits | (x_bits & sign));
        *out_im = bit_pattern_to_float(0x7F800000u | (y_bits & sign));
        return;
    }
    double sin_u = 0.0;
    double cos_u = 0.0;
    double v_magnitude = 0.0;
    complex_asin_core_double(complex_float_to_double(x), complex_float_to_double(y), &sin_u,
                             &cos_u, &v_magnitude);
    const double u = complex_atan2_double(sin_u, cos_u);
    const double signed_v = (y_bits & sign) != 0u ? -v_magnitude : v_magnitude;
    *out_re = bit_pattern_to_float(complex_round_double_to_float_bits(u));
    *out_im = bit_pattern_to_float(complex_round_double_to_float_bits(signed_v));
}

// acos(x + i y): C11 rows first, then the double-core branch on finite non-zero inputs.
ULPGRAD_HD inline void complex_acos_impl(float x, float y, float* out_re,
                                         float* out_im) noexcept {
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
    const std::uint32_t sign = 0x80000000u;
    if (y_mag == 0x7F800000u) {
        std::uint32_t re_bits = kComplexPiOverTwoBits;
        if (x_mag == 0x7F800000u) {
            re_bits = (x_bits & sign) != 0u ? kComplexThreePiOverFourBits
                                            : kComplexPiOverFourBits;
        }
        *out_re = bit_pattern_to_float(re_bits);
        *out_im = bit_pattern_to_float(0x7F800000u | ((y_bits ^ sign) & sign));
        return;
    }
    if (y_mag == 0u) {
        if (x_mag <= 0x3F800000u) {
            *out_re = ulpgrad::acos(x);
            *out_im = negate(y);
            return;
        }
        const float ac = ulpgrad::acosh(bit_pattern_to_float(x_mag));
        const float signed_ac = bit_pattern_to_float(float_to_bit_pattern(ac) | (y_bits & sign));
        *out_re = (x_bits & sign) != 0u ? bit_pattern_to_float(kComplexPiHiBits)
                                        : complex_signed_zero(0u);
        *out_im = negate(signed_ac);
        return;
    }
    if (x_mag == 0x7F800000u) {
        *out_re = (x_bits & sign) != 0u ? bit_pattern_to_float(kComplexPiHiBits)
                                        : complex_signed_zero(0u);
        *out_im = bit_pattern_to_float(0x7F800000u | ((y_bits ^ sign) & sign));
        return;
    }
    if (x_mag == 0u) {
        *out_re = bit_pattern_to_float(kComplexPiOverTwoBits);
        *out_im = negate(ulpgrad::asinh(y));
        return;
    }
    double sin_u = 0.0;
    double cos_u = 0.0;
    double v_magnitude = 0.0;
    complex_asin_core_double(complex_float_to_double(x), complex_float_to_double(y), &sin_u,
                             &cos_u, &v_magnitude);
    const double real_part = complex_atan2_double(cos_u, sin_u);
    const double v_signed = (y_bits & sign) != 0u ? -v_magnitude : v_magnitude;
    *out_re = bit_pattern_to_float(complex_round_double_to_float_bits(real_part));
    *out_im = bit_pattern_to_float(complex_round_double_to_float_bits(-v_signed));
}

// atan(x + i y): C11 rows (Re = copysign(pi/2, x)), then the stable scalar parts.
ULPGRAD_HD inline void complex_atan_impl(float x, float y, float* out_re,
                                         float* out_im) noexcept {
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
    const std::uint32_t sign = 0x80000000u;
    if (y_mag == 0u) {
        *out_re = ulpgrad::atan(x);
        *out_im = y;
        return;
    }
    if (x_mag == 0u) {
        if (y_mag < 0x3F800000u) {
            *out_re = x;
            *out_im = ulpgrad::atanh(y);
            return;
        }
        if (y_mag == 0x3F800000u) {
            *out_re = x;
            *out_im = bit_pattern_to_float(0x7F800000u | (y_bits & sign));
            return;
        }
        *out_re = bit_pattern_to_float(kComplexPiOverTwoBits | (x_bits & sign));
        if (y_mag == 0x7F800000u) {
            *out_im = complex_signed_zero(y_bits);
            return;
        }
        const float denom = add_ieee(bit_pattern_to_float(y_mag), -1.0f);
        const float ratio = divide_ieee(2.0f, denom, 0);
        const float half = scale_value(ulpgrad::log1p(ratio), -1);
        *out_im = bit_pattern_to_float(float_to_bit_pattern(half) | (y_bits & sign));
        return;
    }
    if (x_mag == 0x7F800000u || y_mag == 0x7F800000u) {
        *out_re = bit_pattern_to_float(kComplexPiOverTwoBits | (x_bits & sign));
        *out_im = complex_signed_zero(y_bits);
        return;
    }
    *out_re = complex_atan_real_part(x, y);
    *out_im = complex_atan_imag_part(x, y);
}

// atanh(x + i y): axis rows, double scalar modulus, two atan2 for the phase.
ULPGRAD_HD inline void complex_atanh_impl(float x, float y, float* out_re,
                                          float* out_im) noexcept {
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
    if (y_mag == 0u) {
        if (x_mag < 0x3F800000u) {
            *out_re = ulpgrad::atanh(x);
            *out_im = y;
            return;
        }
        if (x_mag == 0x3F800000u) {
            *out_re = bit_pattern_to_float(0x7F800000u | (x_bits & 0x80000000u));
            *out_im = y;
            return;
        }
        float half = 0.0f;
        if (x_mag != 0x7F800000u) {
            const float denom = add_ieee(bit_pattern_to_float(x_mag), -1.0f);
            const float ratio = divide_ieee(2.0f, denom, 0);
            half = scale_value(ulpgrad::log1p(ratio), -1);
        }
        *out_re = bit_pattern_to_float(float_to_bit_pattern(half) | (x_bits & 0x80000000u));
        const std::uint32_t sign_im = y_bits & 0x80000000u;
        *out_im = bit_pattern_to_float(kComplexPiOverTwoBits | sign_im);
        return;
    }
    if (x_mag == 0u) {
        *out_re = x;
        *out_im = ulpgrad::atan(y);
        return;
    }
    if (x_mag == 0x7F800000u) {
        *out_re = complex_signed_zero(x_bits);
        *out_im = bit_pattern_to_float(kComplexPiOverTwoBits | (y_bits & 0x80000000u));
        return;
    }
    if (y_mag == 0x7F800000u) {
        *out_re = complex_signed_zero(x_bits);
        *out_im = bit_pattern_to_float(kComplexPiOverTwoBits | (y_bits & 0x80000000u));
        return;
    }
    *out_re = complex_atanh_real_part(x, y);
    const float t1 = ulpgrad::atan2(y, add_ieee(1.0f, x));
    const float t2 = ulpgrad::atan2(y, add_ieee(1.0f, negate(x)));
    *out_im = scale_value(add_ieee(t1, t2), -1);
}

// asinh on the closed right half-plane (x > 0 or +inf), y not zero.
ULPGRAD_HD inline void complex_asinh_positive_impl(float x, float y, float* out_re,
                                                   float* out_im) noexcept {
    if (complex_max_mag(x, y) >= 0x7F800000u) {
        float L = 0.0f;
        float theta = 0.0f;
        complex_log_impl(x, y, &L, &theta);
        *out_re = add_ieee(L, bit_pattern_to_float(kComplexLn2Bits));
        *out_im = theta;
        return;
    }
    const double xd = complex_float_to_double(x);
    const double yd = complex_float_to_double(y);
    double sin_u = 0.0;
    double cos_u = 0.0;
    double v_magnitude = 0.0;
    complex_asin_core_double(-yd, xd, &sin_u, &cos_u, &v_magnitude);
    const double u = complex_atan2_double(sin_u, cos_u);
    *out_re = bit_pattern_to_float(complex_round_double_to_float_bits(v_magnitude));
    *out_im = bit_pattern_to_float(complex_round_double_to_float_bits(-u));
}

// asinh(x + i y): C11 infinity rows, odd negative finite, then the positive core.
ULPGRAD_HD inline void complex_asinh_impl(float x, float y, float* out_re,
                                          float* out_im) noexcept {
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
    const std::uint32_t sign = 0x80000000u;
    if (y_mag == 0u) {
        *out_re = ulpgrad::asinh(x);
        *out_im = y;
        return;
    }
    if (x_mag == 0u) {
        if (y_mag <= 0x3F800000u) {
            *out_re = x;
            *out_im = ulpgrad::asin(y);
            return;
        }
        const float ac = ulpgrad::acosh(bit_pattern_to_float(y_mag));
        *out_re = bit_pattern_to_float(float_to_bit_pattern(ac) | (x_bits & sign));
        *out_im = bit_pattern_to_float(kComplexPiOverTwoBits | (y_bits & sign));
        return;
    }
    if (y_mag == 0x7F800000u) {
        *out_re = bit_pattern_to_float(0x7F800000u | (x_bits & sign));
        const std::uint32_t im_bits = x_mag == 0x7F800000u ? kComplexPiOverFourBits
                                                           : kComplexPiOverTwoBits;
        *out_im = bit_pattern_to_float(im_bits | (y_bits & sign));
        return;
    }
    if (x_mag == 0x7F800000u) {
        *out_re = bit_pattern_to_float(0x7F800000u | (x_bits & sign));
        *out_im = complex_signed_zero(y_bits);
        return;
    }
    if ((x_bits & sign) != 0u) {
        float nr = 0.0f;
        float ni = 0.0f;
        complex_asinh_positive_impl(negate(x), negate(y), &nr, &ni);
        *out_re = negate(nr);
        *out_im = negate(ni);
        return;
    }
    complex_asinh_positive_impl(x, y, out_re, out_im);
}

// acosh on the closed right half-plane (x > 0 or +inf), y not zero.
ULPGRAD_HD inline void complex_acosh_positive_impl(float x, float y, float* out_re,
                                                   float* out_im) noexcept {
    if (complex_max_mag(x, y) >= 0x7F800000u) {
        float L = 0.0f;
        float theta = 0.0f;
        complex_log_impl(x, y, &L, &theta);
        *out_re = add_ieee(L, bit_pattern_to_float(kComplexLn2Bits));
        *out_im = theta;
        return;
    }
    const double xd = complex_float_to_double(x);
    const double yd = complex_float_to_double(y);
    double sin_u = 0.0;
    double cos_u = 0.0;
    double v_magnitude = 0.0;
    complex_asin_core_double(xd, yd, &sin_u, &cos_u, &v_magnitude);
    const double acos_real = complex_atan2_double(cos_u, sin_u);
    const double signed_imag = yd < 0.0 ? -acos_real : acos_real;
    *out_re = bit_pattern_to_float(complex_round_double_to_float_bits(v_magnitude));
    *out_im = bit_pattern_to_float(complex_round_double_to_float_bits(signed_imag));
}

// acosh(x + i y): C11 rows first, then the right/left half-plane formulas.
ULPGRAD_HD inline void complex_acosh_impl(float x, float y, float* out_re,
                                          float* out_im) noexcept {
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
    const std::uint32_t sign = 0x80000000u;
    if (y_mag == 0u) {
        if ((x_bits & sign) == 0u && x_mag >= 0x3F800000u) {
            *out_re = ulpgrad::acosh(x);
            *out_im = y;
            return;
        }
        if (x_mag <= 0x3F800000u) {
            *out_re = complex_signed_zero(0u);
            const float ac = ulpgrad::acos(x);
            *out_im = bit_pattern_to_float(float_to_bit_pattern(ac) | (y_bits & sign));
            return;
        }
        *out_re = ulpgrad::acosh(bit_pattern_to_float(x_mag));
        *out_im = bit_pattern_to_float(kComplexPiHiBits | (y_bits & sign));
        return;
    }
    if (y_mag == 0x7F800000u) {
        std::uint32_t im_bits = kComplexPiOverTwoBits;
        if (x_mag == 0x7F800000u) {
            im_bits = (x_bits & sign) != 0u ? kComplexThreePiOverFourBits
                                            : kComplexPiOverFourBits;
        }
        *out_re = bit_pattern_to_float(0x7F800000u);
        *out_im = bit_pattern_to_float(im_bits | (y_bits & sign));
        return;
    }
    if (x_mag == 0u) {
        *out_re = ulpgrad::asinh(bit_pattern_to_float(y_mag));
        *out_im = bit_pattern_to_float(kComplexPiOverTwoBits | (y_bits & sign));
        return;
    }
    if (x_mag == 0x7F800000u) {
        *out_re = bit_pattern_to_float(0x7F800000u);
        if ((x_bits & sign) == 0u) {
            *out_im = complex_signed_zero(y_bits);
        } else {
            *out_im = bit_pattern_to_float(kComplexPiHiBits | (y_bits & sign));
        }
        return;
    }
    if ((x_bits & sign) == 0u) {
        complex_acosh_positive_impl(x, y, out_re, out_im);
        return;
    }
    float rpos = 0.0f;
    float ipos = 0.0f;
    complex_acosh_positive_impl(negate(x), negate(y), &rpos, &ipos);
    const std::uint32_t sign_y = y_bits & sign;
    const float pi_hi = bit_pattern_to_float(kComplexPiHiBits ^ sign_y);
    const float pi_lo = bit_pattern_to_float(kComplexPiMidBits ^ sign_y);
    *out_re = rpos;
    *out_im = add_ieee(add_ieee(ipos, pi_hi), pi_lo);
}

// Rescale a power block so its largest finite component stays in [2^-60, 2^60].
struct complex_pow_block {
    float re;
    float im;
    int exponent;
};

constexpr int kComplexPowExponentCap = 100000;

// Clamp an accumulated power-of-two exponent so scale_value cannot overflow int.
[[nodiscard]] ULPGRAD_HD inline int complex_clamp_exponent(int e) noexcept {
    if (e > kComplexPowExponentCap) {
        return kComplexPowExponentCap;
    }
    if (e < -kComplexPowExponentCap) {
        return -kComplexPowExponentCap;
    }
    return e;
}

// Bring a block's largest finite component back into [2^-60, 2^60], on the bits.
[[nodiscard]] ULPGRAD_HD inline complex_pow_block complex_pow_normalize(
        complex_pow_block v) noexcept {
    while (true) {
        const std::uint32_t max_mag = complex_max_mag(v.re, v.im);
        if (max_mag == 0u || max_mag >= 0x7F800000u) {
            return v;
        }
        if (max_mag >= 0x5D800000u) {  // >= 2^60
            v.re = scale_value(v.re, -64);
            v.im = scale_value(v.im, -64);
            v.exponent = complex_clamp_exponent(v.exponent + 64);
            continue;
        }
        if (max_mag <= 0x21800000u) {  // <= 2^-60
            v.re = scale_value(v.re, 64);
            v.im = scale_value(v.im, 64);
            v.exponent = complex_clamp_exponent(v.exponent - 64);
            continue;
        }
        return v;
    }
}

// Canonical positive qNaN for every computed invalid P5 component.
[[nodiscard]] ULPGRAD_HD inline float complex_canonical_positive_nan(float v) noexcept {
    return complex_is_nan(v) ? complex_positive_qnan() : v;
}

// Multiply two blocks through the C1 complex product and keep their exponents.
[[nodiscard]] ULPGRAD_HD inline complex_pow_block complex_pow_block_mul(
        complex_pow_block a, complex_pow_block b) noexcept {
    complex_pow_block result{0.0f, 0.0f, 0};
    complex_mul(a.re, a.im, b.re, b.im, &result.re, &result.im);
    result.re = complex_canonical_positive_nan(result.re);
    result.im = complex_canonical_positive_nan(result.im);
    result.exponent = complex_clamp_exponent(a.exponent + b.exponent);
    return complex_pow_normalize(result);
}

// Complex power with the P1-P8 rule order: NaN/zero early rules, integer powers,
// real-base rules, then the general double-double exponent and phase path.
ULPGRAD_HD inline void complex_pow_impl(float x, float y, float a, float b, float* out_re,
                                        float* out_im) noexcept {
    const std::uint32_t x_bits = float_to_bit_pattern(x);
    const std::uint32_t y_bits = float_to_bit_pattern(y);
    const std::uint32_t a_bits = float_to_bit_pattern(a);
    const std::uint32_t b_bits = float_to_bit_pattern(b);
    const std::uint32_t x_mag = x_bits & 0x7FFFFFFFu;
    const std::uint32_t y_mag = y_bits & 0x7FFFFFFFu;
    const std::uint32_t a_mag = a_bits & 0x7FFFFFFFu;
    const std::uint32_t b_mag = b_bits & 0x7FFFFFFFu;
    const std::uint32_t sign = 0x80000000u;
    // P1: w = +-0 +- i0 gives 1 + 0i even for a NaN base.
    if (a_mag == 0u && b_mag == 0u) {
        *out_re = 1.0f;
        *out_im = complex_signed_zero(0u);
        return;
    }
    // P2: z = 1 +- i0 gives 1 + 0i even for a NaN or infinite exponent.
    if (x_bits == 0x3F800000u && y_mag == 0u) {
        *out_re = 1.0f;
        *out_im = complex_signed_zero(0u);
        return;
    }
    // P3: any NaN input poisons both components with the first payload.
    float nan_value = 0.0f;
    if (complex_first_nan(x, y, a, b, &nan_value)) {
        *out_re = nan_value;
        *out_im = nan_value;
        return;
    }
    // P4: a zero base.
    if (x_mag == 0u && y_mag == 0u) {
        if (b_mag == 0u) {
            if ((a_bits & sign) == 0u) {
                *out_re = complex_signed_zero(0u);
                *out_im = complex_signed_zero(0u);
            } else {
                *out_re = bit_pattern_to_float(0x7F800000u);
                *out_im = complex_signed_zero(0u);
            }
            return;
        }
        const float q = bit_pattern_to_float(0x7FC00000u);
        *out_re = q;
        *out_im = q;
        return;
    }
    // P5: w real finite integer, exponentiation by squaring with block rescaling.
    if (b_mag == 0u && pow_is_integer_bits(a_bits)) {
        float base_re = x;
        float base_im = y;
        if ((a_bits & sign) != 0u) {
            complex_div(1.0f, 0.0f, x, y, &base_re, &base_im);
            base_re = complex_canonical_positive_nan(base_re);
            base_im = complex_canonical_positive_nan(base_im);
        }
        const int exponent_field = static_cast<int>(a_mag >> 23) - 127;
        const std::uint32_t significand = (a_mag & 0x007FFFFFu) | 0x00800000u;
        int shift = 0;
        std::uint32_t mantissa = 0u;
        if (exponent_field >= 23) {
            shift = exponent_field - 23;
            mantissa = significand;
        } else {
            mantissa = significand >> (23 - exponent_field);
        }
        int bit_length = 0;
        for (std::uint32_t probe = mantissa; probe != 0u; probe >>= 1) {
            ++bit_length;
        }
        complex_pow_block accumulator{1.0f, 0.0f, 0};
        complex_pow_block base{base_re, base_im, 0};
        base = complex_pow_normalize(base);
        const int total_bits = shift + bit_length;
        for (int position = 0; position < total_bits; ++position) {
            const bool set =
                position >= shift &&
                ((mantissa >> (position - shift)) & 1u) != 0u;
            if (set) {
                accumulator = complex_pow_block_mul(accumulator, base);
            }
            if (position + 1 < total_bits) {
                base = complex_pow_block_mul(base, base);
            }
        }
        *out_re = scale_value(accumulator.re, accumulator.exponent);
        *out_im = scale_value(accumulator.im, accumulator.exponent);
        return;
    }
    // P6: z real, w real finite non-integer.
    if (y_mag == 0u && b_mag == 0u && a_mag < 0x7F800000u) {
        const float magnitude = bit_pattern_to_float(x_mag);
        const float r = ulpgrad::pow(magnitude, a);
        if ((x_bits & sign) == 0u) {
            *out_re = r;
            *out_im = complex_signed_zero((y_bits ^ a_bits) & sign);
            return;
        }
        float sine = 0.0f;
        float cosine = 0.0f;
        complex_sin_cos_pi_real(a, &sine, &cosine);
        if ((y_bits & sign) != 0u) {
            sine = negate(sine);
        }
        *out_re = complex_guard_zero(r, cosine);
        *out_im = complex_guard_zero(r, sine);
        return;
    }
    // P7: z real positive finite or +inf, w real +-inf.
    if (y_mag == 0u && b_mag == 0u && a_mag == 0x7F800000u && (x_bits & sign) == 0u &&
        x_mag != 0u) {
        *out_re = ulpgrad::pow(x, a);
        *out_im = complex_signed_zero((y_bits ^ a_bits) & sign);
        return;
    }
    // P8: general path.
    const float L = complex_log_abs(x, y);
    const bool negative_real = (x_bits & sign) != 0u && y_mag == 0u;
    float theta_float = 0.0f;
    if (negative_real) {
        const std::uint32_t sign_y = y_bits & sign;
        theta_float = bit_pattern_to_float(kComplexPiHiBits ^ sign_y);
    } else {
        theta_float = ulpgrad::atan2(y, x);
    }
    const bool direct = complex_is_inf(L) || complex_is_inf(a) || complex_is_inf(b) ||
                        complex_max_mag(a, b) >= 0x7B000000u;  // 2^119
    if (direct) {
        const float A = add_ieee(multiply_ieee(a, L, 0),
                                 complex_negate_unless_nan(multiply_ieee(b, theta_float, 0)));
        const float B = add_ieee(multiply_ieee(a, theta_float, 0), multiply_ieee(b, L, 0));
        const float e = ulpgrad::exp(A);
        float sine = 0.0f;
        float cosine = 0.0f;
        ulpgrad::sincos(B, &sine, &cosine);
        *out_re = complex_guard_zero(e, cosine);
        *out_im = complex_guard_zero(e, sine);
        return;
    }
    const double ad = complex_float_to_double(a);
    const double bd = complex_float_to_double(b);
    const double xd = complex_float_to_double(x);
    const double yd = complex_float_to_double(y);
    const double Ld = complex_double_log_magnitude(x, y);
    double theta_d = complex_atan2_double(yd, xd);
    if (negative_real) {
        const double pi_value = complex_pi_double();
        theta_d = (y_bits & sign) != 0u ? -pi_value : pi_value;
    }
    const double product_b_theta = ULPGRAD_FMA64(bd, theta_d, 0.0);
    const double product_b_L = ULPGRAD_FMA64(bd, Ld, 0.0);
    const double A_d = ULPGRAD_FMA64(ad, Ld, -product_b_theta);
    const double B_d = ULPGRAD_FMA64(ad, theta_d, product_b_L);
    const double magnitude = complex_exp_double(A_d);
    const double abs_b = B_d < 0.0 ? -B_d : B_d;
    if (abs_b < 0x1p-8) {
        // Small phase: float32 hi + lo would quantise a subnormal B on its coarse grid.
        const double b2 = ULPGRAD_FMA64(B_d, B_d, 0.0);
        const double sin_tail =
            ULPGRAD_FMA64(b2, ULPGRAD_FMA64(b2, 1.0 / 362880.0, -1.0 / 5040.0), 1.0 / 120.0);
        const double sin_series =
            ULPGRAD_FMA64(b2, ULPGRAD_FMA64(b2, sin_tail, -1.0 / 6.0), 1.0);
        const double cos_series =
            ULPGRAD_FMA64(b2, ULPGRAD_FMA64(b2, 1.0 / 40320.0, -1.0 / 720.0), 1.0 / 24.0);
        const double sine = ULPGRAD_FMA64(B_d, sin_series, 0.0);
        const double cosine = ULPGRAD_FMA64(b2, ULPGRAD_FMA64(b2, cos_series, -0.5), 1.0);
        *out_re = complex_scaled_product_double(magnitude, cosine);
        *out_im = complex_scaled_product_double(magnitude, sine);
        return;
    }
    float B_hi = 0.0f;
    float B_lo = 0.0f;
    complex_split_double(B_d, &B_hi, &B_lo);
    float s1 = 0.0f;
    float c1 = 0.0f;
    float s2 = 0.0f;
    float c2 = 0.0f;
    ulpgrad::sincos(B_hi, &s1, &c1);
    ulpgrad::sincos(B_lo, &s2, &c2);
    const float cB = add_ieee(multiply_ieee(c1, c2, 0), negate(multiply_ieee(s1, s2, 0)));
    const float sB = add_ieee(multiply_ieee(s1, c2, 0), multiply_ieee(c1, s2, 0));
    *out_re = complex_scaled_product(magnitude, cB);
    *out_im = complex_scaled_product(magnitude, sB);
}

}  // namespace detail
}  // namespace ulpgrad
