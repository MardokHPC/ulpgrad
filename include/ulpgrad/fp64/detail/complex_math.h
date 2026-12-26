// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/fp64/detail/complex_ops.h>
#include <ulpgrad/fp64/detail/coefficients64.h>
#include <ulpgrad/fp64/detail/fp64_bits.h>
#include <ulpgrad/fp64/exp.h>
#include <ulpgrad/fp64/hyperbolic.h>
#include <ulpgrad/fp64/inverse_hyperbolic.h>
#include <ulpgrad/fp64/inverse_trig.h>
#include <ulpgrad/fp64/log.h>
#include <ulpgrad/fp64/pow.h>
#include <ulpgrad/fp64/roots.h>
#include <ulpgrad/fp64/rsqrt.h>
#include <ulpgrad/fp64/trig.h>

#include <cstdint>

namespace ulpgrad {
namespace fp64 {
namespace detail {

// pi, pi/2, pi/4 and 3pi/4 on the binary64 patterns, and their exact double-double forms.
constexpr std::uint64_t kComplex64PiBits = 0x400921FB54442D18ull;
constexpr std::uint64_t kComplex64Pi2Bits = 0x3FF921FB54442D18ull;
constexpr std::uint64_t kComplex64Pi4Bits = 0x3FE921FB54442D18ull;
constexpr std::uint64_t kComplex64ThreePi4Bits = 0x4002D97C7F3321D2ull;
constexpr std::uint64_t kComplex64LargeMag = 0x41D0000000000000ull;   // 2^30
constexpr std::uint64_t kComplex64PowHugeMag = 0x43B0000000000000ull; // 2^60
constexpr std::uint64_t kComplex64PowLargeMag = 0x5F30000000000000ull; // 2^500
constexpr std::uint64_t kComplex64PowSmallMag = 0x20B0000000000000ull; // 2^-500
constexpr std::uint64_t kComplex64PowNonIntegerMag = 0x4330000000000000ull; // 2^52
constexpr int kComplex64PowRescale = 512;
constexpr int kComplex64PowExponentCap = 10000;

[[nodiscard]] ULPGRAD_HD inline DoubleDouble complex_dd_pi() noexcept {
    return DoubleDouble{inverse_trig_coeffs::pi_hi, inverse_trig_coeffs::pi_lo};
}

[[nodiscard]] ULPGRAD_HD inline DoubleDouble complex_dd_pi2() noexcept {
    return DoubleDouble{inverse_trig_coeffs::pi_over_two_hi,
                        inverse_trig_coeffs::pi_over_two_lo};
}

[[nodiscard]] ULPGRAD_HD inline DoubleDouble complex_dd_pi4() noexcept {
    return DoubleDouble{inverse_trig_coeffs::pi_over_four_hi,
                        inverse_trig_coeffs::pi_over_four_lo};
}

[[nodiscard]] ULPGRAD_HD inline DoubleDouble complex_dd_three_pi4() noexcept {
    return dd_add(complex_dd_pi2(), complex_dd_pi4());
}

[[nodiscard]] ULPGRAD_HD inline DoubleDouble complex_dd_ln2() noexcept {
    return DoubleDouble{bit_pattern_to_double(0x3FE62E42FEFA39EFull),
                        bit_pattern_to_double(0x3C7ABC9E3B39803Full)};
}

[[nodiscard]] ULPGRAD_HD inline DoubleDouble complex_dd_log2e() noexcept {
    return DoubleDouble{log2_coeffs::log2_e_hi, log2_coeffs::log2_e_lo};
}

[[nodiscard]] ULPGRAD_HD inline DoubleDouble complex_dd_log10e() noexcept {
    return DoubleDouble{log10_coeffs::log10_e_hi, log10_coeffs::log10_e_lo};
}

[[nodiscard]] ULPGRAD_HD inline DoubleDouble complex_dd_make(double x) noexcept {
    return DoubleDouble{x, 0.0};
}

[[nodiscard]] ULPGRAD_HD inline DoubleDouble complex_dd_negate(DoubleDouble d) noexcept {
    return DoubleDouble{complex_negate(d.hi), complex_negate(d.lo)};
}

[[nodiscard]] ULPGRAD_HD inline std::uint64_t complex_dd_bits_abs(double x) noexcept {
    return double_to_bit_pattern(x) & 0x7FFFFFFFFFFFFFFFull;
}

[[nodiscard]] ULPGRAD_HD inline DoubleDouble complex_dd_abs(DoubleDouble d) noexcept {
    if (d.hi < 0.0 || (d.hi == 0.0 && d.lo < 0.0)) {
        return complex_dd_negate(d);
    }
    return d;
}

[[nodiscard]] ULPGRAD_HD inline DoubleDouble complex_dd_scale(DoubleDouble d, int k) noexcept {
    return DoubleDouble{complex_scale_value(d.hi, k), complex_scale_value(d.lo, k)};
}

// Exact product as a double-double; -0 keeps the sign of a zero product.
[[nodiscard]] ULPGRAD_HD inline DoubleDouble complex_two_prod(double a, double b) noexcept {
    const double hi = ULPGRAD_FMA64(a, b, -0.0);
    const double lo = ULPGRAD_FMA64(a, b, -hi);
    return DoubleDouble{hi, lo};
}

[[nodiscard]] ULPGRAD_HD inline DoubleDouble complex_dd_add_double(DoubleDouble a,
                                                                    double b) noexcept {
    return dd_add(a, DoubleDouble{b, 0.0});
}

[[nodiscard]] ULPGRAD_HD inline DoubleDouble complex_dd_mul_double(DoubleDouble a,
                                                                    double b) noexcept {
    return dd_mul(a, DoubleDouble{b, 0.0});
}

[[nodiscard]] ULPGRAD_HD inline DoubleDouble complex_dd_div(DoubleDouble a,
                                                             DoubleDouble b) noexcept {
    const double q0 = a.hi / b.hi;
    DoubleDouble r = dd_add(a, complex_dd_negate(complex_dd_mul_double(b, q0)));
    const double q1 = r.hi / b.hi;
    const TwoSumResult out = two_sum(q0, q1);
    return DoubleDouble{out.sum, out.error};
}

[[nodiscard]] ULPGRAD_HD inline DoubleDouble complex_dd_div_double(DoubleDouble a,
                                                                    double b) noexcept {
    return complex_dd_div(a, DoubleDouble{b, 0.0});
}

[[nodiscard]] ULPGRAD_HD inline double complex_dd_to_double(DoubleDouble d) noexcept {
    return d.hi + d.lo;
}

// Square root of a non-negative double-double in the normal range.
[[nodiscard]] ULPGRAD_HD inline DoubleDouble complex_dd_sqrt(DoubleDouble a) noexcept {
    if (complex_is_zero(a.hi)) {
        if (!(a.lo > 0.0)) {
            return DoubleDouble{0.0, 0.0};
        }
        const double s = fp64::sqrt(a.lo);
        return DoubleDouble{s, 0.0};
    }
    const double s0 = fp64::sqrt(a.hi);
    const double residual = ULPGRAD_FMA64(-s0, s0, a.hi) + a.lo;
    const double s1 = residual / (2.0 * s0);
    const TwoSumResult out = two_sum(s0, s1);
    return DoubleDouble{out.sum, out.error};
}

[[nodiscard]] ULPGRAD_HD inline bool complex_dd_lt(DoubleDouble a, DoubleDouble b) noexcept {
    return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo);
}

[[nodiscard]] ULPGRAD_HD inline bool complex_dd_le(DoubleDouble a, DoubleDouble b) noexcept {
    return a.hi < b.hi || (a.hi == b.hi && a.lo <= b.lo);
}

[[nodiscard]] ULPGRAD_HD inline bool complex_dd_gt_double(DoubleDouble a,
                                                           double b) noexcept {
    return a.hi > b || (a.hi == b && a.lo > 0.0);
}

[[nodiscard]] ULPGRAD_HD inline bool complex_dd_nonneg(DoubleDouble a) noexcept {
    return a.hi > 0.0 || (a.hi == 0.0 && a.lo >= 0.0);
}

// 1/d as a double-double for a small positive integer d: exacter than a double constant.
[[nodiscard]] ULPGRAD_HD inline DoubleDouble complex_dd_reciprocal(double d) noexcept {
    const double hi = 1.0 / d;
    const double residual = ULPGRAD_FMA64(hi, d, -1.0);
    const double lo = -residual / d;
    return DoubleDouble{hi, lo};
}

// ln(1 + s) in double-double: atanh series, |z| <= 1/3 for the callers' range.
[[nodiscard]] ULPGRAD_HD inline DoubleDouble complex_dd_log1p(DoubleDouble s) noexcept {
    const DoubleDouble two_plus_s = dd_add(s, DoubleDouble{2.0, 0.0});
    const DoubleDouble z = complex_dd_div(s, two_plus_s);
    const DoubleDouble z2 = dd_mul(z, z);
    DoubleDouble power = z;
    DoubleDouble sum = z;
    for (int k = 1; k <= 48; ++k) {
        power = dd_mul(power, z2);
        sum = dd_add(sum, dd_mul(power, complex_dd_reciprocal(static_cast<double>(2 * k + 1))));
    }
    return complex_dd_mul_double(sum, 2.0);
}

// ln(v) in double-double for a positive value: exponent split on the bits.
[[nodiscard]] ULPGRAD_HD inline DoubleDouble complex_dd_log_positive(DoubleDouble v) noexcept {
    const int k = complex_exponent_of(v.hi);
    const DoubleDouble m = complex_dd_scale(v, -k);
    const DoubleDouble t = dd_add(m, DoubleDouble{-1.0, 0.0});
    const DoubleDouble log_m = complex_dd_log1p(t);
    if (k == 0) {
        return log_m;
    }
    const DoubleDouble term =
        dd_mul(DoubleDouble{static_cast<double>(k), 0.0}, complex_dd_ln2());
    return dd_add(log_m, term);
}

// atan series on |u| <= 0.5, 64 alternating terms in double-double.
[[nodiscard]] ULPGRAD_HD inline DoubleDouble complex_dd_atan_series(
        DoubleDouble u) noexcept {
    const DoubleDouble u2 = dd_mul(u, u);
    DoubleDouble power = u;
    DoubleDouble sum = u;
    for (int k = 1; k <= 64; ++k) {
        power = dd_mul(power, u2);
        DoubleDouble coefficient = complex_dd_reciprocal(static_cast<double>(2 * k + 1));
        if ((k & 1) != 0) {
            coefficient = complex_dd_negate(coefficient);
        }
        sum = dd_add(sum, dd_mul(power, coefficient));
    }
    return sum;
}

// atan(t) for t in [0, 1]: fold above 1/2 around pi/4, then the alternating series.
[[nodiscard]] ULPGRAD_HD inline DoubleDouble complex_dd_atan_unit(DoubleDouble t) noexcept {
    if (complex_dd_gt_double(t, 0.5)) {
        const DoubleDouble numerator = dd_add(t, DoubleDouble{-1.0, 0.0});
        const DoubleDouble denominator = dd_add(t, DoubleDouble{1.0, 0.0});
        const DoubleDouble u = complex_dd_div(numerator, denominator);
        return dd_add(complex_dd_pi4(), complex_dd_atan_series(u));
    }
    return complex_dd_atan_series(t);
}

// atan2(y, x) in double-double: cases on the bits first, then the folded series.
[[nodiscard]] ULPGRAD_HD inline DoubleDouble complex_dd_atan2(DoubleDouble y,
                                                               DoubleDouble x) noexcept {
    const bool y_negative =
        (double_to_bit_pattern(y.hi) & 0x8000000000000000ull) != 0ull;
    const bool x_negative =
        (double_to_bit_pattern(x.hi) & 0x8000000000000000ull) != 0ull;
    if (complex_is_zero(y.hi) && complex_is_zero(y.lo)) {
        if (x_negative) {
            return y_negative ? complex_dd_negate(complex_dd_pi()) : complex_dd_pi();
        }
        return DoubleDouble{complex_signed_zero(y_negative ? 0x8000000000000000ull : 0ull),
                            0.0};
    }
    const DoubleDouble ay = complex_dd_abs(y);
    const DoubleDouble ax = complex_dd_abs(x);
    DoubleDouble angle{0.0, 0.0};
    if (complex_dd_le(ay, ax)) {
        const DoubleDouble t = complex_dd_div(ay, ax);
        angle = complex_dd_atan_unit(t);
    } else {
        const DoubleDouble t = complex_dd_div(ax, ay);
        angle = dd_add(complex_dd_pi2(),
                       complex_dd_negate(complex_dd_atan_unit(t)));
    }
    if (x_negative) {
        angle = dd_add(complex_dd_pi(), complex_dd_negate(angle));
    }
    if (y_negative) {
        angle = complex_dd_negate(angle);
    }
    return angle;
}

// ln|(x, y)| in double-double: axes through log_to_pair, interior with c = e + k/2.
[[nodiscard]] ULPGRAD_HD inline DoubleDouble complex_log_magnitude_dd(double x,
                                                                      double y) noexcept {
    const std::uint64_t x_bits = double_to_bit_pattern(x);
    const std::uint64_t y_bits = double_to_bit_pattern(y);
    const std::uint64_t x_mag = x_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t y_mag = y_bits & 0x7FFFFFFFFFFFFFFFull;
    if (x_mag >= 0x7FF0000000000000ull || y_mag >= 0x7FF0000000000000ull) {
        if (complex_is_inf(x) || complex_is_inf(y)) {
            return DoubleDouble{bit_pattern_to_double(0x7FF0000000000000ull), 0.0};
        }
    }
    if (complex_is_zero(x) && complex_is_zero(y)) {
        return DoubleDouble{bit_pattern_to_double(0xFFF0000000000000ull), 0.0};
    }
    if (complex_is_zero(x)) {
        return log_to_pair(y_mag);
    }
    if (complex_is_zero(y)) {
        return log_to_pair(x_mag);
    }
    const double max_value = bit_pattern_to_double(x_mag > y_mag ? x_mag : y_mag);
    const int e = complex_exponent_of(max_value);
    const double xs = complex_scale_value(x, -e);
    const double ys = complex_scale_value(y, -e);
    const DoubleDouble r2 =
        dd_add(complex_two_prod(xs, xs), complex_two_prod(ys, ys));
    int k = complex_exponent_of(r2.hi);
    if (k < 0) {
        k = 0;
    } else if (k > 2) {
        k = 2;
    }
    const DoubleDouble m = complex_dd_scale(r2, -k);
    const DoubleDouble t = dd_add(m, DoubleDouble{-1.0, 0.0});
    const DoubleDouble log_m = complex_dd_log1p(t);
    const DoubleDouble half = complex_dd_scale(log_m, -1);
    const double c = static_cast<double>(e) + 0.5 * static_cast<double>(k);
    if (c == 0.0) {
        return half;
    }
    const DoubleDouble term = dd_mul(DoubleDouble{c, 0.0}, complex_dd_ln2());
    return dd_add(half, term);
}

// L = log|(x, y)| for log: axes use the scalar log, the interior the double-double.
[[nodiscard]] ULPGRAD_HD inline double complex_log_abs(double x, double y) noexcept {
    const bool x_zero = complex_is_zero(x);
    const bool y_zero = complex_is_zero(y);
    if (x_zero && y_zero) {
        return bit_pattern_to_double(0xFFF0000000000000ull);
    }
    if (complex_is_inf(x) || complex_is_inf(y)) {
        return bit_pattern_to_double(0x7FF0000000000000ull);
    }
    if (x_zero) {
        return fp64::log(bit_pattern_to_double(complex_magnitude(y)));
    }
    if (y_zero) {
        return fp64::log(bit_pattern_to_double(complex_magnitude(x)));
    }
    return complex_dd_to_double(complex_log_magnitude_dd(x, y));
}

// Parity of a double that represents a finite integer.
[[nodiscard]] ULPGRAD_HD inline bool complex_integer_parity(double n) noexcept {
    const std::uint64_t bits = double_to_bit_pattern(n) & 0x7FFFFFFFFFFFFFFFull;
    if (bits == 0ull) {
        return false;
    }
    const std::uint64_t field = bits >> 52;
    if (field == 0ull || field == 0x7FFull) {
        return false;
    }
    const int exponent = static_cast<int>(field) - 1023;
    if (exponent < 0 || exponent > 52) {
        return false;
    }
    return ((bits >> (52 - exponent)) & 1ull) != 0ull;
}

// (sin(pi a), cos(pi a)) in binary64: exact half-integers, exact mod 2, two-word pi.
ULPGRAD_HD inline void complex_sin_cos_pi_double(double a, double* out_sin,
                                                  double* out_cos) noexcept {
    const std::uint64_t bits = double_to_bit_pattern(a);
    const std::uint64_t magnitude = bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t sign = bits & 0x8000000000000000ull;
    if (magnitude == 0ull) {
        *out_sin = a;
        *out_cos = 1.0;
        return;
    }
    const std::uint64_t field = magnitude >> 52;
    if (field != 0ull && field != 0x7FFull) {
        const int exponent = static_cast<int>(field) - 1023;
        if (exponent >= -1 && exponent <= 51) {
            const int shift = 51 - exponent;
            const std::uint64_t significand =
                0x0010000000000000ull | (magnitude & 0x000FFFFFFFFFFFFFull);
            const std::uint64_t mask = (1ull << shift) - 1ull;
            if ((significand & mask) == 0ull && ((significand >> shift) & 1ull) != 0ull) {
                const std::uint64_t odd = significand >> shift;
                const std::uint64_t k = (odd - 1ull) >> 1;
                const bool flip = ((k & 1ull) != 0ull) ^ (sign != 0ull);
                *out_sin = bit_pattern_to_double((flip ? 0x8000000000000000ull : 0ull) |
                                                 0x3FF0000000000000ull);
                *out_cos = complex_signed_zero(0ull);
                return;
            }
        }
    }
    const double nf = round_to_nearest_even(a);
    const double f = a - nf;  // exact
    const bool odd = complex_integer_parity(nf);
    const DoubleDouble product = complex_two_prod(f, inverse_trig_coeffs::pi_hi);
    const double tail = ULPGRAD_FMA64(f, inverse_trig_coeffs::pi_lo, product.lo);
    const TwoSumResult reduced = two_sum(product.hi, tail);
    double sine = 0.0;
    double cosine = 0.0;
    fp64::sincos(reduced.sum, &sine, &cosine);
    const double sine_corrected = ULPGRAD_FMA64(reduced.error, cosine, sine);
    const double cosine_corrected = ULPGRAD_FMA64(-reduced.error, sine_corrected, cosine);
    if (odd) {
        *out_sin = complex_negate_result(sine_corrected);
        *out_cos = complex_negate_result(cosine_corrected);
    } else {
        *out_sin = sine_corrected;
        *out_cos = cosine_corrected;
    }
}

// a * b with 0 * inf a signed zero; NaN payloads keep the first argument.
[[nodiscard]] ULPGRAD_HD inline double complex_product_zero_safe(double a,
                                                                  double b) noexcept {
    if (complex_is_nan(a)) {
        return bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(a)));
    }
    if (complex_is_nan(b)) {
        return bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(b)));
    }
    const std::uint64_t ab = double_to_bit_pattern(a);
    const std::uint64_t bb = double_to_bit_pattern(b);
    const std::uint64_t am = ab & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t bm = bb & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t sign = (ab ^ bb) & 0x8000000000000000ull;
    if ((am == 0ull && bm == 0x7FF0000000000000ull) ||
        (am == 0x7FF0000000000000ull && bm == 0ull)) {
        return complex_signed_zero(sign);
    }
    return ULPGRAD_FMA64(a, b, -0.0);
}

// e * t where a zero t keeps its own pattern, NaN t or e keeps its payload.
[[nodiscard]] ULPGRAD_HD inline double complex_guard_zero(double e, double t) noexcept {
    if (complex_is_zero(t)) {
        return t;
    }
    if (complex_is_nan(e)) {
        return bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(e)));
    }
    if (complex_is_nan(t)) {
        return bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(t)));
    }
    return ULPGRAD_FMA64(e, t, -0.0);
}

// magnitude * factor for the P8 path: zero factor wins, zero magnitude takes its sign.
[[nodiscard]] ULPGRAD_HD inline double complex_scaled_product(double magnitude,
                                                               double factor) noexcept {
    if (complex_is_nan(factor)) {
        return bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(factor)));
    }
    if (complex_is_nan(magnitude)) {
        return bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(magnitude)));
    }
    if (complex_is_zero(factor)) {
        return factor;
    }
    if (complex_is_zero(magnitude)) {
        return complex_signed_zero(double_to_bit_pattern(factor) & 0x8000000000000000ull);
    }
    return ULPGRAD_FMA64(magnitude, factor, -0.0);
}

// log2/log10 scaling of one double-double component, zero and infinity rules kept.
[[nodiscard]] ULPGRAD_HD inline double complex_scale_log_dd(DoubleDouble v,
                                                             DoubleDouble scale) noexcept {
    if (complex_is_nan(v.hi)) {
        return bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(v.hi)));
    }
    if (complex_is_inf(v.hi)) {
        return complex_product_ieee(v.hi, scale.hi);
    }
    if (complex_is_zero(v.hi)) {
        return v.hi;
    }
    const double result = complex_dd_to_double(dd_mul(v, scale));
    if (complex_is_zero(result)) {
        return complex_signed_zero(double_to_bit_pattern(v.hi) & 0x8000000000000000ull);
    }
    return result;
}

// --- C2: exp, log, log2, log10, sqrt, rsqrt ---------------------------------- //

ULPGRAD_HD inline void complex_exp_impl(double x, double y, double* out_re,
                                        double* out_im) noexcept {
    if (complex_is_nan(x)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(x)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    if (complex_is_nan(y)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(y)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    const std::uint64_t x_bits = double_to_bit_pattern(x);
    const std::uint64_t x_mag = x_bits & 0x7FFFFFFFFFFFFFFFull;
    if (complex_is_inf(y)) {
        const double q = complex_positive_qnan();
        if (x_mag == 0x7FF0000000000000ull && (x_bits & 0x8000000000000000ull) == 0ull) {
            *out_re = bit_pattern_to_double(0x7FF0000000000000ull);
            *out_im = q;
            return;
        }
        if (x_mag == 0x7FF0000000000000ull) {
            *out_re = complex_signed_zero(0ull);
            *out_im = complex_signed_zero(double_to_bit_pattern(y));
            return;
        }
        *out_re = q;
        *out_im = q;
        return;
    }
    if (complex_is_zero(y)) {
        *out_re = fp64::exp(x);
        *out_im = y;
        return;
    }
    const double e = fp64::exp(x);
    double sine = 0.0;
    double cosine = 0.0;
    fp64::sincos(y, &sine, &cosine);
    *out_re = complex_guard_zero(e, cosine);
    *out_im = complex_guard_zero(e, sine);
}

ULPGRAD_HD inline void complex_log_impl(double x, double y, double* out_re,
                                        double* out_im) noexcept {
    if (complex_is_nan(x)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(x)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    if (complex_is_nan(y)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(y)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    *out_re = complex_log_abs(x, y);
    *out_im = fp64::atan2(y, x);
}

// The (L, theta) pair of log in double-double for log2/log10.
ULPGRAD_HD inline void complex_log_parts_dd(double x, double y, DoubleDouble* out_l,
                                            DoubleDouble* out_theta) noexcept {
    const std::uint64_t x_bits = double_to_bit_pattern(x);
    const std::uint64_t y_bits = double_to_bit_pattern(y);
    const std::uint64_t x_mag = x_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t y_mag = y_bits & 0x7FFFFFFFFFFFFFFFull;
    const bool x_zero = x_mag == 0ull;
    const bool y_zero = y_mag == 0ull;
    const bool x_inf = x_mag == 0x7FF0000000000000ull;
    const bool y_inf = y_mag == 0x7FF0000000000000ull;
    const bool x_negative = (x_bits & 0x8000000000000000ull) != 0ull;
    const bool y_negative = (y_bits & 0x8000000000000000ull) != 0ull;
    if (x_zero && y_zero) {
        *out_l = DoubleDouble{bit_pattern_to_double(0xFFF0000000000000ull), 0.0};
        if (x_negative) {
            *out_theta = y_negative ? complex_dd_negate(complex_dd_pi()) : complex_dd_pi();
        } else {
            *out_theta = DoubleDouble{
                complex_signed_zero(y_negative ? 0x8000000000000000ull : 0ull), 0.0};
        }
        return;
    }
    if (x_inf || y_inf) {
        DoubleDouble theta{0.0, 0.0};
        if (x_zero) {
            theta = y_negative ? complex_dd_negate(complex_dd_pi2()) : complex_dd_pi2();
        } else if (y_zero) {
            if (x_negative) {
                theta = y_negative ? complex_dd_negate(complex_dd_pi()) : complex_dd_pi();
            } else {
                theta = DoubleDouble{
                    complex_signed_zero(y_negative ? 0x8000000000000000ull : 0ull), 0.0};
            }
        } else if (y_inf) {
            if (x_inf) {
                const DoubleDouble base =
                    x_negative ? complex_dd_three_pi4() : complex_dd_pi4();
                theta = y_negative ? complex_dd_negate(base) : base;
            } else {
                theta = y_negative ? complex_dd_negate(complex_dd_pi2()) : complex_dd_pi2();
            }
        } else {  // x infinite, y finite non-zero
            if (x_negative) {
                theta = y_negative ? complex_dd_negate(complex_dd_pi()) : complex_dd_pi();
            } else {
                theta = DoubleDouble{
                    complex_signed_zero(y_negative ? 0x8000000000000000ull : 0ull), 0.0};
            }
        }
        *out_l = DoubleDouble{bit_pattern_to_double(0x7FF0000000000000ull), 0.0};
        *out_theta = theta;
        return;
    }
    if (x_zero) {
        *out_l = log_to_pair(y_mag);
        *out_theta = y_negative ? complex_dd_negate(complex_dd_pi2()) : complex_dd_pi2();
        return;
    }
    if (y_zero) {
        *out_l = log_to_pair(x_mag);
        if (x_negative) {
            *out_theta = y_negative ? complex_dd_negate(complex_dd_pi()) : complex_dd_pi();
        } else {
            *out_theta = DoubleDouble{
                complex_signed_zero(y_negative ? 0x8000000000000000ull : 0ull), 0.0};
        }
        return;
    }
    *out_l = complex_log_magnitude_dd(x, y);
    *out_theta = complex_dd_atan2(complex_dd_make(y), complex_dd_make(x));
}

ULPGRAD_HD inline void complex_log2_impl(double x, double y, double* out_re,
                                         double* out_im) noexcept {
    if (complex_is_nan(x)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(x)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    if (complex_is_nan(y)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(y)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    DoubleDouble l{0.0, 0.0};
    DoubleDouble theta{0.0, 0.0};
    complex_log_parts_dd(x, y, &l, &theta);
    const DoubleDouble scale = complex_dd_log2e();
    *out_re = complex_scale_log_dd(l, scale);
    *out_im = complex_scale_log_dd(theta, scale);
}

ULPGRAD_HD inline void complex_log10_impl(double x, double y, double* out_re,
                                          double* out_im) noexcept {
    if (complex_is_nan(x)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(x)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    if (complex_is_nan(y)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(y)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    DoubleDouble l{0.0, 0.0};
    DoubleDouble theta{0.0, 0.0};
    complex_log_parts_dd(x, y, &l, &theta);
    const DoubleDouble scale = complex_dd_log10e();
    *out_re = complex_scale_log_dd(l, scale);
    *out_im = complex_scale_log_dd(theta, scale);
}

ULPGRAD_HD inline void complex_sqrt_impl(double x, double y, double* out_re,
                                         double* out_im) noexcept {
    if (complex_is_nan(x)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(x)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    if (complex_is_nan(y)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(y)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    const std::uint64_t x_bits = double_to_bit_pattern(x);
    const std::uint64_t y_bits = double_to_bit_pattern(y);
    const std::uint64_t x_mag = x_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t y_mag = y_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t sign = 0x8000000000000000ull;
    if (y_mag == 0x7FF0000000000000ull) {
        *out_re = bit_pattern_to_double(0x7FF0000000000000ull);
        *out_im = bit_pattern_to_double(0x7FF0000000000000ull | (y_bits & sign));
        return;
    }
    if (x_mag == 0x7FF0000000000000ull) {
        if ((x_bits & sign) == 0ull) {
            *out_re = bit_pattern_to_double(0x7FF0000000000000ull);
            *out_im = complex_signed_zero(y_bits);
        } else {
            *out_re = complex_signed_zero(0ull);
            *out_im = bit_pattern_to_double(0x7FF0000000000000ull | (y_bits & sign));
        }
        return;
    }
    if (x_mag == 0ull && y_mag == 0ull) {
        *out_re = complex_signed_zero(0ull);
        *out_im = y;
        return;
    }
    if (y_mag == 0ull) {
        const double root = fp64::sqrt(bit_pattern_to_double(x_mag));
        if ((x_bits & sign) == 0ull) {
            *out_re = root;
            *out_im = y;
        } else {
            *out_re = complex_signed_zero(0ull);
            *out_im = bit_pattern_to_double(double_to_bit_pattern(root) | (y_bits & sign));
        }
        return;
    }
    const std::uint64_t max_mag = x_mag > y_mag ? x_mag : y_mag;
    const int exponent = complex_exponent_of(bit_pattern_to_double(max_mag));
    int k = exponent / 2;
    if (exponent < 0 && (exponent & 1) != 0) {
        --k;
    }
    const double xs = complex_scale_value(x, -2 * k);
    const double ys = complex_scale_value(y, -2 * k);
    const DoubleDouble r2 = dd_add(complex_two_prod(xs, xs), complex_two_prod(ys, ys));
    const double u = fp64::sqrt(complex_dd_to_double(r2));
    const double ax = bit_pattern_to_double(complex_magnitude(xs));
    const double w = fp64::sqrt(0.5 * (u + ax));
    const std::uint64_t xs_bits = double_to_bit_pattern(xs);
    const bool negative_x = (xs_bits & sign) != 0ull && (xs_bits & 0x7FFFFFFFFFFFFFFFull) != 0ull;
    const double two_w = w + w;
    const bool y_precision_lost =
        (complex_magnitude(ys) < 0x0010000000000000ull) && y_mag != 0ull;
    if (y_precision_lost) {
        const double scaled_two_w = complex_scale_value(two_w, k);
        const double scaled_w = complex_scale_value(w, k);
        if (!negative_x) {
            *out_re = scaled_w;
            *out_im = complex_div_ieee(y, scaled_two_w);
        } else {
            *out_re = complex_div_ieee(bit_pattern_to_double(y_mag), scaled_two_w);
            *out_im = bit_pattern_to_double(double_to_bit_pattern(scaled_w) | (y_bits & sign));
        }
        return;
    }
    double re = 0.0;
    double im = 0.0;
    if (!negative_x) {
        re = w;
        im = complex_div_ieee(ys, two_w);
    } else {
        re = complex_div_ieee(bit_pattern_to_double(complex_magnitude(ys)), two_w);
        im = bit_pattern_to_double(double_to_bit_pattern(w) |
                                   (double_to_bit_pattern(ys) & sign));
    }
    *out_re = complex_scale_value(re, k);
    *out_im = complex_scale_value(im, k);
}

ULPGRAD_HD inline void complex_rsqrt_impl(double x, double y, double* out_re,
                                          double* out_im) noexcept {
    if (complex_is_nan(x)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(x)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    if (complex_is_nan(y)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(y)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    if (complex_is_zero(x) && complex_is_zero(y)) {
        *out_re = bit_pattern_to_double(0x7FF0000000000000ull);
        *out_im = complex_signed_zero(0ull);
        return;
    }
    double sr = 0.0;
    double si = 0.0;
    complex_sqrt_impl(x, y, &sr, &si);
    complex_div(1.0, 0.0, sr, si, out_re, out_im);
}

// --- C3: trig and hyperbolic ------------------------------------------------ //

ULPGRAD_HD inline void complex_sincos_impl(double x, double y, double* sin_re,
                                           double* sin_im, double* cos_re,
                                           double* cos_im) noexcept {
    if (complex_is_nan(x)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(x)));
        *sin_re = nan;
        *sin_im = nan;
        *cos_re = nan;
        *cos_im = nan;
        return;
    }
    if (complex_is_nan(y)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(y)));
        *sin_re = nan;
        *sin_im = nan;
        *cos_re = nan;
        *cos_im = nan;
        return;
    }
    const std::uint64_t x_bits = double_to_bit_pattern(x);
    const std::uint64_t y_bits = double_to_bit_pattern(y);
    const std::uint64_t x_mag = x_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t y_mag = y_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t sign = 0x8000000000000000ull;
    if (x_mag == 0x7FF0000000000000ull) {
        const double q = complex_positive_qnan();
        if (y_mag == 0ull) {
            *sin_re = q;
            *sin_im = y;
            *cos_re = q;
            *cos_im = complex_signed_zero((x_bits ^ y_bits ^ sign) & sign);
            return;
        }
        if (y_mag == 0x7FF0000000000000ull) {
            *sin_re = q;
            *sin_im = bit_pattern_to_double(0x7FF0000000000000ull | (y_bits & sign));
            *cos_re = bit_pattern_to_double(0x7FF0000000000000ull);
            *cos_im = q;
            return;
        }
        *sin_re = q;
        *sin_im = q;
        *cos_re = q;
        *cos_im = q;
        return;
    }
    double sx = 0.0;
    double cx = 0.0;
    fp64::sincos(x, &sx, &cx);
    const double sh = fp64::sinh(y);
    const double ch = fp64::cosh(y);
    *sin_re = complex_product_zero_safe(sx, ch);
    *sin_im = complex_product_zero_safe(cx, sh);
    *cos_re = complex_product_zero_safe(cx, ch);
    *cos_im = complex_negate_result(complex_product_zero_safe(sx, sh));
}

ULPGRAD_HD inline void complex_sin_impl(double x, double y, double* out_re,
                                        double* out_im) noexcept {
    double unused_re = 0.0;
    double unused_im = 0.0;
    complex_sincos_impl(x, y, out_re, out_im, &unused_re, &unused_im);
}

ULPGRAD_HD inline void complex_cos_impl(double x, double y, double* out_re,
                                        double* out_im) noexcept {
    double unused_re = 0.0;
    double unused_im = 0.0;
    complex_sincos_impl(x, y, &unused_re, &unused_im, out_re, out_im);
}

// tan(x + i y): C11 infinity rows, y = 0 axis, overflow, then the stable fraction.
ULPGRAD_HD inline void complex_tan_impl(double x, double y, double* out_re,
                                        double* out_im) noexcept {
    if (complex_is_nan(x)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(x)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    if (complex_is_nan(y)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(y)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    const std::uint64_t x_bits = double_to_bit_pattern(x);
    const std::uint64_t y_bits = double_to_bit_pattern(y);
    const std::uint64_t x_mag = x_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t y_mag = y_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t sign = 0x8000000000000000ull;
    if (x_mag == 0x7FF0000000000000ull) {
        if (y_mag == 0x7FF0000000000000ull) {
            *out_re = complex_signed_zero(x_bits & sign);
            *out_im = bit_pattern_to_double(0x3FF0000000000000ull | (y_bits & sign));
        } else {
            const double q = complex_positive_qnan();
            *out_re = q;
            *out_im = q;
        }
        return;
    }
    double sx = 0.0;
    double cx = 0.0;
    fp64::sincos(x, &sx, &cx);
    const std::uint64_t sx_bits = double_to_bit_pattern(sx);
    const std::uint64_t cx_bits = double_to_bit_pattern(cx);
    if (y_mag == 0x7FF0000000000000ull) {
        *out_re = complex_signed_zero((sx_bits ^ cx_bits) & sign);
        *out_im = bit_pattern_to_double(0x3FF0000000000000ull | (y_bits & sign));
        return;
    }
    if (y_mag == 0ull) {
        if (x_mag == 0ull) {
            *out_re = x;
            *out_im = y;
        } else {
            *out_re = fp64::tan(x);
            *out_im = y;
        }
        return;
    }
    if (x_mag == 0ull) {
        const double re = x;
        double im = 0.0;
        if (y_mag < 0x4034000000000000ull) {  // |y| < 20
            const double sh = fp64::sinh(y);
            const double ch = fp64::cosh(y);
            const DoubleDouble num = complex_two_prod(sh, ch);
            const DoubleDouble den = dd_add(DoubleDouble{1.0, 0.0}, complex_two_prod(sh, sh));
            im = complex_dd_to_double(complex_dd_div(num, den));
        } else {
            const double ay = bit_pattern_to_double(y_mag);
            const double q = fp64::exp(-2.0 * ay);
            if (complex_is_zero(q)) {
                im = bit_pattern_to_double(0x3FF0000000000000ull | (y_bits & sign));
            } else {
                const DoubleDouble q2 = complex_two_prod(q, q);
                const DoubleDouble two_q = DoubleDouble{2.0 * q, 0.0};
                const DoubleDouble den =
                    dd_add(dd_add(DoubleDouble{1.0, 0.0}, q2), two_q);
                const DoubleDouble num = dd_add(DoubleDouble{1.0, 0.0}, complex_dd_negate(q2));
                im = complex_dd_to_double(complex_dd_div(num, den));
                if ((y_bits & sign) != 0ull) {
                    im = complex_negate_result(im);
                }
            }
        }
        if (complex_is_zero(im)) {
            im = complex_signed_zero(y_bits & sign);
        }
        *out_re = re;
        *out_im = im;
        return;
    }
    if (y_mag < 0x4034000000000000ull) {
        const double sh = fp64::sinh(y);
        const double ch = fp64::cosh(y);
        const DoubleDouble real_num = complex_two_prod(sx, cx);
        const DoubleDouble imag_num = complex_two_prod(sh, ch);
        const DoubleDouble den =
            dd_add(complex_two_prod(cx, cx), complex_two_prod(sh, sh));
        double re = complex_dd_to_double(complex_dd_div(real_num, den));
        double im = complex_dd_to_double(complex_dd_div(imag_num, den));
        if (complex_is_zero(re)) {
            re = complex_signed_zero((sx_bits ^ cx_bits) & sign);
        }
        if (complex_is_zero(im)) {
            im = complex_signed_zero(y_bits & sign);
        }
        *out_re = re;
        *out_im = im;
        return;
    }
    const double ay = bit_pattern_to_double(y_mag);
    const double q = fp64::exp(-2.0 * ay);
    if (complex_is_zero(q)) {
        *out_re = complex_signed_zero((sx_bits ^ cx_bits) & sign);
        *out_im = bit_pattern_to_double(0x3FF0000000000000ull | (y_bits & sign));
        return;
    }
    const DoubleDouble q2 = complex_two_prod(q, q);
    const DoubleDouble sin2x = complex_dd_scale(complex_two_prod(sx, cx), 1);
    const DoubleDouble cos2x =
        dd_add(complex_two_prod(cx, cx), complex_dd_negate(complex_two_prod(sx, sx)));
    const double two_q = 2.0 * q;
    const DoubleDouble den = dd_add(
        dd_add(DoubleDouble{1.0, 0.0}, q2), complex_dd_mul_double(cos2x, two_q));
    double re = complex_dd_to_double(
        complex_dd_div(complex_dd_mul_double(sin2x, two_q), den));
    double im = complex_dd_to_double(
        complex_dd_div(dd_add(DoubleDouble{1.0, 0.0}, complex_dd_negate(q2)), den));
    if (complex_is_zero(re)) {
        re = complex_signed_zero((sx_bits ^ cx_bits) & sign);
    }
    if ((y_bits & sign) != 0ull) {
        im = complex_negate_result(im);
    }
    if (complex_is_zero(im)) {
        im = complex_signed_zero(y_bits & sign);
    }
    *out_re = re;
    *out_im = im;
}

ULPGRAD_HD inline void complex_sinh_cosh_pair_impl(double x, double y, bool hyperbolic,
                                                   double* out_re, double* out_im) noexcept {
    if (complex_is_nan(x)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(x)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    if (complex_is_nan(y)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(y)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    const std::uint64_t x_bits = double_to_bit_pattern(x);
    const std::uint64_t y_bits = double_to_bit_pattern(y);
    const std::uint64_t x_mag = x_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t y_mag = y_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t sign = 0x8000000000000000ull;
    const std::uint64_t inf = 0x7FF0000000000000ull;
    const double q = complex_positive_qnan();
    if (x_mag == 0ull && y_mag == inf) {
        if (hyperbolic) {  // sinh
            *out_re = x;
            *out_im = q;
        } else {
            *out_re = q;
            *out_im = complex_signed_zero(x_bits ^ y_bits);
        }
        return;
    }
    if (x_mag == inf) {
        if (y_mag == inf) {
            *out_re = bit_pattern_to_double(hyperbolic ? (inf | (x_bits & sign)) : inf);
            *out_im = q;
            return;
        }
        if (y_mag == 0ull) {
            if (hyperbolic) {
                *out_re = bit_pattern_to_double(inf | (x_bits & sign));
                *out_im = complex_signed_zero(y_bits);
            } else {
                *out_re = bit_pattern_to_double(inf);
                *out_im = complex_signed_zero(x_bits ^ y_bits);
            }
            return;
        }
        double sy = 0.0;
        double cy = 0.0;
        fp64::sincos(y, &sy, &cy);
        const std::uint64_t sy_bits = double_to_bit_pattern(sy);
        const std::uint64_t cy_bits = double_to_bit_pattern(cy);
        if (hyperbolic) {
            *out_re = bit_pattern_to_double(inf | ((x_bits ^ cy_bits) & sign));
            *out_im = bit_pattern_to_double(inf | (sy_bits & sign));
        } else {
            *out_re = bit_pattern_to_double(inf | (cy_bits & sign));
            *out_im = bit_pattern_to_double(inf | ((x_bits ^ sy_bits) & sign));
        }
        return;
    }
    if (y_mag == inf) {
        *out_re = q;
        *out_im = q;
        return;
    }
    double sy = 0.0;
    double cy = 0.0;
    fp64::sincos(y, &sy, &cy);
    const double sh = fp64::sinh(x);
    const double ch = fp64::cosh(x);
    const std::uint64_t sy_bits = double_to_bit_pattern(sy);
    const std::uint64_t cy_bits = double_to_bit_pattern(cy);
    if (x_mag == 0ull) {
        if (!hyperbolic) {
            *out_re = cy;
            *out_im = complex_signed_zero(x_bits ^ sy_bits);
            return;
        }
        *out_re = complex_product_zero_safe(sh, cy);
        *out_im = complex_product_zero_safe(ch, sy);
        return;
    }
    const bool overflow = complex_is_inf(sh) || complex_is_inf(ch);
    if (overflow && y_mag != 0ull) {
        if (hyperbolic) {
            *out_re = bit_pattern_to_double(inf | ((x_bits ^ cy_bits) & sign));
            *out_im = bit_pattern_to_double(inf | (sy_bits & sign));
        } else {
            *out_re = bit_pattern_to_double(inf | (cy_bits & sign));
            *out_im = bit_pattern_to_double(inf | ((x_bits ^ sy_bits) & sign));
        }
        return;
    }
    if (hyperbolic) {
        *out_re = complex_product_zero_safe(sh, cy);
        *out_im = complex_product_zero_safe(ch, sy);
    } else {
        *out_re = complex_product_zero_safe(ch, cy);
        *out_im = complex_product_zero_safe(sh, sy);
    }
}

ULPGRAD_HD inline void complex_sinh_impl(double x, double y, double* out_re,
                                         double* out_im) noexcept {
    complex_sinh_cosh_pair_impl(x, y, true, out_re, out_im);
}

ULPGRAD_HD inline void complex_cosh_impl(double x, double y, double* out_re,
                                         double* out_im) noexcept {
    complex_sinh_cosh_pair_impl(x, y, false, out_re, out_im);
}

// tanh(x + i y): C11 rows, y = 0 and x = 0 axes, then the stable fraction.
ULPGRAD_HD inline void complex_tanh_impl(double x, double y, double* out_re,
                                         double* out_im) noexcept {
    if (complex_is_nan(x)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(x)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    if (complex_is_nan(y)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(y)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    const std::uint64_t x_bits = double_to_bit_pattern(x);
    const std::uint64_t y_bits = double_to_bit_pattern(y);
    const std::uint64_t x_mag = x_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t y_mag = y_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t sign = 0x8000000000000000ull;
    if (x_mag == 0x7FF0000000000000ull) {
        *out_re = bit_pattern_to_double(0x3FF0000000000000ull | (x_bits & sign));
        if (y_mag == 0x7FF0000000000000ull) {
            *out_im = complex_signed_zero(y_bits);
            return;
        }
        double sy = 0.0;
        double cy = 0.0;
        fp64::sincos(y, &sy, &cy);
        *out_im = complex_signed_zero(double_to_bit_pattern(sy) ^ double_to_bit_pattern(cy));
        return;
    }
    if (y_mag == 0x7FF0000000000000ull) {
        const double q = complex_positive_qnan();
        *out_re = q;
        *out_im = q;
        return;
    }
    if (y_mag == 0ull) {
        if (x_mag == 0ull) {
            *out_re = x;
            *out_im = y;
        } else {
            *out_re = fp64::tanh(x);
            *out_im = y;
        }
        return;
    }
    if (x_mag == 0ull) {
        *out_re = x;
        *out_im = fp64::tan(y);
        return;
    }
    double sy = 0.0;
    double cy = 0.0;
    fp64::sincos(y, &sy, &cy);
    const std::uint64_t sy_bits = double_to_bit_pattern(sy);
    const std::uint64_t cy_bits = double_to_bit_pattern(cy);
    if (x_mag < 0x4034000000000000ull) {
        const double sh = fp64::sinh(x);
        const double ch = fp64::cosh(x);
        const DoubleDouble real_num = complex_two_prod(sh, ch);
        const DoubleDouble imag_num = complex_two_prod(sy, cy);
        const DoubleDouble den =
            dd_add(complex_two_prod(cy, cy), complex_two_prod(sh, sh));
        double re = complex_dd_to_double(complex_dd_div(real_num, den));
        double im = complex_dd_to_double(complex_dd_div(imag_num, den));
        if (complex_is_zero(re)) {
            re = complex_signed_zero(x_bits & sign);
        }
        if (complex_is_zero(im)) {
            im = complex_signed_zero((sy_bits ^ cy_bits) & sign);
        }
        *out_re = re;
        *out_im = im;
        return;
    }
    const double ax = bit_pattern_to_double(x_mag);
    const double q = fp64::exp(-2.0 * ax);
    if (complex_is_zero(q)) {
        *out_re = bit_pattern_to_double(0x3FF0000000000000ull | (x_bits & sign));
        *out_im = complex_signed_zero(sy_bits ^ cy_bits);
        return;
    }
    const DoubleDouble q2 = complex_two_prod(q, q);
    const DoubleDouble sin2y = complex_dd_scale(complex_two_prod(sy, cy), 1);
    const DoubleDouble cos2y =
        dd_add(complex_two_prod(cy, cy), complex_dd_negate(complex_two_prod(sy, sy)));
    const double two_q = 2.0 * q;
    const DoubleDouble den = dd_add(
        dd_add(DoubleDouble{1.0, 0.0}, q2), complex_dd_mul_double(cos2y, two_q));
    double re = complex_dd_to_double(
        complex_dd_div(dd_add(DoubleDouble{1.0, 0.0}, complex_dd_negate(q2)), den));
    double im =
        complex_dd_to_double(complex_dd_div(complex_dd_mul_double(sin2y, two_q), den));
    if ((x_bits & sign) == 0ull) {
        if (complex_is_zero(re)) {
            re = complex_signed_zero(0ull);
        }
    } else {
        re = complex_negate_result(re);
        if (complex_is_zero(re)) {
            re = complex_signed_zero(sign);
        }
    }
    if (complex_is_zero(im)) {
        im = complex_signed_zero((sy_bits ^ cy_bits) & sign);
    }
    *out_re = re;
    *out_im = im;
}

// --- C4: inverse trig and inverse hyperbolic --------------------------------- //

[[nodiscard]] ULPGRAD_HD inline DoubleDouble complex_dd_asinh(DoubleDouble t) noexcept {
    const DoubleDouble t2 = dd_mul(t, t);
    const DoubleDouble root = complex_dd_sqrt(dd_add(DoubleDouble{1.0, 0.0}, t2));
    if (complex_dd_lt(t, DoubleDouble{0.5, 0.0})) {
        const DoubleDouble denom = dd_add(DoubleDouble{1.0, 0.0}, root);
        const DoubleDouble u = dd_add(t, complex_dd_div(t2, denom));
        return complex_dd_log1p(u);
    }
    return complex_dd_log_positive(dd_add(t, root));
}

// sqrt(u^2 + v^2) in double-double for the log-ratio branches.
[[nodiscard]] ULPGRAD_HD inline DoubleDouble complex_dd_hypot(DoubleDouble u,
                                                              DoubleDouble v) noexcept {
    const bool u_zero = complex_is_zero(u.hi) && complex_is_zero(u.lo);
    const bool v_zero = complex_is_zero(v.hi) && complex_is_zero(v.lo);
    if (u_zero) {
        return complex_dd_abs(v);
    }
    if (v_zero) {
        return complex_dd_abs(u);
    }
    return complex_dd_sqrt(dd_add(dd_mul(u, u), dd_mul(v, v)));
}

// Core of principal asin(x + i y) in double-double: sin(u), cos(u) >= 0, |v|.
ULPGRAD_HD inline void complex_asin_core_dd(double xd, double yd,
                                            DoubleDouble* out_sin,
                                            DoubleDouble* out_cos,
                                            DoubleDouble* out_v) noexcept {
    const DoubleDouble x2 = complex_two_prod(xd, xd);
    const DoubleDouble y2 = complex_two_prod(yd, yd);
    const double ay = bit_pattern_to_double(double_to_bit_pattern(yd) & 0x7FFFFFFFFFFFFFFFull);
    const DoubleDouble ay_dd = complex_dd_make(ay);
    DoubleDouble sin_u{0.0, 0.0};
    DoubleDouble cos_u{0.0, 0.0};
    DoubleDouble v{0.0, 0.0};
    const std::uint64_t x_mag = double_to_bit_pattern(xd) & 0x7FFFFFFFFFFFFFFFull;
    if (x_mag == 0x3FF0000000000000ull) {
        const DoubleDouble a =
            complex_dd_sqrt(dd_add(DoubleDouble{4.0, 0.0}, y2));
        sin_u = complex_dd_div(complex_dd_make(2.0 * xd), dd_add(a, ay_dd));
        if (complex_dd_gt_double(sin_u, 1.0)) {
            sin_u = DoubleDouble{1.0, 0.0};
        } else if (complex_dd_lt(sin_u, DoubleDouble{-1.0, 0.0})) {
            sin_u = DoubleDouble{-1.0, 0.0};
        }
        const DoubleDouble p = dd_mul(ay_dd, a);
        const DoubleDouble m = dd_add(p, y2);
        const DoubleDouble d = dd_add(dd_add(p, DoubleDouble{2.0, 0.0}), y2);
        DoubleDouble cos2 = complex_dd_div(m, d);
        if (!complex_dd_nonneg(cos2)) {
            cos2 = DoubleDouble{0.0, 0.0};
        } else if (complex_dd_gt_double(cos2, 1.0)) {
            cos2 = DoubleDouble{1.0, 0.0};
        }
        cos_u = complex_dd_sqrt(cos2);
        const bool cos_zero = complex_is_zero(cos_u.hi) && complex_is_zero(cos_u.lo);
        const DoubleDouble ratio =
            cos_zero ? DoubleDouble{0.0, 0.0} : complex_dd_div(ay_dd, cos_u);
        v = complex_dd_asinh(ratio);
        *out_sin = sin_u;
        *out_cos = cos_u;
        *out_v = v;
        return;
    }
    const DoubleDouble xp1 = dd_add(complex_dd_make(xd), DoubleDouble{1.0, 0.0});
    const DoubleDouble xm1 = dd_add(complex_dd_make(xd), DoubleDouble{-1.0, 0.0});
    const DoubleDouble a =
        complex_dd_sqrt(dd_add(dd_mul(xp1, xp1), y2));
    const DoubleDouble b =
        complex_dd_sqrt(dd_add(dd_mul(xm1, xm1), y2));
    const DoubleDouble sum_ab = dd_add(a, b);
    if (complex_is_zero(sum_ab.hi) && complex_is_zero(sum_ab.lo)) {
        sin_u = DoubleDouble{0.0, 0.0};
    } else {
        sin_u = complex_dd_div(complex_dd_make(2.0 * xd), sum_ab);
        if (complex_dd_gt_double(sin_u, 1.0)) {
            sin_u = DoubleDouble{1.0, 0.0};
        } else if (complex_dd_lt(sin_u, DoubleDouble{-1.0, 0.0})) {
            sin_u = DoubleDouble{-1.0, 0.0};
        }
    }
    const DoubleDouble x2m1 = dd_add(x2, DoubleDouble{-1.0, 0.0});
    const DoubleDouble bterm = dd_add(x2m1, y2);
    const DoubleDouble p = complex_dd_sqrt(
        dd_add(dd_mul(bterm, bterm), complex_dd_scale(y2, 2)));
    const DoubleDouble aterm = dd_add(x2m1, complex_dd_negate(y2));
    const DoubleDouble d =
        dd_add(dd_add(p, dd_add(x2, y2)), DoubleDouble{1.0, 0.0});
    if (complex_dd_nonneg(aterm)) {
        const DoubleDouble q = dd_add(p, aterm);
        const DoubleDouble dq = dd_mul(d, q);
        const DoubleDouble root_dq = complex_dd_sqrt(dq);
        const DoubleDouble two_ax =
            complex_dd_scale(complex_dd_abs(complex_dd_make(xd)), 1);
        const DoubleDouble ratio = complex_dd_div(root_dq, two_ax);
        cos_u = complex_dd_div(ay_dd, ratio);
        if (!complex_dd_nonneg(cos_u)) {
            cos_u = DoubleDouble{0.0, 0.0};
        } else if (complex_dd_gt_double(cos_u, 1.0)) {
            cos_u = DoubleDouble{1.0, 0.0};
        }
        v = complex_dd_asinh(ratio);
    } else {
        const DoubleDouble m = dd_add(p, complex_dd_negate(aterm));
        DoubleDouble cos2 = complex_dd_div(m, d);
        if (!complex_dd_nonneg(cos2)) {
            cos2 = DoubleDouble{0.0, 0.0};
        } else if (complex_dd_gt_double(cos2, 1.0)) {
            cos2 = DoubleDouble{1.0, 0.0};
        }
        cos_u = complex_dd_sqrt(cos2);
        const bool cos_zero = complex_is_zero(cos_u.hi) && complex_is_zero(cos_u.lo);
        const DoubleDouble ratio =
            cos_zero ? DoubleDouble{0.0, 0.0} : complex_dd_div(ay_dd, cos_u);
        v = complex_dd_asinh(ratio);
    }
    *out_sin = sin_u;
    *out_cos = cos_u;
    *out_v = v;
}

// (sin(u), cos(u), |v|) for asin/acos on finite non-zero inputs below 2^30.
ULPGRAD_HD inline void complex_asin_core_public(double x, double y, DoubleDouble* sin_u,
                                                DoubleDouble* cos_u, DoubleDouble* v) noexcept {
    complex_asin_core_dd(x, y, sin_u, cos_u, v);
}

// Large asin: Re = atan2(x, |y|), Im = sign(y) * (ln|z| + ln 2).
ULPGRAD_HD inline void complex_asin_large_dd(double x, double y, DoubleDouble* out_re,
                                             DoubleDouble* out_im) noexcept {
    const DoubleDouble l = complex_log_magnitude_dd(x, y);
    const double ay = bit_pattern_to_double(complex_magnitude(y));
    *out_re = complex_dd_atan2(complex_dd_make(x), complex_dd_make(ay));
    DoubleDouble im = dd_add(l, complex_dd_ln2());
    if ((double_to_bit_pattern(y) & 0x8000000000000000ull) != 0ull) {
        im = complex_dd_negate(im);
    }
    *out_im = im;
}

ULPGRAD_HD inline void complex_asin_impl(double x, double y, double* out_re,
                                         double* out_im) noexcept {
    if (complex_is_nan(x)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(x)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    if (complex_is_nan(y)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(y)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    const std::uint64_t x_bits = double_to_bit_pattern(x);
    const std::uint64_t y_bits = double_to_bit_pattern(y);
    const std::uint64_t x_mag = x_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t y_mag = y_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t sign = 0x8000000000000000ull;
    const std::uint64_t inf = 0x7FF0000000000000ull;
    const std::uint64_t pi2 = kComplex64Pi2Bits;
    if (y_mag == 0ull) {
        if (x_mag <= 0x3FF0000000000000ull) {
            *out_re = fp64::asin(x);
            *out_im = y;
        } else {
            const double ac = fp64::acosh(bit_pattern_to_double(x_mag));
            *out_re = bit_pattern_to_double(pi2 | (x_bits & sign));
            *out_im = bit_pattern_to_double(double_to_bit_pattern(ac) | (y_bits & sign));
        }
        return;
    }
    if (x_mag == 0ull) {
        *out_re = x;
        *out_im = fp64::asinh(y);
        return;
    }
    if (y_mag == inf) {
        if (x_mag == inf) {
            *out_re = bit_pattern_to_double(kComplex64Pi4Bits | (x_bits & sign));
        } else {
            *out_re = complex_signed_zero(x_bits & sign);
        }
        *out_im = bit_pattern_to_double(inf | (y_bits & sign));
        return;
    }
    if (x_mag == inf) {
        *out_re = bit_pattern_to_double(pi2 | (x_bits & sign));
        *out_im = bit_pattern_to_double(inf | (y_bits & sign));
        return;
    }
    const std::uint64_t max_mag = x_mag > y_mag ? x_mag : y_mag;
    if (max_mag >= kComplex64LargeMag) {
        DoubleDouble re{0.0, 0.0};
        DoubleDouble im{0.0, 0.0};
        complex_asin_large_dd(x, y, &re, &im);
        *out_re = complex_dd_to_double(re);
        *out_im = complex_dd_to_double(im);
        return;
    }
    DoubleDouble sin_u{0.0, 0.0};
    DoubleDouble cos_u{0.0, 0.0};
    DoubleDouble v{0.0, 0.0};
    complex_asin_core_public(x, y, &sin_u, &cos_u, &v);
    DoubleDouble u = complex_dd_atan2(sin_u, cos_u);
    DoubleDouble signed_v = v;
    if ((y_bits & sign) != 0ull) {
        signed_v = complex_dd_negate(signed_v);
    }
    *out_re = complex_dd_to_double(u);
    *out_im = complex_dd_to_double(signed_v);
}

ULPGRAD_HD inline void complex_acos_impl(double x, double y, double* out_re,
                                         double* out_im) noexcept {
    if (complex_is_nan(x)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(x)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    if (complex_is_nan(y)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(y)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    const std::uint64_t x_bits = double_to_bit_pattern(x);
    const std::uint64_t y_bits = double_to_bit_pattern(y);
    const std::uint64_t x_mag = x_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t y_mag = y_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t sign = 0x8000000000000000ull;
    const std::uint64_t inf = 0x7FF0000000000000ull;
    const std::uint64_t pi2 = kComplex64Pi2Bits;
    if (y_mag == inf) {
        std::uint64_t re_bits = pi2;
        if (x_mag == inf) {
            re_bits = (x_bits & sign) != 0ull ? kComplex64ThreePi4Bits : kComplex64Pi4Bits;
        }
        *out_re = bit_pattern_to_double(re_bits);
        *out_im = bit_pattern_to_double(inf | ((y_bits ^ sign) & sign));
        return;
    }
    if (y_mag == 0ull) {
        if (x_mag <= 0x3FF0000000000000ull) {
            *out_re = fp64::acos(x);
            *out_im = complex_negate(y);
        } else {
            const double ac = fp64::acosh(bit_pattern_to_double(x_mag));
            const double signed_ac = bit_pattern_to_double(double_to_bit_pattern(ac) |
                                                           (y_bits & sign));
            *out_re = (x_bits & sign) != 0ull ? bit_pattern_to_double(kComplex64PiBits)
                                             : complex_signed_zero(0ull);
            *out_im = complex_negate(signed_ac);
        }
        return;
    }
    if (x_mag == inf) {
        *out_re = (x_bits & sign) != 0ull ? bit_pattern_to_double(kComplex64PiBits)
                                         : complex_signed_zero(0ull);
        *out_im = bit_pattern_to_double(inf | ((y_bits ^ sign) & sign));
        return;
    }
    if (x_mag == 0ull) {
        *out_re = bit_pattern_to_double(pi2);
        *out_im = complex_negate(fp64::asinh(y));
        return;
    }
    const std::uint64_t max_mag = x_mag > y_mag ? x_mag : y_mag;
    if (max_mag >= kComplex64LargeMag) {
        DoubleDouble asin_re{0.0, 0.0};
        DoubleDouble asin_im{0.0, 0.0};
        complex_asin_large_dd(x, y, &asin_re, &asin_im);
        const double ay = bit_pattern_to_double(y_mag);
        const DoubleDouble re = complex_dd_atan2(complex_dd_make(ay), complex_dd_make(x));
        const DoubleDouble im = complex_dd_negate(asin_im);
        *out_re = complex_dd_to_double(re);
        *out_im = complex_dd_to_double(im);
        return;
    }
    DoubleDouble sin_u{0.0, 0.0};
    DoubleDouble cos_u{0.0, 0.0};
    DoubleDouble v{0.0, 0.0};
    complex_asin_core_public(x, y, &sin_u, &cos_u, &v);
    const DoubleDouble real = complex_dd_atan2(cos_u, sin_u);
    DoubleDouble signed_v = v;
    if ((y_bits & sign) != 0ull) {
        signed_v = complex_dd_negate(signed_v);
    }
    const DoubleDouble im = complex_dd_negate(signed_v);
    *out_re = complex_dd_to_double(real);
    *out_im = complex_dd_to_double(im);
}

ULPGRAD_HD inline void complex_atan_impl(double x, double y, double* out_re,
                                         double* out_im) noexcept {
    if (complex_is_nan(x)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(x)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    if (complex_is_nan(y)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(y)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    const std::uint64_t x_bits = double_to_bit_pattern(x);
    const std::uint64_t y_bits = double_to_bit_pattern(y);
    const std::uint64_t x_mag = x_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t y_mag = y_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t sign = 0x8000000000000000ull;
    const std::uint64_t inf = 0x7FF0000000000000ull;
    const std::uint64_t pi2 = kComplex64Pi2Bits;
    if (y_mag == 0ull) {
        *out_re = fp64::atan(x);
        *out_im = y;
        return;
    }
    if (x_mag == 0ull) {
        if (y_mag < 0x3FF0000000000000ull) {
            *out_re = x;
            *out_im = fp64::atanh(y);
            return;
        }
        if (y_mag == 0x3FF0000000000000ull) {
            *out_re = x;
            *out_im = bit_pattern_to_double(inf | (y_bits & sign));
            return;
        }
        const double re = bit_pattern_to_double(pi2 | (x_bits & sign));
        if (y_mag == inf) {
            *out_re = re;
            *out_im = complex_signed_zero(y_bits);
            return;
        }
        const double ay = bit_pattern_to_double(y_mag);
        const DoubleDouble minus_one = dd_add(complex_dd_make(ay), DoubleDouble{-1.0, 0.0});
        const DoubleDouble plus_one = dd_add(complex_dd_make(ay), DoubleDouble{1.0, 0.0});
        const DoubleDouble ratio_dd = complex_dd_div(plus_one, minus_one);
        const DoubleDouble half = complex_dd_scale(complex_dd_log_positive(ratio_dd), -1);
        const double im = complex_dd_to_double(half);
        *out_re = re;
        *out_im = bit_pattern_to_double(double_to_bit_pattern(im) | (y_bits & sign));
        return;
    }
    if (x_mag == inf || y_mag == inf) {
        *out_re = bit_pattern_to_double(pi2 | (x_bits & sign));
        *out_im = complex_signed_zero(y_bits);
        return;
    }
    const std::uint64_t max_mag = x_mag > y_mag ? x_mag : y_mag;
    if (max_mag >= kComplex64LargeMag) {
        const int e = complex_exponent_of(bit_pattern_to_double(max_mag));
        const double xs = complex_scale_value(x, -e);
        const double ys = complex_scale_value(y, -e);
        const DoubleDouble r2 =
            dd_add(complex_two_prod(xs, xs), complex_two_prod(ys, ys));
        const DoubleDouble q_re = complex_dd_div(complex_dd_make(xs), r2);
        const DoubleDouble q_im = complex_dd_div(complex_dd_make(ys), r2);
        const DoubleDouble w_re = complex_dd_scale(q_re, -e);
        const DoubleDouble w_im_scaled = complex_dd_scale(q_im, -e);
        DoubleDouble base_pi2 = complex_dd_pi2();
        if ((x_bits & sign) != 0ull) {
            base_pi2 = complex_dd_negate(base_pi2);
        }
        const DoubleDouble re = dd_add(base_pi2, complex_dd_negate(w_re));
        double im = complex_dd_to_double(w_im_scaled);
        if (complex_is_zero(im)) {
            im = complex_signed_zero(y_bits & sign);
        }
        *out_re = complex_dd_to_double(re);
        *out_im = im;
        return;
    }
    const DoubleDouble x2 = complex_two_prod(x, x);
    const DoubleDouble y2 = complex_two_prod(y, y);
    const DoubleDouble sum2 = dd_add(x2, y2);
    const DoubleDouble d = dd_add(DoubleDouble{1.0, 0.0}, complex_dd_negate(sum2));
    const DoubleDouble a = complex_dd_make(x + x);
    const DoubleDouble angle = complex_dd_atan2(a, d);
    const double re = complex_dd_to_double(complex_dd_scale(angle, -1));
    const DoubleDouble p1 = dd_add(DoubleDouble{1.0, 0.0}, complex_dd_make(y));
    const DoubleDouble m1 = dd_add(DoubleDouble{1.0, 0.0}, complex_dd_make(complex_negate(y)));
    const DoubleDouble den = dd_add(dd_mul(m1, m1), x2);
    const DoubleDouble four_y = complex_dd_scale(complex_dd_make(y), 2);
    double im = 0.0;
    bool used_log1p = false;
    if (!complex_is_zero(den.hi) && !complex_is_zero(four_y.hi)) {
        const DoubleDouble q = complex_dd_div(four_y, den);
        if (complex_dd_le(complex_dd_abs(q), DoubleDouble{0.5, 0.0})) {
            im = complex_dd_to_double(complex_dd_scale(complex_dd_log1p(q), -2));
            used_log1p = true;
        }
    }
    if (!used_log1p) {
        if (complex_is_zero(four_y.hi)) {
            im = 0.0;
        } else {
            const DoubleDouble h1 = complex_dd_hypot(complex_dd_make(x), p1);
            const DoubleDouble h2 = complex_dd_hypot(complex_dd_make(x), m1);
            const DoubleDouble ln1 = complex_dd_log_positive(h1);
            const DoubleDouble ln2 = complex_dd_log_positive(h2);
            const DoubleDouble diff = dd_add(ln1, complex_dd_negate(ln2));
            im = complex_dd_to_double(complex_dd_scale(diff, -1));
        }
    }
    *out_re = re;
    *out_im = im;
}

ULPGRAD_HD inline void complex_atanh_impl(double x, double y, double* out_re,
                                          double* out_im) noexcept {
    if (complex_is_nan(x)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(x)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    if (complex_is_nan(y)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(y)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    const std::uint64_t x_bits = double_to_bit_pattern(x);
    const std::uint64_t y_bits = double_to_bit_pattern(y);
    const std::uint64_t x_mag = x_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t y_mag = y_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t sign = 0x8000000000000000ull;
    const std::uint64_t inf = 0x7FF0000000000000ull;
    const std::uint64_t pi2 = kComplex64Pi2Bits;
    if (y_mag == 0ull) {
        if (x_mag < 0x3FF0000000000000ull) {
            *out_re = fp64::atanh(x);
            *out_im = y;
            return;
        }
        if (x_mag == 0x3FF0000000000000ull) {
            *out_re = bit_pattern_to_double(inf | (x_bits & sign));
            *out_im = y;
            return;
        }
        double half = 0.0;
        if (x_mag != inf) {
            const double ax = bit_pattern_to_double(x_mag);
            const DoubleDouble minus_one = dd_add(complex_dd_make(ax), DoubleDouble{-1.0, 0.0});
            const DoubleDouble plus_one = dd_add(complex_dd_make(ax), DoubleDouble{1.0, 0.0});
            const DoubleDouble ratio_dd = complex_dd_div(plus_one, minus_one);
            half = complex_dd_to_double(complex_dd_scale(complex_dd_log_positive(ratio_dd), -1));
        }
        *out_re = bit_pattern_to_double(double_to_bit_pattern(half) | (x_bits & sign));
        *out_im = bit_pattern_to_double(pi2 | (y_bits & sign));
        return;
    }
    if (x_mag == 0ull) {
        *out_re = x;
        *out_im = fp64::atan(y);
        return;
    }
    if (x_mag == inf || y_mag == inf) {
        *out_re = complex_signed_zero(x_bits);
        *out_im = bit_pattern_to_double(pi2 | (y_bits & sign));
        return;
    }
    const std::uint64_t max_mag = x_mag > y_mag ? x_mag : y_mag;
    if (max_mag >= kComplex64LargeMag) {
        const int e = complex_exponent_of(bit_pattern_to_double(max_mag));
        const double xs = complex_scale_value(x, -e);
        const double ys = complex_scale_value(y, -e);
        const DoubleDouble r2 =
            dd_add(complex_two_prod(xs, xs), complex_two_prod(ys, ys));
        const DoubleDouble q_re = complex_dd_div(complex_dd_make(xs), r2);
        const DoubleDouble q_im = complex_dd_div(complex_dd_make(ys), r2);
        const DoubleDouble w_re = complex_dd_scale(q_re, -e);
        const DoubleDouble w_im = complex_dd_negate(complex_dd_scale(q_im, -e));
        DoubleDouble base_pi2 = complex_dd_pi2();
        if ((y_bits & sign) != 0ull) {
            base_pi2 = complex_dd_negate(base_pi2);
        }
        const DoubleDouble im = dd_add(base_pi2, w_im);
        double re = complex_dd_to_double(w_re);
        if (complex_is_zero(re)) {
            re = complex_signed_zero(x_bits & sign);
        }
        *out_re = re;
        *out_im = complex_dd_to_double(im);
        return;
    }
    const DoubleDouble p1 = dd_add(DoubleDouble{1.0, 0.0}, complex_dd_make(x));
    const DoubleDouble m1 = dd_add(DoubleDouble{1.0, 0.0}, complex_dd_make(complex_negate(x)));
    const DoubleDouble y2 = complex_two_prod(y, y);
    const DoubleDouble den = dd_add(dd_mul(m1, m1), y2);
    const DoubleDouble four_x = complex_dd_scale(complex_dd_make(x), 2);
    double re = 0.0;
    bool used_log1p = false;
    if (!complex_is_zero(den.hi) && !complex_is_zero(four_x.hi)) {
        const DoubleDouble q = complex_dd_div(four_x, den);
        if (complex_dd_le(complex_dd_abs(q), DoubleDouble{0.5, 0.0})) {
            re = complex_dd_to_double(complex_dd_scale(complex_dd_log1p(q), -2));
            used_log1p = true;
        }
    }
    if (!used_log1p) {
        if (complex_is_zero(four_x.hi)) {
            re = 0.0;
        } else {
            const DoubleDouble h1 = complex_dd_hypot(p1, complex_dd_make(y));
            const DoubleDouble h2 = complex_dd_hypot(m1, complex_dd_make(y));
            const DoubleDouble ln1 = complex_dd_log_positive(h1);
            const DoubleDouble ln2 = complex_dd_log_positive(h2);
            const DoubleDouble diff = dd_add(ln1, complex_dd_negate(ln2));
            re = complex_dd_to_double(complex_dd_scale(diff, -1));
        }
    }
    const DoubleDouble u1 = complex_dd_atan2(complex_dd_make(y), p1);
    const DoubleDouble u2 = complex_dd_atan2(complex_dd_make(y), m1);
    const DoubleDouble sum = dd_add(u1, u2);
    const double im = complex_dd_to_double(complex_dd_scale(sum, -1));
    *out_re = re;
    *out_im = im;
}

// asinh on the closed right half-plane (x > 0), y non-zero.
ULPGRAD_HD inline void complex_asinh_positive_dd(double x, double y, DoubleDouble* out_re,
                                                 DoubleDouble* out_im) noexcept {
    const std::uint64_t x_mag = complex_magnitude(x);
    const std::uint64_t y_mag = complex_magnitude(y);
    const std::uint64_t max_mag = x_mag > y_mag ? x_mag : y_mag;
    if (max_mag >= kComplex64LargeMag) {
        const DoubleDouble l = complex_log_magnitude_dd(x, y);
        *out_re = dd_add(l, complex_dd_ln2());
        *out_im = complex_dd_atan2(complex_dd_make(y), complex_dd_make(x));
        return;
    }
    DoubleDouble sin_u{0.0, 0.0};
    DoubleDouble cos_u{0.0, 0.0};
    DoubleDouble v{0.0, 0.0};
    complex_asin_core_public(-y, x, &sin_u, &cos_u, &v);
    const DoubleDouble u = complex_dd_atan2(sin_u, cos_u);
    *out_re = v;
    *out_im = complex_dd_negate(u);
}

ULPGRAD_HD inline void complex_asinh_impl(double x, double y, double* out_re,
                                          double* out_im) noexcept {
    if (complex_is_nan(x)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(x)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    if (complex_is_nan(y)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(y)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    const std::uint64_t x_bits = double_to_bit_pattern(x);
    const std::uint64_t y_bits = double_to_bit_pattern(y);
    const std::uint64_t x_mag = x_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t y_mag = y_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t sign = 0x8000000000000000ull;
    const std::uint64_t inf = 0x7FF0000000000000ull;
    if (y_mag == 0ull) {
        *out_re = fp64::asinh(x);
        *out_im = y;
        return;
    }
    if (x_mag == 0ull) {
        if (y_mag <= 0x3FF0000000000000ull) {
            *out_re = x;
            *out_im = fp64::asin(y);
        } else {
            const double ac = fp64::acosh(bit_pattern_to_double(y_mag));
            *out_re = bit_pattern_to_double(double_to_bit_pattern(ac) | (x_bits & sign));
            *out_im = bit_pattern_to_double(kComplex64Pi2Bits | (y_bits & sign));
        }
        return;
    }
    if (y_mag == inf) {
        *out_re = bit_pattern_to_double(inf | (x_bits & sign));
        const std::uint64_t im_base =
            x_mag == inf ? kComplex64Pi4Bits : kComplex64Pi2Bits;
        *out_im = bit_pattern_to_double(im_base | (y_bits & sign));
        return;
    }
    if (x_mag == inf) {
        *out_re = bit_pattern_to_double(inf | (x_bits & sign));
        *out_im = complex_signed_zero(y_bits);
        return;
    }
    if ((x_bits & sign) == 0ull) {
        DoubleDouble re{0.0, 0.0};
        DoubleDouble im{0.0, 0.0};
        complex_asinh_positive_dd(x, y, &re, &im);
        *out_re = complex_dd_to_double(re);
        *out_im = complex_dd_to_double(im);
        return;
    }
    DoubleDouble re{0.0, 0.0};
    DoubleDouble im{0.0, 0.0};
    complex_asinh_positive_dd(complex_negate(x), complex_negate(y), &re, &im);
    *out_re = complex_dd_to_double(complex_dd_negate(re));
    *out_im = complex_dd_to_double(complex_dd_negate(im));
}

// acosh positive-x branch in double-double: re = |v|, im = signed atan2(cos, sin).
ULPGRAD_HD inline void complex_acosh_positive_dd(double x, double y, DoubleDouble* out_re,
                                                 DoubleDouble* out_im) noexcept {
    const std::uint64_t x_mag = complex_magnitude(x);
    const std::uint64_t y_mag = complex_magnitude(y);
    const std::uint64_t max_mag = x_mag > y_mag ? x_mag : y_mag;
    if (max_mag >= kComplex64LargeMag) {
        const DoubleDouble l = complex_log_magnitude_dd(x, y);
        *out_re = dd_add(l, complex_dd_ln2());
        *out_im = complex_dd_atan2(complex_dd_make(y), complex_dd_make(x));
        return;
    }
    DoubleDouble sin_u{0.0, 0.0};
    DoubleDouble cos_u{0.0, 0.0};
    DoubleDouble v{0.0, 0.0};
    complex_asin_core_public(x, y, &sin_u, &cos_u, &v);
    DoubleDouble real = complex_dd_atan2(cos_u, sin_u);
    if ((double_to_bit_pattern(y) & 0x8000000000000000ull) != 0ull) {
        real = complex_dd_negate(real);
    }
    *out_re = v;
    *out_im = real;
}

ULPGRAD_HD inline void complex_acosh_impl(double x, double y, double* out_re,
                                          double* out_im) noexcept {
    if (complex_is_nan(x)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(x)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    if (complex_is_nan(y)) {
        const double nan = bit_pattern_to_double(complex_opaque_bits(double_to_bit_pattern(y)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    const std::uint64_t x_bits = double_to_bit_pattern(x);
    const std::uint64_t y_bits = double_to_bit_pattern(y);
    const std::uint64_t x_mag = x_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t y_mag = y_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t sign = 0x8000000000000000ull;
    const std::uint64_t inf = 0x7FF0000000000000ull;
    if (y_mag == 0ull) {
        if ((x_bits & sign) == 0ull && x_mag >= 0x3FF0000000000000ull) {
            *out_re = fp64::acosh(x);
            *out_im = y;
            return;
        }
        if (x_mag <= 0x3FF0000000000000ull) {
            *out_re = complex_signed_zero(0ull);
            *out_im = bit_pattern_to_double(double_to_bit_pattern(fp64::acos(x)) |
                                            (y_bits & sign));
            return;
        }
        *out_re = fp64::acosh(bit_pattern_to_double(x_mag));
        *out_im = bit_pattern_to_double(kComplex64PiBits | (y_bits & sign));
        return;
    }
    if (y_mag == inf) {
        std::uint64_t im_bits = kComplex64Pi2Bits;
        if (x_mag == inf) {
            im_bits = (x_bits & sign) != 0ull ? kComplex64ThreePi4Bits : kComplex64Pi4Bits;
        }
        *out_re = bit_pattern_to_double(inf);
        *out_im = bit_pattern_to_double(im_bits | (y_bits & sign));
        return;
    }
    if (x_mag == 0ull) {
        *out_re = fp64::asinh(bit_pattern_to_double(y_mag));
        *out_im = bit_pattern_to_double(kComplex64Pi2Bits | (y_bits & sign));
        return;
    }
    if (x_mag == inf) {
        *out_re = bit_pattern_to_double(inf);
        if ((x_bits & sign) == 0ull) {
            *out_im = complex_signed_zero(y_bits);
        } else {
            *out_im = bit_pattern_to_double(kComplex64PiBits | (y_bits & sign));
        }
        return;
    }
    if ((x_bits & sign) == 0ull) {
        DoubleDouble re{0.0, 0.0};
        DoubleDouble im{0.0, 0.0};
        complex_acosh_positive_dd(x, y, &re, &im);
        *out_re = complex_dd_to_double(re);
        *out_im = complex_dd_to_double(im);
        return;
    }
    DoubleDouble rpos{0.0, 0.0};
    DoubleDouble ipos{0.0, 0.0};
    complex_acosh_positive_dd(complex_negate(x), complex_negate(y), &rpos, &ipos);
    DoubleDouble pi_value = complex_dd_pi();
    if ((y_bits & sign) != 0ull) {
        pi_value = complex_dd_negate(pi_value);
    }
    *out_re = complex_dd_to_double(rpos);
    *out_im = complex_dd_to_double(dd_add(ipos, pi_value));
}

// --- pow: P1-P8 -------------------------------------------------------------- //

struct complex_pow_block {
    double re;
    double im;
    int exponent;
};

[[nodiscard]] ULPGRAD_HD inline int complex_pow_clamp_exponent(int e) noexcept {
    if (e > kComplex64PowExponentCap) {
        return kComplex64PowExponentCap;
    }
    if (e < -kComplex64PowExponentCap) {
        return -kComplex64PowExponentCap;
    }
    return e;
}

[[nodiscard]] ULPGRAD_HD inline complex_pow_block complex_pow_normalize(
        complex_pow_block v) noexcept {
    while (true) {
        const std::uint64_t max_mag = complex_max_mag(v.re, v.im);
        if (max_mag == 0ull || max_mag >= 0x7FF0000000000000ull) {
            return v;
        }
        if (max_mag >= kComplex64PowLargeMag) {
            v.re = complex_scale_value(v.re, -kComplex64PowRescale);
            v.im = complex_scale_value(v.im, -kComplex64PowRescale);
            v.exponent = complex_pow_clamp_exponent(v.exponent + kComplex64PowRescale);
            continue;
        }
        if (max_mag <= kComplex64PowSmallMag) {
            v.re = complex_scale_value(v.re, kComplex64PowRescale);
            v.im = complex_scale_value(v.im, kComplex64PowRescale);
            v.exponent = complex_pow_clamp_exponent(v.exponent - kComplex64PowRescale);
            continue;
        }
        return v;
    }
}

[[nodiscard]] ULPGRAD_HD inline double complex_canonical_positive_nan(double v) noexcept {
    return complex_is_nan(v) ? complex_positive_qnan() : v;
}

[[nodiscard]] ULPGRAD_HD inline complex_pow_block complex_pow_block_mul(
        complex_pow_block a, complex_pow_block b) noexcept {
    complex_pow_block result{0.0, 0.0, 0};
    complex_mul(a.re, a.im, b.re, b.im, &result.re, &result.im);
    result.re = complex_canonical_positive_nan(result.re);
    result.im = complex_canonical_positive_nan(result.im);
    result.exponent =
        complex_pow_clamp_exponent(a.exponent + b.exponent);
    return complex_pow_normalize(result);
}

ULPGRAD_HD inline void complex_pow_impl(double x, double y, double a, double b,
                                        double* out_re, double* out_im) noexcept {
    const std::uint64_t x_bits = double_to_bit_pattern(x);
    const std::uint64_t y_bits = double_to_bit_pattern(y);
    const std::uint64_t a_bits = double_to_bit_pattern(a);
    const std::uint64_t b_bits = double_to_bit_pattern(b);
    const std::uint64_t x_mag = x_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t y_mag = y_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t a_mag = a_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t b_mag = b_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t sign = 0x8000000000000000ull;
    // P1: w = +-0 +- i0 gives 1 + 0i even for a NaN base.
    if (a_mag == 0ull && b_mag == 0ull) {
        *out_re = 1.0;
        *out_im = complex_signed_zero(0ull);
        return;
    }
    // P2: z = 1 +- i0 gives 1 + 0i even for a NaN or infinite exponent.
    if (x_bits == 0x3FF0000000000000ull && y_mag == 0ull) {
        *out_re = 1.0;
        *out_im = complex_signed_zero(0ull);
        return;
    }
    // P3: any NaN input poisons both components with the first payload.
    double nan_value = 0.0;
    if (complex_first_nan(x, y, a, b, &nan_value)) {
        const double nan = bit_pattern_to_double(
            complex_opaque_bits(double_to_bit_pattern(nan_value)));
        *out_re = nan;
        *out_im = nan;
        return;
    }
    // P4: a zero base.
    if (x_mag == 0ull && y_mag == 0ull) {
        if (b_mag == 0ull) {
            if ((a_bits & sign) == 0ull) {
                *out_re = complex_signed_zero(0ull);
                *out_im = complex_signed_zero(0ull);
            } else {
                *out_re = bit_pattern_to_double(0x7FF0000000000000ull);
                *out_im = complex_signed_zero(0ull);
            }
            return;
        }
        const double q = complex_positive_qnan();
        *out_re = q;
        *out_im = q;
        return;
    }
    // P5: w real finite integer, exponentiation by squaring with block rescaling.
    if (b_mag == 0ull && pow_is_integer64(a_bits)) {
        double base_re = x;
        double base_im = y;
        if ((a_bits & sign) != 0ull) {
            complex_div(1.0, 0.0, x, y, &base_re, &base_im);
            base_re = complex_canonical_positive_nan(base_re);
            base_im = complex_canonical_positive_nan(base_im);
        }
        const int exponent_field = static_cast<int>(a_mag >> 52) - 1023;
        const std::uint64_t significand =
            (a_mag & 0x000FFFFFFFFFFFFFull) | 0x0010000000000000ull;
        int shift = 0;
        std::uint64_t mantissa = 0ull;
        if (exponent_field >= 52) {
            shift = exponent_field - 52;
            mantissa = significand;
        } else {
            mantissa = significand >> (52 - exponent_field);
        }
        int bit_length = 0;
        for (std::uint64_t probe = mantissa; probe != 0ull; probe >>= 1) {
            ++bit_length;
        }
        complex_pow_block accumulator{1.0, 0.0, 0};
        complex_pow_block base{base_re, base_im, 0};
        base = complex_pow_normalize(base);
        const int total_bits = shift + bit_length;
        for (int position = 0; position < total_bits; ++position) {
            const bool set =
                position >= shift &&
                ((mantissa >> (position - shift)) & 1ull) != 0ull;
            if (set) {
                accumulator = complex_pow_block_mul(accumulator, base);
            }
            if (position + 1 < total_bits) {
                base = complex_pow_block_mul(base, base);
            }
        }
        *out_re = complex_scale_value(accumulator.re, accumulator.exponent);
        *out_im = complex_scale_value(accumulator.im, accumulator.exponent);
        return;
    }
    // P6: z real, w real finite non-integer.
    if (y_mag == 0ull && b_mag == 0ull && a_mag < 0x7FF0000000000000ull) {
        const double magnitude = bit_pattern_to_double(x_mag);
        const double r = fp64::pow(magnitude, a);
        if ((x_bits & sign) == 0ull) {
            *out_re = r;
            *out_im = complex_signed_zero((y_bits ^ a_bits) & sign);
            return;
        }
        double sine = 0.0;
        double cosine = 0.0;
        complex_sin_cos_pi_double(a, &sine, &cosine);
        if ((y_bits & sign) != 0ull) {
            sine = complex_negate_result(sine);
        }
        *out_re = complex_guard_zero(r, cosine);
        *out_im = complex_guard_zero(r, sine);
        return;
    }
    // P7: z real positive finite or +inf, w real +-inf.
    if (y_mag == 0ull && b_mag == 0ull && a_mag == 0x7FF0000000000000ull &&
        (x_bits & sign) == 0ull && x_mag != 0ull) {
        *out_re = fp64::pow(x, a);
        *out_im = complex_signed_zero((y_bits ^ a_bits) & sign);
        return;
    }
    // P8: general path.
    const bool x_inf = x_mag == 0x7FF0000000000000ull;
    const bool y_inf = y_mag == 0x7FF0000000000000ull;
    const bool a_inf = a_mag == 0x7FF0000000000000ull;
    const bool b_inf = b_mag == 0x7FF0000000000000ull;
    const bool direct = x_inf || y_inf || a_inf || b_inf ||
                        a_mag >= kComplex64PowHugeMag || b_mag >= kComplex64PowHugeMag;
    const bool negative_real = (x_bits & sign) != 0ull && y_mag == 0ull;
    if (direct) {
        const double l_d = complex_log_abs(x, y);
        double theta_d = 0.0;
        if (negative_real) {
            theta_d = bit_pattern_to_double(kComplex64PiBits | (y_bits & sign));
        } else {
            theta_d = fp64::atan2(y, x);
        }
        const double a_l = complex_product_ieee(a, l_d);
        const double b_theta = complex_product_ieee(b, theta_d);
        const double a_d = complex_sum_ieee(a_l, complex_negate_result(b_theta));
        const double b_d = complex_sum_ieee(complex_product_ieee(a, theta_d),
                                            complex_product_ieee(b, l_d));
        const double e = fp64::exp(a_d);
        double sine = 0.0;
        double cosine = 0.0;
        fp64::sincos(b_d, &sine, &cosine);
        *out_re = complex_guard_zero(e, cosine);
        *out_im = complex_guard_zero(e, sine);
        return;
    }
    const DoubleDouble l_dd = complex_log_magnitude_dd(x, y);
    DoubleDouble theta_dd{0.0, 0.0};
    if (negative_real) {
        theta_dd = complex_dd_make(
            bit_pattern_to_double(kComplex64PiBits | (y_bits & sign)));
    } else {
        theta_dd = complex_dd_atan2(complex_dd_make(y), complex_dd_make(x));
    }
    const DoubleDouble a_dd = complex_dd_make(a);
    const DoubleDouble b_dd = complex_dd_make(b);
    const DoubleDouble a_l_dd = dd_mul(a_dd, l_dd);
    const DoubleDouble b_theta_dd = dd_mul(b_dd, theta_dd);
    const DoubleDouble A = dd_add(a_l_dd, complex_dd_negate(b_theta_dd));
    const DoubleDouble B = dd_add(dd_mul(a_dd, theta_dd), dd_mul(b_dd, l_dd));
    const double scaled = A.hi * exp_coeffs::inv_ln2;
    double magnitude = 0.0;
    if (scaled >= pow_coeffs::k_overflow_limit) {
        magnitude = bit_pattern_to_double(0x7FF0000000000000ull);
    } else if (scaled <= pow_coeffs::k_underflow_limit) {
        magnitude = 0.0;
    } else {
        magnitude = exp_from_pair(A.hi, A.lo);
    }
    double s1 = 0.0;
    double c1 = 0.0;
    double s2 = 0.0;
    double c2 = 0.0;
    fp64::sincos(B.hi, &s1, &c1);
    fp64::sincos(B.lo, &s2, &c2);
    const double c_b = complex_sum_ieee(complex_product_ieee(c1, c2),
                                        complex_negate_result(complex_product_ieee(s1, s2)));
    const double s_b = complex_sum_ieee(complex_product_ieee(s1, c2),
                                        complex_product_ieee(c1, s2));
    *out_re = complex_scaled_product(magnitude, c_b);
    *out_im = complex_scaled_product(magnitude, s_b);
}
}  // namespace detail
}  // namespace fp64
}  // namespace ulpgrad
