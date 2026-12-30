// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/fp64/detail/fp64_bits.h>

#include <cstdint>

namespace ulpgrad {
namespace fp64 {
namespace detail {

// True when the bit pattern is a NaN.
[[nodiscard]] ULPGRAD_HD inline bool complex_is_nan_bits(std::uint64_t bits) noexcept {
    return (bits & 0x7FFFFFFFFFFFFFFFull) > 0x7FF0000000000000ull;
}

// True when the pattern is a NaN.
[[nodiscard]] ULPGRAD_HD inline bool complex_is_nan(double x) noexcept {
    return complex_is_nan_bits(double_to_bit_pattern(x));
}

// Zero test on the bit pattern.
[[nodiscard]] ULPGRAD_HD inline bool complex_is_zero(double x) noexcept {
    return (double_to_bit_pattern(x) & 0x7FFFFFFFFFFFFFFFull) == 0ull;
}

// True when the pattern is an infinity.
[[nodiscard]] ULPGRAD_HD inline bool complex_is_inf(double x) noexcept {
    return (double_to_bit_pattern(x) & 0x7FFFFFFFFFFFFFFFull) == 0x7FF0000000000000ull;
}

[[nodiscard]] ULPGRAD_HD inline std::uint64_t complex_magnitude(double x) noexcept {
    return double_to_bit_pattern(x) & 0x7FFFFFFFFFFFFFFFull;
}

// First NaN in (a, b, c, d) order, payload kept.
[[nodiscard]] ULPGRAD_HD inline bool complex_first_nan(double a, double b, double c, double d,
                                                       double* value) noexcept {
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

// Opaque bits: a volatile read on the NaN path stops icpx folding the select into an FP op.
[[nodiscard]] ULPGRAD_HD inline std::uint64_t complex_opaque_bits(std::uint64_t bits) noexcept {
    volatile std::uint64_t keep = bits;
    return keep;
}

// Canonical positive quiet NaN for every computed invalid result.
[[nodiscard]] ULPGRAD_HD inline double complex_positive_qnan() noexcept {
    return bit_pattern_to_double(0x7FF8000000000000ull);
}

// Zero with the sign bit passed in.
[[nodiscard]] ULPGRAD_HD inline double complex_signed_zero(std::uint64_t sign) noexcept {
    return bit_pattern_to_double(sign & 0x8000000000000000ull);
}

// Sign flip on the bit pattern, NaN payload included: operands only.
[[nodiscard]] ULPGRAD_HD inline double complex_negate(double x) noexcept {
#ifdef __CUDA_ARCH__
    // ptx: nvcc turns this xor into neg.f64 for sm_100 and sm_120, and that op canonicalises a NaN
    std::uint64_t bits = double_to_bit_pattern(x);
    asm("xor.b64 %0, %0, 0x8000000000000000;" : "+l"(bits));
    return bit_pattern_to_double(bits);
#else
    return bit_pattern_to_double(double_to_bit_pattern(x) ^ 0x8000000000000000ull);
#endif
}

// Sign flip of a computed result, leaving a NaN sign alone.
[[nodiscard]] ULPGRAD_HD inline double complex_negate_result(double x) noexcept {
    const std::uint64_t bits = double_to_bit_pattern(x);
    if (complex_is_nan_bits(bits)) {
        return bit_pattern_to_double(complex_opaque_bits(bits));
    }
    return bit_pattern_to_double(bits ^ 0x8000000000000000ull);
}

// Floor log2 of a finite non-zero double, subnormal arguments included.
[[nodiscard]] ULPGRAD_HD inline int complex_exponent_of(double x) noexcept {
    const std::uint64_t magnitude = complex_magnitude(x);
    const std::uint64_t field = magnitude >> 52;
    if (field != 0ull) {
        return static_cast<int>(field) - 1023;
    }
    return significant_bits(magnitude) - 1075;
}

// x * 2^k with the sign reapplied on the bits; subnormals are normalised before scale_by_pow2.
[[nodiscard]] ULPGRAD_HD inline double complex_scale_value(double x, int k) noexcept {
    const std::uint64_t bits = double_to_bit_pattern(x);
    const std::uint64_t magnitude = bits & 0x7FFFFFFFFFFFFFFFull;
    if (magnitude == 0ull || magnitude >= 0x7FF0000000000000ull) {
        return x;
    }
    std::uint64_t normal_bits = magnitude;
    int shift = 0;
    if (magnitude < 0x0010000000000000ull) {
        const int width = significant_bits(magnitude);
        shift = 53 - width;
        normal_bits = (magnitude << shift) & 0x000FFFFFFFFFFFFFull;
        normal_bits |= 0x0010000000000000ull;
    }
    const double scaled = scale_by_pow2(bit_pattern_to_double(normal_bits), k - shift);
    return bit_pattern_to_double(double_to_bit_pattern(scaled) | (bits & 0x8000000000000000ull));
}

// a + b in IEEE round-to-nearest, payload-first NaN rule and canonical invalid.
// Sum computed unconditionally, special cases override the bits: an icpx select could quiet sNaN.
[[nodiscard]] ULPGRAD_HD inline double complex_sum_ieee(double a, double b) noexcept {
    const std::uint64_t ab = double_to_bit_pattern(a);
    const std::uint64_t bb = double_to_bit_pattern(b);
    const std::uint64_t am = ab & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t bm = bb & 0x7FFFFFFFFFFFFFFFull;
    const double sum = a + b;
    std::uint64_t bits = double_to_bit_pattern(sum);
    if (complex_is_nan_bits(ab)) {
        bits = complex_opaque_bits(ab);
    } else if (complex_is_nan_bits(bb)) {
        bits = complex_opaque_bits(bb);
    } else if (am == 0x7FF0000000000000ull || bm == 0x7FF0000000000000ull) {
        if (am == 0x7FF0000000000000ull && bm == 0x7FF0000000000000ull &&
            ((ab ^ bb) & 0x8000000000000000ull) != 0ull) {
            bits = 0x7FF8000000000000ull;
        } else {
            bits = am == 0x7FF0000000000000ull ? ab : bb;
        }
    } else if (am == 0ull && bm == 0ull) {
        bits = (ab & bb) & 0x8000000000000000ull;
    }
    return bit_pattern_to_double(bits);
}

// a * b in one rounded IEEE product; the -0 keeps the sign of a zero product.
[[nodiscard]] ULPGRAD_HD inline double complex_product_ieee(double a, double b) noexcept {
    const std::uint64_t ab = double_to_bit_pattern(a);
    const std::uint64_t bb = double_to_bit_pattern(b);
    const std::uint64_t am = ab & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t bm = bb & 0x7FFFFFFFFFFFFFFFull;
    const double product = ULPGRAD_FMA64(a, b, -0.0);
    std::uint64_t bits = double_to_bit_pattern(product);
    if (complex_is_nan_bits(ab)) {
        bits = complex_opaque_bits(ab);
    } else if (complex_is_nan_bits(bb)) {
        bits = complex_opaque_bits(bb);
    } else if ((am == 0ull && bm == 0x7FF0000000000000ull) ||
               (am == 0x7FF0000000000000ull && bm == 0ull)) {
        bits = 0x7FF8000000000000ull;
    }
    return bit_pattern_to_double(bits);
}

// a / b in IEEE round-to-nearest, payload-first NaN rule and canonical invalid.
[[nodiscard]] ULPGRAD_HD inline double complex_div_ieee(double a, double b) noexcept {
    const std::uint64_t ab = double_to_bit_pattern(a);
    const std::uint64_t bb = double_to_bit_pattern(b);
    const std::uint64_t am = ab & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t bm = bb & 0x7FFFFFFFFFFFFFFFull;
    const double quotient = a / b;
    std::uint64_t bits = double_to_bit_pattern(quotient);
    if (complex_is_nan_bits(ab)) {
        bits = complex_opaque_bits(ab);
    } else if (complex_is_nan_bits(bb)) {
        bits = complex_opaque_bits(bb);
    } else if ((am == 0ull && bm == 0ull) ||
               (am == 0x7FF0000000000000ull && bm == 0x7FF0000000000000ull)) {
        bits = 0x7FF8000000000000ull;
    }
    return bit_pattern_to_double(bits);
}

// (a_re + i a_im) * (b_re + i b_im): any NaN poisons both components with the first payload.
ULPGRAD_HD inline void complex_mul(double a_re, double a_im, double b_re, double b_im,
                                   double* out_re, double* out_im) noexcept {
    double nan_value = 0.0;
    if (complex_first_nan(a_re, a_im, b_re, b_im, &nan_value)) {
        const double nan_bits = bit_pattern_to_double(
            complex_opaque_bits(double_to_bit_pattern(nan_value)));
        *out_re = nan_bits;
        *out_im = nan_bits;
        return;
    }
    const double ac = complex_product_ieee(a_re, b_re);
    const double bd = complex_product_ieee(complex_negate(a_im), b_im);
    *out_re = complex_sum_ieee(ac, bd);
    const double ad = complex_product_ieee(a_re, b_im);
    const double bc = complex_product_ieee(a_im, b_re);
    *out_im = complex_sum_ieee(ad, bc);
}

// The real part of a Smith step: (x + y * r) / den with the underflow-safe fallbacks.
[[nodiscard]] ULPGRAD_HD inline double complex_smith_part(double x, double y, double big,
                                                          double small, double r,
                                                          double den) noexcept {
    if (!complex_is_zero(r)) {
        const double yr = complex_product_ieee(y, r);
        if (!complex_is_zero(yr)) {
            return complex_div_ieee(complex_sum_ieee(x, yr), den);
        }
        const double first = complex_div_ieee(x, den);
        const double second = complex_product_ieee(complex_div_ieee(y, den), r);
        return complex_sum_ieee(first, second);
    }
    const double t = complex_product_ieee(small, complex_div_ieee(y, big));
    return complex_div_ieee(complex_sum_ieee(x, t), den);
}

// Prescaling constants of the Baudin-Smith step, on the binary64 patterns.
constexpr std::uint64_t kComplex64OverflowMag = 0x7FDFFFFFFFFFFFFFull;         // DBL_MAX / 2
constexpr std::uint64_t kComplex64UnderflowMag = 0x0360000000000000ull;        // 2^-969
constexpr int kComplex64PrescaleUp = 105;                                      // 2^105
constexpr std::uint64_t kComplex64OneMag = 0x3FF0000000000000ull;
constexpr std::uint64_t kComplex64ScaledOverflowMag = 0x794FFFFFFFFFFFFFull;  // (DBL_MAX / 2) / 2^105

[[nodiscard]] ULPGRAD_HD inline std::uint64_t complex_max_mag(double a, double b) noexcept {
    const std::uint64_t am = complex_magnitude(a);
    const std::uint64_t bm = complex_magnitude(b);
    return am > bm ? am : bm;
}

// (a_re + i a_im) / (b_re + i b_im): Smith on the bits with power-of-two prescaling.
ULPGRAD_HD inline void complex_div(double a_re, double a_im, double b_re, double b_im,
                                   double* out_re, double* out_im) noexcept {
    double nan_value = 0.0;
    if (complex_first_nan(a_re, a_im, b_re, b_im, &nan_value)) {
        const double nan_bits = bit_pattern_to_double(
            complex_opaque_bits(double_to_bit_pattern(nan_value)));
        *out_re = nan_bits;
        *out_im = nan_bits;
        return;
    }
    const std::uint64_t c_mag = complex_magnitude(b_re);
    const std::uint64_t d_mag = complex_magnitude(b_im);
    if (c_mag == 0ull && d_mag == 0ull) {
        const double q = complex_positive_qnan();
        *out_re = q;
        *out_im = q;
        return;
    }
    if (d_mag == 0ull) {
        *out_re = complex_div_ieee(a_re, b_re);
        *out_im = complex_div_ieee(a_im, b_re);
        return;
    }
    if (c_mag == 0ull) {
        *out_re = complex_div_ieee(a_im, b_im);
        *out_im = complex_negate_result(complex_div_ieee(a_re, b_im));
        return;
    }
    double a = a_re;
    double b = a_im;
    double c = b_re;
    double d = b_im;
    int scale_exp = 0;
    if (complex_max_mag(a, b) >= kComplex64OverflowMag) {
        a = complex_scale_value(a, -1);
        b = complex_scale_value(b, -1);
        scale_exp += 1;
    }
    if (complex_max_mag(c, d) >= kComplex64OverflowMag) {
        c = complex_scale_value(c, -1);
        d = complex_scale_value(d, -1);
        scale_exp -= 1;
    }
    if (complex_max_mag(a, b) <= kComplex64UnderflowMag) {
        a = complex_scale_value(a, kComplex64PrescaleUp);
        b = complex_scale_value(b, kComplex64PrescaleUp);
        scale_exp -= kComplex64PrescaleUp;
    }
    if (complex_max_mag(c, d) <= kComplex64UnderflowMag) {
        c = complex_scale_value(c, kComplex64PrescaleUp);
        d = complex_scale_value(d, kComplex64PrescaleUp);
        scale_exp += kComplex64PrescaleUp;
    }
    if (complex_max_mag(c, d) < kComplex64OneMag &&
        complex_max_mag(a, b) < kComplex64ScaledOverflowMag) {
        a = complex_scale_value(a, kComplex64PrescaleUp);
        b = complex_scale_value(b, kComplex64PrescaleUp);
        c = complex_scale_value(c, kComplex64PrescaleUp);
        d = complex_scale_value(d, kComplex64PrescaleUp);
    }
    const bool branch_c = complex_magnitude(d) <= complex_magnitude(c);
    const double big = branch_c ? c : d;
    const double small = branch_c ? d : c;
    const double r = complex_div_ieee(small, big);
    const double den = complex_sum_ieee(big, complex_product_ieee(small, r));
    double real = 0.0;
    double imag = 0.0;
    if (branch_c) {
        real = complex_smith_part(a, b, big, small, r, den);
        imag = complex_smith_part(b, complex_negate(a), big, small, r, den);
    } else {
        real = complex_smith_part(b, a, big, small, r, den);
        imag = complex_negate_result(
            complex_smith_part(a, complex_negate(b), big, small, r, den));
    }
    *out_re = complex_scale_value(real, scale_exp);
    *out_im = complex_scale_value(imag, scale_exp);
}

}  // namespace detail
}  // namespace fp64
}  // namespace ulpgrad
