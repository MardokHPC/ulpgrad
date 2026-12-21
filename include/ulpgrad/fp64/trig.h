// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/fp64/detail/coefficients64.h>
#include <ulpgrad/fp64/detail/fp64_bits.h>

#include <cstdint>

namespace ulpgrad {
namespace fp64 {

namespace detail {

// Leading zero bits of a non-zero 64-bit word: the portable clz, because
// __builtin_clzll and __clz are not the same compiler.
[[nodiscard]] ULPGRAD_HD inline int leading_zeros64(std::uint64_t value) noexcept {
    int count = 0;
    if ((value & 0xFFFFFFFF00000000ull) == 0ull) {
        count += 32;
        value <<= 32;
    }
    if ((value & 0xFFFF000000000000ull) == 0ull) {
        count += 16;
        value <<= 16;
    }
    if ((value & 0xFF00000000000000ull) == 0ull) {
        count += 8;
        value <<= 8;
    }
    if ((value & 0xF000000000000000ull) == 0ull) {
        count += 4;
        value <<= 4;
    }
    if ((value & 0xC000000000000000ull) == 0ull) {
        count += 2;
        value <<= 2;
    }
    if ((value & 0x8000000000000000ull) == 0ull) {
        count += 1;
    }
    return count;
}

// x = q*(pi/2) + (hi + lo), q mod 4 in `quadrant`; the fit covers |hi + lo| <= 0.883.
struct ReducedArgument {
    int quadrant;
    double hi;
    double lo;
};

// (sum, error) <- (sum, error) - term, keeping a double-double pair.
[[nodiscard]] ULPGRAD_HD inline TwoSumResult subtract_dd(TwoSumResult value,
                                                        double term) noexcept {
    const TwoSumResult first = two_sum(value.sum, -term);
    return two_sum(first.sum, first.error + value.error);
}

// Stage one: |x| < 2^27. q is an exact integer, and every product with q is an exact
// two-product; the residuals are summed in double-double so a small r keeps its bits.
[[nodiscard]] ULPGRAD_HD inline ReducedArgument reduce_cody_waite(double x) noexcept {
    const double q_high = x * trig_coeffs::two_over_pi_hi;
    const double q_low = ULPGRAD_FMA64(x, trig_coeffs::two_over_pi_hi, -q_high);
    const double q_tail = ULPGRAD_FMA64(x, trig_coeffs::two_over_pi_lo, q_low);
    const double q_whole = round_to_nearest_even(q_high);
    const double q_fraction = q_high - q_whole;  // exact: both are multiples of ulp(q_high)
    const double q = q_whole + round_to_nearest_even(q_fraction + q_tail);

    const double p0 = ULPGRAD_FMA64(q, trig_coeffs::pi_over_two_0, 0.0);
    const double p0_lo = ULPGRAD_FMA64(q, trig_coeffs::pi_over_two_0, -p0);
    const double p1 = ULPGRAD_FMA64(q, trig_coeffs::pi_over_two_1, 0.0);
    const double p1_lo = ULPGRAD_FMA64(q, trig_coeffs::pi_over_two_1, -p1);
    const double p2 = ULPGRAD_FMA64(q, trig_coeffs::pi_over_two_2, 0.0);
    const double p2_lo = ULPGRAD_FMA64(q, trig_coeffs::pi_over_two_2, -p2);
    const double p3 = ULPGRAD_FMA64(q, trig_coeffs::pi_over_two_3, 0.0);
    const double p3_lo = ULPGRAD_FMA64(q, trig_coeffs::pi_over_two_3, -p3);

    TwoSumResult r = two_sum(x, -p0);
    r = subtract_dd(r, p0_lo);
    r = subtract_dd(r, p1);
    r = subtract_dd(r, p1_lo);
    r = subtract_dd(r, p2);
    r = subtract_dd(r, p2_lo);
    r = subtract_dd(r, p3);
    r = subtract_dd(r, p3_lo);
    return {static_cast<int>(q) & 3, r.sum, r.error};
}

// One limb of the 53-bit significand times a 32-bit word of 2/pi, base 2^32.
[[nodiscard]] ULPGRAD_HD inline std::uint64_t payne_hanek_step(std::uint64_t significand,
                                                               std::uint32_t word,
                                                               std::uint64_t carry,
                                                               std::uint32_t* limb) noexcept {
    const std::uint64_t low = significand & 0xFFFFFFFFull;
    const std::uint64_t high = significand >> 32;
    const std::uint64_t w = word;
    const std::uint64_t sum = ((low * w) & 0xFFFFFFFFull) + (carry & 0xFFFFFFFFull);
    *limb = static_cast<std::uint32_t>(sum & 0xFFFFFFFFull);
    return ((low * w) >> 32) + (sum >> 32) + (carry >> 32) + high * w;
}

// 64 bits of the base-2^32 product starting at bit `position` from its least
// significant bit; `position` is below the point of x*(2/pi).
[[nodiscard]] ULPGRAD_HD inline std::uint64_t product_bits(const std::uint32_t* product,
                                                           int position) noexcept {
    const int index = (trig_coeffs::payne_hanek_words + 1) - position / 32;
    const int offset = position % 32;
    std::uint64_t window = static_cast<std::uint64_t>(product[index]) >> offset;
    window |= static_cast<std::uint64_t>(product[index - 1]) << (32 - offset);
    if (offset != 0) {
        window |= static_cast<std::uint64_t>(product[index - 2]) << (64 - offset);
    }
    return window;
}

// Bits [start, start + 53) of a 192-bit window (top, middle, bottom), masked to 53 bits.
[[nodiscard]] ULPGRAD_HD inline std::uint64_t window_bits53(std::uint64_t top,
                                                            std::uint64_t middle,
                                                            std::uint64_t bottom,
                                                            int start) noexcept {
    std::uint64_t low = 0ull;
    std::uint64_t high = 0ull;
    if (start < 64) {
        low = bottom;
        high = middle;
    } else if (start < 128) {
        low = middle;
        high = top;
    } else {
        low = top;
        high = 0ull;
    }
    const int offset = start & 63;
    const std::uint64_t window =
        (offset == 0) ? low : ((low >> offset) | (high << (64 - offset)));
    return window & 0x001FFFFFFFFFFFFFull;
}

// Stage two: |x| >= 2^27. The 53-bit significand times 38 limbs of 2/pi gives the
// fraction below the binary point to 192 bits, which is normalized to a two-word f.
[[nodiscard]] ULPGRAD_HD inline ReducedArgument reduce_payne_hanek(double x) noexcept {
    const std::uint64_t bits = double_to_bit_pattern(x);
    const std::uint64_t magnitude = bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t significand =
        (magnitude & 0x000FFFFFFFFFFFFFull) | 0x0010000000000000ull;
    const int exponent = static_cast<int>(magnitude >> 52) - 1075;  // |x| = sig * 2^exponent

    constexpr int kWords = trig_coeffs::payne_hanek_words;
    static_assert(kWords == 38, "the unrolled product below reads 38 limbs");
    // Limbs are scalars because a host constexpr array is not a device object; the
    // sum is written out instead of looped.
    std::uint32_t product[kWords + 2];
    std::uint64_t carry = 0;
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_37, carry, &product[39]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_36, carry, &product[38]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_35, carry, &product[37]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_34, carry, &product[36]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_33, carry, &product[35]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_32, carry, &product[34]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_31, carry, &product[33]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_30, carry, &product[32]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_29, carry, &product[31]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_28, carry, &product[30]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_27, carry, &product[29]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_26, carry, &product[28]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_25, carry, &product[27]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_24, carry, &product[26]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_23, carry, &product[25]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_22, carry, &product[24]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_21, carry, &product[23]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_20, carry, &product[22]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_19, carry, &product[21]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_18, carry, &product[20]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_17, carry, &product[19]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_16, carry, &product[18]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_15, carry, &product[17]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_14, carry, &product[16]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_13, carry, &product[15]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_12, carry, &product[14]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_11, carry, &product[13]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_10, carry, &product[12]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_9, carry, &product[11]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_8, carry, &product[10]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_7, carry, &product[9]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_6, carry, &product[8]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_5, carry, &product[7]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_4, carry, &product[6]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_3, carry, &product[5]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_2, carry, &product[4]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_1, carry, &product[3]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_0, carry, &product[2]);
    product[1] = static_cast<std::uint32_t>(carry & 0xFFFFFFFFull);
    product[0] = static_cast<std::uint32_t>(carry >> 32);

    // x*(2/pi) = product * 2^(exponent - 32*kWords): the point is `point` bits above
    // the least significant limb, most significant limb first in `product`.
    const int point = 32 * kWords - exponent;
    const int limb0 = (kWords + 1) - point / 32;
    const int limb1 = (kWords + 1) - (point + 1) / 32;
    int quadrant = static_cast<int>((product[limb0] >> (point % 32)) & 1u) |
                   (static_cast<int>((product[limb1] >> ((point + 1) % 32)) & 1u) << 1);

    // Bits [point-192, point) as three 64-bit words, most significant first.
    std::uint64_t top = product_bits(product, point - 64);
    std::uint64_t middle = product_bits(product, point - 128);
    std::uint64_t bottom = product_bits(product, point - 192);
    bool negative_fraction = false;
    if ((top >> 63) != 0ull) {  // a fraction of one half or more: f becomes 1 - f
        bottom = 0ull - bottom;
        if (bottom == 0ull) {
            middle = 0ull - middle;
            top = (middle == 0ull) ? (0ull - top) : ~top;
        } else {
            middle = ~middle;
            top = ~top;
        }
        quadrant = (quadrant + 1) & 3;
        negative_fraction = true;
    }

    int length = 0;
    if (top != 0ull) {
        length = 128 + (64 - leading_zeros64(top));
    } else if (middle != 0ull) {
        length = 64 + (64 - leading_zeros64(middle));
    } else if (bottom != 0ull) {
        length = 64 - leading_zeros64(bottom);
    }
    double fraction_hi = 0.0;
    double fraction_lo = 0.0;
    if (length != 0) {
        const int hi_shift = (length > 53) ? (length - 53) : 0;
        const int lo_shift = (length > 106) ? (length - 106) : 0;
        const int lo_bits = (length > 106) ? 53 : ((length > 53) ? (length - 53) : 0);
        const std::uint64_t hi_int = window_bits53(top, middle, bottom, hi_shift);
        const std::uint64_t lo_int =
            (lo_bits == 0) ? 0ull
                           : (window_bits53(top, middle, bottom, lo_shift) &
                              ((1ull << lo_bits) - 1ull));
        fraction_hi = scale_by_pow2(static_cast<double>(hi_int), hi_shift - 192);
        fraction_lo = (lo_int != 0ull)
                          ? scale_by_pow2(static_cast<double>(lo_int), lo_shift - 192)
                          : 0.0;
    }

    // |r| = f * pi/2 as a two-word product: the correction keeps f's rounding.
    const double high = ULPGRAD_FMA64(fraction_hi, trig_coeffs::pi_over_two_0, 0.0);
    double error = ULPGRAD_FMA64(fraction_hi, trig_coeffs::pi_over_two_0, -high);
    error = ULPGRAD_FMA64(fraction_hi, trig_coeffs::pi_over_two_1, error);
    error = ULPGRAD_FMA64(fraction_lo, trig_coeffs::pi_over_two_0, error);
    TwoSumResult r = two_sum(high, error);
    if (negative_fraction) {
        r.sum = -r.sum;
        r.error = -r.error;
    }
    if ((bits & 0x8000000000000000ull) != 0ull) {
        quadrant = (4 - quadrant) & 3;
        r.sum = -r.sum;
        r.error = -r.error;
    }
    return {quadrant, r.sum, r.error};
}

// The polynomial pair and the quadrant table, shared by sin, cos, sincos and tan.
ULPGRAD_HD inline void sin_cos_of(const ReducedArgument& r, double* sine,
                                  double* cosine) noexcept {
    const double z = ULPGRAD_FMA64(r.hi, r.hi, 0.0);
    double p = trig_coeffs::sin_10;
    p = ULPGRAD_FMA64(p, z, trig_coeffs::sin_9);
    p = ULPGRAD_FMA64(p, z, trig_coeffs::sin_8);
    p = ULPGRAD_FMA64(p, z, trig_coeffs::sin_7);
    p = ULPGRAD_FMA64(p, z, trig_coeffs::sin_6);
    p = ULPGRAD_FMA64(p, z, trig_coeffs::sin_5);
    p = ULPGRAD_FMA64(p, z, trig_coeffs::sin_4);
    p = ULPGRAD_FMA64(p, z, trig_coeffs::sin_3);
    p = ULPGRAD_FMA64(p, z, trig_coeffs::sin_2);
    p = ULPGRAD_FMA64(p, z, trig_coeffs::sin_1);
    p = ULPGRAD_FMA64(p, z, trig_coeffs::sin_0);
    double q = trig_coeffs::cos_10;
    q = ULPGRAD_FMA64(q, z, trig_coeffs::cos_9);
    q = ULPGRAD_FMA64(q, z, trig_coeffs::cos_8);
    q = ULPGRAD_FMA64(q, z, trig_coeffs::cos_7);
    q = ULPGRAD_FMA64(q, z, trig_coeffs::cos_6);
    q = ULPGRAD_FMA64(q, z, trig_coeffs::cos_5);
    q = ULPGRAD_FMA64(q, z, trig_coeffs::cos_4);
    q = ULPGRAD_FMA64(q, z, trig_coeffs::cos_3);
    q = ULPGRAD_FMA64(q, z, trig_coeffs::cos_2);
    q = ULPGRAD_FMA64(q, z, trig_coeffs::cos_1);
    q = ULPGRAD_FMA64(q, z, trig_coeffs::cos_0);

    const double sin_hi = ULPGRAD_FMA64(ULPGRAD_FMA64(r.hi, z, 0.0), p, r.hi);
    const double cos_hi = ULPGRAD_FMA64(q, z, 1.0);
    // r = hi + lo: the first-order term of the pair is the partner polynomial.
    const double sin_value = ULPGRAD_FMA64(r.lo, cos_hi, sin_hi);
    const double cos_value = ULPGRAD_FMA64(-r.lo, sin_hi, cos_hi);

    const bool swapped = (r.quadrant & 1) != 0;
    double sin_result = swapped ? cos_value : sin_value;
    double cos_result = swapped ? -sin_value : cos_value;
    if (r.quadrant >= 2) {
        sin_result = -sin_result;
        cos_result = -cos_result;
    }
    *sine = sin_result;
    *cosine = cos_result;
}

ULPGRAD_HD inline void sincos_impl(double x, double* sine, double* cosine) noexcept {
    const std::uint64_t bits = double_to_bit_pattern(x);
    const std::uint64_t magnitude = bits & 0x7FFFFFFFFFFFFFFFull;
    if (magnitude > 0x7FF0000000000000ull) {  // NaN: the payload is the answer, both outputs
        *sine = x;
        *cosine = x;
        return;
    }
    if (magnitude == 0x7FF0000000000000ull) {  // +-inf has no sine
        const double nan = bit_pattern_to_double(0x7FF8000000000000ull);
        *sine = nan;
        *cosine = nan;
        return;
    }
    if (magnitude < trig_coeffs::small_threshold_bits) {  // |x| < 2^-27: sin x = x, cos x = 1
        *sine = x;
        *cosine = 1.0;
        return;
    }
    const ReducedArgument r = (magnitude < trig_coeffs::cody_waite_limit_bits)
                                  ? reduce_cody_waite(x)
                                  : reduce_payne_hanek(x);
    sin_cos_of(r, sine, cosine);
}

}  // namespace detail

// sine of a double, on the full range: the declared bound is in tables64.h.
[[nodiscard]] ULPGRAD_HD inline double sin(double x) noexcept {
    double s = 0.0;
    double c = 0.0;
    detail::sincos_impl(x, &s, &c);
    return s;
}

// cosine of a double, on the full range: the declared bound is in tables64.h.
[[nodiscard]] ULPGRAD_HD inline double cos(double x) noexcept {
    double s = 0.0;
    double c = 0.0;
    detail::sincos_impl(x, &s, &c);
    return c;
}

// sine and cosine of one argument, one reduction and one polynomial pair:
// out_sine and out_cosine are the same bits fp64::sin and fp64::cos return.
ULPGRAD_HD inline void sincos(double x, double* out_sine, double* out_cosine) noexcept {
    detail::sincos_impl(x, out_sine, out_cosine);
}

// tangent of a double on the full range: the same reduction, sin over cos.
[[nodiscard]] ULPGRAD_HD inline double tan(double x) noexcept {
    const std::uint64_t bits = detail::double_to_bit_pattern(x);
    const std::uint64_t magnitude = bits & 0x7FFFFFFFFFFFFFFFull;
    if (magnitude > 0x7FF0000000000000ull) {
        return x;  // NaN keeps its payload
    }
    if (magnitude == 0x7FF0000000000000ull) {
        return detail::bit_pattern_to_double(0x7FF8000000000000ull);
    }
    if (magnitude < detail::trig_coeffs::small_threshold_bits) {
        return x;  // +-0 and |x| < 2^-27: tan(x) rounds to x
    }
    const detail::ReducedArgument r = (magnitude < detail::trig_coeffs::cody_waite_limit_bits)
                                          ? detail::reduce_cody_waite(x)
                                          : detail::reduce_payne_hanek(x);
    double sine = 0.0;
    double cosine = 0.0;
    detail::sin_cos_of(r, &sine, &cosine);
    const std::uint64_t s_bits = detail::double_to_bit_pattern(sine);
    const std::uint64_t c_bits = detail::double_to_bit_pattern(cosine);
    const std::uint64_t sign = (s_bits ^ c_bits) & 0x8000000000000000ull;
    const double numerator = detail::bit_pattern_to_double(s_bits & 0x7FFFFFFFFFFFFFFFull);
    const double denominator = detail::bit_pattern_to_double(c_bits & 0x7FFFFFFFFFFFFFFFull);
    const double quotient = numerator / denominator;
    return detail::bit_pattern_to_double(detail::double_to_bit_pattern(quotient) | sign);
}

}  // namespace fp64
}  // namespace ulpgrad
