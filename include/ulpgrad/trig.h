// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/detail/bits.h>
#include <ulpgrad/detail/coefficients.h>

#include <cstdint>

namespace ulpgrad {

namespace detail {

// x - q*(pi/2) with q = round(x*2/pi): the polynomials see `hi`, and `lo` is the
// exact residual of that subtraction. |hi + lo| <= 0.884, i.e. a hair past
// pi/4, because a quotient at a half-integer can round to either neighbour.
struct reduced_argument {
    int quadrant;  // q mod 4
    float hi;
    float lo;
};

// A sign flip that no -ftz=true can flush lives in detail::negate, next to the
// other bit-level helpers; trig.h used to carry its own copy.

// 2^exponent for the normal range, exact by construction.
[[nodiscard]] ULPGRAD_HD inline float power_of_two(int exponent) noexcept {
    return bit_pattern_to_float(static_cast<std::uint32_t>(exponent + 127) << 23);
}

// Position of the leading one, or 64 for zero: the portable form of clz, because
// __builtin_clzll and __clz are not the same compiler.
[[nodiscard]] ULPGRAD_HD inline int leading_zeros(std::uint64_t value) noexcept {
    int count = 0;
    if ((value & 0xFFFFFFFF00000000ull) == 0u) {
        count += 32;
        value <<= 32;
    }
    if ((value & 0xFFFF000000000000ull) == 0u) {
        count += 16;
        value <<= 16;
    }
    if ((value & 0xFF00000000000000ull) == 0u) {
        count += 8;
        value <<= 8;
    }
    if ((value & 0xF000000000000000ull) == 0u) {
        count += 4;
        value <<= 4;
    }
    if ((value & 0xC000000000000000ull) == 0u) {
        count += 2;
        value <<= 2;
    }
    if ((value & 0x8000000000000000ull) == 0u) {
        count += 1;
    }
    return count;
}

// Stage one: the common argument, |x| < 2^24. q is an exact integer there, and
// the reduction runs as a compensated Cody-Waite: every product with q is an
// exact two-product, every subtraction keeps its residual, and the residuals are
// folded back in the last two lines. Without the compensation the rounding of an
// intermediate sits at scale q*2^-24 and a small r pays for it in full: at
// |x| = 2^20 that is hundreds of ULP on the points near a multiple of pi/2.
//
// Two words of 2/pi are used to round q, not one: one float32 product at
// |q| = 2^23 is wrong by a whole unit, and a wrong q leaves |r| at 3*pi/4.
[[nodiscard]] ULPGRAD_HD inline reduced_argument reduce_cody_waite(float x) noexcept {
    const float q_high = x * trig_coeffs::two_over_pi_hi;
    const float q_low = ULPGRAD_FMA(x, trig_coeffs::two_over_pi_hi, -q_high);
    const float q_tail = ULPGRAD_FMA(x, trig_coeffs::two_over_pi_lo, q_low);
    const float q_whole = round_to_nearest_even(q_high);
    const float q_fraction = q_high - q_whole;  // exact: both are multiples of ulp(q_high)
    const float q = q_whole + round_to_nearest_even(q_fraction + q_tail);

    // pi/2 = p0 + p1 + p2 to about 2^-72, then q*(pi/2) = p0 + p0_lo + p1 + ...
    const float p0 = ULPGRAD_FMA(q, trig_coeffs::pi_over_two_0, 0.0f);
    const float p0_lo = ULPGRAD_FMA(q, trig_coeffs::pi_over_two_0, -p0);
    const float d = x - p0;  // exact: |x| and |p0| are within a factor of two
    const float s = d - p0_lo;
    const float s_lo = (d - s) - p0_lo;
    const float p1 = ULPGRAD_FMA(q, trig_coeffs::pi_over_two_1, 0.0f);
    const float p1_lo = ULPGRAD_FMA(q, trig_coeffs::pi_over_two_1, -p1);
    const float t = s - p1;
    const float t_lo = (s - t) - p1;
    const float u = t - p1_lo;
    const float u_lo = (t - u) - p1_lo;
    const float p2 = ULPGRAD_FMA(q, trig_coeffs::pi_over_two_2, 0.0f);
    const float v = u - p2;
    const float v_lo = (u - v) - p2;
    const float correction = (s_lo + t_lo) + (u_lo + v_lo);
    const float hi = v + correction;
    const float lo = (v - hi) + correction;
    return {static_cast<int>(q) & 3, hi, lo};
}

// One limb of the significand x (2/pi) product: add a word, write the low 32
// bits, return the carry into the next more significant limb.
[[nodiscard]] ULPGRAD_HD inline std::uint64_t payne_hanek_step(std::uint32_t significand,
                                                               std::uint32_t word,
                                                               std::uint64_t carry,
                                                               std::uint32_t* limb) noexcept {
    carry += static_cast<std::uint64_t>(significand) * word;
    *limb = static_cast<std::uint32_t>(carry);
    return carry >> 32;
}

// Stage two: |x| >= 2^24, where q does not fit in a float32 significand and the
// bits of 2/pi have to do the multiplication. 2/pi is truncated at 224 bits, so
// x*(2/pi) is known to 2^-96 over the whole float32 range; the fraction below the
// point is taken to 64 bits and normalized, which is what keeps a small r a
// small r instead of 24 bits of zero.
[[nodiscard]] ULPGRAD_HD inline reduced_argument reduce_payne_hanek(float x) noexcept {
    const std::uint32_t bits = float_to_bit_pattern(x);
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    const std::uint32_t significand = (magnitude & 0x007FFFFFu) | 0x00800000u;
    const int exponent = static_cast<int>(magnitude >> 23) - 150;  // |x| = significand*2^exponent

    constexpr int kWords = trig_coeffs::payne_hanek_words;
    static_assert(kWords == 7, "the unrolled product below reads seven limbs");
    // significand * (2/pi limbs), most significant limb last in the array, 64-bit
    // carries. The words are scalars because a host constexpr array is not a
    // device object; the sum is written out instead of looped.
    std::uint32_t product[kWords + 1];
    std::uint64_t carry = 0;
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_6, carry, &product[7]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_5, carry, &product[6]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_4, carry, &product[5]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_3, carry, &product[4]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_2, carry, &product[3]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_1, carry, &product[2]);
    carry = payne_hanek_step(significand, trig_coeffs::two_over_pi_0, carry, &product[1]);
    product[0] = static_cast<std::uint32_t>(carry);

    // x*(2/pi) = product * 2^(exponent - 32*kWords): the binary point sits at
    // `point` bits above the least significant bit of the product. `product` is
    // most significant limb first, so limb `j` from the low end is product[7 - j].
    const int point = 32 * kWords - exponent;

    // q mod 4: the two bits at and above the point.
    int quadrant = static_cast<int>((product[7 - point / 32] >> (point % 32)) & 1u) |
                   (static_cast<int>((product[7 - (point + 1) / 32] >> ((point + 1) % 32)) &
                                     1u)
                    << 1);

    // The 64 bits just below the point, before the fraction is signed.
    const int below = point - 64;
    const int index = below / 32;
    const int offset = below % 32;
    std::uint64_t window = static_cast<std::uint64_t>(product[7 - index]) >> offset;
    window |= static_cast<std::uint64_t>(product[7 - index - 1]) << (32 - offset);
    if (offset != 0) {
        window |= static_cast<std::uint64_t>(product[7 - index - 2]) << (64 - offset);
    }

    // A fraction of one half or more means the quotient is the next integer up:
    // f becomes f - 1 and the quadrant follows the carry.
    bool negative_fraction = false;
    if ((window >> 63) != 0u) {
        window = 0u - window;
        quadrant = (quadrant + 1) & 3;
        negative_fraction = true;
    }

    // 48 significant bits of f, scaled by a power of two that the construction of
    // the window has already pushed down to 2^-64 or below.
    const int length = 64 - leading_zeros(window);  // 0 for a zero window
    const int shift = 48 - length;
    const std::uint64_t normalized =
        (shift >= 0) ? (window << shift) : (window >> -shift);
    const int scale = -shift - 64;
    const float head = static_cast<float>(normalized >> 24) * power_of_two(scale + 24);
    const float tail = static_cast<float>(normalized & 0xFFFFFFu) * power_of_two(scale);

    // f * pi/2, as a two-word product: the head carries the result, the tail and
    // the p1 term are the correction the pair has to keep.
    const float p0 = ULPGRAD_FMA(head, trig_coeffs::pi_over_two_0, 0.0f);
    const float p0_lo = ULPGRAD_FMA(head, trig_coeffs::pi_over_two_0, -p0);
    const float mid = ULPGRAD_FMA(tail, trig_coeffs::pi_over_two_0,
                                  ULPGRAD_FMA(head, trig_coeffs::pi_over_two_1, 0.0f));
    const float small = p0_lo + mid;
    float hi = p0 + small;
    float lo = (p0 - hi) + small;

    if (negative_fraction) {
        hi = negate(hi);
        lo = negate(lo);
    }
    if ((bits & 0x80000000u) != 0u) {
        quadrant = (4 - quadrant) & 3;
        hi = negate(hi);
        lo = negate(lo);
    }
    return {quadrant, hi, lo};
}

// The polynomial pair of sin and cos at r = hi + lo, without quadrant selection.
ULPGRAD_HD inline void sin_cos_values(const reduced_argument& r, float* s, float* c) noexcept {
    const float z = ULPGRAD_FMA(r.hi, r.hi, 0.0f);
    float p = trig_coeffs::sin_4;
    p = ULPGRAD_FMA(p, z, trig_coeffs::sin_3);
    p = ULPGRAD_FMA(p, z, trig_coeffs::sin_2);
    p = ULPGRAD_FMA(p, z, trig_coeffs::sin_1);
    p = ULPGRAD_FMA(p, z, trig_coeffs::sin_0);
    float q = trig_coeffs::cos_4;
    q = ULPGRAD_FMA(q, z, trig_coeffs::cos_3);
    q = ULPGRAD_FMA(q, z, trig_coeffs::cos_2);
    q = ULPGRAD_FMA(q, z, trig_coeffs::cos_1);
    q = ULPGRAD_FMA(q, z, trig_coeffs::cos_0);

    const float sin_hi = ULPGRAD_FMA(ULPGRAD_FMA(r.hi, z, 0.0f), p, r.hi);
    const float cos_hi = ULPGRAD_FMA(q, z, 1.0f);
    // r = hi + lo: the first-order term of the pair is the partner polynomial.
    *s = ULPGRAD_FMA(r.lo, cos_hi, sin_hi);
    *c = ULPGRAD_FMA(negate(r.lo), sin_hi, cos_hi);
}

// The polynomial pair and the quadrant table, shared by sin, cos and sincos so
// that the three report the same bits for the same result.
ULPGRAD_HD inline void sin_cos_of(const reduced_argument& r, float* s, float* c) noexcept {
    float sin_value = 0.0f;
    float cos_value = 0.0f;
    sin_cos_values(r, &sin_value, &cos_value);

    const bool swapped = (r.quadrant & 1) != 0;
    float sin_result = swapped ? cos_value : sin_value;
    float cos_result = swapped ? negate(sin_value) : cos_value;
    if (r.quadrant >= 2) {
        sin_result = negate(sin_result);
        cos_result = negate(cos_result);
    }
    *s = sin_result;
    *c = cos_result;
}

ULPGRAD_HD inline void sincos_impl(float x, float* s, float* c) noexcept {
    const std::uint32_t bits = float_to_bit_pattern(x);
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    if (magnitude > 0x7F800000u) {  // NaN: the payload is the answer, both outputs
        *s = x;
        *c = x;
        return;
    }
    if (magnitude == 0x7F800000u) {  // +-inf has no sine
        const float nan = bit_pattern_to_float(0x7FC00000u);
        *s = nan;
        *c = nan;
        return;
    }
    if (magnitude < 0x39000000u) {  // |x| < 2^-13: sin x = x and cos x = 1, exactly
        *s = x;
        *c = 1.0f;
        return;
    }
    const reduced_argument r = (magnitude < 0x4B800000u) ? reduce_cody_waite(x)
                                                         : reduce_payne_hanek(x);
    sin_cos_of(r, s, c);
}

}  // namespace detail

// sine of a float32, on the full range: the declared bound is in tables.h.
[[nodiscard]] ULPGRAD_HD inline float sin(float x) noexcept {
    float s = 0.0f;
    float c = 0.0f;
    detail::sincos_impl(x, &s, &c);
    return s;
}

// cosine of a float32, on the full range: the declared bound is in tables.h.
[[nodiscard]] ULPGRAD_HD inline float cos(float x) noexcept {
    float s = 0.0f;
    float c = 0.0f;
    detail::sincos_impl(x, &s, &c);
    return c;
}

// sine and cosine of one argument, one reduction and one polynomial pair:
// out_sine and out_cosine are the same bits ulpgrad::sin and ulpgrad::cos return.
ULPGRAD_HD inline void sincos(float x, float* out_sine, float* out_cosine) noexcept {
    detail::sincos_impl(x, out_sine, out_cosine);
}

// tangent of a float32 on the full range: the same reduction, sin over cos.
[[nodiscard]] ULPGRAD_HD inline float tan(float x) noexcept {
    const std::uint32_t bits = detail::float_to_bit_pattern(x);
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    if (magnitude > 0x7F800000u) {
        return x;  // NaN keeps its payload
    }
    if (magnitude == 0x7F800000u) {
        return detail::bit_pattern_to_float(0x7FC00000u);
    }
    if (magnitude < 0x39000000u) {
        return x;  // +-0 and |x| < 2^-13: tan(x) rounds to x
    }
    const detail::reduced_argument r = (magnitude < 0x4B800000u)
                                           ? detail::reduce_cody_waite(x)
                                           : detail::reduce_payne_hanek(x);
    float sine = 0.0f;
    float cosine = 0.0f;
    detail::sin_cos_values(r, &sine, &cosine);
    const std::uint32_t s_bits = detail::float_to_bit_pattern(sine);
    const std::uint32_t c_bits = detail::float_to_bit_pattern(cosine);
    const bool swapped = (r.quadrant & 1) != 0;
    const std::uint32_t sign =
        (s_bits ^ c_bits ^ (swapped ? 0x80000000u : 0u)) & 0x80000000u;
    const float numerator = detail::bit_pattern_to_float(
        (swapped ? c_bits : s_bits) & 0x7FFFFFFFu);
    const float denominator = detail::bit_pattern_to_float(
        (swapped ? s_bits : c_bits) & 0x7FFFFFFFu);
    const float quotient = detail::ratio_in_unit(numerator, denominator);
    return detail::bit_pattern_to_float(detail::float_to_bit_pattern(quotient) | sign);
}

}  // namespace ulpgrad
