// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/detail/bits.h>
#include <ulpgrad/detail/coefficients.h>

#include <cstdint>

namespace ulpgrad {

namespace detail {

// hi + lo + value with the constant's low word folded in: the two-sum residual
// of the addition is exact, so the angle pays the constant's value and not the
// half ULP its one-word rendering would cost.
[[nodiscard]] ULPGRAD_HD inline float add_compensated(float hi, float lo, float value) noexcept {
    const float sum = hi + value;
    const float residual = (hi - sum) + value;  // exact by Fast2Sum
    return sum + (residual + lo);
}

// hi + lo - value, with |hi| >= |value| so the residual is exact by Fast2Sum.
[[nodiscard]] ULPGRAD_HD inline float subtract_compensated(float hi, float lo,
                                                           float value) noexcept {
    const float difference = hi - value;
    const float residual = (hi - difference) - value;  // exact by Fast2Sum
    return difference + (residual + lo);
}

// atan(x) = x*P(x^2) on |x| <= 0.42.
[[nodiscard]] ULPGRAD_HD inline float atan_poly(float x) noexcept {
    const float z = ULPGRAD_FMA(x, x, 0.0f);
    float p = inverse_trig_coeffs::atan_6;
    p = ULPGRAD_FMA(p, z, inverse_trig_coeffs::atan_5);
    p = ULPGRAD_FMA(p, z, inverse_trig_coeffs::atan_4);
    p = ULPGRAD_FMA(p, z, inverse_trig_coeffs::atan_3);
    p = ULPGRAD_FMA(p, z, inverse_trig_coeffs::atan_2);
    p = ULPGRAD_FMA(p, z, inverse_trig_coeffs::atan_1);
    p = ULPGRAD_FMA(p, z, inverse_trig_coeffs::atan_0);
    return ULPGRAD_FMA(x, p, 0.0f);
}

// atan on [0, 1]: below tan(pi/8) the polynomial runs; above it the identity
// atan(t) = pi/4 + atan((t-1)/(t+1)) folds the argument back below the split.
[[nodiscard]] ULPGRAD_HD inline float atan_unit(float t) noexcept {
    const std::uint32_t magnitude = float_to_bit_pattern(t) & 0x7FFFFFFFu;
    if (magnitude < 0x39000000u) {  // |t| < 2^-13: atan(t) rounds to t
        return t;
    }
    if (magnitude <= inverse_trig_coeffs::atan_split_bits) {
        return atan_poly(t);
    }
    const float u = quotient_normal(t - 1.0f, t + 1.0f);
    return add_compensated(inverse_trig_coeffs::pi_over_four_hi,
                           inverse_trig_coeffs::pi_over_four_lo, atan_poly(u));
}

// asin(t) for t in [0, 0.5]: t + (t*z)*S(z). Below 2^-13 the result is t.
[[nodiscard]] ULPGRAD_HD inline float asin_small(float t) noexcept {
    const std::uint32_t magnitude = float_to_bit_pattern(t) & 0x7FFFFFFFu;
    if (magnitude < 0x39000000u) {  // |t| < 2^-13: asin(t) rounds to t
        return t;
    }
    const float z = ULPGRAD_FMA(t, t, 0.0f);
    float p = inverse_trig_coeffs::asin_5;
    p = ULPGRAD_FMA(p, z, inverse_trig_coeffs::asin_4);
    p = ULPGRAD_FMA(p, z, inverse_trig_coeffs::asin_3);
    p = ULPGRAD_FMA(p, z, inverse_trig_coeffs::asin_2);
    p = ULPGRAD_FMA(p, z, inverse_trig_coeffs::asin_1);
    p = ULPGRAD_FMA(p, z, inverse_trig_coeffs::asin_0);
    const float product = ULPGRAD_FMA(t, z, 0.0f);  // pinned: nvcc would contract it
    return ULPGRAD_FMA(product, p, t);
}

// asin on [0, 1]: the same polynomial on both sides of 0.5; above it the
// half-angle s = sqrt((1-x)/2) keeps the relative error of the answer.
[[nodiscard]] ULPGRAD_HD inline float asin_unit(float x) noexcept {
    const std::uint32_t magnitude = float_to_bit_pattern(x) & 0x7FFFFFFFu;
    if (magnitude <= 0x3F000000u) {  // x <= 0.5
        return asin_small(x);
    }
    const float t = (1.0f - x) * 0.5f;  // exact: Sterbenz, then a power of two
    const float a = asin_small(square_root(t));
    return subtract_compensated(inverse_trig_coeffs::pi_over_two_hi,
                                inverse_trig_coeffs::pi_over_two_lo, a + a);
}

// acos on [-1, 1]: below 0.5 the complement of asin, above it the same
// half-angle with pi - 2*asin(s) on the negative side.
[[nodiscard]] ULPGRAD_HD inline float acos_unit(float x) noexcept {
    const std::uint32_t bits = float_to_bit_pattern(x);
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    const bool negative = (bits & 0x80000000u) != 0u;
    const float ax = bit_pattern_to_float(magnitude);
    if (magnitude <= 0x3F000000u) {
        const float a = asin_small(ax);
        return negative ? add_compensated(inverse_trig_coeffs::pi_over_two_hi,
                                          inverse_trig_coeffs::pi_over_two_lo, a)
                        : subtract_compensated(inverse_trig_coeffs::pi_over_two_hi,
                                               inverse_trig_coeffs::pi_over_two_lo, a);
    }
    const float t = (1.0f - ax) * 0.5f;  // exact: Sterbenz, then a power of two
    const float a = asin_small(square_root(t));
    const float twice = a + a;  // exact
    return negative ? subtract_compensated(inverse_trig_coeffs::pi_hi,
                                           inverse_trig_coeffs::pi_lo, twice)
                    : twice;
}

// atan2(y, x) on the full input range: the sign of a zero argument is part of
// the answer, so the boundary cases are decided on the bit patterns before any
// arithmetic runs.
[[nodiscard]] ULPGRAD_HD inline float atan2_impl(float y, float x) noexcept {
    const std::uint32_t y_bits = float_to_bit_pattern(y);
    const std::uint32_t x_bits = float_to_bit_pattern(x);
    const std::uint32_t y_magnitude = y_bits & 0x7FFFFFFFu;
    const std::uint32_t x_magnitude = x_bits & 0x7FFFFFFFu;
    if (y_magnitude - 1u >= 0x7F7FFFFFu || x_magnitude - 1u >= 0x7F7FFFFFu) {
        if (y_magnitude > 0x7F800000u) {  // NaN keeps its payload, first argument first
            return y;
        }
        if (x_magnitude > 0x7F800000u) {
            return x;
        }
        const bool y_negative = (y_bits & 0x80000000u) != 0u;
        const bool x_negative = (x_bits & 0x80000000u) != 0u;
        if (y_magnitude == 0u) {  // atan2(+-0, x): the boundary, not an approximation
            return x_negative
                       ? (y_negative ? -inverse_trig_coeffs::pi : inverse_trig_coeffs::pi)
                       : y;
        }
        if (x_magnitude == 0u) {  // atan2(y, +-0) = +-pi/2
            return y_negative ? -inverse_trig_coeffs::pi_over_two_hi
                              : inverse_trig_coeffs::pi_over_two_hi;
        }
        if (y_magnitude == 0x7F800000u) {
            if (x_magnitude == 0x7F800000u) {  // atan2(+-inf, +-inf) = +-pi/4 or +-3pi/4
                const float angle = x_negative ? inverse_trig_coeffs::three_pi_over_four
                                               : inverse_trig_coeffs::pi_over_four;
                return y_negative ? negate(angle) : angle;
            }
            return y_negative ? -inverse_trig_coeffs::pi_over_two_hi
                              : inverse_trig_coeffs::pi_over_two_hi;
        }
        // atan2(+-y, +-inf) = +-0 or +-pi
        if (!x_negative) {
            return bit_pattern_to_float(y_bits & 0x80000000u);  // +-0
        }
        return y_negative ? -inverse_trig_coeffs::pi : inverse_trig_coeffs::pi;
    }
    const bool y_negative = (y_bits & 0x80000000u) != 0u;
    const bool x_negative = (x_bits & 0x80000000u) != 0u;

    // Finite and non-zero. The comparison is on the bit patterns: -ftz=true
    // flushes a subnormal operand of a float compare, and two subnormal
    // magnitudes would both compare equal to zero.
    const bool y_is_smaller = y_magnitude <= x_magnitude;
    const float a = bit_pattern_to_float(y_is_smaller ? y_magnitude : x_magnitude);
    const float b = bit_pattern_to_float(y_is_smaller ? x_magnitude : y_magnitude);
    const float angle = atan_unit(ratio_in_unit(a, b));

    float result = 0.0f;
    if (y_is_smaller) {  // |y| <= |x|: the angle is a or pi - a
        result = x_negative
                     ? subtract_compensated(inverse_trig_coeffs::pi_hi,
                                            inverse_trig_coeffs::pi_lo, angle)
                     : angle;
    } else {  // |y| > |x|: the angle is pi/2 - a or pi/2 + a
        result = x_negative ? add_compensated(inverse_trig_coeffs::pi_over_two_hi,
                                              inverse_trig_coeffs::pi_over_two_lo, angle)
                            : subtract_compensated(inverse_trig_coeffs::pi_over_two_hi,
                                                   inverse_trig_coeffs::pi_over_two_lo, angle);
    }
    return y_negative ? negate(result) : result;
}

// atan on the full input range: odd, subnormals come back unchanged, and above
// one the reciprocal uses the normal-quotient fast path; the saturation guard is on bits.
[[nodiscard]] ULPGRAD_HD inline float atan_impl(float x) noexcept {
    const std::uint32_t bits = float_to_bit_pattern(x);
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    if (magnitude - 0x39000000u >=
        inverse_trig_coeffs::atan_saturation_bits - 0x39000000u) {  // tiny, special or saturated
        if (magnitude > 0x7F800000u) {
            return x;  // NaN keeps its payload
        }
        if (magnitude < 0x39000000u) {
            return x;  // +-0 and |x| < 2^-13: atan(x) rounds to x
        }
        const float angle = inverse_trig_coeffs::pi_over_two_hi;
        return (bits & 0x80000000u) != 0u ? negate(angle) : angle;  // +-pi/2
    }
    const bool negative = (bits & 0x80000000u) != 0u;
    float angle = 0.0f;
    if (magnitude <= 0x3F800000u) {
        angle = atan_unit(bit_pattern_to_float(magnitude));
    } else {
        const float reciprocal = quotient_normal(1.0f, bit_pattern_to_float(magnitude));
        angle = subtract_compensated(inverse_trig_coeffs::pi_over_two_hi,
                                     inverse_trig_coeffs::pi_over_two_lo,
                                     atan_unit(reciprocal));
    }
    return negative ? negate(angle) : angle;
}

// asin on the full input range: a NaN outside [-1, 1], the payload of a NaN.
[[nodiscard]] ULPGRAD_HD inline float asin_impl(float x) noexcept {
    const std::uint32_t bits = float_to_bit_pattern(x);
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    if (magnitude > 0x3F800000u) {
        if (magnitude > 0x7F800000u) {
            return x;  // NaN keeps its payload
        }
        return bit_pattern_to_float(0x7FC00000u);
    }
    if (magnitude == 0u) {
        return x;
    }
    const float value = asin_unit(bit_pattern_to_float(magnitude));
    return (bits & 0x80000000u) != 0u ? negate(value) : value;
}

// acos on the full input range: a NaN outside [-1, 1], the payload of a NaN.
[[nodiscard]] ULPGRAD_HD inline float acos_impl(float x) noexcept {
    const std::uint32_t bits = float_to_bit_pattern(x);
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    if (magnitude > 0x3F800000u) {
        if (magnitude > 0x7F800000u) {
            return x;  // NaN keeps its payload
        }
        return bit_pattern_to_float(0x7FC00000u);
    }
    return acos_unit(x);
}

}  // namespace detail

// atan2(y, x): the angle of (x, y), in [-pi, pi], on the full float32 range.
[[nodiscard]] ULPGRAD_HD inline float atan2(float y, float x) noexcept {
    return detail::atan2_impl(y, x);
}

// arctangent of a float32 on the full range: odd, +-pi/2 at +-inf.
[[nodiscard]] ULPGRAD_HD inline float atan(float x) noexcept {
    return detail::atan_impl(x);
}

// arcsine of a float32 on [-1, 1]: a NaN outside the domain, the sign of a zero
// preserved, the payload of a NaN argument returned unchanged.
[[nodiscard]] ULPGRAD_HD inline float asin(float x) noexcept {
    return detail::asin_impl(x);
}

// arccosine of a float32 on [-1, 1]: a NaN outside the domain, the payload of a
// NaN argument returned unchanged.
[[nodiscard]] ULPGRAD_HD inline float acos(float x) noexcept {
    return detail::acos_impl(x);
}

}  // namespace ulpgrad
