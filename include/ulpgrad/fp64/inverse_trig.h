// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/fp64/detail/coefficients64.h>
#include <ulpgrad/fp64/detail/fp64_bits.h>
#include <ulpgrad/fp64/roots.h>

#include <cstdint>

namespace ulpgrad {
namespace fp64 {

namespace detail {

// |x| == 1 and |x| == 0.5 on the bit pattern.
constexpr std::uint64_t one_bits = 0x3FF0000000000000ull;
constexpr std::uint64_t half_bits = 0x3FE0000000000000ull;

// hi + lo + value: the two-sum residual is exact, so the constant's lo is paid in full.
[[nodiscard]] ULPGRAD_HD inline double add_compensated(double hi, double lo,
                                                        double value) noexcept {
    const TwoSumResult sum = two_sum(hi, value);
    return sum.sum + (sum.error + lo);
}

// hi + lo - value, with the same exact residual.
[[nodiscard]] ULPGRAD_HD inline double subtract_compensated(double hi, double lo,
                                                            double value) noexcept {
    const TwoSumResult sum = two_sum(hi, -value);
    return sum.sum + (sum.error + lo);
}

// atan(x) = x*P(x^2) on |x| <= 0.42.
[[nodiscard]] ULPGRAD_HD inline double atan_poly(double x) noexcept {
    const double z = ULPGRAD_FMA64(x, x, 0.0);
    double p = inverse_trig_coeffs::atan_16;
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::atan_15);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::atan_14);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::atan_13);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::atan_12);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::atan_11);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::atan_10);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::atan_9);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::atan_8);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::atan_7);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::atan_6);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::atan_5);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::atan_4);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::atan_3);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::atan_2);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::atan_1);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::atan_0);
    return ULPGRAD_FMA64(x, p, 0.0);
}

// atan on [0, 1]: below tan(pi/8) the polynomial runs; above it the identity
// atan(t) = pi/4 + atan((t-1)/(t+1)) folds the argument back below the split.
[[nodiscard]] ULPGRAD_HD inline double atan_unit(double t) noexcept {
    const std::uint64_t magnitude = double_to_bit_pattern(t) & 0x7FFFFFFFFFFFFFFFull;
    if (magnitude < inverse_trig_coeffs::small_threshold_bits) {  // |t| < 2^-27
        return t;
    }
    if (magnitude <= inverse_trig_coeffs::atan_split_bits) {
        return atan_poly(t);
    }
    const double u = (t - 1.0) / (t + 1.0);
    return add_compensated(inverse_trig_coeffs::pi_over_four_hi,
                           inverse_trig_coeffs::pi_over_four_lo, atan_poly(u));
}

// asin(t) for t in [0, 0.5]: t + (t*z)*S(z).
[[nodiscard]] ULPGRAD_HD inline double asin_small(double t) noexcept {
    const std::uint64_t magnitude = double_to_bit_pattern(t) & 0x7FFFFFFFFFFFFFFFull;
    if (magnitude < inverse_trig_coeffs::small_threshold_bits) {  // |t| < 2^-27
        return t;
    }
    const double z = ULPGRAD_FMA64(t, t, 0.0);
    double p = inverse_trig_coeffs::asin_16;
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::asin_15);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::asin_14);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::asin_13);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::asin_12);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::asin_11);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::asin_10);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::asin_9);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::asin_8);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::asin_7);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::asin_6);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::asin_5);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::asin_4);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::asin_3);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::asin_2);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::asin_1);
    p = ULPGRAD_FMA64(p, z, inverse_trig_coeffs::asin_0);
    const double product = ULPGRAD_FMA64(t, z, 0.0);
    return ULPGRAD_FMA64(product, p, t);
}

// asin on [0, 1]: the same polynomial on both sides of 0.5; above it the
// half-angle s = sqrt((1-x)/2) keeps the relative error of the answer.
[[nodiscard]] ULPGRAD_HD inline double asin_unit(double x) noexcept {
    const std::uint64_t magnitude = double_to_bit_pattern(x) & 0x7FFFFFFFFFFFFFFFull;
    const double ax = bit_pattern_to_double(magnitude);
    if (magnitude <= half_bits) {
        return asin_small(ax);
    }
    const double t = (1.0 - ax) * 0.5;  // exact: Sterbenz, then a power of two
    const double a = asin_small(square_root(t));
    return subtract_compensated(inverse_trig_coeffs::pi_over_two_hi,
                                inverse_trig_coeffs::pi_over_two_lo, a + a);
}

// acos on [-1, 1]: below 0.5 the complement of asin, above it the same
// half-angle with pi - 2*asin(s) on the negative side.
[[nodiscard]] ULPGRAD_HD inline double acos_unit(double x) noexcept {
    const std::uint64_t bits = double_to_bit_pattern(x);
    const std::uint64_t magnitude = bits & 0x7FFFFFFFFFFFFFFFull;
    const bool negative = (bits & 0x8000000000000000ull) != 0ull;
    const double ax = bit_pattern_to_double(magnitude);
    if (magnitude <= half_bits) {
        const double a = asin_small(ax);
        return negative ? add_compensated(inverse_trig_coeffs::pi_over_two_hi,
                                          inverse_trig_coeffs::pi_over_two_lo, a)
                        : subtract_compensated(inverse_trig_coeffs::pi_over_two_hi,
                                               inverse_trig_coeffs::pi_over_two_lo, a);
    }
    const double t = (1.0 - ax) * 0.5;  // exact: Sterbenz, then a power of two
    const double a = asin_small(square_root(t));
    const double twice = a + a;  // exact
    return negative ? subtract_compensated(inverse_trig_coeffs::pi_hi,
                                           inverse_trig_coeffs::pi_lo, twice)
                    : twice;
}

// atan2(y, x) on the full input range: the sign of a zero argument is part of the
// answer, so the boundary cases are decided on the bit patterns before any arithmetic.
[[nodiscard]] ULPGRAD_HD inline double atan2_impl(double y, double x) noexcept {
    const std::uint64_t y_bits = double_to_bit_pattern(y);
    const std::uint64_t x_bits = double_to_bit_pattern(x);
    const std::uint64_t y_magnitude = y_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t x_magnitude = x_bits & 0x7FFFFFFFFFFFFFFFull;
    if (y_magnitude > 0x7FF0000000000000ull) {  // NaN keeps its payload, first argument first
        return y;
    }
    if (x_magnitude > 0x7FF0000000000000ull) {
        return x;
    }
    const bool y_negative = (y_bits & 0x8000000000000000ull) != 0ull;
    const bool x_negative = (x_bits & 0x8000000000000000ull) != 0ull;
    if (y_magnitude == 0ull) {  // atan2(+-0, x): the boundary, not an approximation
        return x_negative ? (y_negative ? -inverse_trig_coeffs::pi : inverse_trig_coeffs::pi)
                          : y;
    }
    if (x_magnitude == 0ull) {  // atan2(y, +-0) = +-pi/2
        return y_negative ? -inverse_trig_coeffs::pi_over_two_hi
                          : inverse_trig_coeffs::pi_over_two_hi;
    }
    if (y_magnitude == 0x7FF0000000000000ull) {
        if (x_magnitude == 0x7FF0000000000000ull) {  // atan2(+-inf, +-inf) = +-pi/4 or +-3pi/4
            const double angle = x_negative ? inverse_trig_coeffs::three_pi_over_four
                                            : inverse_trig_coeffs::pi_over_four;
            return y_negative ? -angle : angle;
        }
        return y_negative ? -inverse_trig_coeffs::pi_over_two_hi
                          : inverse_trig_coeffs::pi_over_two_hi;
    }
    if (x_magnitude == 0x7FF0000000000000ull) {  // atan2(+-y, +-inf) = +-0 or +-pi
        if (!x_negative) {
            return bit_pattern_to_double(y_bits & 0x8000000000000000ull);  // +-0
        }
        return y_negative ? -inverse_trig_coeffs::pi : inverse_trig_coeffs::pi;
    }

    // Finite and non-zero: the comparison is on the magnitudes' bit patterns.
    const bool y_is_smaller = y_magnitude <= x_magnitude;
    const double a = bit_pattern_to_double(y_is_smaller ? y_magnitude : x_magnitude);
    const double b = bit_pattern_to_double(y_is_smaller ? x_magnitude : y_magnitude);
    const double angle = atan_unit(a / b);

    double result = 0.0;
    if (y_is_smaller) {  // |y| <= |x|: the angle is a or pi - a
        result = x_negative ? subtract_compensated(inverse_trig_coeffs::pi_hi,
                                                   inverse_trig_coeffs::pi_lo, angle)
                            : angle;
    } else {  // |y| > |x|: the angle is pi/2 - a or pi/2 + a
        result = x_negative ? add_compensated(inverse_trig_coeffs::pi_over_two_hi,
                                              inverse_trig_coeffs::pi_over_two_lo, angle)
                            : subtract_compensated(inverse_trig_coeffs::pi_over_two_hi,
                                                   inverse_trig_coeffs::pi_over_two_lo, angle);
    }
    return y_negative ? -result : result;
}

// atan on the full input range: odd, subnormals come back unchanged, and above
// one the reciprocal runs through a split; the saturation guard is on the bits.
[[nodiscard]] ULPGRAD_HD inline double atan_impl(double x) noexcept {
    const std::uint64_t bits = double_to_bit_pattern(x);
    const std::uint64_t magnitude = bits & 0x7FFFFFFFFFFFFFFFull;
    if (magnitude > 0x7FF0000000000000ull) {
        return x;  // NaN keeps its payload
    }
    if (magnitude < inverse_trig_coeffs::small_threshold_bits) {
        return x;  // +-0 and |x| < 2^-27: atan(x) rounds to x
    }
    const bool negative = (bits & 0x8000000000000000ull) != 0ull;
    if (magnitude == 0x7FF0000000000000ull) {
        const double angle = inverse_trig_coeffs::pi_over_two_hi;
        return negative ? -angle : angle;
    }
    double angle = 0.0;
    if (magnitude >= inverse_trig_coeffs::atan_saturation_bits) {
        angle = inverse_trig_coeffs::pi_over_two_hi;
    } else if (magnitude <= one_bits) {
        angle = atan_unit(bit_pattern_to_double(magnitude));
    } else {
        const double reciprocal = 1.0 / bit_pattern_to_double(magnitude);
        angle = subtract_compensated(inverse_trig_coeffs::pi_over_two_hi,
                                     inverse_trig_coeffs::pi_over_two_lo,
                                     atan_unit(reciprocal));
    }
    return negative ? -angle : angle;
}

// asin on the full input range: a NaN outside [-1, 1], the payload of a NaN.
[[nodiscard]] ULPGRAD_HD inline double asin_impl(double x) noexcept {
    const std::uint64_t bits = double_to_bit_pattern(x);
    const std::uint64_t magnitude = bits & 0x7FFFFFFFFFFFFFFFull;
    if (magnitude > one_bits) {
        if (magnitude > 0x7FF0000000000000ull) {
            return x;  // NaN keeps its payload
        }
        return bit_pattern_to_double(0x7FF8000000000000ull);
    }
    if (magnitude == 0ull) {
        return x;
    }
    const double value = asin_unit(bit_pattern_to_double(magnitude));
    return (bits & 0x8000000000000000ull) != 0ull ? -value : value;
}

// acos on the full input range: a NaN outside [-1, 1], the payload of a NaN.
[[nodiscard]] ULPGRAD_HD inline double acos_impl(double x) noexcept {
    const std::uint64_t bits = double_to_bit_pattern(x);
    const std::uint64_t magnitude = bits & 0x7FFFFFFFFFFFFFFFull;
    if (magnitude > one_bits) {
        if (magnitude > 0x7FF0000000000000ull) {
            return x;  // NaN keeps its payload
        }
        return bit_pattern_to_double(0x7FF8000000000000ull);
    }
    return acos_unit(x);
}

}  // namespace detail

// atan2(y, x): the angle of (x, y), in [-pi, pi], on the full binary64 range.
[[nodiscard]] ULPGRAD_HD inline double atan2(double y, double x) noexcept {
    return detail::atan2_impl(y, x);
}

// arctangent of a double on the full range: odd, +-pi/2 at +-inf.
[[nodiscard]] ULPGRAD_HD inline double atan(double x) noexcept {
    return detail::atan_impl(x);
}

// arcsine of a double on [-1, 1]: a NaN outside the domain, the sign of a zero
// preserved, the payload of a NaN argument returned unchanged.
[[nodiscard]] ULPGRAD_HD inline double asin(double x) noexcept {
    return detail::asin_impl(x);
}

// arccosine of a double on [-1, 1]: a NaN outside the domain, the payload of a
// NaN argument returned unchanged.
[[nodiscard]] ULPGRAD_HD inline double acos(double x) noexcept {
    return detail::acos_impl(x);
}

}  // namespace fp64
}  // namespace ulpgrad
