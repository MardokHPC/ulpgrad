// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/detail/bits.h>
#include <ulpgrad/detail/pow_coefficients.h>
#include <ulpgrad/log.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace ulpgrad {

namespace detail {

[[nodiscard]] ULPGRAD_HD inline double pow_double_from_bits(std::uint64_t bits) noexcept {
#ifdef __CUDA_ARCH__
    return __longlong_as_double(static_cast<long long>(bits));
#else
    double value = 0.0;
    std::memcpy(&value, &bits, sizeof value);
    return value;
#endif
}

[[nodiscard]] ULPGRAD_HD inline std::uint64_t pow_double_to_bits(double value) noexcept {
#ifdef __CUDA_ARCH__
    return static_cast<std::uint64_t>(__double_as_longlong(value));
#else
    std::uint64_t bits = 0u;
    std::memcpy(&bits, &value, sizeof bits);
    return bits;
#endif
}

[[nodiscard]] ULPGRAD_HD inline double pow_round_to_integer(double x) noexcept {
#ifdef __CUDA_ARCH__
    return rint(x);
#else
    return std::rint(x);
#endif
}

// Positive finite float32 pattern (subnormal included) to the exact double, on the bits.
[[nodiscard]] ULPGRAD_HD inline double pow_magnitude_to_double(std::uint32_t magnitude) noexcept {
    const std::uint32_t field = magnitude >> 23;
    std::uint32_t fraction = magnitude & 0x007FFFFFu;
    int exponent = 0;
    if (field == 0u) {
        const int width = significant_bits(magnitude);
        fraction = (magnitude << (24 - width)) & 0x007FFFFFu;
        exponent = width - 150;
    } else {
        exponent = static_cast<int>(field) - 127;
    }
    const std::uint64_t bits =
        (static_cast<std::uint64_t>(exponent + 1023) << 52) |
        (static_cast<std::uint64_t>(fraction) << 29);
    return pow_double_from_bits(bits);
}

[[nodiscard]] ULPGRAD_HD inline double pow_signed_to_double(std::uint32_t bits) noexcept {
    const double magnitude = pow_magnitude_to_double(bits & 0x7FFFFFFFu);
    return (bits & 0x80000000u) != 0u ? -magnitude : magnitude;
}

// True when the finite float32 pattern encodes an integer (zero included, except |y| < 1).
[[nodiscard]] ULPGRAD_HD inline bool pow_is_integer_bits(std::uint32_t bits) noexcept {
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    if (magnitude < 0x3F800000u) {
        return false;
    }
    if (magnitude >= 0x7F800000u) {
        return false;
    }
    const int exponent = static_cast<int>(magnitude >> 23) - 127;
    if (exponent >= 23) {
        return true;
    }
    const int shift = 23 - exponent;
    const std::uint32_t mask = (1u << shift) - 1u;
    return ((magnitude & 0x007FFFFFu) & mask) == 0u;
}

[[nodiscard]] ULPGRAD_HD inline bool pow_is_odd_integer_bits(std::uint32_t bits) noexcept {
    if (!pow_is_integer_bits(bits)) {
        return false;
    }
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    const int exponent = static_cast<int>(magnitude >> 23) - 127;
    if (exponent >= 24) {
        return false;
    }
    const std::uint32_t fraction = magnitude & 0x007FFFFFu;
    if (exponent == 23) {
        return (fraction & 1u) != 0u;
    }
    const int shift = 23 - exponent;
    return (((0x00800000u | fraction) >> shift) & 1u) != 0u;
}

// ln(|x|) in double for a positive finite float32 pattern.
[[nodiscard]] ULPGRAD_HD inline double pow_log_double(std::uint32_t magnitude) noexcept {
    const LogReduction reduction = reduce_for_log(bit_pattern_to_float(magnitude));
    const double m = pow_magnitude_to_double(float_to_bit_pattern(reduction.mantissa));
    const double t = m - 1.0;
    const double h = 2.0 + t;
    const double d = (2.0 - h) + t;
    const double s = t / h;
    const double residual = ULPGRAD_FMA64(s, h, -t);
    const double z = s * s;
    double p = pow_coeffs::r6;
    p = ULPGRAD_FMA64(p, z, pow_coeffs::r5);
    p = ULPGRAD_FMA64(p, z, pow_coeffs::r4);
    p = ULPGRAD_FMA64(p, z, pow_coeffs::r3);
    p = ULPGRAD_FMA64(p, z, pow_coeffs::r2);
    p = ULPGRAD_FMA64(p, z, pow_coeffs::r1);
    p = ULPGRAD_FMA64(p, z, pow_coeffs::r0);
    const double two_s = s + s;
    const double series = ULPGRAD_FMA64(two_s * z, p, 0.0);
    const double correction = -2.0 * (residual + ULPGRAD_FMA64(t, d, 0.0) / h) / h;
    const double log_m = two_s + (series + correction);
    const double e = static_cast<double>(reduction.exponent);
    const double shift = ULPGRAD_FMA64(e, pow_coeffs::ln2_lo, 0.0);
    const double small = log_m + shift;
    return ULPGRAD_FMA64(e, pow_coeffs::ln2_hi, small);
}

// exp(z) in double for a finite z in the float32 result range.
[[nodiscard]] ULPGRAD_HD inline double pow_exp_double(double z) noexcept {
    const int k = static_cast<int>(
        pow_round_to_integer(ULPGRAD_FMA64(z, pow_coeffs::inv_ln2, 0.0)));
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
    const int field = static_cast<int>(bits >> 52) + k;
    if (field >= 0x7FF) {
        return pow_double_from_bits(0x7FF0000000000000ull);
    }
    if (field <= 0) {
        return 0.0;
    }
    return pow_double_from_bits((bits & 0x000FFFFFFFFFFFFFull) |
                                (static_cast<std::uint64_t>(field) << 52));
}

// Round a positive finite normal double to float32 (RNE) on the bits, subnormal grid included.
[[nodiscard]] ULPGRAD_HD inline std::uint32_t pow_round_to_float_bits(double value) noexcept {
    const std::uint64_t bits = pow_double_to_bits(value);
    const int exponent = static_cast<int>((bits >> 52) & 0x7FFu) - 1023;
    const std::uint64_t significand = (1ull << 52) | (bits & 0x000FFFFFFFFFFFFFull);
    if (exponent > 127) {
        return 0x7F800000u;
    }
    if (exponent >= -126) {
        const std::uint64_t quotient = significand >> 29;
        const std::uint64_t remainder = significand & ((1ull << 29) - 1ull);
        const std::uint64_t half = 1ull << 28;
        std::uint64_t rounded = quotient;
        if (remainder > half || (remainder == half && (rounded & 1ull) != 0ull)) {
            ++rounded;
        }
        int adjusted = exponent;
        if (rounded == (1ull << 24)) {
            rounded >>= 1;
            ++adjusted;
        }
        if (adjusted > 127) {
            return 0x7F800000u;
        }
        return (static_cast<std::uint32_t>(adjusted + 127) << 23) |
               static_cast<std::uint32_t>(rounded & 0x7FFFFFull);
    }
    if (exponent < -150) {
        return 0u;
    }
    const int shift = -97 - exponent;
    std::uint64_t rounded = significand >> shift;
    const std::uint64_t remainder = significand & ((1ull << shift) - 1ull);
    const std::uint64_t half = 1ull << (shift - 1);
    if (remainder > half || (remainder == half && (rounded & 1ull) != 0ull)) {
        ++rounded;
    }
    return static_cast<std::uint32_t>(rounded);
}

}  // namespace detail

// x^y on the full float32 range with the IEEE 754-2019 9.2.1 special cases.
[[nodiscard]] ULPGRAD_HD inline float pow(float x, float y) noexcept {
    const std::uint32_t x_bits = detail::float_to_bit_pattern(x);
    const std::uint32_t y_bits = detail::float_to_bit_pattern(y);
    const std::uint32_t x_magnitude = x_bits & 0x7FFFFFFFu;
    const std::uint32_t y_magnitude = y_bits & 0x7FFFFFFFu;
    if (y_magnitude == 0u) {
        return 1.0f;
    }
    if (x_bits == 0x3F800000u) {
        return 1.0f;
    }
    if (x_bits == 0xBF800000u && y_magnitude == 0x7F800000u) {
        return 1.0f;
    }
    if (x_magnitude > 0x7F800000u) {
        return x;
    }
    if (y_magnitude > 0x7F800000u) {
        return y;
    }
    const bool x_is_negative = (x_bits & 0x80000000u) != 0u;
    const bool y_is_negative = (y_bits & 0x80000000u) != 0u;
    if (x_magnitude == 0x7F800000u) {
        const bool odd = y_magnitude != 0x7F800000u && detail::pow_is_odd_integer_bits(y_bits);
        const std::uint32_t sign = (x_is_negative && odd) ? 0x80000000u : 0u;
        return detail::bit_pattern_to_float(y_is_negative ? sign : (sign | 0x7F800000u));
    }
    if (y_magnitude == 0x7F800000u) {
        const bool x_less_than_one = x_magnitude < 0x3F800000u;
        const bool result_is_infinite = (x_less_than_one == y_is_negative);
        return detail::bit_pattern_to_float(result_is_infinite ? 0x7F800000u : 0u);
    }
    if (x_magnitude == 0u) {
        const bool odd = detail::pow_is_odd_integer_bits(y_bits);
        const std::uint32_t sign = (x_is_negative && odd) ? 0x80000000u : 0u;
        return detail::bit_pattern_to_float(y_is_negative ? (sign | 0x7F800000u) : sign);
    }
    if (x_is_negative && !detail::pow_is_integer_bits(y_bits)) {
        return detail::bit_pattern_to_float(0x7FC00000u);
    }
    const bool negative_result = x_is_negative && detail::pow_is_odd_integer_bits(y_bits);
    const double log_abs_x = detail::pow_log_double(x_magnitude);
    const double y_double = detail::pow_signed_to_double(y_bits);
    const double z = ULPGRAD_FMA64(y_double, log_abs_x, 0.0);
    std::uint32_t magnitude_bits = 0u;
    if (z > 90.0) {
        magnitude_bits = 0x7F800000u;
    } else if (z < -104.0) {
        magnitude_bits = 0u;
    } else {
        magnitude_bits =
            detail::pow_round_to_float_bits(detail::pow_exp_double(z));
    }
    if (negative_result) {
        magnitude_bits |= 0x80000000u;
    }
    return detail::bit_pattern_to_float(magnitude_bits);
}

}  // namespace ulpgrad
