// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/detail/bits.h>

#include <cstdint>

namespace ulpgrad {

namespace detail {

// Positive finite float32 magnitude to a 24-bit significand in [2^23, 2^24) and its leading-bit exponent.
ULPGRAD_HD inline void remainder_unpack(std::uint32_t magnitude,
                                       std::uint32_t* significand, int* exponent) noexcept {
    const std::uint32_t field = magnitude >> 23;
    if (field != 0u) {
        *significand = 0x00800000u | (magnitude & 0x007FFFFFu);
        *exponent = static_cast<int>(field) - 127;
    } else {
        const int width = significant_bits(magnitude);
        *significand = magnitude << (24 - width);
        *exponent = width - 150;
    }
}

// Floor quotient parity and remainder of (numerator_significand << shift) / denominator_significand.
[[nodiscard]] ULPGRAD_HD inline std::uint32_t remainder_divide(
    std::uint32_t numerator_significand, int shift, std::uint32_t denominator_significand,
    bool* quotient_odd) noexcept {
    std::uint32_t remainder = 0u;
    bool odd = false;
    for (int bit = 23; bit >= 0; --bit) {
        remainder = (remainder << 1) | ((numerator_significand >> bit) & 1u);
        if (remainder >= denominator_significand) {
            remainder -= denominator_significand;
            odd = true;
        } else {
            odd = false;
        }
    }
    for (int i = 0; i < shift; ++i) {
        remainder <<= 1;
        if (remainder >= denominator_significand) {
            remainder -= denominator_significand;
            odd = true;
        } else {
            odd = false;
        }
    }
    if (quotient_odd != nullptr) {
        *quotient_odd = odd;
    }
    return remainder;
}

// Bit pattern of the positive float32 value m * 2^scale, exact for every result fmod and remainder produce.
[[nodiscard]] ULPGRAD_HD inline std::uint32_t remainder_magnitude_bits(std::uint32_t m,
                                                                       int scale) noexcept {
    const int width = significant_bits(m);
    const int top = scale + width - 1;
    if (top >= -126) {
        const std::uint32_t normalized = m << (24 - width);
        return (static_cast<std::uint32_t>(top + 127) << 23) | (normalized & 0x007FFFFFu);
    }
    if (top < -149) {
        return 0u;
    }
    const int shift = scale + 149;
    return shift >= 0 ? (m << shift) : (m >> (-shift));
}

}  // namespace detail

// fmod(x, y) on the full float32 range: exact unsigned remainder on the significand bits, sign of x.
[[nodiscard]] ULPGRAD_HD inline float fmod(float x, float y) noexcept {
    const std::uint32_t x_bits = detail::float_to_bit_pattern(x);
    const std::uint32_t y_bits = detail::float_to_bit_pattern(y);
    const std::uint32_t x_magnitude = x_bits & 0x7FFFFFFFu;
    const std::uint32_t y_magnitude = y_bits & 0x7FFFFFFFu;
    if (x_magnitude > 0x7F800000u) {
        return x;  // NaN keeps its payload, first argument first
    }
    if (y_magnitude > 0x7F800000u) {
        return y;
    }
    if (y_magnitude == 0u || x_magnitude == 0x7F800000u) {
        return detail::bit_pattern_to_float(0x7FC00000u);
    }
    if (y_magnitude == 0x7F800000u || x_magnitude == 0u || x_magnitude < y_magnitude) {
        return x;  // |x| < |y|, x is zero, or y is infinite
    }
    const std::uint32_t yf = y_magnitude >> 23;
    if (yf >= 24u && (x_magnitude >> 23) - yf <= 23u) {
        const float a = detail::bit_pattern_to_float(x_magnitude);
        const float b = detail::bit_pattern_to_float(y_magnitude);
        const float q = static_cast<float>(static_cast<std::uint32_t>(a / b));
        float r = ULPGRAD_FMA(-q, b, a);
        if ((detail::float_to_bit_pattern(r) & 0x80000000u) != 0u) {
            r = r + b;
        }
        if ((detail::float_to_bit_pattern(r) & 0x7FFFFFFFu) == 0u) {
            return detail::bit_pattern_to_float(x_bits & 0x80000000u);
        }
        return detail::bit_pattern_to_float(detail::float_to_bit_pattern(r) |
                                            (x_bits & 0x80000000u));
    }
    std::uint32_t x_significand = 0u;
    std::uint32_t y_significand = 0u;
    int x_exponent = 0;
    int y_exponent = 0;
    detail::remainder_unpack(x_magnitude, &x_significand, &x_exponent);
    detail::remainder_unpack(y_magnitude, &y_significand, &y_exponent);
    const std::uint32_t remainder = detail::remainder_divide(
        x_significand, x_exponent - y_exponent, y_significand, nullptr);
    if (remainder == 0u) {
        return detail::bit_pattern_to_float(x_bits & 0x80000000u);
    }
    const std::uint32_t magnitude_bits =
        detail::remainder_magnitude_bits(remainder, y_exponent - 23);
    return detail::bit_pattern_to_float(magnitude_bits | (x_bits & 0x80000000u));
}

// remainder(x, y) on the full float32 range: exact remainder for the nearest-even integer quotient.
[[nodiscard]] ULPGRAD_HD inline float remainder(float x, float y) noexcept {
    const std::uint32_t x_bits = detail::float_to_bit_pattern(x);
    const std::uint32_t y_bits = detail::float_to_bit_pattern(y);
    const std::uint32_t x_magnitude = x_bits & 0x7FFFFFFFu;
    const std::uint32_t y_magnitude = y_bits & 0x7FFFFFFFu;
    if (x_magnitude > 0x7F800000u) {
        return x;  // NaN keeps its payload, first argument first
    }
    if (y_magnitude > 0x7F800000u) {
        return y;
    }
    if (y_magnitude == 0u || x_magnitude == 0x7F800000u) {
        return detail::bit_pattern_to_float(0x7FC00000u);
    }
    if (y_magnitude == 0x7F800000u || x_magnitude == 0u) {
        return x;  // y is infinite, or x is a signed zero
    }
    const std::uint32_t xf = x_magnitude >> 23;
    const std::uint32_t yf = y_magnitude >> 23;
    if (xf != 0u && xf + 1u < yf) {
        return x;  // |x| < |y|/2 with normal operands two exponents apart: quotient is zero
    }
    if (xf != 0u && yf >= 25u && xf <= yf + 23u && yf <= xf + 1u) {
        const float a = detail::bit_pattern_to_float(x_magnitude);
        const float b = detail::bit_pattern_to_float(y_magnitude);
        const float q0 = detail::round_to_nearest_even(a / b);
        float r = ULPGRAD_FMA(-q0, b, a);
        const std::uint32_t r_bits = detail::float_to_bit_pattern(r);
        const float abs_r =
            detail::bit_pattern_to_float(r_bits & 0x7FFFFFFFu);
        const float twice = abs_r + abs_r;
        bool adjust = twice > b;
        if (twice == b) {
            adjust = (static_cast<int>(q0) & 1) != 0;
        }
        if (adjust) {
            r = (r_bits & 0x80000000u) != 0u ? r + b : r - b;
        }
        const std::uint32_t final_bits = detail::float_to_bit_pattern(r);
        if ((final_bits & 0x7FFFFFFFu) == 0u) {
            return detail::bit_pattern_to_float(x_bits & 0x80000000u);
        }
        const std::uint32_t sign =
            (x_bits & 0x80000000u) ^ (final_bits & 0x80000000u);
        return detail::bit_pattern_to_float((final_bits & 0x7FFFFFFFu) | sign);
    }
    std::uint32_t x_significand = 0u;
    std::uint32_t y_significand = 0u;
    int x_exponent = 0;
    int y_exponent = 0;
    detail::remainder_unpack(x_magnitude, &x_significand, &x_exponent);
    detail::remainder_unpack(y_magnitude, &y_significand, &y_exponent);
    if (x_magnitude < y_magnitude) {
        const bool twice_greater =
            x_exponent + 1 > y_exponent ||
            (x_exponent + 1 == y_exponent && x_significand > y_significand);
        if (!twice_greater) {
            return x;  // |x| <= |y|/2: the nearest even quotient is zero, ties included
        }
        const int base = x_exponent - 23;
        const std::uint32_t magnitude = (y_significand << (y_exponent - x_exponent)) - x_significand;
        const std::uint32_t magnitude_bits = detail::remainder_magnitude_bits(magnitude, base);
        return detail::bit_pattern_to_float(magnitude_bits |
                                           ((x_bits & 0x80000000u) ^ 0x80000000u));
    }
    bool quotient_odd = false;
    const std::uint32_t remainder = detail::remainder_divide(
        x_significand, x_exponent - y_exponent, y_significand, &quotient_odd);
    const std::uint32_t twice = remainder << 1;
    bool negative_relative = false;
    std::uint32_t magnitude = remainder;
    if (twice > y_significand) {
        magnitude = y_significand - remainder;
        negative_relative = true;
    } else if (twice == y_significand && quotient_odd) {
        magnitude = y_significand - remainder;
        negative_relative = true;
    }
    if (magnitude == 0u) {
        return detail::bit_pattern_to_float(x_bits & 0x80000000u);
    }
    const std::uint32_t magnitude_bits =
        detail::remainder_magnitude_bits(magnitude, y_exponent - 23);
    const std::uint32_t sign =
        (x_bits & 0x80000000u) ^ (negative_relative ? 0x80000000u : 0u);
    return detail::bit_pattern_to_float(magnitude_bits | sign);
}

}  // namespace ulpgrad
