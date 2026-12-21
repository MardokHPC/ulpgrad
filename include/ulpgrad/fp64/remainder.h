// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/fp64/detail/fp64_bits.h>

#include <cstdint>

namespace ulpgrad {
namespace fp64 {
namespace detail {

// Leading bit count of a 53-bit significand or remainder (1..53).
ULPGRAD_HD inline int remainder_bits(std::uint64_t value) noexcept {
    int width = 0;
    while (value != 0ull) {
        value >>= 1;
        ++width;
    }
    return width;
}

// Positive finite double magnitude to a 53-bit significand in [2^52, 2^53) and its leading-bit exponent.
ULPGRAD_HD inline void remainder_unpack(std::uint64_t magnitude,
                                        std::uint64_t* significand, int* exponent) noexcept {
    const std::uint64_t field = magnitude >> 52;
    if (field != 0ull) {
        *significand = 0x0010000000000000ull | (magnitude & 0x000FFFFFFFFFFFFFull);
        *exponent = static_cast<int>(field) - 1023;
    } else {
        const int width = remainder_bits(magnitude);
        *significand = magnitude << (53 - width);
        *exponent = width - 1075;
    }
}

// Floor quotient parity and remainder of (numerator_significand << shift) / denominator_significand.
[[nodiscard]] ULPGRAD_HD inline std::uint64_t remainder_divide(
    std::uint64_t numerator_significand, int shift, std::uint64_t denominator_significand,
    bool* quotient_odd) noexcept {
    std::uint64_t remainder = 0ull;
    bool odd = false;
    for (int bit = 52; bit >= 0; --bit) {
        remainder = (remainder << 1) | ((numerator_significand >> bit) & 1ull);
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

// Bit pattern of the positive double value m * 2^scale, exact for every result fmod and remainder produce.
[[nodiscard]] ULPGRAD_HD inline std::uint64_t remainder_magnitude_bits(std::uint64_t m,
                                                                       int scale) noexcept {
    const int width = remainder_bits(m);
    const int top = scale + width - 1;
    if (top >= -1022) {
        const std::uint64_t normalized = m << (53 - width);
        return (static_cast<std::uint64_t>(top + 1023) << 52) |
               (normalized & 0x000FFFFFFFFFFFFFull);
    }
    if (top < -1074) {
        return 0ull;
    }
    const int shift = scale + 1074;
    return shift >= 0 ? (m << shift) : (m >> (-shift));
}

}  // namespace detail

// fmod(x, y) on the full binary64 range: exact unsigned remainder on the significand bits, sign of x.
[[nodiscard]] ULPGRAD_HD inline double fmod(double x, double y) noexcept {
    const std::uint64_t x_bits = detail::double_to_bit_pattern(x);
    const std::uint64_t y_bits = detail::double_to_bit_pattern(y);
    const std::uint64_t x_magnitude = x_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t y_magnitude = y_bits & 0x7FFFFFFFFFFFFFFFull;
    if (x_magnitude > 0x7FF0000000000000ull) {
        return x;  // NaN keeps its payload, first argument first
    }
    if (y_magnitude > 0x7FF0000000000000ull) {
        return y;
    }
    if (y_magnitude == 0ull || x_magnitude == 0x7FF0000000000000ull) {
        return detail::bit_pattern_to_double(0x7FF8000000000000ull);
    }
    if (y_magnitude == 0x7FF0000000000000ull || x_magnitude == 0ull ||
        x_magnitude < y_magnitude) {
        return x;  // |x| < |y|, x is zero, or y is infinite
    }
    std::uint64_t x_significand = 0ull;
    std::uint64_t y_significand = 0ull;
    int x_exponent = 0;
    int y_exponent = 0;
    detail::remainder_unpack(x_magnitude, &x_significand, &x_exponent);
    detail::remainder_unpack(y_magnitude, &y_significand, &y_exponent);
    const std::uint64_t remainder = detail::remainder_divide(
        x_significand, x_exponent - y_exponent, y_significand, nullptr);
    if (remainder == 0ull) {
        return detail::bit_pattern_to_double(x_bits & 0x8000000000000000ull);
    }
    const std::uint64_t magnitude_bits =
        detail::remainder_magnitude_bits(remainder, y_exponent - 52);
    return detail::bit_pattern_to_double(magnitude_bits | (x_bits & 0x8000000000000000ull));
}

// remainder(x, y) on the full binary64 range: exact remainder for the nearest-even integer quotient.
[[nodiscard]] ULPGRAD_HD inline double remainder(double x, double y) noexcept {
    const std::uint64_t x_bits = detail::double_to_bit_pattern(x);
    const std::uint64_t y_bits = detail::double_to_bit_pattern(y);
    const std::uint64_t x_magnitude = x_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t y_magnitude = y_bits & 0x7FFFFFFFFFFFFFFFull;
    if (x_magnitude > 0x7FF0000000000000ull) {
        return x;  // NaN keeps its payload, first argument first
    }
    if (y_magnitude > 0x7FF0000000000000ull) {
        return y;
    }
    if (y_magnitude == 0ull || x_magnitude == 0x7FF0000000000000ull) {
        return detail::bit_pattern_to_double(0x7FF8000000000000ull);
    }
    if (y_magnitude == 0x7FF0000000000000ull || x_magnitude == 0ull) {
        return x;  // y is infinite, or x is a signed zero
    }
    std::uint64_t x_significand = 0ull;
    std::uint64_t y_significand = 0ull;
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
        const int base = x_exponent - 52;
        const std::uint64_t magnitude =
            (y_significand << (y_exponent - x_exponent)) - x_significand;
        const std::uint64_t magnitude_bits = detail::remainder_magnitude_bits(magnitude, base);
        return detail::bit_pattern_to_double(magnitude_bits |
                                             ((x_bits & 0x8000000000000000ull) ^
                                              0x8000000000000000ull));
    }
    bool quotient_odd = false;
    const std::uint64_t remainder = detail::remainder_divide(
        x_significand, x_exponent - y_exponent, y_significand, &quotient_odd);
    const std::uint64_t twice = remainder << 1;
    bool negative_relative = false;
    std::uint64_t magnitude = remainder;
    if (twice > y_significand) {
        magnitude = y_significand - remainder;
        negative_relative = true;
    } else if (twice == y_significand && quotient_odd) {
        magnitude = y_significand - remainder;
        negative_relative = true;
    }
    if (magnitude == 0ull) {
        return detail::bit_pattern_to_double(x_bits & 0x8000000000000000ull);
    }
    const std::uint64_t magnitude_bits =
        detail::remainder_magnitude_bits(magnitude, y_exponent - 52);
    const std::uint64_t sign =
        (x_bits & 0x8000000000000000ull) ^
        (negative_relative ? 0x8000000000000000ull : 0ull);
    return detail::bit_pattern_to_double(magnitude_bits | sign);
}

}  // namespace fp64
}  // namespace ulpgrad
