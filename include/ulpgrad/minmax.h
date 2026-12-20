// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/detail/bits.h>

#include <cstdint>

namespace ulpgrad {

namespace detail {

ULPGRAD_HD inline bool minmax_nan_bits(std::uint32_t bits) noexcept {
    return (bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u;
}

// std::fmin/std::fmax selection on the patterns: one NaN yields the other operand, both NaN the first.
// Both zeros choose -0 for min and +0 for max independently of argument order.
ULPGRAD_HD inline std::uint32_t min_bits(std::uint32_t x, std::uint32_t y) noexcept {
    const bool x_nan = minmax_nan_bits(x);
    const bool y_nan = minmax_nan_bits(y);
    if (x_nan) {
        return y_nan ? x : y;
    }
    if (y_nan) {
        return x;
    }
    if ((x & 0x7FFFFFFFu) == 0u && (y & 0x7FFFFFFFu) == 0u) {
        return (x | y) & 0x80000000u;
    }
    return monotone_key(x) <= monotone_key(y) ? x : y;
}

ULPGRAD_HD inline std::uint32_t max_bits(std::uint32_t x, std::uint32_t y) noexcept {
    const bool x_nan = minmax_nan_bits(x);
    const bool y_nan = minmax_nan_bits(y);
    if (x_nan) {
        return y_nan ? x : y;
    }
    if (y_nan) {
        return x;
    }
    if ((x & 0x7FFFFFFFu) == 0u && (y & 0x7FFFFFFFu) == 0u) {
        return (x & y) & 0x80000000u;
    }
    return monotone_key(x) >= monotone_key(y) ? x : y;
}

}  // namespace detail

// std::fmin semantics, bit-level: one NaN yields the other operand.
[[nodiscard]] ULPGRAD_HD inline float min(float x, float y) noexcept {
    return detail::bit_pattern_to_float(
        detail::min_bits(detail::float_to_bit_pattern(x), detail::float_to_bit_pattern(y)));
}

// std::fmax semantics, bit-level: one NaN yields the other operand.
[[nodiscard]] ULPGRAD_HD inline float max(float x, float y) noexcept {
    return detail::bit_pattern_to_float(
        detail::max_bits(detail::float_to_bit_pattern(x), detail::float_to_bit_pattern(y)));
}

}  // namespace ulpgrad
