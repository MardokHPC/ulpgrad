// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/detail/bits.h>

#include <cstdint>

namespace ulpgrad {

namespace detail {

// Branchless uint32 order key: negatives flip every bit, positives flip the sign bit.
ULPGRAD_HD inline std::uint32_t minmax_order_key(std::uint32_t bits) noexcept {
    return bits ^ (0x80000000u | (0u - (bits >> 31)));
}

// std::fmin/std::fmax selection on the patterns: one NaN yields the other operand, both NaN the first.
// Both zeros choose -0 for min and +0 for max independently of argument order.
ULPGRAD_HD inline std::uint32_t min_bits(std::uint32_t x, std::uint32_t y) noexcept {
    const std::uint32_t x_magnitude = x & 0x7FFFFFFFu;
    const std::uint32_t y_magnitude = y & 0x7FFFFFFFu;
    const std::uint32_t ordered = minmax_order_key(x) <= minmax_order_key(y) ? x : y;
    const std::uint32_t both_zero = ((x_magnitude | y_magnitude) == 0u)
                                        ? ((x | y) & 0x80000000u)
                                        : ordered;
    const std::uint32_t result = y_magnitude > 0x7F800000u
                                     ? x
                                     : (x_magnitude > 0x7F800000u ? y : both_zero);
    return result;
}

ULPGRAD_HD inline std::uint32_t max_bits(std::uint32_t x, std::uint32_t y) noexcept {
    const std::uint32_t x_magnitude = x & 0x7FFFFFFFu;
    const std::uint32_t y_magnitude = y & 0x7FFFFFFFu;
    const std::uint32_t ordered = minmax_order_key(x) >= minmax_order_key(y) ? x : y;
    const std::uint32_t both_zero = ((x_magnitude | y_magnitude) == 0u)
                                        ? ((x & y) & 0x80000000u)
                                        : ordered;
    const std::uint32_t result = y_magnitude > 0x7F800000u
                                     ? x
                                     : (x_magnitude > 0x7F800000u ? y : both_zero);
    return result;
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
