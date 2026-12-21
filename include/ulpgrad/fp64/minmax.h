// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/fp64/detail/fp64_bits.h>

#include <cstdint>

namespace ulpgrad {
namespace fp64 {

namespace detail {

// std::fmin/std::fmax selection on the patterns: one NaN yields the other operand, both NaN the first.
// Both zeros choose -0 for min and +0 for max independently of argument order.
ULPGRAD_HD inline std::uint64_t min_bits(std::uint64_t x, std::uint64_t y) noexcept {
    const bool x_nan = is_nan_bits(x);
    const bool y_nan = is_nan_bits(y);
    if (x_nan) {
        return y_nan ? x : y;
    }
    if (y_nan) {
        return x;
    }
    if ((x & 0x7FFFFFFFFFFFFFFFull) == 0ull && (y & 0x7FFFFFFFFFFFFFFFull) == 0ull) {
        return (x | y) & 0x8000000000000000ull;
    }
    return monotone_key64(x) <= monotone_key64(y) ? x : y;
}

ULPGRAD_HD inline std::uint64_t max_bits(std::uint64_t x, std::uint64_t y) noexcept {
    const bool x_nan = is_nan_bits(x);
    const bool y_nan = is_nan_bits(y);
    if (x_nan) {
        return y_nan ? x : y;
    }
    if (y_nan) {
        return x;
    }
    if ((x & 0x7FFFFFFFFFFFFFFFull) == 0ull && (y & 0x7FFFFFFFFFFFFFFFull) == 0ull) {
        return (x & y) & 0x8000000000000000ull;
    }
    return monotone_key64(x) >= monotone_key64(y) ? x : y;
}

}  // namespace detail

// std::fmin semantics, bit-level: one NaN yields the other operand.
[[nodiscard]] ULPGRAD_HD inline double min(double x, double y) noexcept {
    return detail::bit_pattern_to_double(
        detail::min_bits(detail::double_to_bit_pattern(x), detail::double_to_bit_pattern(y)));
}

// std::fmax semantics, bit-level: one NaN yields the other operand.
[[nodiscard]] ULPGRAD_HD inline double max(double x, double y) noexcept {
    return detail::bit_pattern_to_double(
        detail::max_bits(detail::double_to_bit_pattern(x), detail::double_to_bit_pattern(y)));
}

}  // namespace fp64
}  // namespace ulpgrad
