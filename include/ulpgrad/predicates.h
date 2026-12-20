// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/detail/bits.h>

#include <cstdint>

namespace ulpgrad {

// True for a NaN pattern: all-ones exponent, non-zero fraction.
[[nodiscard]] ULPGRAD_HD inline bool isnan(float x) noexcept {
    const std::uint32_t bits = detail::float_to_bit_pattern(x);
    return (bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u;
}

// True for +inf and -inf: all-ones exponent, zero fraction.
[[nodiscard]] ULPGRAD_HD inline bool isinf(float x) noexcept {
    const std::uint32_t bits = detail::float_to_bit_pattern(x);
    return (bits & 0x7FFFFFFFu) == 0x7F800000u;
}

// True for every pattern whose exponent is not all-ones: zeros and subnormals included.
[[nodiscard]] ULPGRAD_HD inline bool isfinite(float x) noexcept {
    const std::uint32_t bits = detail::float_to_bit_pattern(x);
    return (bits & 0x7F800000u) != 0x7F800000u;
}

}  // namespace ulpgrad
