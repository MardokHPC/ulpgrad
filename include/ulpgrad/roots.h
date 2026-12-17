// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/detail/bits.h>

#include <cstdint>

namespace ulpgrad {

// square root of a float32: correctly rounded, FTZ-safe on the bits.
[[nodiscard]] ULPGRAD_HD inline float sqrt(float x) noexcept {
    const std::uint32_t bits = detail::float_to_bit_pattern(x);
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    if (magnitude > 0x7F800000u) {
        return x;  // NaN keeps its payload
    }
    if (magnitude == 0u) {
        return x;  // sqrt(+-0) = +-0
    }
    if ((bits & 0x80000000u) != 0u) {
        return detail::bit_pattern_to_float(0x7FC00000u);  // negative or -inf
    }
    if (magnitude == 0x7F800000u) {
        return x;  // sqrt(+inf) = +inf
    }

    // x = m * 2^(2*half), m in [1, 4): the exponent leaves exactly.
    std::uint32_t fraction = magnitude & 0x007FFFFFu;
    int exponent = 0;
    if (magnitude < 0x00800000u) {
        const int width = detail::significant_bits(magnitude);
        const int shift = 24 - width;
        fraction = (magnitude << shift) & 0x007FFFFFu;
        exponent = -126 - shift;
    } else {
        exponent = static_cast<int>(magnitude >> 23) - 127;
    }
    const int odd = exponent & 1;
    const int half = (exponent - odd) / 2;
    const std::uint32_t m_bits =
        (static_cast<std::uint32_t>(127 + odd) << 23) | fraction;
    const float m = detail::bit_pattern_to_float(m_bits);
    const float root = detail::square_root(m);  // correctly rounded, m normal
    return detail::scale_by_pow2(root, half);   // exact: the result is normal
}

}  // namespace ulpgrad
