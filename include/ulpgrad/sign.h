// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/detail/bits.h>

#include <cstdint>

namespace ulpgrad {

// |x|: clear the sign bit; -0 becomes +0, NaN payload kept.
[[nodiscard]] ULPGRAD_HD inline float abs(float x) noexcept {
    return detail::bit_pattern_to_float(detail::float_to_bit_pattern(x) & 0x7FFFFFFFu);
}

// copysign(mag, sgn): magnitude bits of mag, sign bit of sgn.
[[nodiscard]] ULPGRAD_HD inline float copysign(float mag, float sgn) noexcept {
    const std::uint32_t magnitude = detail::float_to_bit_pattern(mag) & 0x7FFFFFFFu;
    const std::uint32_t sign = detail::float_to_bit_pattern(sgn) & 0x80000000u;
    return detail::bit_pattern_to_float(magnitude | sign);
}

}  // namespace ulpgrad
