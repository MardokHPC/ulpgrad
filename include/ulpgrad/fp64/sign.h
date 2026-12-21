// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/fp64/detail/fp64_bits.h>

#include <cstdint>

namespace ulpgrad {
namespace fp64 {

// |x|: clear the sign bit; -0 becomes +0, NaN payload kept.
[[nodiscard]] ULPGRAD_HD inline double abs(double x) noexcept {
    return detail::bit_pattern_to_double(detail::double_to_bit_pattern(x) &
                                         0x7FFFFFFFFFFFFFFFull);
}

// copysign(mag, sgn): magnitude bits of mag, sign bit of sgn.
[[nodiscard]] ULPGRAD_HD inline double copysign(double mag, double sgn) noexcept {
    const std::uint64_t magnitude = detail::double_to_bit_pattern(mag) & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t sign = detail::double_to_bit_pattern(sgn) & 0x8000000000000000ull;
    return detail::bit_pattern_to_double(magnitude | sign);
}

}  // namespace fp64
}  // namespace ulpgrad
