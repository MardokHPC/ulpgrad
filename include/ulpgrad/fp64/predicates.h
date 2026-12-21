// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/fp64/detail/fp64_bits.h>

#include <cstdint>

namespace ulpgrad {
namespace fp64 {

// True for a NaN pattern: all-ones exponent, non-zero fraction.
[[nodiscard]] ULPGRAD_HD inline bool isnan(double x) noexcept {
    const std::uint64_t bits = detail::double_to_bit_pattern(x);
    return (bits & 0x7FF0000000000000ull) == 0x7FF0000000000000ull &&
           (bits & 0x000FFFFFFFFFFFFFull) != 0ull;
}

// True for +inf and -inf: all-ones exponent, zero fraction.
[[nodiscard]] ULPGRAD_HD inline bool isinf(double x) noexcept {
    const std::uint64_t bits = detail::double_to_bit_pattern(x);
    return (bits & 0x7FFFFFFFFFFFFFFFull) == 0x7FF0000000000000ull;
}

// True for every pattern whose exponent is not all-ones: zeros and subnormals included.
[[nodiscard]] ULPGRAD_HD inline bool isfinite(double x) noexcept {
    const std::uint64_t bits = detail::double_to_bit_pattern(x);
    return (bits & 0x7FF0000000000000ull) != 0x7FF0000000000000ull;
}

}  // namespace fp64
}  // namespace ulpgrad
