// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/detail/bits.h>
#include <ulpgrad/exp.h>

#include <cstdint>

namespace ulpgrad {

// hyperbolic sine of a float32: odd, FTZ-safe on the bits.
[[nodiscard]] ULPGRAD_HD inline float sinh(float x) noexcept {
    const std::uint32_t bits = detail::float_to_bit_pattern(x);
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    if (magnitude > 0x7F800000u) {
        return x;  // NaN keeps its payload
    }
    if (magnitude < 0x39000000u) {
        return x;  // +-0, subnormals and |x| < 2^-13: sinh(x) rounds to x
    }
    if (magnitude == 0x7F800000u) {
        return x;  // +-inf
    }
    const bool negative = (bits & 0x80000000u) != 0u;
    const float a = detail::bit_pattern_to_float(magnitude);
    if (magnitude >= 0x42B40000u) {
        return detail::bit_pattern_to_float((bits & 0x80000000u) | 0x7F800000u);  // >= 90
    }
    if (magnitude >= 0x41200000u) {
        return detail::exp_times(a, negative ? -0.5f : 0.5f);  // half exp(|x|), sign in the factor
    }
    const float difference = expm1(a) - expm1(-a);
    return negative ? -0.5f * difference : 0.5f * difference;
}

// hyperbolic cosine of a float32: even, never subnormal.
[[nodiscard]] ULPGRAD_HD inline float cosh(float x) noexcept {
    const std::uint32_t bits = detail::float_to_bit_pattern(x);
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    if (magnitude > 0x7F800000u) {
        return x;  // NaN keeps its payload
    }
    if (magnitude == 0x7F800000u) {
        return detail::bit_pattern_to_float(0x7F800000u);  // cosh(+-inf) = +inf
    }
    if (magnitude < 0x39000000u) {
        return 1.0f;  // +-0, subnormals and |x| < 2^-13
    }
    const float a = detail::bit_pattern_to_float(magnitude);
    if (magnitude >= 0x42B40000u) {
        return detail::bit_pattern_to_float(0x7F800000u);  // >= 90 overflows to +inf
    }
    if (magnitude >= 0x41200000u) {
        return detail::exp_times(a, 0.5f);  // half exp(x) for even arguments
    }
    const float sum = expm1(a) + expm1(-a);
    return ULPGRAD_FMA(0.5f, sum, 1.0f);
}

}  // namespace ulpgrad
