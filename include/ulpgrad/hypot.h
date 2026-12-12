// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/detail/bits.h>

#include <cstdint>

namespace ulpgrad {

namespace detail {

// Pattern of 2^-24: below it (b/a)^2 is under half an ulp of 1, and the answer is a.
constexpr std::uint32_t hypot_ratio_floor_bits = 0x33800000u;

// sqrt(x^2 + y^2) without an intermediate that overflows or underflows: the
// larger magnitude is factored out as a*sqrt(1+(b/a)^2), the ratio goes through
// the FTZ recipe because b/a can be subnormal, and the product is scaled on the
// bits so a subnormal result is rounded once. Every test that decides a branch
// reads the bit pattern: -ftz=true flushes the operand of a float compare.
[[nodiscard]] ULPGRAD_HD inline float hypot_impl(float x, float y) noexcept {
    const std::uint32_t x_bits = float_to_bit_pattern(x);
    const std::uint32_t y_bits = float_to_bit_pattern(y);
    const std::uint32_t x_magnitude = x_bits & 0x7FFFFFFFu;
    const std::uint32_t y_magnitude = y_bits & 0x7FFFFFFFu;
    if (x_magnitude == 0x7F800000u || y_magnitude == 0x7F800000u) {
        return bit_pattern_to_float(0x7F800000u);  // an infinity outranks a NaN: IEEE 754-2019 9.2
    }
    if (x_magnitude > 0x7F800000u) {
        return x;  // a NaN keeps its payload, the first argument first
    }
    if (y_magnitude > 0x7F800000u) {
        return y;
    }
    const bool x_is_larger = x_magnitude >= y_magnitude;
    const std::uint32_t larger = x_is_larger ? x_magnitude : y_magnitude;
    const std::uint32_t smaller = x_is_larger ? y_magnitude : x_magnitude;
    if (smaller == 0u) {
        return bit_pattern_to_float(larger);  // |x|, and +0 for a zero pair
    }
    const float a = bit_pattern_to_float(larger);
    const float ratio = ratio_in_unit(bit_pattern_to_float(smaller), a);
    if (float_to_bit_pattern(ratio) < hypot_ratio_floor_bits) {
        return a;  // the correction is below half an ulp of a, so a is the rounded answer
    }
    const float scale = square_root(ULPGRAD_FMA(ratio, ratio, 1.0f));
    return multiply_scaled(a, scale, 0);
}

}  // namespace detail

// sqrt(x^2 + y^2) on the full float32 range: +inf when either argument is
// infinite, the payload of a NaN argument, and no overflow or underflow in
// between.
[[nodiscard]] ULPGRAD_HD inline float hypot(float x, float y) noexcept {
    return detail::hypot_impl(x, y);
}

}  // namespace ulpgrad
