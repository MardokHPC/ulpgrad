// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/detail/bits.h>
#include <ulpgrad/detail/coefficients.h>
#include <ulpgrad/log.h>

#include <cstdint>

namespace ulpgrad {

namespace detail {

// Full-width ln(2) assembled from the 12-bit high word and its residual.
constexpr float inverse_hyperbolic_ln2 = log_coeffs::ln2_hi + log_coeffs::ln2_lo;

}  // namespace detail

// inverse hyperbolic sine of a float32: odd, FTZ-safe on the bits.
[[nodiscard]] ULPGRAD_HD inline float asinh(float x) noexcept {
    const std::uint32_t bits = detail::float_to_bit_pattern(x);
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    if (magnitude > 0x7F800000u) {
        return x;  // NaN keeps its payload
    }
    if (magnitude == 0x7F800000u) {
        return x;  // +-inf
    }
    if (magnitude < 0x39800000u) {
        return x;  // +-0, subnormals and |x| < 2^-12: asinh(x) rounds to x
    }
    const bool negative = (bits & 0x80000000u) != 0u;
    const float a = detail::bit_pattern_to_float(magnitude);
    float result = 0.0f;
    if (magnitude >= 0x4F800000u) {  // |x| >= 2^32: ln(2|x|)
        result = log(a) + detail::inverse_hyperbolic_ln2;
    } else {
        const float square = ULPGRAD_FMA(a, a, 0.0f);
        const float root = detail::square_root(ULPGRAD_FMA(a, a, 1.0f));
        const float argument = a + detail::quotient_normal(square, 1.0f + root);
        result = detail::log1p_core(argument);
    }
    return negative ? detail::negate(result) : result;
}

// inverse hyperbolic cosine of a float32, domain x >= 1.
[[nodiscard]] ULPGRAD_HD inline float acosh(float x) noexcept {
    const std::uint32_t bits = detail::float_to_bit_pattern(x);
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    if (magnitude > 0x7F800000u) {
        return x;  // NaN keeps its payload
    }
    if ((bits & 0x80000000u) != 0u) {
        return detail::bit_pattern_to_float(0x7FC00000u);  // negative, -0 and -inf
    }
    if (magnitude == 0x7F800000u) {
        return x;  // +inf
    }
    if (magnitude < 0x3F800000u) {
        return detail::bit_pattern_to_float(0x7FC00000u);  // x < 1
    }
    if (magnitude == 0x3F800000u) {
        return 0.0f;  // x = 1 -> +0
    }
    const float value = detail::bit_pattern_to_float(magnitude);
    if (magnitude >= 0x4F800000u) {  // x >= 2^32: ln(2x)
        return log(value) + detail::inverse_hyperbolic_ln2;
    }
    const float t = value - 1.0f;
    const float root = detail::square_root(ULPGRAD_FMA(t, value + 1.0f, 0.0f));
    return detail::log1p_core(t + root);
}

// inverse hyperbolic tangent of a float32: odd, domain |x| < 1.
[[nodiscard]] ULPGRAD_HD inline float atanh(float x) noexcept {
    const std::uint32_t bits = detail::float_to_bit_pattern(x);
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    if (magnitude > 0x7F800000u) {
        return x;  // NaN keeps its payload
    }
    if (magnitude > 0x3F800000u) {
        return detail::bit_pattern_to_float(0x7FC00000u);  // |x| > 1 or +-inf
    }
    if (magnitude == 0x3F800000u) {
        return detail::bit_pattern_to_float((bits & 0x80000000u) | 0x7F800000u);  // +-1 -> +-inf
    }
    if (magnitude < 0x39000000u) {
        return x;  // +-0, subnormals and |x| < 2^-13: atanh(x) rounds to x
    }
    const bool negative = (bits & 0x80000000u) != 0u;
    const float a = detail::bit_pattern_to_float(magnitude);
    const float numerator = a + a;  // exact
    const float denominator = 1.0f - a;  // exact for a >= 0.5 by Sterbenz
    const float ratio = detail::quotient_normal(numerator, denominator);
    const float half = detail::log1p_core(ratio) * 0.5f;
    return negative ? detail::negate(half) : half;
}

}  // namespace ulpgrad
