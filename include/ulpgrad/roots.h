// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/detail/bits.h>
#include <ulpgrad/detail/coefficients.h>

#include <cstdint>

namespace ulpgrad {

// square root of a float32: correctly rounded, FTZ-safe on the bits.
[[nodiscard]] ULPGRAD_HD inline float sqrt(float x) noexcept {
    const std::uint32_t bits = detail::float_to_bit_pattern(x);
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    if ((bits - 0x00800000u) < 0x7F000000u) {
        return detail::square_root(x);  // positive normal: correctly rounded hardware sqrt
    }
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

// cube root of a float32: odd, exponent mod 3 on the bits, one Newton step.
[[nodiscard]] ULPGRAD_HD inline float cbrt(float x) noexcept {
    const std::uint32_t bits = detail::float_to_bit_pattern(x);
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    if (magnitude > 0x7F800000u) {
        return x;  // NaN keeps its payload
    }
    if (magnitude == 0u || magnitude == 0x7F800000u) {
        return x;  // +-0 and +-inf
    }

    // x = m * 2^(3k + r): exponent mod 3 on the bits, final 2^k exact since results are normal.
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
    int k = exponent / 3;
    int r = exponent - 3 * k;
    if (r < 0) {
        r += 3;
        --k;
    }
    const float y = detail::bit_pattern_to_float(
        (static_cast<std::uint32_t>(127 + r) << 23) | fraction);

    const float t = y - detail::cbrt_coeffs::center;
    float q = detail::cbrt_coeffs::c10;
    q = ULPGRAD_FMA(q, t, detail::cbrt_coeffs::c9);
    q = ULPGRAD_FMA(q, t, detail::cbrt_coeffs::c8);
    q = ULPGRAD_FMA(q, t, detail::cbrt_coeffs::c7);
    q = ULPGRAD_FMA(q, t, detail::cbrt_coeffs::c6);
    q = ULPGRAD_FMA(q, t, detail::cbrt_coeffs::c5);
    q = ULPGRAD_FMA(q, t, detail::cbrt_coeffs::c4);
    q = ULPGRAD_FMA(q, t, detail::cbrt_coeffs::c3);
    q = ULPGRAD_FMA(q, t, detail::cbrt_coeffs::c2);
    q = ULPGRAD_FMA(q, t, detail::cbrt_coeffs::c1);
    q = ULPGRAD_FMA(q, t, detail::cbrt_coeffs::c0);

    const float square = ULPGRAD_FMA(q, q, 0.0f);
    const float residual = ULPGRAD_FMA(-square, q, y);
    const float root = q + residual / (3.0f * square);
    const float scaled = detail::scale_by_pow2(root, k);
    return (bits & 0x80000000u) != 0u ? detail::negate(scaled) : scaled;
}

}  // namespace ulpgrad
