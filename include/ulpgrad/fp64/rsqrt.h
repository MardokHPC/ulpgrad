// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/fp64/detail/coefficients64.h>
#include <ulpgrad/fp64/detail/fp64_bits.h>

#include <cstdint>

namespace ulpgrad {
namespace fp64 {

// 1/sqrt(x), rounded to nearest; +inf at +0, -inf at -0, NaN for x < 0.
[[nodiscard]] ULPGRAD_HD inline double rsqrt(double x) noexcept {
    const std::uint64_t bits = detail::double_to_bit_pattern(x);
    const std::uint64_t magnitude = bits & 0x7FFFFFFFFFFFFFFFull;
    if (magnitude > 0x7FF0000000000000ull) {
        return x;  // NaN
    }
    if (magnitude == 0ull) {
        return detail::bit_pattern_to_double(
            (bits & 0x8000000000000000ull) | 0x7FF0000000000000ull);  // 1/sqrt(+-0)
    }
    if ((bits & 0x8000000000000000ull) != 0ull) {
        return detail::bit_pattern_to_double(0x7FF8000000000000ull);  // sqrt of a negative
    }
    if (magnitude == 0x7FF0000000000000ull) {
        return 0.0;  // 1/sqrt(+inf)
    }

    // x = m * 2^(2k), m in [1, 4): the power of two leaves exactly, so Newton sees only m.
    std::uint64_t fraction = magnitude & 0x000FFFFFFFFFFFFFull;
    int exponent = 0;
    if (magnitude < 0x0010000000000000ull) {
        const int width = detail::significant_bits(magnitude);
        fraction = (magnitude << (53 - width)) & 0x000FFFFFFFFFFFFFull;
        exponent = width - 1075;
    } else {
        exponent = static_cast<int>(magnitude >> 52) - 1023;
    }
    const int odd = exponent & 1;
    const int half_exponent = (exponent - odd) / 2;
    const std::uint64_t m_bits =
        (static_cast<std::uint64_t>(1023 + odd) << 52) | fraction;
    const double m = detail::bit_pattern_to_double(m_bits);

    // y <- y + y*(0.5 - (m/2)*y^2), four times.
    const double half = 0.5 * m;  // exact
    const std::uint64_t y_bits = detail::rsqrt_coeffs::magic - (m_bits >> 1);
    double y = detail::bit_pattern_to_double(y_bits);
    for (int step = 0; step < detail::rsqrt_coeffs::newton_steps; ++step) {
        const double square = ULPGRAD_FMA64(y, y, 0.0);
        const double correction = ULPGRAD_FMA64(-half, square, 0.5);
        y = ULPGRAD_FMA64(y, correction, y);
    }

    return detail::scale_by_pow2(y, -half_exponent);
}

}  // namespace fp64
}  // namespace ulpgrad
