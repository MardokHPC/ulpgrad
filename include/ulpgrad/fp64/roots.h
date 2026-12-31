// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/fp64/detail/coefficients64.h>
#include <ulpgrad/fp64/detail/fp64_bits.h>

#include <cmath>
#include <cstdint>

namespace ulpgrad {
namespace fp64 {

namespace detail {

// Correctly rounded binary64 square root: the hardware step, always in round-to-nearest.
[[nodiscard]] ULPGRAD_HD inline double square_root(double x) noexcept {
#ifdef __CUDA_ARCH__
    return __dsqrt_rn(x);
#elif defined(__HIP_DEVICE_COMPILE__) || defined(__SYCL_DEVICE_ONLY__)
    return __builtin_sqrt(x);
#else
    return std::sqrt(x);
#endif
}

}  // namespace detail

// square root of a double: correctly rounded, the exponent split evenly on the bits.
[[nodiscard]] ULPGRAD_HD inline double sqrt(double x) noexcept {
    const std::uint64_t bits = detail::double_to_bit_pattern(x);
    const std::uint64_t magnitude = bits & 0x7FFFFFFFFFFFFFFFull;
    if (magnitude > 0x7FF0000000000000ull) {
        return x;  // NaN keeps its payload
    }
    if (magnitude == 0ull) {
        return x;  // sqrt(+-0) = +-0
    }
    if ((bits & 0x8000000000000000ull) != 0ull) {
        return detail::bit_pattern_to_double(0x7FF8000000000000ull);  // negative or -inf
    }
    if (magnitude == 0x7FF0000000000000ull) {
        return x;  // sqrt(+inf) = +inf
    }

    // x = m * 2^(2*half), m in [1, 4): the exponent leaves exactly.
    std::uint64_t fraction = magnitude & 0x000FFFFFFFFFFFFFull;
    int exponent = 0;
    if (magnitude < 0x0010000000000000ull) {
        const int width = detail::significant_bits(magnitude);
        const int shift = 53 - width;
        fraction = (magnitude << shift) & 0x000FFFFFFFFFFFFFull;
        exponent = -1022 - shift;
    } else {
        exponent = static_cast<int>(magnitude >> 52) - 1023;
    }
    const int odd = exponent & 1;
    const int half = (exponent - odd) / 2;
    const std::uint64_t m_bits =
        (static_cast<std::uint64_t>(1023 + odd) << 52) | fraction;
    const double m = detail::bit_pattern_to_double(m_bits);
    const double root = detail::square_root(m);  // correctly rounded, m normal
    return detail::scale_by_pow2(root, half);    // exact: the result is normal
}

// cube root of a double: odd, exponent mod 3 on the bits, one Newton step.
[[nodiscard]] ULPGRAD_HD inline double cbrt(double x) noexcept {
    const std::uint64_t bits = detail::double_to_bit_pattern(x);
    const std::uint64_t magnitude = bits & 0x7FFFFFFFFFFFFFFFull;
    if (magnitude > 0x7FF0000000000000ull) {
        return x;  // NaN keeps its payload
    }
    if (magnitude == 0ull || magnitude == 0x7FF0000000000000ull) {
        return x;  // +-0 and +-inf
    }

    // x = m * 2^(3k + r): exponent mod 3 on the bits, final 2^k exact since results are normal.
    std::uint64_t fraction = magnitude & 0x000FFFFFFFFFFFFFull;
    int exponent = 0;
    if (magnitude < 0x0010000000000000ull) {
        const int width = detail::significant_bits(magnitude);
        const int shift = 53 - width;
        fraction = (magnitude << shift) & 0x000FFFFFFFFFFFFFull;
        exponent = width - 1075;
    } else {
        exponent = static_cast<int>(magnitude >> 52) - 1023;
    }
    int k = exponent / 3;
    int r = exponent - 3 * k;
    if (r < 0) {
        r += 3;
        --k;
    }
    const double y = detail::bit_pattern_to_double(
        (static_cast<std::uint64_t>(1023 + r) << 52) | fraction);

    const double t = y - detail::cbrt_coeffs::center;
    double q = detail::cbrt_coeffs::c26;
    q = ULPGRAD_FMA64(q, t, detail::cbrt_coeffs::c25);
    q = ULPGRAD_FMA64(q, t, detail::cbrt_coeffs::c24);
    q = ULPGRAD_FMA64(q, t, detail::cbrt_coeffs::c23);
    q = ULPGRAD_FMA64(q, t, detail::cbrt_coeffs::c22);
    q = ULPGRAD_FMA64(q, t, detail::cbrt_coeffs::c21);
    q = ULPGRAD_FMA64(q, t, detail::cbrt_coeffs::c20);
    q = ULPGRAD_FMA64(q, t, detail::cbrt_coeffs::c19);
    q = ULPGRAD_FMA64(q, t, detail::cbrt_coeffs::c18);
    q = ULPGRAD_FMA64(q, t, detail::cbrt_coeffs::c17);
    q = ULPGRAD_FMA64(q, t, detail::cbrt_coeffs::c16);
    q = ULPGRAD_FMA64(q, t, detail::cbrt_coeffs::c15);
    q = ULPGRAD_FMA64(q, t, detail::cbrt_coeffs::c14);
    q = ULPGRAD_FMA64(q, t, detail::cbrt_coeffs::c13);
    q = ULPGRAD_FMA64(q, t, detail::cbrt_coeffs::c12);
    q = ULPGRAD_FMA64(q, t, detail::cbrt_coeffs::c11);
    q = ULPGRAD_FMA64(q, t, detail::cbrt_coeffs::c10);
    q = ULPGRAD_FMA64(q, t, detail::cbrt_coeffs::c9);
    q = ULPGRAD_FMA64(q, t, detail::cbrt_coeffs::c8);
    q = ULPGRAD_FMA64(q, t, detail::cbrt_coeffs::c7);
    q = ULPGRAD_FMA64(q, t, detail::cbrt_coeffs::c6);
    q = ULPGRAD_FMA64(q, t, detail::cbrt_coeffs::c5);
    q = ULPGRAD_FMA64(q, t, detail::cbrt_coeffs::c4);
    q = ULPGRAD_FMA64(q, t, detail::cbrt_coeffs::c3);
    q = ULPGRAD_FMA64(q, t, detail::cbrt_coeffs::c2);
    q = ULPGRAD_FMA64(q, t, detail::cbrt_coeffs::c1);
    q = ULPGRAD_FMA64(q, t, detail::cbrt_coeffs::c0);

    const double square = ULPGRAD_FMA64(q, q, 0.0);
    const double residual = ULPGRAD_FMA64(-square, q, y);
    const double root = q + residual / (3.0 * square);
    const double scaled = detail::scale_by_pow2(root, k);
    const std::uint64_t sign = bits & 0x8000000000000000ull;
    return sign != 0ull ? detail::bit_pattern_to_double(detail::double_to_bit_pattern(scaled) | sign)
                        : scaled;
}

}  // namespace fp64
}  // namespace ulpgrad
