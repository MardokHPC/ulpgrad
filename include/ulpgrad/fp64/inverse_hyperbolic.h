// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/fp64/detail/coefficients64.h>
#include <ulpgrad/fp64/detail/fp64_bits.h>
#include <ulpgrad/fp64/log.h>
#include <ulpgrad/fp64/roots.h>

#include <cstdint>

namespace ulpgrad {
namespace fp64 {

namespace detail {

// ln(1 + z) for the positive arguments the inverse hyperbolic core produces.
[[nodiscard]] ULPGRAD_HD inline double log1p(double z) noexcept {
    if (z < inverse_hyperbolic_coeffs::log1p_series_limit) {
        const double h = 2.0 + z;
        const double d = (2.0 - h) + z;
        const double s = z / h;
        const double residual = ULPGRAD_FMA64(s, h, -z);
        const double square = ULPGRAD_FMA64(s, s, 0.0);
        double p = log_coeffs::r9;
        p = ULPGRAD_FMA64(p, square, log_coeffs::r8);
        p = ULPGRAD_FMA64(p, square, log_coeffs::r7);
        p = ULPGRAD_FMA64(p, square, log_coeffs::r6);
        p = ULPGRAD_FMA64(p, square, log_coeffs::r5);
        p = ULPGRAD_FMA64(p, square, log_coeffs::r4);
        p = ULPGRAD_FMA64(p, square, log_coeffs::r3);
        p = ULPGRAD_FMA64(p, square, log_coeffs::r2);
        p = ULPGRAD_FMA64(p, square, log_coeffs::r1);
        p = ULPGRAD_FMA64(p, square, log_coeffs::r0);
        const double two_s = s + s;
        const double series = ULPGRAD_FMA64(two_s * square, p, 0.0);
        const double correction = -2.0 * (residual + ULPGRAD_FMA64(z, d, 0.0) / h) / h;
        return two_s + (series + correction);
    }
    const TwoSumResult sum = two_sum(z, 1.0);
    return ulpgrad::fp64::log(sum.sum) + sum.error / sum.sum;
}

// v + ln2 with the Fast2Sum residual of v + ln2_hi and the ln2_lo tail.
[[nodiscard]] ULPGRAD_HD inline double log_plus_ln2(double value) noexcept {
    const double sum = value + log_coeffs::ln2_hi;
    const double residual = (value - sum) + log_coeffs::ln2_hi;
    return sum + (residual + log_coeffs::ln2_lo);
}

}  // namespace detail

// inverse hyperbolic sine of a double: odd, +-inf stays.
[[nodiscard]] ULPGRAD_HD inline double asinh(double x) noexcept {
    const std::uint64_t bits = detail::double_to_bit_pattern(x);
    const std::uint64_t magnitude = bits & 0x7FFFFFFFFFFFFFFFull;
    if (magnitude > 0x7FF0000000000000ull) {
        return x;  // NaN keeps its payload
    }
    if (magnitude == 0x7FF0000000000000ull) {
        return x;  // +-inf
    }
    if (magnitude < detail::inverse_hyperbolic_coeffs::small_threshold_bits) {
        return x;  // +-0, subnormals and |x| < 2^-27: asinh(x) rounds to x
    }
    const bool negative = (bits & 0x8000000000000000ull) != 0ull;
    const double a = detail::bit_pattern_to_double(magnitude);
    double result = 0.0;
    if (magnitude >= detail::inverse_hyperbolic_coeffs::large_threshold_bits) {
        result = detail::log_plus_ln2(ulpgrad::fp64::log(a));
    } else {
        const double square = ULPGRAD_FMA64(a, a, 0.0);
        const double root = detail::square_root(ULPGRAD_FMA64(a, a, 1.0));
        const double argument = a + square / (1.0 + root);
        result = detail::log1p(argument);
    }
    return negative ? -result : result;
}

// inverse hyperbolic cosine of a double, domain x >= 1.
[[nodiscard]] ULPGRAD_HD inline double acosh(double x) noexcept {
    const std::uint64_t bits = detail::double_to_bit_pattern(x);
    const std::uint64_t magnitude = bits & 0x7FFFFFFFFFFFFFFFull;
    if (magnitude > 0x7FF0000000000000ull) {
        return x;  // NaN keeps its payload
    }
    if ((bits & 0x8000000000000000ull) != 0ull) {
        return detail::bit_pattern_to_double(0x7FF8000000000000ull);  // negative, -0 and -inf
    }
    if (magnitude == 0x7FF0000000000000ull) {
        return x;  // +inf
    }
    if (magnitude < 0x3FF0000000000000ull) {
        return detail::bit_pattern_to_double(0x7FF8000000000000ull);  // x < 1
    }
    if (magnitude == 0x3FF0000000000000ull) {
        return 0.0;  // x = 1 -> +0
    }
    const double value = detail::bit_pattern_to_double(magnitude);
    if (magnitude >= detail::inverse_hyperbolic_coeffs::large_threshold_bits) {
        return detail::log_plus_ln2(ulpgrad::fp64::log(value));
    }
    const double t = value - 1.0;
    const double root = detail::square_root(ULPGRAD_FMA64(t, value + 1.0, 0.0));
    return detail::log1p(t + root);
}

// inverse hyperbolic tangent of a double: odd, domain |x| < 1, +-1 -> +-inf.
[[nodiscard]] ULPGRAD_HD inline double atanh(double x) noexcept {
    const std::uint64_t bits = detail::double_to_bit_pattern(x);
    const std::uint64_t magnitude = bits & 0x7FFFFFFFFFFFFFFFull;
    if (magnitude > 0x7FF0000000000000ull) {
        return x;  // NaN keeps its payload
    }
    if (magnitude > 0x3FF0000000000000ull) {
        return detail::bit_pattern_to_double(0x7FF8000000000000ull);  // |x| > 1 or +-inf
    }
    if (magnitude == 0x3FF0000000000000ull) {
        return detail::bit_pattern_to_double((bits & 0x8000000000000000ull) |
                                             0x7FF0000000000000ull);  // +-1 -> +-inf
    }
    if (magnitude < detail::inverse_hyperbolic_coeffs::small_threshold_bits) {
        return x;  // +-0, subnormals and |x| < 2^-27: atanh(x) rounds to x
    }
    const bool negative = (bits & 0x8000000000000000ull) != 0ull;
    const double a = detail::bit_pattern_to_double(magnitude);
    const double numerator = a + a;  // exact
    const double denominator = 1.0 - a;  // exact for a >= 0.5 by Sterbenz
    const double ratio = numerator / denominator;
    const double half = 0.5 * detail::log1p(ratio);
    return negative ? -half : half;
}

}  // namespace fp64
}  // namespace ulpgrad
