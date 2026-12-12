// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/exp.h>
#include <ulpgrad/detail/bits.h>
#include <ulpgrad/detail/coefficients.h>

#include <cstdint>

namespace ulpgrad {

namespace detail {

// erfc(x) for x in [0, zero_threshold): the callers guard the range above it.
// One factor per range, then e^{-x^2} through exp_times, which folds the factor
// in before the power-of-two scaling so the subnormal tail is rounded once.
[[nodiscard]] ULPGRAD_HD inline float erfc_positive(float x) noexcept {
    if (x < 0.5f) {
        float p = erf_coeffs::s8;
        p = ULPGRAD_FMA(p, x, erf_coeffs::s7);
        p = ULPGRAD_FMA(p, x, erf_coeffs::s6);
        p = ULPGRAD_FMA(p, x, erf_coeffs::s5);
        p = ULPGRAD_FMA(p, x, erf_coeffs::s4);
        p = ULPGRAD_FMA(p, x, erf_coeffs::s3);
        p = ULPGRAD_FMA(p, x, erf_coeffs::s2);
        p = ULPGRAD_FMA(p, x, erf_coeffs::s1);
        return ULPGRAD_FMA(p, x, erf_coeffs::s0);
    }
    if (x < 1.0f) {
        const float t = x - 0.75f;  // exact by Sterbenz
        float p = erf_coeffs::h8;
        p = ULPGRAD_FMA(p, t, erf_coeffs::h7);
        p = ULPGRAD_FMA(p, t, erf_coeffs::h6);
        p = ULPGRAD_FMA(p, t, erf_coeffs::h5);
        p = ULPGRAD_FMA(p, t, erf_coeffs::h4);
        p = ULPGRAD_FMA(p, t, erf_coeffs::h3);
        p = ULPGRAD_FMA(p, t, erf_coeffs::h2);
        p = ULPGRAD_FMA(p, t, erf_coeffs::h1);
        return ULPGRAD_FMA(p, t, erf_coeffs::h0);
    }

    // x^2 as hi+lo: e^{-x^2} transmits the absolute error of the exponent as a
    // relative error of the result, and one float32 x^2 at x = 10 is 64 ULP of it.
    const float x2 = ULPGRAD_FMA(x, x, 0.0f);
    const float x2_lo = ULPGRAD_FMA(x, x, -x2);  // exact residual
    float factor;
    if (x < 2.0f) {
        const float t = x - 1.5f;  // exact by Sterbenz
        float p = erf_coeffs::m9;
        p = ULPGRAD_FMA(p, t, erf_coeffs::m8);
        p = ULPGRAD_FMA(p, t, erf_coeffs::m7);
        p = ULPGRAD_FMA(p, t, erf_coeffs::m6);
        p = ULPGRAD_FMA(p, t, erf_coeffs::m5);
        p = ULPGRAD_FMA(p, t, erf_coeffs::m4);
        p = ULPGRAD_FMA(p, t, erf_coeffs::m3);
        p = ULPGRAD_FMA(p, t, erf_coeffs::m2);
        p = ULPGRAD_FMA(p, t, erf_coeffs::m1);
        factor = ULPGRAD_FMA(p, t, erf_coeffs::m0);
    } else if (x < 4.0f) {
        const float t = x - 3.0f;  // exact by Sterbenz
        float p = erf_coeffs::n12;
        p = ULPGRAD_FMA(p, t, erf_coeffs::n11);
        p = ULPGRAD_FMA(p, t, erf_coeffs::n10);
        p = ULPGRAD_FMA(p, t, erf_coeffs::n9);
        p = ULPGRAD_FMA(p, t, erf_coeffs::n8);
        p = ULPGRAD_FMA(p, t, erf_coeffs::n7);
        p = ULPGRAD_FMA(p, t, erf_coeffs::n6);
        p = ULPGRAD_FMA(p, t, erf_coeffs::n5);
        p = ULPGRAD_FMA(p, t, erf_coeffs::n4);
        p = ULPGRAD_FMA(p, t, erf_coeffs::n3);
        p = ULPGRAD_FMA(p, t, erf_coeffs::n2);
        p = ULPGRAD_FMA(p, t, erf_coeffs::n1);
        factor = ULPGRAD_FMA(p, t, erf_coeffs::n0);
    } else {
        // x e^{x^2} erfc(x) = c0 + u*Q(u) with u = 1/x^2; c0 is the pinned
        // asymptote 1/sqrt(pi), so the polynomial carries only the correction.
        const float u = 1.0f / x2;
        float q = erf_coeffs::t5;
        q = ULPGRAD_FMA(q, u, erf_coeffs::t4);
        q = ULPGRAD_FMA(q, u, erf_coeffs::t3);
        q = ULPGRAD_FMA(q, u, erf_coeffs::t2);
        q = ULPGRAD_FMA(q, u, erf_coeffs::t1);
        q = ULPGRAD_FMA(q, u, erf_coeffs::t0);
        const float numerator = ULPGRAD_FMA(q, u, erf_coeffs::tail_c0);
        factor = numerator / x;
    }
    factor = ULPGRAD_FMA(-x2_lo, factor, factor);  // e^{-x2_lo}, one rounding
    return exp_times(-x2, factor);
}

}  // namespace detail

// erf, rounded to nearest; +-1 from the saturation threshold, sign of zero kept.
[[nodiscard]] ULPGRAD_HD inline float erf(float x) noexcept {
    const std::uint32_t bits = detail::float_to_bit_pattern(x);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return x;  // NaN
    }
    const float magnitude = detail::bit_pattern_to_float(bits & 0x7FFFFFFFu);
    if (magnitude < 1.0f) {
        // erf(x) = x*P(x^2): the leading x is exact and P is O(1), so the sign of
        // a zero rides on the product and the roundings of P are relative to it.
        const float square = ULPGRAD_FMA(x, x, 0.0f);
        float p = detail::erf_coeffs::p6;
        p = ULPGRAD_FMA(p, square, detail::erf_coeffs::p5);
        p = ULPGRAD_FMA(p, square, detail::erf_coeffs::p4);
        p = ULPGRAD_FMA(p, square, detail::erf_coeffs::p3);
        p = ULPGRAD_FMA(p, square, detail::erf_coeffs::p2);
        p = ULPGRAD_FMA(p, square, detail::erf_coeffs::p1);
        p = ULPGRAD_FMA(p, square, detail::erf_coeffs::p0);
        // The product is formed in the normal range: a subnormal result would be
        // flushed by -ftz=true before it could be rounded on the subnormal grid.
        return detail::multiply_scaled(x, p, 0);
    }
    // 1 - erfc(x) is safe here: erfc is at most 0.157, so its absolute error
    // weighs at most a fifth of the result. It is not safe for erfc itself.
    if (magnitude < detail::erf_coeffs::saturation) {
        const float value = 1.0f - detail::erfc_positive(magnitude);
        return (bits & 0x80000000u) != 0u ? -value : value;
    }
    return detail::bit_pattern_to_float((bits & 0x80000000u) | 0x3F800000u);  // +-1
}

// erfc, rounded to nearest; +0 at and above the zero threshold, 2 towards -inf.
[[nodiscard]] ULPGRAD_HD inline float erfc(float x) noexcept {
    const std::uint32_t bits = detail::float_to_bit_pattern(x);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return x;  // NaN
    }
    const float magnitude = detail::bit_pattern_to_float(bits & 0x7FFFFFFFu);
    if (magnitude >= detail::erf_coeffs::zero_threshold) {
        // erfc(x) is below half the smallest subnormal there, and -inf is below it.
        return (bits & 0x80000000u) != 0u ? 2.0f : 0.0f;
    }
    if ((bits & 0x80000000u) == 0u) {
        return detail::erfc_positive(magnitude);
    }
    // 2 - erfc(-x) needs no compensation: erfc(-x) is at most 1, so one ULP of it
    // is half an ULP of a result in [1, 2], and the subtraction is one rounding.
    return 2.0f - detail::erfc_positive(magnitude);
}

}  // namespace ulpgrad
