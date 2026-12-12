// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/exp.h>
#include <ulpgrad/detail/bits.h>
#include <ulpgrad/detail/coefficients.h>

#include <cstdint>

namespace ulpgrad {

// 0.5*x*(1 + tanh(z)) with z = sqrt(2/pi)*(x + 0.044715*x^3), written as
// x*sigmoid(2z): 1 + tanh(z) cancels in the negative tail, sigmoid does not.
[[nodiscard]] ULPGRAD_HD inline float gelu_tanh(float x) noexcept {
    const std::uint32_t bits = detail::float_to_bit_pattern(x);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return x;  // NaN
    }
    if (bits == 0xFF800000u) {
        return detail::bit_pattern_to_float(0x80000000u);  // -inf * 0 would be NaN
    }
    // t as hi+lo: in the negative tail an absolute error of t is a relative error of g.
    // The zero addends pin each product, or nvcc contracts it into a residual sum.
    const float x2 = ULPGRAD_FMA(x, x, 0.0f);
    const float e2 = ULPGRAD_FMA(x, x, -x2);  // x*x = x2 + e2 exactly
    const float p = ULPGRAD_FMA(detail::gelu_coeffs::b_hi, x2, 0.0f);
    const float ep = ULPGRAD_FMA(detail::gelu_coeffs::b_hi, x2, -p);
    const float q = ULPGRAD_FMA(detail::gelu_coeffs::b_hi, e2, 0.0f);
    const float r = ULPGRAD_FMA(detail::gelu_coeffs::b_lo, x2, 0.0f);
    const float u = 1.0f + p;
    const float bp = u - p;
    const float eu = (p - (u - bp)) + (1.0f - bp);  // TwoSum(p, 1)
    const float u_lo = (eu + ep) + (q + r);
    const float s = ULPGRAD_FMA(detail::gelu_coeffs::a_hi, x, 0.0f);
    const float es = ULPGRAD_FMA(detail::gelu_coeffs::a_hi, x, -s);
    const float t_hi = ULPGRAD_FMA(s, u, 0.0f);
    if (t_hi >= 104.0f) {
        return x;  // sigma(2z) is 1 to the last bit from here on
    }
    // t = -inf from the x^3 overflow lands here too, before t_lo sees infinities.
    if (t_hi <= -107.0f) {
        return detail::bit_pattern_to_float(0x80000000u);  // under half the smallest subnormal
    }
    const float s_lo = ULPGRAD_FMA(s, u_lo, 0.0f);
    const float es_hi = ULPGRAD_FMA(es, u, 0.0f);
    const float a_lo = ULPGRAD_FMA(ULPGRAD_FMA(detail::gelu_coeffs::a_lo, x, 0.0f), u, 0.0f);
    const float t_lo = ((ULPGRAD_FMA(s, u, -t_hi) + s_lo) + es_hi) + a_lo;
    // -17 is where e^t drops below 2^-24, so sigma(t) is e^t to half an ULP there.
    if (t_hi >= -17.0f) {
        const float factor = ULPGRAD_FMA(-1.0f, t_lo, 1.0f);  // e^-t_lo, one rounding
        // The quotient is formed with x hoisted: a subnormal x, or a quotient
        // that underflows, would be flushed by -ftz=true before the scaling.
        return detail::divide_scaled(x, 1.0f + detail::exp_times(-t_hi, factor), 0);
    }
    // The result may be subnormal here: fold x in before the power of two, so the
    // subnormal grid is rounded once instead of amplified by |x|; the sign rides
    // on the bits, not on an fp32 negate that -ftz=true would flush.
    const float factor = ULPGRAD_FMA(x, t_lo, x);  // x*(1 + t_lo), one rounding
    return detail::exp_times(t_hi, factor);
}

}  // namespace ulpgrad
