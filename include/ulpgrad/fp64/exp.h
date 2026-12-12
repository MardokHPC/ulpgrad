// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/fp64/detail/coefficients64.h>
#include <ulpgrad/fp64/detail/fp64_bits.h>

namespace ulpgrad {
namespace fp64 {

// e^x in binary64, rounded to nearest; +inf at and above the overflow threshold,
// +0 at and below the underflow threshold. The positive part of a separate,
// opt-in line: no float32 header includes this one, and this one includes none.
[[nodiscard]] ULPGRAD_HD inline double exp(double x) noexcept {
    const std::uint64_t bits = detail::double_to_bit_pattern(x);
    if ((bits & 0x7FFFFFFFFFFFFFFFull) > 0x7FF0000000000000ull) {
        return x;  // NaN
    }
    if (x >= detail::exp_coeffs::overflow_threshold) {
        return detail::bit_pattern_to_double(0x7FF0000000000000ull);
    }
    if (x <= detail::exp_coeffs::underflow_threshold) {
        return 0.0;  // never -0
    }

    // k*ln2_hi is exact (33-bit hi, |k| <= 1024) and x - k*ln2_hi is exact too, so
    // the reduction costs no rounding; the second fma carries the tail of ln2.
    const double k = detail::round_to_nearest_even(x * detail::exp_coeffs::inv_ln2);
    double r = ULPGRAD_FMA64(-k, detail::exp_coeffs::ln2_hi, x);
    r = ULPGRAD_FMA64(-k, detail::exp_coeffs::ln2_lo, r);

    // exp(r) = 1 + r*S(r), S a degree-12 fit of expm1(r)/r: one fma rounds the
    // whole leading term, so `1 +` never spends a rounding of its own.
    double p = detail::exp_coeffs::c12;
    p = ULPGRAD_FMA64(p, r, detail::exp_coeffs::c11);
    p = ULPGRAD_FMA64(p, r, detail::exp_coeffs::c10);
    p = ULPGRAD_FMA64(p, r, detail::exp_coeffs::c9);
    p = ULPGRAD_FMA64(p, r, detail::exp_coeffs::c8);
    p = ULPGRAD_FMA64(p, r, detail::exp_coeffs::c7);
    p = ULPGRAD_FMA64(p, r, detail::exp_coeffs::c6);
    p = ULPGRAD_FMA64(p, r, detail::exp_coeffs::c5);
    p = ULPGRAD_FMA64(p, r, detail::exp_coeffs::c4);
    p = ULPGRAD_FMA64(p, r, detail::exp_coeffs::c3);
    p = ULPGRAD_FMA64(p, r, detail::exp_coeffs::c2);
    p = ULPGRAD_FMA64(p, r, detail::exp_coeffs::c1);
    p = ULPGRAD_FMA64(p, r, detail::exp_coeffs::c0);
    const double y = ULPGRAD_FMA64(r, p, 1.0);

    return detail::scale_by_pow2(y, static_cast<int>(k));
}

}  // namespace fp64
}  // namespace ulpgrad
