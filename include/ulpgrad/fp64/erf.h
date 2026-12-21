// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/fp64/detail/coefficients64.h>
#include <ulpgrad/fp64/detail/fp64_bits.h>
#include <ulpgrad/fp64/exp.h>

#include <cstdint>

namespace ulpgrad {
namespace fp64 {

// erf(x) in binary64, rounded to nearest; +-1 from the bisected saturation pattern on,
// the sign of a zero kept and a NaN payload returned unchanged.
[[nodiscard]] ULPGRAD_HD inline double erf(double x) noexcept {
    const std::uint64_t bits = detail::double_to_bit_pattern(x);
    const std::uint64_t magnitude = bits & 0x7FFFFFFFFFFFFFFFull;
    if (magnitude > 0x7FF0000000000000ull) {
        return x;  // NaN keeps its payload
    }
    if (magnitude >= detail::erf_coeffs::saturation_bits) {
        return detail::bit_pattern_to_double((bits & 0x8000000000000000ull) |
                                             0x3FF0000000000000ull);  // +-1
    }
    const double a = detail::bit_pattern_to_double(magnitude);
    double value = 0.0;
    if (magnitude < 0x3FF0000000000000ull) {
        // erf(x) = x*P(x^2): the leading x is exact and P is O(1).
        const double square = ULPGRAD_FMA64(a, a, 0.0);
        double p = detail::erf_coeffs::p16;
        p = ULPGRAD_FMA64(p, square, detail::erf_coeffs::p15);
        p = ULPGRAD_FMA64(p, square, detail::erf_coeffs::p14);
        p = ULPGRAD_FMA64(p, square, detail::erf_coeffs::p13);
        p = ULPGRAD_FMA64(p, square, detail::erf_coeffs::p12);
        p = ULPGRAD_FMA64(p, square, detail::erf_coeffs::p11);
        p = ULPGRAD_FMA64(p, square, detail::erf_coeffs::p10);
        p = ULPGRAD_FMA64(p, square, detail::erf_coeffs::p9);
        p = ULPGRAD_FMA64(p, square, detail::erf_coeffs::p8);
        p = ULPGRAD_FMA64(p, square, detail::erf_coeffs::p7);
        p = ULPGRAD_FMA64(p, square, detail::erf_coeffs::p6);
        p = ULPGRAD_FMA64(p, square, detail::erf_coeffs::p5);
        p = ULPGRAD_FMA64(p, square, detail::erf_coeffs::p4);
        p = ULPGRAD_FMA64(p, square, detail::erf_coeffs::p3);
        p = ULPGRAD_FMA64(p, square, detail::erf_coeffs::p2);
        p = ULPGRAD_FMA64(p, square, detail::erf_coeffs::p1);
        p = ULPGRAD_FMA64(p, square, detail::erf_coeffs::p0);
        value = a * p;
    } else {
        // erfc(a) = e^{-a^2} * F(a): a^2 as hi + lo, one factor per range.
        const double square = ULPGRAD_FMA64(a, a, 0.0);
        const double square_lo = ULPGRAD_FMA64(a, a, -square);
        double factor = 0.0;
        if (a < 2.0) {
            const double t = a - 1.5;  // exact by Sterbenz
            double p = detail::erf_coeffs::m16;
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::m15);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::m14);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::m13);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::m12);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::m11);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::m10);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::m9);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::m8);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::m7);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::m6);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::m5);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::m4);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::m3);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::m2);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::m1);
            factor = ULPGRAD_FMA64(p, t, detail::erf_coeffs::m0);
        } else if (a < 4.0) {
            const double t = a - 3.0;  // exact by Sterbenz
            double p = detail::erf_coeffs::n20;
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::n19);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::n18);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::n17);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::n16);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::n15);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::n14);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::n13);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::n12);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::n11);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::n10);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::n9);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::n8);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::n7);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::n6);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::n5);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::n4);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::n3);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::n2);
            p = ULPGRAD_FMA64(p, t, detail::erf_coeffs::n1);
            factor = ULPGRAD_FMA64(p, t, detail::erf_coeffs::n0);
        } else {
            // x*e^{x^2}*erfc(x) = c0 + u*Q(u) with u = 1/x^2.
            const double u = 1.0 / square;
            double q = detail::erf_coeffs::t12;
            q = ULPGRAD_FMA64(q, u, detail::erf_coeffs::t11);
            q = ULPGRAD_FMA64(q, u, detail::erf_coeffs::t10);
            q = ULPGRAD_FMA64(q, u, detail::erf_coeffs::t9);
            q = ULPGRAD_FMA64(q, u, detail::erf_coeffs::t8);
            q = ULPGRAD_FMA64(q, u, detail::erf_coeffs::t7);
            q = ULPGRAD_FMA64(q, u, detail::erf_coeffs::t6);
            q = ULPGRAD_FMA64(q, u, detail::erf_coeffs::t5);
            q = ULPGRAD_FMA64(q, u, detail::erf_coeffs::t4);
            q = ULPGRAD_FMA64(q, u, detail::erf_coeffs::t3);
            q = ULPGRAD_FMA64(q, u, detail::erf_coeffs::t2);
            q = ULPGRAD_FMA64(q, u, detail::erf_coeffs::t1);
            q = ULPGRAD_FMA64(q, u, detail::erf_coeffs::t0);
            const double numerator = ULPGRAD_FMA64(q, u, detail::erf_coeffs::tail_c0);
            factor = numerator / a;
        }
        factor = ULPGRAD_FMA64(-square_lo, factor, factor);  // e^{-square_lo}, one rounding
        // The product is pinned: a free one feeding the subtraction would be contracted on the device.
        const double tail = ULPGRAD_FMA64(exp(-square), factor, 0.0);
        value = 1.0 - tail;
    }
    return (bits & 0x8000000000000000ull) != 0ull ? -value : value;
}

}  // namespace fp64
}  // namespace ulpgrad
