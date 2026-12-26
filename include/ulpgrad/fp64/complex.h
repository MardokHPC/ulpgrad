// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/fp64/detail/complex_math.h>
#include <ulpgrad/fp64/detail/complex_ops.h>
#include <ulpgrad/fp64/inverse_trig.h>
#include <ulpgrad/fp64/roots.h>
#include <ulpgrad/fp64/trig.h>

#include <cstdint>

namespace ulpgrad {
namespace fp64 {

// A complex binary64 number: a plain aggregate of its two components.
struct complex {
    double re;
    double im;
};

[[nodiscard]] ULPGRAD_HD inline complex operator+(complex a, complex b) noexcept {
    return complex{detail::complex_sum_ieee(a.re, b.re), detail::complex_sum_ieee(a.im, b.im)};
}

[[nodiscard]] ULPGRAD_HD inline complex operator-(complex a, complex b) noexcept {
    return complex{detail::complex_sum_ieee(a.re, detail::complex_negate(b.re)),
                   detail::complex_sum_ieee(a.im, detail::complex_negate(b.im))};
}

[[nodiscard]] ULPGRAD_HD inline complex operator-(complex a) noexcept {
    return complex{detail::complex_negate(a.re), detail::complex_negate(a.im)};
}

namespace detail {

// Bit-level equality of two binary64 components: NaN false, both signed zeros equal.
[[nodiscard]] ULPGRAD_HD inline bool complex_component_equal(double a, double b) noexcept {
    const std::uint64_t ab = double_to_bit_pattern(a);
    const std::uint64_t bb = double_to_bit_pattern(b);
    const bool a_nan = (ab & 0x7FF0000000000000ull) == 0x7FF0000000000000ull &&
                       (ab & 0x000FFFFFFFFFFFFFull) != 0ull;
    const bool b_nan = (bb & 0x7FF0000000000000ull) == 0x7FF0000000000000ull &&
                       (bb & 0x000FFFFFFFFFFFFFull) != 0ull;
    if (a_nan || b_nan) {
        return false;
    }
    if ((ab & 0x7FFFFFFFFFFFFFFFull) == 0ull && (bb & 0x7FFFFFFFFFFFFFFFull) == 0ull) {
        return true;
    }
    return ab == bb;
}

}  // namespace detail

[[nodiscard]] ULPGRAD_HD inline bool operator==(complex a, complex b) noexcept {
    return detail::complex_component_equal(a.re, b.re) &&
           detail::complex_component_equal(a.im, b.im);
}

[[nodiscard]] ULPGRAD_HD inline bool operator!=(complex a, complex b) noexcept {
    return !(a == b);
}

[[nodiscard]] ULPGRAD_HD inline complex operator*(complex a, complex b) noexcept {
    double re = 0.0;
    double im = 0.0;
    detail::complex_mul(a.re, a.im, b.re, b.im, &re, &im);
    return complex{re, im};
}

[[nodiscard]] ULPGRAD_HD inline complex operator/(complex a, complex b) noexcept {
    double re = 0.0;
    double im = 0.0;
    detail::complex_div(a.re, a.im, b.re, b.im, &re, &im);
    return complex{re, im};
}

[[nodiscard]] ULPGRAD_HD inline double abs(complex z) noexcept {
    if (detail::complex_is_inf(z.re) || detail::complex_is_inf(z.im)) {
        return detail::bit_pattern_to_double(0x7FF0000000000000ull);
    }
    if (detail::complex_is_nan(z.re)) {
        return z.re;
    }
    if (detail::complex_is_nan(z.im)) {
        return z.im;
    }
    const std::uint64_t re_mag = detail::complex_magnitude(z.re);
    const std::uint64_t im_mag = detail::complex_magnitude(z.im);
    const std::uint64_t max_mag = re_mag > im_mag ? re_mag : im_mag;
    if (max_mag == 0ull) {
        return detail::complex_signed_zero(0ull);
    }
    const int e = detail::complex_exponent_of(detail::bit_pattern_to_double(max_mag));
    const double xs = detail::complex_scale_value(z.re, -e);
    const double ys = detail::complex_scale_value(z.im, -e);
    const double xx = ULPGRAD_FMA64(xs, xs, -0.0);
    const double yy = ULPGRAD_FMA64(ys, ys, -0.0);
    const double r = sqrt(detail::complex_sum_ieee(xx, yy));
    return detail::complex_scale_value(r, e);
}

[[nodiscard]] ULPGRAD_HD inline double arg(complex z) noexcept {
    if (detail::complex_is_nan(z.re)) {
        return z.re;
    }
    if (detail::complex_is_nan(z.im)) {
        return z.im;
    }
    return atan2(z.im, z.re);
}

[[nodiscard]] ULPGRAD_HD inline complex conj(complex z) noexcept {
    return complex{z.re, detail::complex_negate(z.im)};
}

[[nodiscard]] ULPGRAD_HD inline double norm(complex z) noexcept {
    const double re2 = detail::complex_product_ieee(z.re, z.re);
    const double im2 = detail::complex_product_ieee(z.im, z.im);
    return detail::complex_sum_ieee(re2, im2);
}

[[nodiscard]] ULPGRAD_HD inline complex proj(complex z) noexcept {
    const std::uint64_t im_bits = detail::double_to_bit_pattern(z.im);
    if (detail::complex_is_inf(z.re) || detail::complex_is_inf(z.im)) {
        return complex{detail::bit_pattern_to_double(0x7FF0000000000000ull),
                       detail::complex_signed_zero(im_bits)};
    }
    return z;
}

[[nodiscard]] ULPGRAD_HD inline complex polar(double rho, double theta) noexcept {
    if (detail::complex_is_nan(rho)) {
        return complex{rho, rho};
    }
    if (detail::complex_is_nan(theta)) {
        return complex{theta, theta};
    }
    double sine = 0.0;
    double cosine = 0.0;
    sincos(theta, &sine, &cosine);
    return complex{detail::complex_product_ieee(rho, cosine),
                   detail::complex_product_ieee(rho, sine)};
}

[[nodiscard]] ULPGRAD_HD inline complex exp(complex z) noexcept {
    complex result{0.0, 0.0};
    detail::complex_exp_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex log(complex z) noexcept {
    complex result{0.0, 0.0};
    detail::complex_log_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex log2(complex z) noexcept {
    complex result{0.0, 0.0};
    detail::complex_log2_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex log10(complex z) noexcept {
    complex result{0.0, 0.0};
    detail::complex_log10_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex sqrt(complex z) noexcept {
    complex result{0.0, 0.0};
    detail::complex_sqrt_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex rsqrt(complex z) noexcept {
    complex result{0.0, 0.0};
    detail::complex_rsqrt_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex pow(complex z, complex w) noexcept {
    complex result{0.0, 0.0};
    detail::complex_pow_impl(z.re, z.im, w.re, w.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex sin(complex z) noexcept {
    complex result{0.0, 0.0};
    detail::complex_sin_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex cos(complex z) noexcept {
    complex result{0.0, 0.0};
    detail::complex_cos_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

ULPGRAD_HD inline void sincos(complex z, complex* sin_out, complex* cos_out) noexcept {
    detail::complex_sincos_impl(z.re, z.im, &sin_out->re, &sin_out->im, &cos_out->re,
                                &cos_out->im);
}

[[nodiscard]] ULPGRAD_HD inline complex tan(complex z) noexcept {
    complex result{0.0, 0.0};
    detail::complex_tan_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex asin(complex z) noexcept {
    complex result{0.0, 0.0};
    detail::complex_asin_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex acos(complex z) noexcept {
    complex result{0.0, 0.0};
    detail::complex_acos_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex atan(complex z) noexcept {
    complex result{0.0, 0.0};
    detail::complex_atan_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex sinh(complex z) noexcept {
    complex result{0.0, 0.0};
    detail::complex_sinh_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex cosh(complex z) noexcept {
    complex result{0.0, 0.0};
    detail::complex_cosh_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex tanh(complex z) noexcept {
    complex result{0.0, 0.0};
    detail::complex_tanh_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex asinh(complex z) noexcept {
    complex result{0.0, 0.0};
    detail::complex_asinh_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex acosh(complex z) noexcept {
    complex result{0.0, 0.0};
    detail::complex_acosh_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex atanh(complex z) noexcept {
    complex result{0.0, 0.0};
    detail::complex_atanh_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

}  // namespace fp64
}  // namespace ulpgrad
