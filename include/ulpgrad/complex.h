// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/detail/bits.h>
#include <ulpgrad/detail/complex_math.h>
#include <ulpgrad/detail/complex_ops.h>
#include <ulpgrad/hypot.h>
#include <ulpgrad/inverse_trig.h>
#include <ulpgrad/trig.h>

#include <cstdint>

namespace ulpgrad {

// A complex float32 number: a plain aggregate of its two components.
struct complex {
    float re;
    float im;
};

[[nodiscard]] ULPGRAD_HD inline complex operator+(complex a, complex b) noexcept {
    return complex{detail::add_ieee(a.re, b.re), detail::add_ieee(a.im, b.im)};
}

[[nodiscard]] ULPGRAD_HD inline complex operator-(complex a, complex b) noexcept {
    return complex{detail::add_ieee(a.re, detail::negate(b.re)),
                   detail::add_ieee(a.im, detail::negate(b.im))};
}

[[nodiscard]] ULPGRAD_HD inline complex operator-(complex a) noexcept {
    return complex{detail::negate(a.re), detail::negate(a.im)};
}

namespace detail {

[[nodiscard]] ULPGRAD_HD inline bool complex_component_equal(float a, float b) noexcept {
    const std::uint32_t ab = float_to_bit_pattern(a);
    const std::uint32_t bb = float_to_bit_pattern(b);
    const std::uint32_t am = ab & 0x7FFFFFFFu;
    const std::uint32_t bm = bb & 0x7FFFFFFFu;
    if (am > 0x7F800000u || bm > 0x7F800000u) {
        return false;  // NaN is never equal
    }
    if (am == 0u && bm == 0u) {
        return true;  // +0 and -0 are equal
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
    float re = 0.0f;
    float im = 0.0f;
    detail::complex_mul(a.re, a.im, b.re, b.im, &re, &im);
    return complex{re, im};
}

[[nodiscard]] ULPGRAD_HD inline complex operator/(complex a, complex b) noexcept {
    float re = 0.0f;
    float im = 0.0f;
    detail::complex_div(a.re, a.im, b.re, b.im, &re, &im);
    return complex{re, im};
}

[[nodiscard]] ULPGRAD_HD inline float abs(complex z) noexcept {
    return hypot(z.re, z.im);
}

[[nodiscard]] ULPGRAD_HD inline float arg(complex z) noexcept {
    if ((detail::float_to_bit_pattern(z.re) & 0x7FFFFFFFu) > 0x7F800000u) {
        return z.re;
    }
    if ((detail::float_to_bit_pattern(z.im) & 0x7FFFFFFFu) > 0x7F800000u) {
        return z.im;
    }
    return atan2(z.im, z.re);
}

[[nodiscard]] ULPGRAD_HD inline complex conj(complex z) noexcept {
    return complex{z.re, detail::negate(z.im)};
}

[[nodiscard]] ULPGRAD_HD inline float norm(complex z) noexcept {
    return detail::add_ieee(detail::multiply_ieee(z.re, z.re, 0),
                            detail::multiply_ieee(z.im, z.im, 0));
}

[[nodiscard]] ULPGRAD_HD inline complex proj(complex z) noexcept {
    const std::uint32_t re_mag = detail::float_to_bit_pattern(z.re) & 0x7FFFFFFFu;
    const std::uint32_t im_bits = detail::float_to_bit_pattern(z.im);
    const std::uint32_t im_mag = im_bits & 0x7FFFFFFFu;
    if (re_mag == 0x7F800000u || im_mag == 0x7F800000u) {
        return complex{detail::bit_pattern_to_float(0x7F800000u),
                       detail::bit_pattern_to_float(im_bits & 0x80000000u)};
    }
    return z;
}

[[nodiscard]] ULPGRAD_HD inline complex polar(float rho, float theta) noexcept {
    if ((detail::float_to_bit_pattern(rho) & 0x7FFFFFFFu) > 0x7F800000u) {
        return complex{rho, rho};
    }
    if ((detail::float_to_bit_pattern(theta) & 0x7FFFFFFFu) > 0x7F800000u) {
        return complex{theta, theta};
    }
    float sine = 0.0f;
    float cosine = 0.0f;
    sincos(theta, &sine, &cosine);
    return complex{detail::multiply_ieee(rho, cosine, 0),
                   detail::multiply_ieee(rho, sine, 0)};
}

[[nodiscard]] ULPGRAD_HD inline complex exp(complex z) noexcept {
    complex result{0.0f, 0.0f};
    detail::complex_exp_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex log(complex z) noexcept {
    complex result{0.0f, 0.0f};
    detail::complex_log_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex log2(complex z) noexcept {
    complex result{0.0f, 0.0f};
    detail::complex_log2_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex log10(complex z) noexcept {
    complex result{0.0f, 0.0f};
    detail::complex_log10_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex sqrt(complex z) noexcept {
    complex result{0.0f, 0.0f};
    detail::complex_sqrt_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex rsqrt(complex z) noexcept {
    complex result{0.0f, 0.0f};
    detail::complex_rsqrt_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex pow(complex z, complex w) noexcept {
    const detail::complex_value value = detail::complex_pow_impl(z.re, z.im, w.re, w.im);
    return complex{value.re, value.im};
}

[[nodiscard]] ULPGRAD_HD inline complex sin(complex z) noexcept {
    complex result{0.0f, 0.0f};
    detail::complex_sin_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex cos(complex z) noexcept {
    complex result{0.0f, 0.0f};
    detail::complex_cos_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

ULPGRAD_HD inline void sincos(complex z, complex* sin_out, complex* cos_out) noexcept {
    detail::complex_sincos_impl(z.re, z.im, &sin_out->re, &sin_out->im, &cos_out->re,
                                &cos_out->im);
}

[[nodiscard]] ULPGRAD_HD inline complex tan(complex z) noexcept {
    complex result{0.0f, 0.0f};
    detail::complex_tan_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex asin(complex z) noexcept {
    complex result{0.0f, 0.0f};
    detail::complex_asin_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex acos(complex z) noexcept {
    complex result{0.0f, 0.0f};
    detail::complex_acos_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex atan(complex z) noexcept {
    complex result{0.0f, 0.0f};
    detail::complex_atan_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex sinh(complex z) noexcept {
    complex result{0.0f, 0.0f};
    detail::complex_sinh_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex cosh(complex z) noexcept {
    complex result{0.0f, 0.0f};
    detail::complex_cosh_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex tanh(complex z) noexcept {
    complex result{0.0f, 0.0f};
    detail::complex_tanh_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex asinh(complex z) noexcept {
    complex result{0.0f, 0.0f};
    detail::complex_asinh_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex acosh(complex z) noexcept {
    complex result{0.0f, 0.0f};
    detail::complex_acosh_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

[[nodiscard]] ULPGRAD_HD inline complex atanh(complex z) noexcept {
    complex result{0.0f, 0.0f};
    detail::complex_atanh_impl(z.re, z.im, &result.re, &result.im);
    return result;
}

}  // namespace ulpgrad
