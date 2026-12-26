// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/fp64/detail/coefficients64.h>
#include <ulpgrad/fp64/detail/fp64_bits.h>
#include <ulpgrad/fp64/log.h>

#include <cstdint>

namespace ulpgrad {
namespace fp64 {

namespace detail {

// A binary64 pair, hi + lo: the internal log and exp of pow carry their residuals in it.
struct DoubleDouble {
    double hi;
    double lo;
};

[[nodiscard]] ULPGRAD_HD inline DoubleDouble dd_add(DoubleDouble a, DoubleDouble b) noexcept {
    const TwoSumResult first = two_sum(a.hi, b.hi);
    const double low = (first.error + a.lo) + b.lo;
    const TwoSumResult out = two_sum(first.sum, low);
    return DoubleDouble{out.sum, out.error};
}

[[nodiscard]] ULPGRAD_HD inline DoubleDouble dd_mul(DoubleDouble a, DoubleDouble b) noexcept {
    // Pinned: a free a.hi * b.hi feeding two_sum fused into DFMA by ptxas on the device.
    const double hi = ULPGRAD_FMA64(a.hi, b.hi, -0.0);
    const double cross = ULPGRAD_FMA64(a.hi, b.lo, 0.0) + ULPGRAD_FMA64(a.lo, b.hi, 0.0);
    const double error = ULPGRAD_FMA64(a.hi, b.hi, -hi) + cross;
    const TwoSumResult out = two_sum(hi, error);
    return DoubleDouble{out.sum, out.error};
}

// ln(x) as hi + lo for a positive, finite, non-zero pattern: about 100 bits.
[[nodiscard]] ULPGRAD_HD inline DoubleDouble log_to_pair(std::uint64_t bits) noexcept {
    const LogReduction reduction = reduce_for_log(bits);
    const double t = reduction.mantissa - 1.0;
    const double h = 2.0 + t;
    const double d = (2.0 - h) + t;
    const double s0 = t / h;
    const double residual = ULPGRAD_FMA64(s0, h, -t);
    const double s1 = -(residual + ULPGRAD_FMA64(t, d, 0.0) / h) / h;
    const DoubleDouble s{s0, s1};
    const DoubleDouble z = dd_mul(s, s);
    DoubleDouble p{pow_coeffs::log_c14_hi, pow_coeffs::log_c14_lo};
    p = dd_mul(p, z);
    p = dd_add(p, DoubleDouble{pow_coeffs::log_c13_hi, pow_coeffs::log_c13_lo});
    p = dd_mul(p, z);
    p = dd_add(p, DoubleDouble{pow_coeffs::log_c12_hi, pow_coeffs::log_c12_lo});
    p = dd_mul(p, z);
    p = dd_add(p, DoubleDouble{pow_coeffs::log_c11_hi, pow_coeffs::log_c11_lo});
    p = dd_mul(p, z);
    p = dd_add(p, DoubleDouble{pow_coeffs::log_c10_hi, pow_coeffs::log_c10_lo});
    p = dd_mul(p, z);
    p = dd_add(p, DoubleDouble{pow_coeffs::log_c9_hi, pow_coeffs::log_c9_lo});
    p = dd_mul(p, z);
    p = dd_add(p, DoubleDouble{pow_coeffs::log_c8_hi, pow_coeffs::log_c8_lo});
    p = dd_mul(p, z);
    p = dd_add(p, DoubleDouble{pow_coeffs::log_c7_hi, pow_coeffs::log_c7_lo});
    p = dd_mul(p, z);
    p = dd_add(p, DoubleDouble{pow_coeffs::log_c6_hi, pow_coeffs::log_c6_lo});
    p = dd_mul(p, z);
    p = dd_add(p, DoubleDouble{pow_coeffs::log_c5_hi, pow_coeffs::log_c5_lo});
    p = dd_mul(p, z);
    p = dd_add(p, DoubleDouble{pow_coeffs::log_c4_hi, pow_coeffs::log_c4_lo});
    p = dd_mul(p, z);
    p = dd_add(p, DoubleDouble{pow_coeffs::log_c3_hi, pow_coeffs::log_c3_lo});
    p = dd_mul(p, z);
    p = dd_add(p, DoubleDouble{pow_coeffs::log_c2_hi, pow_coeffs::log_c2_lo});
    p = dd_mul(p, z);
    p = dd_add(p, DoubleDouble{pow_coeffs::log_c1_hi, pow_coeffs::log_c1_lo});
    p = dd_mul(p, z);
    p = dd_add(p, DoubleDouble{1.0, 0.0});
    const DoubleDouble two_s{2.0 * s0, 2.0 * s1};
    const DoubleDouble log_m = dd_mul(two_s, p);
    const double e = static_cast<double>(reduction.exponent);
    // The exponent term: e * ln2_hi is exact for |e| <= 1074, e * ln2_lo one fma.
    const DoubleDouble ln2_term{e * exp_coeffs::ln2_hi, ULPGRAD_FMA64(e, exp_coeffs::ln2_lo, 0.0)};
    return dd_add(log_m, ln2_term);
}

// e^(z_hi + z_lo) for |z_hi| between the exp thresholds, rounded by scale_by_pow2.
[[nodiscard]] ULPGRAD_HD inline double exp_from_pair(double z_hi, double z_lo) noexcept {
    const double k = round_to_nearest_even(z_hi * exp_coeffs::inv_ln2);
    const double first = ULPGRAD_FMA64(-k, exp_coeffs::ln2_hi, z_hi);            // exact
    const double tail = ULPGRAD_FMA64(-k, exp_coeffs::ln2_lo, z_lo);             // ln2_lo folded in
    const TwoSumResult reduced = two_sum(first, tail);
    const double r_hi = reduced.sum;
    const double r_lo = reduced.error;
    double p = exp_coeffs::c12;
    p = ULPGRAD_FMA64(p, r_hi, exp_coeffs::c11);
    p = ULPGRAD_FMA64(p, r_hi, exp_coeffs::c10);
    p = ULPGRAD_FMA64(p, r_hi, exp_coeffs::c9);
    p = ULPGRAD_FMA64(p, r_hi, exp_coeffs::c8);
    p = ULPGRAD_FMA64(p, r_hi, exp_coeffs::c7);
    p = ULPGRAD_FMA64(p, r_hi, exp_coeffs::c6);
    p = ULPGRAD_FMA64(p, r_hi, exp_coeffs::c5);
    p = ULPGRAD_FMA64(p, r_hi, exp_coeffs::c4);
    p = ULPGRAD_FMA64(p, r_hi, exp_coeffs::c3);
    p = ULPGRAD_FMA64(p, r_hi, exp_coeffs::c2);
    p = ULPGRAD_FMA64(p, r_hi, exp_coeffs::c1);
    p = ULPGRAD_FMA64(p, r_hi, exp_coeffs::c0);
    const double exp_r = ULPGRAD_FMA64(r_hi, p, 1.0);
    const double scaled = ULPGRAD_FMA64(exp_r, r_lo, exp_r);
    return scale_by_pow2(scaled, static_cast<int>(k));
}

// True when the finite binary64 pattern encodes an integer with magnitude at least 1.
[[nodiscard]] ULPGRAD_HD inline bool pow_is_integer64(std::uint64_t bits) noexcept {
    const std::uint64_t magnitude = bits & 0x7FFFFFFFFFFFFFFFull;
    if (magnitude < 0x3FF0000000000000ull) {
        return false;
    }
    if (magnitude >= 0x7FF0000000000000ull) {
        return false;
    }
    const int exponent = static_cast<int>(magnitude >> 52) - 1023;
    if (exponent >= 52) {
        return true;
    }
    const int shift = 52 - exponent;
    return (magnitude & ((1ull << shift) - 1ull)) == 0ull;
}

[[nodiscard]] ULPGRAD_HD inline bool pow_is_odd_integer64(std::uint64_t bits) noexcept {
    if (!pow_is_integer64(bits)) {
        return false;
    }
    const std::uint64_t magnitude = bits & 0x7FFFFFFFFFFFFFFFull;
    const int exponent = static_cast<int>(magnitude >> 52) - 1023;
    if (exponent > 52) {
        return false;
    }
    const std::uint64_t fraction = magnitude & 0x000FFFFFFFFFFFFFull;
    if (exponent == 52) {
        return (fraction & 1ull) != 0ull;
    }
    const int shift = 52 - exponent;
    return (((0x0010000000000000ull | fraction) >> shift) & 1ull) != 0ull;
}

}  // namespace detail

// x^y on the full binary64 range with the IEEE 754-2019 9.2.1 special cases.
[[nodiscard]] ULPGRAD_HD inline double pow(double x, double y) noexcept {
    const std::uint64_t x_bits = detail::double_to_bit_pattern(x);
    const std::uint64_t y_bits = detail::double_to_bit_pattern(y);
    const std::uint64_t x_magnitude = x_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t y_magnitude = y_bits & 0x7FFFFFFFFFFFFFFFull;
    if (y_magnitude == 0ull) {
        return 1.0;  // x^+-0 = 1, even for NaN x
    }
    if (x_bits == 0x3FF0000000000000ull) {
        return 1.0;  // 1^y = 1, even for NaN y
    }
    if (x_bits == 0xBFF0000000000000ull && y_magnitude == 0x7FF0000000000000ull) {
        return 1.0;  // (-1)^+-inf = 1
    }
    if (x_magnitude > 0x7FF0000000000000ull) {
        return x;  // NaN base keeps its payload
    }
    if (y_magnitude > 0x7FF0000000000000ull) {
        return y;  // NaN exponent keeps its payload
    }
    const bool x_is_negative = (x_bits & 0x8000000000000000ull) != 0ull;
    const bool y_is_negative = (y_bits & 0x8000000000000000ull) != 0ull;
    if (x_magnitude == 0x7FF0000000000000ull) {
        const bool odd =
            y_magnitude != 0x7FF0000000000000ull && detail::pow_is_odd_integer64(y_bits);
        const std::uint64_t sign = (x_is_negative && odd) ? 0x8000000000000000ull : 0ull;
        return detail::bit_pattern_to_double(y_is_negative ? sign : (sign | 0x7FF0000000000000ull));
    }
    if (y_magnitude == 0x7FF0000000000000ull) {
        const bool x_less_than_one = x_magnitude < 0x3FF0000000000000ull;
        const bool result_is_infinite = (x_less_than_one == y_is_negative);
        return detail::bit_pattern_to_double(result_is_infinite ? 0x7FF0000000000000ull : 0ull);
    }
    if (x_magnitude == 0ull) {
        const bool odd = detail::pow_is_odd_integer64(y_bits);
        const std::uint64_t sign = (x_is_negative && odd) ? 0x8000000000000000ull : 0ull;
        return detail::bit_pattern_to_double(y_is_negative ? (sign | 0x7FF0000000000000ull) : sign);
    }
    if (x_is_negative && !detail::pow_is_integer64(y_bits)) {
        return detail::bit_pattern_to_double(0x7FF8000000000000ull);
    }
    const bool negative_result = x_is_negative && detail::pow_is_odd_integer64(y_bits);
    const detail::DoubleDouble log_abs_x = detail::log_to_pair(x_magnitude);
    const double z_hi = y * log_abs_x.hi;
    const double scaled_z = z_hi * detail::exp_coeffs::inv_ln2;
    std::uint64_t result_bits = 0ull;
    if (scaled_z >= detail::pow_coeffs::k_overflow_limit) {
        result_bits = 0x7FF0000000000000ull;
    } else if (scaled_z <= detail::pow_coeffs::k_underflow_limit) {
        result_bits = 0ull;
    } else {
        const double z_error = ULPGRAD_FMA64(y, log_abs_x.hi, -z_hi);
        const double z_lo = z_error + ULPGRAD_FMA64(y, log_abs_x.lo, 0.0);
        result_bits = detail::double_to_bit_pattern(detail::exp_from_pair(z_hi, z_lo));
    }
    if (negative_result) {
        result_bits |= 0x8000000000000000ull;
    }
    return detail::bit_pattern_to_double(result_bits);
}

}  // namespace fp64
}  // namespace ulpgrad
