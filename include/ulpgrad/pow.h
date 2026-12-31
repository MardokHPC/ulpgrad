// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/detail/bits.h>
#include <ulpgrad/detail/pow32_coefficients.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace ulpgrad {

namespace detail {

[[nodiscard]] ULPGRAD_HD inline double pow_double_from_bits(std::uint64_t bits) noexcept {
#ifdef __CUDA_ARCH__
    return __longlong_as_double(static_cast<long long>(bits));
#elif defined(__HIP_DEVICE_COMPILE__) || defined(__SYCL_DEVICE_ONLY__)
    return __builtin_bit_cast(double, bits);
#else
    double value = 0.0;
    std::memcpy(&value, &bits, sizeof value);
    return value;
#endif
}

[[nodiscard]] ULPGRAD_HD inline std::uint64_t pow_double_to_bits(double value) noexcept {
#ifdef __CUDA_ARCH__
    return static_cast<std::uint64_t>(__double_as_longlong(value));
#elif defined(__HIP_DEVICE_COMPILE__) || defined(__SYCL_DEVICE_ONLY__)
    return __builtin_bit_cast(std::uint64_t, value);
#else
    std::uint64_t bits = 0u;
    std::memcpy(&bits, &value, sizeof bits);
    return bits;
#endif
}

[[nodiscard]] ULPGRAD_HD inline double pow_round_to_integer(double x) noexcept {
#ifdef __CUDA_ARCH__
    return rint(x);
#elif defined(__HIP_DEVICE_COMPILE__) || defined(__SYCL_DEVICE_ONLY__)
    return __builtin_rint(x);
#else
    return std::rint(x);
#endif
}

// Positive finite float32 pattern (subnormal included) to the exact double, on the bits.
[[nodiscard]] ULPGRAD_HD inline double pow_magnitude_to_double(std::uint32_t magnitude) noexcept {
    const std::uint32_t field = magnitude >> 23;
    std::uint32_t fraction = magnitude & 0x007FFFFFu;
    int exponent = 0;
    if (field == 0u) {
        const int width = significant_bits(magnitude);
        fraction = (magnitude << (24 - width)) & 0x007FFFFFu;
        exponent = width - 150;
    } else {
        exponent = static_cast<int>(field) - 127;
    }
    const std::uint64_t bits =
        (static_cast<std::uint64_t>(exponent + 1023) << 52) |
        (static_cast<std::uint64_t>(fraction) << 29);
    return pow_double_from_bits(bits);
}

// True when the finite float32 pattern encodes an integer (zero included, except |y| < 1).
[[nodiscard]] ULPGRAD_HD inline bool pow_is_integer_bits(std::uint32_t bits) noexcept {
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    if (magnitude < 0x3F800000u) {
        return false;
    }
    if (magnitude >= 0x7F800000u) {
        return false;
    }
    const int exponent = static_cast<int>(magnitude >> 23) - 127;
    if (exponent >= 23) {
        return true;
    }
    const int shift = 23 - exponent;
    const std::uint32_t mask = (1u << shift) - 1u;
    return ((magnitude & 0x007FFFFFu) & mask) == 0u;
}

[[nodiscard]] ULPGRAD_HD inline bool pow_is_odd_integer_bits(std::uint32_t bits) noexcept {
    if (!pow_is_integer_bits(bits)) {
        return false;
    }
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    const int exponent = static_cast<int>(magnitude >> 23) - 127;
    if (exponent >= 24) {
        return false;
    }
    const std::uint32_t fraction = magnitude & 0x007FFFFFu;
    if (exponent == 23) {
        return (fraction & 1u) != 0u;
    }
    const int shift = 23 - exponent;
    return (((0x00800000u | fraction) >> shift) & 1u) != 0u;
}

// Round a positive finite normal double to float32 (RNE) on the bits, subnormal grid included.
[[nodiscard]] ULPGRAD_HD inline std::uint32_t pow_round_to_float_bits(double value) noexcept {
    const std::uint64_t bits = pow_double_to_bits(value);
    const int exponent = static_cast<int>((bits >> 52) & 0x7FFu) - 1023;
    const std::uint64_t significand = (1ull << 52) | (bits & 0x000FFFFFFFFFFFFFull);
    if (exponent > 127) {
        return 0x7F800000u;
    }
    if (exponent >= -126) {
        const std::uint64_t quotient = significand >> 29;
        const std::uint64_t remainder = significand & ((1ull << 29) - 1ull);
        const std::uint64_t half = 1ull << 28;
        std::uint64_t rounded = quotient;
        if (remainder > half || (remainder == half && (rounded & 1ull) != 0ull)) {
            ++rounded;
        }
        int adjusted = exponent;
        if (rounded == (1ull << 24)) {
            rounded >>= 1;
            ++adjusted;
        }
        if (adjusted > 127) {
            return 0x7F800000u;
        }
        return (static_cast<std::uint32_t>(adjusted + 127) << 23) |
               static_cast<std::uint32_t>(rounded & 0x7FFFFFull);
    }
    if (exponent < -150) {
        return 0u;
    }
    const int shift = -97 - exponent;
    std::uint64_t rounded = significand >> shift;
    const std::uint64_t remainder = significand & ((1ull << shift) - 1ull);
    const std::uint64_t half = 1ull << (shift - 1);
    if (remainder > half || (remainder == half && (rounded & 1ull) != 0ull)) {
        ++rounded;
    }
    return static_cast<std::uint32_t>(rounded);
}

// Float32 double-float (hi + lo) core of pow: no binary64 arithmetic on device.
struct PowPair {
    float hi;
    float lo;
};

// Unnormalized hi+lo pairs: |lo| may exceed half an ulp of hi, value stays ~45 bits.
[[nodiscard]] ULPGRAD_HD ULPGRAD_FORCE_INLINE PowPair pow32_fast_add(float a, float b) noexcept {
    const float s = a + b;
    PowPair pair;
    pair.hi = s;
    pair.lo = b - (s - a);
    return pair;
}

// a + b with |a.hi| >= |b.hi| (ordering guaranteed by the callers), not renormalized.
[[nodiscard]] ULPGRAD_HD ULPGRAD_FORCE_INLINE PowPair pow32_add_dom(PowPair a, PowPair b) noexcept {
    const float s = a.hi + b.hi;
    const float err = b.hi - (s - a.hi);
    PowPair pair;
    pair.hi = s;
    pair.lo = (err + a.lo) + b.lo;
    return pair;
}

// Exact a + b for any finite operands, via a branchless magnitude swap, normalized.
[[nodiscard]] ULPGRAD_HD ULPGRAD_FORCE_INLINE PowPair pow32_two_sum_any(float a, float b) noexcept {
    const bool a_big = (float_to_bit_pattern(a) & 0x7FFFFFFFu) >=
                       (float_to_bit_pattern(b) & 0x7FFFFFFFu);
    const float big = a_big ? a : b;
    const float small = a_big ? b : a;
    const float s = big + small;
    PowPair pair;
    pair.hi = s;
    pair.lo = small - (s - big);
    return pair;
}

[[nodiscard]] ULPGRAD_HD ULPGRAD_FORCE_INLINE PowPair pow32_mul(PowPair a, PowPair b) noexcept {
    const float p = ULPGRAD_FMA(a.hi, b.hi, 0.0f);
    const float e1 = ULPGRAD_FMA(a.hi, b.hi, -p);
    const float c0 = ULPGRAD_FMA(a.lo, b.hi, 0.0f);
    const float cross = ULPGRAD_FMA(a.hi, b.lo, c0);
    PowPair pair;
    pair.hi = p;
    pair.lo = e1 + cross;
    return pair;
}

[[nodiscard]] ULPGRAD_HD ULPGRAD_FORCE_INLINE PowPair pow32_square(PowPair a) noexcept {
    const float p = ULPGRAD_FMA(a.hi, a.hi, 0.0f);
    const float e1 = ULPGRAD_FMA(a.hi, a.hi, -p);
    const float twice_lo = a.lo + a.lo;
    PowPair pair;
    pair.hi = p;
    pair.lo = ULPGRAD_FMA(a.hi, twice_lo, e1);
    return pair;
}

[[nodiscard]] ULPGRAD_HD ULPGRAD_FORCE_INLINE PowPair pow32_twice(PowPair a) noexcept {
    PowPair pair;
    pair.hi = a.hi + a.hi;
    pair.lo = a.lo + a.lo;
    return pair;
}

[[nodiscard]] ULPGRAD_HD ULPGRAD_FORCE_INLINE PowPair pow32_half(PowPair a) noexcept {
    PowPair pair;
    pair.hi = ULPGRAD_FMA(0.5f, a.hi, 0.0f);
    pair.lo = ULPGRAD_FMA(0.5f, a.lo, 0.0f);
    return pair;
}

// ln(x) in hi+lo float32 for a positive finite float32 pattern.
[[nodiscard]] ULPGRAD_HD ULPGRAD_FORCE_INLINE PowPair pow32_log_pair(float x) noexcept {
    const std::uint32_t bits = float_to_bit_pattern(x);
    std::uint32_t fraction = bits & 0x007FFFFFu;
    int exponent = 0;
    if (bits < 0x00800000u) {
        const int width = significant_bits(bits);
        fraction = (bits << (24 - width)) & 0x007FFFFFu;
        exponent = width - 150;
    } else {
        exponent = static_cast<int>(bits >> 23) - 127;
    }
    const std::uint32_t high = fraction > 0x3504F3u ? 1u : 0u;
    const float m = bit_pattern_to_float(((127u - high) << 23) | fraction);
    const int exp_int = exponent + static_cast<int>(high);
    const float e = static_cast<float>(exp_int);
    const float t = m - 1.0f;  // exact
    const PowPair h = pow32_fast_add(2.0f, t);  // |2| > |t|, exact
    const float inv = 1.0f / h.hi;
    const float q1 = ULPGRAD_FMA(t, inv, 0.0f);
    const float r1 = ULPGRAD_FMA(-q1, h.hi, t);
    const float r2 = ULPGRAD_FMA(-q1, h.lo, r1);
    const float q2 = ULPGRAD_FMA(r2, inv, 0.0f);
    const PowPair s{q1, q2};
    const PowPair z = pow32_square(s);
    // Q(z) = 1/3 + z/5 + z^2 (1/7 + z/9 + z^2/11 + z^3/13); z^2 term in float.
    const float zf = z.hi;
    const float z2f = ULPGRAD_FMA(zf, zf, 0.0f);
    const float rp01 = ULPGRAD_FMA(pow32_coeffs::log_c4, zf, pow32_coeffs::log_c3);
    const float rp23 = ULPGRAD_FMA(pow32_coeffs::log_c6, zf, pow32_coeffs::log_c5);
    const float rz = ULPGRAD_FMA(rp23, z2f, rp01);
    const float z2rz = ULPGRAD_FMA(z2f, rz, 0.0f);
    const PowPair qa = pow32_add_dom(PowPair{pow32_coeffs::log_c1_hi, pow32_coeffs::log_c1_lo},
                                     pow32_mul(z, PowPair{pow32_coeffs::log_c2_hi, pow32_coeffs::log_c2_lo}));
    const PowPair q = pow32_add_dom(qa, PowPair{z2rz, 0.0f});
    const PowPair s2 = pow32_twice(s);
    const PowPair log_m = pow32_add_dom(s2, pow32_mul(pow32_mul(s2, z), q));
    if (exp_int == 0) {
        return log_m;
    }
    const float el_hi = ULPGRAD_FMA(e, pow32_coeffs::ln2_hi, 0.0f);
    float el_lo = ULPGRAD_FMA(e, pow32_coeffs::ln2_hi, -el_hi);
    el_lo = ULPGRAD_FMA(e, pow32_coeffs::ln2_lo, el_lo);
    return pow32_add_dom(PowPair{el_hi, el_lo}, log_m);
}

// exp(z) in hi+lo float32 for |z| <= ~120; k_out is the power of two.
[[nodiscard]] ULPGRAD_HD ULPGRAD_FORCE_INLINE PowPair pow32_exp_pair(PowPair z, int* k_out) noexcept {
    const float kf = round_to_nearest_even(z.hi * pow32_coeffs::inv_ln2);
    const int k = static_cast<int>(kf);
    *k_out = k;
    const float kl_hi = ULPGRAD_FMA(kf, pow32_coeffs::ln2_hi, 0.0f);
    float kl_lo = ULPGRAD_FMA(kf, pow32_coeffs::ln2_hi, -kl_hi);
    kl_lo = ULPGRAD_FMA(kf, pow32_coeffs::ln2_lo, kl_lo);
    const float neg_kl_hi = -kl_hi;
    const bool z_big = (float_to_bit_pattern(z.hi) & 0x7FFFFFFFu) >=
                       (float_to_bit_pattern(neg_kl_hi) & 0x7FFFFFFFu);
    const float big = z_big ? z.hi : neg_kl_hi;
    const float small = z_big ? neg_kl_hi : z.hi;
    const float s = big + small;
    const float err = small - (s - big);
    const PowPair r = pow32_two_sum_any(s, (err + z.lo) - kl_lo);
    if ((float_to_bit_pattern(r.hi) & 0x7FFFFFFFu) < 0x32800000u) {  // |r| < 2^-26
        return pow32_add_dom(PowPair{1.0f, 0.0f}, r);
    }
    const PowPair r2 = pow32_square(r);
    const float rh = r.hi;
    const float rh2 = r2.hi;
    const float rh4 = ULPGRAD_FMA(rh2, rh2, 0.0f);
    const float r3f = ULPGRAD_FMA(rh2, rh, 0.0f);
    const float p01 = ULPGRAD_FMA(pow32_coeffs::exp_t1_hi, rh, pow32_coeffs::exp_t0_hi);
    const float p23 = ULPGRAD_FMA(pow32_coeffs::exp_t3, rh, pow32_coeffs::exp_t2);
    const float p45 = ULPGRAD_FMA(pow32_coeffs::exp_t5, rh, pow32_coeffs::exp_t4);
    const float p67 = ULPGRAD_FMA(pow32_coeffs::exp_t7, rh, pow32_coeffs::exp_t6);
    const float q03 = ULPGRAD_FMA(p23, rh2, p01);
    const float q47 = ULPGRAD_FMA(p67, rh2, p45);
    const float tt = ULPGRAD_FMA(q47, rh4, q03);
    const float tc = ULPGRAD_FMA(rh, pow32_coeffs::exp_t1_lo, pow32_coeffs::exp_t0_lo);
    const float tail_hi = ULPGRAD_FMA(r3f, tt, 0.0f);
    float tail_lo = ULPGRAD_FMA(r3f, tt, -tail_hi);
    tail_lo = ULPGRAD_FMA(r3f, tc, tail_lo);
    const PowPair small_sum = pow32_add_dom(pow32_half(r2), PowPair{tail_hi, tail_lo});
    const PowPair y0 = pow32_add_dom(PowPair{1.0f, 0.0f}, r);
    return pow32_add_dom(y0, small_sum);
}

}  // namespace detail

// x^y on the full float32 range with the IEEE 754-2019 9.2.1 special cases.
[[nodiscard]] ULPGRAD_HD inline float pow(float x, float y) noexcept {
    const std::uint32_t x_bits = detail::float_to_bit_pattern(x);
    const std::uint32_t y_bits = detail::float_to_bit_pattern(y);
    const std::uint32_t x_magnitude = x_bits & 0x7FFFFFFFu;
    const std::uint32_t y_magnitude = y_bits & 0x7FFFFFFFu;
    bool negative_result = false;
    const bool positive_fast = (x_bits - 1u) < 0x7F7FFFFFu && x_bits != 0x3F800000u &&
                               (y_magnitude - 1u) < 0x7F7FFFFFu;
    if (!positive_fast) {
        if (y_magnitude == 0u) {
            return 1.0f;
        }
        if (x_bits == 0x3F800000u) {
            return 1.0f;
        }
        if (x_bits == 0xBF800000u && y_magnitude == 0x7F800000u) {
            return 1.0f;
        }
        if (x_magnitude > 0x7F800000u) {
            return x;
        }
        if (y_magnitude > 0x7F800000u) {
            return y;
        }
        const bool x_is_negative = (x_bits & 0x80000000u) != 0u;
        const bool y_is_negative = (y_bits & 0x80000000u) != 0u;
        if (x_magnitude == 0x7F800000u) {
            const bool odd = y_magnitude != 0x7F800000u && detail::pow_is_odd_integer_bits(y_bits);
            const std::uint32_t sign = (x_is_negative && odd) ? 0x80000000u : 0u;
            return detail::bit_pattern_to_float(y_is_negative ? sign : (sign | 0x7F800000u));
        }
        if (y_magnitude == 0x7F800000u) {
            const bool x_less_than_one = x_magnitude < 0x3F800000u;
            const bool result_is_infinite = (x_less_than_one == y_is_negative);
            return detail::bit_pattern_to_float(result_is_infinite ? 0x7F800000u : 0u);
        }
        if (x_magnitude == 0u) {
            const bool odd = detail::pow_is_odd_integer_bits(y_bits);
            const std::uint32_t sign = (x_is_negative && odd) ? 0x80000000u : 0u;
            return detail::bit_pattern_to_float(y_is_negative ? (sign | 0x7F800000u) : sign);
        }
        if (x_is_negative && !detail::pow_is_integer_bits(y_bits)) {
            return detail::bit_pattern_to_float(0x7FC00000u);
        }
        negative_result = x_is_negative && detail::pow_is_odd_integer_bits(y_bits);
    }
    const std::uint32_t result_sign = negative_result ? 0x80000000u : 0u;
    if (x_magnitude == 0x3F800000u) {  // |x| == 1, y integer checked above
        return detail::bit_pattern_to_float(0x3F800000u | result_sign);
    }
    const detail::PowPair log_abs_x = detail::pow32_log_pair(detail::bit_pattern_to_float(x_magnitude));
    const float y_value = detail::bit_pattern_to_float(y_bits);
    const float p_hi = ULPGRAD_FMA(y_value, log_abs_x.hi, 0.0f);
    const std::uint32_t p_magnitude = detail::float_to_bit_pattern(p_hi) & 0x7FFFFFFFu;
    std::uint32_t magnitude_bits = 0u;
    if (p_magnitude < 0x32800000u) {  // |z| < 2^-26: result rounds to 1
        magnitude_bits = 0x3F800000u;
    } else if (p_magnitude > 0x42F00000u) {  // |z| > 120: overflow or underflow
        magnitude_bits = (detail::float_to_bit_pattern(p_hi) & 0x80000000u) != 0u ? 0u : 0x7F800000u;
    } else {
        float p_lo = ULPGRAD_FMA(y_value, log_abs_x.hi, -p_hi);
        p_lo = ULPGRAD_FMA(y_value, log_abs_x.lo, p_lo);
        const detail::PowPair z{p_hi, p_lo};
        int k = 0;
        const detail::PowPair e = detail::pow32_exp_pair(z, &k);
        const float y_scaled = e.hi + e.lo;
        magnitude_bits = detail::float_to_bit_pattern(detail::scale_by_pow2(y_scaled, k));
    }
    magnitude_bits |= result_sign;
    return detail::bit_pattern_to_float(magnitude_bits);
}

}  // namespace ulpgrad
