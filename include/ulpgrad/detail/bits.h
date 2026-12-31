// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>

#include <cstdint>
#include <cstring>

namespace ulpgrad {
namespace detail {

// Reinterpret a bit pattern as the float it encodes.
[[nodiscard]] ULPGRAD_HD inline float bit_pattern_to_float(std::uint32_t bits) noexcept {
#ifdef __CUDA_ARCH__
    return __uint_as_float(bits);
#elif defined(__HIP_DEVICE_COMPILE__) || defined(__SYCL_DEVICE_ONLY__)
    return __builtin_bit_cast(float, bits);
#else
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof value);
    return value;
#endif
}

// Reinterpret a float as its bit pattern.
[[nodiscard]] ULPGRAD_HD inline std::uint32_t float_to_bit_pattern(float value) noexcept {
#ifdef __CUDA_ARCH__
    return __float_as_uint(value);
#elif defined(__HIP_DEVICE_COMPILE__) || defined(__SYCL_DEVICE_ONLY__)
    return __builtin_bit_cast(std::uint32_t, value);
#else
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &value, sizeof bits);
    return bits;
#endif
}

// Nearest integer, ties to even: rintf on the device, std::rint on the host.
[[nodiscard]] ULPGRAD_HD inline float round_to_nearest_even(float x) noexcept {
#ifdef __CUDA_ARCH__
    return rintf(x);
#elif defined(__HIP_DEVICE_COMPILE__) || defined(__SYCL_DEVICE_ONLY__)
    return __builtin_rintf(x);
#else
    return std::rint(x);
#endif
}

// Square root: sqrtf on the device, std::sqrt on the host. Both are correctly
// rounded under IEEE-754 and under nvcc's default -prec-sqrt=true, which is the
// contract the inverse-trig reduction relies on.
[[nodiscard]] ULPGRAD_HD inline float square_root(float x) noexcept {
#ifdef __CUDA_ARCH__
    return sqrtf(x);
#elif defined(__HIP_DEVICE_COMPILE__) || defined(__SYCL_DEVICE_ONLY__)
    return __builtin_sqrtf(x);
#else
    return std::sqrt(x);
#endif
}

// A sign flip that no -ftz=true can flush: the bit pattern does not go through
// an fp32 negation, which the hardware applies with the flush on.
[[nodiscard]] ULPGRAD_HD inline float negate(float x) noexcept {
#ifdef __CUDA_ARCH__
    // ptx: nvcc turns this xor into neg.ftz.f32 for sm_100 and sm_120, and it flushes
    std::uint32_t bits = float_to_bit_pattern(x);
    asm("xor.b32 %0, %0, 0x80000000;" : "+r"(bits));
    return bit_pattern_to_float(bits);
#else
    return bit_pattern_to_float(float_to_bit_pattern(x) ^ 0x80000000u);
#endif
}

// Position of the leading one in a non-zero magnitude field, in [1, 23].
[[nodiscard]] ULPGRAD_HD constexpr int significant_bits(std::uint32_t magnitude) noexcept {
    int bits = 1;
    std::uint32_t field = magnitude;
    if (field >= 0x001000u) {  // 2^12
        field >>= 12;
        bits += 12;
    }
    if (field >= 0x000040u) {  // 2^6
        field >>= 6;
        bits += 6;
    }
    if (field >= 0x000008u) {  // 2^3
        field >>= 3;
        bits += 3;
    }
    if (field >= 0x000004u) {  // 2^2
        field >>= 2;
        bits += 2;
    }
    if (field >= 0x000002u) {  // 2^1
        field >>= 1;
        bits += 1;
    }
    return bits;
}

// Position of a float32 pattern on the total order of float32 values.
[[nodiscard]] ULPGRAD_HD constexpr std::int64_t monotone_key(std::uint32_t bits) noexcept {
    return (bits & 0x80000000u) != 0u
               ? -static_cast<std::int64_t>(bits & 0x7FFFFFFFu)
               : static_cast<std::int64_t>(bits);
}

// Number of representable float32 values strictly between a and b.
[[nodiscard]] ULPGRAD_HD inline unsigned ulp_distance(float a, float b) noexcept {
    const std::int64_t difference =
        monotone_key(float_to_bit_pattern(a)) - monotone_key(float_to_bit_pattern(b));
    return static_cast<unsigned>(difference < 0 ? -difference : difference);
}

// y * 2^k, applied to the exponent field, rounding once on the subnormal grid.
[[nodiscard]] ULPGRAD_HD inline float scale_by_pow2(float y, int k) noexcept {
    const std::uint32_t iy = float_to_bit_pattern(y);
    const int e = static_cast<int>(iy >> 23) + k - 127;
    if (static_cast<unsigned>(e + 126) < 254u) {
        return bit_pattern_to_float(iy + (static_cast<std::uint32_t>(k) << 23));
    }
    if (e > 127) {
        return bit_pattern_to_float(0x7F800000u);  // overflow: +inf
    }
    const int shift = -126 - e;  // 1 .. 25
    if (shift > 24) {
        return 0.0f;  // at most half the smallest subnormal
    }
    std::uint32_t m = (iy & 0x007FFFFFu) | 0x00800000u;  // explicit leading bit
    const std::uint32_t remainder = m & ((1u << shift) - 1u);
    const std::uint32_t half = 1u << (shift - 1);
    m >>= shift;
    if (remainder > half || (remainder == half && (m & 1u) != 0u)) {
        ++m;
    }
    return bit_pattern_to_float(m);
}

// v * 2^shift, exact and bit-level, with shift in [0, 23] chosen so the result is
// normal. A normal or zero v comes back unchanged with shift 0. This is the hoist
// half of the FTZ recipe: the arithmetic runs where -ftz=true cannot flush it.
[[nodiscard]] ULPGRAD_HD inline float hoist_to_normal(float v, int* shift) noexcept {
    const std::uint32_t bits = float_to_bit_pattern(v);
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    if (magnitude - 1u >= 0x007FFFFFu) {  // zero, normal, inf, NaN
        *shift = 0;
        return v;
    }
    const int width = significant_bits(magnitude);  // 1 .. 23, magnitude != 0 here
    *shift = 24 - width;
    const std::uint32_t field = (magnitude << *shift) & 0x007FFFFFu;
    return bit_pattern_to_float((bits & 0x80000000u) | 0x00800000u | field);
}

// a * b * 2^k with the significand product formed in [1, 4): no fp32 operation
// takes or produces a subnormal, and scale_by_pow2 applies the power of two on
// the bit pattern. A zero operand returns the signed zero of the product. The
// zero test is on the bits: a compare with a subnormal operand is flushed too.
[[nodiscard]] ULPGRAD_HD inline float multiply_scaled(float a, float b, int k) noexcept {
    const std::uint32_t ab = float_to_bit_pattern(a);
    const std::uint32_t bb = float_to_bit_pattern(b);
    const std::uint32_t af = (ab >> 23) & 0xFFu;
    const std::uint32_t bf = (bb >> 23) & 0xFFu;
    if (af - 1u <= 253u && bf - 1u <= 253u) {  // normal operands
        const int exponent = static_cast<int>(af) + static_cast<int>(bf) - 254;
        const int shifted = exponent + k;
        if (static_cast<unsigned>(exponent + 126) < 253u &&
            static_cast<unsigned>(shifted + 126) < 253u) {  // normal product and result
            const float product = a * b;
            return bit_pattern_to_float(float_to_bit_pattern(product) +
                                        (static_cast<std::uint32_t>(k) << 23));
        }
    }
    if ((ab & 0x7FFFFFFFu) == 0u || (bb & 0x7FFFFFFFu) == 0u) {
        return a * b;  // +-0
    }
    int shift_a = 0;
    int shift_b = 0;
    const float an = hoist_to_normal(a, &shift_a);
    const float bn = hoist_to_normal(b, &shift_b);
    const std::uint32_t ia = float_to_bit_pattern(an);
    const std::uint32_t ib = float_to_bit_pattern(bn);
    const float ma = bit_pattern_to_float((ia & 0x007FFFFFu) | 0x3F800000u);  // [1, 2)
    const float mb = bit_pattern_to_float((ib & 0x007FFFFFu) | 0x3F800000u);  // [1, 2)
    const int ea = static_cast<int>((ia >> 23) & 0xFFu) - 127;
    const int eb = static_cast<int>((ib >> 23) & 0xFFu) - 127;
    const float product = ma * mb;  // [1, 4)
    const float scaled = scale_by_pow2(product, ea + eb - shift_a - shift_b + k);
    const std::uint32_t sign = (ia ^ ib) & 0x80000000u;
    return bit_pattern_to_float(float_to_bit_pattern(scaled) | sign);  // +inf keeps the sign too
}

// a / b * 2^k with the quotient formed in (0.5, 2): b must be normal and
// positive, a may be zero or subnormal, and the power of two is applied on the
// bit pattern, so the subnormal grid is rounded once. The zero test is on the
// bits: a compare with a subnormal operand is flushed too.
[[nodiscard]] ULPGRAD_HD inline float divide_scaled(float a, float b, int k) noexcept {
    const std::uint32_t ab = float_to_bit_pattern(a);
    const std::uint32_t bb = float_to_bit_pattern(b);
    const std::uint32_t af = (ab >> 23) & 0xFFu;
    const std::uint32_t bf = (bb >> 23) & 0xFFu;
    if (af - 1u <= 253u && bf - 1u <= 253u) {  // normal operands
        const int exponent = static_cast<int>(af) - static_cast<int>(bf);
        const int shifted = exponent + k;
        if (static_cast<unsigned>(exponent + 125) < 253u &&
            static_cast<unsigned>(shifted + 125) < 253u) {  // normal quotient and result
            const float quotient = a / b;
            return bit_pattern_to_float(float_to_bit_pattern(quotient) +
                                        (static_cast<std::uint32_t>(k) << 23));
        }
    }
    if ((ab & 0x7FFFFFFFu) == 0u) {
        return a / b;  // +-0
    }
    int shift = 0;
    const float an = hoist_to_normal(a, &shift);
    const std::uint32_t ia = float_to_bit_pattern(an);
    const std::uint32_t ib = bb;
    const float ma = bit_pattern_to_float((ia & 0x007FFFFFu) | 0x3F800000u);
    const float mb = bit_pattern_to_float((ib & 0x007FFFFFu) | 0x3F800000u);
    const int ea = static_cast<int>((ia >> 23) & 0xFFu) - 127;
    const int eb = static_cast<int>((ib >> 23) & 0xFFu) - 127;
    const float quotient = ma / mb;  // (0.5, 2)
    const float scaled = scale_by_pow2(quotient, ea - eb - shift + k);
    const std::uint32_t sign = (ia ^ ib) & 0x80000000u;
    return bit_pattern_to_float(float_to_bit_pattern(scaled) | sign);
}

// a / b with normal operands, quotient and intermediates (moderate exponent band).
[[nodiscard]] ULPGRAD_HD inline float quotient_normal(float a, float b) noexcept {
#ifdef __CUDA_ARCH__
    float r = 0.0f;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(b));
    const float e = ULPGRAD_FMA(-b, r, 1.0f);
    const float r1 = ULPGRAD_FMA(r, e, r);
    const float q = ULPGRAD_FMA(a, r1, 0.0f);
    const float rem = ULPGRAD_FMA(-b, q, a);
    return ULPGRAD_FMA(r1, rem, q);
#else
    return a / b;
#endif
}

// a / b for finite non-negative a <= b, through the FTZ recipe: both magnitudes
// are hoisted on the bits, the significands are divided where no operand is
// subnormal, and the quotient is scaled back with one rounding on the subnormal
// grid. The ratio can be subnormal when a is far below b, and -ftz=true would
// otherwise return a zero for it.
[[nodiscard]] ULPGRAD_HD inline float ratio_in_unit(float a, float b) noexcept {
    const std::uint32_t ab = float_to_bit_pattern(a);
    const std::uint32_t bb = float_to_bit_pattern(b);
    if ((ab - 0x00800000u) < 0x7F000000u && (bb - 0x00800000u) < 0x7F000000u) {
        if ((ab - 0x30000000u) < 0x1F000000u && (bb - 0x30000000u) < 0x1F000000u) {
            // moderate operands keep hoist, scale and quotient normal
            return quotient_normal(a, b);
        }
        return divide_scaled(a, b, 0);  // both normal: hoist is the identity
    }
    int shift_a = 0;
    int shift_b = 0;
    const float an = hoist_to_normal(a, &shift_a);
    const float bn = hoist_to_normal(b, &shift_b);
    return divide_scaled(an, bn, shift_b - shift_a);
}

// Unpack a non-zero finite magnitude to M * 2^(e - 23), M in [2^23, 2^24).
ULPGRAD_HD inline void add_unpack_bits(std::uint32_t magnitude, std::uint32_t* m,
                                       int* e) noexcept {
    const std::uint32_t field = magnitude >> 23;
    if (field != 0u) {
        *m = 0x00800000u | (magnitude & 0x007FFFFFu);
        *e = static_cast<int>(field) - 127;
        return;
    }
    const int width = significant_bits(magnitude);
    *m = magnitude << (24 - width);
    *e = width - 150;
}

// Position of the highest set bit of a non-zero 64-bit value.
[[nodiscard]] ULPGRAD_HD inline int highest_bit64(std::uint64_t value) noexcept {
    int position = 63;
    while (((value >> position) & 1u) == 0u) {
        --position;
    }
    return position;
}

// Exact IEEE-754 round-to-nearest add on the bit patterns, no fp32 operation at all.
[[nodiscard]] ULPGRAD_HD inline float add_ieee(float a, float b) noexcept {
    const std::uint32_t ab = float_to_bit_pattern(a);
    const std::uint32_t bb = float_to_bit_pattern(b);
    const std::uint32_t am = ab & 0x7FFFFFFFu;
    const std::uint32_t bm = bb & 0x7FFFFFFFu;
    if (am > 0x7F800000u) {
        return a;  // NaN keeps its payload, first argument first
    }
    if (bm > 0x7F800000u) {
        return b;
    }
    if (am == 0x7F800000u || bm == 0x7F800000u) {
        if (am == 0x7F800000u && bm == 0x7F800000u && ((ab ^ bb) & 0x80000000u) != 0u) {
            return bit_pattern_to_float(0x7FC00000u);
        }
        return am == 0x7F800000u ? a : b;
    }
    if (am == 0u && bm == 0u) {
        return bit_pattern_to_float((ab & bb) & 0x80000000u);  // -0 only when both are -0
    }
    if (am == 0u) {
        return b;
    }
    if (bm == 0u) {
        return a;
    }
    std::uint32_t ma = 0u;
    std::uint32_t mb = 0u;
    int ea = 0;
    int eb = 0;
    add_unpack_bits(am, &ma, &ea);
    add_unpack_bits(bm, &mb, &eb);
    bool neg_a = (ab & 0x80000000u) != 0u;
    bool neg_b = (bb & 0x80000000u) != 0u;
    if (ea < eb || (ea == eb && ma < mb)) {  // make a the larger magnitude
        const std::uint32_t tm = ma;
        ma = mb;
        mb = tm;
        const int te = ea;
        ea = eb;
        eb = te;
        const bool tn = neg_a;
        neg_a = neg_b;
        neg_b = tn;
    }
    const bool same_sign = (neg_a == neg_b);
    if (!same_sign && ea == eb && ma == mb) {
        return bit_pattern_to_float(0u);  // exact cancellation is +0 in round-to-nearest-even
    }
    const int delta = ea - eb;  // >= 0
    constexpr int kGuardShift = 26;
    const std::uint64_t big_scaled = static_cast<std::uint64_t>(ma) << kGuardShift;
    std::uint64_t small_scaled = 0u;
    bool sticky = false;
    if (delta <= kGuardShift) {
        small_scaled = static_cast<std::uint64_t>(mb) << (kGuardShift - delta);
    } else if (delta <= kGuardShift + 24) {
        const int shift = delta - kGuardShift;
        small_scaled = static_cast<std::uint64_t>(mb) >> shift;
        sticky = (mb & ((1u << shift) - 1u)) != 0u;
    } else {
        sticky = true;
    }
    std::uint64_t mag = 0u;
    if (same_sign) {
        mag = big_scaled + small_scaled;
    } else if (sticky) {
        mag = big_scaled - small_scaled - 1u;  // true value lies strictly above mag
    } else {
        mag = big_scaled - small_scaled;
    }
    if (mag == 0u) {
        return bit_pattern_to_float(0u);
    }
    const std::uint32_t sign_bits = neg_a ? 0x80000000u : 0u;
    const int base = ea - 23 - kGuardShift;  // value = (mag + tiny) * 2^base
    const int highest = highest_bit64(mag);
    const int top = base + highest;
    if (top >= -126) {
        std::uint32_t significand = 0u;
        int exponent = top;
        bool round_up = false;
        if (highest >= 23) {
            significand = static_cast<std::uint32_t>(mag >> (highest - 23));
            const int guard_pos = highest - 24;
            bool guard = false;
            bool below = sticky;
            if (guard_pos >= 0) {
                guard = ((mag >> guard_pos) & 1u) != 0u;
                if (guard_pos > 0) {
                    below = below || (mag & ((1ull << guard_pos) - 1ull)) != 0ull;
                }
            }
            round_up = guard && (below || (significand & 1u) != 0u);
        } else {
            significand = static_cast<std::uint32_t>(mag << (23 - highest));
        }
        if (round_up) {
            ++significand;
            if (significand == 0x01000000u) {
                significand >>= 1;
                ++exponent;
            }
        }
        if (exponent > 127) {
            return bit_pattern_to_float(sign_bits | 0x7F800000u);
        }
        return bit_pattern_to_float(sign_bits | (static_cast<std::uint32_t>(exponent + 127) << 23) |
                                   (significand & 0x007FFFFFu));
    }
    const int shift = -149 - base;
    if (shift <= 0) {
        return bit_pattern_to_float(sign_bits | static_cast<std::uint32_t>(mag << (-shift)));
    }
    std::uint64_t rounded = 0u;
    bool guard = false;
    bool below = sticky;
    if (shift >= 64) {
        below = true;
    } else {
        rounded = mag >> shift;
        guard = ((mag >> (shift - 1)) & 1u) != 0u;
        if (shift > 1) {
            below = below || (mag & ((1ull << (shift - 1)) - 1ull)) != 0ull;
        }
    }
    if (guard && (below || (rounded & 1ull) != 0ull)) {
        ++rounded;
    }
    if (rounded >= 0x00800000ull) {
        return bit_pattern_to_float(sign_bits | 0x00800000u);
    }
    return bit_pattern_to_float(sign_bits | static_cast<std::uint32_t>(rounded));
}

// a * b * 2^k with the IEEE special table; finite nonzero operands go through multiply_scaled.
[[nodiscard]] ULPGRAD_HD inline float multiply_ieee(float a, float b, int k) noexcept {
    const std::uint32_t ab = float_to_bit_pattern(a);
    const std::uint32_t bb = float_to_bit_pattern(b);
    const std::uint32_t am = ab & 0x7FFFFFFFu;
    const std::uint32_t bm = bb & 0x7FFFFFFFu;
    if (am > 0x7F800000u) {
        return a;  // NaN keeps its payload, first argument first
    }
    if (bm > 0x7F800000u) {
        return b;
    }
    const std::uint32_t sign = (ab ^ bb) & 0x80000000u;
    const bool a_inf = am == 0x7F800000u;
    const bool b_inf = bm == 0x7F800000u;
    if (a_inf || b_inf) {
        if (am == 0u || bm == 0u) {
            return bit_pattern_to_float(0x7FC00000u);  // inf * 0 is invalid
        }
        return bit_pattern_to_float(sign | 0x7F800000u);
    }
    if (am == 0u || bm == 0u) {
        return bit_pattern_to_float(sign);  // signed zero of the product
    }
    return multiply_scaled(a, b, k);
}

// a / b * 2^k with the IEEE special table; finite nonzero operands go through hoist + divide_scaled.
[[nodiscard]] ULPGRAD_HD inline float divide_ieee(float a, float b, int k) noexcept {
    const std::uint32_t ab = float_to_bit_pattern(a);
    const std::uint32_t bb = float_to_bit_pattern(b);
    const std::uint32_t am = ab & 0x7FFFFFFFu;
    const std::uint32_t bm = bb & 0x7FFFFFFFu;
    if (am > 0x7F800000u) {
        return a;  // NaN keeps its payload, first argument first
    }
    if (bm > 0x7F800000u) {
        return b;
    }
    if (am == 0u && bm == 0u) {
        return bit_pattern_to_float(0x7FC00000u);
    }
    if (am == 0x7F800000u && bm == 0x7F800000u) {
        return bit_pattern_to_float(0x7FC00000u);
    }
    const std::uint32_t sign = (ab ^ bb) & 0x80000000u;
    if (am == 0u) {
        return bit_pattern_to_float(sign);
    }
    if (bm == 0u) {
        return bit_pattern_to_float(sign | 0x7F800000u);
    }
    if (am == 0x7F800000u) {
        return bit_pattern_to_float(sign | 0x7F800000u);
    }
    if (bm == 0x7F800000u) {
        return bit_pattern_to_float(sign);
    }
    if ((bm - 0x00800000u) < 0x7F000000u) {
        return divide_scaled(a, b, k);  // normal magnitude: hoist is the identity
    }
    int shift_b = 0;
    const float bn = hoist_to_normal(b, &shift_b);  // normal magnitude, sign kept
    return divide_scaled(a, bn, shift_b + k);
}

// x * 2^k for every value: zero, infinity and NaN unchanged, finite through hoist + scale_by_pow2.
[[nodiscard]] ULPGRAD_HD inline float scale_value(float x, int k) noexcept {
    const std::uint32_t bits = float_to_bit_pattern(x);
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    if (k >= -254 && k <= 254 && (magnitude - 0x00800000u) < 0x7F000000u) {
        // bounded k and normal input/result: the exponent add cannot alias the sign bit
        const std::uint32_t scaled = bits + (static_cast<std::uint32_t>(k) << 23);
        if (((scaled ^ bits) & 0x80000000u) == 0u &&
            ((scaled & 0x7FFFFFFFu) - 0x00800000u) < 0x7F000000u) {
            return bit_pattern_to_float(scaled);
        }
    }
    if (magnitude == 0u || magnitude >= 0x7F800000u) {
        return x;
    }
    int shift = 0;
    const float h = hoist_to_normal(bit_pattern_to_float(magnitude), &shift);
    const float scaled = scale_by_pow2(h, k - shift);
    return bit_pattern_to_float(float_to_bit_pattern(scaled) | (bits & 0x80000000u));
}

// Knuth two-sum: sum = a + b and err is the exact rounding residual of that addition.
ULPGRAD_HD inline void two_sum(float a, float b, float* sum, float* err) noexcept {
    const float s = a + b;
    const float v = s - a;
    *sum = s;
    *err = (a - (s - v)) + (b - v);
}

// Fast two-sum for |a| >= |b|: sum = a + b and err is exact.
ULPGRAD_HD inline void fast_two_sum(float a, float b, float* sum, float* err) noexcept {
    const float s = a + b;
    *sum = s;
    *err = b - (s - a);
}

// Exact product a*b as hi + lo; the free product is pinned against contraction.
ULPGRAD_HD inline void two_prod(float a, float b, float* hi, float* lo) noexcept {
    const float product = ULPGRAD_FMA(a, b, 0.0f);
    *hi = product;
    *lo = ULPGRAD_FMA(a, b, -product);
}

}  // namespace detail
}  // namespace ulpgrad
