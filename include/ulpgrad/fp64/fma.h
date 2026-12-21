// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/fp64/detail/fp64_bits.h>

#include <cstdint>

namespace ulpgrad {
namespace fp64 {
namespace detail {

constexpr int fma_big_limbs = 56;

// 3584-bit unsigned integer: covers the widest alignment of a 106-bit product and a 53-bit addend.
struct FmaBig {
    std::uint64_t limb[fma_big_limbs];
};

ULPGRAD_HD inline void fma_big_zero(FmaBig* value) noexcept {
    for (int i = 0; i < fma_big_limbs; ++i) {
        value->limb[i] = 0ull;
    }
}

ULPGRAD_HD inline void fma_big_place(FmaBig* result, std::uint64_t value, int position) noexcept {
    const int word = position >> 6;
    const int bit = position & 63;
    result->limb[word] |= value << bit;
    if (bit != 0 && word + 1 < fma_big_limbs) {
        result->limb[word + 1] |= value >> (64 - bit);
    }
}

ULPGRAD_HD inline void fma_big_set_shifted(FmaBig* result, std::uint64_t value, int shift) noexcept {
    fma_big_zero(result);
    fma_big_place(result, value, shift);
}

// Exact 106-bit product of two 53-bit significands placed at bit `shift`.
ULPGRAD_HD inline void fma_big_set_product_shifted(FmaBig* result, std::uint64_t x,
                                                    std::uint64_t y, int shift) noexcept {
    const std::uint64_t x0 = x & 0xFFFFFFFFull;
    const std::uint64_t x1 = x >> 32;
    const std::uint64_t y0 = y & 0xFFFFFFFFull;
    const std::uint64_t y1 = y >> 32;
    const std::uint64_t p0 = x0 * y0;
    const std::uint64_t p1 = x0 * y1 + x1 * y0;
    const std::uint64_t p2 = x1 * y1;
    const std::uint64_t middle = (p0 >> 32) + (p1 & 0xFFFFFFFFull);
    const std::uint64_t lo = (p0 & 0xFFFFFFFFull) | ((middle & 0xFFFFFFFFull) << 32);
    const std::uint64_t hi = p2 + (p1 >> 32) + (middle >> 32);
    fma_big_zero(result);
    fma_big_place(result, lo, shift);
    fma_big_place(result, hi, shift + 64);
}

ULPGRAD_HD inline int fma_big_compare(const FmaBig& a, const FmaBig& b) noexcept {
    for (int i = fma_big_limbs - 1; i >= 0; --i) {
        if (a.limb[i] != b.limb[i]) {
            return a.limb[i] > b.limb[i] ? 1 : -1;
        }
    }
    return 0;
}

ULPGRAD_HD inline void fma_big_add(FmaBig* a, const FmaBig& b) noexcept {
    std::uint64_t carry = 0ull;
    for (int i = 0; i < fma_big_limbs; ++i) {
        const std::uint64_t sum = a->limb[i] + b.limb[i];
        const std::uint64_t carry_first = sum < a->limb[i] ? 1ull : 0ull;
        const std::uint64_t total = sum + carry;
        const std::uint64_t carry_second = total < sum ? 1ull : 0ull;
        a->limb[i] = total;
        carry = carry_first | carry_second;
    }
}

ULPGRAD_HD inline void fma_big_subtract(FmaBig* a, const FmaBig& b) noexcept {
    std::uint64_t borrow = 0ull;
    for (int i = 0; i < fma_big_limbs; ++i) {
        const std::uint64_t subtrahend = b.limb[i] + borrow;
        const std::uint64_t wrapped = subtrahend < b.limb[i] ? 1ull : 0ull;
        const bool underflow = a->limb[i] < subtrahend;
        a->limb[i] = a->limb[i] - subtrahend;
        borrow = wrapped | (underflow ? 1ull : 0ull);
    }
}

ULPGRAD_HD inline int fma_big_highest_bit(const FmaBig& value) noexcept {
    for (int i = fma_big_limbs - 1; i >= 0; --i) {
        std::uint64_t word = value.limb[i];
        if (word != 0ull) {
            int bit = 63;
            while (((word >> bit) & 1ull) == 0ull) {
                --bit;
            }
            return i * 64 + bit;
        }
    }
    return -1;
}

ULPGRAD_HD inline bool fma_big_bit(const FmaBig& value, int position) noexcept {
    if (position < 0 || position >= fma_big_limbs * 64) {
        return false;
    }
    return ((value.limb[position >> 6] >> (position & 63)) & 1ull) != 0ull;
}

ULPGRAD_HD inline std::uint64_t fma_big_bits_at(const FmaBig& value, int position) noexcept {
    if (position < 0 || position >= fma_big_limbs * 64) {
        return 0ull;
    }
    const int word = position >> 6;
    const int bit = position & 63;
    std::uint64_t chunk = value.limb[word] >> bit;
    if (bit != 0 && word + 1 < fma_big_limbs) {
        chunk |= value.limb[word + 1] << (64 - bit);
    }
    return chunk;
}

ULPGRAD_HD inline bool fma_big_any_below(const FmaBig& value, int position) noexcept {
    if (position <= 0) {
        return false;
    }
    const int word = position >> 6;
    const int bit = position & 63;
    const int limit = word < fma_big_limbs ? word : fma_big_limbs;
    for (int i = 0; i < limit; ++i) {
        if (value.limb[i] != 0ull) {
            return true;
        }
    }
    if (bit != 0 && word < fma_big_limbs) {
        const std::uint64_t mask = (1ull << bit) - 1ull;
        return (value.limb[word] & mask) != 0ull;
    }
    return false;
}

// Positive finite double magnitude to a 53-bit significand in [2^52, 2^53) and its leading-bit exponent.
ULPGRAD_HD inline void fma_unpack(std::uint64_t magnitude, std::uint64_t* significand,
                                  int* exponent) noexcept {
    const std::uint64_t field = magnitude >> 52;
    if (field != 0ull) {
        *significand = 0x0010000000000000ull | (magnitude & 0x000FFFFFFFFFFFFFull);
        *exponent = static_cast<int>(field) - 1023;
    } else {
        const int width = significant_bits(magnitude);
        *significand = magnitude << (53 - width);
        *exponent = width - 1075;
    }
}

// Round the exact positive magnitude * 2^base to binary64, ties to even, with the sign bit applied.
ULPGRAD_HD inline std::uint64_t fma_round_bits(const FmaBig& magnitude, int base,
                                               std::uint64_t sign) noexcept {
    const int highest = fma_big_highest_bit(magnitude);
    if (highest < 0) {
        return 0ull;
    }
    const int top = highest + base;
    if (top >= -1022) {
        std::uint64_t significand = 0ull;
        int exponent = top;
        if (highest <= 52) {
            significand = magnitude.limb[0] << (52 - highest);
        } else {
            significand = fma_big_bits_at(magnitude, highest - 52) & 0x001FFFFFFFFFFFFFull;
            const bool guard = fma_big_bit(magnitude, highest - 53);
            const bool sticky = fma_big_any_below(magnitude, highest - 53);
            if (guard && (sticky || (significand & 1ull) != 0ull)) {
                ++significand;
                if (significand == 0x0020000000000000ull) {
                    significand >>= 1;
                    ++exponent;
                }
            }
        }
        if (exponent > 1023) {
            return sign | 0x7FF0000000000000ull;
        }
        return sign | (static_cast<std::uint64_t>(exponent + 1023) << 52) |
               (significand & 0x000FFFFFFFFFFFFFull);
    }
    const int shift = base + 1074;
    if (shift >= 0) {
        return sign | (magnitude.limb[0] << shift);
    }
    const int right = -shift;
    std::uint64_t rounded = fma_big_bits_at(magnitude, right);
    const bool guard = fma_big_bit(magnitude, right - 1);
    const bool sticky = fma_big_any_below(magnitude, right - 1);
    if (guard && (sticky || (rounded & 1ull) != 0ull)) {
        ++rounded;
    }
    return sign | rounded;
}

}  // namespace detail

// x*y + z with one rounding on the full binary64 range and the IEEE 754-2019 special table.
[[nodiscard]] ULPGRAD_HD inline double fma(double x, double y, double z) noexcept {
    const std::uint64_t x_bits = detail::double_to_bit_pattern(x);
    const std::uint64_t y_bits = detail::double_to_bit_pattern(y);
    const std::uint64_t z_bits = detail::double_to_bit_pattern(z);
    const std::uint64_t x_magnitude = x_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t y_magnitude = y_bits & 0x7FFFFFFFFFFFFFFFull;
    const std::uint64_t z_magnitude = z_bits & 0x7FFFFFFFFFFFFFFFull;
    const bool x_zero = x_magnitude == 0ull;
    const bool y_zero = y_magnitude == 0ull;
    const bool x_inf = x_magnitude == 0x7FF0000000000000ull;
    const bool y_inf = y_magnitude == 0x7FF0000000000000ull;
    if ((x_zero && y_inf) || (x_inf && y_zero)) {
        return detail::bit_pattern_to_double(0x7FF8000000000000ull);
    }
    if (x_magnitude > 0x7FF0000000000000ull) {
        return x;  // NaN keeps its payload, first argument first
    }
    if (y_magnitude > 0x7FF0000000000000ull) {
        return y;
    }
    if (z_magnitude > 0x7FF0000000000000ull) {
        return z;
    }
    const std::uint64_t product_sign = (x_bits ^ y_bits) & 0x8000000000000000ull;
    if (x_inf || y_inf) {
        if (z_magnitude == 0x7FF0000000000000ull &&
            (z_bits & 0x8000000000000000ull) != product_sign) {
            return detail::bit_pattern_to_double(0x7FF8000000000000ull);
        }
        return detail::bit_pattern_to_double(product_sign | 0x7FF0000000000000ull);
    }
    if (z_magnitude == 0x7FF0000000000000ull) {
        return z;
    }
    if (x_zero || y_zero) {
        if (z_magnitude == 0ull) {
            return detail::bit_pattern_to_double(product_sign &
                                                 (z_bits & 0x8000000000000000ull));
        }
        return z;
    }
    if (z_magnitude != 0ull) {
        const std::uint64_t x_field = x_magnitude >> 52;
        const std::uint64_t y_field = y_magnitude >> 52;
        const std::uint64_t z_field = z_magnitude >> 52;
        if (x_field >= 1ull && x_field <= 2046ull && y_field >= 1ull && y_field <= 2046ull &&
            z_field >= 1ull && z_field <= 2046ull) {
            const int product_exponent =
                static_cast<int>(x_field) - 1023 + static_cast<int>(y_field) - 1023;
            if (product_exponent >= -1022 && product_exponent <= 1021) {
                const double fast = ULPGRAD_FMA64(x, y, z);
                const std::uint64_t fast_bits = detail::double_to_bit_pattern(fast);
                const std::uint64_t fast_field = fast_bits & 0x7FF0000000000000ull;
                if (fast_field != 0ull && fast_field != 0x7FF0000000000000ull) {
                    return fast;
                }
            }
        }
    }
    std::uint64_t x_significand = 0ull;
    std::uint64_t y_significand = 0ull;
    std::uint64_t z_significand = 0ull;
    int x_exponent = 0;
    int y_exponent = 0;
    int z_exponent = 0;
    detail::fma_unpack(x_magnitude, &x_significand, &x_exponent);
    detail::fma_unpack(y_magnitude, &y_significand, &y_exponent);
    const int product_scale = x_exponent + y_exponent - 104;
    if (z_magnitude == 0ull) {
        detail::FmaBig a;
        detail::fma_big_set_product_shifted(&a, x_significand, y_significand, 0);
        return detail::bit_pattern_to_double(
            detail::fma_round_bits(a, product_scale, product_sign));
    }
    detail::fma_unpack(z_magnitude, &z_significand, &z_exponent);
    const int z_scale = z_exponent - 52;
    const int base = product_scale < z_scale ? product_scale : z_scale;
    detail::FmaBig a;
    detail::FmaBig b;
    detail::fma_big_set_product_shifted(&a, x_significand, y_significand, product_scale - base);
    detail::fma_big_set_shifted(&b, z_significand, z_scale - base);
    const std::uint64_t z_sign = z_bits & 0x8000000000000000ull;
    if (product_sign == z_sign) {
        detail::fma_big_add(&a, b);
        return detail::bit_pattern_to_double(
            detail::fma_round_bits(a, base, product_sign));
    }
    const int comparison = detail::fma_big_compare(a, b);
    if (comparison == 0) {
        return detail::bit_pattern_to_double(0ull);
    }
    if (comparison > 0) {
        detail::fma_big_subtract(&a, b);
        return detail::bit_pattern_to_double(
            detail::fma_round_bits(a, base, product_sign));
    }
    detail::fma_big_subtract(&b, a);
    return detail::bit_pattern_to_double(detail::fma_round_bits(b, base, z_sign));
}

}  // namespace fp64
}  // namespace ulpgrad
