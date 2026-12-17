// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/detail/bits.h>

#include <cstdint>

namespace ulpgrad {

namespace detail {

constexpr int fma_big_limbs = 8;

// 512-bit unsigned integer: the largest alignment of a 48-bit product and a 24-bit addend.
struct FmaBig {
    std::uint64_t limb[fma_big_limbs];
};

ULPGRAD_HD inline void fma_big_zero(FmaBig* value) noexcept {
    for (int i = 0; i < fma_big_limbs; ++i) {
        value->limb[i] = 0u;
    }
}

// Store value << shift, with value < 2^48 and shift <= 448.
ULPGRAD_HD inline void fma_big_set_shifted(FmaBig* result, std::uint64_t value,
                                           int shift) noexcept {
    fma_big_zero(result);
    const int word = shift >> 6;
    const int bit = shift & 63;
    result->limb[word] = value << bit;
    if (bit != 0 && word + 1 < fma_big_limbs) {
        result->limb[word + 1] = value >> (64 - bit);
    }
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
    std::uint64_t carry = 0u;
    for (int i = 0; i < fma_big_limbs; ++i) {
        const std::uint64_t sum = a->limb[i] + b.limb[i];
        const std::uint64_t carry_first = sum < a->limb[i] ? 1u : 0u;
        const std::uint64_t total = sum + carry;
        const std::uint64_t carry_second = total < sum ? 1u : 0u;
        a->limb[i] = total;
        carry = carry_first | carry_second;
    }
}

ULPGRAD_HD inline void fma_big_subtract(FmaBig* a, const FmaBig& b) noexcept {
    std::uint64_t borrow = 0u;
    for (int i = 0; i < fma_big_limbs; ++i) {
        const std::uint64_t subtrahend = b.limb[i] + borrow;
        const std::uint64_t wrapped = subtrahend < b.limb[i] ? 1u : 0u;
        const bool underflow = a->limb[i] < subtrahend;
        a->limb[i] = a->limb[i] - subtrahend;
        borrow = wrapped | (underflow ? 1u : 0u);
    }
}

ULPGRAD_HD inline int fma_big_highest_bit(const FmaBig& value) noexcept {
    for (int i = fma_big_limbs - 1; i >= 0; --i) {
        std::uint64_t word = value.limb[i];
        if (word != 0u) {
            int bit = 63;
            while (((word >> bit) & 1u) == 0u) {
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
    return ((value.limb[position >> 6] >> (position & 63)) & 1u) != 0u;
}

ULPGRAD_HD inline std::uint32_t fma_big_bits_at(const FmaBig& value, int position) noexcept {
    if (position < 0 || position >= fma_big_limbs * 64) {
        return 0u;
    }
    const int word = position >> 6;
    const int bit = position & 63;
    std::uint64_t chunk = value.limb[word] >> bit;
    if (bit != 0 && word + 1 < fma_big_limbs) {
        chunk |= value.limb[word + 1] << (64 - bit);
    }
    return static_cast<std::uint32_t>(chunk & 0x00FFFFFFu);
}

ULPGRAD_HD inline bool fma_big_any_below(const FmaBig& value, int position) noexcept {
    if (position <= 0) {
        return false;
    }
    const int word = position >> 6;
    const int bit = position & 63;
    const int limit = word < fma_big_limbs ? word : fma_big_limbs;
    for (int i = 0; i < limit; ++i) {
        if (value.limb[i] != 0u) {
            return true;
        }
    }
    if (bit != 0 && word < fma_big_limbs) {
        const std::uint64_t mask = (1ull << bit) - 1ull;
        return (value.limb[word] & mask) != 0u;
    }
    return false;
}

// Positive finite float32 magnitude to a 24-bit significand in [2^23, 2^24) and its leading-bit exponent.
ULPGRAD_HD inline void fma_unpack(std::uint32_t magnitude, std::uint32_t* significand,
                                  int* exponent) noexcept {
    const std::uint32_t field = magnitude >> 23;
    if (field != 0u) {
        *significand = 0x00800000u | (magnitude & 0x007FFFFFu);
        *exponent = static_cast<int>(field) - 127;
    } else {
        const int width = significant_bits(magnitude);
        *significand = magnitude << (24 - width);
        *exponent = width - 150;
    }
}

// Round the exact positive magnitude * 2^base to float32, ties to even, with the sign bit applied.
ULPGRAD_HD inline std::uint32_t fma_round_bits(const FmaBig& magnitude, int base,
                                               std::uint32_t sign) noexcept {
    const int highest = fma_big_highest_bit(magnitude);
    if (highest < 0) {
        return 0u;
    }
    const int top = highest + base;
    if (top >= -126) {
        std::uint32_t significand = 0u;
        int exponent = top;
        if (highest <= 23) {
            significand = static_cast<std::uint32_t>(magnitude.limb[0]) << (23 - highest);
        } else {
            significand = fma_big_bits_at(magnitude, highest - 23);
            const bool guard = fma_big_bit(magnitude, highest - 24);
            const bool sticky = fma_big_any_below(magnitude, highest - 24);
            if (guard && (sticky || (significand & 1u) != 0u)) {
                ++significand;
                if (significand == 0x01000000u) {
                    significand >>= 1;
                    ++exponent;
                }
            }
        }
        if (exponent > 127) {
            return sign | 0x7F800000u;
        }
        return sign | (static_cast<std::uint32_t>(exponent + 127) << 23) |
               (significand & 0x007FFFFFu);
    }
    const int shift = base + 149;
    if (shift >= 0) {
        return sign | static_cast<std::uint32_t>(magnitude.limb[0] << shift);
    }
    const int right = -shift;
    std::uint32_t rounded = fma_big_bits_at(magnitude, right);
    const bool guard = fma_big_bit(magnitude, right - 1);
    const bool sticky = fma_big_any_below(magnitude, right - 1);
    if (guard && (sticky || (rounded & 1u) != 0u)) {
        ++rounded;
    }
    return sign | rounded;
}

}  // namespace detail

// x*y + z with one rounding on the full float32 range and the IEEE 754-2019 special table.
[[nodiscard]] ULPGRAD_HD inline float fma(float x, float y, float z) noexcept {
    const std::uint32_t x_bits = detail::float_to_bit_pattern(x);
    const std::uint32_t y_bits = detail::float_to_bit_pattern(y);
    const std::uint32_t z_bits = detail::float_to_bit_pattern(z);
    const std::uint32_t x_magnitude = x_bits & 0x7FFFFFFFu;
    const std::uint32_t y_magnitude = y_bits & 0x7FFFFFFFu;
    const std::uint32_t z_magnitude = z_bits & 0x7FFFFFFFu;
    const bool x_zero = x_magnitude == 0u;
    const bool y_zero = y_magnitude == 0u;
    const bool x_inf = x_magnitude == 0x7F800000u;
    const bool y_inf = y_magnitude == 0x7F800000u;
    if ((x_zero && y_inf) || (x_inf && y_zero)) {
        return detail::bit_pattern_to_float(0x7FC00000u);  // 0 * inf is invalid, even with a NaN addend
    }
    if (x_magnitude > 0x7F800000u) {
        return x;  // NaN keeps its payload, first argument first
    }
    if (y_magnitude > 0x7F800000u) {
        return y;
    }
    if (z_magnitude > 0x7F800000u) {
        return z;
    }
    const std::uint32_t product_sign = (x_bits ^ y_bits) & 0x80000000u;
    if (x_inf || y_inf) {
        if (z_magnitude == 0x7F800000u && (z_bits & 0x80000000u) != product_sign) {
            return detail::bit_pattern_to_float(0x7FC00000u);  // inf - inf is invalid
        }
        return detail::bit_pattern_to_float(product_sign | 0x7F800000u);
    }
    if (z_magnitude == 0x7F800000u) {
        return z;
    }
    if (x_zero || y_zero) {
        if (z_magnitude == 0u) {
            return detail::bit_pattern_to_float(product_sign & (z_bits & 0x80000000u));
        }
        return z;
    }
    if (z_magnitude != 0u) {
        const std::uint32_t x_field = x_magnitude >> 23;
        const std::uint32_t y_field = y_magnitude >> 23;
        const std::uint32_t z_field = z_magnitude >> 23;
        if (x_field >= 1u && x_field <= 254u && y_field >= 1u && y_field <= 254u &&
            z_field >= 1u && z_field <= 254u) {
            const int product_exponent =
                static_cast<int>(x_field) - 127 + static_cast<int>(y_field) - 127;
            if (product_exponent >= -126 && product_exponent <= 125) {
                const float fast = ULPGRAD_FMA(x, y, z);
                const std::uint32_t fast_bits = detail::float_to_bit_pattern(fast);
                const std::uint32_t fast_field = fast_bits & 0x7F800000u;
                if (fast_field != 0u && fast_field != 0x7F800000u) {
                    return fast;  // normal operands, normal product range, normal result
                }
            }
        }
    }
    std::uint32_t x_significand = 0u;
    std::uint32_t y_significand = 0u;
    std::uint32_t z_significand = 0u;
    int x_exponent = 0;
    int y_exponent = 0;
    int z_exponent = 0;
    detail::fma_unpack(x_magnitude, &x_significand, &x_exponent);
    detail::fma_unpack(y_magnitude, &y_significand, &y_exponent);
    const std::uint64_t product = static_cast<std::uint64_t>(x_significand) * y_significand;
    const int product_scale = x_exponent + y_exponent - 46;
    if (z_magnitude == 0u) {
        detail::FmaBig a;
        detail::fma_big_set_shifted(&a, product, 0);
        return detail::bit_pattern_to_float(
            detail::fma_round_bits(a, product_scale, product_sign));
    }
    detail::fma_unpack(z_magnitude, &z_significand, &z_exponent);
    const int z_scale = z_exponent - 23;
    const int base = product_scale < z_scale ? product_scale : z_scale;
    detail::FmaBig a;
    detail::FmaBig b;
    detail::fma_big_set_shifted(&a, product, product_scale - base);
    detail::fma_big_set_shifted(&b, static_cast<std::uint64_t>(z_significand), z_scale - base);
    const std::uint32_t z_sign = z_bits & 0x80000000u;
    if (product_sign == z_sign) {
        detail::fma_big_add(&a, b);
        return detail::bit_pattern_to_float(
            detail::fma_round_bits(a, base, product_sign));
    }
    const int comparison = detail::fma_big_compare(a, b);
    if (comparison == 0) {
        return detail::bit_pattern_to_float(0u);  // exact cancellation is +0 in round-to-nearest-even
    }
    if (comparison > 0) {
        detail::fma_big_subtract(&a, b);
        return detail::bit_pattern_to_float(
            detail::fma_round_bits(a, base, product_sign));
    }
    detail::fma_big_subtract(&b, a);
    return detail::bit_pattern_to_float(detail::fma_round_bits(b, base, z_sign));
}

}  // namespace ulpgrad
