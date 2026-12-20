// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/detail/bits.h>

#include <climits>
#include <cstdint>

namespace ulpgrad {

// The lround/llround contract below assumes the two standard widths of long.
static_assert(sizeof(long) == 4 || sizeof(long) == 8,
              "lround expects a 32- or 64-bit long");
static_assert(sizeof(long long) == 8, "llround expects a 64-bit long long");

namespace detail {

// Explicit rounding mode: the float rounding mode and FTZ never reach these bits.
enum class RoundMode { kCeil, kFloor, kTrunc, kRound };

ULPGRAD_HD inline std::uint32_t round_integral_bits(std::uint32_t bits, RoundMode mode) noexcept {
    const std::uint32_t sign = bits & 0x80000000u;
    const std::uint32_t field = (bits >> 23) & 0xFFu;
    const std::uint32_t fraction = bits & 0x007FFFFFu;
    if (field == 0xFFu) {
        return bits;  // infinity and NaN: unchanged, payload preserved
    }
    if (field == 0u && fraction == 0u) {
        return bits;  // +-0
    }
    if (field < 127u) {
        // Non-zero magnitude below 1: normal [2^-126, 1) or subnormal.
        if (mode == RoundMode::kRound && field == 126u) {
            return sign | 0x3F800000u;  // [0.5, 1) rounds away from zero to +-1
        }
        switch (mode) {
            case RoundMode::kCeil:
                return sign != 0u ? sign : 0x3F800000u;  // (-1, 0) -> -0; (0, 1) -> 1
            case RoundMode::kFloor:
                return sign != 0u ? (sign | 0x3F800000u) : 0u;  // (-1, 0) -> -1; (0, 1) -> +0
            case RoundMode::kTrunc:
            case RoundMode::kRound:
                return sign;  // signed zero
        }
        return sign;
    }
    if (field >= 150u) {
        return bits;  // |x| >= 2^23 is already an integer
    }
    const std::uint32_t significand = 0x00800000u | fraction;
    const int shift = 150 - static_cast<int>(field);  // 1..23
    const std::uint32_t quotient = significand >> shift;
    const std::uint32_t remainder = significand & ((1u << shift) - 1u);
    bool increment = false;
    switch (mode) {
        case RoundMode::kCeil:
            increment = sign == 0u && remainder != 0u;
            break;
        case RoundMode::kFloor:
            increment = sign != 0u && remainder != 0u;
            break;
        case RoundMode::kRound:
            increment = remainder >= (1u << (shift - 1));
            break;
        case RoundMode::kTrunc:
            break;
    }
    const std::uint32_t magnitude = quotient + (increment ? 1u : 0u);
    if (magnitude == 0u) {
        return sign;
    }
    int top = 0;
    for (int bit = 23; bit >= 0; --bit) {
        if ((magnitude & (1u << bit)) != 0u) {
            top = bit;
            break;
        }
    }
    const std::uint32_t mantissa =
        top == 23 ? 0u : ((magnitude << (23 - top)) & 0x007FFFFFu);
    return sign | (static_cast<std::uint32_t>(top + 127) << 23) | mantissa;
}

// Halfway away from zero, the contract shared by round, lround and llround.
// Out-of-range results and +/-inf/NaN return the minimum of the 64-bit type.
ULPGRAD_HD inline std::int64_t round_to_int64_away(std::uint32_t bits) noexcept {
    const std::uint32_t sign = bits & 0x80000000u;
    const std::uint32_t field = (bits >> 23) & 0xFFu;
    const std::uint32_t fraction = bits & 0x007FFFFFu;
    constexpr std::int64_t kMin = static_cast<std::int64_t>(-9223372036854775807LL - 1);
    if (field == 0xFFu) {
        return kMin;  // +-inf and NaN
    }
    if (field < 126u) {
        return 0;  // |x| < 0.5, subnormals and zeros included
    }
    if (field == 126u) {
        return sign != 0u ? -1 : 1;  // [0.5, 1) rounds away from zero
    }
    if (field >= 190u) {
        return kMin;  // |x| >= 2^63: outside long long (and -2^63 maps to kMin)
    }
    const std::uint32_t significand = 0x00800000u | fraction;
    std::uint64_t magnitude = 0;
    if (field <= 150u) {
        const int shift = 150 - static_cast<int>(field);  // 23..0
        if (shift == 0) {
            magnitude = significand;
        } else {
            const std::uint32_t quotient = significand >> shift;
            const std::uint32_t remainder = significand & ((1u << shift) - 1u);
            magnitude = quotient + (remainder >= (1u << (shift - 1)) ? 1u : 0u);
        }
    } else {
        magnitude = static_cast<std::uint64_t>(significand) << (field - 150);
    }
    const std::int64_t value = static_cast<std::int64_t>(magnitude);
    return sign != 0u ? -value : value;
}

}  // namespace detail

// Round toward +infinity; signed zero kept, NaN payload and infinities unchanged.
[[nodiscard]] ULPGRAD_HD inline float ceil(float x) noexcept {
    return detail::bit_pattern_to_float(
        detail::round_integral_bits(detail::float_to_bit_pattern(x), detail::RoundMode::kCeil));
}

// Round toward -infinity; signed zero kept.
[[nodiscard]] ULPGRAD_HD inline float floor(float x) noexcept {
    return detail::bit_pattern_to_float(
        detail::round_integral_bits(detail::float_to_bit_pattern(x), detail::RoundMode::kFloor));
}

// Round toward zero; signed zero kept.
[[nodiscard]] ULPGRAD_HD inline float trunc(float x) noexcept {
    return detail::bit_pattern_to_float(
        detail::round_integral_bits(detail::float_to_bit_pattern(x), detail::RoundMode::kTrunc));
}

// Round to the nearest integer, halfway away from zero; signed zero kept.
[[nodiscard]] ULPGRAD_HD inline float round(float x) noexcept {
    return detail::bit_pattern_to_float(
        detail::round_integral_bits(detail::float_to_bit_pattern(x), detail::RoundMode::kRound));
}

// lround: in-range exact; outside long, or +-inf/NaN, returns the minimum of long.
[[nodiscard]] ULPGRAD_HD inline long lround(float x) noexcept {
    const std::int64_t rounded =
        detail::round_to_int64_away(detail::float_to_bit_pattern(x));
    if constexpr (sizeof(long) >= sizeof(long long)) {
        return static_cast<long>(rounded);
    } else {
        constexpr std::int64_t kLongMin = static_cast<std::int64_t>(LONG_MIN);
        constexpr std::int64_t kLongMax = static_cast<std::int64_t>(LONG_MAX);
        if (rounded < kLongMin || rounded > kLongMax) {
            return LONG_MIN;
        }
        return static_cast<long>(rounded);
    }
}

// llround: in-range exact; outside long long, or +-inf/NaN, returns LLONG_MIN.
[[nodiscard]] ULPGRAD_HD inline long long llround(float x) noexcept {
    return static_cast<long long>(
        detail::round_to_int64_away(detail::float_to_bit_pattern(x)));
}

}  // namespace ulpgrad
