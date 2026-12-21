// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>
#include <ulpgrad/fp64/detail/fp64_bits.h>

#include <climits>
#include <cstdint>

namespace ulpgrad {
namespace fp64 {

// The lround/llround contract below assumes the two standard widths of long.
static_assert(sizeof(long) == 4 || sizeof(long) == 8,
              "lround expects a 32- or 64-bit long");
static_assert(sizeof(long long) == 8, "llround expects a 64-bit long long");

namespace detail {

// Explicit rounding mode: the float rounding mode and FTZ never reach these bits.
enum class RoundMode { kCeil, kFloor, kTrunc, kRound };

ULPGRAD_HD inline std::uint64_t round_integral_bits(std::uint64_t bits, RoundMode mode) noexcept {
    const std::uint64_t sign = bits & 0x8000000000000000ull;
    const std::uint32_t field = static_cast<std::uint32_t>((bits >> 52) & 0x7FFull);
    const std::uint64_t fraction = bits & 0x000FFFFFFFFFFFFFull;
    if (field == 0x7FFu) {
        return bits;  // infinity and NaN: unchanged, payload preserved
    }
    if (field == 0u && fraction == 0ull) {
        return bits;  // +-0
    }
    if (field < 1023u) {
        // Non-zero magnitude below 1: normal [2^-1022, 1) or subnormal.
        if (mode == RoundMode::kRound && field == 1022u) {
            return sign | 0x3FF0000000000000ull;  // [0.5, 1) rounds away from zero to +-1
        }
        switch (mode) {
            case RoundMode::kCeil:
                return sign != 0ull ? sign : 0x3FF0000000000000ull;  // (-1, 0) -> -0; (0, 1) -> 1
            case RoundMode::kFloor:
                return sign != 0ull ? (sign | 0x3FF0000000000000ull) : 0ull;  // (-1, 0) -> -1
            case RoundMode::kTrunc:
            case RoundMode::kRound:
                return sign;  // signed zero
        }
        return sign;
    }
    if (field >= 1075u) {
        return bits;  // |x| >= 2^52 is already an integer
    }
    const std::uint64_t significand = 0x0010000000000000ull | fraction;
    const int shift = 1075 - static_cast<int>(field);  // 1..52
    const std::uint64_t quotient = significand >> shift;
    const std::uint64_t remainder = significand & ((1ull << shift) - 1ull);
    bool increment = false;
    switch (mode) {
        case RoundMode::kCeil:
            increment = sign == 0ull && remainder != 0ull;
            break;
        case RoundMode::kFloor:
            increment = sign != 0ull && remainder != 0ull;
            break;
        case RoundMode::kRound:
            increment = remainder >= (1ull << (shift - 1));
            break;
        case RoundMode::kTrunc:
            break;
    }
    const std::uint64_t magnitude = quotient + (increment ? 1ull : 0ull);
    if (magnitude == 0ull) {
        return sign;
    }
    int top = 0;
    for (int bit = 52; bit >= 0; --bit) {
        if ((magnitude & (1ull << bit)) != 0ull) {
            top = bit;
            break;
        }
    }
    const std::uint64_t mantissa = (magnitude << (52 - top)) & 0x000FFFFFFFFFFFFFull;
    return sign | (static_cast<std::uint64_t>(top + 1023) << 52) | mantissa;
}

// Halfway away from zero, the contract shared by round, lround and llround.
// Out-of-range results and +/-inf/NaN return the minimum of the 64-bit type.
ULPGRAD_HD inline std::int64_t round_to_int64_away(std::uint64_t bits) noexcept {
    const std::uint64_t sign = bits & 0x8000000000000000ull;
    const std::uint32_t field = static_cast<std::uint32_t>((bits >> 52) & 0x7FFull);
    const std::uint64_t fraction = bits & 0x000FFFFFFFFFFFFFull;
    constexpr std::int64_t kMin = static_cast<std::int64_t>(-9223372036854775807LL - 1);
    if (field == 0x7FFu) {
        return kMin;  // +-inf and NaN
    }
    if (field < 1022u) {
        return 0;  // |x| < 0.5, subnormals and zeros included
    }
    if (field == 1022u) {
        return sign != 0ull ? -1 : 1;  // [0.5, 1) rounds away from zero
    }
    if (field >= 1086u) {
        return kMin;  // |x| >= 2^63: outside long long (and -2^63 maps to kMin)
    }
    const std::uint64_t significand = 0x0010000000000000ull | fraction;
    std::uint64_t magnitude = 0;
    if (field <= 1075u) {
        const int shift = 1075 - static_cast<int>(field);  // 52..0
        if (shift == 0) {
            magnitude = significand;
        } else {
            const std::uint64_t quotient = significand >> shift;
            const std::uint64_t remainder = significand & ((1ull << shift) - 1ull);
            magnitude = quotient + (remainder >= (1ull << (shift - 1)) ? 1ull : 0ull);
        }
    } else {
        magnitude = significand << (field - 1075u);
    }
    const std::int64_t value = static_cast<std::int64_t>(magnitude);
    return sign != 0ull ? -value : value;
}

}  // namespace detail

// Round toward +infinity; signed zero kept, NaN payload and infinities unchanged.
[[nodiscard]] ULPGRAD_HD inline double ceil(double x) noexcept {
    return detail::bit_pattern_to_double(
        detail::round_integral_bits(detail::double_to_bit_pattern(x), detail::RoundMode::kCeil));
}

// Round toward -infinity; signed zero kept.
[[nodiscard]] ULPGRAD_HD inline double floor(double x) noexcept {
    return detail::bit_pattern_to_double(
        detail::round_integral_bits(detail::double_to_bit_pattern(x), detail::RoundMode::kFloor));
}

// Round toward zero; signed zero kept.
[[nodiscard]] ULPGRAD_HD inline double trunc(double x) noexcept {
    return detail::bit_pattern_to_double(
        detail::round_integral_bits(detail::double_to_bit_pattern(x), detail::RoundMode::kTrunc));
}

// Round to the nearest integer, halfway away from zero; signed zero kept.
[[nodiscard]] ULPGRAD_HD inline double round(double x) noexcept {
    return detail::bit_pattern_to_double(
        detail::round_integral_bits(detail::double_to_bit_pattern(x), detail::RoundMode::kRound));
}

// lround: in-range exact; outside long, or +-inf/NaN, returns the minimum of long.
[[nodiscard]] ULPGRAD_HD inline long lround(double x) noexcept {
    const std::int64_t rounded =
        detail::round_to_int64_away(detail::double_to_bit_pattern(x));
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
[[nodiscard]] ULPGRAD_HD inline long long llround(double x) noexcept {
    return static_cast<long long>(
        detail::round_to_int64_away(detail::double_to_bit_pattern(x)));
}

}  // namespace fp64
}  // namespace ulpgrad
