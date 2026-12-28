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

// Explicit rounding mode; inline PTX stays non-FTZ under -ftz=true.
enum class RoundMode { kCeil, kFloor, kTrunc, kRound };

// Portable bit-level fallback, independent of the host floating-point rounding mode.
template <RoundMode Mode>
[[nodiscard]] ULPGRAD_HD inline float round_integral_bits_fast(std::uint32_t bits) noexcept {
    const std::uint32_t sign = bits & 0x80000000u;
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    const std::uint32_t field = magnitude >> 23;
    if (field == 0xFFu || magnitude == 0u || field >= 150u) {
        return bit_pattern_to_float(bits);  // NaN payload, +-0, already integral
    }
    if (field < 127u) {
        if constexpr (Mode == RoundMode::kCeil) {
            return bit_pattern_to_float(sign != 0u ? sign : 0x3F800000u);
        } else if constexpr (Mode == RoundMode::kFloor) {
            return bit_pattern_to_float(sign != 0u ? (sign | 0x3F800000u) : 0u);
        } else if constexpr (Mode == RoundMode::kRound) {
            return bit_pattern_to_float(field == 126u ? (sign | 0x3F800000u) : sign);
        } else {
            return bit_pattern_to_float(sign);
        }
    }
    const std::uint32_t shift = 150u - field;  // 1 .. 23
    const std::uint32_t low_mask = (1u << shift) - 1u;
    const std::uint32_t remainder = magnitude & low_mask;
    std::uint32_t result = magnitude & ~low_mask;
    bool increment = false;
    if constexpr (Mode == RoundMode::kCeil) {
        increment = sign == 0u && remainder != 0u;
    } else if constexpr (Mode == RoundMode::kFloor) {
        increment = sign != 0u && remainder != 0u;
    } else if constexpr (Mode == RoundMode::kRound) {
        increment = remainder >= (1u << (shift - 1u));
    }
    if (increment) {
        result += 1u << shift;
    }
    return bit_pattern_to_float(sign | result);
}

// Hardware rounding on the device, bit-exact fallback on the host; NaN payload kept by bit select.
template <RoundMode Mode>
[[nodiscard]] ULPGRAD_HD inline float round_integral_fast(float x) noexcept {
    const std::uint32_t bits = float_to_bit_pattern(x);
#ifdef __CUDA_ARCH__
    float rounded;
    if constexpr (Mode == RoundMode::kCeil) {
        asm("cvt.rpi.f32.f32 %0, %1;" : "=f"(rounded) : "f"(x));
    } else if constexpr (Mode == RoundMode::kFloor) {
        asm("cvt.rmi.f32.f32 %0, %1;" : "=f"(rounded) : "f"(x));
    } else {
        asm("cvt.rzi.f32.f32 %0, %1;" : "=f"(rounded) : "f"(x));
    }
    std::uint32_t rounded_bits = float_to_bit_pattern(rounded);
    if constexpr (Mode == RoundMode::kRound) {
        const float frac = x - rounded;
        const std::uint32_t frac_bits = float_to_bit_pattern(frac) & 0x7FFFFFFFu;
        const float away = bit_pattern_to_float((bits & 0x80000000u) | 0x3F800000u);
        const std::uint32_t adjusted_bits = float_to_bit_pattern(rounded + away);
        const std::uint32_t mask =
            static_cast<std::uint32_t>(0u - static_cast<std::uint32_t>(frac_bits >= 0x3F000000u));
        rounded_bits = (adjusted_bits & mask) | (rounded_bits & ~mask);
    }
    const bool nan = (bits & 0x7FFFFFFFu) > 0x7F800000u;
    return bit_pattern_to_float(nan ? bits : rounded_bits);
#else
    return round_integral_bits_fast<Mode>(bits);
#endif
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
    return detail::round_integral_fast<detail::RoundMode::kCeil>(x);
}

// Round toward -infinity; signed zero kept.
[[nodiscard]] ULPGRAD_HD inline float floor(float x) noexcept {
    return detail::round_integral_fast<detail::RoundMode::kFloor>(x);
}

// Round toward zero; signed zero kept.
[[nodiscard]] ULPGRAD_HD inline float trunc(float x) noexcept {
    return detail::round_integral_fast<detail::RoundMode::kTrunc>(x);
}

// Round to the nearest integer, halfway away from zero; signed zero kept.
[[nodiscard]] ULPGRAD_HD inline float round(float x) noexcept {
    return detail::round_integral_fast<detail::RoundMode::kRound>(x);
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
