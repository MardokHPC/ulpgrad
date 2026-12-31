// SPDX-License-Identifier: MIT
#pragma once

#include <ulpgrad/config.h>

#include <cstdint>
#include <cstring>

// The bit-level layer of the fp64 line. Nothing here includes a float32 header:
// `ulp_distance` returns `unsigned` and `monotone_key` an `int64`, and at 64 bits
// the distance from -inf to +inf is 1.8e19 positions, which is more than INT64_MAX.
// The keys below are unsigned for that reason, not for style: an int64 key would
// wrap on one side of zero and a measured bound would come out smaller than the
// truth without failing anything.

namespace ulpgrad {
namespace fp64 {
namespace detail {

// Reinterpret a bit pattern as the double it encodes.
[[nodiscard]] ULPGRAD_HD inline double bit_pattern_to_double(std::uint64_t bits) noexcept {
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

// Reinterpret a double as its bit pattern.
[[nodiscard]] ULPGRAD_HD inline std::uint64_t double_to_bit_pattern(double value) noexcept {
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

// Nearest integer, ties to even: rint on the device, std::rint on the host.
[[nodiscard]] ULPGRAD_HD inline double round_to_nearest_even(double x) noexcept {
#ifdef __CUDA_ARCH__
    return rint(x);
#elif defined(__HIP_DEVICE_COMPILE__) || defined(__SYCL_DEVICE_ONLY__)
    return __builtin_rint(x);
#else
    return std::rint(x);
#endif
}

// A NaN is an all-ones exponent with a non-zero fraction, in either sign.
[[nodiscard]] ULPGRAD_HD constexpr bool is_nan_bits(std::uint64_t bits) noexcept {
    return (bits & 0x7FF0000000000000ull) == 0x7FF0000000000000ull &&
           (bits & 0x000FFFFFFFFFFFFFull) != 0ull;
}

[[nodiscard]] ULPGRAD_HD constexpr bool is_inf_bits(std::uint64_t bits) noexcept {
    return (bits & 0x7FFFFFFFFFFFFFFFull) == 0x7FF0000000000000ull;
}

// Position of the leading one in a non-zero 52-bit magnitude field, in [1, 52].
[[nodiscard]] ULPGRAD_HD constexpr int significant_bits(std::uint64_t magnitude) noexcept {
    int bits = 1;
    std::uint64_t field = magnitude;
    if (field >= 0x0000000004000000ull) {  // 2^26
        field >>= 26;
        bits += 26;
    }
    if (field >= 0x0000000000002000ull) {  // 2^13
        field >>= 13;
        bits += 13;
    }
    if (field >= 0x0000000000000040ull) {  // 2^6
        field >>= 6;
        bits += 6;
    }
    if (field >= 0x0000000000000008ull) {  // 2^3
        field >>= 3;
        bits += 3;
    }
    if (field >= 0x0000000000000004ull) {  // 2^2
        field >>= 2;
        bits += 2;
    }
    if (field >= 0x0000000000000002ull) {  // 2^1
        bits += 1;
    }
    return bits;
}

// Error-free sum (Knuth): sum + error == a + b exactly, for any finite pair.
struct TwoSumResult {
    double sum;
    double error;
};

[[nodiscard]] ULPGRAD_HD inline TwoSumResult two_sum(double a, double b) noexcept {
    const double sum = a + b;
    const double virtual_b = sum - a;
    const double error = (a - (sum - virtual_b)) + (b - virtual_b);
    return TwoSumResult{sum, error};
}

// Position of a double on the total order of the non-NaN doubles, as an unsigned
// index: 0 at -inf, 0x7FF0000000000000 at either zero, 0xFFE0000000000000 at +inf.
// The span is 2^64 - 2^53 + 2 positions, so it fits in 64 unsigned bits and in no
// signed one; both zeros share an index, as the float32 key does.
[[nodiscard]] ULPGRAD_HD constexpr std::uint64_t monotone_key64(std::uint64_t bits) noexcept {
    const std::uint64_t magnitude = bits & 0x7FFFFFFFFFFFFFFFull;
    return (bits & 0x8000000000000000ull) != 0ull ? 0x7FF0000000000000ull - magnitude
                                                  : 0x7FF0000000000000ull + bits;
}

// Number of representable doubles strictly between a and b.
[[nodiscard]] ULPGRAD_HD inline std::uint64_t ulp_distance64(double a, double b) noexcept {
    const std::uint64_t first = monotone_key64(double_to_bit_pattern(a));
    const std::uint64_t second = monotone_key64(double_to_bit_pattern(b));
    return first > second ? first - second : second - first;
}

// y * 2^k, applied to the exponent field, rounding once on the subnormal grid.
// y must be non-negative and normal or zero: the exponent field is read without
// clearing the sign bit, which is the same contract as the float32 form.
[[nodiscard]] ULPGRAD_HD inline double scale_by_pow2(double y, int k) noexcept {
    const std::uint64_t iy = double_to_bit_pattern(y);
    const int e = static_cast<int>(iy >> 52) + k - 1023;
    if (e > 1023) {
        return bit_pattern_to_double(0x7FF0000000000000ull);  // overflow: +inf
    }
    if (e >= -1022) {
        return bit_pattern_to_double(iy + (static_cast<std::uint64_t>(k) << 52));
    }
    const int shift = -1022 - e;  // 1 .. 54
    if (shift > 53) {
        return 0.0;  // at most half the smallest subnormal
    }
    std::uint64_t m = (iy & 0x000FFFFFFFFFFFFFull) | 0x0010000000000000ull;  // explicit leading bit
    const std::uint64_t remainder = m & ((1ull << shift) - 1ull);
    const std::uint64_t half = 1ull << (shift - 1);
    m >>= shift;
    if (remainder > half || (remainder == half && (m & 1ull) != 0ull)) {
        ++m;
    }
    return bit_pattern_to_double(m);
}

}  // namespace detail
}  // namespace fp64
}  // namespace ulpgrad
