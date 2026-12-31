// SPDX-License-Identifier: MIT
#pragma once

#include <cmath>

#ifdef __CUDACC__
#define ULPGRAD_HD __host__ __device__
#elif defined(__HIP__) || defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
#define ULPGRAD_HD __attribute__((host)) __attribute__((device))
#else
#define ULPGRAD_HD
#endif

// Single-rounding fused multiply-add: a * b + c rounded once.
// __CUDA_ARCH__ (device pass only), not __CUDACC__ (the whole nvcc invocation).
#ifdef __CUDA_ARCH__
#define ULPGRAD_FMA(a, b, c) __fmaf_rn((a), (b), (c))
#elif defined(__HIP_DEVICE_COMPILE__) || defined(__SYCL_DEVICE_ONLY__)
#define ULPGRAD_FMA(a, b, c) __builtin_fmaf((a), (b), (c))
#else
#define ULPGRAD_FMA(a, b, c) std::fmaf((a), (b), (c))
#endif

// The same for the fp64 line: `std::fmaf` does not take a double, and the float
// form would silently demote the operands through the float overload.
#ifdef __CUDA_ARCH__
#define ULPGRAD_FMA64(a, b, c) __fma_rn((a), (b), (c))
#elif defined(__HIP_DEVICE_COMPILE__) || defined(__SYCL_DEVICE_ONLY__)
#define ULPGRAD_FMA64(a, b, c) __builtin_fma((a), (b), (c))
#else
#define ULPGRAD_FMA64(a, b, c) std::fma((a), (b), (c))
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define ULPGRAD_FORCE_INLINE __forceinline
#else
#define ULPGRAD_FORCE_INLINE inline __attribute__((always_inline))
#endif
