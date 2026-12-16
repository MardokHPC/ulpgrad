// SPDX-License-Identifier: MIT
// No alpaka code: alpaka is MPL-2.0 and is fetched at build time.
#pragma once

// Opt-in adapter to alpaka 3. Nothing in include/ulpgrad outside this directory
// includes it, and it is the only place allowed to include alpaka headers.
//
// What it does: ulpgrad::alpaka::MathImpl is a math implementation for alpaka's
// internal functors, so that Exp::Op<MathImpl, float> and friends resolve here.
// What it cannot do: redirect alpaka::math::exp(float), which asks
// alpaka::trait::getMathImpl(thisApi()) and therefore always gets StlMath on the
// host and CudaHipMath on a device; changing that means specializing a trait of
// alpaka on an api type of alpaka, which the contract forbids. A kernel that
// wants the ulpgrad bound calls ulpgrad::exp directly.

// alpaka 3 is C++20; MSVC leaves __cplusplus at 199711L unless /Zc:__cplusplus
// is set, so the language level is read from _MSVC_LANG there.
#if defined(_MSVC_LANG)
#    define ULPGRAD_ALPAKA_CXX_STANDARD _MSVC_LANG
#else
#    define ULPGRAD_ALPAKA_CXX_STANDARD __cplusplus
#endif
#if ULPGRAD_ALPAKA_CXX_STANDARD < 202002L
#    error "ulpgrad/alpaka/math_impl.h requires C++20, like alpaka 3"
#endif
#undef ULPGRAD_ALPAKA_CXX_STANDARD

#include <ulpgrad/config.h>
#include <ulpgrad/erf.h>
#include <ulpgrad/exp.h>
#include <ulpgrad/inverse_trig.h>
#include <ulpgrad/log.h>
#include <ulpgrad/pow.h>
#include <ulpgrad/rsqrt.h>
#include <ulpgrad/tanh.h>
#include <ulpgrad/trig.h>

#include <alpaka/math/internal/math.hpp>

namespace ulpgrad::alpaka {

// Tag only: alpaka's functors take the implementation by value and ignore it.
struct MathImpl
{
};

inline constexpr MathImpl mathImpl{};

}  // namespace ulpgrad::alpaka

// One specialization per functor alpaka actually has. Only float is claimed:
// every other argument type falls back to the primary template, which is the
// unqualified call (global exp, log, ...) and keeps its previous behaviour.
// ULPGRAD_HD, not a bare operator(): nvcc leaves an unannotated member function
// host-only, and the functor is called from inside a kernel.
namespace alpaka::math::internal {

template<>
struct Exp::Op<ulpgrad::alpaka::MathImpl, float>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, float const& x) const noexcept -> float
    {
        return ulpgrad::exp(x);
    }
};

template<>
struct Log::Op<ulpgrad::alpaka::MathImpl, float>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, float const& x) const noexcept -> float
    {
        return ulpgrad::log(x);
    }
};

template<>
struct Log2::Op<ulpgrad::alpaka::MathImpl, float>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, float const& x) const noexcept -> float
    {
        return ulpgrad::log2(x);
    }
};

template<>
struct Rsqrt::Op<ulpgrad::alpaka::MathImpl, float>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, float const& x) const noexcept -> float
    {
        return ulpgrad::rsqrt(x);
    }
};

template<>
struct Tanh::Op<ulpgrad::alpaka::MathImpl, float>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, float const& x) const noexcept -> float
    {
        return ulpgrad::tanh(x);
    }
};

template<>
struct Erf::Op<ulpgrad::alpaka::MathImpl, float>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, float const& x) const noexcept -> float
    {
        return ulpgrad::erf(x);
    }
};

template<>
struct Sin::Op<ulpgrad::alpaka::MathImpl, float>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, float const& x) const noexcept -> float
    {
        return ulpgrad::sin(x);
    }
};

template<>
struct Cos::Op<ulpgrad::alpaka::MathImpl, float>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, float const& x) const noexcept -> float
    {
        return ulpgrad::cos(x);
    }
};

template<>
struct SinCos::Op<ulpgrad::alpaka::MathImpl, float>
{
    ULPGRAD_HD auto operator()(
        ulpgrad::alpaka::MathImpl,
        float const& x,
        float& resultSin,
        float& resultCos) const noexcept -> void
    {
        ulpgrad::sincos(x, &resultSin, &resultCos);
    }
};

template<>
struct Atan2::Op<ulpgrad::alpaka::MathImpl, float, float>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, float const& y, float const& x) const noexcept
        -> float
    {
        return ulpgrad::atan2(y, x);
    }
};

template<>
struct Asin::Op<ulpgrad::alpaka::MathImpl, float>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, float const& x) const noexcept -> float
    {
        return ulpgrad::asin(x);
    }
};

template<>
struct Acos::Op<ulpgrad::alpaka::MathImpl, float>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, float const& x) const noexcept -> float
    {
        return ulpgrad::acos(x);
    }
};

template<>
struct Pow::Op<ulpgrad::alpaka::MathImpl, float, float>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, float const& base, float const& exponent) const noexcept
        -> float
    {
        return ulpgrad::pow(base, exponent);
    }
};

}  // namespace alpaka::math::internal
