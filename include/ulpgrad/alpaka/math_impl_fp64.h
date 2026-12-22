// SPDX-License-Identifier: MIT
// No alpaka code: alpaka is MPL-2.0 and is fetched at build time.
#pragma once

// Opt-in adapter to alpaka 3 for the fp64 line: the double specializations of the
// internal functors dispatch to ulpgrad::fp64::*. math_impl.h stays the float
// header; this one includes it for the MathImpl tag and the C++20 gate, and adds
// the double half on top. alpaka's functors at the pin are primary templates with
// no explicit double specialization of their own, so Op<MathImpl, double> and
// Op<MathImpl, float> coexist: a consumer includes one header or both.

#include <ulpgrad/alpaka/math_impl.h>

#include <ulpgrad/fp64/erf.h>
#include <ulpgrad/fp64/exp.h>
#include <ulpgrad/fp64/fma.h>
#include <ulpgrad/fp64/hyperbolic.h>
#include <ulpgrad/fp64/inverse_hyperbolic.h>
#include <ulpgrad/fp64/inverse_trig.h>
#include <ulpgrad/fp64/log.h>
#include <ulpgrad/fp64/minmax.h>
#include <ulpgrad/fp64/pow.h>
#include <ulpgrad/fp64/predicates.h>
#include <ulpgrad/fp64/remainder.h>
#include <ulpgrad/fp64/roots.h>
#include <ulpgrad/fp64/rounding.h>
#include <ulpgrad/fp64/rsqrt.h>
#include <ulpgrad/fp64/sign.h>
#include <ulpgrad/fp64/trig.h>

// One specialization per functor, for double: the thirty-nine functions of the
// fp64 line, every one alpaka has a functor for. Another argument type still
// falls through to the primary template, as on the float side.
namespace alpaka::math::internal {

template<>
struct Exp::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> double
    {
        return ulpgrad::fp64::exp(x);
    }
};

template<>
struct Log::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> double
    {
        return ulpgrad::fp64::log(x);
    }
};

template<>
struct Log2::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> double
    {
        return ulpgrad::fp64::log2(x);
    }
};

template<>
struct Rsqrt::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> double
    {
        return ulpgrad::fp64::rsqrt(x);
    }
};

template<>
struct Tanh::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> double
    {
        return ulpgrad::fp64::tanh(x);
    }
};

template<>
struct Erf::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> double
    {
        return ulpgrad::fp64::erf(x);
    }
};

template<>
struct Sin::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> double
    {
        return ulpgrad::fp64::sin(x);
    }
};

template<>
struct Cos::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> double
    {
        return ulpgrad::fp64::cos(x);
    }
};

template<>
struct SinCos::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(
        ulpgrad::alpaka::MathImpl,
        double const& x,
        double& resultSin,
        double& resultCos) const noexcept -> void
    {
        ulpgrad::fp64::sincos(x, &resultSin, &resultCos);
    }
};

template<>
struct Atan2::Op<ulpgrad::alpaka::MathImpl, double, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& y,
                               double const& x) const noexcept -> double
    {
        return ulpgrad::fp64::atan2(y, x);
    }
};

template<>
struct Asin::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> double
    {
        return ulpgrad::fp64::asin(x);
    }
};

template<>
struct Acos::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> double
    {
        return ulpgrad::fp64::acos(x);
    }
};

template<>
struct Pow::Op<ulpgrad::alpaka::MathImpl, double, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& base,
                               double const& exponent) const noexcept -> double
    {
        return ulpgrad::fp64::pow(base, exponent);
    }
};

template<>
struct Sqrt::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> double
    {
        return ulpgrad::fp64::sqrt(x);
    }
};

template<>
struct Cbrt::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> double
    {
        return ulpgrad::fp64::cbrt(x);
    }
};

template<>
struct Tan::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> double
    {
        return ulpgrad::fp64::tan(x);
    }
};

template<>
struct Atan::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> double
    {
        return ulpgrad::fp64::atan(x);
    }
};

template<>
struct Sinh::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> double
    {
        return ulpgrad::fp64::sinh(x);
    }
};

template<>
struct Cosh::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> double
    {
        return ulpgrad::fp64::cosh(x);
    }
};

template<>
struct Asinh::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> double
    {
        return ulpgrad::fp64::asinh(x);
    }
};

template<>
struct Acosh::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> double
    {
        return ulpgrad::fp64::acosh(x);
    }
};

template<>
struct Atanh::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> double
    {
        return ulpgrad::fp64::atanh(x);
    }
};

template<>
struct Log10::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> double
    {
        return ulpgrad::fp64::log10(x);
    }
};

template<>
struct Fmod::Op<ulpgrad::alpaka::MathImpl, double, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x,
                               double const& y) const noexcept -> double
    {
        return ulpgrad::fp64::fmod(x, y);
    }
};

template<>
struct Remainder::Op<ulpgrad::alpaka::MathImpl, double, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x,
                               double const& y) const noexcept -> double
    {
        return ulpgrad::fp64::remainder(x, y);
    }
};

template<>
struct Fma::Op<ulpgrad::alpaka::MathImpl, double, double, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x, double const& y,
                               double const& z) const noexcept -> double
    {
        return ulpgrad::fp64::fma(x, y, z);
    }
};

template<>
struct Abs::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> double
    {
        return ulpgrad::fp64::abs(x);
    }
};

template<>
struct Copysign::Op<ulpgrad::alpaka::MathImpl, double, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& mag,
                               double const& sgn) const noexcept -> double
    {
        return ulpgrad::fp64::copysign(mag, sgn);
    }
};

template<>
struct Ceil::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> double
    {
        return ulpgrad::fp64::ceil(x);
    }
};

template<>
struct Floor::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> double
    {
        return ulpgrad::fp64::floor(x);
    }
};

template<>
struct Trunc::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> double
    {
        return ulpgrad::fp64::trunc(x);
    }
};

template<>
struct Round::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> double
    {
        return ulpgrad::fp64::round(x);
    }
};

template<>
struct Lround::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> long
    {
        return ulpgrad::fp64::lround(x);
    }
};

template<>
struct Llround::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> long long
    {
        return ulpgrad::fp64::llround(x);
    }
};

template<>
struct Min::Op<ulpgrad::alpaka::MathImpl, double, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& a,
                               double const& b) const noexcept -> double
    {
        return ulpgrad::fp64::min(a, b);
    }
};

template<>
struct Max::Op<ulpgrad::alpaka::MathImpl, double, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& a,
                               double const& b) const noexcept -> double
    {
        return ulpgrad::fp64::max(a, b);
    }
};

template<>
struct Isnan::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> bool
    {
        return ulpgrad::fp64::isnan(x);
    }
};

template<>
struct Isinf::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> bool
    {
        return ulpgrad::fp64::isinf(x);
    }
};

template<>
struct Isfinite::Op<ulpgrad::alpaka::MathImpl, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& x) const noexcept -> bool
    {
        return ulpgrad::fp64::isfinite(x);
    }
};

}  // namespace alpaka::math::internal
