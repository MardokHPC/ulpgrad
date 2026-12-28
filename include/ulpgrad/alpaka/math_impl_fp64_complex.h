// SPDX-License-Identifier: MIT
// No alpaka code: alpaka is MPL-2.0 and is fetched at build time.
#pragma once

// Opt-in adapter to alpaka 3 for the complex fp64 layer: the specializations of
// the internal functors dispatch to ulpgrad::fp64::*. math_impl_fp64.h stays the
// fp64 scalar header; this one includes it for the MathImpl tag and the C++20
// gate (through math_impl.h), and adds the complex fp64 half on top. The
// argument type is ulpgrad::fp64::complex, so Op<MathImpl, ulpgrad::fp64::complex>
// coexists with the float, double and complex ones: a consumer includes the
// headers it wants. alpaka::math::Complex is not used or specialized:
// ulpgrad::fp64::complex is the complex type. Pow claims (complex, complex) and
// the mixed forms with float and double, including cross-precision forms with
// ulpgrad::complex, promoted to double and dispatched to ulpgrad::fp64::pow.

#include <ulpgrad/alpaka/math_impl_fp64.h>

#include <ulpgrad/complex.h>
#include <ulpgrad/fp64/complex.h>

// One specialization per complex functor of alpaka's Complex.hpp (23 listed,
// the three Pow variants counting as one). Abs and Arg return double; SinCos
// writes both outputs; Pow takes two complex arguments or a complex and a real
// argument, including the cross-precision forms promoted to double.
namespace alpaka::math::internal {

template<>
struct Abs::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex const& z) const noexcept
        -> double
    {
        return ulpgrad::fp64::abs(z);
    }
};

template<>
struct Acos::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex const& z) const noexcept
        -> ulpgrad::fp64::complex
    {
        return ulpgrad::fp64::acos(z);
    }
};

template<>
struct Acosh::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex const& z) const noexcept
        -> ulpgrad::fp64::complex
    {
        return ulpgrad::fp64::acosh(z);
    }
};

template<>
struct Arg::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex const& z) const noexcept
        -> double
    {
        return ulpgrad::fp64::arg(z);
    }
};

template<>
struct Asin::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex const& z) const noexcept
        -> ulpgrad::fp64::complex
    {
        return ulpgrad::fp64::asin(z);
    }
};

template<>
struct Asinh::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex const& z) const noexcept
        -> ulpgrad::fp64::complex
    {
        return ulpgrad::fp64::asinh(z);
    }
};

template<>
struct Atan::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex const& z) const noexcept
        -> ulpgrad::fp64::complex
    {
        return ulpgrad::fp64::atan(z);
    }
};

template<>
struct Atanh::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex const& z) const noexcept
        -> ulpgrad::fp64::complex
    {
        return ulpgrad::fp64::atanh(z);
    }
};

template<>
struct Conj::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex const& z) const noexcept
        -> ulpgrad::fp64::complex
    {
        return ulpgrad::fp64::conj(z);
    }
};

template<>
struct Cos::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex const& z) const noexcept
        -> ulpgrad::fp64::complex
    {
        return ulpgrad::fp64::cos(z);
    }
};

template<>
struct Cosh::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex const& z) const noexcept
        -> ulpgrad::fp64::complex
    {
        return ulpgrad::fp64::cosh(z);
    }
};

template<>
struct Exp::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex const& z) const noexcept
        -> ulpgrad::fp64::complex
    {
        return ulpgrad::fp64::exp(z);
    }
};

template<>
struct Log::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex const& z) const noexcept
        -> ulpgrad::fp64::complex
    {
        return ulpgrad::fp64::log(z);
    }
};

template<>
struct Log2::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex const& z) const noexcept
        -> ulpgrad::fp64::complex
    {
        return ulpgrad::fp64::log2(z);
    }
};

template<>
struct Log10::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex const& z) const noexcept
        -> ulpgrad::fp64::complex
    {
        return ulpgrad::fp64::log10(z);
    }
};

template<>
struct Pow::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex, ulpgrad::fp64::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex const& base,
                               ulpgrad::fp64::complex const& exponent) const noexcept
        -> ulpgrad::fp64::complex
    {
        return ulpgrad::fp64::pow(base, exponent);
    }
};

template<>
struct Pow::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex const& base,
                               double const& exponent) const noexcept -> ulpgrad::fp64::complex
    {
        return ulpgrad::fp64::pow(base, ulpgrad::fp64::complex{exponent, 0.0});
    }
};

template<>
struct Pow::Op<ulpgrad::alpaka::MathImpl, double, ulpgrad::fp64::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& base,
                               ulpgrad::fp64::complex const& exponent) const noexcept
        -> ulpgrad::fp64::complex
    {
        return ulpgrad::fp64::pow(ulpgrad::fp64::complex{base, 0.0}, exponent);
    }
};

template<>
struct Pow::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex, double>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::complex const& base,
                               double const& exponent) const noexcept -> ulpgrad::fp64::complex
    {
        return ulpgrad::fp64::pow(
            ulpgrad::fp64::complex{static_cast<double>(base.re), static_cast<double>(base.im)},
            ulpgrad::fp64::complex{exponent, 0.0});
    }
};

template<>
struct Pow::Op<ulpgrad::alpaka::MathImpl, double, ulpgrad::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, double const& base,
                               ulpgrad::complex const& exponent) const noexcept
        -> ulpgrad::fp64::complex
    {
        return ulpgrad::fp64::pow(
            ulpgrad::fp64::complex{base, 0.0},
            ulpgrad::fp64::complex{static_cast<double>(exponent.re),
                                   static_cast<double>(exponent.im)});
    }
};

template<>
struct Pow::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex, float>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex const& base,
                               float const& exponent) const noexcept -> ulpgrad::fp64::complex
    {
        return ulpgrad::fp64::pow(base, ulpgrad::fp64::complex{static_cast<double>(exponent), 0.0});
    }
};

template<>
struct Pow::Op<ulpgrad::alpaka::MathImpl, float, ulpgrad::fp64::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, float const& base,
                               ulpgrad::fp64::complex const& exponent) const noexcept
        -> ulpgrad::fp64::complex
    {
        return ulpgrad::fp64::pow(ulpgrad::fp64::complex{static_cast<double>(base), 0.0}, exponent);
    }
};

template<>
struct Pow::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex, ulpgrad::fp64::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::complex const& base,
                               ulpgrad::fp64::complex const& exponent) const noexcept
        -> ulpgrad::fp64::complex
    {
        return ulpgrad::fp64::pow(
            ulpgrad::fp64::complex{static_cast<double>(base.re), static_cast<double>(base.im)},
            exponent);
    }
};

template<>
struct Pow::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex, ulpgrad::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex const& base,
                               ulpgrad::complex const& exponent) const noexcept
        -> ulpgrad::fp64::complex
    {
        return ulpgrad::fp64::pow(
            base,
            ulpgrad::fp64::complex{static_cast<double>(exponent.re),
                                   static_cast<double>(exponent.im)});
    }
};

template<>
struct Rsqrt::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex const& z) const noexcept
        -> ulpgrad::fp64::complex
    {
        return ulpgrad::fp64::rsqrt(z);
    }
};

template<>
struct Sin::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex const& z) const noexcept
        -> ulpgrad::fp64::complex
    {
        return ulpgrad::fp64::sin(z);
    }
};

template<>
struct Sinh::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex const& z) const noexcept
        -> ulpgrad::fp64::complex
    {
        return ulpgrad::fp64::sinh(z);
    }
};

template<>
struct SinCos::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex const& z,
                               ulpgrad::fp64::complex& resultSin,
                               ulpgrad::fp64::complex& resultCos) const noexcept -> void
    {
        ulpgrad::fp64::sincos(z, &resultSin, &resultCos);
    }
};

template<>
struct Sqrt::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex const& z) const noexcept
        -> ulpgrad::fp64::complex
    {
        return ulpgrad::fp64::sqrt(z);
    }
};

template<>
struct Tan::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex const& z) const noexcept
        -> ulpgrad::fp64::complex
    {
        return ulpgrad::fp64::tan(z);
    }
};

template<>
struct Tanh::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex const& z) const noexcept
        -> ulpgrad::fp64::complex
    {
        return ulpgrad::fp64::tanh(z);
    }
};

}  // namespace alpaka::math::internal
