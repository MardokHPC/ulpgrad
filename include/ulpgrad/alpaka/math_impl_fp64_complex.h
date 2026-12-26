// SPDX-License-Identifier: MIT
// No alpaka code: alpaka is MPL-2.0 and is fetched at build time.
#pragma once

// Opt-in adapter to alpaka 3 for the complex fp64 layer: the specializations of
// the internal functors dispatch to ulpgrad::fp64::*. math_impl_fp64.h stays the
// fp64 scalar header; this one includes it for the MathImpl tag and the C++20
// gate (through math_impl.h), and adds the complex fp64 half on top. The
// argument type is ulpgrad::fp64::complex, so Op<MathImpl, ulpgrad::fp64::complex>
// coexists with the float, double and complex ones: a consumer includes the
// headers it wants. alpaka::math::Complex is left untouched; Pow claims only
// (complex, complex).

#include <ulpgrad/alpaka/math_impl_fp64.h>

#include <ulpgrad/fp64/complex.h>

// One specialization per complex functor of alpaka's Complex.hpp (23 listed,
// the three Pow variants counting as one). Abs and Arg return double; SinCos
// writes both outputs; Pow takes two complex arguments. The mixed Pow forms
// (complex, double) and (double, complex) are not claimed here.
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
