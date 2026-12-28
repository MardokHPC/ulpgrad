// SPDX-License-Identifier: MIT
// No alpaka code: alpaka is MPL-2.0 and is fetched at build time.
#pragma once

// Opt-in adapter to alpaka 3 for the complex layer: the complex specializations of
// the internal functors dispatch to ulpgrad::*. math_impl.h stays the float
// header; this one includes it for the MathImpl tag and the C++20 gate, and adds
// the complex half on top. alpaka's functors have no explicit complex
// specialization keyed on MathImpl, so Op<MathImpl, ulpgrad::complex> coexists
// with the float and double ones: a consumer includes the headers it wants.
// alpaka::math::Complex is not used or specialized: ulpgrad::complex is the
// complex type. Pow claims (complex, complex), (complex, float) and
// (float, complex); the double and cross-precision forms are in
// math_impl_fp64_complex.h.

#include <ulpgrad/alpaka/math_impl.h>

#include <ulpgrad/complex.h>

// One specialization per complex functor of alpaka's Complex.hpp (23 listed,
// the three Pow variants counting as one). Abs and Arg return float; SinCos
// writes both outputs; Pow takes two complex arguments, plus the two real
// float forms that stay in float32.
namespace alpaka::math::internal {

template<>
struct Abs::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::complex const& z) const noexcept -> float
    {
        return ulpgrad::abs(z);
    }
};

template<>
struct Acos::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::complex const& z) const noexcept
        -> ulpgrad::complex
    {
        return ulpgrad::acos(z);
    }
};

template<>
struct Acosh::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::complex const& z) const noexcept
        -> ulpgrad::complex
    {
        return ulpgrad::acosh(z);
    }
};

template<>
struct Arg::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::complex const& z) const noexcept -> float
    {
        return ulpgrad::arg(z);
    }
};

template<>
struct Asin::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::complex const& z) const noexcept
        -> ulpgrad::complex
    {
        return ulpgrad::asin(z);
    }
};

template<>
struct Asinh::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::complex const& z) const noexcept
        -> ulpgrad::complex
    {
        return ulpgrad::asinh(z);
    }
};

template<>
struct Atan::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::complex const& z) const noexcept
        -> ulpgrad::complex
    {
        return ulpgrad::atan(z);
    }
};

template<>
struct Atanh::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::complex const& z) const noexcept
        -> ulpgrad::complex
    {
        return ulpgrad::atanh(z);
    }
};

template<>
struct Conj::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::complex const& z) const noexcept
        -> ulpgrad::complex
    {
        return ulpgrad::conj(z);
    }
};

template<>
struct Cos::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::complex const& z) const noexcept
        -> ulpgrad::complex
    {
        return ulpgrad::cos(z);
    }
};

template<>
struct Cosh::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::complex const& z) const noexcept
        -> ulpgrad::complex
    {
        return ulpgrad::cosh(z);
    }
};

template<>
struct Exp::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::complex const& z) const noexcept
        -> ulpgrad::complex
    {
        return ulpgrad::exp(z);
    }
};

template<>
struct Log::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::complex const& z) const noexcept
        -> ulpgrad::complex
    {
        return ulpgrad::log(z);
    }
};

template<>
struct Log2::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::complex const& z) const noexcept
        -> ulpgrad::complex
    {
        return ulpgrad::log2(z);
    }
};

template<>
struct Log10::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::complex const& z) const noexcept
        -> ulpgrad::complex
    {
        return ulpgrad::log10(z);
    }
};

template<>
struct Pow::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex, ulpgrad::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::complex const& base,
                               ulpgrad::complex const& exponent) const noexcept -> ulpgrad::complex
    {
        return ulpgrad::pow(base, exponent);
    }
};

template<>
struct Pow::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex, float>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::complex const& base,
                               float const& exponent) const noexcept -> ulpgrad::complex
    {
        return ulpgrad::pow(base, ulpgrad::complex{exponent, 0.0f});
    }
};

template<>
struct Pow::Op<ulpgrad::alpaka::MathImpl, float, ulpgrad::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, float const& base,
                               ulpgrad::complex const& exponent) const noexcept -> ulpgrad::complex
    {
        return ulpgrad::pow(ulpgrad::complex{base, 0.0f}, exponent);
    }
};

template<>
struct Rsqrt::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::complex const& z) const noexcept
        -> ulpgrad::complex
    {
        return ulpgrad::rsqrt(z);
    }
};

template<>
struct Sin::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::complex const& z) const noexcept
        -> ulpgrad::complex
    {
        return ulpgrad::sin(z);
    }
};

template<>
struct Sinh::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::complex const& z) const noexcept
        -> ulpgrad::complex
    {
        return ulpgrad::sinh(z);
    }
};

template<>
struct SinCos::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::complex const& z,
                               ulpgrad::complex& resultSin, ulpgrad::complex& resultCos) const noexcept
        -> void
    {
        ulpgrad::sincos(z, &resultSin, &resultCos);
    }
};

template<>
struct Sqrt::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::complex const& z) const noexcept
        -> ulpgrad::complex
    {
        return ulpgrad::sqrt(z);
    }
};

template<>
struct Tan::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::complex const& z) const noexcept
        -> ulpgrad::complex
    {
        return ulpgrad::tan(z);
    }
};

template<>
struct Tanh::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>
{
    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, ulpgrad::complex const& z) const noexcept
        -> ulpgrad::complex
    {
        return ulpgrad::tanh(z);
    }
};

}  // namespace alpaka::math::internal
