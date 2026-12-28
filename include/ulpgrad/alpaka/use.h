// SPDX-License-Identifier: MIT
// No alpaka code: alpaka is MPL-2.0 and is fetched at build time.
#pragma once

// Opt-in switch: include before any alpaka header, in every translation unit of the program.
// Routes alpaka::math::* on float, double, both complex types and Simd to MathImpl.
// Without it nothing changes; mixing translation units with and without it violates the ODR.
// alpaka already specializes GetMathImpl::Op for Cuda, Hip and OneApi; Host is specialized
// below and those three get non-template getMathImpl overloads.

#include <ulpgrad/alpaka/math_impl.h>
#include <ulpgrad/alpaka/math_impl_complex.h>
#include <ulpgrad/alpaka/math_impl_fp64.h>
#include <ulpgrad/alpaka/math_impl_fp64_complex.h>
#include <ulpgrad/alpaka/math_impl_fp64_simd.h>
#include <ulpgrad/alpaka/math_impl_simd.h>

#include <alpaka/api/api.hpp>
#include <alpaka/api/trait.hpp>

namespace alpaka::trait {

template<>
struct GetMathImpl::Op<alpaka::api::Host>
{
    ULPGRAD_HD constexpr decltype(auto) operator()(alpaka::api::Host const) const
    {
        return ulpgrad::alpaka::MathImpl{};
    }
};

ULPGRAD_HD constexpr auto getMathImpl(alpaka::api::Cuda const) noexcept -> ulpgrad::alpaka::MathImpl
{
    return ulpgrad::alpaka::MathImpl{};
}

ULPGRAD_HD constexpr auto getMathImpl(alpaka::api::Hip const) noexcept -> ulpgrad::alpaka::MathImpl
{
    return ulpgrad::alpaka::MathImpl{};
}

ULPGRAD_HD constexpr auto getMathImpl(alpaka::api::OneApi const) noexcept -> ulpgrad::alpaka::MathImpl
{
    return ulpgrad::alpaka::MathImpl{};
}

}  // namespace alpaka::trait

#include <alpaka/alpaka.hpp>
