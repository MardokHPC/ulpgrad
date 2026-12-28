// SPDX-License-Identifier: MIT
// No alpaka code: alpaka is MPL-2.0 and is fetched at build time.
#pragma once

// Opt-in fp64 SIMD adapter: 29 unary functors of simd/math.hpp, lane by lane to ulpgrad::fp64::*.
// Returns alpaka::Simd<double, W, S> for any storage S; math_impl_fp64.h stays the scalar header.

#include <ulpgrad/alpaka/math_impl_fp64.h>

#include <alpaka/Simd.hpp>
#include <alpaka/simd/math.hpp>

#include <cstdint>

// Beats alpaka's ALPAKA_SIMD_MATH_UNARY_OP generic, which can call std:: on native storage.
namespace alpaka::math::internal {

template<std::uint32_t T_width, typename T_storage>
struct Abs::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::abs(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Sin::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::sin(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Acosh::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::acosh(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Asinh::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::asinh(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Sinh::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::sinh(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Atan::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::atan(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Trunc::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::trunc(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Isinf::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::isinf(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Isfinite::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::isfinite(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Atanh::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::atanh(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Tanh::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::tanh(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Cbrt::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::cbrt(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Ceil::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::ceil(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Round::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::round(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Lround::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::lround(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Llround::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::llround(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Exp::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::exp(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Sqrt::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::sqrt(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Cos::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::cos(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Cosh::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::cosh(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Erf::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::erf(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Floor::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::floor(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Log::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::log(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Log2::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::log2(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Log10::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::log10(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Tan::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::tan(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Acos::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::acos(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Asin::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::asin(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Isnan::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<double, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<double, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<double>(ulpgrad::fp64::isnan(arg[i]));
        return result;
    }
};

}  // namespace alpaka::math::internal
