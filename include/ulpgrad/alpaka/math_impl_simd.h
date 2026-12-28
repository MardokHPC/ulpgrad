// SPDX-License-Identifier: MIT
// No alpaka code: alpaka is MPL-2.0 and is fetched at build time.
#pragma once

// Opt-in SIMD adapter: 29 unary functors of alpaka's simd/math.hpp, lane by lane to ulpgrad::*.
// Returns alpaka::Simd<float, W, S> for any storage S; math_impl.h stays the scalar float header.

#include <ulpgrad/alpaka/math_impl.h>

#include <alpaka/Simd.hpp>
#include <alpaka/simd/math.hpp>

#include <cstdint>

// Beats alpaka's ALPAKA_SIMD_MATH_UNARY_OP generic, which can call std:: on native storage.
namespace alpaka::math::internal {

template<std::uint32_t T_width, typename T_storage>
struct Abs::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::abs(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Sin::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::sin(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Acosh::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::acosh(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Asinh::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::asinh(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Sinh::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::sinh(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Atan::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::atan(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Trunc::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::trunc(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Isinf::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::isinf(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Isfinite::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::isfinite(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Atanh::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::atanh(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Tanh::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::tanh(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Cbrt::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::cbrt(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Ceil::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::ceil(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Round::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::round(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Lround::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::lround(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Llround::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::llround(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Exp::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::exp(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Sqrt::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::sqrt(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Cos::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::cos(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Cosh::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::cosh(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Erf::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::erf(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Floor::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::floor(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Log::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::log(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Log2::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::log2(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Log10::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::log10(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Tan::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::tan(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Acos::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::acos(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Asin::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::asin(arg[i]));
        return result;
    }
};

template<std::uint32_t T_width, typename T_storage>
struct Isnan::Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>
{
    using UlpgradSimd = alpaka::Simd<float, T_width, T_storage>;
    using ulpgrad_adapter = void;

    ULPGRAD_HD auto operator()(ulpgrad::alpaka::MathImpl, UlpgradSimd const& arg) const noexcept
        -> UlpgradSimd
    {
        UlpgradSimd result;
        for(std::uint32_t i = 0u; i < T_width; ++i)
            result[i] = static_cast<float>(ulpgrad::isnan(arg[i]));
        return result;
    }
};

}  // namespace alpaka::math::internal
