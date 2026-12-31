// Switch check: normal alpaka::math::* calls on a translation unit that includes
// <ulpgrad/alpaka/use.h> must dispatch to the ulpgrad adapters.
//
// Eight small kernels test representative calls of every category (float,
// double, mixed float/double real, ulpgrad::complex, ulpgrad::fp64::complex,
// mixed complex Pow, Simd<float,4>, Simd<double,4>) through the public
// alpaka::math::* functions and compare each result bit for bit with the direct
// ulpgrad call. The 212 specializations themselves are wired one by one in the
// original target (126 counters: 124 specializations plus 2 ADL probes) and in
// ulpgrad_alpaka_extras (88 counters); this target proves the switch routing on
// all six argument categories.

#include <ulpgrad/alpaka/use.h>

#include <alpaka/alpaka.hpp>

#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#undef printf  // alpaka's SYCL header defines printf as a device macro; host output uses std::printf

namespace {

static_assert(std::is_same_v<decltype(alpaka::trait::getMathImpl(alpaka::api::Host{})),
                             ulpgrad::alpaka::MathImpl>);
static_assert(std::is_same_v<decltype(alpaka::trait::getMathImpl(alpaka::api::Cuda{})),
                             ulpgrad::alpaka::MathImpl>);
static_assert(std::is_same_v<decltype(alpaka::trait::getMathImpl(alpaka::api::Hip{})),
                             ulpgrad::alpaka::MathImpl>);
static_assert(std::is_same_v<decltype(alpaka::trait::getMathImpl(alpaka::api::OneApi{})),
                             ulpgrad::alpaka::MathImpl>);

constexpr std::uint32_t kCount = 8;
constexpr std::uint32_t kLanes = 4;
constexpr std::uint32_t kGroups = 8;

constexpr std::uint32_t kGroupChecks[kGroups] = {22, 22, 10, 13, 13, 10, 12, 12};
constexpr char const* const kGroupLabels[kGroups] = {
    "float scalar (representative functors)",
    "double scalar (representative functors)",
    "mixed float/double real (representative specializations)",
    "ulpgrad::complex (representative functors)",
    "ulpgrad::fp64::complex (representative functors)",
    "mixed complex Pow (all 10 forms)",
    "Simd<float,4> (representative functors)",
    "Simd<double,4> (representative functors)"};

using SimdFloat = alpaka::Simd<float, kLanes>;
using SimdDouble = alpaka::Simd<double, kLanes>;

ULPGRAD_HD inline auto same_value(float a, float b) -> bool
{
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

ULPGRAD_HD inline auto same_value(double a, double b) -> bool
{
    return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
}

ULPGRAD_HD inline auto same_value(long a, long b) -> bool
{
    return a == b;
}

ULPGRAD_HD inline auto same_value(long long a, long long b) -> bool
{
    return a == b;
}

ULPGRAD_HD inline auto same_value(bool a, bool b) -> bool
{
    return a == b;
}

ULPGRAD_HD inline auto same_value(ulpgrad::complex a, ulpgrad::complex b) -> bool
{
    return same_value(a.re, b.re) && same_value(a.im, b.im);
}

ULPGRAD_HD inline auto same_value(ulpgrad::fp64::complex a, ulpgrad::fp64::complex b) -> bool
{
    return same_value(a.re, b.re) && same_value(a.im, b.im);
}

#define ULPGRAD_SWITCH_UNARY(COUNT, NS, NAME, VAR)                                                 \
    do                                                                                             \
    {                                                                                              \
        if(same_value(alpaka::math::NAME(VAR), NS::NAME(VAR)))                                     \
            ++COUNT;                                                                               \
    } while(0)

#define ULPGRAD_SWITCH_BINARY(COUNT, NS, NAME, A, B)                                               \
    do                                                                                             \
    {                                                                                              \
        if(same_value(alpaka::math::NAME(A, B), NS::NAME(A, B)))                                   \
            ++COUNT;                                                                               \
    } while(0)

#define ULPGRAD_SWITCH_FMA(COUNT, NS, A, B, C)                                                     \
    do                                                                                             \
    {                                                                                              \
        if(same_value(alpaka::math::fma(A, B, C), NS::fma(A, B, C)))                               \
            ++COUNT;                                                                               \
    } while(0)

struct FloatSwitchKernel
{
    template<typename T_Acc>
    ALPAKA_FN_ACC void operator()(
        T_Acc const& acc,
        alpaka::concepts::IDataSource auto const& inFloat,
        alpaka::concepts::IDataSource auto const& inFloatY,
        alpaka::concepts::IMdSpan auto out,
        std::uint32_t size) const
    {
        for(auto [i] :
            alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::threadsInGrid, alpaka::IdxRange{size}))
        {
            float const xf = inFloat[i];
            float const yf = inFloatY[i];
            std::uint32_t count = 0u;

            ULPGRAD_SWITCH_UNARY(count, ulpgrad, exp, xf);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad, log, xf);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad, sin, xf);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad, cos, xf);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad, sqrt, xf);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad, erf, xf);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad, tanh, xf);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad, rsqrt, xf);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad, log2, xf);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad, round, xf);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad, lround, xf);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad, llround, xf);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad, isnan, xf);
            ULPGRAD_SWITCH_BINARY(count, ulpgrad, atan2, xf, yf);
            ULPGRAD_SWITCH_BINARY(count, ulpgrad, pow, xf, yf);
            ULPGRAD_SWITCH_BINARY(count, ulpgrad, fmod, xf, yf);
            ULPGRAD_SWITCH_BINARY(count, ulpgrad, remainder, xf, yf);
            ULPGRAD_SWITCH_BINARY(count, ulpgrad, copysign, xf, yf);
            ULPGRAD_SWITCH_BINARY(count, ulpgrad, min, xf, yf);
            ULPGRAD_SWITCH_BINARY(count, ulpgrad, max, xf, yf);
            {
                float s = 0.0f;
                float c = 0.0f;
                float es = 0.0f;
                float ec = 0.0f;
                alpaka::math::sincos(xf, s, c);
                ulpgrad::sincos(xf, &es, &ec);
                if(same_value(s, es) && same_value(c, ec))
                    ++count;
            }
            ULPGRAD_SWITCH_FMA(count, ulpgrad, xf, yf, xf);
            out[i * kGroups + 0u] = count;
        }
    }
};

struct DoubleSwitchKernel
{
    template<typename T_Acc>
    ALPAKA_FN_ACC void operator()(
        T_Acc const& acc,
        alpaka::concepts::IDataSource auto const& inDouble,
        alpaka::concepts::IDataSource auto const& inDoubleY,
        alpaka::concepts::IMdSpan auto out,
        std::uint32_t size) const
    {
        for(auto [i] :
            alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::threadsInGrid, alpaka::IdxRange{size}))
        {
            double const xd = inDouble[i];
            double const yd = inDoubleY[i];
            std::uint32_t count = 0u;

            ULPGRAD_SWITCH_UNARY(count, ulpgrad::fp64, exp, xd);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad::fp64, log, xd);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad::fp64, sin, xd);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad::fp64, cos, xd);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad::fp64, sqrt, xd);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad::fp64, erf, xd);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad::fp64, tanh, xd);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad::fp64, rsqrt, xd);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad::fp64, log2, xd);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad::fp64, round, xd);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad::fp64, lround, xd);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad::fp64, llround, xd);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad::fp64, isnan, xd);
            ULPGRAD_SWITCH_BINARY(count, ulpgrad::fp64, atan2, xd, yd);
            ULPGRAD_SWITCH_BINARY(count, ulpgrad::fp64, pow, xd, yd);
            ULPGRAD_SWITCH_BINARY(count, ulpgrad::fp64, fmod, xd, yd);
            ULPGRAD_SWITCH_BINARY(count, ulpgrad::fp64, remainder, xd, yd);
            ULPGRAD_SWITCH_BINARY(count, ulpgrad::fp64, copysign, xd, yd);
            ULPGRAD_SWITCH_BINARY(count, ulpgrad::fp64, min, xd, yd);
            ULPGRAD_SWITCH_BINARY(count, ulpgrad::fp64, max, xd, yd);
            {
                double s = 0.0;
                double c = 0.0;
                double es = 0.0;
                double ec = 0.0;
                alpaka::math::sincos(xd, s, c);
                ulpgrad::fp64::sincos(xd, &es, &ec);
                if(same_value(s, es) && same_value(c, ec))
                    ++count;
            }
            ULPGRAD_SWITCH_FMA(count, ulpgrad::fp64, xd, yd, xd);
            out[i * kGroups + 1u] = count;
        }
    }
};

#define ULPGRAD_SWITCH_MIXED_BINARY(COUNT, NAME, A, B)                                             \
    do                                                                                             \
    {                                                                                              \
        auto const r = alpaka::math::NAME(A, B);                                                   \
        double const e = ulpgrad::fp64::NAME(static_cast<double>(A), static_cast<double>(B));      \
        if(same_value(r, e))                                                                       \
            ++COUNT;                                                                               \
    } while(0)

#define ULPGRAD_SWITCH_MIXED_FMA(COUNT, A, B, C)                                                   \
    do                                                                                             \
    {                                                                                              \
        auto const r = alpaka::math::fma(A, B, C);                                                 \
        double const e = ulpgrad::fp64::fma(static_cast<double>(A), static_cast<double>(B),        \
                                            static_cast<double>(C));                               \
        if(same_value(r, e))                                                                       \
            ++COUNT;                                                                               \
    } while(0)

struct MixedRealSwitchKernel
{
    template<typename T_Acc>
    ALPAKA_FN_ACC void operator()(
        T_Acc const& acc,
        alpaka::concepts::IDataSource auto const& inFloat,
        alpaka::concepts::IDataSource auto const& inFloatY,
        alpaka::concepts::IDataSource auto const& inDouble,
        alpaka::concepts::IDataSource auto const& inDoubleY,
        alpaka::concepts::IMdSpan auto out,
        std::uint32_t size) const
    {
        for(auto [i] :
            alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::threadsInGrid, alpaka::IdxRange{size}))
        {
            float const xf = inFloat[i];
            float const yf = inFloatY[i];
            double const xd = inDouble[i];
            double const yd = inDoubleY[i];
            std::uint32_t count = 0u;

            ULPGRAD_SWITCH_MIXED_BINARY(count, atan2, xf, yd);
            ULPGRAD_SWITCH_MIXED_BINARY(count, atan2, xd, yf);
            ULPGRAD_SWITCH_MIXED_BINARY(count, pow, xf, yd);
            ULPGRAD_SWITCH_MIXED_BINARY(count, pow, xd, yf);
            ULPGRAD_SWITCH_MIXED_BINARY(count, fmod, xf, yd);
            ULPGRAD_SWITCH_MIXED_BINARY(count, remainder, xd, yf);
            ULPGRAD_SWITCH_MIXED_BINARY(count, copysign, xf, yd);
            ULPGRAD_SWITCH_MIXED_BINARY(count, min, xd, yf);
            ULPGRAD_SWITCH_MIXED_BINARY(count, max, xf, yd);
            ULPGRAD_SWITCH_MIXED_FMA(count, xf, yd, yf);
            out[i * kGroups + 2u] = count;
        }
    }
};

struct ComplexSwitchKernel
{
    template<typename T_Acc>
    ALPAKA_FN_ACC void operator()(
        T_Acc const& acc,
        alpaka::concepts::IDataSource auto const& inFloat,
        alpaka::concepts::IDataSource auto const& inFloatY,
        alpaka::concepts::IMdSpan auto out,
        std::uint32_t size) const
    {
        for(auto [i] :
            alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::threadsInGrid, alpaka::IdxRange{size}))
        {
            float const xf = inFloat[i];
            float const yf = inFloatY[i];
            ulpgrad::complex const zf{xf, yf};
            ulpgrad::complex const wf{yf, xf};
            std::uint32_t count = 0u;

            ULPGRAD_SWITCH_UNARY(count, ulpgrad, exp, zf);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad, log, zf);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad, sin, zf);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad, cos, zf);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad, sqrt, zf);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad, rsqrt, zf);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad, conj, zf);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad, abs, zf);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad, arg, zf);
            ULPGRAD_SWITCH_BINARY(count, ulpgrad, pow, zf, wf);
            {
                auto const r = alpaka::math::pow(zf, xf);
                auto const e = ulpgrad::pow(zf, ulpgrad::complex{xf, 0.0f});
                if(same_value(r, e))
                    ++count;
            }
            {
                auto const r = alpaka::math::pow(xf, zf);
                auto const e = ulpgrad::pow(ulpgrad::complex{xf, 0.0f}, zf);
                if(same_value(r, e))
                    ++count;
            }
            {
                ulpgrad::complex s{0.0f, 0.0f};
                ulpgrad::complex c{0.0f, 0.0f};
                ulpgrad::complex es{0.0f, 0.0f};
                ulpgrad::complex ec{0.0f, 0.0f};
                alpaka::math::sincos(zf, s, c);
                ulpgrad::sincos(zf, &es, &ec);
                if(same_value(s, es) && same_value(c, ec))
                    ++count;
            }
            out[i * kGroups + 3u] = count;
        }
    }
};

struct Fp64ComplexSwitchKernel
{
    template<typename T_Acc>
    ALPAKA_FN_ACC void operator()(
        T_Acc const& acc,
        alpaka::concepts::IDataSource auto const& inDouble,
        alpaka::concepts::IDataSource auto const& inDoubleY,
        alpaka::concepts::IMdSpan auto out,
        std::uint32_t size) const
    {
        for(auto [i] :
            alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::threadsInGrid, alpaka::IdxRange{size}))
        {
            double const xd = inDouble[i];
            double const yd = inDoubleY[i];
            ulpgrad::fp64::complex const zc{xd, yd};
            ulpgrad::fp64::complex const wc{yd, xd};
            std::uint32_t count = 0u;

            ULPGRAD_SWITCH_UNARY(count, ulpgrad::fp64, exp, zc);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad::fp64, log, zc);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad::fp64, sin, zc);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad::fp64, cos, zc);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad::fp64, sqrt, zc);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad::fp64, rsqrt, zc);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad::fp64, conj, zc);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad::fp64, abs, zc);
            ULPGRAD_SWITCH_UNARY(count, ulpgrad::fp64, arg, zc);
            ULPGRAD_SWITCH_BINARY(count, ulpgrad::fp64, pow, zc, wc);
            {
                auto const r = alpaka::math::pow(zc, xd);
                auto const e = ulpgrad::fp64::pow(zc, ulpgrad::fp64::complex{xd, 0.0});
                if(same_value(r, e))
                    ++count;
            }
            {
                auto const r = alpaka::math::pow(xd, zc);
                auto const e = ulpgrad::fp64::pow(ulpgrad::fp64::complex{xd, 0.0}, zc);
                if(same_value(r, e))
                    ++count;
            }
            {
                ulpgrad::fp64::complex s{0.0, 0.0};
                ulpgrad::fp64::complex c{0.0, 0.0};
                ulpgrad::fp64::complex es{0.0, 0.0};
                ulpgrad::fp64::complex ec{0.0, 0.0};
                alpaka::math::sincos(zc, s, c);
                ulpgrad::fp64::sincos(zc, &es, &ec);
                if(same_value(s, es) && same_value(c, ec))
                    ++count;
            }
            out[i * kGroups + 4u] = count;
        }
    }
};

struct MixedComplexSwitchKernel
{
    template<typename T_Acc>
    ALPAKA_FN_ACC void operator()(
        T_Acc const& acc,
        alpaka::concepts::IDataSource auto const& inFloat,
        alpaka::concepts::IDataSource auto const& inFloatY,
        alpaka::concepts::IDataSource auto const& inDouble,
        alpaka::concepts::IDataSource auto const& inDoubleY,
        alpaka::concepts::IMdSpan auto out,
        std::uint32_t size) const
    {
        for(auto [i] :
            alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::threadsInGrid, alpaka::IdxRange{size}))
        {
            float const xf = inFloat[i];
            float const yf = inFloatY[i];
            double const xd = inDouble[i];
            double const yd = inDoubleY[i];
            ulpgrad::complex const zf{xf, yf};
            ulpgrad::fp64::complex const zc{xd, yd};
            ulpgrad::fp64::complex const zf64{
                static_cast<double>(zf.re), static_cast<double>(zf.im)};
            std::uint32_t count = 0u;

            {
                auto const r = alpaka::math::pow(zf, xf);
                auto const e = ulpgrad::pow(zf, ulpgrad::complex{xf, 0.0f});
                if(same_value(r, e))
                    ++count;
            }
            {
                auto const r = alpaka::math::pow(xf, zf);
                auto const e = ulpgrad::pow(ulpgrad::complex{xf, 0.0f}, zf);
                if(same_value(r, e))
                    ++count;
            }
            {
                auto const r = alpaka::math::pow(zc, xd);
                auto const e = ulpgrad::fp64::pow(zc, ulpgrad::fp64::complex{xd, 0.0});
                if(same_value(r, e))
                    ++count;
            }
            {
                auto const r = alpaka::math::pow(xd, zc);
                auto const e = ulpgrad::fp64::pow(ulpgrad::fp64::complex{xd, 0.0}, zc);
                if(same_value(r, e))
                    ++count;
            }
            {
                auto const r = alpaka::math::pow(zf, xd);
                auto const e = ulpgrad::fp64::pow(zf64, ulpgrad::fp64::complex{xd, 0.0});
                if(same_value(r, e))
                    ++count;
            }
            {
                auto const r = alpaka::math::pow(xd, zf);
                auto const e = ulpgrad::fp64::pow(ulpgrad::fp64::complex{xd, 0.0}, zf64);
                if(same_value(r, e))
                    ++count;
            }
            {
                auto const r = alpaka::math::pow(zc, xf);
                auto const e = ulpgrad::fp64::pow(
                    zc, ulpgrad::fp64::complex{static_cast<double>(xf), 0.0});
                if(same_value(r, e))
                    ++count;
            }
            {
                auto const r = alpaka::math::pow(xf, zc);
                auto const e = ulpgrad::fp64::pow(
                    ulpgrad::fp64::complex{static_cast<double>(xf), 0.0}, zc);
                if(same_value(r, e))
                    ++count;
            }
            {
                auto const r = alpaka::math::pow(zf, zc);
                auto const e = ulpgrad::fp64::pow(zf64, zc);
                if(same_value(r, e))
                    ++count;
            }
            {
                auto const r = alpaka::math::pow(zc, zf);
                auto const e = ulpgrad::fp64::pow(zc, zf64);
                if(same_value(r, e))
                    ++count;
            }
            out[i * kGroups + 5u] = count;
        }
    }
};

struct SimdFloatSwitchKernel
{
    template<typename T_Acc>
    ALPAKA_FN_ACC void operator()(
        T_Acc const& acc,
        alpaka::concepts::IDataSource auto const& inFloat,
        alpaka::concepts::IDataSource auto const& inFloatY,
        alpaka::concepts::IMdSpan auto out,
        std::uint32_t size) const
    {
        for(auto [i] :
            alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::threadsInGrid, alpaka::IdxRange{size}))
        {
            float const xf = inFloat[i];
            float const yf = inFloatY[i];
            float const fv[kLanes] = {xf, yf, xf + 1.0f, yf - 1.0f};
            SimdFloat const sf{fv[0], fv[1], fv[2], fv[3]};
            std::uint32_t count = 0u;


#define ULPGRAD_SWITCH_SIMD(COUNT, NS, FUNC, SIMD_VAR, ARR, TYPE)                                  \
    do                                                                                             \
    {                                                                                              \
        auto const r = alpaka::math::FUNC(SIMD_VAR);                                              \
        bool ok = true;                                                                            \
        for(std::uint32_t lane = 0u; lane < kLanes; ++lane)                                        \
            ok = ok                                                                                \
                 && same_value(static_cast<TYPE>(r[lane]),                                         \
                               static_cast<TYPE>(NS::FUNC(ARR[lane])));                            \
        if(ok)                                                                                     \
            ++COUNT;                                                                               \
    } while(0)

            ULPGRAD_SWITCH_SIMD(count, ulpgrad, abs, sf, fv, float);
            ULPGRAD_SWITCH_SIMD(count, ulpgrad, sin, sf, fv, float);
            ULPGRAD_SWITCH_SIMD(count, ulpgrad, exp, sf, fv, float);
            ULPGRAD_SWITCH_SIMD(count, ulpgrad, log, sf, fv, float);
            ULPGRAD_SWITCH_SIMD(count, ulpgrad, sqrt, sf, fv, float);
            ULPGRAD_SWITCH_SIMD(count, ulpgrad, erf, sf, fv, float);
            ULPGRAD_SWITCH_SIMD(count, ulpgrad, cbrt, sf, fv, float);
            ULPGRAD_SWITCH_SIMD(count, ulpgrad, tanh, sf, fv, float);
            ULPGRAD_SWITCH_SIMD(count, ulpgrad, lround, sf, fv, float);
            ULPGRAD_SWITCH_SIMD(count, ulpgrad, llround, sf, fv, float);
            ULPGRAD_SWITCH_SIMD(count, ulpgrad, isnan, sf, fv, float);
            ULPGRAD_SWITCH_SIMD(count, ulpgrad, isfinite, sf, fv, float);
            out[i * kGroups + 6u] = count;
        }
    }
};

struct SimdDoubleSwitchKernel
{
    template<typename T_Acc>
    ALPAKA_FN_ACC void operator()(
        T_Acc const& acc,
        alpaka::concepts::IDataSource auto const& inDouble,
        alpaka::concepts::IDataSource auto const& inDoubleY,
        alpaka::concepts::IMdSpan auto out,
        std::uint32_t size) const
    {
        for(auto [i] :
            alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::threadsInGrid, alpaka::IdxRange{size}))
        {
            double const xd = inDouble[i];
            double const yd = inDoubleY[i];
            double const dv[kLanes] = {xd, yd, xd + 1.0, yd - 1.0};
            SimdDouble const sd{dv[0], dv[1], dv[2], dv[3]};
            std::uint32_t count = 0u;

            ULPGRAD_SWITCH_SIMD(count, ulpgrad::fp64, abs, sd, dv, double);
            ULPGRAD_SWITCH_SIMD(count, ulpgrad::fp64, sin, sd, dv, double);
            ULPGRAD_SWITCH_SIMD(count, ulpgrad::fp64, exp, sd, dv, double);
            ULPGRAD_SWITCH_SIMD(count, ulpgrad::fp64, log, sd, dv, double);
            ULPGRAD_SWITCH_SIMD(count, ulpgrad::fp64, sqrt, sd, dv, double);
            ULPGRAD_SWITCH_SIMD(count, ulpgrad::fp64, erf, sd, dv, double);
            ULPGRAD_SWITCH_SIMD(count, ulpgrad::fp64, cbrt, sd, dv, double);
            ULPGRAD_SWITCH_SIMD(count, ulpgrad::fp64, tanh, sd, dv, double);
            ULPGRAD_SWITCH_SIMD(count, ulpgrad::fp64, lround, sd, dv, double);
            ULPGRAD_SWITCH_SIMD(count, ulpgrad::fp64, llround, sd, dv, double);
            ULPGRAD_SWITCH_SIMD(count, ulpgrad::fp64, isnan, sd, dv, double);
            ULPGRAD_SWITCH_SIMD(count, ulpgrad::fp64, isfinite, sd, dv, double);
            out[i * kGroups + 7u] = count;
        }
    }
};

#undef ULPGRAD_SWITCH_SIMD
#undef ULPGRAD_SWITCH_MIXED_FMA
#undef ULPGRAD_SWITCH_MIXED_BINARY
#undef ULPGRAD_SWITCH_FMA
#undef ULPGRAD_SWITCH_BINARY
#undef ULPGRAD_SWITCH_UNARY

auto run(auto const deviceSpec, auto const computeExec) -> int
{
    using namespace alpaka;

    auto deviceSelector = onHost::makeDeviceSelector(deviceSpec);
    if(!deviceSelector.isAvailable())
        return EXIT_SUCCESS;

    onHost::Device device = deviceSelector.makeDevice(0);
    onHost::Queue queue = device.makeQueue();

    auto xH = onHost::allocHost<float>(kCount);
    auto yH = onHost::allocHostLike(xH);
    auto x64H = onHost::allocHost<double>(kCount);
    auto y64H = onHost::allocHostLike(x64H);
    auto outH = onHost::allocHost<std::uint32_t>(kCount * kGroups);

    float const xs[kCount] = {-3.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f, 10.0f};
    float const ys[kCount] = {2.0f, -1.5f, 0.5f, 0.25f, 2.5f, 1.0f, 0.25f, -2.0f};
    double const xs64[kCount] = {-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 10.0};
    double const ys64[kCount] = {2.0, -1.5, 0.5, 0.25, 2.5, 1.0, 0.25, -2.0};
    for(std::uint32_t i = 0; i < kCount; ++i)
    {
        xH[i] = xs[i];
        yH[i] = ys[i];
        x64H[i] = xs64[i];
        y64H[i] = ys64[i];
    }

    auto xD = onHost::allocLike(device, xH);
    auto yD = onHost::allocLike(device, xH);
    auto x64D = onHost::allocLike(device, x64H);
    auto y64D = onHost::allocLike(device, x64H);
    auto outD = onHost::allocLike(device, outH);
    onHost::memcpy(queue, xD, xH);
    onHost::memcpy(queue, yD, yH);
    onHost::memcpy(queue, x64D, x64H);
    onHost::memcpy(queue, y64D, y64H);

    auto const frameSpec = onHost::FrameSpec{kCount, 1u, computeExec};
    queue.enqueue(frameSpec, FloatSwitchKernel{}, xD, yD, outD, kCount);
    queue.enqueue(frameSpec, DoubleSwitchKernel{}, x64D, y64D, outD, kCount);
    queue.enqueue(frameSpec, MixedRealSwitchKernel{}, xD, yD, x64D, y64D, outD, kCount);
    queue.enqueue(frameSpec, ComplexSwitchKernel{}, xD, yD, outD, kCount);
    queue.enqueue(frameSpec, Fp64ComplexSwitchKernel{}, x64D, y64D, outD, kCount);
    queue.enqueue(frameSpec, MixedComplexSwitchKernel{}, xD, yD, x64D, y64D, outD, kCount);
    queue.enqueue(frameSpec, SimdFloatSwitchKernel{}, xD, yD, outD, kCount);
    queue.enqueue(frameSpec, SimdDoubleSwitchKernel{}, x64D, y64D, outD, kCount);
    onHost::memcpy(queue, outH, outD);
    onHost::wait(queue);

    std::printf(
        "\nbackend: api %s, device %s, executor %s\n",
        deviceSpec.getApi().getName().c_str(),
        deviceSpec.getDeviceKind().getName().c_str(),
        onHost::demangledName(computeExec).c_str());

    bool allAgree = true;
    std::uint64_t total = 0;
    std::uint64_t totalExpected = 0;
    std::printf("\nswitch wiring on the device, %u points\n", kCount);
    for(std::uint32_t g = 0u; g < kGroups; ++g)
    {
        std::uint32_t const expected = kCount * kGroupChecks[g];
        std::uint32_t sum = 0u;
        for(std::uint32_t i = 0u; i < kCount; ++i)
            sum += outH[i * kGroups + g];
        std::printf("  %s : %u/%u\n", kGroupLabels[g], sum, expected);
        allAgree = allAgree && sum == expected;
        total += sum;
        totalExpected += expected;
    }
    std::printf(
        "  all alpaka::math::* call checks : %llu/%llu\n",
        static_cast<unsigned long long>(total),
        static_cast<unsigned long long>(totalExpected));
    return allAgree ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace

auto main() -> int
{
    using namespace alpaka;

    int failures = 0;
    auto const status = onHost::executeForEach(
        [&](alpaka::concepts::BackendSpec auto const& backend)
        {
            auto const deviceSpec = alpaka::onHost::DeviceSpec{backend};
            auto deviceSelector = onHost::makeDeviceSelector(deviceSpec);
            if(!deviceSelector.isAvailable())
                return EXIT_SUCCESS;
            if(run(deviceSpec, alpaka::getExecutor(backend)) != EXIT_SUCCESS)
                ++failures;
            return EXIT_SUCCESS;
        },
        onHost::allBackends(onHost::enabledDeviceSpecs, exec::enabledExecutors));

    return (status == EXIT_SUCCESS && failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
