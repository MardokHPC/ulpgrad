// Coverage of the SIMD and mixed-type adapter additions.
//
// Computed inside kernels on every enabled backend:
// - 29 Simd<float, 4> and 29 Simd<double, 4> specializations, each checked
//   lane by lane bit for bit against the direct ulpgrad scalar call, with the
//   default storage and with the explicit EmuSimd storage (58 counters).
// - 20 mixed float/double real specializations (Atan2, Pow, Fmod, Remainder,
//   Copysign, Min, Max in both orders and the six mixed Fma triples), each
//   checked bit for bit against ulpgrad::fp64::* (20 counters).
// - 10 mixed Pow forms on ulpgrad::complex and ulpgrad::fp64::complex, including
//   the cross-precision pairs, checked bit for bit against the direct
//   ulpgrad::pow / ulpgrad::fp64::pow call (10 counters).

#include <alpaka/alpaka.hpp>

#include <ulpgrad/alpaka/math_impl.h>
#include <ulpgrad/alpaka/math_impl_complex.h>
#include <ulpgrad/alpaka/math_impl_fp64.h>
#include <ulpgrad/alpaka/math_impl_fp64_complex.h>
#include <ulpgrad/alpaka/math_impl_fp64_simd.h>
#include <ulpgrad/alpaka/math_impl_simd.h>

#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#undef printf  // alpaka's SYCL header defines printf as a device macro; host output uses std::printf

namespace {

constexpr std::uint32_t kCount = 8;
constexpr std::uint32_t kLanes = 4;

using SimdFloatDefault = alpaka::Simd<float, kLanes>;
using SimdFloatEmu = alpaka::Simd<float, kLanes, alpaka::internal::EmuSimd<float, kLanes>>;
using SimdDoubleDefault = alpaka::Simd<double, kLanes>;
using SimdDoubleEmu = alpaka::Simd<double, kLanes, alpaka::internal::EmuSimd<double, kLanes>>;

template<typename T>
concept HasUlpgradSimdAdapter = requires { typename T::ulpgrad_adapter; };

ULPGRAD_HD inline auto same_bits(float a, float b) -> bool
{
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

ULPGRAD_HD inline auto same_bits(double a, double b) -> bool
{
    return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
}

// X-macro list: index, functor, float scalar name, double scalar name.
#define ULPGRAD_SIMD_FUNCTIONS(X)                                                                  \
    X(0, Abs, abs, abs)                                                                            \
    X(1, Sin, sin, sin)                                                                            \
    X(2, Acosh, acosh, acosh)                                                                      \
    X(3, Asinh, asinh, asinh)                                                                      \
    X(4, Sinh, sinh, sinh)                                                                         \
    X(5, Atan, atan, atan)                                                                         \
    X(6, Trunc, trunc, trunc)                                                                      \
    X(7, Isinf, isinf, isinf)                                                                      \
    X(8, Isfinite, isfinite, isfinite)                                                             \
    X(9, Atanh, atanh, atanh)                                                                      \
    X(10, Tanh, tanh, tanh)                                                                        \
    X(11, Cbrt, cbrt, cbrt)                                                                        \
    X(12, Ceil, ceil, ceil)                                                                        \
    X(13, Round, round, round)                                                                     \
    X(14, Lround, lround, lround)                                                                  \
    X(15, Llround, llround, llround)                                                               \
    X(16, Exp, exp, exp)                                                                           \
    X(17, Sqrt, sqrt, sqrt)                                                                        \
    X(18, Cos, cos, cos)                                                                           \
    X(19, Cosh, cosh, cosh)                                                                        \
    X(20, Erf, erf, erf)                                                                           \
    X(21, Floor, floor, floor)                                                                     \
    X(22, Log, log, log)                                                                           \
    X(23, Log2, log2, log2)                                                                        \
    X(24, Log10, log10, log10)                                                                     \
    X(25, Tan, tan, tan)                                                                           \
    X(26, Acos, acos, acos)                                                                        \
    X(27, Asin, asin, asin)                                                                        \
    X(28, Isnan, isnan, isnan)

#define ULPGRAD_ASSERT_SIMD_ONE(idx, functor, fname, dname)                                        \
    static_assert(                                                                                 \
        HasUlpgradSimdAdapter<alpaka::math::internal::functor::Op<                                   \
            ulpgrad::alpaka::MathImpl, SimdFloatDefault>>);                                       \
    static_assert(                                                                                 \
        HasUlpgradSimdAdapter<alpaka::math::internal::functor::Op<                                   \
            ulpgrad::alpaka::MathImpl, SimdFloatEmu>>);                                           \
    static_assert(                                                                                 \
        HasUlpgradSimdAdapter<alpaka::math::internal::functor::Op<                                   \
            ulpgrad::alpaka::MathImpl, SimdDoubleDefault>>);                                      \
    static_assert(                                                                                 \
        HasUlpgradSimdAdapter<alpaka::math::internal::functor::Op<                                   \
            ulpgrad::alpaka::MathImpl, SimdDoubleEmu>>);

ULPGRAD_SIMD_FUNCTIONS(ULPGRAD_ASSERT_SIMD_ONE)
#undef ULPGRAD_ASSERT_SIMD_ONE

#define ULPGRAD_SIMD_LABEL_ONE(idx, functor, fname, dname)                                         \
    "Simd<float,4> " #functor " == ulpgrad::" #fname,                                              \
        "Simd<double,4> " #functor " == ulpgrad::fp64::" #dname,

char const* const kSimdLabels[] = {ULPGRAD_SIMD_FUNCTIONS(ULPGRAD_SIMD_LABEL_ONE)};
#undef ULPGRAD_SIMD_LABEL_ONE

struct SimdProbeKernel
{
    template<typename T_Acc>
    ALPAKA_FN_ACC void operator()(
        T_Acc const& acc,
        alpaka::concepts::IDataSource auto const& inFloat,
        alpaka::concepts::IDataSource auto const& inDouble,
        alpaka::concepts::IMdSpan auto flags,
        std::uint32_t size) const
    {
        auto const mathImpl = ulpgrad::alpaka::mathImpl;
        for(auto [i] :
            alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::threadsInGrid, alpaka::IdxRange{size}))
        {
            std::uint32_t const base = i * kLanes;
            float const fv[kLanes] = {
                inFloat[base], inFloat[base + 1u], inFloat[base + 2u], inFloat[base + 3u]};
            double const dv[kLanes] = {
                inDouble[base], inDouble[base + 1u], inDouble[base + 2u], inDouble[base + 3u]};

            SimdFloatDefault fdef{fv[0], fv[1], fv[2], fv[3]};
            SimdFloatEmu femu{fv[0], fv[1], fv[2], fv[3]};
            SimdDoubleDefault ddef{dv[0], dv[1], dv[2], dv[3]};
            SimdDoubleEmu demu{dv[0], dv[1], dv[2], dv[3]};

            std::uint64_t bits = 0u;

#define ULPGRAD_SIMD_CHECK_ONE(idx, functor, fname, dname)                                         \
    do                                                                                             \
    {                                                                                              \
        auto const rFd = alpaka::math::internal::functor::Op<                                      \
            ulpgrad::alpaka::MathImpl, SimdFloatDefault>{}(mathImpl, fdef);                        \
        auto const rFe = alpaka::math::internal::functor::Op<                                      \
            ulpgrad::alpaka::MathImpl, SimdFloatEmu>{}(mathImpl, femu);                            \
        bool okF = true;                                                                           \
        for(std::uint32_t lane = 0u; lane < kLanes; ++lane)                                        \
        {                                                                                          \
            float const expected = static_cast<float>(ulpgrad::fname(fv[lane]));                  \
            okF = okF && same_bits(static_cast<float>(rFd[lane]), expected)                        \
                  && same_bits(static_cast<float>(rFe[lane]), expected);                           \
        }                                                                                          \
        if(okF)                                                                                    \
            bits |= 1ull << (2u * (idx));                                                          \
        auto const rDd = alpaka::math::internal::functor::Op<                                      \
            ulpgrad::alpaka::MathImpl, SimdDoubleDefault>{}(mathImpl, ddef);                       \
        auto const rDe = alpaka::math::internal::functor::Op<                                      \
            ulpgrad::alpaka::MathImpl, SimdDoubleEmu>{}(mathImpl, demu);                           \
        bool okD = true;                                                                           \
        for(std::uint32_t lane = 0u; lane < kLanes; ++lane)                                        \
        {                                                                                          \
            double const expected = static_cast<double>(ulpgrad::fp64::dname(dv[lane]));          \
            okD = okD && same_bits(static_cast<double>(rDd[lane]), expected)                       \
                  && same_bits(static_cast<double>(rDe[lane]), expected);                          \
        }                                                                                          \
        if(okD)                                                                                    \
            bits |= 1ull << (2u * (idx) + 1u);                                                     \
    } while(0);

            ULPGRAD_SIMD_FUNCTIONS(ULPGRAD_SIMD_CHECK_ONE)
#undef ULPGRAD_SIMD_CHECK_ONE

            flags[i] = bits;
        }
    }
};

#define ULPGRAD_MIXED_REAL_BINARY(X)                                                               \
    X(0, Atan2, atan2, float, double, xf, yd)                                                      \
    X(1, Atan2, atan2, double, float, xd, yf)                                                      \
    X(2, Pow, pow, float, double, xf, yd)                                                          \
    X(3, Pow, pow, double, float, xd, yf)                                                          \
    X(4, Fmod, fmod, float, double, xf, yd)                                                        \
    X(5, Fmod, fmod, double, float, xd, yf)                                                        \
    X(6, Remainder, remainder, float, double, xf, yd)                                              \
    X(7, Remainder, remainder, double, float, xd, yf)                                              \
    X(8, Copysign, copysign, float, double, xf, yd)                                                \
    X(9, Copysign, copysign, double, float, xd, yf)                                                \
    X(10, Min, min, float, double, xf, yd)                                                         \
    X(11, Min, min, double, float, xd, yf)                                                         \
    X(12, Max, max, float, double, xf, yd)                                                         \
    X(13, Max, max, double, float, xd, yf)

#define ULPGRAD_MIXED_REAL_FMA(X)                                                                  \
    X(14, float, float, double, xf, yf, yd)                                                        \
    X(15, float, double, float, xf, yd, yf)                                                        \
    X(16, double, float, float, xd, yf, yf)                                                        \
    X(17, float, double, double, xf, yd, yd)                                                       \
    X(18, double, float, double, xd, yf, yd)                                                       \
    X(19, double, double, float, xd, yd, yf)

#define ULPGRAD_MIXED_REAL_BINARY_LABEL(idx, functor, func, t1, t2, a, b)                          \
    "Mixed " #functor "<" #t1 ", " #t2 "> == ulpgrad::fp64::" #func,

#define ULPGRAD_MIXED_REAL_FMA_LABEL(idx, t1, t2, t3, a, b, c)                                     \
    "Mixed Fma<" #t1 ", " #t2 ", " #t3 "> == ulpgrad::fp64::fma",

char const* const kMixedRealLabels[] = {
    ULPGRAD_MIXED_REAL_BINARY(ULPGRAD_MIXED_REAL_BINARY_LABEL)
    ULPGRAD_MIXED_REAL_FMA(ULPGRAD_MIXED_REAL_FMA_LABEL)};
#undef ULPGRAD_MIXED_REAL_BINARY_LABEL
#undef ULPGRAD_MIXED_REAL_FMA_LABEL

struct MixedRealProbeKernel
{
    template<typename T_Acc>
    ALPAKA_FN_ACC void operator()(
        T_Acc const& acc,
        alpaka::concepts::IDataSource auto const& inFloat,
        alpaka::concepts::IDataSource auto const& inDouble,
        alpaka::concepts::IMdSpan auto flags,
        std::uint32_t size) const
    {
        auto const mathImpl = ulpgrad::alpaka::mathImpl;
        for(auto [i] :
            alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::threadsInGrid, alpaka::IdxRange{size}))
        {
            float const xf = inFloat[i];
            float const yf = inFloat[size + i];
            double const xd = inDouble[i];
            double const yd = inDouble[size + i];
            std::uint64_t bits = 0u;

#define ULPGRAD_MIXED_REAL_CHECK(idx, functor, func, t1, t2, a, b)                                 \
    do                                                                                             \
    {                                                                                              \
        auto const result = alpaka::math::internal::functor::Op<                                   \
            ulpgrad::alpaka::MathImpl, t1, t2>{}(mathImpl, a, b);                                  \
        double const expected = ulpgrad::fp64::func(static_cast<double>(a),                        \
                                                     static_cast<double>(b));                      \
        if(same_bits(result, expected))                                                            \
            bits |= 1ull << (idx);                                                                 \
    } while(0);

            ULPGRAD_MIXED_REAL_BINARY(ULPGRAD_MIXED_REAL_CHECK)
#undef ULPGRAD_MIXED_REAL_CHECK

#define ULPGRAD_MIXED_REAL_FMA_CHECK(idx, t1, t2, t3, a, b, c)                                     \
    do                                                                                             \
    {                                                                                              \
        auto const result = alpaka::math::internal::Fma::Op<                                       \
            ulpgrad::alpaka::MathImpl, t1, t2, t3>{}(mathImpl, a, b, c);                           \
        double const expected = ulpgrad::fp64::fma(static_cast<double>(a),                        \
                                                    static_cast<double>(b),                        \
                                                    static_cast<double>(c));                       \
        if(same_bits(result, expected))                                                            \
            bits |= 1ull << (idx);                                                                 \
    } while(0);

            ULPGRAD_MIXED_REAL_FMA(ULPGRAD_MIXED_REAL_FMA_CHECK)
#undef ULPGRAD_MIXED_REAL_FMA_CHECK

            flags[i] = bits;
        }
    }
};

char const* const kMixedComplexLabels[] = {
    "Complex Pow<complex, float> == ulpgrad::pow",
    "Complex Pow<float, complex> == ulpgrad::pow",
    "Fp64Complex Pow<fp64::complex, double> == ulpgrad::fp64::pow",
    "Fp64Complex Pow<double, fp64::complex> == ulpgrad::fp64::pow",
    "MixedPow<complex, double> == ulpgrad::fp64::pow",
    "MixedPow<double, complex> == ulpgrad::fp64::pow",
    "MixedPow<fp64::complex, float> == ulpgrad::fp64::pow",
    "MixedPow<float, fp64::complex> == ulpgrad::fp64::pow",
    "MixedPow<complex, fp64::complex> == ulpgrad::fp64::pow",
    "MixedPow<fp64::complex, complex> == ulpgrad::fp64::pow"};

struct MixedComplexProbeKernel
{
    template<typename T_Acc>
    ALPAKA_FN_ACC void operator()(
        T_Acc const& acc,
        alpaka::concepts::IDataSource auto const& inFloat,
        alpaka::concepts::IDataSource auto const& inDouble,
        alpaka::concepts::IMdSpan auto flags,
        std::uint32_t size) const
    {
        auto const mathImpl = ulpgrad::alpaka::mathImpl;
        for(auto [i] :
            alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::threadsInGrid, alpaka::IdxRange{size}))
        {
            ulpgrad::complex const zf{inFloat[i], inFloat[size + i]};
            float const rf = inFloat[2u * size + i];
            ulpgrad::fp64::complex const zc{inDouble[i], inDouble[size + i]};
            double const rd = inDouble[2u * size + i];
            std::uint64_t bits = 0u;

#define ULPGRAD_COMPLEX_POW_CHECK(idx, t1, t2, a, b, expected)                                     \
    do                                                                                             \
    {                                                                                              \
        auto const result = alpaka::math::internal::Pow::Op<                                       \
            ulpgrad::alpaka::MathImpl, t1, t2>{}(mathImpl, a, b);                                  \
        auto const exp = expected;                                                                 \
        if(same_bits(result.re, exp.re) && same_bits(result.im, exp.im))                           \
            bits |= 1ull << (idx);                                                                 \
    } while(0)

            ULPGRAD_COMPLEX_POW_CHECK(
                0, ulpgrad::complex, float, zf, rf, ulpgrad::pow(zf, ulpgrad::complex{rf, 0.0f}));
            ULPGRAD_COMPLEX_POW_CHECK(
                1, float, ulpgrad::complex, rf, zf, ulpgrad::pow(ulpgrad::complex{rf, 0.0f}, zf));
            ULPGRAD_COMPLEX_POW_CHECK(
                2, ulpgrad::fp64::complex, double, zc, rd,
                ulpgrad::fp64::pow(zc, ulpgrad::fp64::complex{rd, 0.0}));
            ULPGRAD_COMPLEX_POW_CHECK(
                3, double, ulpgrad::fp64::complex, rd, zc,
                ulpgrad::fp64::pow(ulpgrad::fp64::complex{rd, 0.0}, zc));
            ULPGRAD_COMPLEX_POW_CHECK(
                4, ulpgrad::complex, double, zf, rd,
                ulpgrad::fp64::pow(ulpgrad::fp64::complex{zf.re, zf.im},
                                   ulpgrad::fp64::complex{rd, 0.0}));
            ULPGRAD_COMPLEX_POW_CHECK(
                5, double, ulpgrad::complex, rd, zf,
                ulpgrad::fp64::pow(ulpgrad::fp64::complex{rd, 0.0},
                                   ulpgrad::fp64::complex{zf.re, zf.im}));
            ULPGRAD_COMPLEX_POW_CHECK(
                6, ulpgrad::fp64::complex, float, zc, rf,
                ulpgrad::fp64::pow(zc, ulpgrad::fp64::complex{static_cast<double>(rf), 0.0}));
            ULPGRAD_COMPLEX_POW_CHECK(
                7, float, ulpgrad::fp64::complex, rf, zc,
                ulpgrad::fp64::pow(ulpgrad::fp64::complex{static_cast<double>(rf), 0.0}, zc));
            ULPGRAD_COMPLEX_POW_CHECK(
                8, ulpgrad::complex, ulpgrad::fp64::complex, zf, zc,
                ulpgrad::fp64::pow(ulpgrad::fp64::complex{zf.re, zf.im}, zc));
            ULPGRAD_COMPLEX_POW_CHECK(
                9, ulpgrad::fp64::complex, ulpgrad::complex, zc, zf,
                ulpgrad::fp64::pow(zc, ulpgrad::fp64::complex{zf.re, zf.im}));
#undef ULPGRAD_COMPLEX_POW_CHECK

            flags[i] = bits;
        }
    }
};

auto run(auto const deviceSpec, auto const computeExec) -> int
{
    using namespace alpaka;

    auto deviceSelector = onHost::makeDeviceSelector(deviceSpec);
    if(!deviceSelector.isAvailable())
        return EXIT_SUCCESS;

    onHost::Device device = deviceSelector.makeDevice(0);
    onHost::Queue queue = device.makeQueue();

    auto simdFltH = onHost::allocHost<float>(kCount * kLanes);
    auto simdDblH = onHost::allocHost<double>(kCount * kLanes);
    auto mixedFltH = onHost::allocHost<float>(2u * kCount);
    auto mixedDblH = onHost::allocHost<double>(2u * kCount);
    auto complexFltH = onHost::allocHost<float>(3u * kCount);
    auto complexDblH = onHost::allocHost<double>(3u * kCount);
    auto simdFlagsH = onHost::allocHost<std::uint64_t>(kCount);
    auto mixedRealFlagsH = onHost::allocHost<std::uint64_t>(kCount);
    auto mixedComplexFlagsH = onHost::allocHost<std::uint64_t>(kCount);

    float const simdFloatValues[kCount * kLanes] = {
        -3.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f, 10.0f,
        0.25f, -0.25f, 0.75f, -0.75f, 1.5f, -1.5f, 3.5f, -3.5f,
        0.125f, -0.125f, 1.25f, -1.25f, 4.0f, -4.0f, 5.0f, -5.0f,
        0.999f, -0.999f, 1e-3f, -1e-3f, 8.0f, -8.0f, 20.0f, -20.0f};
    double const simdDoubleValues[kCount * kLanes] = {
        -3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 10.0,
        0.25, -0.25, 0.75, -0.75, 1.5, -1.5, 3.5, -3.5,
        0.125, -0.125, 1.25, -1.25, 4.0, -4.0, 5.0, -5.0,
        0.999, -0.999, 1e-3, -1e-3, 8.0, -8.0, 20.0, -20.0};
    float const mixedFloatValues[2u * kCount]
        = {-3.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f, 10.0f,
           2.0f, -1.5f, 0.5f, 0.25f, 2.5f, 1.0f, 0.25f, -2.0f};
    double const mixedDoubleValues[2u * kCount]
        = {-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 10.0,
           2.0, -1.5, 0.5, 0.25, 2.5, 1.0, 0.25, -2.0};
    float const complexFloatValues[3u * kCount]
        = {0.0f, 1.0f, -1.0f, -1.0f, 0.0f, 0.5f, 2.5f, -2.0f,
           0.0f, 0.0f, 0.0f, -0.0f, 1.0f, -0.25f, 0.75f, 1.0f,
           2.0f, -1.5f, 0.5f, 0.25f, 2.5f, 1.0f, 0.25f, -2.0f};
    double const complexDoubleValues[3u * kCount]
        = {0.0, 1.0, -1.0, -1.0, 0.0, 0.5, 2.5, -2.0,
           0.0, 0.0, 0.0, -0.0, 1.0, -0.25, 0.75, 1.0,
           2.0, -1.5, 0.5, 0.25, 2.5, 1.0, 0.25, -2.0};
    for(std::uint32_t i = 0; i < kCount * kLanes; ++i)
    {
        simdFltH[i] = simdFloatValues[i];
        simdDblH[i] = simdDoubleValues[i];
    }
    for(std::uint32_t i = 0; i < 2u * kCount; ++i)
    {
        mixedFltH[i] = mixedFloatValues[i];
        mixedDblH[i] = mixedDoubleValues[i];
    }
    for(std::uint32_t i = 0; i < 3u * kCount; ++i)
    {
        complexFltH[i] = complexFloatValues[i];
        complexDblH[i] = complexDoubleValues[i];
    }
    for(std::uint32_t i = 0; i < kCount; ++i)
    {
        simdFlagsH[i] = 0u;
        mixedRealFlagsH[i] = 0u;
        mixedComplexFlagsH[i] = 0u;
    }

    auto simdFltD = onHost::allocLike(device, simdFltH);
    auto simdDblD = onHost::allocLike(device, simdDblH);
    auto mixedFltD = onHost::allocLike(device, mixedFltH);
    auto mixedDblD = onHost::allocLike(device, mixedDblH);
    auto complexFltD = onHost::allocLike(device, complexFltH);
    auto complexDblD = onHost::allocLike(device, complexDblH);
    auto simdFlagsD = onHost::allocLike(device, simdFlagsH);
    auto mixedRealFlagsD = onHost::allocLike(device, mixedRealFlagsH);
    auto mixedComplexFlagsD = onHost::allocLike(device, mixedComplexFlagsH);

    onHost::memcpy(queue, simdFltD, simdFltH);
    onHost::memcpy(queue, simdDblD, simdDblH);
    onHost::memcpy(queue, mixedFltD, mixedFltH);
    onHost::memcpy(queue, mixedDblD, mixedDblH);
    onHost::memcpy(queue, complexFltD, complexFltH);
    onHost::memcpy(queue, complexDblD, complexDblH);

    auto const frameSpec = onHost::FrameSpec{kCount, 1u, computeExec};
    queue.enqueue(frameSpec, SimdProbeKernel{}, simdFltD, simdDblD, simdFlagsD, kCount);
    queue.enqueue(frameSpec, MixedRealProbeKernel{}, mixedFltD, mixedDblD, mixedRealFlagsD, kCount);
    queue.enqueue(
        frameSpec, MixedComplexProbeKernel{}, complexFltD, complexDblD, mixedComplexFlagsD, kCount);

    onHost::memcpy(queue, simdFlagsH, simdFlagsD);
    onHost::memcpy(queue, mixedRealFlagsH, mixedRealFlagsD);
    onHost::memcpy(queue, mixedComplexFlagsH, mixedComplexFlagsD);
    onHost::wait(queue);

    std::printf(
        "\nbackend: api %s, device %s, executor %s\n",
        deviceSpec.getApi().getName().c_str(),
        deviceSpec.getDeviceKind().getName().c_str(),
        onHost::demangledName(computeExec).c_str());

    bool allAgree = true;
    auto print_counters = [&](char const* title, auto const& flagsH, char const* const* labels,
                              std::size_t count)
    {
        std::printf("\n%s, %u points\n", title, kCount);
        for(std::size_t bit = 0; bit < count; ++bit)
        {
            std::uint32_t hits = 0u;
            for(std::uint32_t i = 0; i < kCount; ++i)
                hits += (flagsH[i] & (1ull << bit)) ? 1u : 0u;
            std::printf("  %s : %u/%u\n", labels[bit], hits, kCount);
            allAgree = allAgree && hits == kCount;
        }
    };
    print_counters("simd wiring on the device", simdFlagsH, kSimdLabels, 58u);
    print_counters("mixed real wiring on the device", mixedRealFlagsH, kMixedRealLabels, 20u);
    print_counters(
        "mixed complex wiring on the device", mixedComplexFlagsH, kMixedComplexLabels, 10u);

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
