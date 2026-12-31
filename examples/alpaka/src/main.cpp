// M3 proof: ulpgrad inside an alpaka 3 kernel.
//
// The kernel computes exp and log three ways and the host prints the bit
// pattern of every answer:
//   ulpgrad::exp            the library, called directly
//   alpaka::math::exp       alpaka's own path: StlMath (std::exp) on the host,
//                           CudaHipMath (::expf) on a device
//   Exp::Op<MathImpl>       the adapter of include/ulpgrad/alpaka/math_impl.h
//
// It also checks the 39 wired float functor specializations, from Exp and Log
// through Max, against the direct call inside the kernel, and runs two ADL
// probes: a class-typed argument whose exp/log live in its own namespace. That
// is the one customization alpaka::math offers through the functor, and it is
// why a float argument cannot be redirected there.
//
// The double half comes from include/ulpgrad/alpaka/math_impl_fp64.h and wires
// all 39 fp64 specializations, each against ulpgrad::fp64::*: 41 float counters
// (39 functor plus 2 ADL probes) plus 39 fp64 counters.
//
// The complex half comes from include/ulpgrad/alpaka/math_impl_complex.h and
// wires all 23 complex specializations, each against ulpgrad::*, in a third
// kernel: 23 more counters.
//
// The fourth part comes from include/ulpgrad/alpaka/math_impl_fp64_complex.h and
// wires all 23 fp64 complex specializations, each against ulpgrad::fp64::*, in a
// fourth kernel: 23 more counters, 126 in total (41 float, 39 fp64, 23 complex,
// 23 fp64 complex).

#include <alpaka/alpaka.hpp>
#include <ulpgrad/alpaka/math_impl.h>
// The fp64 adapter header pulls every fp64 header it dispatches to, so the
// direct ulpgrad::fp64::* calls below need no separate include.
#include <ulpgrad/alpaka/math_impl_fp64.h>
#include <ulpgrad/alpaka/math_impl_complex.h>
#include <ulpgrad/alpaka/math_impl_fp64_complex.h>
#include <ulpgrad/erf.h>
#include <ulpgrad/fma.h>
#include <ulpgrad/hyperbolic.h>
#include <ulpgrad/inverse_hyperbolic.h>
#include <ulpgrad/inverse_trig.h>
#include <ulpgrad/log.h>
#include <ulpgrad/minmax.h>
#include <ulpgrad/pow.h>
#include <ulpgrad/predicates.h>
#include <ulpgrad/remainder.h>
#include <ulpgrad/roots.h>
#include <ulpgrad/rounding.h>
#include <ulpgrad/rsqrt.h>
#include <ulpgrad/sign.h>
#include <ulpgrad/tanh.h>
#include <ulpgrad/trig.h>

#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#undef printf  // alpaka's SYCL header defines printf as a device macro; host output uses std::printf

namespace probe {

struct TaggedFloat
{
    float value;
};

// Found by ADL from inside alpaka::math's functor: the argument's namespace is
// the only one alpaka looks in when the math implementation is not StlMath.
ALPAKA_FN_ACC inline auto exp(TaggedFloat x) -> TaggedFloat
{
    return TaggedFloat{ulpgrad::exp(x.value)};
}

ALPAKA_FN_ACC inline auto log(TaggedFloat x) -> TaggedFloat
{
    return TaggedFloat{ulpgrad::log(x.value)};
}

}  // namespace probe

namespace {

constexpr std::uint32_t kCount = 8;

// Flags the kernel writes next to the results, so the wiring is proven where it
// runs and not on the host.
constexpr std::uint64_t kExpOpAgrees = 1ull << 0;
constexpr std::uint64_t kLogOpAgrees = 1ull << 1;
constexpr std::uint64_t kExpAdlAgrees = 1ull << 2;
constexpr std::uint64_t kLogAdlAgrees = 1ull << 3;
constexpr std::uint64_t kSinOpAgrees = 1ull << 4;
constexpr std::uint64_t kCosOpAgrees = 1ull << 5;
constexpr std::uint64_t kSinCosOpAgrees = 1ull << 6;
constexpr std::uint64_t kAtan2OpAgrees = 1ull << 7;
constexpr std::uint64_t kAsinOpAgrees = 1ull << 8;
constexpr std::uint64_t kAcosOpAgrees = 1ull << 9;
constexpr std::uint64_t kPowOpAgrees = 1ull << 10;
constexpr std::uint64_t kSqrtOpAgrees = 1ull << 11;
constexpr std::uint64_t kCbrtOpAgrees = 1ull << 12;
constexpr std::uint64_t kTanOpAgrees = 1ull << 13;
constexpr std::uint64_t kAtanOpAgrees = 1ull << 14;
constexpr std::uint64_t kSinhOpAgrees = 1ull << 15;
constexpr std::uint64_t kCoshOpAgrees = 1ull << 16;
constexpr std::uint64_t kAsinhOpAgrees = 1ull << 17;
constexpr std::uint64_t kAcoshOpAgrees = 1ull << 18;
constexpr std::uint64_t kAtanhOpAgrees = 1ull << 19;
constexpr std::uint64_t kLog10OpAgrees = 1ull << 20;
constexpr std::uint64_t kFmodOpAgrees = 1ull << 21;
constexpr std::uint64_t kRemainderOpAgrees = 1ull << 22;
constexpr std::uint64_t kFmaOpAgrees = 1ull << 23;
constexpr std::uint64_t kAbsOpAgrees = 1ull << 24;
constexpr std::uint64_t kCopysignOpAgrees = 1ull << 25;
constexpr std::uint64_t kIsnanOpAgrees = 1ull << 26;
constexpr std::uint64_t kIsinfOpAgrees = 1ull << 27;
constexpr std::uint64_t kIsfiniteOpAgrees = 1ull << 28;
constexpr std::uint64_t kCeilOpAgrees = 1ull << 29;
constexpr std::uint64_t kFloorOpAgrees = 1ull << 30;
constexpr std::uint64_t kTruncOpAgrees = 1ull << 31;
constexpr std::uint64_t kRoundOpAgrees = 1ull << 32;
constexpr std::uint64_t kLroundOpAgrees = 1ull << 33;
constexpr std::uint64_t kLlroundOpAgrees = 1ull << 34;
constexpr std::uint64_t kMinOpAgrees = 1ull << 35;
constexpr std::uint64_t kMaxOpAgrees = 1ull << 36;
constexpr std::uint64_t kLog2OpAgrees = 1ull << 37;
constexpr std::uint64_t kRsqrtOpAgrees = 1ull << 38;
constexpr std::uint64_t kTanhOpAgrees = 1ull << 39;
constexpr std::uint64_t kErfOpAgrees = 1ull << 40;

// The 39 fp64 flags live in a second word, same order as the fp64 functions.
constexpr std::uint64_t kFp64ExpOpAgrees = 1ull << 0;
constexpr std::uint64_t kFp64LogOpAgrees = 1ull << 1;
constexpr std::uint64_t kFp64Log2OpAgrees = 1ull << 2;
constexpr std::uint64_t kFp64RsqrtOpAgrees = 1ull << 3;
constexpr std::uint64_t kFp64TanhOpAgrees = 1ull << 4;
constexpr std::uint64_t kFp64ErfOpAgrees = 1ull << 5;
constexpr std::uint64_t kFp64SinOpAgrees = 1ull << 6;
constexpr std::uint64_t kFp64CosOpAgrees = 1ull << 7;
constexpr std::uint64_t kFp64SinCosOpAgrees = 1ull << 8;
constexpr std::uint64_t kFp64Atan2OpAgrees = 1ull << 9;
constexpr std::uint64_t kFp64AsinOpAgrees = 1ull << 10;
constexpr std::uint64_t kFp64AcosOpAgrees = 1ull << 11;
constexpr std::uint64_t kFp64PowOpAgrees = 1ull << 12;
constexpr std::uint64_t kFp64SqrtOpAgrees = 1ull << 13;
constexpr std::uint64_t kFp64CbrtOpAgrees = 1ull << 14;
constexpr std::uint64_t kFp64TanOpAgrees = 1ull << 15;
constexpr std::uint64_t kFp64AtanOpAgrees = 1ull << 16;
constexpr std::uint64_t kFp64SinhOpAgrees = 1ull << 17;
constexpr std::uint64_t kFp64CoshOpAgrees = 1ull << 18;
constexpr std::uint64_t kFp64AsinhOpAgrees = 1ull << 19;
constexpr std::uint64_t kFp64AcoshOpAgrees = 1ull << 20;
constexpr std::uint64_t kFp64AtanhOpAgrees = 1ull << 21;
constexpr std::uint64_t kFp64Log10OpAgrees = 1ull << 22;
constexpr std::uint64_t kFp64FmodOpAgrees = 1ull << 23;
constexpr std::uint64_t kFp64RemainderOpAgrees = 1ull << 24;
constexpr std::uint64_t kFp64FmaOpAgrees = 1ull << 25;
constexpr std::uint64_t kFp64AbsOpAgrees = 1ull << 26;
constexpr std::uint64_t kFp64CopysignOpAgrees = 1ull << 27;
constexpr std::uint64_t kFp64IsnanOpAgrees = 1ull << 28;
constexpr std::uint64_t kFp64IsinfOpAgrees = 1ull << 29;
constexpr std::uint64_t kFp64IsfiniteOpAgrees = 1ull << 30;
constexpr std::uint64_t kFp64CeilOpAgrees = 1ull << 31;
constexpr std::uint64_t kFp64FloorOpAgrees = 1ull << 32;
constexpr std::uint64_t kFp64TruncOpAgrees = 1ull << 33;
constexpr std::uint64_t kFp64RoundOpAgrees = 1ull << 34;
constexpr std::uint64_t kFp64LroundOpAgrees = 1ull << 35;
constexpr std::uint64_t kFp64LlroundOpAgrees = 1ull << 36;
constexpr std::uint64_t kFp64MinOpAgrees = 1ull << 37;
constexpr std::uint64_t kFp64MaxOpAgrees = 1ull << 38;

// The 23 complex flags live in a third word, same order as the complex functors.
constexpr std::uint64_t kComplexAbsOpAgrees = 1ull << 0;
constexpr std::uint64_t kComplexAcosOpAgrees = 1ull << 1;
constexpr std::uint64_t kComplexAcoshOpAgrees = 1ull << 2;
constexpr std::uint64_t kComplexArgOpAgrees = 1ull << 3;
constexpr std::uint64_t kComplexAsinOpAgrees = 1ull << 4;
constexpr std::uint64_t kComplexAsinhOpAgrees = 1ull << 5;
constexpr std::uint64_t kComplexAtanOpAgrees = 1ull << 6;
constexpr std::uint64_t kComplexAtanhOpAgrees = 1ull << 7;
constexpr std::uint64_t kComplexConjOpAgrees = 1ull << 8;
constexpr std::uint64_t kComplexCosOpAgrees = 1ull << 9;
constexpr std::uint64_t kComplexCoshOpAgrees = 1ull << 10;
constexpr std::uint64_t kComplexExpOpAgrees = 1ull << 11;
constexpr std::uint64_t kComplexLogOpAgrees = 1ull << 12;
constexpr std::uint64_t kComplexLog2OpAgrees = 1ull << 13;
constexpr std::uint64_t kComplexLog10OpAgrees = 1ull << 14;
constexpr std::uint64_t kComplexPowOpAgrees = 1ull << 15;
constexpr std::uint64_t kComplexRsqrtOpAgrees = 1ull << 16;
constexpr std::uint64_t kComplexSinOpAgrees = 1ull << 17;
constexpr std::uint64_t kComplexSinhOpAgrees = 1ull << 18;
constexpr std::uint64_t kComplexSinCosOpAgrees = 1ull << 19;
constexpr std::uint64_t kComplexSqrtOpAgrees = 1ull << 20;
constexpr std::uint64_t kComplexTanOpAgrees = 1ull << 21;
constexpr std::uint64_t kComplexTanhOpAgrees = 1ull << 22;

// The 23 fp64 complex flags live in a fourth word, same order as the fp64 complex functors.
constexpr std::uint64_t kFp64ComplexAbsOpAgrees = 1ull << 0;
constexpr std::uint64_t kFp64ComplexAcosOpAgrees = 1ull << 1;
constexpr std::uint64_t kFp64ComplexAcoshOpAgrees = 1ull << 2;
constexpr std::uint64_t kFp64ComplexArgOpAgrees = 1ull << 3;
constexpr std::uint64_t kFp64ComplexAsinOpAgrees = 1ull << 4;
constexpr std::uint64_t kFp64ComplexAsinhOpAgrees = 1ull << 5;
constexpr std::uint64_t kFp64ComplexAtanOpAgrees = 1ull << 6;
constexpr std::uint64_t kFp64ComplexAtanhOpAgrees = 1ull << 7;
constexpr std::uint64_t kFp64ComplexConjOpAgrees = 1ull << 8;
constexpr std::uint64_t kFp64ComplexCosOpAgrees = 1ull << 9;
constexpr std::uint64_t kFp64ComplexCoshOpAgrees = 1ull << 10;
constexpr std::uint64_t kFp64ComplexExpOpAgrees = 1ull << 11;
constexpr std::uint64_t kFp64ComplexLogOpAgrees = 1ull << 12;
constexpr std::uint64_t kFp64ComplexLog2OpAgrees = 1ull << 13;
constexpr std::uint64_t kFp64ComplexLog10OpAgrees = 1ull << 14;
constexpr std::uint64_t kFp64ComplexPowOpAgrees = 1ull << 15;
constexpr std::uint64_t kFp64ComplexRsqrtOpAgrees = 1ull << 16;
constexpr std::uint64_t kFp64ComplexSinOpAgrees = 1ull << 17;
constexpr std::uint64_t kFp64ComplexSinhOpAgrees = 1ull << 18;
constexpr std::uint64_t kFp64ComplexSinCosOpAgrees = 1ull << 19;
constexpr std::uint64_t kFp64ComplexSqrtOpAgrees = 1ull << 20;
constexpr std::uint64_t kFp64ComplexTanOpAgrees = 1ull << 21;
constexpr std::uint64_t kFp64ComplexTanhOpAgrees = 1ull << 22;

// NaN-aware equality, and device-safe: two NaNs count as the same answer even
// when their payloads differ, which the bits column shows separately.
ULPGRAD_HD inline auto same_value(float a, float b) -> bool
{
    return a == b || (a != a && b != b);
}

ULPGRAD_HD inline auto same_value(double a, double b) -> bool
{
    return a == b || (a != a && b != b);
}

ULPGRAD_HD inline auto same_value(ulpgrad::complex a, ulpgrad::complex b) -> bool
{
    return same_value(a.re, b.re) && same_value(a.im, b.im);
}

ULPGRAD_HD inline auto same_value(ulpgrad::fp64::complex a, ulpgrad::fp64::complex b) -> bool
{
    return same_value(a.re, b.re) && same_value(a.im, b.im);
}

struct ProbeKernel
{
    template<typename T_Acc>
    ALPAKA_FN_ACC void operator()(
        T_Acc const& acc,
        alpaka::concepts::IDataSource auto const& in,
        alpaka::concepts::IDataSource auto const& other,
        alpaka::concepts::IMdSpan auto expUlpgrad,
        alpaka::concepts::IMdSpan auto expAlpaka,
        alpaka::concepts::IMdSpan auto logUlpgrad,
        alpaka::concepts::IMdSpan auto logAlpaka,
        alpaka::concepts::IMdSpan auto flags,
        std::uint32_t size) const
    {
        auto const mathImpl = ulpgrad::alpaka::mathImpl;
        for(auto [i] :
            alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::threadsInGrid, alpaka::IdxRange{size}))
        {
            float const x = in[i];
            float const y = other[i];
            float const eu = ulpgrad::exp(x);
            float const lu = ulpgrad::log(x);
            expUlpgrad[i] = eu;
            expAlpaka[i] = alpaka::math::exp(x);
            logUlpgrad[i] = lu;
            logAlpaka[i] = alpaka::math::log(x);

            std::uint64_t f = 0u;
            if(same_value(alpaka::math::internal::Exp::Op<ulpgrad::alpaka::MathImpl, float>{}(mathImpl, x), eu))
                f |= kExpOpAgrees;
            if(same_value(alpaka::math::internal::Log::Op<ulpgrad::alpaka::MathImpl, float>{}(mathImpl, x), lu))
                f |= kLogOpAgrees;
            if(same_value(alpaka::math::exp(probe::TaggedFloat{x}).value, eu))
                f |= kExpAdlAgrees;
            if(same_value(alpaka::math::log(probe::TaggedFloat{x}).value, lu))
                f |= kLogAdlAgrees;
            if(same_value(
                   alpaka::math::internal::Log2::Op<ulpgrad::alpaka::MathImpl, float>{}(
                       mathImpl, x),
                   ulpgrad::log2(x)))
                f |= kLog2OpAgrees;
            if(same_value(
                   alpaka::math::internal::Rsqrt::Op<ulpgrad::alpaka::MathImpl, float>{}(
                       mathImpl, x),
                   ulpgrad::rsqrt(x)))
                f |= kRsqrtOpAgrees;
            if(same_value(
                   alpaka::math::internal::Tanh::Op<ulpgrad::alpaka::MathImpl, float>{}(
                       mathImpl, x),
                   ulpgrad::tanh(x)))
                f |= kTanhOpAgrees;
            if(same_value(
                   alpaka::math::internal::Erf::Op<ulpgrad::alpaka::MathImpl, float>{}(
                       mathImpl, x),
                   ulpgrad::erf(x)))
                f |= kErfOpAgrees;
            if(same_value(
                   alpaka::math::internal::Sin::Op<ulpgrad::alpaka::MathImpl, float>{}(mathImpl, x),
                   ulpgrad::sin(x)))
                f |= kSinOpAgrees;
            if(same_value(
                   alpaka::math::internal::Cos::Op<ulpgrad::alpaka::MathImpl, float>{}(mathImpl, x),
                   ulpgrad::cos(x)))
                f |= kCosOpAgrees;
            float directSin = 0.0f;
            float directCos = 0.0f;
            ulpgrad::sincos(x, &directSin, &directCos);
            float opSin = 0.0f;
            float opCos = 0.0f;
            alpaka::math::internal::SinCos::Op<ulpgrad::alpaka::MathImpl, float>{}(
                mathImpl, x, opSin, opCos);
            if(same_value(opSin, directSin) && same_value(opCos, directCos))
                f |= kSinCosOpAgrees;
            if(same_value(
                   alpaka::math::internal::Atan2::Op<ulpgrad::alpaka::MathImpl, float, float>{}(
                       mathImpl, y, x),
                   ulpgrad::atan2(y, x)))
                f |= kAtan2OpAgrees;
            if(same_value(
                   alpaka::math::internal::Asin::Op<ulpgrad::alpaka::MathImpl, float>{}(mathImpl, x),
                   ulpgrad::asin(x)))
                f |= kAsinOpAgrees;
            if(same_value(
                   alpaka::math::internal::Acos::Op<ulpgrad::alpaka::MathImpl, float>{}(mathImpl, x),
                   ulpgrad::acos(x)))
                f |= kAcosOpAgrees;
            if(same_value(
                   alpaka::math::internal::Pow::Op<ulpgrad::alpaka::MathImpl, float, float>{}(
                       mathImpl, x, y),
                   ulpgrad::pow(x, y)))
                f |= kPowOpAgrees;
            if(same_value(
                   alpaka::math::internal::Sqrt::Op<ulpgrad::alpaka::MathImpl, float>{}(mathImpl, x),
                   ulpgrad::sqrt(x)))
                f |= kSqrtOpAgrees;
            if(same_value(
                   alpaka::math::internal::Cbrt::Op<ulpgrad::alpaka::MathImpl, float>{}(mathImpl, x),
                   ulpgrad::cbrt(x)))
                f |= kCbrtOpAgrees;
            if(same_value(
                   alpaka::math::internal::Tan::Op<ulpgrad::alpaka::MathImpl, float>{}(mathImpl, x),
                   ulpgrad::tan(x)))
                f |= kTanOpAgrees;
            if(same_value(
                   alpaka::math::internal::Atan::Op<ulpgrad::alpaka::MathImpl, float>{}(mathImpl, x),
                   ulpgrad::atan(x)))
                f |= kAtanOpAgrees;
            if(same_value(
                   alpaka::math::internal::Sinh::Op<ulpgrad::alpaka::MathImpl, float>{}(mathImpl, x),
                   ulpgrad::sinh(x)))
                f |= kSinhOpAgrees;
            if(same_value(
                   alpaka::math::internal::Cosh::Op<ulpgrad::alpaka::MathImpl, float>{}(mathImpl, x),
                   ulpgrad::cosh(x)))
                f |= kCoshOpAgrees;
            if(same_value(
                   alpaka::math::internal::Asinh::Op<ulpgrad::alpaka::MathImpl, float>{}(mathImpl, x),
                   ulpgrad::asinh(x)))
                f |= kAsinhOpAgrees;
            if(same_value(
                   alpaka::math::internal::Acosh::Op<ulpgrad::alpaka::MathImpl, float>{}(mathImpl, x),
                   ulpgrad::acosh(x)))
                f |= kAcoshOpAgrees;
            if(same_value(
                   alpaka::math::internal::Atanh::Op<ulpgrad::alpaka::MathImpl, float>{}(mathImpl, x),
                   ulpgrad::atanh(x)))
                f |= kAtanhOpAgrees;
            if(same_value(
                   alpaka::math::internal::Log10::Op<ulpgrad::alpaka::MathImpl, float>{}(mathImpl, x),
                   ulpgrad::log10(x)))
                f |= kLog10OpAgrees;
            if(same_value(
                   alpaka::math::internal::Fmod::Op<ulpgrad::alpaka::MathImpl, float, float>{}(
                       mathImpl, x, y),
                   ulpgrad::fmod(x, y)))
                f |= kFmodOpAgrees;
            if(same_value(
                   alpaka::math::internal::Remainder::Op<ulpgrad::alpaka::MathImpl, float, float>{}(
                       mathImpl, x, y),
                   ulpgrad::remainder(x, y)))
                f |= kRemainderOpAgrees;
            if(same_value(
                   alpaka::math::internal::Fma::Op<ulpgrad::alpaka::MathImpl, float, float, float>{}(
                       mathImpl, x, y, y),
                   ulpgrad::fma(x, y, y)))
                f |= kFmaOpAgrees;
            if(same_value(
                   alpaka::math::internal::Abs::Op<ulpgrad::alpaka::MathImpl, float>{}(mathImpl, x),
                   ulpgrad::abs(x)))
                f |= kAbsOpAgrees;
            if(same_value(
                   alpaka::math::internal::Copysign::Op<ulpgrad::alpaka::MathImpl, float, float>{}(
                       mathImpl, x, y),
                   ulpgrad::copysign(x, y)))
                f |= kCopysignOpAgrees;
            if(alpaka::math::internal::Isnan::Op<ulpgrad::alpaka::MathImpl, float>{}(mathImpl, x) ==
               ulpgrad::isnan(x))
                f |= kIsnanOpAgrees;
            if(alpaka::math::internal::Isinf::Op<ulpgrad::alpaka::MathImpl, float>{}(mathImpl, x) ==
               ulpgrad::isinf(x))
                f |= kIsinfOpAgrees;
            if(alpaka::math::internal::Isfinite::Op<ulpgrad::alpaka::MathImpl, float>{}(mathImpl, x) ==
               ulpgrad::isfinite(x))
                f |= kIsfiniteOpAgrees;
            if(same_value(
                   alpaka::math::internal::Ceil::Op<ulpgrad::alpaka::MathImpl, float>{}(mathImpl, x),
                   ulpgrad::ceil(x)))
                f |= kCeilOpAgrees;
            if(same_value(
                   alpaka::math::internal::Floor::Op<ulpgrad::alpaka::MathImpl, float>{}(mathImpl, x),
                   ulpgrad::floor(x)))
                f |= kFloorOpAgrees;
            if(same_value(
                   alpaka::math::internal::Trunc::Op<ulpgrad::alpaka::MathImpl, float>{}(mathImpl, x),
                   ulpgrad::trunc(x)))
                f |= kTruncOpAgrees;
            if(same_value(
                   alpaka::math::internal::Round::Op<ulpgrad::alpaka::MathImpl, float>{}(mathImpl, x),
                   ulpgrad::round(x)))
                f |= kRoundOpAgrees;
            if(alpaka::math::internal::Lround::Op<ulpgrad::alpaka::MathImpl, float>{}(mathImpl, x) ==
               ulpgrad::lround(x))
                f |= kLroundOpAgrees;
            if(alpaka::math::internal::Llround::Op<ulpgrad::alpaka::MathImpl, float>{}(mathImpl, x) ==
               ulpgrad::llround(x))
                f |= kLlroundOpAgrees;
            if(same_value(
                   alpaka::math::internal::Min::Op<ulpgrad::alpaka::MathImpl, float, float>{}(
                       mathImpl, x, y),
                   ulpgrad::min(x, y)))
                f |= kMinOpAgrees;
            if(same_value(
                   alpaka::math::internal::Max::Op<ulpgrad::alpaka::MathImpl, float, float>{}(
                       mathImpl, x, y),
                   ulpgrad::max(x, y)))
                f |= kMaxOpAgrees;
            flags[i] = f;
        }
    }
};

// The fp64 half: all 39 double specializations against ulpgrad::fp64::*, in a
// kernel of its own so neither translation lives inside the other's frame.
struct Fp64ProbeKernel
{
    template<typename T_Acc>
    ALPAKA_FN_ACC void operator()(
        T_Acc const& acc,
        alpaka::concepts::IDataSource auto const& inDouble,
        alpaka::concepts::IDataSource auto const& otherDouble,
        alpaka::concepts::IMdSpan auto flags64,
        std::uint32_t size) const
    {
        auto const mathImpl = ulpgrad::alpaka::mathImpl;
        for(auto [i] :
            alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::threadsInGrid, alpaka::IdxRange{size}))
        {
            double const xd = inDouble[i];
            double const yd = otherDouble[i];
            std::uint64_t g = 0u;
            if(same_value(
                   alpaka::math::internal::Exp::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd),
                   ulpgrad::fp64::exp(xd)))
                g |= kFp64ExpOpAgrees;
            if(same_value(
                   alpaka::math::internal::Log::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd),
                   ulpgrad::fp64::log(xd)))
                g |= kFp64LogOpAgrees;
            if(same_value(
                   alpaka::math::internal::Log2::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd),
                   ulpgrad::fp64::log2(xd)))
                g |= kFp64Log2OpAgrees;
            if(same_value(
                   alpaka::math::internal::Rsqrt::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd),
                   ulpgrad::fp64::rsqrt(xd)))
                g |= kFp64RsqrtOpAgrees;
            if(same_value(
                   alpaka::math::internal::Tanh::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd),
                   ulpgrad::fp64::tanh(xd)))
                g |= kFp64TanhOpAgrees;
            if(same_value(
                   alpaka::math::internal::Erf::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd),
                   ulpgrad::fp64::erf(xd)))
                g |= kFp64ErfOpAgrees;
            if(same_value(
                   alpaka::math::internal::Sin::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd),
                   ulpgrad::fp64::sin(xd)))
                g |= kFp64SinOpAgrees;
            if(same_value(
                   alpaka::math::internal::Cos::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd),
                   ulpgrad::fp64::cos(xd)))
                g |= kFp64CosOpAgrees;
            double directSin64 = 0.0;
            double directCos64 = 0.0;
            ulpgrad::fp64::sincos(xd, &directSin64, &directCos64);
            double opSin64 = 0.0;
            double opCos64 = 0.0;
            alpaka::math::internal::SinCos::Op<ulpgrad::alpaka::MathImpl, double>{}(
                mathImpl, xd, opSin64, opCos64);
            if(same_value(opSin64, directSin64) && same_value(opCos64, directCos64))
                g |= kFp64SinCosOpAgrees;
            if(same_value(
                   alpaka::math::internal::Atan2::Op<ulpgrad::alpaka::MathImpl, double, double>{}(
                       mathImpl, yd, xd),
                   ulpgrad::fp64::atan2(yd, xd)))
                g |= kFp64Atan2OpAgrees;
            if(same_value(
                   alpaka::math::internal::Asin::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd),
                   ulpgrad::fp64::asin(xd)))
                g |= kFp64AsinOpAgrees;
            if(same_value(
                   alpaka::math::internal::Acos::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd),
                   ulpgrad::fp64::acos(xd)))
                g |= kFp64AcosOpAgrees;
            if(same_value(
                   alpaka::math::internal::Pow::Op<ulpgrad::alpaka::MathImpl, double, double>{}(
                       mathImpl, xd, yd),
                   ulpgrad::fp64::pow(xd, yd)))
                g |= kFp64PowOpAgrees;
            if(same_value(
                   alpaka::math::internal::Sqrt::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd),
                   ulpgrad::fp64::sqrt(xd)))
                g |= kFp64SqrtOpAgrees;
            if(same_value(
                   alpaka::math::internal::Cbrt::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd),
                   ulpgrad::fp64::cbrt(xd)))
                g |= kFp64CbrtOpAgrees;
            if(same_value(
                   alpaka::math::internal::Tan::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd),
                   ulpgrad::fp64::tan(xd)))
                g |= kFp64TanOpAgrees;
            if(same_value(
                   alpaka::math::internal::Atan::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd),
                   ulpgrad::fp64::atan(xd)))
                g |= kFp64AtanOpAgrees;
            if(same_value(
                   alpaka::math::internal::Sinh::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd),
                   ulpgrad::fp64::sinh(xd)))
                g |= kFp64SinhOpAgrees;
            if(same_value(
                   alpaka::math::internal::Cosh::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd),
                   ulpgrad::fp64::cosh(xd)))
                g |= kFp64CoshOpAgrees;
            if(same_value(
                   alpaka::math::internal::Asinh::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd),
                   ulpgrad::fp64::asinh(xd)))
                g |= kFp64AsinhOpAgrees;
            if(same_value(
                   alpaka::math::internal::Acosh::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd),
                   ulpgrad::fp64::acosh(xd)))
                g |= kFp64AcoshOpAgrees;
            if(same_value(
                   alpaka::math::internal::Atanh::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd),
                   ulpgrad::fp64::atanh(xd)))
                g |= kFp64AtanhOpAgrees;
            if(same_value(
                   alpaka::math::internal::Log10::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd),
                   ulpgrad::fp64::log10(xd)))
                g |= kFp64Log10OpAgrees;
            if(same_value(
                   alpaka::math::internal::Fmod::Op<ulpgrad::alpaka::MathImpl, double, double>{}(
                       mathImpl, xd, yd),
                   ulpgrad::fp64::fmod(xd, yd)))
                g |= kFp64FmodOpAgrees;
            if(same_value(
                   alpaka::math::internal::Remainder::Op<ulpgrad::alpaka::MathImpl, double, double>{}(
                       mathImpl, xd, yd),
                   ulpgrad::fp64::remainder(xd, yd)))
                g |= kFp64RemainderOpAgrees;
            if(same_value(
                   alpaka::math::internal::Fma::Op<ulpgrad::alpaka::MathImpl, double, double, double>{}(
                       mathImpl, xd, yd, yd),
                   ulpgrad::fp64::fma(xd, yd, yd)))
                g |= kFp64FmaOpAgrees;
            if(same_value(
                   alpaka::math::internal::Abs::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd),
                   ulpgrad::fp64::abs(xd)))
                g |= kFp64AbsOpAgrees;
            if(same_value(
                   alpaka::math::internal::Copysign::Op<ulpgrad::alpaka::MathImpl, double, double>{}(
                       mathImpl, xd, yd),
                   ulpgrad::fp64::copysign(xd, yd)))
                g |= kFp64CopysignOpAgrees;
            if(alpaka::math::internal::Isnan::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd) ==
               ulpgrad::fp64::isnan(xd))
                g |= kFp64IsnanOpAgrees;
            if(alpaka::math::internal::Isinf::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd) ==
               ulpgrad::fp64::isinf(xd))
                g |= kFp64IsinfOpAgrees;
            if(alpaka::math::internal::Isfinite::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd) ==
               ulpgrad::fp64::isfinite(xd))
                g |= kFp64IsfiniteOpAgrees;
            if(same_value(
                   alpaka::math::internal::Ceil::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd),
                   ulpgrad::fp64::ceil(xd)))
                g |= kFp64CeilOpAgrees;
            if(same_value(
                   alpaka::math::internal::Floor::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd),
                   ulpgrad::fp64::floor(xd)))
                g |= kFp64FloorOpAgrees;
            if(same_value(
                   alpaka::math::internal::Trunc::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd),
                   ulpgrad::fp64::trunc(xd)))
                g |= kFp64TruncOpAgrees;
            if(same_value(
                   alpaka::math::internal::Round::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd),
                   ulpgrad::fp64::round(xd)))
                g |= kFp64RoundOpAgrees;
            if(alpaka::math::internal::Lround::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd) ==
               ulpgrad::fp64::lround(xd))
                g |= kFp64LroundOpAgrees;
            if(alpaka::math::internal::Llround::Op<ulpgrad::alpaka::MathImpl, double>{}(mathImpl, xd) ==
               ulpgrad::fp64::llround(xd))
                g |= kFp64LlroundOpAgrees;
            if(same_value(
                   alpaka::math::internal::Min::Op<ulpgrad::alpaka::MathImpl, double, double>{}(
                       mathImpl, xd, yd),
                   ulpgrad::fp64::min(xd, yd)))
                g |= kFp64MinOpAgrees;
            if(same_value(
                   alpaka::math::internal::Max::Op<ulpgrad::alpaka::MathImpl, double, double>{}(
                       mathImpl, xd, yd),
                   ulpgrad::fp64::max(xd, yd)))
                g |= kFp64MaxOpAgrees;
            flags64[i] = g;
        }
    }
};

// The complex half: all 23 complex specializations against ulpgrad::*, in a
// kernel of its own so neither translation lives inside another's frame.
struct ComplexProbeKernel
{
    template<typename T_Acc>
    ALPAKA_FN_ACC void operator()(
        T_Acc const& acc,
        alpaka::concepts::IDataSource auto const& zRe,
        alpaka::concepts::IDataSource auto const& zIm,
        alpaka::concepts::IDataSource auto const& wRe,
        alpaka::concepts::IDataSource auto const& wIm,
        alpaka::concepts::IMdSpan auto flagsComplex,
        std::uint32_t size) const
    {
        auto const mathImpl = ulpgrad::alpaka::mathImpl;
        for(auto [i] :
            alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::threadsInGrid, alpaka::IdxRange{size}))
        {
            ulpgrad::complex const z{zRe[i], zIm[i]};
            ulpgrad::complex const w{wRe[i], wIm[i]};
            std::uint64_t c = 0u;
            if(same_value(
                   alpaka::math::internal::Abs::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>{}(mathImpl, z),
                   ulpgrad::abs(z)))
                c |= kComplexAbsOpAgrees;
            if(same_value(
                   alpaka::math::internal::Acos::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>{}(mathImpl, z),
                   ulpgrad::acos(z)))
                c |= kComplexAcosOpAgrees;
            if(same_value(
                   alpaka::math::internal::Acosh::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>{}(mathImpl, z),
                   ulpgrad::acosh(z)))
                c |= kComplexAcoshOpAgrees;
            if(same_value(
                   alpaka::math::internal::Arg::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>{}(mathImpl, z),
                   ulpgrad::arg(z)))
                c |= kComplexArgOpAgrees;
            if(same_value(
                   alpaka::math::internal::Asin::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>{}(mathImpl, z),
                   ulpgrad::asin(z)))
                c |= kComplexAsinOpAgrees;
            if(same_value(
                   alpaka::math::internal::Asinh::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>{}(mathImpl, z),
                   ulpgrad::asinh(z)))
                c |= kComplexAsinhOpAgrees;
            if(same_value(
                   alpaka::math::internal::Atan::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>{}(mathImpl, z),
                   ulpgrad::atan(z)))
                c |= kComplexAtanOpAgrees;
            if(same_value(
                   alpaka::math::internal::Atanh::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>{}(mathImpl, z),
                   ulpgrad::atanh(z)))
                c |= kComplexAtanhOpAgrees;
            if(same_value(
                   alpaka::math::internal::Conj::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>{}(mathImpl, z),
                   ulpgrad::conj(z)))
                c |= kComplexConjOpAgrees;
            if(same_value(
                   alpaka::math::internal::Cos::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>{}(mathImpl, z),
                   ulpgrad::cos(z)))
                c |= kComplexCosOpAgrees;
            if(same_value(
                   alpaka::math::internal::Cosh::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>{}(mathImpl, z),
                   ulpgrad::cosh(z)))
                c |= kComplexCoshOpAgrees;
            if(same_value(
                   alpaka::math::internal::Exp::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>{}(mathImpl, z),
                   ulpgrad::exp(z)))
                c |= kComplexExpOpAgrees;
            if(same_value(
                   alpaka::math::internal::Log::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>{}(mathImpl, z),
                   ulpgrad::log(z)))
                c |= kComplexLogOpAgrees;
            if(same_value(
                   alpaka::math::internal::Log2::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>{}(mathImpl, z),
                   ulpgrad::log2(z)))
                c |= kComplexLog2OpAgrees;
            if(same_value(
                   alpaka::math::internal::Log10::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>{}(mathImpl, z),
                   ulpgrad::log10(z)))
                c |= kComplexLog10OpAgrees;
            if(same_value(
                   alpaka::math::internal::Pow::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex,
                                                ulpgrad::complex>{}(mathImpl, z, w),
                   ulpgrad::pow(z, w)))
                c |= kComplexPowOpAgrees;
            if(same_value(
                   alpaka::math::internal::Rsqrt::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>{}(mathImpl, z),
                   ulpgrad::rsqrt(z)))
                c |= kComplexRsqrtOpAgrees;
            if(same_value(
                   alpaka::math::internal::Sin::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>{}(mathImpl, z),
                   ulpgrad::sin(z)))
                c |= kComplexSinOpAgrees;
            if(same_value(
                   alpaka::math::internal::Sinh::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>{}(mathImpl, z),
                   ulpgrad::sinh(z)))
                c |= kComplexSinhOpAgrees;
            ulpgrad::complex directSin{0.0f, 0.0f};
            ulpgrad::complex directCos{0.0f, 0.0f};
            ulpgrad::sincos(z, &directSin, &directCos);
            ulpgrad::complex opSin{0.0f, 0.0f};
            ulpgrad::complex opCos{0.0f, 0.0f};
            alpaka::math::internal::SinCos::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>{}(
                mathImpl, z, opSin, opCos);
            if(same_value(opSin, directSin) && same_value(opCos, directCos))
                c |= kComplexSinCosOpAgrees;
            if(same_value(
                   alpaka::math::internal::Sqrt::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>{}(mathImpl, z),
                   ulpgrad::sqrt(z)))
                c |= kComplexSqrtOpAgrees;
            if(same_value(
                   alpaka::math::internal::Tan::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>{}(mathImpl, z),
                   ulpgrad::tan(z)))
                c |= kComplexTanOpAgrees;
            if(same_value(
                   alpaka::math::internal::Tanh::Op<ulpgrad::alpaka::MathImpl, ulpgrad::complex>{}(mathImpl, z),
                   ulpgrad::tanh(z)))
                c |= kComplexTanhOpAgrees;
            flagsComplex[i] = c;
        }
    }
};

// The fp64 complex half: all 23 fp64 complex specializations against
// ulpgrad::fp64::*, in a kernel of its own so neither translation lives inside
// another's frame.
struct Fp64ComplexProbeKernel
{
    template<typename T_Acc>
    ALPAKA_FN_ACC void operator()(
        T_Acc const& acc,
        alpaka::concepts::IDataSource auto const& zRe,
        alpaka::concepts::IDataSource auto const& zIm,
        alpaka::concepts::IDataSource auto const& wRe,
        alpaka::concepts::IDataSource auto const& wIm,
        alpaka::concepts::IMdSpan auto flagsFp64Complex,
        std::uint32_t size) const
    {
        auto const mathImpl = ulpgrad::alpaka::mathImpl;
        for(auto [i] :
            alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::threadsInGrid, alpaka::IdxRange{size}))
        {
            ulpgrad::fp64::complex const z{zRe[i], zIm[i]};
            ulpgrad::fp64::complex const w{wRe[i], wIm[i]};
            std::uint64_t h = 0u;
            if(same_value(
                   alpaka::math::internal::Abs::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>{}(
                       mathImpl, z),
                   ulpgrad::fp64::abs(z)))
                h |= kFp64ComplexAbsOpAgrees;
            if(same_value(
                   alpaka::math::internal::Acos::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>{}(
                       mathImpl, z),
                   ulpgrad::fp64::acos(z)))
                h |= kFp64ComplexAcosOpAgrees;
            if(same_value(
                   alpaka::math::internal::Acosh::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>{}(
                       mathImpl, z),
                   ulpgrad::fp64::acosh(z)))
                h |= kFp64ComplexAcoshOpAgrees;
            if(same_value(
                   alpaka::math::internal::Arg::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>{}(
                       mathImpl, z),
                   ulpgrad::fp64::arg(z)))
                h |= kFp64ComplexArgOpAgrees;
            if(same_value(
                   alpaka::math::internal::Asin::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>{}(
                       mathImpl, z),
                   ulpgrad::fp64::asin(z)))
                h |= kFp64ComplexAsinOpAgrees;
            if(same_value(
                   alpaka::math::internal::Asinh::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>{}(
                       mathImpl, z),
                   ulpgrad::fp64::asinh(z)))
                h |= kFp64ComplexAsinhOpAgrees;
            if(same_value(
                   alpaka::math::internal::Atan::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>{}(
                       mathImpl, z),
                   ulpgrad::fp64::atan(z)))
                h |= kFp64ComplexAtanOpAgrees;
            if(same_value(
                   alpaka::math::internal::Atanh::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>{}(
                       mathImpl, z),
                   ulpgrad::fp64::atanh(z)))
                h |= kFp64ComplexAtanhOpAgrees;
            if(same_value(
                   alpaka::math::internal::Conj::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>{}(
                       mathImpl, z),
                   ulpgrad::fp64::conj(z)))
                h |= kFp64ComplexConjOpAgrees;
            if(same_value(
                   alpaka::math::internal::Cos::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>{}(
                       mathImpl, z),
                   ulpgrad::fp64::cos(z)))
                h |= kFp64ComplexCosOpAgrees;
            if(same_value(
                   alpaka::math::internal::Cosh::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>{}(
                       mathImpl, z),
                   ulpgrad::fp64::cosh(z)))
                h |= kFp64ComplexCoshOpAgrees;
            if(same_value(
                   alpaka::math::internal::Exp::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>{}(
                       mathImpl, z),
                   ulpgrad::fp64::exp(z)))
                h |= kFp64ComplexExpOpAgrees;
            if(same_value(
                   alpaka::math::internal::Log::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>{}(
                       mathImpl, z),
                   ulpgrad::fp64::log(z)))
                h |= kFp64ComplexLogOpAgrees;
            if(same_value(
                   alpaka::math::internal::Log2::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>{}(
                       mathImpl, z),
                   ulpgrad::fp64::log2(z)))
                h |= kFp64ComplexLog2OpAgrees;
            if(same_value(
                   alpaka::math::internal::Log10::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>{}(
                       mathImpl, z),
                   ulpgrad::fp64::log10(z)))
                h |= kFp64ComplexLog10OpAgrees;
            if(same_value(
                   alpaka::math::internal::Pow::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex,
                                                      ulpgrad::fp64::complex>{}(mathImpl, z, w),
                   ulpgrad::fp64::pow(z, w)))
                h |= kFp64ComplexPowOpAgrees;
            if(same_value(
                   alpaka::math::internal::Rsqrt::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>{}(
                       mathImpl, z),
                   ulpgrad::fp64::rsqrt(z)))
                h |= kFp64ComplexRsqrtOpAgrees;
            if(same_value(
                   alpaka::math::internal::Sin::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>{}(
                       mathImpl, z),
                   ulpgrad::fp64::sin(z)))
                h |= kFp64ComplexSinOpAgrees;
            if(same_value(
                   alpaka::math::internal::Sinh::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>{}(
                       mathImpl, z),
                   ulpgrad::fp64::sinh(z)))
                h |= kFp64ComplexSinhOpAgrees;
            ulpgrad::fp64::complex directSin{0.0, 0.0};
            ulpgrad::fp64::complex directCos{0.0, 0.0};
            ulpgrad::fp64::sincos(z, &directSin, &directCos);
            ulpgrad::fp64::complex opSin{0.0, 0.0};
            ulpgrad::fp64::complex opCos{0.0, 0.0};
            alpaka::math::internal::SinCos::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>{}(
                mathImpl, z, opSin, opCos);
            if(same_value(opSin, directSin) && same_value(opCos, directCos))
                h |= kFp64ComplexSinCosOpAgrees;
            if(same_value(
                   alpaka::math::internal::Sqrt::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>{}(
                       mathImpl, z),
                   ulpgrad::fp64::sqrt(z)))
                h |= kFp64ComplexSqrtOpAgrees;
            if(same_value(
                   alpaka::math::internal::Tan::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>{}(
                       mathImpl, z),
                   ulpgrad::fp64::tan(z)))
                h |= kFp64ComplexTanOpAgrees;
            if(same_value(
                   alpaka::math::internal::Tanh::Op<ulpgrad::alpaka::MathImpl, ulpgrad::fp64::complex>{}(
                       mathImpl, z),
                   ulpgrad::fp64::tanh(z)))
                h |= kFp64ComplexTanhOpAgrees;
            flagsFp64Complex[i] = h;
        }
    }
};

auto bits_of(float v) -> std::uint32_t
{
    return std::bit_cast<std::uint32_t>(v);
}

auto is_nan(float v) -> bool
{
    return (bits_of(v) & 0x7FFFFFFFu) > 0x7F800000u;
}

// Monotone key over the float ordering, so the distance counts representable
// values and not raw bit patterns. 64-bit, because -inf to +inf does not fit a
// 32-bit difference.
auto ordering_key(float v) -> std::int64_t
{
    std::uint32_t const b = bits_of(v);
    return (b & 0x80000000u) ? -static_cast<std::int64_t>(b & 0x7FFFFFFFu) : static_cast<std::int64_t>(b);
}

auto ulp_distance(float a, float b) -> std::uint64_t
{
    std::int64_t const d = ordering_key(a) - ordering_key(b);
    return static_cast<std::uint64_t>(d < 0 ? -d : d);
}

void print_value(float ulpgrad_value, float alpaka_value)
{
    if(is_nan(ulpgrad_value) || is_nan(alpaka_value))
    {
        std::printf("  %-14s 0x%08x  %-14s 0x%08x  %5s", "nan", bits_of(ulpgrad_value), "nan", bits_of(alpaka_value), "-");
        return;
    }
    std::printf(
        "  %-14.8g 0x%08x  %-14.8g 0x%08x  %5llu",
        static_cast<double>(ulpgrad_value),
        bits_of(ulpgrad_value),
        static_cast<double>(alpaka_value),
        bits_of(alpaka_value),
        static_cast<unsigned long long>(ulp_distance(ulpgrad_value, alpaka_value)));
}

auto run(auto const deviceSpec, auto const computeExec) -> int
{
    using namespace alpaka;

    auto deviceSelector = onHost::makeDeviceSelector(deviceSpec);
    if(!deviceSelector.isAvailable())
        return EXIT_SUCCESS;

    onHost::Device device = deviceSelector.makeDevice(0);
    onHost::Queue queue = device.makeQueue();

    auto inputH = onHost::allocHost<float>(kCount);
    auto otherH = onHost::allocHostLike(inputH);
    auto expUlpgradH = onHost::allocHostLike(inputH);
    auto expAlpakaH = onHost::allocHostLike(inputH);
    auto logUlpgradH = onHost::allocHostLike(inputH);
    auto logAlpakaH = onHost::allocHostLike(inputH);
    auto flagsH = onHost::allocHost<std::uint64_t>(kCount);
    auto input64H = onHost::allocHost<double>(kCount);
    auto other64H = onHost::allocHostLike(input64H);
    auto flags64H = onHost::allocHost<std::uint64_t>(kCount);
    auto zReH = onHost::allocHost<float>(kCount);
    auto zImH = onHost::allocHostLike(zReH);
    auto wReH = onHost::allocHostLike(zReH);
    auto wImH = onHost::allocHostLike(zReH);
    auto flagsComplexH = onHost::allocHost<std::uint64_t>(kCount);
    auto zRe64H = onHost::allocHost<double>(kCount);
    auto zIm64H = onHost::allocHostLike(zRe64H);
    auto wRe64H = onHost::allocHostLike(zRe64H);
    auto wIm64H = onHost::allocHostLike(zRe64H);
    auto flagsFp64ComplexH = onHost::allocHost<std::uint64_t>(kCount);

    float const inputs[kCount] = {-3.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f, 10.0f};
    float const others[kCount] = {2.0f, -1.5f, 0.5f, 0.0f, 2.5f, 1.0f, 0.25f, -2.0f};
    double const inputs64[kCount] = {-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 10.0};
    double const others64[kCount] = {2.0, -1.5, 0.5, 0.0, 2.5, 1.0, 0.25, -2.0};
    float const zRe[kCount] = {0.0f, 1.0f, -1.0f, -1.0f, 0.0f, 0.5f, 2.5f, -2.0f};
    float const zIm[kCount] = {0.0f, 0.0f, 0.0f, -0.0f, 1.0f, -0.25f, 0.75f, 1.0f};
    float const wRe[kCount] = {2.0f, 0.0f, 0.5f, 0.5f, 1.0f, 1.0f, -1.5f, 0.5f};
    float const wIm[kCount] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.5f, 0.5f};
    double const zRe64[kCount] = {0.0, 1.0, -1.0, -1.0, 0.0, 0.5, 2.5, -2.0};
    double const zIm64[kCount] = {0.0, 0.0, 0.0, -0.0, 1.0, -0.25, 0.75, 1.0};
    double const wRe64[kCount] = {2.0, 0.0, 0.5, 0.5, 1.0, 1.0, -1.5, 0.5};
    double const wIm64[kCount] = {0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.5};
    for(std::uint32_t i = 0; i < kCount; ++i)
    {
        inputH[i] = inputs[i];
        otherH[i] = others[i];
        flagsH[i] = 0u;
        input64H[i] = inputs64[i];
        other64H[i] = others64[i];
        flags64H[i] = 0u;
        zReH[i] = zRe[i];
        zImH[i] = zIm[i];
        wReH[i] = wRe[i];
        wImH[i] = wIm[i];
        flagsComplexH[i] = 0u;
        zRe64H[i] = zRe64[i];
        zIm64H[i] = zIm64[i];
        wRe64H[i] = wRe64[i];
        wIm64H[i] = wIm64[i];
        flagsFp64ComplexH[i] = 0u;
    }

    auto inputD = onHost::allocLike(device, inputH);
    auto otherD = onHost::allocLike(device, inputH);
    auto expUlpgradD = onHost::allocLike(device, inputH);
    auto expAlpakaD = onHost::allocLike(device, inputH);
    auto logUlpgradD = onHost::allocLike(device, inputH);
    auto logAlpakaD = onHost::allocLike(device, inputH);
    auto flagsD = onHost::allocLike(device, flagsH);
    auto input64D = onHost::allocLike(device, input64H);
    auto other64D = onHost::allocLike(device, input64H);
    auto flags64D = onHost::allocLike(device, flags64H);
    auto zReD = onHost::allocLike(device, zReH);
    auto zImD = onHost::allocLike(device, zImH);
    auto wReD = onHost::allocLike(device, wReH);
    auto wImD = onHost::allocLike(device, wImH);
    auto flagsComplexD = onHost::allocLike(device, flagsComplexH);
    auto zRe64D = onHost::allocLike(device, zRe64H);
    auto zIm64D = onHost::allocLike(device, zIm64H);
    auto wRe64D = onHost::allocLike(device, wRe64H);
    auto wIm64D = onHost::allocLike(device, wIm64H);
    auto flagsFp64ComplexD = onHost::allocLike(device, flagsFp64ComplexH);

    onHost::memcpy(queue, inputD, inputH);
    onHost::memcpy(queue, otherD, otherH);
    onHost::memcpy(queue, input64D, input64H);
    onHost::memcpy(queue, other64D, other64H);
    onHost::memcpy(queue, zReD, zReH);
    onHost::memcpy(queue, zImD, zImH);
    onHost::memcpy(queue, wReD, wReH);
    onHost::memcpy(queue, wImD, wImH);
    onHost::memcpy(queue, zRe64D, zRe64H);
    onHost::memcpy(queue, zIm64D, zIm64H);
    onHost::memcpy(queue, wRe64D, wRe64H);
    onHost::memcpy(queue, wIm64D, wIm64H);
    // One thread per point: CpuSerial declares one thread per block, and eight
    // blocks keep the same shape on the GPU.
    auto const frameSpec = onHost::FrameSpec{kCount, 1u, computeExec};
    queue.enqueue(
        frameSpec,
        ProbeKernel{},
        inputD,
        otherD,
        expUlpgradD,
        expAlpakaD,
        logUlpgradD,
        logAlpakaD,
        flagsD,
        kCount);
    queue.enqueue(
        frameSpec,
        Fp64ProbeKernel{},
        input64D,
        other64D,
        flags64D,
        kCount);
    queue.enqueue(
        frameSpec,
        ComplexProbeKernel{},
        zReD,
        zImD,
        wReD,
        wImD,
        flagsComplexD,
        kCount);
    queue.enqueue(
        frameSpec,
        Fp64ComplexProbeKernel{},
        zRe64D,
        zIm64D,
        wRe64D,
        wIm64D,
        flagsFp64ComplexD,
        kCount);
    onHost::memcpy(queue, expUlpgradH, expUlpgradD);
    onHost::memcpy(queue, expAlpakaH, expAlpakaD);
    onHost::memcpy(queue, logUlpgradH, logUlpgradD);
    onHost::memcpy(queue, logAlpakaH, logAlpakaD);
    onHost::memcpy(queue, flagsH, flagsD);
    onHost::memcpy(queue, flags64H, flags64D);
    onHost::memcpy(queue, flagsComplexH, flagsComplexD);
    onHost::memcpy(queue, flagsFp64ComplexH, flagsFp64ComplexD);
    onHost::wait(queue);

    std::printf(
        "\nbackend: api %s, device %s, executor %s\n",
        deviceSpec.getApi().getName().c_str(),
        deviceSpec.getDeviceKind().getName().c_str(),
        onHost::demangledName(computeExec).c_str());

    std::printf("\nexp\n");
    std::printf("  %-14s %-14s %-10s  %-14s %-10s  %5s\n", "x", "ulpgrad::exp", "bits", "alpaka::math::exp", "bits", "dULP");
    for(std::uint32_t i = 0; i < kCount; ++i)
    {
        std::printf("  %-14.8g", static_cast<double>(inputH[i]));
        print_value(expUlpgradH[i], expAlpakaH[i]);
        std::printf("\n");
    }

    std::printf("\nlog\n");
    std::printf("  %-14s %-14s %-10s  %-14s %-10s  %5s\n", "x", "ulpgrad::log", "bits", "alpaka::math::log", "bits", "dULP");
    for(std::uint32_t i = 0; i < kCount; ++i)
    {
        std::printf("  %-14.8g", static_cast<double>(inputH[i]));
        print_value(logUlpgradH[i], logAlpakaH[i]);
        std::printf("\n");
    }

    struct Counter
    {
        std::uint64_t flag;
        char const* label;
    };
    Counter const counters[] = {
        {kExpOpAgrees, "Exp::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::exp"},
        {kLogOpAgrees, "Log::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::log"},
        {kExpAdlAgrees, "ADL through alpaka::math::exp(probe::TaggedFloat)"},
        {kLogAdlAgrees, "ADL through alpaka::math::log(probe::TaggedFloat)"},
        {kLog2OpAgrees, "Log2::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::log2"},
        {kRsqrtOpAgrees, "Rsqrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::rsqrt"},
        {kTanhOpAgrees, "Tanh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::tanh"},
        {kErfOpAgrees, "Erf::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::erf"},
        {kSinOpAgrees, "Sin::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::sin"},
        {kCosOpAgrees, "Cos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::cos"},
        {kSinCosOpAgrees, "SinCos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::sincos"},
        {kAtan2OpAgrees, "Atan2::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::atan2"},
        {kAsinOpAgrees, "Asin::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::asin"},
        {kAcosOpAgrees, "Acos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::acos"},
        {kPowOpAgrees, "Pow::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::pow"},
        {kSqrtOpAgrees, "Sqrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::sqrt"},
        {kCbrtOpAgrees, "Cbrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::cbrt"},
        {kTanOpAgrees, "Tan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::tan"},
        {kAtanOpAgrees, "Atan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::atan"},
        {kSinhOpAgrees, "Sinh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::sinh"},
        {kCoshOpAgrees, "Cosh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::cosh"},
        {kAsinhOpAgrees, "Asinh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::asinh"},
        {kAcoshOpAgrees, "Acosh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::acosh"},
        {kAtanhOpAgrees, "Atanh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::atanh"},
        {kLog10OpAgrees, "Log10::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::log10"},
        {kFmodOpAgrees, "Fmod::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fmod"},
        {kRemainderOpAgrees, "Remainder::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::remainder"},
        {kFmaOpAgrees, "Fma::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fma"},
        {kAbsOpAgrees, "Abs::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::abs"},
        {kCopysignOpAgrees, "Copysign::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::copysign"},
        {kIsnanOpAgrees, "Isnan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::isnan"},
        {kIsinfOpAgrees, "Isinf::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::isinf"},
        {kIsfiniteOpAgrees, "Isfinite::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::isfinite"},
        {kCeilOpAgrees, "Ceil::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::ceil"},
        {kFloorOpAgrees, "Floor::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::floor"},
        {kTruncOpAgrees, "Trunc::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::trunc"},
        {kRoundOpAgrees, "Round::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::round"},
        {kLroundOpAgrees, "Lround::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::lround"},
        {kLlroundOpAgrees, "Llround::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::llround"},
        {kMinOpAgrees, "Min::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::min"},
        {kMaxOpAgrees, "Max::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::max"},
    };
    Counter const countersFp64[] = {
        {kFp64ExpOpAgrees, "fp64 Exp::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::exp"},
        {kFp64LogOpAgrees, "fp64 Log::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::log"},
        {kFp64Log2OpAgrees, "fp64 Log2::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::log2"},
        {kFp64RsqrtOpAgrees, "fp64 Rsqrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::rsqrt"},
        {kFp64TanhOpAgrees, "fp64 Tanh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::tanh"},
        {kFp64ErfOpAgrees, "fp64 Erf::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::erf"},
        {kFp64SinOpAgrees, "fp64 Sin::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::sin"},
        {kFp64CosOpAgrees, "fp64 Cos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::cos"},
        {kFp64SinCosOpAgrees, "fp64 SinCos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::sincos"},
        {kFp64Atan2OpAgrees, "fp64 Atan2::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::atan2"},
        {kFp64AsinOpAgrees, "fp64 Asin::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::asin"},
        {kFp64AcosOpAgrees, "fp64 Acos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::acos"},
        {kFp64PowOpAgrees, "fp64 Pow::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::pow"},
        {kFp64SqrtOpAgrees, "fp64 Sqrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::sqrt"},
        {kFp64CbrtOpAgrees, "fp64 Cbrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::cbrt"},
        {kFp64TanOpAgrees, "fp64 Tan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::tan"},
        {kFp64AtanOpAgrees, "fp64 Atan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::atan"},
        {kFp64SinhOpAgrees, "fp64 Sinh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::sinh"},
        {kFp64CoshOpAgrees, "fp64 Cosh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::cosh"},
        {kFp64AsinhOpAgrees, "fp64 Asinh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::asinh"},
        {kFp64AcoshOpAgrees, "fp64 Acosh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::acosh"},
        {kFp64AtanhOpAgrees, "fp64 Atanh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::atanh"},
        {kFp64Log10OpAgrees, "fp64 Log10::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::log10"},
        {kFp64FmodOpAgrees, "fp64 Fmod::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::fmod"},
        {kFp64RemainderOpAgrees, "fp64 Remainder::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::remainder"},
        {kFp64FmaOpAgrees, "fp64 Fma::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::fma"},
        {kFp64AbsOpAgrees, "fp64 Abs::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::abs"},
        {kFp64CopysignOpAgrees, "fp64 Copysign::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::copysign"},
        {kFp64IsnanOpAgrees, "fp64 Isnan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::isnan"},
        {kFp64IsinfOpAgrees, "fp64 Isinf::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::isinf"},
        {kFp64IsfiniteOpAgrees, "fp64 Isfinite::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::isfinite"},
        {kFp64CeilOpAgrees, "fp64 Ceil::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::ceil"},
        {kFp64FloorOpAgrees, "fp64 Floor::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::floor"},
        {kFp64TruncOpAgrees, "fp64 Trunc::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::trunc"},
        {kFp64RoundOpAgrees, "fp64 Round::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::round"},
        {kFp64LroundOpAgrees, "fp64 Lround::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::lround"},
        {kFp64LlroundOpAgrees, "fp64 Llround::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::llround"},
        {kFp64MinOpAgrees, "fp64 Min::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::min"},
        {kFp64MaxOpAgrees, "fp64 Max::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::max"},
    };
    Counter const countersComplex[] = {
        {kComplexAbsOpAgrees, "Complex Abs::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::abs"},
        {kComplexAcosOpAgrees, "Complex Acos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::acos"},
        {kComplexAcoshOpAgrees, "Complex Acosh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::acosh"},
        {kComplexArgOpAgrees, "Complex Arg::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::arg"},
        {kComplexAsinOpAgrees, "Complex Asin::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::asin"},
        {kComplexAsinhOpAgrees, "Complex Asinh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::asinh"},
        {kComplexAtanOpAgrees, "Complex Atan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::atan"},
        {kComplexAtanhOpAgrees, "Complex Atanh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::atanh"},
        {kComplexConjOpAgrees, "Complex Conj::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::conj"},
        {kComplexCosOpAgrees, "Complex Cos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::cos"},
        {kComplexCoshOpAgrees, "Complex Cosh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::cosh"},
        {kComplexExpOpAgrees, "Complex Exp::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::exp"},
        {kComplexLogOpAgrees, "Complex Log::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::log"},
        {kComplexLog2OpAgrees, "Complex Log2::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::log2"},
        {kComplexLog10OpAgrees, "Complex Log10::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::log10"},
        {kComplexPowOpAgrees, "Complex Pow::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::pow"},
        {kComplexRsqrtOpAgrees, "Complex Rsqrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::rsqrt"},
        {kComplexSinOpAgrees, "Complex Sin::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::sin"},
        {kComplexSinhOpAgrees, "Complex Sinh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::sinh"},
        {kComplexSinCosOpAgrees, "Complex SinCos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::sincos"},
        {kComplexSqrtOpAgrees, "Complex Sqrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::sqrt"},
        {kComplexTanOpAgrees, "Complex Tan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::tan"},
        {kComplexTanhOpAgrees, "Complex Tanh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::tanh"},
    };
    Counter const countersFp64Complex[] = {
        {kFp64ComplexAbsOpAgrees, "Fp64Complex Abs::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::abs"},
        {kFp64ComplexAcosOpAgrees, "Fp64Complex Acos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::acos"},
        {kFp64ComplexAcoshOpAgrees, "Fp64Complex Acosh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::acosh"},
        {kFp64ComplexArgOpAgrees, "Fp64Complex Arg::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::arg"},
        {kFp64ComplexAsinOpAgrees, "Fp64Complex Asin::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::asin"},
        {kFp64ComplexAsinhOpAgrees, "Fp64Complex Asinh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::asinh"},
        {kFp64ComplexAtanOpAgrees, "Fp64Complex Atan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::atan"},
        {kFp64ComplexAtanhOpAgrees, "Fp64Complex Atanh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::atanh"},
        {kFp64ComplexConjOpAgrees, "Fp64Complex Conj::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::conj"},
        {kFp64ComplexCosOpAgrees, "Fp64Complex Cos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::cos"},
        {kFp64ComplexCoshOpAgrees, "Fp64Complex Cosh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::cosh"},
        {kFp64ComplexExpOpAgrees, "Fp64Complex Exp::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::exp"},
        {kFp64ComplexLogOpAgrees, "Fp64Complex Log::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::log"},
        {kFp64ComplexLog2OpAgrees, "Fp64Complex Log2::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::log2"},
        {kFp64ComplexLog10OpAgrees, "Fp64Complex Log10::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::log10"},
        {kFp64ComplexPowOpAgrees, "Fp64Complex Pow::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::pow"},
        {kFp64ComplexRsqrtOpAgrees, "Fp64Complex Rsqrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::rsqrt"},
        {kFp64ComplexSinOpAgrees, "Fp64Complex Sin::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::sin"},
        {kFp64ComplexSinhOpAgrees, "Fp64Complex Sinh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::sinh"},
        {kFp64ComplexSinCosOpAgrees, "Fp64Complex SinCos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::sincos"},
        {kFp64ComplexSqrtOpAgrees, "Fp64Complex Sqrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::sqrt"},
        {kFp64ComplexTanOpAgrees, "Fp64Complex Tan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::tan"},
        {kFp64ComplexTanhOpAgrees, "Fp64Complex Tanh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::tanh"},
    };
    std::printf("\nwiring on the device, %u points\n", kCount);
    bool allAgree = true;
    for(auto const& counter : counters)
    {
        std::uint32_t count = 0u;
        for(std::uint32_t i = 0; i < kCount; ++i)
            count += (flagsH[i] & counter.flag) ? 1u : 0u;
        std::printf("  %s : %u/%u\n", counter.label, count, kCount);
        allAgree = allAgree && count == kCount;
    }
    std::printf("\nfp64 wiring on the device, %u points\n", kCount);
    for(auto const& counter : countersFp64)
    {
        std::uint32_t count = 0u;
        for(std::uint32_t i = 0; i < kCount; ++i)
            count += (flags64H[i] & counter.flag) ? 1u : 0u;
        std::printf("  %s : %u/%u\n", counter.label, count, kCount);
        allAgree = allAgree && count == kCount;
    }
    std::printf("\ncomplex wiring on the device, %u points\n", kCount);
    for(auto const& counter : countersComplex)
    {
        std::uint32_t count = 0u;
        for(std::uint32_t i = 0; i < kCount; ++i)
            count += (flagsComplexH[i] & counter.flag) ? 1u : 0u;
        std::printf("  %s : %u/%u\n", counter.label, count, kCount);
        allAgree = allAgree && count == kCount;
    }
    std::printf("\nfp64 complex wiring on the device, %u points\n", kCount);
    for(auto const& counter : countersFp64Complex)
    {
        std::uint32_t count = 0u;
        for(std::uint32_t i = 0; i < kCount; ++i)
            count += (flagsFp64ComplexH[i] & counter.flag) ? 1u : 0u;
        std::printf("  %s : %u/%u\n", counter.label, count, kCount);
        allAgree = allAgree && count == kCount;
    }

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
