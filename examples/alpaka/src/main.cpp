// M3 proof: ulpgrad inside an alpaka 3 kernel.
//
// The kernel computes exp and log three ways and the host prints the bit
// pattern of every answer:
//   ulpgrad::exp            the library, called directly
//   alpaka::math::exp       alpaka's own path: StlMath (std::exp) on the host,
//                           CudaHipMath (::expf) on a device
//   Exp::Op<MathImpl>       the adapter of include/ulpgrad/alpaka/math_impl.h
//
// It also checks the wired adapter specializations (35 float functors, from
// Exp and Log through Max) against the direct call inside the kernel, and
// runs an ADL probe: a class-typed argument whose exp/log live in its own
// namespace. That is the one customization alpaka::math offers through the
// functor, and it is why a float argument cannot be redirected there.

#include <alpaka/alpaka.hpp>
#include <ulpgrad/alpaka/math_impl.h>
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
#include <ulpgrad/sign.h>
#include <ulpgrad/trig.h>

#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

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

// NaN-aware equality, and device-safe: two NaNs count as the same answer even
// when their payloads differ, which the bits column shows separately.
ULPGRAD_HD inline auto same_value(float a, float b) -> bool
{
    return a == b || (a != a && b != b);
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

    float const inputs[kCount] = {-3.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f, 10.0f};
    float const others[kCount] = {2.0f, -1.5f, 0.5f, 0.0f, 2.5f, 1.0f, 0.25f, -2.0f};
    for(std::uint32_t i = 0; i < kCount; ++i)
    {
        inputH[i] = inputs[i];
        otherH[i] = others[i];
        flagsH[i] = 0u;
    }

    auto inputD = onHost::allocLike(device, inputH);
    auto otherD = onHost::allocLike(device, inputH);
    auto expUlpgradD = onHost::allocLike(device, inputH);
    auto expAlpakaD = onHost::allocLike(device, inputH);
    auto logUlpgradD = onHost::allocLike(device, inputH);
    auto logAlpakaD = onHost::allocLike(device, inputH);
    auto flagsD = onHost::allocLike(device, flagsH);

    onHost::memcpy(queue, inputD, inputH);
    onHost::memcpy(queue, otherD, otherH);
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
    onHost::memcpy(queue, expUlpgradH, expUlpgradD);
    onHost::memcpy(queue, expAlpakaH, expAlpakaD);
    onHost::memcpy(queue, logUlpgradH, logUlpgradD);
    onHost::memcpy(queue, logAlpakaH, logAlpakaD);
    onHost::memcpy(queue, flagsH, flagsD);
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
