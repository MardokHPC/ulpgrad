// M3 proof: ulpgrad inside an alpaka 3 kernel.
//
// The kernel computes exp and log three ways and the host prints the bit
// pattern of every answer:
//   ulpgrad::exp            the library, called directly
//   alpaka::math::exp       alpaka's own path: StlMath (std::exp) on the host,
//                           CudaHipMath (::expf) on a device
//   Exp::Op<MathImpl>       the adapter of include/ulpgrad/alpaka/math_impl.h
//
// It also checks the wired adapter specializations (27 float functors, from
// Exp and Log through Isfinite) against the direct call inside the kernel, and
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
#include <ulpgrad/pow.h>
#include <ulpgrad/predicates.h>
#include <ulpgrad/remainder.h>
#include <ulpgrad/roots.h>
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
constexpr std::uint32_t kExpOpAgrees = 1u << 0;
constexpr std::uint32_t kLogOpAgrees = 1u << 1;
constexpr std::uint32_t kExpAdlAgrees = 1u << 2;
constexpr std::uint32_t kLogAdlAgrees = 1u << 3;
constexpr std::uint32_t kSinOpAgrees = 1u << 4;
constexpr std::uint32_t kCosOpAgrees = 1u << 5;
constexpr std::uint32_t kSinCosOpAgrees = 1u << 6;
constexpr std::uint32_t kAtan2OpAgrees = 1u << 7;
constexpr std::uint32_t kAsinOpAgrees = 1u << 8;
constexpr std::uint32_t kAcosOpAgrees = 1u << 9;
constexpr std::uint32_t kPowOpAgrees = 1u << 10;
constexpr std::uint32_t kSqrtOpAgrees = 1u << 11;
constexpr std::uint32_t kCbrtOpAgrees = 1u << 12;
constexpr std::uint32_t kTanOpAgrees = 1u << 13;
constexpr std::uint32_t kAtanOpAgrees = 1u << 14;
constexpr std::uint32_t kSinhOpAgrees = 1u << 15;
constexpr std::uint32_t kCoshOpAgrees = 1u << 16;
constexpr std::uint32_t kAsinhOpAgrees = 1u << 17;
constexpr std::uint32_t kAcoshOpAgrees = 1u << 18;
constexpr std::uint32_t kAtanhOpAgrees = 1u << 19;
constexpr std::uint32_t kLog10OpAgrees = 1u << 20;
constexpr std::uint32_t kFmodOpAgrees = 1u << 21;
constexpr std::uint32_t kRemainderOpAgrees = 1u << 22;
constexpr std::uint32_t kFmaOpAgrees = 1u << 23;
constexpr std::uint32_t kAbsOpAgrees = 1u << 24;
constexpr std::uint32_t kCopysignOpAgrees = 1u << 25;
constexpr std::uint32_t kIsnanOpAgrees = 1u << 26;
constexpr std::uint32_t kIsinfOpAgrees = 1u << 27;
constexpr std::uint32_t kIsfiniteOpAgrees = 1u << 28;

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

            std::uint32_t f = 0u;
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
    auto flagsH = onHost::allocHost<std::uint32_t>(kCount);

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
        std::uint32_t flag;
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
