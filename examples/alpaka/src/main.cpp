// M3 proof: ulpgrad inside an alpaka 3 kernel.
//
// The kernel computes exp and log three ways and the host prints the bit
// pattern of every answer:
//   ulpgrad::exp            the library, called directly
//   alpaka::math::exp       alpaka's own path: StlMath (std::exp) on the host,
//                           CudaHipMath (::expf) on a device
//   Exp::Op<MathImpl>       the adapter of include/ulpgrad/alpaka/math_impl.h
//
// It also runs an ADL probe: a class-typed argument whose exp/log live in its
// own namespace. That is the one customization alpaka::math offers through the
// functor, and it is why a float argument cannot be redirected there.

#include <alpaka/alpaka.hpp>
#include <ulpgrad/alpaka/math_impl.h>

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
    auto expUlpgradH = onHost::allocHostLike(inputH);
    auto expAlpakaH = onHost::allocHostLike(inputH);
    auto logUlpgradH = onHost::allocHostLike(inputH);
    auto logAlpakaH = onHost::allocHostLike(inputH);
    auto flagsH = onHost::allocHost<std::uint32_t>(kCount);

    float const inputs[kCount] = {-3.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f, 10.0f};
    for(std::uint32_t i = 0; i < kCount; ++i)
    {
        inputH[i] = inputs[i];
        flagsH[i] = 0u;
    }

    auto inputD = onHost::allocLike(device, inputH);
    auto expUlpgradD = onHost::allocLike(device, inputH);
    auto expAlpakaD = onHost::allocLike(device, inputH);
    auto logUlpgradD = onHost::allocLike(device, inputH);
    auto logAlpakaD = onHost::allocLike(device, inputH);
    auto flagsD = onHost::allocLike(device, flagsH);

    onHost::memcpy(queue, inputD, inputH);
    // One thread per point: CpuSerial declares one thread per block, and eight
    // blocks keep the same shape on the GPU.
    auto const frameSpec = onHost::FrameSpec{kCount, 1u, computeExec};
    queue.enqueue(frameSpec, ProbeKernel{}, inputD, expUlpgradD, expAlpakaD, logUlpgradD, logAlpakaD, flagsD, kCount);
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

    std::uint32_t expOp = 0u;
    std::uint32_t logOp = 0u;
    std::uint32_t expAdl = 0u;
    std::uint32_t logAdl = 0u;
    for(std::uint32_t i = 0; i < kCount; ++i)
    {
        expOp += (flagsH[i] & kExpOpAgrees) ? 1u : 0u;
        logOp += (flagsH[i] & kLogOpAgrees) ? 1u : 0u;
        expAdl += (flagsH[i] & kExpAdlAgrees) ? 1u : 0u;
        logAdl += (flagsH[i] & kLogAdlAgrees) ? 1u : 0u;
    }
    std::printf("\nwiring on the device, %u points\n", kCount);
    std::printf("  Exp::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::exp : %u/%u\n", expOp, kCount);
    std::printf("  Log::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::log : %u/%u\n", logOp, kCount);
    std::printf("  ADL through alpaka::math::exp(probe::TaggedFloat) : %u/%u\n", expAdl, kCount);
    std::printf("  ADL through alpaka::math::log(probe::TaggedFloat) : %u/%u\n", logAdl, kCount);

    return (expOp == kCount && logOp == kCount && expAdl == kCount && logAdl == kCount) ? EXIT_SUCCESS : EXIT_FAILURE;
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
