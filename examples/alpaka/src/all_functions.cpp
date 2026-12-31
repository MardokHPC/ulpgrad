// CPU parity: all twenty-one functions, under every enabled CPU executor, compared
// bit for bit against CpuSerial and against a plain host loop. Accuracy is the
// golden files' job; this checks that a parallel executor replicates the scalar answer.

#include <alpaka/alpaka.hpp>

#include <ulpgrad/erf.h>
#include <ulpgrad/exp.h>
#include <ulpgrad/gelu.h>
#include <ulpgrad/hypot.h>
#include <ulpgrad/inverse_trig.h>
#include <ulpgrad/log.h>
#include <ulpgrad/pow.h>
#include <ulpgrad/rsqrt.h>
#include <ulpgrad/sigmoid.h>
#include <ulpgrad/silu.h>
#include <ulpgrad/tanh.h>
#include <ulpgrad/trig.h>

#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#undef printf  // alpaka's SYCL header defines printf as a device macro; host output uses std::printf

namespace {

// Twenty-one functions, but sincos carries two outputs, so twenty-two numbers per
// point and twenty-two names here.
constexpr std::uint32_t kOutputs = 22;
constexpr std::uint32_t kPoints = 65536;

constexpr char const* kOutputNames[kOutputs] = {
    "exp",     "expm1",  "exp2",  "log",     "log2",   "log1p",    "erf",
    "erfc",    "gelu_tanh", "hypot", "atan2", "asin",   "acos",     "rsqrt",
    "sigmoid", "silu",   "tanh",  "sin",     "cos",    "sincos.sin", "sincos.cos", "pow"};

auto bits_of(float v) -> std::uint32_t
{
    return std::bit_cast<std::uint32_t>(v);
}

// Every function the library ships, on one (x, y) pair. Hand-written so a new
// public function shows up as a missing row instead of silently not existing.
ALPAKA_FN_ACC void compute_all(float x, float y, float* out)
{
    out[0] = ulpgrad::exp(x);
    out[1] = ulpgrad::expm1(x);
    out[2] = ulpgrad::exp2(x);
    out[3] = ulpgrad::log(x);
    out[4] = ulpgrad::log2(x);
    out[5] = ulpgrad::log1p(x);
    out[6] = ulpgrad::erf(x);
    out[7] = ulpgrad::erfc(x);
    out[8] = ulpgrad::gelu_tanh(x);
    out[9] = ulpgrad::hypot(x, y);
    out[10] = ulpgrad::atan2(y, x);
    out[11] = ulpgrad::asin(x);
    out[12] = ulpgrad::acos(x);
    out[13] = ulpgrad::rsqrt(x);
    out[14] = ulpgrad::sigmoid(x);
    out[15] = ulpgrad::silu(x);
    out[16] = ulpgrad::tanh(x);
    out[17] = ulpgrad::sin(x);
    out[18] = ulpgrad::cos(x);
    float sine = 0.0f;
    float cosine = 0.0f;
    ulpgrad::sincos(x, &sine, &cosine);
    out[19] = sine;
    out[20] = cosine;
    out[21] = ulpgrad::pow(x, y);
}

struct AllFunctionsKernel
{
    template<typename T_Acc>
    ALPAKA_FN_ACC void operator()(
        T_Acc const& acc,
        alpaka::concepts::IDataSource auto const& inX,
        alpaka::concepts::IDataSource auto const& inY,
        alpaka::concepts::IMdSpan auto out,
        std::uint32_t size) const
    {
        for(auto [i] :
            alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::threadsInGrid, alpaka::IdxRange{size}))
        {
            float values[kOutputs];
            compute_all(inX[i], inY[i], values);
            std::uint32_t const base = i * kOutputs;
            for(std::uint32_t f = 0; f < kOutputs; ++f)
                out[base + f] = values[f];
        }
    }
};

// Xorshift32: deterministic, host-side, so the grid does not depend on the
// standard library's distribution implementations.
auto next_bits(std::uint32_t& state) -> std::uint32_t
{
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

auto random_float(std::uint32_t& state) -> float
{
    return std::bit_cast<float>(next_bits(state));
}

// Bit patterns that exercise the edges: zeros, subnormal bounds, infinities,
// a NaN, and the values around 1 where every function changes branch.
constexpr std::uint32_t kSpecials[16] = {
    0x00000000u,  // +0
    0x80000000u,  // -0
    0x00000001u,  // smallest subnormal
    0x807FFFFFu,  // smallest negative subnormal
    0x007FFFFFu,  // largest subnormal
    0x00800000u,  // smallest normal
    0x7F7FFFFFu,  // largest finite
    0x7F800000u,  // +inf
    0xFF800000u,  // -inf
    0x7FC00000u,  // quiet NaN
    0x3F000000u,  // 0.5
    0x3F800000u,  // 1.0
    0xBF800000u,  // -1.0
    0xC0000000u,  // -2.0
    0x501502F9u,  // 1e30
    0xD01502F9u,  // -1e30
};

void fill_inputs(std::vector<float>& x, std::vector<float>& y)
{
    std::uint32_t const specials = 16;
    std::uint32_t const uniform = kPoints * 40 / 100;
    std::uint32_t const random = kPoints * 25 / 100;
    std::uint32_t const pow2 = kPoints * 15 / 100;
    std::uint32_t const tiny = kPoints - specials - uniform - random - pow2;

    std::uint32_t stateX = 0x5EED0001u;
    std::uint32_t stateY = 0x5EED0002u;
    for(std::uint32_t i = 0; i < kPoints; ++i)
    {
        float vx = 0.0f;
        float vy = 0.0f;
        if(i < specials)
        {
            vx = std::bit_cast<float>(kSpecials[i]);
            vy = std::bit_cast<float>(kSpecials[(i * 7u + 3u) % 16u]);
        }
        else if(i < specials + uniform)
        {
            float const t = static_cast<float>(i - specials) / static_cast<float>(uniform);
            vx = -32.0f + 64.0f * t;
            vy = 32.0f - 64.0f * t;
        }
        else if(i < specials + uniform + random)
        {
            vx = random_float(stateX);
            vy = random_float(stateY);
        }
        else if(i < specials + uniform + random + pow2)
        {
            std::uint32_t const k = i - specials - uniform - random;
            int const exponent = -149 + static_cast<int>(k % 277u);
            float const magnitude = std::ldexp(1.0f, exponent);
            vx = (k & 1u) ? -magnitude : magnitude;
            vy = (k & 2u) ? -magnitude : magnitude;
        }
        else
        {
            float const t = static_cast<float>(i) / static_cast<float>(tiny);
            vx = (t - 0.5f) * std::ldexp(1.0f, -20);
            vy = (0.5f - t) * std::ldexp(1.0f, -18);
        }
        x[i] = vx;
        y[i] = vy;
    }
}

auto short_name(std::string const& demangled) -> std::string
{
    auto const pos = demangled.rfind("::");
    return pos == std::string::npos ? demangled : demangled.substr(pos + 2);
}

struct RunResult
{
    std::string name;
    std::string device;
    std::vector<float> values;
    double milliseconds = 0.0;
    bool available = false;
};

auto run_backend(auto const& deviceSpec, auto const& computeExec, std::vector<float> const& x, std::vector<float> const& y)
    -> RunResult
{
    using namespace alpaka;
    RunResult result;
    result.name = short_name(onHost::demangledName(computeExec));
    result.device = deviceSpec.getDeviceKind().getName();
    if(!onHost::makeDeviceSelector(deviceSpec).isAvailable())
        return result;

    onHost::Device device = onHost::makeDeviceSelector(deviceSpec).makeDevice(0);
    onHost::Queue queue = device.makeQueue();

    auto xH = onHost::allocHost<float>(kPoints);
    auto yH = onHost::allocHost<float>(kPoints);
    auto outH = onHost::allocHost<float>(kPoints * kOutputs);
    for(std::uint32_t i = 0; i < kPoints; ++i)
    {
        xH[i] = x[i];
        yH[i] = y[i];
    }

    auto xD = onHost::allocLike(device, xH);
    auto yD = onHost::allocLike(device, yH);
    auto outD = onHost::allocLike(device, outH);
    onHost::memcpy(queue, xD, xH);
    onHost::memcpy(queue, yD, yH);

    auto const frameSpec = onHost::FrameSpec{kPoints, 1u, computeExec};
    auto const start = std::chrono::steady_clock::now();
    queue.enqueue(frameSpec, AllFunctionsKernel{}, xD, yD, outD, kPoints);
    onHost::wait(queue);
    auto const stop = std::chrono::steady_clock::now();
    result.milliseconds = std::chrono::duration<double, std::milli>(stop - start).count();

    onHost::memcpy(queue, outH, outD);
    onHost::wait(queue);
    result.values.resize(kPoints * kOutputs);
    for(std::uint32_t i = 0; i < kPoints * kOutputs; ++i)
        result.values[i] = outH[i];
    result.available = true;
    return result;
}

auto count_mismatches(std::vector<float> const& a, std::vector<float> const& b) -> std::uint64_t
{
    std::uint64_t mismatches = 0;
    for(std::size_t i = 0; i < a.size(); ++i)
        if(bits_of(a[i]) != bits_of(b[i]))
            ++mismatches;
    return mismatches;
}

void print_mismatch_rows(
    std::vector<float> const& reference,
    std::vector<float> const& other,
    std::string const& label)
{
    auto const per_output = kPoints * kOutputs;
    std::uint32_t printed = 0;
    for(std::size_t i = 0; i < per_output && printed < 10; ++i)
    {
        if(bits_of(reference[i]) != bits_of(other[i]))
        {
            std::uint32_t const point = static_cast<std::uint32_t>(i) / kOutputs;
            std::uint32_t const output = static_cast<std::uint32_t>(i) % kOutputs;
            std::printf(
                "    %s: %s point %u expected 0x%08x got 0x%08x\n",
                label.c_str(),
                kOutputNames[output],
                point,
                bits_of(reference[i]),
                bits_of(other[i]));
            ++printed;
        }
    }
}

}  // namespace

auto main() -> int
{
    using namespace alpaka;

    std::vector<float> x(kPoints);
    std::vector<float> y(kPoints);
    fill_inputs(x, y);

    std::vector<float> scalar(kPoints * kOutputs);
    for(std::uint32_t i = 0; i < kPoints; ++i)
        compute_all(x[i], y[i], &scalar[i * kOutputs]);

    std::vector<RunResult> results;
    auto const status = onHost::executeForEach(
        [&](alpaka::concepts::BackendSpec auto const& backend)
        {
            auto const deviceSpec = alpaka::onHost::DeviceSpec{backend};
            if(deviceSpec.getApi().getName() != "Host")
                return EXIT_SUCCESS;
            if(!onHost::makeDeviceSelector(deviceSpec).isAvailable())
                return EXIT_SUCCESS;
            results.push_back(run_backend(deviceSpec, alpaka::getExecutor(backend), x, y));
            return EXIT_SUCCESS;
        },
        onHost::allBackends(onHost::enabledDeviceSpecs, exec::enabledExecutors));

    std::printf("cpu parity: %u functions, %u outputs, %u points per output\n", 21u, kOutputs, kPoints);
    std::printf(
        "input grid: %u specials, uniform band, random bit patterns, powers of two 2^-149..2^127, tiny band\n\n",
        16u);

    if(results.empty())
    {
        std::printf("no CPU executor with an available device: nothing to compare\n");
        return EXIT_FAILURE;
    }

    RunResult const* serial = nullptr;
    for(auto const& result : results)
        if(result.name == "CpuSerial")
            serial = &result;

    if(!serial)
        std::printf("warning: CpuSerial not among the enabled executors, using the first result as reference\n");

    RunResult const& reference = serial ? *serial : results.front();

    std::printf(
        "%-16s %-10s %8s %10s %10s %8s\n",
        "executor",
        "device",
        "points",
        "vs serial",
        "vs scalar",
        "ms");
    std::uint64_t total_mismatches = 0;
    std::uint64_t total_vs_scalar = 0;
    for(auto const& result : results)
    {
        auto const vs_serial = count_mismatches(reference.values, result.values);
        auto const vs_scalar = count_mismatches(scalar, result.values);
        total_mismatches += vs_serial;
        total_vs_scalar += vs_scalar;
        std::printf(
            "%-16s %-10s %8llu %10llu %10llu %8.2f\n",
            result.name.c_str(),
            result.device.c_str(),
            static_cast<unsigned long long>(kPoints),
            static_cast<unsigned long long>(vs_serial),
            static_cast<unsigned long long>(vs_scalar),
            result.milliseconds);
        if(vs_serial != 0)
            print_mismatch_rows(reference.values, result.values, result.name + " vs serial");
        if(vs_scalar != 0)
            print_mismatch_rows(scalar, result.values, result.name + " vs scalar");
    }

    bool const parity_ok = serial && total_mismatches == 0 && total_vs_scalar == 0;
    std::printf(
        "\nbit parity across %zu enabled CPU executor(s): %s\n",
        results.size(),
        parity_ok ? "PASS" : "FAIL");
    return (status == EXIT_SUCCESS && parity_ok) ? EXIT_SUCCESS : EXIT_FAILURE;
}
