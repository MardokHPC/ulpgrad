// CPU parity: all forty-seven float32 scalar functions, under every enabled CPU
// executor, compared bit for bit against CpuSerial and against a plain host loop.
// Accuracy is the golden files' job; this checks that a parallel executor replicates
// the scalar answer. The complex layer is not part of this target.

#include <alpaka/alpaka.hpp>

#include <ulpgrad/erf.h>
#include <ulpgrad/exp.h>
#include <ulpgrad/fma.h>
#include <ulpgrad/gelu.h>
#include <ulpgrad/hyperbolic.h>
#include <ulpgrad/hypot.h>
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
#include <ulpgrad/sigmoid.h>
#include <ulpgrad/sign.h>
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

// Forty-seven functions: sincos carries two outputs, and the five service results
// (three bool, two int64) travel raw, so forty-eight outputs per point in all.
constexpr std::uint32_t kFunctions = 47;
constexpr std::uint32_t kFloatOutputs = 43;
constexpr std::uint32_t kRawOutputs = 5;
constexpr std::uint32_t kOutputs = kFloatOutputs + kRawOutputs;
constexpr std::uint32_t kPoints = 65536;

constexpr char const* kOutputNames[kOutputs] = {
    "exp",      "expm1",  "exp2",  "log",     "log2",     "log1p",   "erf",
    "erfc",     "gelu_tanh", "hypot", "atan2", "asin",    "acos",    "rsqrt",
    "sigmoid",  "silu",   "tanh",  "sin",     "cos",      "sincos.sin", "sincos.cos",
    "pow",      "atan",   "log10", "sqrt",    "tan",      "acosh",   "asinh",
    "atanh",    "cosh",   "sinh",  "cbrt",    "fmod",     "remainder", "fma",
    "abs",      "copysign", "ceil", "floor",  "trunc",    "round",   "min",
    "max",      "isnan",  "isinf", "isfinite", "lround",  "llround"};

auto bits_of(float v) -> std::uint32_t
{
    return std::bit_cast<std::uint32_t>(v);
}

// Every scalar float32 function the library ships, on one (x, y, z) triple.
// Hand-written so a new public function shows up as a missing row instead of
// silently not existing.
ALPAKA_FN_ACC void compute_all(float x, float y, float z, float* out, std::uint64_t* raw)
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
    out[22] = ulpgrad::atan(x);
    out[23] = ulpgrad::log10(x);
    out[24] = ulpgrad::sqrt(x);
    out[25] = ulpgrad::tan(x);
    out[26] = ulpgrad::acosh(x);
    out[27] = ulpgrad::asinh(x);
    out[28] = ulpgrad::atanh(x);
    out[29] = ulpgrad::cosh(x);
    out[30] = ulpgrad::sinh(x);
    out[31] = ulpgrad::cbrt(x);
    out[32] = ulpgrad::fmod(x, y);
    out[33] = ulpgrad::remainder(x, y);
    out[34] = ulpgrad::fma(x, y, z);
    out[35] = ulpgrad::abs(x);
    out[36] = ulpgrad::copysign(x, y);
    out[37] = ulpgrad::ceil(x);
    out[38] = ulpgrad::floor(x);
    out[39] = ulpgrad::trunc(x);
    out[40] = ulpgrad::round(x);
    out[41] = ulpgrad::min(x, y);
    out[42] = ulpgrad::max(x, y);
    raw[0] = ulpgrad::isnan(x) ? 1u : 0u;
    raw[1] = ulpgrad::isinf(x) ? 1u : 0u;
    raw[2] = ulpgrad::isfinite(x) ? 1u : 0u;
    raw[3] = static_cast<std::uint64_t>(static_cast<std::int64_t>(ulpgrad::lround(x)));
    raw[4] = static_cast<std::uint64_t>(static_cast<std::int64_t>(ulpgrad::llround(x)));
}

struct AllFunctionsKernel
{
    template<typename T_Acc>
    ALPAKA_FN_ACC void operator()(
        T_Acc const& acc,
        alpaka::concepts::IDataSource auto const& inX,
        alpaka::concepts::IDataSource auto const& inY,
        alpaka::concepts::IDataSource auto const& inZ,
        alpaka::concepts::IMdSpan auto outFloat,
        alpaka::concepts::IMdSpan auto outRaw,
        std::uint32_t size) const
    {
        for(auto [i] :
            alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::threadsInGrid, alpaka::IdxRange{size}))
        {
            float values[kFloatOutputs];
            std::uint64_t raw_values[kRawOutputs];
            compute_all(inX[i], inY[i], inZ[i], values, raw_values);
            std::uint32_t const base = i * kFloatOutputs;
            for(std::uint32_t f = 0; f < kFloatOutputs; ++f)
                outFloat[base + f] = values[f];
            std::uint32_t const raw_base = i * kRawOutputs;
            for(std::uint32_t f = 0; f < kRawOutputs; ++f)
                outRaw[raw_base + f] = raw_values[f];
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

void fill_inputs(std::vector<float>& x, std::vector<float>& y, std::vector<float>& z)
{
    std::uint32_t const specials = 16;
    std::uint32_t const uniform = kPoints * 40 / 100;
    std::uint32_t const random = kPoints * 25 / 100;
    std::uint32_t const pow2 = kPoints * 15 / 100;
    std::uint32_t const tiny = kPoints - specials - uniform - random - pow2;

    std::uint32_t stateX = 0x5EED0001u;
    std::uint32_t stateY = 0x5EED0002u;
    std::uint32_t stateZ = 0x5EED0003u;
    for(std::uint32_t i = 0; i < kPoints; ++i)
    {
        float vx = 0.0f;
        float vy = 0.0f;
        float vz = 0.0f;
        if(i < specials)
        {
            vx = std::bit_cast<float>(kSpecials[i]);
            vy = std::bit_cast<float>(kSpecials[(i * 7u + 3u) % 16u]);
            vz = std::bit_cast<float>(kSpecials[(i * 11u + 5u) % 16u]);
        }
        else if(i < specials + uniform)
        {
            float const t = static_cast<float>(i - specials) / static_cast<float>(uniform);
            vx = -32.0f + 64.0f * t;
            vy = 32.0f - 64.0f * t;
            vz = 16.0f - 32.0f * t;
        }
        else if(i < specials + uniform + random)
        {
            vx = random_float(stateX);
            vy = random_float(stateY);
            vz = random_float(stateZ);
        }
        else if(i < specials + uniform + random + pow2)
        {
            std::uint32_t const k = i - specials - uniform - random;
            int const exponent = -149 + static_cast<int>(k % 277u);
            float const magnitude = std::ldexp(1.0f, exponent);
            vx = (k & 1u) ? -magnitude : magnitude;
            vy = (k & 2u) ? -magnitude : magnitude;
            vz = (k & 4u) ? -magnitude : magnitude;
        }
        else
        {
            float const t = static_cast<float>(i) / static_cast<float>(tiny);
            vx = (t - 0.5f) * std::ldexp(1.0f, -20);
            vy = (0.5f - t) * std::ldexp(1.0f, -18);
            vz = (t - 0.75f) * std::ldexp(1.0f, -17);
        }
        x[i] = vx;
        y[i] = vy;
        z[i] = vz;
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
    std::vector<std::uint64_t> raw;
    double milliseconds = 0.0;
    bool available = false;
};

auto run_backend(
    auto const& deviceSpec,
    auto const& computeExec,
    std::vector<float> const& x,
    std::vector<float> const& y,
    std::vector<float> const& z) -> RunResult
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
    auto zH = onHost::allocHost<float>(kPoints);
    auto outH = onHost::allocHost<float>(kPoints * kFloatOutputs);
    auto rawH = onHost::allocHost<std::uint64_t>(kPoints * kRawOutputs);
    for(std::uint32_t i = 0; i < kPoints; ++i)
    {
        xH[i] = x[i];
        yH[i] = y[i];
        zH[i] = z[i];
    }

    auto xD = onHost::allocLike(device, xH);
    auto yD = onHost::allocLike(device, yH);
    auto zD = onHost::allocLike(device, zH);
    auto outD = onHost::allocLike(device, outH);
    auto rawD = onHost::allocLike(device, rawH);
    onHost::memcpy(queue, xD, xH);
    onHost::memcpy(queue, yD, yH);
    onHost::memcpy(queue, zD, zH);

    auto const frameSpec = onHost::FrameSpec{kPoints, 1u, computeExec};
    auto const start = std::chrono::steady_clock::now();
    queue.enqueue(frameSpec, AllFunctionsKernel{}, xD, yD, zD, outD, rawD, kPoints);
    onHost::wait(queue);
    auto const stop = std::chrono::steady_clock::now();
    result.milliseconds = std::chrono::duration<double, std::milli>(stop - start).count();

    onHost::memcpy(queue, outH, outD);
    onHost::memcpy(queue, rawH, rawD);
    onHost::wait(queue);
    result.values.resize(kPoints * kFloatOutputs);
    for(std::uint32_t i = 0; i < kPoints * kFloatOutputs; ++i)
        result.values[i] = outH[i];
    result.raw.resize(kPoints * kRawOutputs);
    for(std::uint32_t i = 0; i < kPoints * kRawOutputs; ++i)
        result.raw[i] = rawH[i];
    result.available = true;
    return result;
}

auto float_mismatches(std::vector<float> const& a, std::vector<float> const& b) -> std::uint64_t
{
    std::uint64_t mismatches = 0;
    for(std::size_t i = 0; i < a.size(); ++i)
        if(bits_of(a[i]) != bits_of(b[i]))
            ++mismatches;
    return mismatches;
}

auto raw_mismatches(
    std::vector<std::uint64_t> const& a,
    std::vector<std::uint64_t> const& b) -> std::uint64_t
{
    std::uint64_t mismatches = 0;
    for(std::size_t i = 0; i < a.size(); ++i)
        if(a[i] != b[i])
            ++mismatches;
    return mismatches;
}

void print_mismatch_rows(
    std::vector<float> const& reference,
    std::vector<float> const& other,
    std::vector<std::uint64_t> const& reference_raw,
    std::vector<std::uint64_t> const& other_raw,
    std::string const& label)
{
    auto const per_float = kPoints * kFloatOutputs;
    std::uint32_t printed = 0;
    for(std::size_t i = 0; i < per_float && printed < 10; ++i)
    {
        if(bits_of(reference[i]) != bits_of(other[i]))
        {
            std::uint32_t const point = static_cast<std::uint32_t>(i) / kFloatOutputs;
            std::uint32_t const output = static_cast<std::uint32_t>(i) % kFloatOutputs;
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
    auto const per_raw = kPoints * kRawOutputs;
    for(std::size_t i = 0; i < per_raw && printed < 10; ++i)
    {
        if(reference_raw[i] != other_raw[i])
        {
            std::uint32_t const point = static_cast<std::uint32_t>(i) / kRawOutputs;
            std::uint32_t const output =
                kFloatOutputs + static_cast<std::uint32_t>(i) % kRawOutputs;
            std::printf(
                "    %s: %s point %u expected 0x%016llx got 0x%016llx\n",
                label.c_str(),
                kOutputNames[output],
                point,
                static_cast<unsigned long long>(reference_raw[i]),
                static_cast<unsigned long long>(other_raw[i]));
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
    std::vector<float> z(kPoints);
    fill_inputs(x, y, z);

    std::vector<float> scalar_floats(kPoints * kFloatOutputs);
    std::vector<std::uint64_t> scalar_raw(kPoints * kRawOutputs);
    for(std::uint32_t i = 0; i < kPoints; ++i)
        compute_all(
            x[i], y[i], z[i], &scalar_floats[i * kFloatOutputs], &scalar_raw[i * kRawOutputs]);

    std::vector<RunResult> results;
    auto const status = onHost::executeForEach(
        [&](alpaka::concepts::BackendSpec auto const& backend)
        {
            auto const deviceSpec = alpaka::onHost::DeviceSpec{backend};
            if(deviceSpec.getApi().getName() != "Host")
                return EXIT_SUCCESS;
            if(!onHost::makeDeviceSelector(deviceSpec).isAvailable())
                return EXIT_SUCCESS;
            results.push_back(run_backend(deviceSpec, alpaka::getExecutor(backend), x, y, z));
            return EXIT_SUCCESS;
        },
        onHost::allBackends(onHost::enabledDeviceSpecs, exec::enabledExecutors));

    std::printf(
        "cpu parity: %u functions, %u outputs, %u points per output, %llu values per executor\n",
        kFunctions,
        kOutputs,
        kPoints,
        static_cast<unsigned long long>(kPoints) * kOutputs);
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
        auto const vs_serial =
            float_mismatches(reference.values, result.values)
            + raw_mismatches(reference.raw, result.raw);
        auto const vs_scalar =
            float_mismatches(scalar_floats, result.values) + raw_mismatches(scalar_raw, result.raw);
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
            print_mismatch_rows(
                reference.values,
                result.values,
                reference.raw,
                result.raw,
                result.name + " vs serial");
        if(vs_scalar != 0)
            print_mismatch_rows(
                scalar_floats, result.values, scalar_raw, result.raw, result.name + " vs scalar");
    }

    bool const parity_ok = serial && total_mismatches == 0 && total_vs_scalar == 0;
    std::printf(
        "\nbit parity across %zu enabled CPU executor(s): %s\n",
        results.size(),
        parity_ok ? "PASS" : "FAIL");
    return (status == EXIT_SUCCESS && parity_ok) ? EXIT_SUCCESS : EXIT_FAILURE;
}
