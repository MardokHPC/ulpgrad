// FTZ check: the same table under -ftz=false and -ftz=true, in one process, on
// the golden sample and on every float32 subnormal argument.
//
// The two device variants are the same headers compiled twice, in ftz_off.cu and
// ftz_on.cu; nothing but the flag can differ. The consumer this answers for is
// host GCC with `-O3 -march=native -ffp-contract=off` and device nvcc with
// `-ftz=true`, so a bit that differs between the two variants is the FTZ damage,
// and its direction says which side of an operation the flag hit:
//
//   in_sub   the argument x is subnormal (an operand the hardware flushes)
//   out_sub  the correctly rounded result is subnormal (a result it flushes)
//   other    neither end is subnormal: an intermediate was
//
// A point can be both in_sub and out_sub (erf of a tiny argument), so the two
// columns are counts, not a partition. The 13 functions run on the union of the
// golden inputs, exactly as exp_smoke.cu does; the bound is checked only against
// the file that belongs to the function. Then every subnormal argument is tried,
// both signs, because the golden sample holds hundreds, not all 16.7 million.
//
// Exit code 0 only when the two variants agree on every point and every function
// stays inside its declared bound under -ftz=true; 1 otherwise; 77 with no GPU.
//
// Build and run: run.bat --ftz (Windows) or bash tests/device/run.sh --ftz (Linux/WSL).

#include <ulpgrad/detail/bits.h>
#include <ulpgrad/erf.h>
#include <ulpgrad/exp.h>
#include <ulpgrad/gelu.h>
#include <ulpgrad/log.h>
#include <ulpgrad/rsqrt.h>
#include <ulpgrad/sigmoid.h>
#include <ulpgrad/silu.h>
#include <ulpgrad/tables.h>
#include <ulpgrad/tanh.h>

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

void run_ftz_off(const float* x, float* y, int n);
void run_ftz_on(const float* x, float* y, int n);

namespace {

using ulpgrad::detail::bit_pattern_to_float;
using ulpgrad::detail::float_to_bit_pattern;
using ulpgrad::detail::ulp_distance;

constexpr int kFunctionCount = 13;

using Evaluate = float (*)(float);

struct Function {
    const char* name;
    Evaluate evaluate;
    int bound;
};

// The order of tests/device/exp_smoke.cu. The bound is read from the generated
// table, never copied here.
constexpr Function kFunctions[kFunctionCount] = {
    {"erf", [](float x) { return ulpgrad::erf(x); }, ulpgrad::erf_max_ulp},
    {"erfc", [](float x) { return ulpgrad::erfc(x); }, ulpgrad::erfc_max_ulp},
    {"exp", [](float x) { return ulpgrad::exp(x); }, ulpgrad::exp_max_ulp},
    {"exp2", [](float x) { return ulpgrad::exp2(x); }, ulpgrad::exp2_max_ulp},
    {"expm1", [](float x) { return ulpgrad::expm1(x); }, ulpgrad::expm1_max_ulp},
    {"gelu_tanh", [](float x) { return ulpgrad::gelu_tanh(x); }, ulpgrad::gelu_tanh_max_ulp},
    {"log", [](float x) { return ulpgrad::log(x); }, ulpgrad::log_max_ulp},
    {"log2", [](float x) { return ulpgrad::log2(x); }, ulpgrad::log2_max_ulp},
    {"log1p", [](float x) { return ulpgrad::log1p(x); }, ulpgrad::log1p_max_ulp},
    {"rsqrt", [](float x) { return ulpgrad::rsqrt(x); }, ulpgrad::rsqrt_max_ulp},
    {"sigmoid", [](float x) { return ulpgrad::sigmoid(x); }, ulpgrad::sigmoid_max_ulp},
    {"silu", [](float x) { return ulpgrad::silu(x); }, ulpgrad::silu_max_ulp},
    {"tanh", [](float x) { return ulpgrad::tanh(x); }, ulpgrad::tanh_max_ulp},
};

struct Reference {
    std::vector<std::uint32_t> inputs;
    std::vector<std::uint32_t> expected;
};

bool parse_hex(const char* begin, const char* end, std::uint32_t* out) {
    if (begin == end) {
        return false;
    }
    std::uint32_t value = 0;
    for (const char* p = begin; p != end; ++p) {
        const char c = *p;
        unsigned digit = 0;
        if (c >= '0' && c <= '9') {
            digit = static_cast<unsigned>(c - '0');
        } else if (c >= 'a' && c <= 'f') {
            digit = static_cast<unsigned>(c - 'a') + 10u;
        } else if (c >= 'A' && c <= 'F') {
            digit = static_cast<unsigned>(c - 'A') + 10u;
        } else {
            return false;
        }
        value = (value << 4) | digit;
    }
    *out = value;
    return true;
}

bool read_reference(const std::string& path, Reference* reference) {
    std::ifstream stream(path);
    if (!stream) {
        std::fprintf(stderr, "error: cannot open %s\n", path.c_str());
        return false;
    }
    std::string line;
    while (std::getline(stream, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty() || line[0] == '#') {
            continue;
        }
        const std::size_t comma = line.find(',');
        if (comma == std::string::npos) {
            std::fprintf(stderr, "error: %s: malformed record '%s'\n", path.c_str(),
                         line.c_str());
            return false;
        }
        std::uint32_t in = 0;
        std::uint32_t out = 0;
        if (!parse_hex(line.data(), line.data() + comma, &in) ||
            !parse_hex(line.data() + comma + 1, line.data() + line.size(), &out)) {
            std::fprintf(stderr, "error: %s: non-hex record '%s'\n", path.c_str(), line.c_str());
            return false;
        }
        reference->inputs.push_back(in);
        reference->expected.push_back(out);
    }
    if (reference->inputs.empty()) {
        std::fprintf(stderr, "error: %s: no records\n", path.c_str());
        return false;
    }
    return true;
}

bool is_nan_bits(std::uint32_t bits) {
    return (bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u;
}

bool is_subnormal_bits(std::uint32_t bits) {
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    return magnitude != 0u && magnitude < 0x00800000u;
}

struct Stats {
    long long points = 0;
    long long mismatches = 0;
    long long in_sub = 0;
    long long out_sub = 0;
    long long other = 0;
    unsigned max_delta = 0;
    std::uint32_t worst_input = 0;
    std::uint32_t worst_off = 0;
    std::uint32_t worst_on = 0;
};

void account(Stats* stats, std::uint32_t in_bits, std::uint32_t off_bits,
             std::uint32_t on_bits) {
    ++stats->points;
    if (off_bits == on_bits) {
        return;
    }
    ++stats->mismatches;
    const bool in_subnormal = is_subnormal_bits(in_bits);
    const bool result_subnormal = is_subnormal_bits(off_bits);
    if (in_subnormal) {
        ++stats->in_sub;
    }
    if (result_subnormal) {
        ++stats->out_sub;
    }
    if (!in_subnormal && !result_subnormal) {
        ++stats->other;
    }
    if (!is_nan_bits(off_bits) && !is_nan_bits(on_bits)) {
        const unsigned delta = ulp_distance(bit_pattern_to_float(off_bits),
                                            bit_pattern_to_float(on_bits));
        if (delta > stats->max_delta) {
            stats->max_delta = delta;
            stats->worst_input = in_bits;
            stats->worst_off = off_bits;
            stats->worst_on = on_bits;
        }
    }
}

struct DeviceBuffers {
    float* x = nullptr;
    float* off = nullptr;
    float* on = nullptr;
    int capacity = 0;

    bool reserve(int n) {
        if (n <= capacity) {
            return true;
        }
        release();
        if (cudaMalloc(&x, static_cast<std::size_t>(n) * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&off, static_cast<std::size_t>(kFunctionCount) * n * sizeof(float)) !=
                cudaSuccess ||
            cudaMalloc(&on, static_cast<std::size_t>(kFunctionCount) * n * sizeof(float)) !=
                cudaSuccess) {
            return false;
        }
        capacity = n;
        return true;
    }

    void release() {
        cudaFree(x);
        cudaFree(off);
        cudaFree(on);
        x = nullptr;
        off = nullptr;
        on = nullptr;
        capacity = 0;
    }
};

bool run_both(DeviceBuffers* buffers, const std::vector<std::uint32_t>& inputs,
              std::vector<float>* off, std::vector<float>* on) {
    const int n = static_cast<int>(inputs.size());
    if (!buffers->reserve(n)) {
        std::fprintf(stderr, "cudaMalloc failed\n");
        return false;
    }
    std::vector<float> floats(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        floats[i] = bit_pattern_to_float(inputs[i]);
    }
    const std::size_t bytes = floats.size() * sizeof(float);
    if (cudaMemcpy(buffers->x, floats.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fprintf(stderr, "cudaMemcpy to device failed\n");
        return false;
    }
    run_ftz_off(buffers->x, buffers->off, n);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "kernel (ftz off) failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return false;
    }
    run_ftz_on(buffers->x, buffers->on, n);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "kernel (ftz on) failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return false;
    }
    off->resize(kFunctionCount * inputs.size());
    on->resize(kFunctionCount * inputs.size());
    if (cudaMemcpy(off->data(), buffers->off,
                   static_cast<std::size_t>(kFunctionCount) * bytes, cudaMemcpyDeviceToHost) !=
            cudaSuccess ||
        cudaMemcpy(on->data(), buffers->on,
                   static_cast<std::size_t>(kFunctionCount) * bytes, cudaMemcpyDeviceToHost) !=
            cudaSuccess) {
        std::fprintf(stderr, "cudaMemcpy to host failed\n");
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <reference-dir>\n", argv[0]);
        return 1;
    }
    const std::string directory = argv[1];

    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::printf("[ SKIPPED ] no CUDA device available\n");
        return 77;
    }

    // One reference file per function, and the union of their inputs as the
    // sample every function runs on, as in the device check.
    std::vector<Reference> files(kFunctionCount);
    std::vector<int> offset(kFunctionCount, 0);
    std::vector<int> count(kFunctionCount, 0);
    std::vector<std::uint32_t> union_inputs;
    for (int f = 0; f < kFunctionCount; ++f) {
        const std::string path = directory + "/" + kFunctions[f].name + ".csv";
        if (!read_reference(path, &files[f])) {
            return 1;
        }
        offset[f] = static_cast<int>(union_inputs.size());
        count[f] = static_cast<int>(files[f].inputs.size());
        for (std::uint32_t bits : files[f].inputs) {
            union_inputs.push_back(bits);
        }
    }
    const int union_size = static_cast<int>(union_inputs.size());
    std::printf("reference: %s, %d points in %d golden files\n", directory.c_str(), union_size,
                kFunctionCount);

    DeviceBuffers buffers;
    std::vector<float> off;
    std::vector<float> on;
    if (!run_both(&buffers, union_inputs, &off, &on)) {
        return 1;
    }

    // Host half: the same TU family, compiled by GCC with the consumer flags.
    std::vector<std::uint32_t> host_on(static_cast<std::size_t>(kFunctionCount) * union_size);
    std::vector<std::uint32_t> host_off(static_cast<std::size_t>(kFunctionCount) * union_size);
    std::vector<Stats> golden(kFunctionCount);
    std::vector<Stats> host_parity(kFunctionCount);
    for (int f = 0; f < kFunctionCount; ++f) {
        for (int i = 0; i < union_size; ++i) {
            const std::uint32_t in_bits = union_inputs[i];
            const std::uint32_t host_bits =
                float_to_bit_pattern(kFunctions[f].evaluate(bit_pattern_to_float(in_bits)));
            const std::uint32_t off_bits =
                float_to_bit_pattern(off[static_cast<std::size_t>(f) * union_size + i]);
            const std::uint32_t on_bits =
                float_to_bit_pattern(on[static_cast<std::size_t>(f) * union_size + i]);
            host_on[static_cast<std::size_t>(f) * union_size + i] = host_bits;
            host_off[static_cast<std::size_t>(f) * union_size + i] = host_bits;
            account(&golden[f], in_bits, off_bits, on_bits);
            ++host_parity[f].points;
            if (host_bits != on_bits) {
                ++host_parity[f].mismatches;
            }
        }
    }

    // Bound per function under -ftz=true, against its own golden file.
    std::vector<unsigned> bound_ulp(kFunctionCount, 0);
    std::vector<long long> bound_failures(kFunctionCount, 0);
    std::vector<std::uint32_t> bound_worst(kFunctionCount, 0);
    for (int f = 0; f < kFunctionCount; ++f) {
        for (int i = 0; i < count[f]; ++i) {
            const std::uint32_t in_bits = union_inputs[offset[f] + i];
            const std::uint32_t expected = files[f].expected[i];
            const std::uint32_t got =
                float_to_bit_pattern(on[static_cast<std::size_t>(f) * union_size + offset[f] + i]);
            if (is_nan_bits(in_bits) || is_nan_bits(expected)) {
                if (got != expected) {
                    ++bound_failures[f];
                }
                continue;
            }
            const unsigned distance =
                ulp_distance(bit_pattern_to_float(got), bit_pattern_to_float(expected));
            if (distance > bound_ulp[f]) {
                bound_ulp[f] = distance;
                bound_worst[f] = in_bits;
            }
            if (distance > static_cast<unsigned>(kFunctions[f].bound)) {
                ++bound_failures[f];
            }
        }
    }

    std::printf("\n== golden sample, union of the 13 files: %d points per function\n", union_size);
    std::printf("%-9s %7s %9s %9s %8s %8s %8s %6s %8s %8s  %-10s %-10s\n", "function", "points",
                "off!=on", "in_sub", "out_sub", "other", "host!=on", "bound", "max_ulp",
                "fails", "max_delta", "worst_x");

    int total_mismatch = 0;
    int total_bound_failures = 0;
    int total_host_mismatch = 0;
    for (int f = 0; f < kFunctionCount; ++f) {
        const Stats& s = golden[f];
        total_mismatch += static_cast<int>(s.mismatches);
        total_bound_failures += static_cast<int>(bound_failures[f]);
        total_host_mismatch += static_cast<int>(host_parity[f].mismatches);
        const bool bound_ok = bound_failures[f] == 0;
        std::printf("%-9s %7lld %9lld %9lld %8lld %8lld %8lld %6s %8u %8lld  %-10u 0x%08X%s\n",
                    kFunctions[f].name, s.points, s.mismatches, s.in_sub, s.out_sub, s.other,
                    host_parity[f].mismatches, bound_ok ? "ok" : "FAIL", bound_ulp[f],
                    bound_failures[f], s.max_delta, s.worst_input,
                    bound_ok ? "" : "  (bound check failed)");
        int printed = 0;
        for (int i = 0; i < union_size && printed < 5; ++i) {
            const std::uint32_t in_bits = union_inputs[i];
            const std::uint32_t off_bits =
                float_to_bit_pattern(off[static_cast<std::size_t>(f) * union_size + i]);
            const std::uint32_t on_bits =
                float_to_bit_pattern(on[static_cast<std::size_t>(f) * union_size + i]);
            if (off_bits == on_bits || is_subnormal_bits(in_bits)) {
                continue;
            }
            std::printf("    example %-5s x=0x%08X off=0x%08X on=0x%08X  out_sub=%d\n",
                        kFunctions[f].name, in_bits, off_bits, on_bits,
                        is_subnormal_bits(off_bits) ? 1 : 0);
            ++printed;
        }
    }
    std::printf("golden: %d mismatching points between -ftz=false and -ftz=true\n",
                total_mismatch);

    // The sweep: every float32 subnormal argument, both signs, plus the zeros.
    constexpr int kChunk = 1 << 21;
    const std::size_t kPositive = 0x007FFFFFu;  // +2^-149 .. largest subnormal
    const std::size_t kSubnormalCount = 2 * kPositive + 2;
    std::printf("\n== subnormal sweep: %zu arguments (every subnormal, both signs, +-0)\n",
                kSubnormalCount);

    std::vector<Stats> sweep(kFunctionCount);
    std::vector<std::uint32_t> chunk_inputs;
    chunk_inputs.reserve(kChunk);
    std::size_t index = 0;
    int chunks = 0;
    while (index < kSubnormalCount) {
        chunk_inputs.clear();
        while (index < kSubnormalCount && static_cast<int>(chunk_inputs.size()) < kChunk) {
            const std::size_t k = index++;
            std::uint32_t bits = 0;
            if (k < kPositive) {
                bits = static_cast<std::uint32_t>(k + 1);
            } else if (k < 2 * kPositive) {
                bits = 0x80000000u | static_cast<std::uint32_t>(k - kPositive + 1);
            } else if (k == 2 * kPositive) {
                bits = 0x00000000u;
            } else {
                bits = 0x80000000u;
            }
            chunk_inputs.push_back(bits);
        }
        std::vector<float> chunk_off;
        std::vector<float> chunk_on;
        if (!run_both(&buffers, chunk_inputs, &chunk_off, &chunk_on)) {
            return 1;
        }
        const int n = static_cast<int>(chunk_inputs.size());
        for (int f = 0; f < kFunctionCount; ++f) {
            for (int i = 0; i < n; ++i) {
                account(&sweep[f], chunk_inputs[i],
                        float_to_bit_pattern(chunk_off[static_cast<std::size_t>(f) * n + i]),
                        float_to_bit_pattern(chunk_on[static_cast<std::size_t>(f) * n + i]));
            }
        }
        ++chunks;
    }

    std::printf("%-9s %9s %9s %9s %8s %8s %8s  %-10s %-10s %-10s\n", "function", "points",
                "off!=on", "in_sub", "out_sub", "other", "max_delta", "worst_x", "worst_off",
                "worst_on");
    int sweep_mismatch = 0;
    for (int f = 0; f < kFunctionCount; ++f) {
        const Stats& s = sweep[f];
        sweep_mismatch += static_cast<int>(s.mismatches);
        std::printf("%-9s %9lld %9lld %9lld %8lld %8lld %8u  0x%08X 0x%08X 0x%08X\n",
                    kFunctions[f].name, s.points, s.mismatches, s.in_sub, s.out_sub, s.other,
                    s.max_delta, s.worst_input, s.worst_off, s.worst_on);
    }
    std::printf("sweep: %d mismatching points between -ftz=false and -ftz=true, %d chunks\n",
                sweep_mismatch, chunks);

    std::printf("\nTotals: %d golden + %d sweep mismatching points, %d host mismatches, "
                "%d points outside the bound\n",
                total_mismatch, sweep_mismatch, total_host_mismatch, total_bound_failures);
    const bool pass = total_mismatch == 0 && sweep_mismatch == 0 && total_host_mismatch == 0 &&
                      total_bound_failures == 0;
    std::printf("%s: -ftz=true and -ftz=false agree and every bound holds\n",
                pass ? "PASS" : "FAIL");
    buffers.release();
    return pass ? 0 : 1;
}
