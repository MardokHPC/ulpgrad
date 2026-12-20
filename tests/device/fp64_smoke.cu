// The fp64 line on the device: parity against the host, bit for bit, and the
// declared bound against the committed golden reference.
//
// A separate translation unit on purpose. The float32 smoke file compiles thirty-nine
// functions for `sm_75`; adding two binary64 ones there would put the slowest
// device code in the way of the one every run pays for, and the fp64 line is
// opt-in anyway. Nothing in this file is shared with tests/device/harness.h: that
// harness is typed on `float`, and a second type through it would change the code
// the float32 parity is measured with.
//
// Exit codes: 0 pass, 1 failure, 77 skipped because there is no device.
//
// Build and run: tests\device\run.bat (Windows) or bash tests/device/run.sh.
//
//   nvcc -arch=sm_75 -std=c++17 -O2 -I include -I tools -o fp64_smoke fp64_smoke.cu
//   ./fp64_smoke ../../data/reference64

#include "reference_csv.h"

#include <ulpgrad/fp64/detail/fp64_bits.h>
#include <ulpgrad/fp64/exp.h>
#include <ulpgrad/fp64/log.h>
#include <ulpgrad/fp64/tables64.h>

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using ulpgrad::fp64::detail::bit_pattern_to_double;
using ulpgrad::fp64::detail::double_to_bit_pattern;
using ulpgrad::fp64::detail::ulp_distance64;

// One entry per shipped fp64 function: the CSV stem, the host evaluator and the
// bound the generated table declares. The bound is read from tables64.h, never
// copied here.
struct Slot {
    const char* name;
    void (*evaluate)(const double* arguments, double* results);
    int bound;
};

constexpr Slot kSlots[] = {
    {"exp", [](const double* in, double* out) { out[0] = ulpgrad::fp64::exp(in[0]); },
     ulpgrad::fp64::exp_max_ulp},
    {"log", [](const double* in, double* out) { out[0] = ulpgrad::fp64::log(in[0]); },
     ulpgrad::fp64::log_max_ulp},
};

constexpr int kSlotCount = static_cast<int>(sizeof kSlots / sizeof kSlots[0]);

// One assignment per slot, in the order of the table: a slot without a line reads
// whatever the previous slot left there.
__global__ void apply(const double* x, double* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[0 * n + i] = ulpgrad::fp64::exp(x[i]);
        y[1 * n + i] = ulpgrad::fp64::log(x[i]);
    }
}

bool is_nan_bits(std::uint64_t bits) {
    return (bits & 0x7FF0000000000000ull) == 0x7FF0000000000000ull &&
           (bits & 0x000FFFFFFFFFFFFFull) != 0ull;
}

struct Tally {
    long long parity_points = 0;
    long long parity_mismatches = 0;
    long long bound_points = 0;
    long long bit_points = 0;
    long long bit_mismatches = 0;
    std::uint64_t max_ulp = 0;
    std::uint64_t worst_input = 0;
};

int check(const std::string& directory) {
    std::vector<Tally> tallies(kSlotCount);
    long long golden_points = 0;

    for (int s = 0; s < kSlotCount; ++s) {
        const std::string path = directory + "/" + kSlots[s].name + ".csv";
        std::string error;
        ulpgrad_reference::File64 file;
        if (!ulpgrad_reference::read64(path, &file, &error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
        if (file.function != kSlots[s].name || file.arity != 1 || file.outputs != 1) {
            std::fprintf(stderr, "error: %s does not name one argument and one result of %s\n",
                         path.c_str(), kSlots[s].name);
            return 1;
        }
        const int n = static_cast<int>(file.rows());
        golden_points += n;

        std::vector<double> inputs(static_cast<std::size_t>(n));
        for (int row = 0; row < n; ++row) {
            inputs[static_cast<std::size_t>(row)] = bit_pattern_to_double(file.input(row, 0));
        }

        const std::size_t bytes = inputs.size() * sizeof(double);
        double* device_x = nullptr;
        double* device_y = nullptr;
        if (cudaMalloc(&device_x, bytes) != cudaSuccess ||
            cudaMalloc(&device_y, static_cast<std::size_t>(kSlotCount) * bytes) != cudaSuccess) {
            std::fprintf(stderr, "error: cudaMalloc failed\n");
            cudaFree(device_x);
            cudaFree(device_y);
            return 1;
        }
        if (cudaMemcpy(device_x, inputs.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            std::fprintf(stderr, "error: cudaMemcpy to device failed\n");
            cudaFree(device_x);
            cudaFree(device_y);
            return 1;
        }
        apply<<<(n + 255) / 256, 256>>>(device_x, device_y, n);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "error: kernel failed: %s\n",
                         cudaGetErrorString(cudaGetLastError()));
            cudaFree(device_x);
            cudaFree(device_y);
            return 1;
        }
        std::vector<double> results(static_cast<std::size_t>(kSlotCount) * static_cast<std::size_t>(n));
        if (cudaMemcpy(results.data(), device_y, std::size_t(kSlotCount) * bytes,
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "error: cudaMemcpy to host failed\n");
            cudaFree(device_x);
            cudaFree(device_y);
            return 1;
        }
        cudaFree(device_x);
        cudaFree(device_y);

        for (int slot = 0; slot < kSlotCount; ++slot) {
            Tally& tally = tallies[static_cast<std::size_t>(slot)];
            for (int row = 0; row < n; ++row) {
                double host_result = 0.0;
                kSlots[slot].evaluate(&inputs[static_cast<std::size_t>(row)], &host_result);
                const double device_result =
                    results[static_cast<std::size_t>(slot) * n + row];

                // Parity: the same bits on every point, NaN payloads and signed
                // zeros included. The device result compared with the host one.
                ++tally.parity_points;
                if (double_to_bit_pattern(host_result) != double_to_bit_pattern(device_result)) {
                    ++tally.parity_mismatches;
                    if (tally.parity_mismatches <= 10) {
                        std::printf("PARITY  %-4s row %d host=0x%016llX device=0x%016llX\n",
                                    kSlots[slot].name, row,
                                    static_cast<unsigned long long>(double_to_bit_pattern(host_result)),
                                    static_cast<unsigned long long>(double_to_bit_pattern(device_result)));
                    }
                }

                // The bound and the reference belong to the file this slot owns.
                if (slot != s) {
                    continue;
                }
                const std::uint64_t expected = file.output(row, 0);
                const std::uint64_t got = double_to_bit_pattern(device_result);
                if (is_nan_bits(file.input(row, 0)) || is_nan_bits(expected)) {
                    ++tally.bit_points;
                    if (got != expected) {
                        ++tally.bit_mismatches;
                        if (tally.bit_mismatches <= 10) {
                            std::printf("BOUND   %-4s row %d got=0x%016llX reference=0x%016llX (NaN)\n",
                                        kSlots[slot].name, row,
                                        static_cast<unsigned long long>(got),
                                        static_cast<unsigned long long>(expected));
                        }
                    }
                    continue;
                }
                const std::uint64_t distance =
                    ulp_distance64(bit_pattern_to_double(got), bit_pattern_to_double(expected));
                ++tally.bound_points;
                if (distance > tally.max_ulp) {
                    tally.max_ulp = distance;
                    tally.worst_input = file.input(row, 0);
                }
            }
        }
    }

    std::printf("reference: %s, %lld points in %d golden files\n", directory.c_str(),
                golden_points, kSlotCount);
    std::printf("parity: host against device, bit for bit, every function on every point\n");
    std::printf("bound: device against the mpmath reference, declared bound from tables64.h\n");

    int failures = 0;
    for (int s = 0; s < kSlotCount; ++s) {
        const Tally& tally = tallies[static_cast<std::size_t>(s)];
        const bool ok = tally.parity_points > 0 && tally.parity_mismatches == 0 &&
                        tally.bit_mismatches == 0 &&
                        tally.max_ulp <= static_cast<std::uint64_t>(kSlots[s].bound);
        if (!ok) {
            ++failures;
        }
        std::printf("%-4s  parity %6lld points, %lld mismatch  |  bound %6lld points (+%lld NaN),"
                    " max %llu ulp (bound %d)  %s\n",
                    kSlots[s].name, tally.parity_points, tally.parity_mismatches,
                    tally.bound_points, tally.bit_points,
                    static_cast<unsigned long long>(tally.max_ulp), kSlots[s].bound,
                    ok ? "ok" : "FAIL");
        if (!ok) {
            std::printf("      worst input 0x%016llX\n",
                        static_cast<unsigned long long>(tally.worst_input));
        }
    }
    std::printf("%s: %d of %d functions within parity and bound\n",
                failures == 0 ? "PASS" : "FAIL", kSlotCount - failures, kSlotCount);
    return failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr,
                     "usage: %s <reference-dir>\n"
                     "  <reference-dir> is the directory holding the fp64 golden CSVs,\n"
                     "  for example data/reference64 or ..\\..\\data\\reference64\n",
                     argv[0]);
        return 1;
    }
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::printf("[ SKIPPED ] no CUDA device available\n");
        return 77;
    }
    return check(argv[1]);
}
