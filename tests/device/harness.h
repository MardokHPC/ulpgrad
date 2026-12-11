// The device-side harness: one golden file per function, one kernel call per file,
// host against device bit for bit, and the device against the mpmath reference.
//
// Two questions, and the second one is the reason this file exists:
//
//   1. Do the headers compile for the device at all? `ULPGRAD_HD` selects
//      `__host__ __device__`, and the intrinsics inside are chosen on
//      `__CUDA_ARCH__`. Getting that switch wrong compiles here and fails there,
//      which is the kind of thing a host-only suite cannot see.
//   2. Do the device results agree with the host, and with the reference the bound
//      is declared against? Both questions are answered on every point of every
//      committed golden file in `data/reference/`, not on a sample.
//
// The measurement is not one-argument: a `Slot` says how many arguments its
// function takes and how many results it writes, the golden file must agree, and
// the buffers are laid out `y[(slot * kSlotOutputs + output) * n + i]` with the
// arguments `x[argument * n + i]`. `sincos` is a slot with 2 outputs and `atan2` a
// slot with 2 arguments, and neither needs a second driver. A slot only runs on a
// file whose arity matches, so a two-argument function cannot be evaluated on
// one-argument points; every slot must have run on at least one file, and a slot
// that did not is reported as a hole.
//
// The parser is tools/reference_csv.h, the same one the host tools use: a second
// reader of one schema diverges, and the one that diverges is always the one
// nobody runs.
//
// Exit codes follow the convention of the rest of these suites: 0 pass, 1
// failure, 77 skipped because there is no device. `main` of each suite owns 77.

#pragma once

#include "reference_csv.h"

#include "ulpgrad/detail/bits.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace ulpgrad_harness {

using ulpgrad::detail::bit_pattern_to_float;
using ulpgrad::detail::float_to_bit_pattern;
using ulpgrad::detail::ulp_distance;

constexpr int kMaxArity = ulpgrad_reference::kMaxArity;
constexpr int kMaxOutputs = ulpgrad_reference::kMaxOutputs;

// One function under test on the device. `bounds` is the declared bound per
// output, read from the generated table, never copied here.
struct Slot {
    const char* name;
    int arity;
    int outputs;
    void (*evaluate)(const float* arguments, float* results);  // host evaluator
    int bounds[kMaxOutputs];
};

// Uploads `arity` columns of `n` floats and runs the kernel that writes
// `slot_count * kMaxOutputs` columns of `n` floats. The kernel is told how many
// arguments the file carries so a two-argument slot does not read a second
// column that was never uploaded.
using Launch = void (*)(const float* x, float* y, int n, int arity);

// What one output of one slot accumulated, split by the question it answers.
struct OutputTally {
    long long bound_points = 0;  // points that carry a ULP distance
    long long bit_points = 0;    // points compared bit for bit, i.e. NaN at an end
    long long bit_mismatches = 0;
    unsigned max_ulp = 0;
    std::uint32_t worst_inputs[kMaxArity] = {};
    std::uint32_t worst_got = 0;
    std::uint32_t worst_expected = 0;
};

struct SlotTally {
    long long files = 0;  // golden files this slot was evaluated on
    long long parity_points = 0;
    long long parity_mismatches = 0;
    OutputTally output[kMaxOutputs];
};

inline bool is_nan_bits(std::uint32_t bits) {
    return (bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u;
}

// Checks the slot table against the golden files before any device work: a
// mismatch here means the harness would measure the wrong columns, and it is
// cheaper to say so than to explain a bound afterwards.
inline bool prepare(const std::string& directory, const Slot* slots, int slot_count,
                    std::vector<ulpgrad_reference::File>* files) {
    files->assign(static_cast<std::size_t>(slot_count), ulpgrad_reference::File());
    for (int s = 0; s < slot_count; ++s) {
        if (slots[s].arity < 1 || slots[s].arity > kMaxArity ||
            slots[s].outputs < 1 || slots[s].outputs > kMaxOutputs) {
            std::fprintf(stderr, "error: %s declares arity %d and %d outputs, the harness carries %d and %d\n",
                         slots[s].name, slots[s].arity, slots[s].outputs, kMaxArity, kMaxOutputs);
            return false;
        }
        const std::string path = directory + "/" + slots[s].name + ".csv";
        std::string error;
        if (!ulpgrad_reference::read(path, &(*files)[s], &error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return false;
        }
        if ((*files)[s].function != slots[s].name) {
            std::fprintf(stderr, "error: %s names %s, the slot says %s\n", path.c_str(),
                         (*files)[s].function.c_str(), slots[s].name);
            return false;
        }
        if ((*files)[s].arity != slots[s].arity || (*files)[s].outputs != slots[s].outputs) {
            std::fprintf(stderr,
                         "error: %s declares arity %d and %d outputs, the slot says %d and %d\n",
                         path.c_str(), (*files)[s].arity, (*files)[s].outputs, slots[s].arity,
                         slots[s].outputs);
            return false;
        }
    }
    return true;
}

// Runs every slot that the file's arity allows and fills `report` with what it saw.
inline bool run(const std::string& directory, const Slot* slots, int slot_count, Launch launch,
                std::vector<SlotTally>* report) {
    std::vector<ulpgrad_reference::File> files;
    if (!prepare(directory, slots, slot_count, &files)) {
        return false;
    }
    report->assign(static_cast<std::size_t>(slot_count), SlotTally());
    long long golden_points = 0;

    for (int f = 0; f < slot_count; ++f) {
        const ulpgrad_reference::File& file = files[f];
        const int n = static_cast<int>(file.rows());
        const int arity = file.arity;
        golden_points += n;

        // The sample the kernel runs on: `arity` columns of patterns, uploaded as
        // floats so the device sees the exact argument the reference was built for.
        std::vector<float> inputs(static_cast<std::size_t>(arity) * n);
        for (int row = 0; row < n; ++row) {
            for (int a = 0; a < arity; ++a) {
                inputs[static_cast<std::size_t>(a) * n + row] =
                    bit_pattern_to_float(file.input(static_cast<std::size_t>(row), a));
            }
        }

        const std::size_t input_bytes = inputs.size() * sizeof(float);
        const std::size_t output_count =
            static_cast<std::size_t>(slot_count) * kMaxOutputs * static_cast<std::size_t>(n);
        float* device_x = nullptr;
        float* device_y = nullptr;
        if (cudaMalloc(&device_x, input_bytes) != cudaSuccess ||
            cudaMalloc(&device_y, output_count * sizeof(float)) != cudaSuccess) {
            std::fprintf(stderr, "error: cudaMalloc failed\n");
            cudaFree(device_x);
            cudaFree(device_y);
            return false;
        }
        if (cudaMemcpy(device_x, inputs.data(), input_bytes, cudaMemcpyHostToDevice) !=
            cudaSuccess) {
            std::fprintf(stderr, "error: cudaMemcpy to device failed\n");
            cudaFree(device_x);
            cudaFree(device_y);
            return false;
        }
        launch(device_x, device_y, n, arity);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "error: kernel failed: %s\n", cudaGetErrorString(cudaGetLastError()));
            cudaFree(device_x);
            cudaFree(device_y);
            return false;
        }
        std::vector<float> results(output_count);
        if (cudaMemcpy(results.data(), device_y, output_count * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "error: cudaMemcpy to host failed\n");
            cudaFree(device_x);
            cudaFree(device_y);
            return false;
        }
        cudaFree(device_x);
        cudaFree(device_y);

        for (int s = 0; s < slot_count; ++s) {
            if (slots[s].arity != arity) {
                continue;  // the file's points are not arguments of this function
            }
            SlotTally& tally = (*report)[static_cast<std::size_t>(s)];
            ++tally.files;

            for (int row = 0; row < n; ++row) {
                float arguments[kMaxArity] = {};
                for (int a = 0; a < arity; ++a) {
                    arguments[a] = inputs[static_cast<std::size_t>(a) * n + row];
                }
                float host_results[kMaxOutputs] = {};
                slots[s].evaluate(arguments, host_results);

                // Parity: the same bits, on every point, for every output. Raw
                // patterns rather than `ulp_distance`, because a NaN payload and
                // the sign of a zero are part of the answer.
                for (int o = 0; o < slots[s].outputs; ++o) {
                    const std::size_t at =
                        (static_cast<std::size_t>(s) * kMaxOutputs + o) * n + row;
                    const std::uint32_t host_bits = float_to_bit_pattern(host_results[o]);
                    const std::uint32_t device_bits = float_to_bit_pattern(results[at]);
                    ++tally.parity_points;
                    if (host_bits != device_bits) {
                        ++tally.parity_mismatches;
                        std::printf("PARITY  %-9s output %d row %d host=0x%08X device=0x%08X\n",
                                    slots[s].name, o, row, host_bits, device_bits);
                    }
                }

                // Bound: the device against the reference, only for the file that
                // belongs to this slot. The reference is per output, so a two-output
                // function is checked twice on the same arguments.
                if (s != f) {
                    continue;
                }
                bool argument_is_nan = false;
                for (int a = 0; a < arity; ++a) {
                    argument_is_nan = argument_is_nan || is_nan_bits(file.input(row, a));
                }
                for (int o = 0; o < slots[s].outputs; ++o) {
                    OutputTally& output = tally.output[o];
                    const std::size_t at =
                        (static_cast<std::size_t>(s) * kMaxOutputs + o) * n + row;
                    const std::uint32_t got_bits = float_to_bit_pattern(results[at]);
                    const std::uint32_t expected_bits = file.output(row, o);
                    if (argument_is_nan || is_nan_bits(expected_bits)) {
                        ++output.bit_points;
                        if (got_bits != expected_bits) {
                            ++output.bit_mismatches;
                            std::printf("BOUND   %-9s output %d row %d got=0x%08X reference=0x%08X (NaN)\n",
                                        slots[s].name, o, row, got_bits, expected_bits);
                        }
                        continue;
                    }
                    const unsigned distance = ulp_distance(bit_pattern_to_float(got_bits),
                                                           bit_pattern_to_float(expected_bits));
                    ++output.bound_points;
                    if (distance > output.max_ulp) {
                        output.max_ulp = distance;
                        output.worst_got = got_bits;
                        output.worst_expected = expected_bits;
                        for (int a = 0; a < arity; ++a) {
                            output.worst_inputs[a] = file.input(row, a);
                        }
                    }
                }
            }
        }
    }

    std::printf("reference: %s, %lld points in %d golden files\n", directory.c_str(),
                golden_points, slot_count);
    std::printf("parity: host against device, bit for bit, every function on every point\n");
    std::printf("bound: device against the mpmath reference, declared bound from tables.h\n");
    return true;
}

// Prints the per-slot verdict and returns the number of slots that failed. A slot
// that ran on no file is a hole, not a pass.
inline int report(const Slot* slots, int slot_count, const std::vector<SlotTally>& tallies) {
    int failures = 0;
    long long parity_points = 0;
    long long parity_mismatches = 0;
    long long bound_points = 0;
    long long bound_bit_points = 0;
    for (int s = 0; s < slot_count; ++s) {
        const SlotTally& tally = tallies[static_cast<std::size_t>(s)];
        parity_points += tally.parity_points;
        parity_mismatches += tally.parity_mismatches;
        for (int o = 0; o < slots[s].outputs; ++o) {
            bound_points += tally.output[o].bound_points;
            bound_bit_points += tally.output[o].bit_points;
        }
        bool ok = tally.files > 0 && tally.parity_mismatches == 0;
        for (int o = 0; o < slots[s].outputs; ++o) {
            const OutputTally& output = tally.output[o];
            ok = ok && output.max_ulp <= static_cast<unsigned>(slots[s].bounds[o]) &&
                 output.bit_mismatches == 0;
        }
        if (!ok) {
            ++failures;
        }
        for (int o = 0; o < slots[s].outputs; ++o) {
            const OutputTally& output = tally.output[o];
            std::string label = slots[s].name;
            if (slots[s].outputs > 1) {
                label += "[" + std::to_string(o) + "]";
            }
            std::printf(
                "%-5s  parity %6lld points, %lld mismatch  |  bound %6lld points"
                " (+%lld NaN), max %u ulp (bound %d)  %s\n",
                label.c_str(), tally.parity_points, tally.parity_mismatches, output.bound_points,
                output.bit_points, output.max_ulp, slots[s].bounds[o],
                (ok ? "ok" : "FAIL"));
            if (output.max_ulp > static_cast<unsigned>(slots[s].bounds[o]) ||
                output.bit_mismatches != 0) {
                std::printf("       worst input");
                for (int a = 0; a < slots[s].arity; ++a) {
                    std::printf(" 0x%08X", output.worst_inputs[a]);
                }
                std::printf(" got=0x%08X reference=0x%08X\n", output.worst_got,
                            output.worst_expected);
            }
        }
        if (tally.files == 0) {
            std::printf("%-5s  FAIL: no golden file with arity %d, the slot never ran\n",
                        slots[s].name, slots[s].arity);
        }
    }
    // The count a document may quote: what this run compared, parity and bound apart.
    std::printf("total: %lld parity comparisons, %lld mismatch  |  %lld bound comparisons"
                " (%lld by ulp, %lld bit for bit)\n",
                parity_points, parity_mismatches, bound_points + bound_bit_points, bound_points,
                bound_bit_points);
    std::printf("%s: %d of %d functions within parity and bound\n",
                failures == 0 ? "PASS" : "FAIL", slot_count - failures, slot_count);
    return failures;
}

// The whole check in one call: prepare, run, print, and the exit code the caller
// should return. 77 is not decided here: a suite with no device returns it before
// calling this.
inline int check(const std::string& directory, const Slot* slots, int slot_count, Launch launch) {
    std::vector<SlotTally> tallies;
    if (!run(directory, slots, slot_count, launch, &tallies)) {
        return 1;
    }
    return report(slots, slot_count, tallies) == 0 ? 0 : 1;
}

}  // namespace ulpgrad_harness
