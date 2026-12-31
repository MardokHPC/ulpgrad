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
// that did not is reported as a hole. When any slot declares a `bool` or `int64`
// output, the kernel also writes raw 64-bit columns and those outputs are compared
// for exact equality against `mismatches` buckets instead of ULP distance.
//
// The parser is tools/reference_csv.h, the same one the host tools use: a second
// reader of one schema diverges, and the one that diverges is always the one
// nobody runs.
//
// This file owns the comparison and the report, not the device runtime: the
// allocation, the copies and the synchronisation arrive in a `DeviceBackend`
// supplied by the suite (`harness_cuda.h` for the CUDA suites, the HIP and SYCL
// drivers under tests/contrib for the contributor check). One comparison shared
// by every backend means a backend report cannot disagree with the CUDA one about
// what a mismatch is.
//
// Exit codes follow the convention of the rest of these suites: 0 pass, 1
// failure, 77 skipped because there is no device. `main` of each suite owns 77.

#pragma once

#include "reference_csv.h"

#include "ulpgrad/detail/bits.h"

#include <cstddef>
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
// output, read from the generated table, never copied here: ULP for a binary32
// output, mismatches for a bool/int64 one. A slot whose results are exact sets
// `evaluate_exact` and lists the output types; the binary32 fields keep their
// zero-initialized default for the shipped float functions.
struct Slot {
    const char* name;
    int arity;
    int outputs;
    void (*evaluate)(const float* arguments, float* results);  // host binary32 evaluator
    int bounds[kMaxOutputs];
    void (*evaluate_exact)(const float* arguments, std::uint64_t* results) = nullptr;
    ulpgrad_reference::OutputType output_types[kMaxOutputs] = {
        ulpgrad_reference::OutputType::kBinary32,
        ulpgrad_reference::OutputType::kBinary32,
        ulpgrad_reference::OutputType::kBinary32,
        ulpgrad_reference::OutputType::kBinary32};
};

// Uploads `arity` columns of `n` floats and runs the kernel that writes
// `slot_count * kMaxOutputs` columns of `n` floats plus, when a slot is typed, the
// same layout in raw 64-bit results. The kernel is told how many arguments the
// file carries so a two-argument slot does not read a second column that was
// never uploaded.
using Launch = void (*)(const float* x, float* y, std::uint64_t* raw, int n, int arity);

// The device runtime calls the driver supplies: allocation, deallocation, the two
// copies, synchronisation and the last error string. A failure comes back as a
// null pointer or false, never as an exception out of `run`.
struct DeviceBackend {
    void* (*allocate)(std::size_t bytes);
    void (*deallocate)(void* pointer);
    bool (*copy_to_device)(void* device, const void* host, std::size_t bytes);
    bool (*copy_to_host)(void* host, const void* device, std::size_t bytes);
    bool (*synchronize)();
    const char* (*last_error)();
};

// What one output of one slot accumulated, split by the question it answers.
struct OutputTally {
    long long bound_points = 0;  // points that carry a ULP distance
    long long bit_points = 0;    // points compared bit for bit, i.e. NaN at an end
    long long bit_mismatches = 0;
    long long exact_points = 0;    // bool/int64 results compared raw
    long long exact_mismatches = 0;
    unsigned max_ulp = 0;
    std::uint32_t worst_inputs[kMaxArity] = {};
    std::uint32_t worst_got = 0;
    std::uint32_t worst_expected = 0;
    std::uint64_t exact_worst_got = 0;
    std::uint64_t exact_worst_expected = 0;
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
        for (int o = 0; o < slots[s].outputs; ++o) {
            if ((*files)[s].output_type(o) != slots[s].output_types[o]) {
                std::fprintf(stderr, "error: %s output %d type disagrees with the slot table\n",
                             path.c_str(), o);
                return false;
            }
            if (slots[s].output_types[o] == ulpgrad_reference::OutputType::kBinary32 &&
                slots[s].evaluate == nullptr) {
                std::fprintf(stderr, "error: %s output %d is binary32 but the slot has no evaluator\n",
                             slots[s].name, o);
                return false;
            }
            if (slots[s].output_types[o] != ulpgrad_reference::OutputType::kBinary32 &&
                slots[s].evaluate_exact == nullptr) {
                std::fprintf(stderr, "error: %s output %d is typed but the slot has no evaluator\n",
                             slots[s].name, o);
                return false;
            }
        }
    }
    return true;
}

// Runs every slot that the file's arity allows and fills `report` with what it saw.
// `golden_points_out`, when not null, receives the point count read from the
// files; `print_limit` caps the per-point mismatch lines (negative is unlimited,
// the CUDA default) so a device that disagrees everywhere cannot drown a report,
// while the tallies stay complete.
inline bool run(const std::string& directory, const Slot* slots, int slot_count, Launch launch,
                const DeviceBackend& backend, std::vector<SlotTally>* report,
                long long* golden_points_out = nullptr, long long print_limit = -1) {
    std::vector<ulpgrad_reference::File> files;
    if (!prepare(directory, slots, slot_count, &files)) {
        return false;
    }
    report->assign(static_cast<std::size_t>(slot_count), SlotTally());
    long long golden_points = 0;
    long long printed_lines = 0;
    long long suppressed_lines = 0;
    const auto detail_allowed = [&]() {
        if (print_limit >= 0 && printed_lines >= print_limit) {
            ++suppressed_lines;
            return false;
        }
        ++printed_lines;
        return true;
    };
    bool any_exact = false;
    for (int s = 0; s < slot_count; ++s) {
        for (int o = 0; o < slots[s].outputs; ++o) {
            if (slots[s].output_types[o] != ulpgrad_reference::OutputType::kBinary32) {
                any_exact = true;
            }
        }
    }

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
        float* device_x = static_cast<float*>(backend.allocate(input_bytes));
        float* device_y =
            static_cast<float*>(backend.allocate(output_count * sizeof(float)));
        std::uint64_t* device_raw = nullptr;
        bool allocated = device_x != nullptr && device_y != nullptr;
        if (allocated && any_exact) {
            device_raw = static_cast<std::uint64_t*>(
                backend.allocate(output_count * sizeof(std::uint64_t)));
            allocated = device_raw != nullptr;
        }
        if (!allocated) {
            std::fprintf(stderr, "error: device allocation failed\n");
            if (device_x != nullptr) {
                backend.deallocate(device_x);
            }
            if (device_y != nullptr) {
                backend.deallocate(device_y);
            }
            if (device_raw != nullptr) {
                backend.deallocate(device_raw);
            }
            return false;
        }
        if (!backend.copy_to_device(device_x, inputs.data(), input_bytes)) {
            std::fprintf(stderr, "error: copy to device failed\n");
            backend.deallocate(device_x);
            backend.deallocate(device_y);
            if (device_raw != nullptr) {
                backend.deallocate(device_raw);
            }
            return false;
        }
        launch(device_x, device_y, device_raw, n, arity);
        if (!backend.synchronize()) {
            std::fprintf(stderr, "error: kernel failed: %s\n", backend.last_error());
            backend.deallocate(device_x);
            backend.deallocate(device_y);
            if (device_raw != nullptr) {
                backend.deallocate(device_raw);
            }
            return false;
        }
        std::vector<float> results(output_count);
        std::vector<std::uint64_t> raw_results(any_exact ? output_count : 0u);
        bool copied = backend.copy_to_host(results.data(), device_y, output_count * sizeof(float));
        if (copied && any_exact) {
            copied = backend.copy_to_host(raw_results.data(), device_raw,
                                          output_count * sizeof(std::uint64_t));
        }
        if (!copied) {
            std::fprintf(stderr, "error: copy to host failed\n");
            backend.deallocate(device_x);
            backend.deallocate(device_y);
            if (device_raw != nullptr) {
                backend.deallocate(device_raw);
            }
            return false;
        }
        backend.deallocate(device_x);
        backend.deallocate(device_y);
        if (device_raw != nullptr) {
            backend.deallocate(device_raw);
        }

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
                std::uint64_t host_raw[kMaxOutputs] = {};
                bool need_float = false;
                bool need_raw = false;
                for (int o = 0; o < slots[s].outputs; ++o) {
                    if (slots[s].output_types[o] == ulpgrad_reference::OutputType::kBinary32) {
                        need_float = true;
                    } else {
                        need_raw = true;
                    }
                }
                if (need_float) {
                    slots[s].evaluate(arguments, host_results);
                }
                if (need_raw) {
                    slots[s].evaluate_exact(arguments, host_raw);
                }

                // Parity: the same bits, on every point, for every output. Raw
                // patterns rather than `ulp_distance`, because a NaN payload and
                // the sign of a zero are part of the answer.
                for (int o = 0; o < slots[s].outputs; ++o) {
                    const std::size_t at =
                        (static_cast<std::size_t>(s) * kMaxOutputs + o) * n + row;
                    ++tally.parity_points;
                    if (slots[s].output_types[o] == ulpgrad_reference::OutputType::kBinary32) {
                        const std::uint32_t host_bits = float_to_bit_pattern(host_results[o]);
                        const std::uint32_t device_bits = float_to_bit_pattern(results[at]);
                        if (host_bits != device_bits) {
                            ++tally.parity_mismatches;
                            if (detail_allowed()) {
                                std::printf(
                                    "PARITY  %-9s output %d row %d host=0x%08X device=0x%08X\n",
                                    slots[s].name, o, row, host_bits, device_bits);
                            }
                        }
                    } else {
                        const std::uint64_t host_bits = host_raw[o];
                        const std::uint64_t device_bits =
                            raw_results.empty() ? 0u : raw_results[at];
                        if (host_bits != device_bits) {
                            ++tally.parity_mismatches;
                            if (detail_allowed()) {
                                std::printf(
                                    "PARITY  %-9s output %d row %d host=0x%016llX"
                                    " device=0x%016llX\n",
                                    slots[s].name, o, row,
                                    static_cast<unsigned long long>(host_bits),
                                    static_cast<unsigned long long>(device_bits));
                            }
                        }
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
                    if (slots[s].output_types[o] != ulpgrad_reference::OutputType::kBinary32) {
                        const std::uint64_t got_raw = raw_results.empty() ? 0u : raw_results[at];
                        const std::uint64_t expected_raw = file.output_raw(row, o);
                        ++output.exact_points;
                        if (got_raw != expected_raw) {
                            ++output.exact_mismatches;
                            output.exact_worst_got = got_raw;
                            output.exact_worst_expected = expected_raw;
                            for (int a = 0; a < arity; ++a) {
                                output.worst_inputs[a] = file.input(row, a);
                            }
                        }
                        continue;
                    }
                    const std::uint32_t got_bits = float_to_bit_pattern(results[at]);
                    const std::uint32_t expected_bits = file.output(row, o);
                    if (argument_is_nan || is_nan_bits(expected_bits) || is_nan_bits(got_bits)) {
                        ++output.bit_points;
                        if (got_bits != expected_bits) {
                            ++output.bit_mismatches;
                            if (detail_allowed()) {
                                std::printf(
                                    "BOUND   %-9s output %d row %d got=0x%08X"
                                    " reference=0x%08X (NaN)\n",
                                    slots[s].name, o, row, got_bits, expected_bits);
                            }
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

    if (golden_points_out != nullptr) {
        *golden_points_out = golden_points;
    }
    if (suppressed_lines != 0) {
        std::printf("... %lld mismatch lines suppressed\n", suppressed_lines);
    }
    std::printf("reference: %s, %lld points in %d golden files\n", directory.c_str(),
                golden_points, slot_count);
    std::printf("parity: host against device, bit for bit, every function on every point\n");
    std::printf("bound: device against the mpmath reference, declared bound from tables.h\n");
    return true;
}

// One slot's verdict: it ran on at least one file, host and device agree bit for
// bit on every point, and every output is within its declared bound. The one
// definition, used by the verbose report and by the contributor summary.
inline bool slot_ok(const Slot& slot, const SlotTally& tally) {
    if (tally.files <= 0 || tally.parity_mismatches != 0) {
        return false;
    }
    for (int o = 0; o < slot.outputs; ++o) {
        const OutputTally& output = tally.output[o];
        if (slot.output_types[o] == ulpgrad_reference::OutputType::kBinary32) {
            if (output.max_ulp > static_cast<unsigned>(slot.bounds[o]) ||
                output.bit_mismatches != 0) {
                return false;
            }
        } else if (output.exact_mismatches > slot.bounds[o]) {
            return false;
        }
    }
    return true;
}

// The worst-point lines printed under a failed output: one format for the verbose
// report and the contributor summary.
inline void print_worst_binary32(const Slot& slot, const OutputTally& output) {
    std::printf("       worst input");
    for (int a = 0; a < slot.arity; ++a) {
        std::printf(" 0x%08X", output.worst_inputs[a]);
    }
    std::printf(" got=0x%08X reference=0x%08X\n", output.worst_got, output.worst_expected);
}

inline void print_worst_typed(const Slot& slot, const OutputTally& output) {
    std::printf("       worst input");
    for (int a = 0; a < slot.arity; ++a) {
        std::printf(" 0x%08X", output.worst_inputs[a]);
    }
    std::printf(" got=0x%016llX reference=0x%016llX\n",
                static_cast<unsigned long long>(output.exact_worst_got),
                static_cast<unsigned long long>(output.exact_worst_expected));
}

// Prints the per-slot verdict and returns the number of slots that failed. A slot
// that ran on no file is a hole, not a pass.
inline int report(const Slot* slots, int slot_count, const std::vector<SlotTally>& tallies) {
    int failures = 0;
    long long parity_points = 0;
    long long parity_mismatches = 0;
    long long bound_points = 0;
    long long bound_bit_points = 0;
    long long exact_points = 0;
    long long exact_mismatches = 0;
    for (int s = 0; s < slot_count; ++s) {
        const SlotTally& tally = tallies[static_cast<std::size_t>(s)];
        parity_points += tally.parity_points;
        parity_mismatches += tally.parity_mismatches;
        const bool ok = slot_ok(slots[s], tally);
        for (int o = 0; o < slots[s].outputs; ++o) {
            const OutputTally& output = tally.output[o];
            if (slots[s].output_types[o] == ulpgrad_reference::OutputType::kBinary32) {
                bound_points += output.bound_points;
                bound_bit_points += output.bit_points;
            } else {
                exact_points += output.exact_points;
                exact_mismatches += output.exact_mismatches;
            }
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
            if (slots[s].output_types[o] == ulpgrad_reference::OutputType::kBinary32) {
                std::printf(
                    "%-5s  parity %6lld points, %lld mismatch  |  bound %6lld points"
                    " (+%lld NaN), max %u ulp (bound %d)  %s\n",
                    label.c_str(), tally.parity_points, tally.parity_mismatches,
                    output.bound_points, output.bit_points, output.max_ulp, slots[s].bounds[o],
                    (ok ? "ok" : "FAIL"));
                if (output.max_ulp > static_cast<unsigned>(slots[s].bounds[o]) ||
                    output.bit_mismatches != 0) {
                    print_worst_binary32(slots[s], output);
                }
            } else {
                std::printf(
                    "%-5s  parity %6lld points, %lld mismatch  |  exact %6lld points,"
                    " %lld mismatch (bound %d)  %s\n",
                    label.c_str(), tally.parity_points, tally.parity_mismatches,
                    output.exact_points, output.exact_mismatches, slots[s].bounds[o],
                    (ok ? "ok" : "FAIL"));
                if (output.exact_mismatches > slots[s].bounds[o]) {
                    print_worst_typed(slots[s], output);
                }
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
    if (exact_points != 0) {
        std::printf("exact: %lld comparisons, %lld mismatch\n", exact_points, exact_mismatches);
    }
    std::printf("%s: %d of %d functions within parity and bound\n",
                failures == 0 ? "PASS" : "FAIL", slot_count - failures, slot_count);
    return failures;
}

// The whole check in one call: prepare, run, print, and the exit code the caller
// should return. 77 is not decided here: a suite with no device returns it before
// calling this.
inline int check(const std::string& directory, const Slot* slots, int slot_count, Launch launch,
                 const DeviceBackend& backend) {
    std::vector<SlotTally> tallies;
    if (!run(directory, slots, slot_count, launch, backend, &tallies)) {
        return 1;
    }
    return report(slots, slot_count, tallies) == 0 ? 0 : 1;
}

}  // namespace ulpgrad_harness
