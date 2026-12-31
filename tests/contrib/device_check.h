// Shared front end of the contributor device check: the compact float32 report
// and the optional JSON. The comparison is tests/device/harness.h and the slots
// are tests/device/float32_slots.h; both HIP and SYCL drivers call in here, so
// the two backends cannot drift apart in what they print or how they rank a run.
//
// Exit codes follow the device suites: 0 pass, 1 failure, 77 no device. The
// driver owns 77, before it builds the queue or the stream.

#pragma once

#include "../device/harness.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace ulpgrad_contrib {

struct Environment {
    std::string backend;   // "HIP" or "SYCL"
    std::string api;       // runtime API and platform
    std::string gpu;       // adapter name and architecture
    std::string driver;    // driver and runtime version
    std::string compiler;  // compiler identification
};

struct Options {
    std::string reference;
    std::string json_path;
};

struct Totals {
    long long parity_points = 0;
    long long parity_mismatches = 0;
    long long bound_points = 0;
    long long bound_bit_points = 0;
    long long bound_bit_mismatches = 0;
    long long exact_points = 0;
    long long exact_mismatches = 0;
    int failures = 0;
};

inline Totals summarize(const ulpgrad_harness::Slot* slots, int slot_count,
                        const std::vector<ulpgrad_harness::SlotTally>& tallies) {
    Totals totals;
    for (int s = 0; s < slot_count; ++s) {
        const ulpgrad_harness::SlotTally& tally = tallies[static_cast<std::size_t>(s)];
        totals.parity_points += tally.parity_points;
        totals.parity_mismatches += tally.parity_mismatches;
        for (int o = 0; o < slots[s].outputs; ++o) {
            const ulpgrad_harness::OutputTally& output = tally.output[o];
            if (slots[s].output_types[o] == ulpgrad_reference::OutputType::kBinary32) {
                totals.bound_points += output.bound_points;
                totals.bound_bit_points += output.bit_points;
                totals.bound_bit_mismatches += output.bit_mismatches;
            } else {
                totals.exact_points += output.exact_points;
                totals.exact_mismatches += output.exact_mismatches;
            }
        }
        if (!ulpgrad_harness::slot_ok(slots[s], tally)) {
            ++totals.failures;
        }
    }
    return totals;
}

// One slot in the compact table: `name max_ulp/bound[,max_ulp/bound...] mismatch`,
// where a typed output shows its exact mismatches over the allowed bound and the
// trailing count is parity plus NaN/bit plus exact mismatches. A failing slot
// ends with `!`.
inline std::string slot_entry(const ulpgrad_harness::Slot& slot,
                              const ulpgrad_harness::SlotTally& tally) {
    std::string entry = slot.name;
    long long mismatches = tally.parity_mismatches;
    for (int o = 0; o < slot.outputs; ++o) {
        const ulpgrad_harness::OutputTally& output = tally.output[o];
        entry += (o == 0) ? " " : ",";
        if (slot.output_types[o] == ulpgrad_reference::OutputType::kBinary32) {
            entry += std::to_string(output.max_ulp);
            mismatches += output.bit_mismatches;
        } else {
            entry += std::to_string(output.exact_mismatches);
            mismatches += output.exact_mismatches;
        }
        entry += "/";
        entry += std::to_string(slot.bounds[o]);
    }
    entry += " ";
    entry += std::to_string(mismatches);
    if (!ulpgrad_harness::slot_ok(slot, tally)) {
        entry += "!";
    }
    return entry;
}

inline void print_compact_slots(const ulpgrad_harness::Slot* slots, int slot_count,
                                const std::vector<ulpgrad_harness::SlotTally>& tallies) {
    std::printf(
        "slots: max_ulp/bound per output (typed: exact mismatches/bound), mismatch count,"
        " ! = FAIL\n");
    std::string line;
    for (int s = 0; s < slot_count; ++s) {
        const std::string entry =
            slot_entry(slots[s], tallies[static_cast<std::size_t>(s)]);
        if (!line.empty() && line.size() + 2 + entry.size() > 100) {
            std::printf("%s\n", line.c_str());
            line.clear();
        }
        if (!line.empty()) {
            line += "  ";
        }
        line += entry;
    }
    if (!line.empty()) {
        std::printf("%s\n", line.c_str());
    }
}

inline const char* output_type_name(ulpgrad_reference::OutputType type) {
    switch (type) {
        case ulpgrad_reference::OutputType::kBinary32:
            return "binary32";
        case ulpgrad_reference::OutputType::kBinary64:
            return "binary64";
        case ulpgrad_reference::OutputType::kBool:
            return "bool";
        case ulpgrad_reference::OutputType::kInt64:
            return "int64";
    }
    return "unknown";
}

inline std::string json_escape(const std::string& value) {
    std::string escaped;
    for (const char c : value) {
        switch (c) {
            case '"':
                escaped += "\\\"";
                break;
            case '\\':
                escaped += "\\\\";
                break;
            case '\n':
                escaped += "\\n";
                break;
            case '\r':
                escaped += "\\r";
                break;
            case '\t':
                escaped += "\\t";
                break;
            default:
                if (static_cast<unsigned char>(c) < 0x20u) {
                    char buffer[8];
                    std::snprintf(buffer, sizeof buffer, "\\u%04x",
                                  static_cast<unsigned>(static_cast<unsigned char>(c)));
                    escaped += buffer;
                } else {
                    escaped += c;
                }
        }
    }
    return escaped;
}

inline bool write_json(const std::string& path, const Options& options,
                       const Environment& environment, long long golden_points,
                       int slot_count, const ulpgrad_harness::Slot* slots,
                       const std::vector<ulpgrad_harness::SlotTally>& tallies,
                       const Totals& totals) {
    std::FILE* stream = std::fopen(path.c_str(), "wb");
    if (stream == nullptr) {
        std::fprintf(stderr, "error: cannot write %s\n", path.c_str());
        return false;
    }
    std::fprintf(stream, "{\n");
    std::fprintf(stream, "  \"tool\": \"ulpgrad device check\",\n");
    std::fprintf(stream, "  \"line\": \"float32\",\n");
    std::fprintf(stream, "  \"backend\": \"%s\",\n", json_escape(environment.backend).c_str());
    std::fprintf(stream, "  \"api\": \"%s\",\n", json_escape(environment.api).c_str());
    std::fprintf(stream, "  \"gpu\": \"%s\",\n", json_escape(environment.gpu).c_str());
    std::fprintf(stream, "  \"driver\": \"%s\",\n", json_escape(environment.driver).c_str());
    std::fprintf(stream, "  \"compiler\": \"%s\",\n", json_escape(environment.compiler).c_str());
    std::fprintf(stream, "  \"reference\": \"%s\",\n", json_escape(options.reference).c_str());
    std::fprintf(stream, "  \"golden_files\": %d,\n", slot_count);
    std::fprintf(stream, "  \"golden_points\": %lld,\n", golden_points);
    std::fprintf(stream, "  \"slot_count\": %d,\n", slot_count);
    std::fprintf(stream, "  \"failures\": %d,\n", totals.failures);
    std::fprintf(stream, "  \"pass\": %s,\n", totals.failures == 0 ? "true" : "false");
    std::fprintf(stream,
                 "  \"totals\": {\"parity_comparisons\": %lld, \"parity_mismatches\": %lld, "
                 "\"bound_comparisons\": %lld, \"bound_by_ulp\": %lld, "
                 "\"bound_bit_for_bit\": %lld, \"bound_bit_mismatches\": %lld, "
                 "\"exact_comparisons\": %lld, \"exact_mismatches\": %lld},\n",
                 totals.parity_points, totals.parity_mismatches,
                 totals.bound_points + totals.bound_bit_points, totals.bound_points,
                 totals.bound_bit_points, totals.bound_bit_mismatches, totals.exact_points,
                 totals.exact_mismatches);
    std::fprintf(stream, "  \"slots\": [\n");
    for (int s = 0; s < slot_count; ++s) {
        const ulpgrad_harness::Slot& slot = slots[s];
        const ulpgrad_harness::SlotTally& tally = tallies[static_cast<std::size_t>(s)];
        std::fprintf(stream, "    {\"name\": \"%s\", \"arity\": %d, \"outputs\": %d, "
                             "\"files\": %lld, \"ok\": %s, \"parity_points\": %lld, "
                             "\"parity_mismatches\": %lld, \"output\": [\n",
                     json_escape(slot.name).c_str(), slot.arity, slot.outputs, tally.files,
                     ulpgrad_harness::slot_ok(slot, tally) ? "true" : "false",
                     tally.parity_points, tally.parity_mismatches);
        for (int o = 0; o < slot.outputs; ++o) {
            const ulpgrad_harness::OutputTally& output = tally.output[o];
            const bool binary32 =
                slot.output_types[o] == ulpgrad_reference::OutputType::kBinary32;
            std::fprintf(stream,
                         "      {\"output\": %d, \"type\": \"%s\", \"bound\": %d, "
                         "\"max_ulp\": %u, \"bound_points\": %lld, \"bound_bit_points\": %lld, "
                         "\"bound_bit_mismatches\": %lld, \"exact_points\": %lld, "
                         "\"exact_mismatches\": %lld",
                         o, output_type_name(slot.output_types[o]), slot.bounds[o],
                         output.max_ulp, output.bound_points, output.bit_points,
                         output.bit_mismatches, output.exact_points, output.exact_mismatches);
            if (binary32 && output.max_ulp > 0) {
                std::fprintf(stream, ", \"worst_inputs\": [");
                for (int a = 0; a < slot.arity; ++a) {
                    std::fprintf(stream, "%s\"0x%08X\"", a == 0 ? "" : ", ",
                                 output.worst_inputs[a]);
                }
                std::fprintf(stream, "], \"worst_got\": \"0x%08X\", \"worst_expected\": \"0x%08X\"",
                             output.worst_got, output.worst_expected);
            } else if (!binary32 && output.exact_mismatches > 0) {
                std::fprintf(stream, ", \"worst_inputs\": [");
                for (int a = 0; a < slot.arity; ++a) {
                    std::fprintf(stream, "%s\"0x%08X\"", a == 0 ? "" : ", ",
                                 output.worst_inputs[a]);
                }
                std::fprintf(stream,
                             "], \"worst_got\": \"0x%016llX\", \"worst_expected\": "
                             "\"0x%016llX\"",
                             static_cast<unsigned long long>(output.exact_worst_got),
                             static_cast<unsigned long long>(output.exact_worst_expected));
            }
            std::fprintf(stream, "}%s\n", o + 1 < slot.outputs ? "," : "");
        }
        std::fprintf(stream, "    ]}%s\n", s + 1 < slot_count ? "," : "");
    }
    std::fprintf(stream, "  ]\n}\n");
    const bool ok = std::ferror(stream) == 0;
    if (std::fclose(stream) != 0 || !ok) {
        std::fprintf(stderr, "error: short write to %s\n", path.c_str());
        return false;
    }
    return true;
}

// One line per failing output plus the worst point the tally kept, using the same
// worst-point format as the verbose report. Passing slots are not repeated.
inline void print_failure_details(const ulpgrad_harness::Slot* slots, int slot_count,
                                  const std::vector<ulpgrad_harness::SlotTally>& tallies) {
    for (int s = 0; s < slot_count; ++s) {
        const ulpgrad_harness::Slot& slot = slots[s];
        const ulpgrad_harness::SlotTally& tally = tallies[static_cast<std::size_t>(s)];
        if (ulpgrad_harness::slot_ok(slot, tally)) {
            continue;
        }
        if (tally.files == 0) {
            std::printf("FAIL  %s: no golden file with arity %d\n", slot.name, slot.arity);
            continue;
        }
        for (int o = 0; o < slot.outputs; ++o) {
            const ulpgrad_harness::OutputTally& output = tally.output[o];
            std::string label = slot.name;
            if (slot.outputs > 1) {
                label += "[" + std::to_string(o) + "]";
            }
            if (slot.output_types[o] == ulpgrad_reference::OutputType::kBinary32) {
                std::printf(
                    "FAIL  %s: parity %lld mismatch | bound %lld ulp points, %lld NaN "
                    "points (%lld mismatch), max %u ulp (bound %d)\n",
                    label.c_str(), tally.parity_mismatches, output.bound_points,
                    output.bit_points, output.bit_mismatches, output.max_ulp, slot.bounds[o]);
                if (output.max_ulp > static_cast<unsigned>(slot.bounds[o])) {
                    ulpgrad_harness::print_worst_binary32(slot, output);
                }
            } else {
                std::printf(
                    "FAIL  %s: parity %lld mismatch | exact %lld mismatch (bound %d)\n",
                    label.c_str(), tally.parity_mismatches, output.exact_mismatches,
                    slot.bounds[o]);
                if (output.exact_mismatches > slot.bounds[o]) {
                    ulpgrad_harness::print_worst_typed(slot, output);
                }
            }
        }
    }
}

// Runs the check, prints the compact message (plus the failing outputs' detail on
// failure) and writes the JSON when asked. The per-point mismatch lines are capped
// so a backend that disagrees everywhere cannot flood the report.
inline int run_and_report(const Options& options, const Environment& environment,
                          const ulpgrad_harness::Slot* slots, int slot_count,
                          ulpgrad_harness::Launch launch,
                          const ulpgrad_harness::DeviceBackend& backend,
                          long long print_limit = 20) {
    std::printf("ulpgrad device check (float32 line, %d slots)\n", slot_count);
    std::printf("backend: %s | api: %s | gpu: %s | driver: %s\n", environment.backend.c_str(),
                environment.api.c_str(), environment.gpu.c_str(), environment.driver.c_str());
    std::printf("compiler: %s\n", environment.compiler.c_str());
    std::fflush(stdout);

    std::vector<ulpgrad_harness::SlotTally> tallies;
    long long golden_points = 0;
    if (!ulpgrad_harness::run(options.reference, slots, slot_count, launch, backend, &tallies,
                              &golden_points, print_limit)) {
        return 1;
    }
    const Totals totals = summarize(slots, slot_count, tallies);
    print_compact_slots(slots, slot_count, tallies);
    std::printf("total: %lld parity comparisons, %lld mismatch  |  %lld bound comparisons"
                " (%lld by ulp, %lld bit for bit)\n",
                totals.parity_points, totals.parity_mismatches,
                totals.bound_points + totals.bound_bit_points, totals.bound_points,
                totals.bound_bit_points);
    if (totals.exact_points != 0) {
        std::printf("exact: %lld comparisons, %lld mismatch\n", totals.exact_points,
                    totals.exact_mismatches);
    }
    if (totals.failures != 0) {
        std::printf("failures:\n");
        print_failure_details(slots, slot_count, tallies);
    }
    if (!options.json_path.empty()) {
        if (!write_json(options.json_path, options, environment, golden_points, slot_count,
                        slots, tallies, totals)) {
            return 1;
        }
        std::printf("json: %s\n", options.json_path.c_str());
    }
    std::printf("%s: %d of %d functions within parity and bound\n",
                totals.failures == 0 ? "PASS" : "FAIL", slot_count - totals.failures,
                slot_count);
    return totals.failures == 0 ? 0 : 1;
}

}  // namespace ulpgrad_contrib
