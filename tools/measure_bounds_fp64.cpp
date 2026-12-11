// Measures the ULP error of the fp64 line against the committed golden reference
// and writes data/error-bounds-fp64.json.
//
// This is the only producer of that file. The declared bounds in
// include/ulpgrad/fp64/tables64.h and the prose table in docs/error-tables.md are
// both generated from its output, so a number in the docs cannot disagree with a
// number the code can read: either they come from the same measurement, or
// tests/test_fp64_table_freshness.cpp fails.
//
// The fingerprint of every record is the same as the float32 file's, plus
// `"precision": "float64"`: the generators read both, and a record that does not
// say what word size it measured would be one more field to infer.
//
// Usage:
//   ulpgrad_measure_fp64 [--data-dir data] [--out data/error-bounds-fp64.json]
//
// Exit code is 0 only when every reference file was read, its declared arity and
// output count matched the table below, every NaN input came back bit-identical,
// and every NaN *result* matched the pattern the reference generator promised.

#include "measurement64.h"
#include "measurement_env.h"
#include "reference_csv.h"

#include "ulpgrad/fp64/exp.h"
#include "ulpgrad/fp64/log.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

// The functions under measurement, in the order they appear in the JSON.
constexpr struct {
    const char* name;
    int arity;
    int outputs;
    void (*evaluate)(const double* arguments, double* results);
} kFunctions[] = {
    {"exp", 1, 1, [](const double* in, double* out) { out[0] = ulpgrad::fp64::exp(in[0]); }},
    {"log", 1, 1, [](const double* in, double* out) { out[0] = ulpgrad::fp64::log(in[0]); }},
};

constexpr int kFunctionCount = static_cast<int>(sizeof kFunctions / sizeof kFunctions[0]);

double percentage(long long part, long long whole) {
    if (whole == 0) {
        return 0.0;
    }
    return 100.0 * static_cast<double>(part) / static_cast<double>(whole);
}

// The arguments of the worst point, as one string: 16 hex digits per pattern,
// because that is the only description of a point that survives the round trip.
std::string worst_text(const std::uint64_t* inputs, int arity) {
    std::string text;
    char pattern[24];
    for (int a = 0; a < arity; ++a) {
        std::snprintf(pattern, sizeof pattern, "0x%016llX",
                      static_cast<unsigned long long>(inputs[a]));
        if (a != 0) {
            text += ' ';
        }
        text += pattern;
    }
    return text;
}

void emit_json(std::FILE* out, const std::vector<ulpgrad_reference::File64>& files,
               const std::vector<ulpgrad_measure64::Result>& results) {
    const std::string cpu = ulpgrad_report::cpu_name();
    std::fprintf(out, "{\n");
    std::fprintf(out, "  \"schema\": 2,\n");
    std::fprintf(out, "  \"precision\": \"float64\",\n");
    std::fprintf(out, "  \"generated_by\": \"tools/measure_bounds_fp64.cpp\",\n");
    std::fprintf(out, "  \"date\": \"%s\",\n", __DATE__);
    std::fprintf(out, "  \"machine\": {\n");
    std::fprintf(out, "    \"os\": \"%s\",\n", ulpgrad_report::os_name());
    std::fprintf(out, "    \"arch\": \"%s\",\n", ulpgrad_report::architecture());
    std::fprintf(out, "    \"cpu\": \"%s\",\n", cpu.c_str());
    std::fprintf(out, "    \"compiler\": \"%s\"\n", ulpgrad_report::compiler_description().c_str());
    std::fprintf(out, "  },\n");
    std::fprintf(out, "  \"functions\": [\n");
    std::size_t emitted = 0;
    std::size_t total = 0;
    for (int f = 0; f < kFunctionCount; ++f) {
        total += static_cast<std::size_t>(kFunctions[f].outputs);
    }
    for (int f = 0; f < kFunctionCount; ++f) {
        const ulpgrad_reference::File64& file = files[f];
        const ulpgrad_measure64::Result& result = results[f];
        for (int o = 0; o < kFunctions[f].outputs; ++o) {
            const ulpgrad_measure64::OutputResult& stats = result.output[o];
            std::fprintf(out, "    {\n");
            std::fprintf(out, "      \"name\": \"%s\",\n", kFunctions[f].name);
            std::fprintf(out, "      \"output\": %d,\n", o);
            std::fprintf(out, "      \"arity\": %d,\n", file.arity);
            std::fprintf(out, "      \"outputs\": %d,\n", file.outputs);
            std::fprintf(out, "      \"reference\": \"%s\",\n", file.reference.c_str());
            std::fprintf(out, "      \"seed\": \"%s\",\n", file.seed.c_str());
            std::fprintf(out, "      \"points\": %lld,\n", result.points);
            std::fprintf(out, "      \"measured_points\": %lld,\n", stats.measured);
            std::fprintf(out, "      \"nan_inputs\": %lld,\n", result.nan_arguments);
            std::fprintf(out, "      \"nan_outputs\": %lld,\n", stats.nan_results);
            std::fprintf(out, "      \"nan_mismatches\": %lld,\n", stats.nan_mismatches);
            std::fprintf(out, "      \"max_ulp\": %llu,\n",
                         static_cast<unsigned long long>(stats.max_ulp));
            std::fprintf(out, "      \"worst_input\": \"%s\",\n",
                         worst_text(stats.worst_inputs, file.arity).c_str());
            std::fprintf(out, "      \"exactly_rounded_pct\": %.2f,\n",
                         percentage(stats.exact, stats.measured));
            std::fprintf(out, "      \"buckets\": [\n");
            for (int b = 0; b < ulpgrad_measure64::kBucketCount; ++b) {
                const ulpgrad_measure64::Bucket& bucket = stats.buckets[b];
                std::fprintf(out,
                             "        {\"range\": \"%s\", \"max_ulp\": %llu, \"points\": %lld, "
                             "\"exactly_rounded_pct\": %.2f, \"worst_input\": \"%s\"}%s\n",
                             ulpgrad_measure64::kBucketRange[b],
                             static_cast<unsigned long long>(bucket.max_ulp), bucket.points,
                             percentage(bucket.exact, bucket.points),
                             worst_text(bucket.worst_inputs, file.arity).c_str(),
                             (b + 1 < ulpgrad_measure64::kBucketCount) ? "," : "");
            }
            std::fprintf(out, "      ]\n");
            ++emitted;
            std::fprintf(out, "    }%s\n", (emitted < total) ? "," : "");
        }
    }
    std::fprintf(out, "  ]\n");
    std::fprintf(out, "}\n");
}

void print_summary(const char* name, int outputs, const ulpgrad_reference::File64& file,
                   const ulpgrad_measure64::Result& result) {
    for (int o = 0; o < outputs; ++o) {
        const ulpgrad_measure64::OutputResult& stats = result.output[o];
        std::string label = name;
        if (outputs > 1) {
            label += "[" + std::to_string(o) + "]";
        }
        std::printf("%-6s %6lld points (%lld measured, %lld NaN in, %lld NaN out)  max %llu ulp  "
                    "exactly rounded %.2f%%  worst %s\n",
                    label.c_str(), result.points, stats.measured, result.nan_arguments,
                    stats.nan_results, static_cast<unsigned long long>(stats.max_ulp),
                    percentage(stats.exact, stats.measured),
                    worst_text(stats.worst_inputs, file.arity).c_str());
        for (int b = 0; b < ulpgrad_measure64::kBucketCount; ++b) {
            const ulpgrad_measure64::Bucket& bucket = stats.buckets[b];
            std::printf("        |x| %-9s %6lld points  max %llu ulp  exactly rounded %.2f%%\n",
                        ulpgrad_measure64::kBucketRange[b], bucket.points,
                        static_cast<unsigned long long>(bucket.max_ulp),
                        percentage(bucket.exact, bucket.points));
        }
        if (stats.nan_mismatches != 0) {
            std::printf("        %lld NaN results did not match the reference pattern\n",
                        stats.nan_mismatches);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string data_dir = "data";
    std::string out_path = "data/error-bounds-fp64.json";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--data-dir") == 0 && i + 1 < argc) {
            data_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else {
            std::fprintf(stderr, "usage: %s [--data-dir DIR] [--out FILE]\n", argv[0]);
            return 2;
        }
    }

    std::vector<ulpgrad_reference::File64> files(kFunctionCount);
    for (int i = 0; i < kFunctionCount; ++i) {
        const std::string path = data_dir + "/reference64/" + kFunctions[i].name + ".csv";
        std::string error;
        if (!ulpgrad_reference::read64(path, &files[i], &error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
        if (files[i].function != kFunctions[i].name) {
            std::fprintf(stderr, "error: %s names %s, expected %s\n", path.c_str(),
                         files[i].function.c_str(), kFunctions[i].name);
            return 1;
        }
        if (files[i].arity != kFunctions[i].arity || files[i].outputs != kFunctions[i].outputs) {
            std::fprintf(stderr,
                         "error: %s declares arity %d and %d outputs, the table says %d and %d\n",
                         path.c_str(), files[i].arity, files[i].outputs, kFunctions[i].arity,
                         kFunctions[i].outputs);
            return 1;
        }
    }

    std::vector<ulpgrad_measure64::Result> results(kFunctionCount);
    for (int i = 0; i < kFunctionCount; ++i) {
        ulpgrad_measure64::measure(files[i], kFunctions[i].evaluate, &results[i]);
    }

    for (int i = 0; i < kFunctionCount; ++i) {
        print_summary(kFunctions[i].name, kFunctions[i].outputs, files[i], results[i]);
    }

    std::FILE* out = std::fopen(out_path.c_str(), "wb");
    if (out == nullptr) {
        std::fprintf(stderr, "error: cannot write %s\n", out_path.c_str());
        return 1;
    }
    emit_json(out, files, results);
    std::fclose(out);
    std::printf("wrote %s\n", out_path.c_str());

    long long mismatches = 0;
    for (int i = 0; i < kFunctionCount; ++i) {
        for (int o = 0; o < kFunctions[i].outputs; ++o) {
            mismatches += results[i].output[o].nan_mismatches;
        }
    }
    if (mismatches != 0) {
        std::fprintf(stderr, "error: %lld NaN results did not round-trip\n", mismatches);
        return 1;
    }
    return 0;
}
