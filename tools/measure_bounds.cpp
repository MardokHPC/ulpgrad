// Measures the ULP error of the library functions against the committed golden
// reference and writes data/error-bounds.json.
//
// This is the only producer of that file. The declared bounds in
// include/ulpgrad/tables.h and the prose table in docs/error-tables.md are both
// generated from its output, so a number in the docs cannot disagree with a
// number the code can read: either they come from the same measurement, or
// tests/test_table_freshness.cpp fails.
//
// The measurement does not assume one argument and one result. Each entry in
// kFunctions says how many arguments it takes and how many results it writes, the
// golden file must agree, and the JSON carries one record per (function, output),
// because a bound is a claim about one number. `sincos` is therefore two rows with
// the same name and no change here; the entry that measures it is the only new
// line. `arity` and `outputs` are also what lets `atan2` and `hypot` read two
// columns of the same file.
//
// The reading of the golden format lives in tools/reference_csv.h and the ULP
// arithmetic in tools/measurement.h, both shared with the device suites and with
// tests/test_reference_csv.cpp: a second parser of one schema diverges, and the
// one that diverges is always the one nobody runs.
//
// Usage:
//   ulpgrad_measure_bounds [--data-dir data] [--out data/error-bounds.json]
//
// Exit code is 0 only when every reference file was read, its declared arity and
// output count matched the table below, every NaN input came back bit-identical,
// and every NaN *result* matched the pattern the reference generator promised.

#include "measurement.h"
#include "reference_csv.h"

#include "ulpgrad/erf.h"
#include "ulpgrad/exp.h"
#include "ulpgrad/gelu.h"
#include "ulpgrad/hypot.h"
#include "ulpgrad/inverse_trig.h"
#include "ulpgrad/log.h"
#include "ulpgrad/rsqrt.h"
#include "ulpgrad/sigmoid.h"
#include "ulpgrad/silu.h"
#include "ulpgrad/tanh.h"
#include "ulpgrad/trig.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

// The functions under measurement, in the order they appear in the JSON.
//
// One entry per shipped function: the name is the CSV stem and the key in the
// generated table, so adding a function to the library means adding a line here
// and nothing else. Capture-less lambdas convert to the function pointer; the
// `arity` and `outputs` fields are checked against the golden file, never trusted.
constexpr struct {
    const char* name;
    int arity;
    int outputs;
    void (*evaluate)(const float* arguments, float* results);
} kFunctions[] = {
    {"acos", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::acos(in[0]); }},
    {"asin", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::asin(in[0]); }},
    {"atan2", 2, 1, [](const float* in, float* out) { out[0] = ulpgrad::atan2(in[0], in[1]); }},
    {"cos", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::cos(in[0]); }},
    {"erf", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::erf(in[0]); }},
    {"erfc", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::erfc(in[0]); }},
    {"exp", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::exp(in[0]); }},
    {"exp2", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::exp2(in[0]); }},
    {"expm1", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::expm1(in[0]); }},
    {"gelu_tanh", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::gelu_tanh(in[0]); }},
    {"hypot", 2, 1, [](const float* in, float* out) { out[0] = ulpgrad::hypot(in[0], in[1]); }},
    {"log", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::log(in[0]); }},
    {"log1p", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::log1p(in[0]); }},
    {"log2", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::log2(in[0]); }},
    {"rsqrt", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::rsqrt(in[0]); }},
    {"sigmoid", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::sigmoid(in[0]); }},
    {"silu", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::silu(in[0]); }},
    {"sin", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::sin(in[0]); }},
    {"sincos", 1, 2, [](const float* in, float* out) {
         ulpgrad::sincos(in[0], &out[0], &out[1]);
     }},
    {"tanh", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::tanh(in[0]); }},
};

constexpr int kFunctionCount = static_cast<int>(sizeof kFunctions / sizeof kFunctions[0]);

double percentage(long long part, long long whole) {
    if (whole == 0) {
        return 0.0;
    }
    return 100.0 * static_cast<double>(part) / static_cast<double>(whole);
}

// The arguments of the worst point, as one string: "0x3F800000" for one argument,
// "0x3F800000 0xBF800000" for two. The patterns are the only description of a
// point that survives the round trip.
std::string worst_text(const std::uint32_t* inputs, int arity) {
    std::string text;
    char pattern[16];
    for (int a = 0; a < arity; ++a) {
        std::snprintf(pattern, sizeof pattern, "0x%08X", inputs[a]);
        if (a != 0) {
            text += ' ';
        }
        text += pattern;
    }
    return text;
}

// The identity every measurement carries into data/error-bounds*.json. The MSVC
// form is the one the committed canonical measurement already contains, so a
// re-run on the same toolset reproduces it byte for byte.
std::string compiler_description() {
#if defined(_MSC_VER)
    return "MSVC " + std::to_string(_MSC_FULL_VER % 100000);
#elif defined(__clang__)
    return "Clang " + std::to_string(__clang_major__ * 100 + __clang_minor__);
#elif defined(__GNUC__)
    return "GCC " + std::to_string(__GNUC__) + "." + std::to_string(__GNUC_MINOR__) + "." +
           std::to_string(__GNUC_PATCHLEVEL__);
#else
    return "unknown";
#endif
}

#if !defined(_WIN32)
// /proc/cpuinfo, "model name". A measurement without the CPU it ran on cannot be
// reproduced or explained, and PROCESSOR_IDENTIFIER exists only on Windows.
std::string cpu_model_name() {
    std::ifstream stream("/proc/cpuinfo");
    std::string line;
    while (std::getline(stream, line)) {
        const std::size_t at = line.find("model name");
        if (at == std::string::npos) {
            continue;
        }
        const std::size_t colon = line.find(':', at);
        if (colon == std::string::npos) {
            continue;
        }
        std::size_t begin = colon + 1;
        while (begin < line.size() && (line[begin] == ' ' || line[begin] == '\t')) {
            ++begin;
        }
        std::size_t end = line.size();
        while (end > begin && (line[end - 1] == '\r' || line[end - 1] == ' ' ||
                               line[end - 1] == '\t')) {
            --end;
        }
        return line.substr(begin, end - begin);
    }
    return "unknown";
}
#endif

std::string cpu_name() {
#if defined(_WIN32)
    const char* cpu = std::getenv("PROCESSOR_IDENTIFIER");
    return (cpu != nullptr) ? cpu : "unknown";
#else
    return cpu_model_name();
#endif
}

const char* os_name() {
#if defined(_WIN32)
    return "Windows";
#elif defined(__linux__)
    return "Linux";
#elif defined(__APPLE__)
    return "macOS";
#else
    return "unknown";
#endif
}

const char* architecture() {
#if defined(_M_X64) || defined(__x86_64__)
    return "x64";
#elif defined(_M_ARM64) || defined(__aarch64__)
    return "arm64";
#elif defined(__i386__) || defined(_M_IX86)
    return "x86";
#else
    return "unknown";
#endif
}

void emit_json(std::FILE* out, const std::vector<ulpgrad_reference::File>& files,
               const std::vector<ulpgrad_measure::Result>& results) {
    const std::string cpu = cpu_name();
    std::fprintf(out, "{\n");
    std::fprintf(out, "  \"schema\": 2,\n");
    std::fprintf(out, "  \"generated_by\": \"tools/measure_bounds.cpp\",\n");
    std::fprintf(out, "  \"date\": \"%s\",\n", __DATE__);
    std::fprintf(out, "  \"machine\": {\n");
    std::fprintf(out, "    \"os\": \"%s\",\n", os_name());
    std::fprintf(out, "    \"arch\": \"%s\",\n", architecture());
    std::fprintf(out, "    \"cpu\": \"%s\",\n", cpu.c_str());
    std::fprintf(out, "    \"compiler\": \"%s\"\n", compiler_description().c_str());
    std::fprintf(out, "  },\n");
    std::fprintf(out, "  \"functions\": [\n");
    std::size_t emitted = 0;
    std::size_t total = 0;
    for (int f = 0; f < kFunctionCount; ++f) {
        total += static_cast<std::size_t>(kFunctions[f].outputs);
    }
    for (int f = 0; f < kFunctionCount; ++f) {
        const ulpgrad_reference::File& file = files[f];
        const ulpgrad_measure::Result& result = results[f];
        for (int o = 0; o < kFunctions[f].outputs; ++o) {
            const ulpgrad_measure::OutputResult& stats = result.output[o];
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
            std::fprintf(out, "      \"max_ulp\": %u,\n", stats.max_ulp);
            std::fprintf(out, "      \"worst_input\": \"%s\",\n",
                         worst_text(stats.worst_inputs, file.arity).c_str());
            std::fprintf(out, "      \"exactly_rounded_pct\": %.2f,\n",
                         percentage(stats.exact, stats.measured));
            std::fprintf(out, "      \"buckets\": [\n");
            for (int b = 0; b < ulpgrad_measure::kBucketCount; ++b) {
                const ulpgrad_measure::Bucket& bucket = stats.buckets[b];
                std::fprintf(out,
                             "        {\"range\": \"%s\", \"max_ulp\": %u, \"points\": %lld, "
                             "\"exactly_rounded_pct\": %.2f, \"worst_input\": \"%s\"}%s\n",
                             ulpgrad_measure::kBucketRange[b], bucket.max_ulp, bucket.points,
                             percentage(bucket.exact, bucket.points),
                             worst_text(bucket.worst_inputs, file.arity).c_str(),
                             (b + 1 < ulpgrad_measure::kBucketCount) ? "," : "");
            }
            std::fprintf(out, "      ]\n");
            ++emitted;
            std::fprintf(out, "    }%s\n", (emitted < total) ? "," : "");
        }
    }
    std::fprintf(out, "  ]\n");
    std::fprintf(out, "}\n");
}

void print_summary(const char* name, int outputs, const ulpgrad_reference::File& file,
                   const ulpgrad_measure::Result& result) {
    for (int o = 0; o < outputs; ++o) {
        const ulpgrad_measure::OutputResult& stats = result.output[o];
        std::string label = name;
        if (outputs > 1) {
            label += "[" + std::to_string(o) + "]";
        }
        std::printf("%-6s %6lld points (%lld measured, %lld NaN in, %lld NaN out)  max %u ulp  "
                    "exactly rounded %.2f%%  worst %s\n",
                    label.c_str(), result.points, stats.measured, result.nan_arguments,
                    stats.nan_results, stats.max_ulp, percentage(stats.exact, stats.measured),
                    worst_text(stats.worst_inputs, file.arity).c_str());
        for (int b = 0; b < ulpgrad_measure::kBucketCount; ++b) {
            const ulpgrad_measure::Bucket& bucket = stats.buckets[b];
            std::printf("        |x| %-9s %6lld points  max %u ulp  exactly rounded %.2f%%\n",
                        ulpgrad_measure::kBucketRange[b], bucket.points, bucket.max_ulp,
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
    std::string out_path = "data/error-bounds.json";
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

    std::vector<ulpgrad_reference::File> files(kFunctionCount);
    for (int i = 0; i < kFunctionCount; ++i) {
        const std::string path = data_dir + "/reference/" + kFunctions[i].name + ".csv";
        std::string error;
        if (!ulpgrad_reference::read(path, &files[i], &error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
        // The table above and the golden file describe the same function or the
        // measurement is of something else: a second column read as the result of
        // a one-argument function is a bound on nothing.
        if (files[i].function != kFunctions[i].name) {
            std::fprintf(stderr, "error: %s names %s, expected %s\n", path.c_str(),
                         files[i].function.c_str(), kFunctions[i].name);
            return 1;
        }
        if (files[i].arity != kFunctions[i].arity || files[i].outputs != kFunctions[i].outputs) {
            std::fprintf(stderr, "error: %s declares arity %d and %d outputs, the table says %d and %d\n",
                         path.c_str(), files[i].arity, files[i].outputs, kFunctions[i].arity,
                         kFunctions[i].outputs);
            return 1;
        }
    }

    std::vector<ulpgrad_measure::Result> results(kFunctionCount);
    for (int i = 0; i < kFunctionCount; ++i) {
        ulpgrad_measure::measure(files[i], kFunctions[i].evaluate, &results[i]);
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
