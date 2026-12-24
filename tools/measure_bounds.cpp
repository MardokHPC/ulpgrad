// Measures the ULP error of the library functions against the committed golden
// reference and writes data/error-bounds.json.
//
// This is the only producer of that file. The declared bounds in
// include/ulpgrad/tables.h and the prose table in docs/error-tables.md are both
// generated from its output, so a number in the docs cannot disagree with a
// number the code can read: either they come from the same measurement, or
// tests/test_table_freshness.cpp fails.
//
// The measurement does not assume one argument, one result or binary32: each entry
// in kFunctions says how many arguments it takes, how many results it writes, the
// evaluator for each output family and the types it declares, the golden file must
// agree, and the JSON carries one record per (function, output), because a bound is
// a claim about one number. `sincos` is therefore two rows with the same name and
// no change here; the entry that measures it is the only new line. `arity` and
// `outputs` are also what lets `atan2` and `hypot` read two columns of the same
// file; schema 3 records carry `output_type`, with `mismatches` instead of ULP
// statistics for `bool`/`int64` outputs.
//
// The reading of the golden format lives in tools/reference_csv.h and the ULP
// arithmetic in tools/measurement.h, both shared with the device suites and with
// tests/test_reference_csv.cpp: a second parser of one schema diverges, and the
// one that diverges is always the one nobody runs.
//
// Usage:
//   ulpgrad_measure_bounds [--data-dir data] [--out data/error-bounds.json]
//
// Exit code is 0 only when every reference file was read, its declared arity,
// output count and output types matched the table below, every NaN input and
// NaN *result* matched bit for bit, and every exact bool/int64 result matched
// the reference raw.

#include "measurement.h"
#include "measurement_env.h"
#include "reference_csv.h"

#include "ulpgrad/complex.h"
#include "ulpgrad/erf.h"
#include "ulpgrad/exp.h"
#include "ulpgrad/fma.h"
#include "ulpgrad/gelu.h"
#include "ulpgrad/hyperbolic.h"
#include "ulpgrad/hypot.h"
#include "ulpgrad/inverse_hyperbolic.h"
#include "ulpgrad/inverse_trig.h"
#include "ulpgrad/log.h"
#include "ulpgrad/minmax.h"
#include "ulpgrad/pow.h"
#include "ulpgrad/predicates.h"
#include "ulpgrad/remainder.h"
#include "ulpgrad/roots.h"
#include "ulpgrad/rounding.h"
#include "ulpgrad/rsqrt.h"
#include "ulpgrad/sigmoid.h"
#include "ulpgrad/sign.h"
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
// `evaluate_exact` and `output_types` stay null for a function whose every output
// is binary32: a null `output_types` declares binary32 for every result, and a
// comma list matches one token per result in the file.
constexpr struct {
    const char* name;
    int arity;
    int outputs;
    void (*evaluate)(const float* arguments, float* results);
    void (*evaluate_exact)(const float* arguments, std::uint64_t* results) = nullptr;
    const char* output_types = nullptr;
    const char* components = nullptr;
} kFunctions[] = {
    {"acos", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::acos(in[0]); }},
    {"acosh", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::acosh(in[0]); }},
    {"asin", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::asin(in[0]); }},
    {"asinh", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::asinh(in[0]); }},
    {"atan", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::atan(in[0]); }},
    {"atan2", 2, 1, [](const float* in, float* out) { out[0] = ulpgrad::atan2(in[0], in[1]); }},
    {"atanh", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::atanh(in[0]); }},
    {"cbrt", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::cbrt(in[0]); }},
    {"cos", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::cos(in[0]); }},
    {"cosh", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::cosh(in[0]); }},
    {"erf", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::erf(in[0]); }},
    {"erfc", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::erfc(in[0]); }},
    {"exp", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::exp(in[0]); }},
    {"exp2", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::exp2(in[0]); }},
    {"expm1", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::expm1(in[0]); }},
    {"fma", 3, 1, [](const float* in, float* out) { out[0] = ulpgrad::fma(in[0], in[1], in[2]); }},
    {"fmod", 2, 1, [](const float* in, float* out) { out[0] = ulpgrad::fmod(in[0], in[1]); }},
    {"gelu_tanh", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::gelu_tanh(in[0]); }},
    {"hypot", 2, 1, [](const float* in, float* out) { out[0] = ulpgrad::hypot(in[0], in[1]); }},
    {"log", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::log(in[0]); }},
    {"log10", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::log10(in[0]); }},
    {"log1p", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::log1p(in[0]); }},
    {"log2", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::log2(in[0]); }},
    {"pow", 2, 1, [](const float* in, float* out) { out[0] = ulpgrad::pow(in[0], in[1]); }},
    {"remainder", 2, 1, [](const float* in, float* out) { out[0] = ulpgrad::remainder(in[0], in[1]); }},
    {"rsqrt", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::rsqrt(in[0]); }},
    {"sigmoid", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::sigmoid(in[0]); }},
    {"silu", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::silu(in[0]); }},
    {"sin", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::sin(in[0]); }},
    {"sincos", 1, 2, [](const float* in, float* out) {
         ulpgrad::sincos(in[0], &out[0], &out[1]);
     }},
    {"sinh", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::sinh(in[0]); }},
    {"sqrt", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::sqrt(in[0]); }},
    {"tan", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::tan(in[0]); }},
    {"tanh", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::tanh(in[0]); }},
    {"abs", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::abs(in[0]); }},
    {"copysign", 2, 1, [](const float* in, float* out) { out[0] = ulpgrad::copysign(in[0], in[1]); }},
    {"isnan", 1, 1, nullptr,
     [](const float* in, std::uint64_t* out) { out[0] = ulpgrad::isnan(in[0]) ? 1u : 0u; },
     "bool"},
    {"isinf", 1, 1, nullptr,
     [](const float* in, std::uint64_t* out) { out[0] = ulpgrad::isinf(in[0]) ? 1u : 0u; },
     "bool"},
    {"isfinite", 1, 1, nullptr,
     [](const float* in, std::uint64_t* out) { out[0] = ulpgrad::isfinite(in[0]) ? 1u : 0u; },
     "bool"},
    {"ceil", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::ceil(in[0]); }},
    {"floor", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::floor(in[0]); }},
    {"trunc", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::trunc(in[0]); }},
    {"round", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::round(in[0]); }},
    {"lround", 1, 1, nullptr,
     [](const float* in, std::uint64_t* out) {
         out[0] = static_cast<std::uint64_t>(static_cast<std::int64_t>(ulpgrad::lround(in[0])));
     },
     "int64"},
    {"llround", 1, 1, nullptr,
     [](const float* in, std::uint64_t* out) {
         out[0] = static_cast<std::uint64_t>(static_cast<std::int64_t>(ulpgrad::llround(in[0])));
     },
     "int64"},
    {"min", 2, 1, [](const float* in, float* out) { out[0] = ulpgrad::min(in[0], in[1]); }},
    {"max", 2, 1, [](const float* in, float* out) { out[0] = ulpgrad::max(in[0], in[1]); }},
    {"complex_abs", 2, 1, [](const float* in, float* out) {
         out[0] = ulpgrad::abs(ulpgrad::complex{in[0], in[1]});
     }},
    {"complex_arg", 2, 1, [](const float* in, float* out) {
         out[0] = ulpgrad::arg(ulpgrad::complex{in[0], in[1]});
     }},
    {"complex_conj", 2, 2, [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::conj(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     }, nullptr, nullptr, "re,im"},
    {"complex_norm", 2, 1, [](const float* in, float* out) {
         out[0] = ulpgrad::norm(ulpgrad::complex{in[0], in[1]});
     }},
    {"complex_proj", 2, 2, [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::proj(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     }, nullptr, nullptr, "re,im"},
    {"complex_polar", 2, 2, [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::polar(in[0], in[1]);
         out[0] = z.re;
         out[1] = z.im;
     }, nullptr, nullptr, "re,im"},
    {"complex_add", 4, 2, [](const float* in, float* out) {
         const ulpgrad::complex z =
             ulpgrad::complex{in[0], in[1]} + ulpgrad::complex{in[2], in[3]};
         out[0] = z.re;
         out[1] = z.im;
     }, nullptr, nullptr, "re,im"},
    {"complex_sub", 4, 2, [](const float* in, float* out) {
         const ulpgrad::complex z =
             ulpgrad::complex{in[0], in[1]} - ulpgrad::complex{in[2], in[3]};
         out[0] = z.re;
         out[1] = z.im;
     }, nullptr, nullptr, "re,im"},
    {"complex_neg", 2, 2, [](const float* in, float* out) {
         const ulpgrad::complex z = -ulpgrad::complex{in[0], in[1]};
         out[0] = z.re;
         out[1] = z.im;
     }, nullptr, nullptr, "re,im"},
    {"complex_mul", 4, 2, [](const float* in, float* out) {
         const ulpgrad::complex z =
             ulpgrad::complex{in[0], in[1]} * ulpgrad::complex{in[2], in[3]};
         out[0] = z.re;
         out[1] = z.im;
     }, nullptr, nullptr, "re,im"},
    {"complex_div", 4, 2, [](const float* in, float* out) {
         const ulpgrad::complex z =
             ulpgrad::complex{in[0], in[1]} / ulpgrad::complex{in[2], in[3]};
         out[0] = z.re;
         out[1] = z.im;
     }, nullptr, nullptr, "re,im"},
    {"complex_eq", 4, 1, nullptr,
     [](const float* in, std::uint64_t* out) {
         out[0] = (ulpgrad::complex{in[0], in[1]} == ulpgrad::complex{in[2], in[3]}) ? 1u : 0u;
     },
     "bool"},
    {"complex_ne", 4, 1, nullptr,
     [](const float* in, std::uint64_t* out) {
         out[0] = (ulpgrad::complex{in[0], in[1]} != ulpgrad::complex{in[2], in[3]}) ? 1u : 0u;
     },
     "bool"},
    {"complex_exp", 2, 2, [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::exp(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     }, nullptr, nullptr, "re,im"},
    {"complex_log", 2, 2, [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::log(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     }, nullptr, nullptr, "re,im"},
    {"complex_log2", 2, 2, [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::log2(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     }, nullptr, nullptr, "re,im"},
    {"complex_log10", 2, 2, [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::log10(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     }, nullptr, nullptr, "re,im"},
    {"complex_sqrt", 2, 2, [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::sqrt(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     }, nullptr, nullptr, "re,im"},
    {"complex_rsqrt", 2, 2, [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::rsqrt(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     }, nullptr, nullptr, "re,im"},
    {"complex_pow", 4, 2, [](const float* in, float* out) {
         const ulpgrad::complex z =
             ulpgrad::pow(ulpgrad::complex{in[0], in[1]}, ulpgrad::complex{in[2], in[3]});
         out[0] = z.re;
         out[1] = z.im;
     }, nullptr, nullptr, "re,im"},
    {"complex_sin", 2, 2, [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::sin(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     }, nullptr, nullptr, "re,im"},
    {"complex_cos", 2, 2, [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::cos(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     }, nullptr, nullptr, "re,im"},
    {"complex_sincos", 2, 4, [](const float* in, float* out) {
         ulpgrad::complex sine{0.0f, 0.0f};
         ulpgrad::complex cosine{0.0f, 0.0f};
         ulpgrad::sincos(ulpgrad::complex{in[0], in[1]}, &sine, &cosine);
         out[0] = sine.re;
         out[1] = sine.im;
         out[2] = cosine.re;
         out[3] = cosine.im;
     }, nullptr, nullptr, "sin_re,sin_im,cos_re,cos_im"},
    {"complex_tan", 2, 2, [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::tan(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     }, nullptr, nullptr, "re,im"},
    {"complex_asin", 2, 2, [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::asin(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     }, nullptr, nullptr, "re,im"},
    {"complex_acos", 2, 2, [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::acos(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     }, nullptr, nullptr, "re,im"},
    {"complex_atan", 2, 2, [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::atan(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     }, nullptr, nullptr, "re,im"},
    {"complex_sinh", 2, 2, [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::sinh(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     }, nullptr, nullptr, "re,im"},
    {"complex_cosh", 2, 2, [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::cosh(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     }, nullptr, nullptr, "re,im"},
    {"complex_tanh", 2, 2, [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::tanh(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     }, nullptr, nullptr, "re,im"},
    {"complex_asinh", 2, 2, [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::asinh(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     }, nullptr, nullptr, "re,im"},
    {"complex_acosh", 2, 2, [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::acosh(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     }, nullptr, nullptr, "re,im"},
    {"complex_atanh", 2, 2, [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::atanh(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     }, nullptr, nullptr, "re,im"},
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

// The name of one component of a `components` list ("re,im"), empty when absent.
std::string component_name(const char* components, int output) {
    if (components == nullptr) {
        return std::string();
    }
    const char* begin = components;
    for (int i = 0; i < output; ++i) {
        const char* comma = std::strchr(begin, ',');
        if (comma == nullptr) {
            return std::string();
        }
        begin = comma + 1;
    }
    const char* comma = std::strchr(begin, ',');
    return comma == nullptr ? std::string(begin) : std::string(begin, comma);
}

const char* output_type_name(ulpgrad_reference::OutputType type) {
    switch (type) {
        case ulpgrad_reference::OutputType::kBinary32:
            return "binary32";
        case ulpgrad_reference::OutputType::kBool:
            return "bool";
        case ulpgrad_reference::OutputType::kInt64:
            return "int64";
        case ulpgrad_reference::OutputType::kBinary64:
            return "binary64";
    }
    return "binary32";
}

// The output types the table declares for one function: a null list means every
// output is binary32, a comma list carries one token per output.
bool matches_output_types(const char* declared, const ulpgrad_reference::File& file,
                          std::string* error) {
    std::vector<ulpgrad_reference::OutputType> types;
    if (declared == nullptr) {
        types.assign(static_cast<std::size_t>(file.outputs),
                     ulpgrad_reference::OutputType::kBinary32);
    } else {
        const std::string text = declared;
        std::size_t from = 0;
        while (true) {
            const std::size_t comma = text.find(',', from);
            const std::string token =
                text.substr(from, comma == std::string::npos ? std::string::npos : comma - from);
            if (token == "binary32") {
                types.push_back(ulpgrad_reference::OutputType::kBinary32);
            } else if (token == "bool") {
                types.push_back(ulpgrad_reference::OutputType::kBool);
            } else if (token == "int64") {
                types.push_back(ulpgrad_reference::OutputType::kInt64);
            } else {
                *error = "table output_types has unknown token '" + token + "'";
                return false;
            }
            if (comma == std::string::npos) {
                break;
            }
            from = comma + 1;
        }
    }
    if (static_cast<int>(types.size()) != file.outputs) {
        *error = "table output_types declares " + std::to_string(types.size()) +
                 " result(s), the file declares " + std::to_string(file.outputs);
        return false;
    }
    for (int o = 0; o < file.outputs; ++o) {
        if (file.output_type(o) != types[static_cast<std::size_t>(o)]) {
            *error = "output " + std::to_string(o) + " is " + output_type_name(file.output_type(o)) +
                     " in the file, the table says " +
                     output_type_name(types[static_cast<std::size_t>(o)]);
            return false;
        }
    }
    return true;
}

// The identity of the machine, from tools/measurement_env.h: the same block is
// written into the fp64 measurement, and two copies of it would drift.
using ulpgrad_report::architecture;
using ulpgrad_report::compiler_description;
using ulpgrad_report::cpu_name;
using ulpgrad_report::os_name;

void emit_json(std::FILE* out, const std::vector<ulpgrad_reference::File>& files,
               const std::vector<ulpgrad_measure::Result>& results) {
    const std::string cpu = cpu_name();
    std::fprintf(out, "{\n");
    std::fprintf(out, "  \"schema\": 3,\n");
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
            const ulpgrad_reference::OutputType type = file.output_type(o);
            std::fprintf(out, "    {\n");
            std::fprintf(out, "      \"name\": \"%s\",\n", kFunctions[f].name);
            std::fprintf(out, "      \"output\": %d,\n", o);
            const std::string component =
                file.outputs > 1 ? component_name(kFunctions[f].components, o) : std::string();
            if (!component.empty()) {
                std::fprintf(out, "      \"component\": \"%s\",\n", component.c_str());
            }
            std::fprintf(out, "      \"output_type\": \"%s\",\n", output_type_name(type));
            std::fprintf(out, "      \"arity\": %d,\n", file.arity);
            std::fprintf(out, "      \"outputs\": %d,\n", file.outputs);
            std::fprintf(out, "      \"reference\": \"%s\",\n", file.reference.c_str());
            std::fprintf(out, "      \"seed\": \"%s\",\n", file.seed.c_str());
            std::fprintf(out, "      \"points\": %lld,\n", result.points);
            if (type == ulpgrad_reference::OutputType::kBinary32) {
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
            } else {
                std::fprintf(out, "      \"mismatches\": %lld,\n", stats.mismatches);
                std::fprintf(out, "      \"worst_input\": \"%s\",\n",
                             worst_text(stats.worst_inputs, file.arity).c_str());
                std::fprintf(out, "      \"buckets\": [\n");
                for (int b = 0; b < ulpgrad_measure::kBucketCount; ++b) {
                    const ulpgrad_measure::Bucket& bucket = stats.buckets[b];
                    std::fprintf(out,
                                 "        {\"range\": \"%s\", \"points\": %lld, "
                                 "\"mismatches\": %lld}%s\n",
                                 ulpgrad_measure::kBucketRange[b], bucket.points,
                                 bucket.mismatches,
                                 (b + 1 < ulpgrad_measure::kBucketCount) ? "," : "");
                }
                std::fprintf(out, "      ]\n");
            }
            std::fprintf(out, "    }%s\n", (emitted + 1 < total) ? "," : "");
            ++emitted;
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
        if (file.output_type(o) != ulpgrad_reference::OutputType::kBinary32) {
            std::printf("%-6s %6lld points  %lld mismatches (%s)  worst %s\n", label.c_str(),
                        result.points, stats.mismatches, output_type_name(file.output_type(o)),
                        worst_text(stats.worst_inputs, file.arity).c_str());
            for (int b = 0; b < ulpgrad_measure::kBucketCount; ++b) {
                const ulpgrad_measure::Bucket& bucket = stats.buckets[b];
                std::printf("        |x| %-9s %6lld points  %lld mismatches\n",
                            ulpgrad_measure::kBucketRange[b], bucket.points, bucket.mismatches);
            }
            continue;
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
        if (!matches_output_types(kFunctions[i].output_types, files[i], &error)) {
            std::fprintf(stderr, "error: %s: %s\n", path.c_str(), error.c_str());
            return 1;
        }
    }

    std::vector<ulpgrad_measure::Result> results(kFunctionCount);
    for (int i = 0; i < kFunctionCount; ++i) {
        if (!ulpgrad_measure::measure(files[i], kFunctions[i].evaluate,
                                      kFunctions[i].evaluate_exact, &results[i])) {
            std::fprintf(stderr, "error: %s has no evaluator for its declared output types\n",
                         kFunctions[i].name);
            return 1;
        }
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
            if (files[i].output_type(o) == ulpgrad_reference::OutputType::kBinary32) {
                mismatches += results[i].output[o].nan_mismatches;
            } else {
                mismatches += results[i].output[o].mismatches;
            }
        }
    }
    if (mismatches != 0) {
        std::fprintf(stderr, "error: %lld results did not match the reference\n", mismatches);
        return 1;
    }
    return 0;
}
