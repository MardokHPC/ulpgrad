#include <ulpgrad/tables.h>

#include <gtest/gtest.h>

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "error_bounds_json.h"

// The declared bounds live in two files that are generated from one measurement:
// data/error-bounds.json (written by tools/measure_bounds.cpp from a real run)
// and include/ulpgrad/tables.h (written by tools/gen_table.py from that JSON).
// This suite reads both and compares them, so editing either by hand fails here
// instead of silently moving the number the docs promise.
//
// The markdown table is generated from the same JSON in the same run and is not
// checked in C++: the header is what the code and the tests read, and a
// divergence between the header and the JSON necessarily means the markdown was
// generated from something else.
//
// The scanner and the fold live in tests/error_bounds_json.h, shared with the
// fp64 suite: two copies of the reader would mean the smaller table is checked by
// the copy nobody exercises on the big one.

namespace {

using ulpgrad_json::ParsedBound;
using ulpgrad_json::ParsedFunction;

using ulpgrad_json::find;
using ulpgrad_json::integer_after;

void expect_matches(const ParsedFunction& parsed, const ulpgrad::ErrorBound* bounds, int count,
                    int declared_max_ulp) {
    EXPECT_EQ(parsed.max_ulp, declared_max_ulp)
        << parsed.name << ": the declared bound and data/error-bounds.json disagree";
    ASSERT_EQ(static_cast<int>(parsed.buckets.size()), count)
        << parsed.name << ": bucket count differs from data/error-bounds.json";
    for (int i = 0; i < count; ++i) {
        EXPECT_EQ(parsed.buckets[i].range, bounds[i].range)
            << parsed.name << " bucket " << i << ": range differs";
        EXPECT_EQ(parsed.buckets[i].max_ulp, bounds[i].max_ulp)
            << parsed.name << " bucket " << bounds[i].range << ": max_ulp differs";
        EXPECT_EQ(parsed.buckets[i].points, bounds[i].points)
            << parsed.name << " bucket " << bounds[i].range << ": point count differs";
    }
}

void expect_exact_matches(const ParsedFunction& parsed, const ulpgrad::ExactBound* bounds,
                          int count, int declared_max_mismatches) {
    EXPECT_EQ(parsed.mismatches, declared_max_mismatches)
        << parsed.name << ": the declared exact bound and data/error-bounds.json disagree";
    ASSERT_EQ(static_cast<int>(parsed.buckets.size()), count)
        << parsed.name << ": bucket count differs from data/error-bounds.json";
    for (int i = 0; i < count; ++i) {
        EXPECT_EQ(parsed.buckets[i].range, bounds[i].range)
            << parsed.name << " bucket " << i << ": range differs";
        EXPECT_EQ(parsed.buckets[i].mismatches, bounds[i].max_mismatches)
            << parsed.name << " bucket " << bounds[i].range << ": mismatches differ";
        EXPECT_EQ(parsed.buckets[i].points, bounds[i].points)
            << parsed.name << " bucket " << bounds[i].range << ": point count differs";
    }
}

// ----------------------------------------------------------------------------- //
// The declared bound is the maximum over the compilers measured
// ----------------------------------------------------------------------------- //

// One file per measured compiler, canonical first. tools/gen_table.py folds them
// the same way and writes the result into tables.h, so a hand-edited bound fails
// here instead of shipping.
constexpr const char* kMeasurements[] = {"error-bounds.json", "error-bounds-gcc.json"};
constexpr int kMeasurementCount = static_cast<int>(sizeof kMeasurements / sizeof kMeasurements[0]);

std::vector<ParsedFunction> load_merged(std::string* error) {
    return ulpgrad_json::load_merged(ULPGRAD_TEST_DATA_DIR, kMeasurements, kMeasurementCount,
                                     error);
}

// ----------------------------------------------------------------------------- //
// Benchmarks
// ----------------------------------------------------------------------------- //

// The README benchmark table is generated from data/benchmarks.json, so the
// numbers a reader sees are the committed measurement and not a hand copy of
// the report. This reads both and compares them row by row.

double number_after(const std::string& line, const char* key) {
    const std::size_t at = line.find(key);
    if (at == std::string::npos) {
        return -1.0;
    }
    const char* digits = line.c_str() + at + std::strlen(key);
    char* end = nullptr;
    const double value = std::strtod(digits, &end);
    return end == digits ? -1.0 : value;
}

std::string trim(const std::string& text) {
    const std::size_t first = text.find_first_not_of(" \t");
    if (first == std::string::npos) {
        return std::string();
    }
    const std::size_t last = text.find_last_not_of(" \t");
    return text.substr(first, last - first + 1);
}

struct BenchRow {
    double ulpgrad = 0.0;
    double libdevice = 0.0;
    double expf = 0.0;
};

std::vector<BenchRow> read_benchmarks(std::string* error) {
    const std::string path = std::string(ULPGRAD_TEST_DATA_DIR) + "/benchmarks.json";
    std::vector<BenchRow> rows;
    std::ifstream stream(path);
    if (!stream) {
        *error = "cannot open " + path;
        return rows;
    }
    std::string line;
    while (std::getline(stream, line)) {
        if (line.find("\"shape\"") == std::string::npos) {
            continue;
        }
        BenchRow row;
        row.ulpgrad = number_after(line, "\"ulpgrad\": ");
        row.libdevice = number_after(line, "\"libdevice\": ");
        row.expf = number_after(line, "\"expf\": ");
        if (row.ulpgrad < 0.0 || row.libdevice < 0.0 || row.expf < 0.0) {
            *error = "malformed row in " + path + ": '" + line + "'";
            return std::vector<BenchRow>();
        }
        rows.push_back(row);
    }
    return rows;
}

std::vector<BenchRow> read_readme_benchmarks(std::string* error) {
    const std::string path = std::string(ULPGRAD_SOURCE_DIR) + "/README.md";
    std::ifstream stream(path);
    if (!stream) {
        *error = "cannot open " + path;
        return std::vector<BenchRow>();
    }
    std::vector<BenchRow> rows;
    std::string line;
    bool inside = false;
    bool seen_header = false;
    while (std::getline(stream, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.find("<!-- BEGIN benchmarks") != std::string::npos) {
            inside = true;
            seen_header = false;
            continue;
        }
        if (line.find("<!-- END benchmarks") != std::string::npos) {
            inside = false;
            continue;
        }
        if (!inside || line.empty() || line[0] != '|') {
            continue;
        }
        if (!seen_header) {
            seen_header = true;  // "| Kernel shape | ulpgrad | ... |"
            continue;
        }
        if (line.find("---") != std::string::npos) {
            continue;  // "|---|---|---|---|"
        }

        std::vector<std::string> cells;
        std::size_t from = 0;
        while (from <= line.size()) {
            const std::size_t bar = line.find('|', from);
            const std::size_t stop = (bar == std::string::npos) ? line.size() : bar;
            cells.push_back(trim(line.substr(from, stop - from)));
            if (bar == std::string::npos) {
                break;
            }
            from = bar + 1;
        }
        if (cells.size() < 5) {
            *error = "benchmark row has too few cells: '" + line + "'";
            return std::vector<BenchRow>();
        }
        BenchRow row;
        row.ulpgrad = std::strtod(cells[2].c_str(), nullptr);
        row.libdevice = std::strtod(cells[3].c_str(), nullptr);
        row.expf = std::strtod(cells[4].c_str(), nullptr);
        rows.push_back(row);
    }
    if (rows.empty()) {
        *error = "no benchmark rows between the README markers";
    }
    return rows;
}

}  // namespace

// ----------------------------------------------------------------------------- //
// TableFreshness
// ----------------------------------------------------------------------------- //

TEST(TableFreshness, MeasuredJsonNamesEveryShippedFunction) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const char* expected[] = {"abs", "acos", "acosh", "asin", "asinh", "atan", "atan2", "atanh",
                              "cbrt", "ceil", "copysign", "cos", "cosh", "erf", "erfc", "exp",
                              "exp2", "expm1", "floor", "fma", "fmod", "gelu_tanh", "hypot",
                              "isfinite", "isinf", "isnan", "llround", "log", "log10", "log1p",
                              "log2", "lround", "max", "min", "pow", "remainder", "round",
                              "rsqrt", "sigmoid", "silu", "sin", "sincos", "sinh", "sqrt", "tan",
                              "tanh", "trunc", "complex_abs", "complex_arg", "complex_conj",
                              "complex_norm", "complex_proj", "complex_polar", "complex_add",
                              "complex_sub", "complex_neg", "complex_mul", "complex_div",
                              "complex_eq", "complex_ne", "complex_exp", "complex_log",
                              "complex_log2", "complex_log10", "complex_sqrt", "complex_rsqrt",
                              "complex_pow", "complex_sin", "complex_cos", "complex_sincos",
                              "complex_tan", "complex_asin", "complex_acos", "complex_atan",
                              "complex_sinh", "complex_cosh", "complex_tanh", "complex_asinh",
                              "complex_acosh", "complex_atanh"};
    for (const char* name : expected) {
        const ParsedFunction* function = find(functions, name);
        ASSERT_NE(function, nullptr) << "data/error-bounds.json has no " << name << " entry";
        const bool predicate = std::strcmp(name, "isfinite") == 0 ||
                               std::strcmp(name, "isinf") == 0 ||
                               std::strcmp(name, "isnan") == 0 ||
                               std::strcmp(name, "complex_eq") == 0 ||
                               std::strcmp(name, "complex_ne") == 0;
        const bool integer = std::strcmp(name, "lround") == 0 ||
                             std::strcmp(name, "llround") == 0;
        const char* type = predicate ? "bool" : (integer ? "int64" : "binary32");
        EXPECT_EQ(function->output_type, type) << name << " declares the wrong output type";
        EXPECT_GT(function->buckets.size(), 0u) << name << " has no buckets";
    }
}

TEST(TableFreshness, ExactMeasurementFixtureReadsTypedRecords) {
    std::string error;
    const std::vector<ParsedFunction> functions =
        ulpgrad_json::read_json(std::string(ULPGRAD_SOURCE_DIR) +
                                    "/tests/data/exact-bounds.json",
                                &error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* predicate = find(functions, "predicate");
    const ParsedFunction* rounded = find(functions, "rounded");
    ASSERT_NE(predicate, nullptr);
    ASSERT_NE(rounded, nullptr);
    EXPECT_EQ(predicate->output_type, "bool");
    EXPECT_EQ(rounded->output_type, "int64");
    EXPECT_EQ(predicate->points, 10);
    EXPECT_EQ(predicate->mismatches, 1);
    EXPECT_EQ(predicate->buckets[0].mismatches, 1);
    EXPECT_EQ(rounded->points, 20);
    EXPECT_EQ(rounded->mismatches, 3);
    ASSERT_EQ(rounded->buckets.size(), 2u);
    EXPECT_EQ(rounded->buckets[0].range, "[0, 1)");
    EXPECT_EQ(rounded->buckets[0].points, 10);
    EXPECT_EQ(rounded->buckets[0].mismatches, 1);
    EXPECT_EQ(rounded->buckets[1].range, "[1, 2)");
    EXPECT_EQ(rounded->buckets[1].points, 10);
    EXPECT_EQ(rounded->buckets[1].mismatches, 2);

    std::string bad_error;
    const std::vector<ParsedFunction> bad =
        ulpgrad_json::read_json(std::string(ULPGRAD_SOURCE_DIR) +
                                    "/tests/data/exact-bounds-wrong-bucket.json",
                                &bad_error);
    EXPECT_NE(bad_error.find("mismatches"), std::string::npos) << bad_error;
}

TEST(TableFreshness, ExactMeasurementMergeKeepsTheWorstMismatches) {
    std::string error;
    std::vector<ParsedFunction> base =
        ulpgrad_json::read_json(std::string(ULPGRAD_SOURCE_DIR) + "/tests/data/exact-bounds.json",
                                &error);
    ASSERT_TRUE(error.empty()) << error;
    std::vector<ParsedFunction> other = base;
    ParsedFunction* rounded = nullptr;
    for (ParsedFunction& function : other) {
        if (function.name == "rounded") {
            rounded = &function;
        }
    }
    ASSERT_NE(rounded, nullptr);
    rounded->mismatches = 5;
    rounded->buckets[0].mismatches = 0;
    rounded->buckets[1].mismatches = 4;
    ASSERT_TRUE(ulpgrad_json::merge_into(&base, other, "other.json", &error)) << error;
    const ParsedFunction* merged = find(base, "rounded");
    ASSERT_NE(merged, nullptr);
    EXPECT_EQ(merged->mismatches, 5);
    EXPECT_EQ(merged->buckets[0].mismatches, 1);
    EXPECT_EQ(merged->buckets[1].mismatches, 4);

    // The reverse direction: a worse canonical record is not lowered by the other one.
    std::vector<ParsedFunction> canonical =
        ulpgrad_json::read_json(std::string(ULPGRAD_SOURCE_DIR) + "/tests/data/exact-bounds.json",
                                &error);
    ASSERT_TRUE(error.empty()) << error;
    std::vector<ParsedFunction> lower = canonical;
    ParsedFunction* lower_rounded = nullptr;
    for (ParsedFunction& function : lower) {
        if (function.name == "rounded") {
            lower_rounded = &function;
        }
    }
    ASSERT_NE(lower_rounded, nullptr);
    lower_rounded->mismatches = 1;
    lower_rounded->buckets[0].mismatches = 0;
    lower_rounded->buckets[1].mismatches = 0;
    ASSERT_TRUE(ulpgrad_json::merge_into(&canonical, lower, "lower.json", &error)) << error;
    const ParsedFunction* kept = find(canonical, "rounded");
    ASSERT_NE(kept, nullptr);
    EXPECT_EQ(kept->mismatches, 3);
    EXPECT_EQ(kept->buckets[0].mismatches, 1);
    EXPECT_EQ(kept->buckets[1].mismatches, 2);
}

TEST(TableFreshness, ExactMeasurementMergeRefusesAMismatchedOutputType) {
    std::string error;
    std::vector<ParsedFunction> base =
        ulpgrad_json::read_json(std::string(ULPGRAD_SOURCE_DIR) + "/tests/data/exact-bounds.json",
                                &error);
    ASSERT_TRUE(error.empty()) << error;
    std::vector<ParsedFunction> other = base;
    other[0].output_type = "int64";
    EXPECT_FALSE(ulpgrad_json::merge_into(&base, other, "other.json", &error));
    EXPECT_NE(error.find("output_type"), std::string::npos) << error;
}

TEST(TableFreshness, MeasurementFilesDeclareSchemaThree) {
    // The declared table is generated from these files; a schema-2 file read by a
    // schema-3 generator would silently lose the output type and fold an exact
    // result into the ULP layout.
    const std::string directory = ULPGRAD_TEST_DATA_DIR;
    for (const char* name : kMeasurements) {
        const std::string path = directory + "/" + name;
        std::ifstream stream(path);
        ASSERT_TRUE(stream.good()) << "cannot open " << path;
        std::string line;
        bool found = false;
        while (std::getline(stream, line)) {
            if (line.find("\"schema\": ") == std::string::npos) {
                continue;
            }
            EXPECT_EQ(integer_after(line, "\"schema\": "), 3) << path;
            found = true;
            break;
        }
        EXPECT_TRUE(found) << path << " has no schema line";
    }
}

TEST(TableFreshness, EveryRecordNamesOneOutputOfOneFunction) {
    // One record per (function, output): a duplicate would make the declared
    // maximum cover the same result twice and lose the other one.
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    for (std::size_t i = 0; i < functions.size(); ++i) {
        EXPECT_GE(functions[i].output, 0) << functions[i].name << ": no output index";
        for (std::size_t j = 0; j < i; ++j) {
            const bool duplicate = functions[j].name == functions[i].name &&
                                   functions[j].output == functions[i].output;
            EXPECT_FALSE(duplicate) << functions[i].name << " output " << functions[i].output
                                    << " appears twice in data/error-bounds.json";
        }
    }
}

TEST(TableFreshness, EveryCompilerMeasurementCoversTheSameSample) {
    // The declared bound is a maximum over the files in kMeasurements, so a
    // missing or short file would quietly turn it back into a one-compiler
    // number: every test below would still pass, on the measurement that is left.
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    EXPECT_EQ(functions.size(), 111u) << "a compiler measurement is missing or has fewer "
                                          "functions than the canonical one";
    for (const ParsedFunction& function : functions) {
        EXPECT_EQ(function.buckets.size(), 8u) << function.name;
        const bool exact = function.output_type == "bool" || function.output_type == "int64";
        // asin, acos, acosh and atanh have a bounded domain: the buckets with no
        // real result there are empty, and the table says so with 0 points.
        const bool bounded_domain = function.name == "acos" || function.name == "asin" ||
                                    function.name == "acosh" || function.name == "atanh";
        for (const ParsedBound& bucket : function.buckets) {
            if (!bounded_domain) {
                EXPECT_GT(bucket.points, 0) << function.name << " " << bucket.range;
            }
            if (exact) {
                EXPECT_LE(bucket.mismatches, function.mismatches)
                    << function.name << " " << bucket.range
                    << ": a bucket declares more than the function it belongs to";
            } else {
                EXPECT_LE(bucket.max_ulp, function.max_ulp)
                    << function.name << " " << bucket.range
                    << ": a bucket declares more than the function it belongs to";
            }
        }
    }
}

TEST(TableFreshness, ErfBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "erf");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no erf entry";

    SCOPED_TRACE("erf");
    expect_matches(*function, ulpgrad::erf_error_bounds, ulpgrad::erf_error_bounds_count,
                   ulpgrad::erf_max_ulp);
}

TEST(TableFreshness, ErfcBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "erfc");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no erfc entry";

    SCOPED_TRACE("erfc");
    expect_matches(*function, ulpgrad::erfc_error_bounds, ulpgrad::erfc_error_bounds_count,
                   ulpgrad::erfc_max_ulp);
}

TEST(TableFreshness, ExpBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "exp");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no exp entry";

    SCOPED_TRACE("exp");
    expect_matches(*function, ulpgrad::exp_error_bounds, ulpgrad::exp_error_bounds_count,
                   ulpgrad::exp_max_ulp);
}

TEST(TableFreshness, Exp2BoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "exp2");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no exp2 entry";

    SCOPED_TRACE("exp2");
    expect_matches(*function, ulpgrad::exp2_error_bounds, ulpgrad::exp2_error_bounds_count,
                   ulpgrad::exp2_max_ulp);
}

TEST(TableFreshness, Expm1BoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "expm1");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no expm1 entry";

    SCOPED_TRACE("expm1");
    expect_matches(*function, ulpgrad::expm1_error_bounds, ulpgrad::expm1_error_bounds_count,
                   ulpgrad::expm1_max_ulp);
}

TEST(TableFreshness, FmaBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "fma");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no fma entry";

    SCOPED_TRACE("fma");
    expect_matches(*function, ulpgrad::fma_error_bounds, ulpgrad::fma_error_bounds_count,
                   ulpgrad::fma_max_ulp);
}

TEST(TableFreshness, FmodBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "fmod");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no fmod entry";

    SCOPED_TRACE("fmod");
    expect_matches(*function, ulpgrad::fmod_error_bounds, ulpgrad::fmod_error_bounds_count,
                   ulpgrad::fmod_max_ulp);
}

TEST(TableFreshness, RemainderBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "remainder");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no remainder entry";

    SCOPED_TRACE("remainder");
    expect_matches(*function, ulpgrad::remainder_error_bounds,
                   ulpgrad::remainder_error_bounds_count, ulpgrad::remainder_max_ulp);
}

TEST(TableFreshness, GeluTanhBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "gelu_tanh");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no gelu_tanh entry";

    SCOPED_TRACE("gelu_tanh");
    expect_matches(*function, ulpgrad::gelu_tanh_error_bounds,
                   ulpgrad::gelu_tanh_error_bounds_count, ulpgrad::gelu_tanh_max_ulp);
}

TEST(TableFreshness, LogBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "log");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no log entry";

    SCOPED_TRACE("log");
    expect_matches(*function, ulpgrad::log_error_bounds, ulpgrad::log_error_bounds_count,
                   ulpgrad::log_max_ulp);
}

TEST(TableFreshness, Log2BoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "log2");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no log2 entry";

    SCOPED_TRACE("log2");
    expect_matches(*function, ulpgrad::log2_error_bounds, ulpgrad::log2_error_bounds_count,
                   ulpgrad::log2_max_ulp);
}

TEST(TableFreshness, Log1pBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "log1p");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no log1p entry";

    SCOPED_TRACE("log1p");
    expect_matches(*function, ulpgrad::log1p_error_bounds, ulpgrad::log1p_error_bounds_count,
                   ulpgrad::log1p_max_ulp);
}

TEST(TableFreshness, TanhBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "tanh");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no tanh entry";

    SCOPED_TRACE("tanh");
    expect_matches(*function, ulpgrad::tanh_error_bounds, ulpgrad::tanh_error_bounds_count,
                   ulpgrad::tanh_max_ulp);
}

TEST(TableFreshness, RsqrtBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "rsqrt");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no rsqrt entry";

    SCOPED_TRACE("rsqrt");
    expect_matches(*function, ulpgrad::rsqrt_error_bounds, ulpgrad::rsqrt_error_bounds_count,
                   ulpgrad::rsqrt_max_ulp);
}

TEST(TableFreshness, SigmoidBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "sigmoid");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no sigmoid entry";

    SCOPED_TRACE("sigmoid");
    expect_matches(*function, ulpgrad::sigmoid_error_bounds, ulpgrad::sigmoid_error_bounds_count,
                   ulpgrad::sigmoid_max_ulp);
}

TEST(TableFreshness, SiluBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "silu");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no silu entry";

    SCOPED_TRACE("silu");
    expect_matches(*function, ulpgrad::silu_error_bounds, ulpgrad::silu_error_bounds_count,
                   ulpgrad::silu_max_ulp);
}

TEST(TableFreshness, SinBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "sin");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no sin entry";

    SCOPED_TRACE("sin");
    expect_matches(*function, ulpgrad::sin_error_bounds, ulpgrad::sin_error_bounds_count,
                   ulpgrad::sin_max_ulp);
}

TEST(TableFreshness, CosBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "cos");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no cos entry";

    SCOPED_TRACE("cos");
    expect_matches(*function, ulpgrad::cos_error_bounds, ulpgrad::cos_error_bounds_count,
                   ulpgrad::cos_max_ulp);
}

TEST(TableFreshness, SincosBoundsMatchTheMeasuredJsonPerOutput) {
    // Two results, two constants: a generator that folded them into one number
    // would pass a single-output test and hide half the promise.
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* first = find(functions, "sincos", 0);
    const ParsedFunction* second = find(functions, "sincos", 1);
    ASSERT_NE(first, nullptr) << "data/error-bounds.json has no sincos output 0 entry";
    ASSERT_NE(second, nullptr) << "data/error-bounds.json has no sincos output 1 entry";

    SCOPED_TRACE("sincos output 0");
    expect_matches(*first, ulpgrad::sincos_out0_error_bounds,
                   ulpgrad::sincos_out0_error_bounds_count, ulpgrad::sincos_out0_max_ulp);
    SCOPED_TRACE("sincos output 1");
    expect_matches(*second, ulpgrad::sincos_out1_error_bounds,
                   ulpgrad::sincos_out1_error_bounds_count, ulpgrad::sincos_out1_max_ulp);
}

TEST(TableFreshness, AcosBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "acos");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no acos entry";

    SCOPED_TRACE("acos");
    expect_matches(*function, ulpgrad::acos_error_bounds, ulpgrad::acos_error_bounds_count,
                   ulpgrad::acos_max_ulp);
}

TEST(TableFreshness, AsinBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "asin");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no asin entry";

    SCOPED_TRACE("asin");
    expect_matches(*function, ulpgrad::asin_error_bounds, ulpgrad::asin_error_bounds_count,
                   ulpgrad::asin_max_ulp);
}

TEST(TableFreshness, Atan2BoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "atan2");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no atan2 entry";

    SCOPED_TRACE("atan2");
    expect_matches(*function, ulpgrad::atan2_error_bounds, ulpgrad::atan2_error_bounds_count,
                   ulpgrad::atan2_max_ulp);
}

TEST(TableFreshness, HypotBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "hypot");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no hypot entry";

    SCOPED_TRACE("hypot");
    expect_matches(*function, ulpgrad::hypot_error_bounds, ulpgrad::hypot_error_bounds_count,
                   ulpgrad::hypot_max_ulp);
}

TEST(TableFreshness, PowBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "pow");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no pow entry";

    SCOPED_TRACE("pow");
    expect_matches(*function, ulpgrad::pow_error_bounds, ulpgrad::pow_error_bounds_count,
                   ulpgrad::pow_max_ulp);
}

TEST(TableFreshness, AtanBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "atan");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no atan entry";

    SCOPED_TRACE("atan");
    expect_matches(*function, ulpgrad::atan_error_bounds, ulpgrad::atan_error_bounds_count,
                   ulpgrad::atan_max_ulp);
}

TEST(TableFreshness, Log10BoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "log10");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no log10 entry";

    SCOPED_TRACE("log10");
    expect_matches(*function, ulpgrad::log10_error_bounds, ulpgrad::log10_error_bounds_count,
                   ulpgrad::log10_max_ulp);
}

TEST(TableFreshness, SqrtBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "sqrt");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no sqrt entry";

    SCOPED_TRACE("sqrt");
    expect_matches(*function, ulpgrad::sqrt_error_bounds, ulpgrad::sqrt_error_bounds_count,
                   ulpgrad::sqrt_max_ulp);
}

TEST(TableFreshness, AcoshBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "acosh");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no acosh entry";

    SCOPED_TRACE("acosh");
    expect_matches(*function, ulpgrad::acosh_error_bounds, ulpgrad::acosh_error_bounds_count,
                   ulpgrad::acosh_max_ulp);
}

TEST(TableFreshness, AsinhBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "asinh");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no asinh entry";

    SCOPED_TRACE("asinh");
    expect_matches(*function, ulpgrad::asinh_error_bounds, ulpgrad::asinh_error_bounds_count,
                   ulpgrad::asinh_max_ulp);
}

TEST(TableFreshness, AtanhBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "atanh");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no atanh entry";

    SCOPED_TRACE("atanh");
    expect_matches(*function, ulpgrad::atanh_error_bounds, ulpgrad::atanh_error_bounds_count,
                   ulpgrad::atanh_max_ulp);
}

TEST(TableFreshness, CbrtBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "cbrt");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no cbrt entry";

    SCOPED_TRACE("cbrt");
    expect_matches(*function, ulpgrad::cbrt_error_bounds, ulpgrad::cbrt_error_bounds_count,
                   ulpgrad::cbrt_max_ulp);
}

TEST(TableFreshness, CoshBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "cosh");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no cosh entry";

    SCOPED_TRACE("cosh");
    expect_matches(*function, ulpgrad::cosh_error_bounds, ulpgrad::cosh_error_bounds_count,
                   ulpgrad::cosh_max_ulp);
}

TEST(TableFreshness, SinhBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "sinh");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no sinh entry";

    SCOPED_TRACE("sinh");
    expect_matches(*function, ulpgrad::sinh_error_bounds, ulpgrad::sinh_error_bounds_count,
                   ulpgrad::sinh_max_ulp);
}

TEST(TableFreshness, TanBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "tan");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no tan entry";

    SCOPED_TRACE("tan");
    expect_matches(*function, ulpgrad::tan_error_bounds, ulpgrad::tan_error_bounds_count,
                   ulpgrad::tan_max_ulp);
}

TEST(TableFreshness, AbsBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "abs");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no abs entry";

    SCOPED_TRACE("abs");
    expect_matches(*function, ulpgrad::abs_error_bounds, ulpgrad::abs_error_bounds_count,
                   ulpgrad::abs_max_ulp);
}

TEST(TableFreshness, CopysignBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "copysign");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no copysign entry";

    SCOPED_TRACE("copysign");
    expect_matches(*function, ulpgrad::copysign_error_bounds,
                   ulpgrad::copysign_error_bounds_count, ulpgrad::copysign_max_ulp);
}

TEST(TableFreshness, IsnanBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "isnan");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no isnan entry";

    SCOPED_TRACE("isnan");
    expect_exact_matches(*function, ulpgrad::isnan_exact_bounds,
                         ulpgrad::isnan_exact_bounds_count, ulpgrad::isnan_max_mismatches);
}

TEST(TableFreshness, IsinfBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "isinf");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no isinf entry";

    SCOPED_TRACE("isinf");
    expect_exact_matches(*function, ulpgrad::isinf_exact_bounds,
                         ulpgrad::isinf_exact_bounds_count, ulpgrad::isinf_max_mismatches);
}

TEST(TableFreshness, IsfiniteBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "isfinite");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no isfinite entry";

    SCOPED_TRACE("isfinite");
    expect_exact_matches(*function, ulpgrad::isfinite_exact_bounds,
                         ulpgrad::isfinite_exact_bounds_count, ulpgrad::isfinite_max_mismatches);
}

TEST(TableFreshness, CeilBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "ceil");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no ceil entry";

    SCOPED_TRACE("ceil");
    expect_matches(*function, ulpgrad::ceil_error_bounds, ulpgrad::ceil_error_bounds_count,
                   ulpgrad::ceil_max_ulp);
}

TEST(TableFreshness, FloorBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "floor");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no floor entry";

    SCOPED_TRACE("floor");
    expect_matches(*function, ulpgrad::floor_error_bounds, ulpgrad::floor_error_bounds_count,
                   ulpgrad::floor_max_ulp);
}

TEST(TableFreshness, TruncBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "trunc");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no trunc entry";

    SCOPED_TRACE("trunc");
    expect_matches(*function, ulpgrad::trunc_error_bounds, ulpgrad::trunc_error_bounds_count,
                   ulpgrad::trunc_max_ulp);
}

TEST(TableFreshness, RoundBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "round");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no round entry";

    SCOPED_TRACE("round");
    expect_matches(*function, ulpgrad::round_error_bounds, ulpgrad::round_error_bounds_count,
                   ulpgrad::round_max_ulp);
}

TEST(TableFreshness, LroundBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "lround");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no lround entry";

    SCOPED_TRACE("lround");
    expect_exact_matches(*function, ulpgrad::lround_exact_bounds,
                         ulpgrad::lround_exact_bounds_count, ulpgrad::lround_max_mismatches);
}

TEST(TableFreshness, LlroundBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "llround");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no llround entry";

    SCOPED_TRACE("llround");
    expect_exact_matches(*function, ulpgrad::llround_exact_bounds,
                         ulpgrad::llround_exact_bounds_count, ulpgrad::llround_max_mismatches);
}

TEST(TableFreshness, MinBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "min");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no min entry";

    SCOPED_TRACE("min");
    expect_matches(*function, ulpgrad::min_error_bounds, ulpgrad::min_error_bounds_count,
                   ulpgrad::min_max_ulp);
}

TEST(TableFreshness, MaxBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "max");
    ASSERT_NE(function, nullptr) << "data/error-bounds.json has no max entry";

    SCOPED_TRACE("max");
    expect_matches(*function, ulpgrad::max_error_bounds, ulpgrad::max_error_bounds_count,
                   ulpgrad::max_max_ulp);
}

TEST(TableFreshness, ComplexBoundsMatchTheMeasuredJson) {
    // Per component: a complex result has one bound per output, named _re and _im.
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    struct Single {
        const char* name;
        const ulpgrad::ErrorBound* bounds;
        int count;
        int max_ulp;
    };
    const Single singles[] = {
        {"complex_abs", ulpgrad::complex_abs_error_bounds, ulpgrad::complex_abs_error_bounds_count,
         ulpgrad::complex_abs_max_ulp},
        {"complex_arg", ulpgrad::complex_arg_error_bounds, ulpgrad::complex_arg_error_bounds_count,
         ulpgrad::complex_arg_max_ulp},
        {"complex_norm", ulpgrad::complex_norm_error_bounds,
         ulpgrad::complex_norm_error_bounds_count, ulpgrad::complex_norm_max_ulp},
    };
    for (const Single& single : singles) {
        const ParsedFunction* function = find(functions, single.name);
        ASSERT_NE(function, nullptr) << "data/error-bounds.json has no " << single.name;
        SCOPED_TRACE(single.name);
        expect_matches(*function, single.bounds, single.count, single.max_ulp);
    }
    struct Pair {
        const char* name;
        const ulpgrad::ErrorBound* re_bounds;
        int re_count;
        int re_max;
        const ulpgrad::ErrorBound* im_bounds;
        int im_count;
        int im_max;
    };
    const Pair pairs[] = {
        {"complex_conj", ulpgrad::complex_conj_re_error_bounds,
         ulpgrad::complex_conj_re_error_bounds_count, ulpgrad::complex_conj_re_max_ulp,
         ulpgrad::complex_conj_im_error_bounds, ulpgrad::complex_conj_im_error_bounds_count,
         ulpgrad::complex_conj_im_max_ulp},
        {"complex_proj", ulpgrad::complex_proj_re_error_bounds,
         ulpgrad::complex_proj_re_error_bounds_count, ulpgrad::complex_proj_re_max_ulp,
         ulpgrad::complex_proj_im_error_bounds, ulpgrad::complex_proj_im_error_bounds_count,
         ulpgrad::complex_proj_im_max_ulp},
        {"complex_polar", ulpgrad::complex_polar_re_error_bounds,
         ulpgrad::complex_polar_re_error_bounds_count, ulpgrad::complex_polar_re_max_ulp,
         ulpgrad::complex_polar_im_error_bounds, ulpgrad::complex_polar_im_error_bounds_count,
         ulpgrad::complex_polar_im_max_ulp},
        {"complex_add", ulpgrad::complex_add_re_error_bounds,
         ulpgrad::complex_add_re_error_bounds_count, ulpgrad::complex_add_re_max_ulp,
         ulpgrad::complex_add_im_error_bounds, ulpgrad::complex_add_im_error_bounds_count,
         ulpgrad::complex_add_im_max_ulp},
        {"complex_sub", ulpgrad::complex_sub_re_error_bounds,
         ulpgrad::complex_sub_re_error_bounds_count, ulpgrad::complex_sub_re_max_ulp,
         ulpgrad::complex_sub_im_error_bounds, ulpgrad::complex_sub_im_error_bounds_count,
         ulpgrad::complex_sub_im_max_ulp},
        {"complex_neg", ulpgrad::complex_neg_re_error_bounds,
         ulpgrad::complex_neg_re_error_bounds_count, ulpgrad::complex_neg_re_max_ulp,
         ulpgrad::complex_neg_im_error_bounds, ulpgrad::complex_neg_im_error_bounds_count,
         ulpgrad::complex_neg_im_max_ulp},
        {"complex_mul", ulpgrad::complex_mul_re_error_bounds,
         ulpgrad::complex_mul_re_error_bounds_count, ulpgrad::complex_mul_re_max_ulp,
         ulpgrad::complex_mul_im_error_bounds, ulpgrad::complex_mul_im_error_bounds_count,
         ulpgrad::complex_mul_im_max_ulp},
        {"complex_div", ulpgrad::complex_div_re_error_bounds,
         ulpgrad::complex_div_re_error_bounds_count, ulpgrad::complex_div_re_max_ulp,
         ulpgrad::complex_div_im_error_bounds, ulpgrad::complex_div_im_error_bounds_count,
         ulpgrad::complex_div_im_max_ulp},
        {"complex_exp", ulpgrad::complex_exp_re_error_bounds,
         ulpgrad::complex_exp_re_error_bounds_count, ulpgrad::complex_exp_re_max_ulp,
         ulpgrad::complex_exp_im_error_bounds, ulpgrad::complex_exp_im_error_bounds_count,
         ulpgrad::complex_exp_im_max_ulp},
        {"complex_log", ulpgrad::complex_log_re_error_bounds,
         ulpgrad::complex_log_re_error_bounds_count, ulpgrad::complex_log_re_max_ulp,
         ulpgrad::complex_log_im_error_bounds, ulpgrad::complex_log_im_error_bounds_count,
         ulpgrad::complex_log_im_max_ulp},
        {"complex_log2", ulpgrad::complex_log2_re_error_bounds,
         ulpgrad::complex_log2_re_error_bounds_count, ulpgrad::complex_log2_re_max_ulp,
         ulpgrad::complex_log2_im_error_bounds, ulpgrad::complex_log2_im_error_bounds_count,
         ulpgrad::complex_log2_im_max_ulp},
        {"complex_log10", ulpgrad::complex_log10_re_error_bounds,
         ulpgrad::complex_log10_re_error_bounds_count, ulpgrad::complex_log10_re_max_ulp,
         ulpgrad::complex_log10_im_error_bounds, ulpgrad::complex_log10_im_error_bounds_count,
         ulpgrad::complex_log10_im_max_ulp},
        {"complex_sqrt", ulpgrad::complex_sqrt_re_error_bounds,
         ulpgrad::complex_sqrt_re_error_bounds_count, ulpgrad::complex_sqrt_re_max_ulp,
         ulpgrad::complex_sqrt_im_error_bounds, ulpgrad::complex_sqrt_im_error_bounds_count,
         ulpgrad::complex_sqrt_im_max_ulp},
        {"complex_rsqrt", ulpgrad::complex_rsqrt_re_error_bounds,
         ulpgrad::complex_rsqrt_re_error_bounds_count, ulpgrad::complex_rsqrt_re_max_ulp,
         ulpgrad::complex_rsqrt_im_error_bounds, ulpgrad::complex_rsqrt_im_error_bounds_count,
         ulpgrad::complex_rsqrt_im_max_ulp},
        {"complex_pow", ulpgrad::complex_pow_re_error_bounds,
         ulpgrad::complex_pow_re_error_bounds_count, ulpgrad::complex_pow_re_max_ulp,
         ulpgrad::complex_pow_im_error_bounds, ulpgrad::complex_pow_im_error_bounds_count,
         ulpgrad::complex_pow_im_max_ulp},
        {"complex_sin", ulpgrad::complex_sin_re_error_bounds,
         ulpgrad::complex_sin_re_error_bounds_count, ulpgrad::complex_sin_re_max_ulp,
         ulpgrad::complex_sin_im_error_bounds, ulpgrad::complex_sin_im_error_bounds_count,
         ulpgrad::complex_sin_im_max_ulp},
        {"complex_cos", ulpgrad::complex_cos_re_error_bounds,
         ulpgrad::complex_cos_re_error_bounds_count, ulpgrad::complex_cos_re_max_ulp,
         ulpgrad::complex_cos_im_error_bounds, ulpgrad::complex_cos_im_error_bounds_count,
         ulpgrad::complex_cos_im_max_ulp},
        {"complex_tan", ulpgrad::complex_tan_re_error_bounds,
         ulpgrad::complex_tan_re_error_bounds_count, ulpgrad::complex_tan_re_max_ulp,
         ulpgrad::complex_tan_im_error_bounds, ulpgrad::complex_tan_im_error_bounds_count,
         ulpgrad::complex_tan_im_max_ulp},
        {"complex_asin", ulpgrad::complex_asin_re_error_bounds,
         ulpgrad::complex_asin_re_error_bounds_count, ulpgrad::complex_asin_re_max_ulp,
         ulpgrad::complex_asin_im_error_bounds, ulpgrad::complex_asin_im_error_bounds_count,
         ulpgrad::complex_asin_im_max_ulp},
        {"complex_acos", ulpgrad::complex_acos_re_error_bounds,
         ulpgrad::complex_acos_re_error_bounds_count, ulpgrad::complex_acos_re_max_ulp,
         ulpgrad::complex_acos_im_error_bounds, ulpgrad::complex_acos_im_error_bounds_count,
         ulpgrad::complex_acos_im_max_ulp},
        {"complex_atan", ulpgrad::complex_atan_re_error_bounds,
         ulpgrad::complex_atan_re_error_bounds_count, ulpgrad::complex_atan_re_max_ulp,
         ulpgrad::complex_atan_im_error_bounds, ulpgrad::complex_atan_im_error_bounds_count,
         ulpgrad::complex_atan_im_max_ulp},
        {"complex_sinh", ulpgrad::complex_sinh_re_error_bounds,
         ulpgrad::complex_sinh_re_error_bounds_count, ulpgrad::complex_sinh_re_max_ulp,
         ulpgrad::complex_sinh_im_error_bounds, ulpgrad::complex_sinh_im_error_bounds_count,
         ulpgrad::complex_sinh_im_max_ulp},
        {"complex_cosh", ulpgrad::complex_cosh_re_error_bounds,
         ulpgrad::complex_cosh_re_error_bounds_count, ulpgrad::complex_cosh_re_max_ulp,
         ulpgrad::complex_cosh_im_error_bounds, ulpgrad::complex_cosh_im_error_bounds_count,
         ulpgrad::complex_cosh_im_max_ulp},
        {"complex_tanh", ulpgrad::complex_tanh_re_error_bounds,
         ulpgrad::complex_tanh_re_error_bounds_count, ulpgrad::complex_tanh_re_max_ulp,
         ulpgrad::complex_tanh_im_error_bounds, ulpgrad::complex_tanh_im_error_bounds_count,
         ulpgrad::complex_tanh_im_max_ulp},
        {"complex_asinh", ulpgrad::complex_asinh_re_error_bounds,
         ulpgrad::complex_asinh_re_error_bounds_count, ulpgrad::complex_asinh_re_max_ulp,
         ulpgrad::complex_asinh_im_error_bounds, ulpgrad::complex_asinh_im_error_bounds_count,
         ulpgrad::complex_asinh_im_max_ulp},
        {"complex_acosh", ulpgrad::complex_acosh_re_error_bounds,
         ulpgrad::complex_acosh_re_error_bounds_count, ulpgrad::complex_acosh_re_max_ulp,
         ulpgrad::complex_acosh_im_error_bounds, ulpgrad::complex_acosh_im_error_bounds_count,
         ulpgrad::complex_acosh_im_max_ulp},
        {"complex_atanh", ulpgrad::complex_atanh_re_error_bounds,
         ulpgrad::complex_atanh_re_error_bounds_count, ulpgrad::complex_atanh_re_max_ulp,
         ulpgrad::complex_atanh_im_error_bounds, ulpgrad::complex_atanh_im_error_bounds_count,
         ulpgrad::complex_atanh_im_max_ulp},
    };
    for (const Pair& pair : pairs) {
        const ParsedFunction* re = find(functions, pair.name, 0);
        const ParsedFunction* im = find(functions, pair.name, 1);
        ASSERT_NE(re, nullptr) << "data/error-bounds.json has no " << pair.name << " output 0";
        ASSERT_NE(im, nullptr) << "data/error-bounds.json has no " << pair.name << " output 1";
        SCOPED_TRACE(std::string(pair.name) + " re");
        expect_matches(*re, pair.re_bounds, pair.re_count, pair.re_max);
        SCOPED_TRACE(std::string(pair.name) + " im");
        expect_matches(*im, pair.im_bounds, pair.im_count, pair.im_max);
    }
    {
        struct Quad {
            int output;
            const char* label;
            const ulpgrad::ErrorBound* bounds;
            int count;
            int max_ulp;
        };
        const Quad quad[] = {
            {0, "complex_sincos sin_re", ulpgrad::complex_sincos_sin_re_error_bounds,
             ulpgrad::complex_sincos_sin_re_error_bounds_count,
             ulpgrad::complex_sincos_sin_re_max_ulp},
            {1, "complex_sincos sin_im", ulpgrad::complex_sincos_sin_im_error_bounds,
             ulpgrad::complex_sincos_sin_im_error_bounds_count,
             ulpgrad::complex_sincos_sin_im_max_ulp},
            {2, "complex_sincos cos_re", ulpgrad::complex_sincos_cos_re_error_bounds,
             ulpgrad::complex_sincos_cos_re_error_bounds_count,
             ulpgrad::complex_sincos_cos_re_max_ulp},
            {3, "complex_sincos cos_im", ulpgrad::complex_sincos_cos_im_error_bounds,
             ulpgrad::complex_sincos_cos_im_error_bounds_count,
             ulpgrad::complex_sincos_cos_im_max_ulp},
        };
        for (const Quad& item : quad) {
            const ParsedFunction* function = find(functions, "complex_sincos", item.output);
            ASSERT_NE(function, nullptr)
                << "data/error-bounds.json has no complex_sincos output " << item.output;
            SCOPED_TRACE(item.label);
            expect_matches(*function, item.bounds, item.count, item.max_ulp);
        }
    }
    for (const char* name : {"complex_eq", "complex_ne"}) {
        const ParsedFunction* function = find(functions, name);
        ASSERT_NE(function, nullptr) << "data/error-bounds.json has no " << name;
        SCOPED_TRACE(name);
        if (std::strcmp(name, "complex_eq") == 0) {
            expect_exact_matches(*function, ulpgrad::complex_eq_exact_bounds,
                                 ulpgrad::complex_eq_exact_bounds_count,
                                 ulpgrad::complex_eq_max_mismatches);
        } else {
            expect_exact_matches(*function, ulpgrad::complex_ne_exact_bounds,
                                 ulpgrad::complex_ne_exact_bounds_count,
                                 ulpgrad::complex_ne_max_mismatches);
        }
    }
}

TEST(TableFreshness, ReadmeBenchmarksMatchTheCommittedSnapshot) {
    std::string error;
    const std::vector<BenchRow> measured = read_benchmarks(&error);
    ASSERT_TRUE(error.empty()) << error;
    const std::vector<BenchRow> printed = read_readme_benchmarks(&error);
    ASSERT_TRUE(error.empty()) << error;

    ASSERT_EQ(measured.size(), printed.size())
        << "the README table and data/benchmarks.json have different row counts";
    for (std::size_t i = 0; i < measured.size(); ++i) {
        EXPECT_NEAR(printed[i].ulpgrad, measured[i].ulpgrad, 0.05) << "row " << i << ": ulpgrad";
        EXPECT_NEAR(printed[i].libdevice, measured[i].libdevice, 0.05)
            << "row " << i << ": libdevice";
        EXPECT_NEAR(printed[i].expf, measured[i].expf, 0.05) << "row " << i << ": __expf";
    }
}
