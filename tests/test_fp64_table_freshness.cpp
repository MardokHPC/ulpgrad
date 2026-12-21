#include <ulpgrad/fp64/tables64.h>

#include <gtest/gtest.h>

#include <fstream>
#include <string>
#include <vector>

#include "error_bounds_json.h"

// The fp64 table has the same two owners as the float32 one: the measurement
// (data/error-bounds-fp64.json and its GCC twin) and the generated header. This
// suite reads both and compares them, so a hand-typed number fails here instead of
// shipping as a promise. The scanner is the shared one in tests/error_bounds_json.h.

namespace {

using ulpgrad_json::ParsedFunction;

// One file per measured compiler, canonical first: the tool writes the first, the
// WSL2 GCC build writes the second, and gen_table.py keeps the worse of the two.
constexpr const char* kMeasurements[] = {"error-bounds-fp64.json",
                                         "error-bounds-fp64-gcc.json"};
constexpr int kMeasurementCount = static_cast<int>(sizeof kMeasurements / sizeof kMeasurements[0]);

constexpr const char* kFunctions[] = {"exp", "log"};

using ulpgrad_json::find;

void expect_matches(const ParsedFunction& parsed, const ulpgrad::fp64::ErrorBound* bounds, int count,
                    int declared_max_ulp) {
    EXPECT_EQ(parsed.max_ulp, declared_max_ulp)
        << parsed.name << ": the declared fp64 bound and data/error-bounds-fp64.json disagree";
    ASSERT_EQ(static_cast<int>(parsed.buckets.size()), count)
        << parsed.name << ": bucket count differs from data/error-bounds-fp64.json";
    for (int i = 0; i < count; ++i) {
        EXPECT_EQ(parsed.buckets[i].range, bounds[i].range)
            << "fp64 " << parsed.name << " bucket " << i << ": range differs";
        EXPECT_EQ(parsed.buckets[i].max_ulp, bounds[i].max_ulp)
            << "fp64 " << parsed.name << " bucket " << bounds[i].range << ": max_ulp differs";
        EXPECT_EQ(parsed.buckets[i].points, bounds[i].points)
            << "fp64 " << parsed.name << " bucket " << bounds[i].range << ": point count differs";
    }
}

std::vector<ParsedFunction> load_merged(std::string* error) {
    return ulpgrad_json::load_merged(ULPGRAD_TEST_DATA_DIR, kMeasurements, kMeasurementCount,
                                     error);
}

}  // namespace

TEST(Fp64TableFreshness, BothMeasurementsAreSchemaThreeAndFloat64) {
    const std::string directory = ULPGRAD_TEST_DATA_DIR;
    for (const char* name : kMeasurements) {
        const std::string path = directory + "/" + name;
        std::ifstream stream(path);
        ASSERT_TRUE(stream.good()) << "cannot open " << path;
        std::string line;
        bool found_schema = false;
        bool found_precision = false;
        while (std::getline(stream, line)) {
            if (line.find("\"schema\": ") != std::string::npos) {
                EXPECT_EQ(ulpgrad_json::integer_after(line, "\"schema\": "), 3) << path;
                found_schema = true;
            }
            if (line.find("\"precision\":") != std::string::npos) {
                EXPECT_NE(line.find("float64"), std::string::npos)
                    << path << " does not say it measured binary64: the table would mix two word sizes";
                found_precision = true;
            }
        }
        EXPECT_TRUE(found_schema) << path << " has no schema line";
        EXPECT_TRUE(found_precision) << path << " has no precision line";
    }
}

TEST(Fp64TableFreshness, MeasuredJsonNamesEveryShippedFp64Function) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    EXPECT_EQ(functions.size(), 2u);
    for (const char* name : kFunctions) {
        const ParsedFunction* function = find(functions, name);
        ASSERT_NE(function, nullptr) << "data/error-bounds-fp64.json has no " << name << " entry";
        EXPECT_EQ(function->output_type, "binary64") << name;
        EXPECT_EQ(function->buckets.size(), 8u) << name << " has no bucket table";
    }
}

TEST(Fp64TableFreshness, ExpBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "exp");
    ASSERT_NE(function, nullptr) << "data/error-bounds-fp64.json has no exp entry";

    SCOPED_TRACE("fp64 exp");
    expect_matches(*function, ulpgrad::fp64::exp_error_bounds,
                   ulpgrad::fp64::exp_error_bounds_count, ulpgrad::fp64::exp_max_ulp);
}

TEST(Fp64TableFreshness, LogBoundsMatchTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    const ParsedFunction* function = find(functions, "log");
    ASSERT_NE(function, nullptr) << "data/error-bounds-fp64.json has no log entry";

    SCOPED_TRACE("fp64 log");
    expect_matches(*function, ulpgrad::fp64::log_error_bounds,
                   ulpgrad::fp64::log_error_bounds_count, ulpgrad::fp64::log_max_ulp);
}

TEST(Fp64TableFreshness, TheTwoCompilersWereMeasuredOnTheSameSample) {
    // load_merged has already refused a short file; this catches the other half:
    // a bound that grew in one file while the sample stayed the same is fine, a
    // sample that changed under one compiler is not.
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    for (const ParsedFunction& function : functions) {
        EXPECT_EQ(function.buckets.size(), 8u) << function.name;
        for (const ulpgrad_json::ParsedBound& bucket : function.buckets) {
            EXPECT_GT(bucket.points, 0) << function.name << " " << bucket.range;
            EXPECT_LE(bucket.max_ulp, function.max_ulp)
                << function.name << " " << bucket.range
                << ": a bucket declares more than the function it belongs to";
        }
    }
}

TEST(Fp64TableFreshness, NoFp64HeaderIsReachableFromTheFloat32Tree) {
    // The line is opt-in: a float32 header that included fp64 would make every
    // consumer of `ulpgrad/exp.h` compile binary64 code it never asked for.
    const std::string source = ULPGRAD_SOURCE_DIR;
    const char* headers[] = {"exp.h",  "fma.h",  "log.h",  "erf.h",  "gelu.h", "hyperbolic.h",
                             "hypot.h", "inverse_hyperbolic.h", "minmax.h", "pow.h", "predicates.h",
                             "remainder.h", "roots.h", "rounding.h", "rsqrt.h", "sigmoid.h",
                             "sign.h", "silu.h", "tanh.h", "trig.h", "inverse_trig.h",
                             "detail/pow_coefficients.h"};
    for (const char* header : headers) {
        std::ifstream stream(source + "/include/ulpgrad/" + header);
        ASSERT_TRUE(stream.good()) << "cannot open include/ulpgrad/" << header;
        std::string line;
        while (std::getline(stream, line)) {
            EXPECT_EQ(line.find("fp64"), std::string::npos)
                << "include/ulpgrad/" << header << " mentions fp64: " << line;
        }
    }
}
