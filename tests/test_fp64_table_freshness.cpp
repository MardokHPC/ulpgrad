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

using ulpgrad_json::find;

struct UlpFunction {
    const char* name;
    const ulpgrad::fp64::ErrorBound* bounds;
    int count;
    int max_ulp;
    int output = 0;
};

constexpr UlpFunction kUlpFunctions[] = {
    {"exp", ulpgrad::fp64::exp_error_bounds, ulpgrad::fp64::exp_error_bounds_count,
     ulpgrad::fp64::exp_max_ulp},
    {"log", ulpgrad::fp64::log_error_bounds, ulpgrad::fp64::log_error_bounds_count,
     ulpgrad::fp64::log_max_ulp},
    {"abs", ulpgrad::fp64::abs_error_bounds, ulpgrad::fp64::abs_error_bounds_count,
     ulpgrad::fp64::abs_max_ulp},
    {"copysign", ulpgrad::fp64::copysign_error_bounds, ulpgrad::fp64::copysign_error_bounds_count,
     ulpgrad::fp64::copysign_max_ulp},
    {"ceil", ulpgrad::fp64::ceil_error_bounds, ulpgrad::fp64::ceil_error_bounds_count,
     ulpgrad::fp64::ceil_max_ulp},
    {"floor", ulpgrad::fp64::floor_error_bounds, ulpgrad::fp64::floor_error_bounds_count,
     ulpgrad::fp64::floor_max_ulp},
    {"trunc", ulpgrad::fp64::trunc_error_bounds, ulpgrad::fp64::trunc_error_bounds_count,
     ulpgrad::fp64::trunc_max_ulp},
    {"round", ulpgrad::fp64::round_error_bounds, ulpgrad::fp64::round_error_bounds_count,
     ulpgrad::fp64::round_max_ulp},
    {"min", ulpgrad::fp64::min_error_bounds, ulpgrad::fp64::min_error_bounds_count,
     ulpgrad::fp64::min_max_ulp},
    {"max", ulpgrad::fp64::max_error_bounds, ulpgrad::fp64::max_error_bounds_count,
     ulpgrad::fp64::max_max_ulp},
    {"fma", ulpgrad::fp64::fma_error_bounds, ulpgrad::fp64::fma_error_bounds_count,
     ulpgrad::fp64::fma_max_ulp},
    {"fmod", ulpgrad::fp64::fmod_error_bounds, ulpgrad::fp64::fmod_error_bounds_count,
     ulpgrad::fp64::fmod_max_ulp},
    {"remainder", ulpgrad::fp64::remainder_error_bounds,
     ulpgrad::fp64::remainder_error_bounds_count, ulpgrad::fp64::remainder_max_ulp},
    {"sqrt", ulpgrad::fp64::sqrt_error_bounds, ulpgrad::fp64::sqrt_error_bounds_count,
     ulpgrad::fp64::sqrt_max_ulp},
    {"rsqrt", ulpgrad::fp64::rsqrt_error_bounds, ulpgrad::fp64::rsqrt_error_bounds_count,
     ulpgrad::fp64::rsqrt_max_ulp},
    {"cbrt", ulpgrad::fp64::cbrt_error_bounds, ulpgrad::fp64::cbrt_error_bounds_count,
     ulpgrad::fp64::cbrt_max_ulp},
    {"log2", ulpgrad::fp64::log2_error_bounds, ulpgrad::fp64::log2_error_bounds_count,
     ulpgrad::fp64::log2_max_ulp},
    {"log10", ulpgrad::fp64::log10_error_bounds, ulpgrad::fp64::log10_error_bounds_count,
     ulpgrad::fp64::log10_max_ulp},
    {"sin", ulpgrad::fp64::sin_error_bounds, ulpgrad::fp64::sin_error_bounds_count,
     ulpgrad::fp64::sin_max_ulp},
    {"cos", ulpgrad::fp64::cos_error_bounds, ulpgrad::fp64::cos_error_bounds_count,
     ulpgrad::fp64::cos_max_ulp},
    {"tan", ulpgrad::fp64::tan_error_bounds, ulpgrad::fp64::tan_error_bounds_count,
     ulpgrad::fp64::tan_max_ulp},
    {"atan", ulpgrad::fp64::atan_error_bounds, ulpgrad::fp64::atan_error_bounds_count,
     ulpgrad::fp64::atan_max_ulp},
    {"atan2", ulpgrad::fp64::atan2_error_bounds, ulpgrad::fp64::atan2_error_bounds_count,
     ulpgrad::fp64::atan2_max_ulp},
    {"asin", ulpgrad::fp64::asin_error_bounds, ulpgrad::fp64::asin_error_bounds_count,
     ulpgrad::fp64::asin_max_ulp},
    {"acos", ulpgrad::fp64::acos_error_bounds, ulpgrad::fp64::acos_error_bounds_count,
     ulpgrad::fp64::acos_max_ulp},
    {"sinh", ulpgrad::fp64::sinh_error_bounds, ulpgrad::fp64::sinh_error_bounds_count,
     ulpgrad::fp64::sinh_max_ulp},
    {"cosh", ulpgrad::fp64::cosh_error_bounds, ulpgrad::fp64::cosh_error_bounds_count,
     ulpgrad::fp64::cosh_max_ulp},
    {"tanh", ulpgrad::fp64::tanh_error_bounds, ulpgrad::fp64::tanh_error_bounds_count,
     ulpgrad::fp64::tanh_max_ulp},
    {"asinh", ulpgrad::fp64::asinh_error_bounds, ulpgrad::fp64::asinh_error_bounds_count,
     ulpgrad::fp64::asinh_max_ulp},
    {"acosh", ulpgrad::fp64::acosh_error_bounds, ulpgrad::fp64::acosh_error_bounds_count,
     ulpgrad::fp64::acosh_max_ulp},
    {"atanh", ulpgrad::fp64::atanh_error_bounds, ulpgrad::fp64::atanh_error_bounds_count,
     ulpgrad::fp64::atanh_max_ulp},
    {"erf", ulpgrad::fp64::erf_error_bounds, ulpgrad::fp64::erf_error_bounds_count,
     ulpgrad::fp64::erf_max_ulp},
    {"pow", ulpgrad::fp64::pow_error_bounds, ulpgrad::fp64::pow_error_bounds_count,
     ulpgrad::fp64::pow_max_ulp},
    {"complex_abs", ulpgrad::fp64::complex_abs_error_bounds,
     ulpgrad::fp64::complex_abs_error_bounds_count, ulpgrad::fp64::complex_abs_max_ulp},
    {"complex_arg", ulpgrad::fp64::complex_arg_error_bounds,
     ulpgrad::fp64::complex_arg_error_bounds_count, ulpgrad::fp64::complex_arg_max_ulp},
    {"complex_conj", ulpgrad::fp64::complex_conj_re_error_bounds,
     ulpgrad::fp64::complex_conj_re_error_bounds_count, ulpgrad::fp64::complex_conj_re_max_ulp, 0},
    {"complex_conj", ulpgrad::fp64::complex_conj_im_error_bounds,
     ulpgrad::fp64::complex_conj_im_error_bounds_count, ulpgrad::fp64::complex_conj_im_max_ulp, 1},
    {"complex_norm", ulpgrad::fp64::complex_norm_error_bounds,
     ulpgrad::fp64::complex_norm_error_bounds_count, ulpgrad::fp64::complex_norm_max_ulp},
    {"complex_proj", ulpgrad::fp64::complex_proj_re_error_bounds,
     ulpgrad::fp64::complex_proj_re_error_bounds_count, ulpgrad::fp64::complex_proj_re_max_ulp, 0},
    {"complex_proj", ulpgrad::fp64::complex_proj_im_error_bounds,
     ulpgrad::fp64::complex_proj_im_error_bounds_count, ulpgrad::fp64::complex_proj_im_max_ulp, 1},
    {"complex_polar", ulpgrad::fp64::complex_polar_re_error_bounds,
     ulpgrad::fp64::complex_polar_re_error_bounds_count, ulpgrad::fp64::complex_polar_re_max_ulp,
     0},
    {"complex_polar", ulpgrad::fp64::complex_polar_im_error_bounds,
     ulpgrad::fp64::complex_polar_im_error_bounds_count, ulpgrad::fp64::complex_polar_im_max_ulp,
     1},
    {"complex_add", ulpgrad::fp64::complex_add_re_error_bounds,
     ulpgrad::fp64::complex_add_re_error_bounds_count, ulpgrad::fp64::complex_add_re_max_ulp, 0},
    {"complex_add", ulpgrad::fp64::complex_add_im_error_bounds,
     ulpgrad::fp64::complex_add_im_error_bounds_count, ulpgrad::fp64::complex_add_im_max_ulp, 1},
    {"complex_sub", ulpgrad::fp64::complex_sub_re_error_bounds,
     ulpgrad::fp64::complex_sub_re_error_bounds_count, ulpgrad::fp64::complex_sub_re_max_ulp, 0},
    {"complex_sub", ulpgrad::fp64::complex_sub_im_error_bounds,
     ulpgrad::fp64::complex_sub_im_error_bounds_count, ulpgrad::fp64::complex_sub_im_max_ulp, 1},
    {"complex_neg", ulpgrad::fp64::complex_neg_re_error_bounds,
     ulpgrad::fp64::complex_neg_re_error_bounds_count, ulpgrad::fp64::complex_neg_re_max_ulp, 0},
    {"complex_neg", ulpgrad::fp64::complex_neg_im_error_bounds,
     ulpgrad::fp64::complex_neg_im_error_bounds_count, ulpgrad::fp64::complex_neg_im_max_ulp, 1},
    {"complex_mul", ulpgrad::fp64::complex_mul_re_error_bounds,
     ulpgrad::fp64::complex_mul_re_error_bounds_count, ulpgrad::fp64::complex_mul_re_max_ulp, 0},
    {"complex_mul", ulpgrad::fp64::complex_mul_im_error_bounds,
     ulpgrad::fp64::complex_mul_im_error_bounds_count, ulpgrad::fp64::complex_mul_im_max_ulp, 1},
    {"complex_div", ulpgrad::fp64::complex_div_re_error_bounds,
     ulpgrad::fp64::complex_div_re_error_bounds_count, ulpgrad::fp64::complex_div_re_max_ulp, 0},
    {"complex_div", ulpgrad::fp64::complex_div_im_error_bounds,
     ulpgrad::fp64::complex_div_im_error_bounds_count, ulpgrad::fp64::complex_div_im_max_ulp, 1},
    {"complex_exp", ulpgrad::fp64::complex_exp_re_error_bounds,
     ulpgrad::fp64::complex_exp_re_error_bounds_count, ulpgrad::fp64::complex_exp_re_max_ulp, 0},
    {"complex_exp", ulpgrad::fp64::complex_exp_im_error_bounds,
     ulpgrad::fp64::complex_exp_im_error_bounds_count, ulpgrad::fp64::complex_exp_im_max_ulp, 1},
    {"complex_log", ulpgrad::fp64::complex_log_re_error_bounds,
     ulpgrad::fp64::complex_log_re_error_bounds_count, ulpgrad::fp64::complex_log_re_max_ulp, 0},
    {"complex_log", ulpgrad::fp64::complex_log_im_error_bounds,
     ulpgrad::fp64::complex_log_im_error_bounds_count, ulpgrad::fp64::complex_log_im_max_ulp, 1},
    {"complex_log2", ulpgrad::fp64::complex_log2_re_error_bounds,
     ulpgrad::fp64::complex_log2_re_error_bounds_count, ulpgrad::fp64::complex_log2_re_max_ulp, 0},
    {"complex_log2", ulpgrad::fp64::complex_log2_im_error_bounds,
     ulpgrad::fp64::complex_log2_im_error_bounds_count, ulpgrad::fp64::complex_log2_im_max_ulp, 1},
    {"complex_log10", ulpgrad::fp64::complex_log10_re_error_bounds,
     ulpgrad::fp64::complex_log10_re_error_bounds_count,
     ulpgrad::fp64::complex_log10_re_max_ulp, 0},
    {"complex_log10", ulpgrad::fp64::complex_log10_im_error_bounds,
     ulpgrad::fp64::complex_log10_im_error_bounds_count,
     ulpgrad::fp64::complex_log10_im_max_ulp, 1},
    {"complex_sqrt", ulpgrad::fp64::complex_sqrt_re_error_bounds,
     ulpgrad::fp64::complex_sqrt_re_error_bounds_count, ulpgrad::fp64::complex_sqrt_re_max_ulp, 0},
    {"complex_sqrt", ulpgrad::fp64::complex_sqrt_im_error_bounds,
     ulpgrad::fp64::complex_sqrt_im_error_bounds_count, ulpgrad::fp64::complex_sqrt_im_max_ulp, 1},
    {"complex_rsqrt", ulpgrad::fp64::complex_rsqrt_re_error_bounds,
     ulpgrad::fp64::complex_rsqrt_re_error_bounds_count, ulpgrad::fp64::complex_rsqrt_re_max_ulp,
     0},
    {"complex_rsqrt", ulpgrad::fp64::complex_rsqrt_im_error_bounds,
     ulpgrad::fp64::complex_rsqrt_im_error_bounds_count, ulpgrad::fp64::complex_rsqrt_im_max_ulp,
     1},
    {"complex_pow", ulpgrad::fp64::complex_pow_re_error_bounds,
     ulpgrad::fp64::complex_pow_re_error_bounds_count, ulpgrad::fp64::complex_pow_re_max_ulp, 0},
    {"complex_pow", ulpgrad::fp64::complex_pow_im_error_bounds,
     ulpgrad::fp64::complex_pow_im_error_bounds_count, ulpgrad::fp64::complex_pow_im_max_ulp, 1},
    {"complex_sin", ulpgrad::fp64::complex_sin_re_error_bounds,
     ulpgrad::fp64::complex_sin_re_error_bounds_count, ulpgrad::fp64::complex_sin_re_max_ulp, 0},
    {"complex_sin", ulpgrad::fp64::complex_sin_im_error_bounds,
     ulpgrad::fp64::complex_sin_im_error_bounds_count, ulpgrad::fp64::complex_sin_im_max_ulp, 1},
    {"complex_cos", ulpgrad::fp64::complex_cos_re_error_bounds,
     ulpgrad::fp64::complex_cos_re_error_bounds_count, ulpgrad::fp64::complex_cos_re_max_ulp, 0},
    {"complex_cos", ulpgrad::fp64::complex_cos_im_error_bounds,
     ulpgrad::fp64::complex_cos_im_error_bounds_count, ulpgrad::fp64::complex_cos_im_max_ulp, 1},
    {"complex_sincos", ulpgrad::fp64::complex_sincos_sin_re_error_bounds,
     ulpgrad::fp64::complex_sincos_sin_re_error_bounds_count,
     ulpgrad::fp64::complex_sincos_sin_re_max_ulp, 0},
    {"complex_sincos", ulpgrad::fp64::complex_sincos_sin_im_error_bounds,
     ulpgrad::fp64::complex_sincos_sin_im_error_bounds_count,
     ulpgrad::fp64::complex_sincos_sin_im_max_ulp, 1},
    {"complex_sincos", ulpgrad::fp64::complex_sincos_cos_re_error_bounds,
     ulpgrad::fp64::complex_sincos_cos_re_error_bounds_count,
     ulpgrad::fp64::complex_sincos_cos_re_max_ulp, 2},
    {"complex_sincos", ulpgrad::fp64::complex_sincos_cos_im_error_bounds,
     ulpgrad::fp64::complex_sincos_cos_im_error_bounds_count,
     ulpgrad::fp64::complex_sincos_cos_im_max_ulp, 3},
    {"complex_tan", ulpgrad::fp64::complex_tan_re_error_bounds,
     ulpgrad::fp64::complex_tan_re_error_bounds_count, ulpgrad::fp64::complex_tan_re_max_ulp, 0},
    {"complex_tan", ulpgrad::fp64::complex_tan_im_error_bounds,
     ulpgrad::fp64::complex_tan_im_error_bounds_count, ulpgrad::fp64::complex_tan_im_max_ulp, 1},
    {"complex_asin", ulpgrad::fp64::complex_asin_re_error_bounds,
     ulpgrad::fp64::complex_asin_re_error_bounds_count, ulpgrad::fp64::complex_asin_re_max_ulp,
     0},
    {"complex_asin", ulpgrad::fp64::complex_asin_im_error_bounds,
     ulpgrad::fp64::complex_asin_im_error_bounds_count, ulpgrad::fp64::complex_asin_im_max_ulp,
     1},
    {"complex_acos", ulpgrad::fp64::complex_acos_re_error_bounds,
     ulpgrad::fp64::complex_acos_re_error_bounds_count, ulpgrad::fp64::complex_acos_re_max_ulp,
     0},
    {"complex_acos", ulpgrad::fp64::complex_acos_im_error_bounds,
     ulpgrad::fp64::complex_acos_im_error_bounds_count, ulpgrad::fp64::complex_acos_im_max_ulp,
     1},
    {"complex_atan", ulpgrad::fp64::complex_atan_re_error_bounds,
     ulpgrad::fp64::complex_atan_re_error_bounds_count, ulpgrad::fp64::complex_atan_re_max_ulp,
     0},
    {"complex_atan", ulpgrad::fp64::complex_atan_im_error_bounds,
     ulpgrad::fp64::complex_atan_im_error_bounds_count, ulpgrad::fp64::complex_atan_im_max_ulp,
     1},
    {"complex_sinh", ulpgrad::fp64::complex_sinh_re_error_bounds,
     ulpgrad::fp64::complex_sinh_re_error_bounds_count, ulpgrad::fp64::complex_sinh_re_max_ulp,
     0},
    {"complex_sinh", ulpgrad::fp64::complex_sinh_im_error_bounds,
     ulpgrad::fp64::complex_sinh_im_error_bounds_count, ulpgrad::fp64::complex_sinh_im_max_ulp,
     1},
    {"complex_cosh", ulpgrad::fp64::complex_cosh_re_error_bounds,
     ulpgrad::fp64::complex_cosh_re_error_bounds_count, ulpgrad::fp64::complex_cosh_re_max_ulp,
     0},
    {"complex_cosh", ulpgrad::fp64::complex_cosh_im_error_bounds,
     ulpgrad::fp64::complex_cosh_im_error_bounds_count, ulpgrad::fp64::complex_cosh_im_max_ulp,
     1},
    {"complex_tanh", ulpgrad::fp64::complex_tanh_re_error_bounds,
     ulpgrad::fp64::complex_tanh_re_error_bounds_count, ulpgrad::fp64::complex_tanh_re_max_ulp,
     0},
    {"complex_tanh", ulpgrad::fp64::complex_tanh_im_error_bounds,
     ulpgrad::fp64::complex_tanh_im_error_bounds_count, ulpgrad::fp64::complex_tanh_im_max_ulp,
     1},
    {"complex_asinh", ulpgrad::fp64::complex_asinh_re_error_bounds,
     ulpgrad::fp64::complex_asinh_re_error_bounds_count, ulpgrad::fp64::complex_asinh_re_max_ulp,
     0},
    {"complex_asinh", ulpgrad::fp64::complex_asinh_im_error_bounds,
     ulpgrad::fp64::complex_asinh_im_error_bounds_count, ulpgrad::fp64::complex_asinh_im_max_ulp,
     1},
    {"complex_acosh", ulpgrad::fp64::complex_acosh_re_error_bounds,
     ulpgrad::fp64::complex_acosh_re_error_bounds_count, ulpgrad::fp64::complex_acosh_re_max_ulp,
     0},
    {"complex_acosh", ulpgrad::fp64::complex_acosh_im_error_bounds,
     ulpgrad::fp64::complex_acosh_im_error_bounds_count, ulpgrad::fp64::complex_acosh_im_max_ulp,
     1},
    {"complex_atanh", ulpgrad::fp64::complex_atanh_re_error_bounds,
     ulpgrad::fp64::complex_atanh_re_error_bounds_count, ulpgrad::fp64::complex_atanh_re_max_ulp,
     0},
    {"complex_atanh", ulpgrad::fp64::complex_atanh_im_error_bounds,
     ulpgrad::fp64::complex_atanh_im_error_bounds_count, ulpgrad::fp64::complex_atanh_im_max_ulp,
     1},
};

struct ExactFunction {
    const char* name;
    const ulpgrad::fp64::ExactBound* bounds;
    int count;
    int max_mismatches;
};

constexpr ExactFunction kExactFunctions[] = {
    {"isnan", ulpgrad::fp64::isnan_exact_bounds, ulpgrad::fp64::isnan_exact_bounds_count,
     ulpgrad::fp64::isnan_max_mismatches},
    {"isinf", ulpgrad::fp64::isinf_exact_bounds, ulpgrad::fp64::isinf_exact_bounds_count,
     ulpgrad::fp64::isinf_max_mismatches},
    {"isfinite", ulpgrad::fp64::isfinite_exact_bounds, ulpgrad::fp64::isfinite_exact_bounds_count,
     ulpgrad::fp64::isfinite_max_mismatches},
    {"lround", ulpgrad::fp64::lround_exact_bounds, ulpgrad::fp64::lround_exact_bounds_count,
     ulpgrad::fp64::lround_max_mismatches},
    {"llround", ulpgrad::fp64::llround_exact_bounds, ulpgrad::fp64::llround_exact_bounds_count,
     ulpgrad::fp64::llround_max_mismatches},
    {"complex_eq", ulpgrad::fp64::complex_eq_exact_bounds,
     ulpgrad::fp64::complex_eq_exact_bounds_count, ulpgrad::fp64::complex_eq_max_mismatches},
    {"complex_ne", ulpgrad::fp64::complex_ne_exact_bounds,
     ulpgrad::fp64::complex_ne_exact_bounds_count, ulpgrad::fp64::complex_ne_max_mismatches},
};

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

void expect_exact_matches(const ParsedFunction& parsed, const ulpgrad::fp64::ExactBound* bounds,
                          int count, int declared_max_mismatches) {
    EXPECT_EQ(parsed.mismatches, declared_max_mismatches)
        << parsed.name
        << ": the declared exact fp64 bound and data/error-bounds-fp64.json disagree";
    ASSERT_EQ(static_cast<int>(parsed.buckets.size()), count)
        << parsed.name << ": bucket count differs from data/error-bounds-fp64.json";
    for (int i = 0; i < count; ++i) {
        EXPECT_EQ(parsed.buckets[i].range, bounds[i].range)
            << "fp64 " << parsed.name << " bucket " << i << ": range differs";
        EXPECT_EQ(parsed.buckets[i].mismatches, bounds[i].max_mismatches)
            << "fp64 " << parsed.name << " bucket " << bounds[i].range << ": mismatches differ";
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
    EXPECT_EQ(functions.size(), 103u);
    for (const UlpFunction& function : kUlpFunctions) {
        const ParsedFunction* parsed = find(functions, function.name, function.output);
        ASSERT_NE(parsed, nullptr) << "data/error-bounds-fp64.json has no " << function.name
                                   << " output " << function.output;
        EXPECT_EQ(parsed->output_type, "binary64") << function.name;
        EXPECT_EQ(parsed->buckets.size(), 8u) << function.name << " has no bucket table";
    }
    const ParsedFunction* sincos_first = find(functions, "sincos", 0);
    const ParsedFunction* sincos_second = find(functions, "sincos", 1);
    ASSERT_NE(sincos_first, nullptr) << "data/error-bounds-fp64.json has no sincos output 0";
    ASSERT_NE(sincos_second, nullptr) << "data/error-bounds-fp64.json has no sincos output 1";
    EXPECT_EQ(sincos_first->output_type, "binary64");
    EXPECT_EQ(sincos_second->output_type, "binary64");
    EXPECT_EQ(sincos_first->buckets.size(), 8u);
    EXPECT_EQ(sincos_second->buckets.size(), 8u);
    for (const ExactFunction& function : kExactFunctions) {
        const ParsedFunction* parsed = find(functions, function.name);
        ASSERT_NE(parsed, nullptr) << "data/error-bounds-fp64.json has no " << function.name
                                   << " entry";
        const std::string exact_name = function.name;
        const bool boolean_output = exact_name == "isnan" || exact_name == "isinf" ||
                                    exact_name == "isfinite" || exact_name == "complex_eq" ||
                                    exact_name == "complex_ne";
        EXPECT_EQ(parsed->output_type, boolean_output ? "bool" : "int64") << function.name;
        EXPECT_EQ(parsed->buckets.size(), 8u) << function.name << " has no bucket table";
    }
}

TEST(Fp64TableFreshness, EveryUlpBoundMatchesTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    for (const UlpFunction& function : kUlpFunctions) {
        const ParsedFunction* parsed = find(functions, function.name, function.output);
        ASSERT_NE(parsed, nullptr) << "data/error-bounds-fp64.json has no " << function.name
                                   << " output " << function.output;
        SCOPED_TRACE(std::string("fp64 ") + function.name + " output " +
                     std::to_string(function.output));
        expect_matches(*parsed, function.bounds, function.count, function.max_ulp);
    }
    const ParsedFunction* sincos_first = find(functions, "sincos", 0);
    const ParsedFunction* sincos_second = find(functions, "sincos", 1);
    ASSERT_NE(sincos_first, nullptr) << "data/error-bounds-fp64.json has no sincos output 0";
    ASSERT_NE(sincos_second, nullptr) << "data/error-bounds-fp64.json has no sincos output 1";
    SCOPED_TRACE("fp64 sincos output 0");
    expect_matches(*sincos_first, ulpgrad::fp64::sincos_out0_error_bounds,
                   ulpgrad::fp64::sincos_out0_error_bounds_count,
                   ulpgrad::fp64::sincos_out0_max_ulp);
    SCOPED_TRACE("fp64 sincos output 1");
    expect_matches(*sincos_second, ulpgrad::fp64::sincos_out1_error_bounds,
                   ulpgrad::fp64::sincos_out1_error_bounds_count,
                   ulpgrad::fp64::sincos_out1_max_ulp);
}

TEST(Fp64TableFreshness, EveryExactBoundMatchesTheMeasuredJson) {
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    for (const ExactFunction& function : kExactFunctions) {
        const ParsedFunction* parsed = find(functions, function.name);
        ASSERT_NE(parsed, nullptr) << "data/error-bounds-fp64.json has no " << function.name
                                   << " entry";
        SCOPED_TRACE(std::string("fp64 ") + function.name);
        expect_exact_matches(*parsed, function.bounds, function.count, function.max_mismatches);
    }
}

TEST(Fp64TableFreshness, TheTwoCompilersWereMeasuredOnTheSameSample) {
    // load_merged has already refused a short file; this catches the other half:
    // a bound that grew in one file while the sample stayed the same is fine, a
    // sample that changed under one compiler is not.
    std::string error;
    const std::vector<ParsedFunction> functions = load_merged(&error);
    ASSERT_TRUE(error.empty()) << error;
    for (const ParsedFunction& function : functions) {
        const bool exact = function.output_type == "bool" || function.output_type == "int64";
        // asin and acos live on [-1, 1] and acosh/atanh have a bounded or exclusive
        // domain: the buckets with no measured point are the domain, not a hole.
        const bool bounded_domain = function.name == "asin" || function.name == "acos" ||
                                    function.name == "acosh" || function.name == "atanh";
        EXPECT_EQ(function.buckets.size(), 8u) << function.name;
        for (const ulpgrad_json::ParsedBound& bucket : function.buckets) {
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

TEST(Fp64TableFreshness, NoFp64HeaderIsReachableFromTheFloat32Tree) {
    // The line is opt-in: a float32 header that included fp64 would make every
    // consumer of `ulpgrad/exp.h` compile binary64 code it never asked for.
    const std::string source = ULPGRAD_SOURCE_DIR;
    const char* headers[] = {"exp.h",  "fma.h",  "log.h",  "erf.h",  "gelu.h", "hyperbolic.h",
                             "hypot.h", "inverse_hyperbolic.h", "minmax.h", "pow.h", "predicates.h",
                             "remainder.h", "roots.h", "rounding.h", "rsqrt.h", "sigmoid.h",
                             "sign.h", "silu.h", "tanh.h", "trig.h", "inverse_trig.h",
                             "detail/pow_coefficients.h", "detail/pow32_coefficients.h",
                             "complex.h", "detail/complex_ops.h", "detail/complex_math.h"};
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

TEST(Fp64TableFreshness, ComplexFp64HeadersIncludeOnlyFp64AndStandard) {
    // The binary64 complex layer sits on config.h, the fp64 headers and cstdint
    // only: no float32 header and no <complex> reaches the opt-in line.
    const std::string source = ULPGRAD_SOURCE_DIR;
    const char* headers[] = {"include/ulpgrad/fp64/complex.h",
                             "include/ulpgrad/fp64/detail/complex_ops.h",
                             "include/ulpgrad/fp64/detail/complex_math.h"};
    for (const char* header : headers) {
        std::ifstream stream(source + "/" + header);
        ASSERT_TRUE(stream.good()) << "cannot open " << header;
        std::string line;
        while (std::getline(stream, line)) {
            const std::size_t include_at = line.find("#include");
            if (include_at == std::string::npos) {
                continue;
            }
            const std::size_t open = line.find('<', include_at);
            const std::size_t close = line.find('>', open == std::string::npos ? include_at : open);
            ASSERT_NE(open, std::string::npos) << header << ": " << line;
            ASSERT_NE(close, std::string::npos) << header << ": " << line;
            const std::string target = line.substr(open + 1, close - open - 1);
            const bool allowed = target == "ulpgrad/config.h" ||
                                 target.rfind("ulpgrad/fp64/", 0) == 0 || target == "cstdint";
            EXPECT_TRUE(allowed) << header << " includes " << target
                                 << ", which is not config.h, fp64/ or cstdint";
        }
    }
}
