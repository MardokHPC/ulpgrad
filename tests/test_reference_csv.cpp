// The golden reference format and the measurement built on it.
//
// M6 gave the harness the two numbers trig needs before trig exists: how many
// arguments a point carries and how many results it has; schema 4 adds the type
// of each result. The fixtures and the refusal cases live here rather than in
// tests/test_exp.cpp: a path only a future function would call is a path nobody
// has run.
//
// What is checked:
//
//   * every committed golden file (80) parses, with the arity, output count and
//     output types it says it has, and its declared point count matches its
//     records;
//   * the reader refuses the ways a file would lie: no schema line, an old schema
//     number, an arity past the limit, a column list that disagrees with the
//     counts or with the declared output types, a missing or unknown output type,
//     a bool that is not 0 or 1, an int64 past 16 digits, a record with the wrong
//     number of fields, a point count that does not match, an unknown or duplicate
//     header field;
//   * a two-argument, two-result file reads back in order (tests/data/pair.csv);
//   * the measurement counts each output separately and sees one ULP of damage --
//     the mutation control: without it, a measurement that returned zero for
//     everything would pass every other test in this file.
//
// The fixture is `y0 = x0 + x1`, `y1 = x0 * x1` on points where both are exact in
// float32; it is not a library function and no bound is declared for it.

#include "measurement.h"
#include "measurement64.h"
#include "reference_csv.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace {

// The thirteen files of the FTZ sample, by stem: the same list
// tests/test_table_freshness.cpp and tools/check_release.py use for 112,813.
constexpr const char* kFunctions[] = {
    "erf", "erfc", "exp", "exp2", "expm1", "gelu_tanh", "log",
    "log1p", "log2", "rsqrt", "sigmoid", "silu", "tanh",
};

// Every committed golden file, with the shape it must declare: 80 functions,
// including the two- and three-argument files, the two-output sincos, the three
// bool predicates, the two int64 rounding functions and the thirty-three complex
// files (four-argument binary operators, bool equality, four-output complex sincos).
struct GoldenShape {
    const char* name;
    int arity;
    int outputs;
    ulpgrad_reference::OutputType output_type = ulpgrad_reference::OutputType::kBinary32;
};

constexpr GoldenShape kCommittedFiles[] = {
    {"abs", 1, 1},       {"acos", 1, 1},     {"acosh", 1, 1},     {"asin", 1, 1},
    {"asinh", 1, 1},     {"atan", 1, 1},     {"atan2", 2, 1},     {"atanh", 1, 1},
    {"cbrt", 1, 1},      {"ceil", 1, 1},     {"copysign", 2, 1},  {"cos", 1, 1},
    {"cosh", 1, 1},      {"erf", 1, 1},      {"erfc", 1, 1},      {"exp", 1, 1},
    {"exp2", 1, 1},      {"expm1", 1, 1},    {"floor", 1, 1},     {"fma", 3, 1},
    {"fmod", 2, 1},      {"gelu_tanh", 1, 1}, {"hypot", 2, 1},
    {"isfinite", 1, 1, ulpgrad_reference::OutputType::kBool},
    {"isinf", 1, 1, ulpgrad_reference::OutputType::kBool},
    {"isnan", 1, 1, ulpgrad_reference::OutputType::kBool},
    {"log", 1, 1},       {"log10", 1, 1},    {"log1p", 1, 1},     {"log2", 1, 1},
    {"lround", 1, 1, ulpgrad_reference::OutputType::kInt64},
    {"llround", 1, 1, ulpgrad_reference::OutputType::kInt64},
    {"max", 2, 1},       {"min", 2, 1},      {"pow", 2, 1},       {"remainder", 2, 1},
    {"round", 1, 1},     {"rsqrt", 1, 1},    {"sigmoid", 1, 1},   {"silu", 1, 1},
    {"sin", 1, 1},       {"sincos", 1, 2},   {"sinh", 1, 1},      {"sqrt", 1, 1},
    {"tan", 1, 1},       {"tanh", 1, 1},     {"trunc", 1, 1},
    {"complex_abs", 2, 1},
    {"complex_acos", 2, 2},
    {"complex_acosh", 2, 2},
    {"complex_add", 4, 2},
    {"complex_arg", 2, 1},
    {"complex_asin", 2, 2},
    {"complex_asinh", 2, 2},
    {"complex_atan", 2, 2},
    {"complex_atanh", 2, 2},
    {"complex_conj", 2, 2},
    {"complex_cos", 2, 2},
    {"complex_cosh", 2, 2},
    {"complex_div", 4, 2},
    {"complex_eq", 4, 1, ulpgrad_reference::OutputType::kBool},
    {"complex_exp", 2, 2},
    {"complex_log", 2, 2},
    {"complex_log10", 2, 2},
    {"complex_log2", 2, 2},
    {"complex_mul", 4, 2},
    {"complex_ne", 4, 1, ulpgrad_reference::OutputType::kBool},
    {"complex_neg", 2, 2},
    {"complex_norm", 2, 1},
    {"complex_polar", 2, 2},
    {"complex_pow", 4, 2},
    {"complex_proj", 2, 2},
    {"complex_rsqrt", 2, 2},
    {"complex_sin", 2, 2},
    {"complex_sincos", 2, 4},
    {"complex_sinh", 2, 2},
    {"complex_sqrt", 2, 2},
    {"complex_sub", 4, 2},
    {"complex_tan", 2, 2},
    {"complex_tanh", 2, 2},
};

static_assert(sizeof kCommittedFiles / sizeof kCommittedFiles[0] == 80,
              "every committed golden file has a shape entry");

// Every committed fp64 golden file: 72 functions, schema 4 with 16 hex digits
// per field, including the three bool predicates, the two int64 rounding
// functions, the two-output sincos, the thirteen complex C1 files and the
// twenty complex analytic files (two-, four-argument and four-output shapes).
constexpr GoldenShape kCommittedFp64Files[] = {
    {"abs", 1, 1}, {"acos", 1, 1}, {"acosh", 1, 1}, {"asin", 1, 1}, {"asinh", 1, 1},
    {"atan", 1, 1}, {"atan2", 2, 1}, {"atanh", 1, 1}, {"cbrt", 1, 1}, {"ceil", 1, 1},
    {"copysign", 2, 1}, {"cos", 1, 1}, {"cosh", 1, 1}, {"erf", 1, 1}, {"exp", 1, 1},
    {"floor", 1, 1}, {"fma", 3, 1}, {"fmod", 2, 1},
    {"isfinite", 1, 1, ulpgrad_reference::OutputType::kBool},
    {"isinf", 1, 1, ulpgrad_reference::OutputType::kBool},
    {"isnan", 1, 1, ulpgrad_reference::OutputType::kBool},
    {"llround", 1, 1, ulpgrad_reference::OutputType::kInt64},
    {"log", 1, 1}, {"log10", 1, 1}, {"log2", 1, 1},
    {"lround", 1, 1, ulpgrad_reference::OutputType::kInt64},
    {"max", 2, 1}, {"min", 2, 1}, {"pow", 2, 1}, {"remainder", 2, 1}, {"round", 1, 1},
    {"rsqrt", 1, 1}, {"sin", 1, 1}, {"sincos", 1, 2}, {"sinh", 1, 1}, {"sqrt", 1, 1},
    {"tan", 1, 1}, {"tanh", 1, 1}, {"trunc", 1, 1},
    {"complex_abs", 2, 1},
    {"complex_arg", 2, 1},
    {"complex_conj", 2, 2},
    {"complex_norm", 2, 1},
    {"complex_proj", 2, 2},
    {"complex_polar", 2, 2},
    {"complex_add", 4, 2},
    {"complex_sub", 4, 2},
    {"complex_neg", 2, 2},
    {"complex_mul", 4, 2},
    {"complex_div", 4, 2},
    {"complex_eq", 4, 1, ulpgrad_reference::OutputType::kBool},
    {"complex_ne", 4, 1, ulpgrad_reference::OutputType::kBool},
    {"complex_exp", 2, 2},
    {"complex_log", 2, 2},
    {"complex_log2", 2, 2},
    {"complex_log10", 2, 2},
    {"complex_sqrt", 2, 2},
    {"complex_rsqrt", 2, 2},
    {"complex_pow", 4, 2},
    {"complex_sin", 2, 2},
    {"complex_cos", 2, 2},
    {"complex_sincos", 2, 4},
    {"complex_tan", 2, 2},
    {"complex_asin", 2, 2},
    {"complex_acos", 2, 2},
    {"complex_atan", 2, 2},
    {"complex_sinh", 2, 2},
    {"complex_cosh", 2, 2},
    {"complex_tanh", 2, 2},
    {"complex_asinh", 2, 2},
    {"complex_acosh", 2, 2},
    {"complex_atanh", 2, 2},
};

static_assert(sizeof kCommittedFp64Files / sizeof kCommittedFp64Files[0] == 72,
              "every committed fp64 golden file has a shape entry");

std::string golden_path(const char* name) {
    return std::string(ULPGRAD_TEST_DATA_DIR) + "/reference/" + name + ".csv";
}

std::string golden64_path(const char* name) {
    return std::string(ULPGRAD_TEST_DATA_DIR) + "/reference64/" + name + ".csv";
}

std::string typed64_path() {
    return std::string(ULPGRAD_SOURCE_DIR) + "/tests/data/typed64.csv";
}

std::string pair_path() { return std::string(ULPGRAD_SOURCE_DIR) + "/tests/data/pair.csv"; }
std::string triple_path() { return std::string(ULPGRAD_SOURCE_DIR) + "/tests/data/triple.csv"; }
std::string quad_path() { return std::string(ULPGRAD_SOURCE_DIR) + "/tests/data/quad.csv"; }

// The fixture's function, exact in float32 on every point it contains.
void evaluate_pair(const float* arguments, float* results) {
    results[0] = arguments[0] + arguments[1];
    results[1] = arguments[0] * arguments[1];
}

// The same function with one ULP added to the second result, and only to that one.
void evaluate_pair_damaged(const float* arguments, float* results) {
    results[0] = arguments[0] + arguments[1];
    results[1] = std::nextafter(arguments[0] * arguments[1], INFINITY);
}

bool parse_text(const std::string& text, ulpgrad_reference::File* file) {
    std::string error;
    const bool ok = ulpgrad_reference::parse(text, "inline", file, &error);
    EXPECT_TRUE(ok) << error;
    return ok;
}

std::string expect_parse_error(const std::string& text) {
    ulpgrad_reference::File file;
    std::string error;
    EXPECT_FALSE(ulpgrad_reference::parse(text, "inline", &file, &error));
    EXPECT_FALSE(error.empty()) << "the reader refused the file without saying why";
    return error;
}

long long bucket_points(const ulpgrad_measure::OutputResult& output) {
    long long total = 0;
    for (const ulpgrad_measure::Bucket& bucket : output.buckets) {
        total += bucket.points;
    }
    return total;
}

long long bucket_points64(const ulpgrad_measure64::OutputResult& output) {
    long long total = 0;
    for (const ulpgrad_measure64::Bucket& bucket : output.buckets) {
        total += bucket.points;
    }
    return total;
}

}  // namespace

// ----------------------------------------------------------------------------- //
// The committed files
// ----------------------------------------------------------------------------- //

TEST(ReferenceCsv, EveryCommittedGoldenFileParses) {
    for (const GoldenShape& shape : kCommittedFiles) {
        const std::string path = golden_path(shape.name);
        ulpgrad_reference::File file;
        std::string error;
        ASSERT_TRUE(ulpgrad_reference::read(path, &file, &error)) << error;
        EXPECT_EQ(file.schema, ulpgrad_reference::kSchema) << path;
        EXPECT_EQ(file.function, shape.name) << path;
        EXPECT_EQ(file.arity, shape.arity) << path;
        EXPECT_EQ(file.outputs, shape.outputs) << path;
        for (int o = 0; o < file.outputs; ++o) {
            EXPECT_EQ(file.output_type(o), shape.output_type)
                << path << " output " << o;
        }
        EXPECT_EQ(static_cast<long long>(file.rows()), file.declared_points) << path;
        EXPECT_GT(file.rows(), 1000u) << path << ": a sample that small is not the measurement";
        EXPECT_FALSE(file.reference.empty()) << path << " says nothing about its arithmetic";
        EXPECT_FALSE(file.seed.empty()) << path << " has no sample seed";
    }
}

TEST(ReferenceCsv, TheThirteenFilesStillHold112813Points) {
    // One number for the whole golden set, so a file that shrank (or was replaced
    // by a smaller sample) is visible without reading thirteen counts.
    long long total = 0;
    for (const char* name : kFunctions) {
        ulpgrad_reference::File file;
        std::string error;
        ASSERT_TRUE(ulpgrad_reference::read(golden_path(name), &file, &error)) << error;
        total += static_cast<long long>(file.rows());
    }
    EXPECT_EQ(total, 112813);
}

TEST(ReferenceCsv, EveryCommittedFp64GoldenFileParses) {
    for (const GoldenShape& shape : kCommittedFp64Files) {
        const std::string path = golden64_path(shape.name);
        ulpgrad_reference::File64 file;
        std::string error;
        ASSERT_TRUE(ulpgrad_reference::read64(path, &file, &error)) << error;
        EXPECT_EQ(file.schema, ulpgrad_reference::kSchema64) << path;
        EXPECT_EQ(ulpgrad_reference::kSchema64, 4) << "the fp64 files carry schema 4";
        EXPECT_EQ(file.function, shape.name) << path;
        EXPECT_EQ(file.arity, shape.arity) << path;
        EXPECT_EQ(file.outputs, shape.outputs) << path;
        for (int o = 0; o < file.outputs; ++o) {
            const ulpgrad_reference::OutputType expected =
                shape.output_type == ulpgrad_reference::OutputType::kBinary32
                    ? ulpgrad_reference::OutputType::kBinary64
                    : shape.output_type;
            EXPECT_EQ(file.output_type(o), expected) << path << " output " << o;
        }
        EXPECT_EQ(static_cast<long long>(file.rows()), file.declared_points) << path;
        EXPECT_GT(file.rows(), 5000u) << path << ": a sample that small is not the measurement";
        EXPECT_FALSE(file.reference.empty()) << path << " says nothing about its arithmetic";
        EXPECT_FALSE(file.seed.empty()) << path << " has no sample seed";
    }
}

TEST(ReferenceCsv, TheSeventyTwoFp64FilesHold1142821Points) {
    long long total = 0;
    for (const GoldenShape& shape : kCommittedFp64Files) {
        ulpgrad_reference::File64 file;
        std::string error;
        ASSERT_TRUE(ulpgrad_reference::read64(golden64_path(shape.name), &file, &error)) << error;
        total += static_cast<long long>(file.rows());
    }
    EXPECT_EQ(total, 1142821);
}

// ----------------------------------------------------------------------------- //
// What the reader refuses
// ----------------------------------------------------------------------------- //

TEST(ReferenceCsv, RefusesAFileWithoutTheSchemaLine) {
    // Schema 1 and 2 had no output_types: reading one as schema 4 would take a
    // column for the wrong kind of result.
    const std::string text =
        "# generated by experiments/m3_fit/gen_golden.py\n"
        "# function: exp\n"
        "# points: 1\n"
        "# columns: input_bits_hex,output_bits_hex\n"
        "3f800000,402df854\n";
    const std::string error = expect_parse_error(text);
    EXPECT_NE(error.find("schema"), std::string::npos) << error;
}

TEST(ReferenceCsv, RefusesAnArityPastTheLimit) {
    const std::string text =
        "# schema: 4\n"
        "# function: five\n"
        "# arity: 5\n"
        "# outputs: 1\n"
        "# output_types: binary32\n"
        "# points: 1\n"
        "# columns: input1_bits_hex,input2_bits_hex,input3_bits_hex,input4_bits_hex,"
        "input5_bits_hex,output1_bits_hex\n"
        "3f800000,3f800000,3f800000,3f800000,3f800000,40800000\n";
    const std::string error = expect_parse_error(text);
    EXPECT_NE(error.find("arity"), std::string::npos) << error;
}

TEST(ReferenceCsv, RefusesAnOutputsPastTheLimit) {
    const std::string text =
        "# schema: 4\n"
        "# function: five\n"
        "# arity: 1\n"
        "# outputs: 5\n"
        "# output_types: binary32,binary32,binary32,binary32,binary32\n"
        "# points: 1\n"
        "# columns: input1_bits_hex,output1_bits_hex,output2_bits_hex,output3_bits_hex,"
        "output4_bits_hex,output5_bits_hex\n"
        "3f800000,3f800000,3f800000,3f800000,3f800000,3f800000\n";
    const std::string error = expect_parse_error(text);
    EXPECT_NE(error.find("outputs"), std::string::npos) << error;
}

TEST(ReferenceCsv, RefusesColumnsThatDisagreeWithTheCounts) {
    // The column list is derived from arity and outputs; a file that keeps the old
    // one is a file written against the old schema.
    const std::string text =
        "# schema: 4\n"
        "# function: exp\n"
        "# arity: 1\n"
        "# outputs: 1\n"
        "# output_types: binary32\n"
        "# points: 1\n"
        "# columns: input_bits_hex,output_bits_hex\n"
        "3f800000,402df854\n";
    const std::string error = expect_parse_error(text);
    EXPECT_NE(error.find("columns"), std::string::npos) << error;
}

TEST(ReferenceCsv, RefusesARecordWithTooFewFields) {
    const std::string text =
        "# schema: 4\n"
        "# function: pair\n"
        "# arity: 2\n"
        "# outputs: 2\n"
        "# output_types: binary32,binary32\n"
        "# points: 1\n"
        "# columns: input1_bits_hex,input2_bits_hex,output1_bits_hex,output2_bits_hex\n"
        "3f800000,3f800000,40000000\n";
    const std::string error = expect_parse_error(text);
    EXPECT_NE(error.find("fields"), std::string::npos) << error;
}

TEST(ReferenceCsv, RefusesARecordWithTooManyFields) {
    const std::string text =
        "# schema: 4\n"
        "# function: exp\n"
        "# arity: 1\n"
        "# outputs: 1\n"
        "# output_types: binary32\n"
        "# points: 1\n"
        "# columns: input1_bits_hex,output1_bits_hex\n"
        "3f800000,402df854,00000000\n";
    const std::string error = expect_parse_error(text);
    EXPECT_NE(error.find("fields"), std::string::npos) << error;
}

TEST(ReferenceCsv, RefusesAPointCountThatDoesNotMatch) {
    // A truncated file is the failure a bound would silently absorb: the declared
    // count is the only thing that says how many points the sample has.
    const std::string text =
        "# schema: 4\n"
        "# function: exp\n"
        "# arity: 1\n"
        "# outputs: 1\n"
        "# output_types: binary32\n"
        "# points: 2\n"
        "# columns: input1_bits_hex,output1_bits_hex\n"
        "3f800000,402df854\n";
    const std::string error = expect_parse_error(text);
    EXPECT_NE(error.find("points"), std::string::npos) << error;
}

TEST(ReferenceCsv, RefusesAnUnknownHeaderField) {
    // An ignored field is a field that can lie: a typo such as `# output: 2` must
    // not be read as "no outputs declared, take one".
    const std::string text =
        "# schema: 4\n"
        "# function: exp\n"
        "# arity: 1\n"
        "# outputs: 1\n"
        "# output_types: binary32\n"
        "# output: 1\n"
        "# points: 1\n"
        "# columns: input1_bits_hex,output1_bits_hex\n"
        "3f800000,402df854\n";
    const std::string error = expect_parse_error(text);
    EXPECT_NE(error.find("output"), std::string::npos) << error;
}

// ----------------------------------------------------------------------------- //
// Schema 4: output types
// ----------------------------------------------------------------------------- //

TEST(ReferenceCsv, RefusesSchema2) {
    // The old schema had no `# output_types:`. Reading one as schema 4 would take
    // a result column for a type it never declared.
    const std::string text =
        "# schema: 2\n"
        "# function: exp\n"
        "# arity: 1\n"
        "# outputs: 1\n"
        "# points: 1\n"
        "# columns: input1_bits_hex,output1_bits_hex\n"
        "3f800000,402df854\n";
    const std::string error = expect_parse_error(text);
    EXPECT_NE(error.find("schema 4"), std::string::npos) << error;
}

TEST(ReferenceCsv, RequiresAnOutputTypesLine) {
    const std::string text =
        "# schema: 4\n"
        "# function: exp\n"
        "# arity: 1\n"
        "# outputs: 1\n"
        "# points: 1\n"
        "# columns: input1_bits_hex,output1_bits_hex\n"
        "3f800000,402df854\n";
    const std::string error = expect_parse_error(text);
    EXPECT_NE(error.find("output_types"), std::string::npos) << error;
}

TEST(ReferenceCsv, RefusesAnOutputTypesCountMismatch) {
    const std::string text =
        "# schema: 4\n"
        "# function: pair\n"
        "# arity: 2\n"
        "# outputs: 2\n"
        "# output_types: binary32\n"
        "# points: 1\n"
        "# columns: input1_bits_hex,input2_bits_hex,output1_bits_hex,output2_bits_hex\n"
        "3f800000,3f800000,40000000,40000000\n";
    const std::string error = expect_parse_error(text);
    EXPECT_NE(error.find("output_types"), std::string::npos) << error;
    EXPECT_NE(error.find("outputs is 2"), std::string::npos) << error;
}

TEST(ReferenceCsv, RefusesAnUnknownOutputType) {
    const std::string text =
        "# schema: 4\n"
        "# function: exp\n"
        "# arity: 1\n"
        "# outputs: 1\n"
        "# output_types: binary64\n"
        "# points: 1\n"
        "# columns: input1_bits_hex,output1_bits_hex\n"
        "3f800000,402df854\n";
    const std::string error = expect_parse_error(text);
    EXPECT_NE(error.find("unknown output type"), std::string::npos) << error;
    EXPECT_NE(error.find("binary64"), std::string::npos) << error;
}

TEST(ReferenceCsv, RefusesABoolOutputThatIsNotZeroOrOne) {
    const std::string text =
        "# schema: 4\n"
        "# function: predicate\n"
        "# arity: 1\n"
        "# outputs: 1\n"
        "# output_types: bool\n"
        "# points: 1\n"
        "# columns: input1_bits_hex,output1_bool_hex\n"
        "3f800000,2\n";
    const std::string error = expect_parse_error(text);
    EXPECT_NE(error.find("bool"), std::string::npos) << error;
}

TEST(ReferenceCsv, RefusesAnInt64OutputLongerThanSixteenDigits) {
    const std::string text =
        "# schema: 4\n"
        "# function: integer\n"
        "# arity: 1\n"
        "# outputs: 1\n"
        "# output_types: int64\n"
        "# points: 1\n"
        "# columns: input1_bits_hex,output1_int64_hex\n"
        "3f800000,10000000000000000\n";
    const std::string error = expect_parse_error(text);
    EXPECT_NE(error.find("int64"), std::string::npos) << error;
}

TEST(ReferenceCsv, RefusesColumnsThatIgnoreTheDeclaredOutputType) {
    const std::string text =
        "# schema: 4\n"
        "# function: predicate\n"
        "# arity: 1\n"
        "# outputs: 1\n"
        "# output_types: bool\n"
        "# points: 1\n"
        "# columns: input1_bits_hex,output1_bits_hex\n"
        "3f800000,1\n";
    const std::string error = expect_parse_error(text);
    EXPECT_NE(error.find("columns"), std::string::npos) << error;
}

TEST(ReferenceCsv, ReadsBoolAndInt64Outputs) {
    const std::string text =
        "# schema: 4\n"
        "# function: service\n"
        "# arity: 1\n"
        "# outputs: 2\n"
        "# output_types: bool,int64\n"
        "# points: 2\n"
        "# columns: input1_bits_hex,output1_bool_hex,output2_int64_hex\n"
        "3f800000,1,ffffffffffffffff\n"
        "40000000,0,7fffffffffffffff\n";
    ulpgrad_reference::File file;
    ASSERT_TRUE(parse_text(text, &file));
    EXPECT_EQ(file.output_type(0), ulpgrad_reference::OutputType::kBool);
    EXPECT_EQ(file.output_type(1), ulpgrad_reference::OutputType::kInt64);
    EXPECT_TRUE(file.output_bool(0, 0));
    EXPECT_FALSE(file.output_bool(1, 0));
    EXPECT_EQ(file.output_int64(0, 1), -1);
    EXPECT_EQ(file.output_int64(1, 1), INT64_MAX);
    EXPECT_EQ(file.output_raw(0, 1), 0xFFFFFFFFFFFFFFFFull);
    EXPECT_EQ(file.output_raw(1, 1), 0x7FFFFFFFFFFFFFFFull);
}

TEST(ReferenceCsv, ReadsMixedBinary32AndBoolOutputs) {
    const std::string text =
        "# schema: 4\n"
        "# function: mixed\n"
        "# arity: 1\n"
        "# outputs: 2\n"
        "# output_types: binary32,bool\n"
        "# points: 1\n"
        "# columns: input1_bits_hex,output1_bits_hex,output2_bool_hex\n"
        "3f800000,40490fdb,1\n";
    ulpgrad_reference::File file;
    ASSERT_TRUE(parse_text(text, &file));
    EXPECT_EQ(file.output_type(0), ulpgrad_reference::OutputType::kBinary32);
    EXPECT_EQ(file.output_type(1), ulpgrad_reference::OutputType::kBool);
    EXPECT_EQ(file.output_bits(0, 0), 0x40490FDBu);
    EXPECT_TRUE(file.output_bool(0, 1));
}

TEST(ReferenceCsv, RefusesSchema3InTheFloat64Reader) {
    const std::string text =
        "# schema: 3\n"
        "# function: binary64\n"
        "# arity: 1\n"
        "# outputs: 1\n"
        "# points: 1\n"
        "# columns: input1_bits_hex,output1_bits_hex\n"
        "3ff0000000000000,4000000000000000\n";
    ulpgrad_reference::File64 file;
    std::string error;
    EXPECT_FALSE(ulpgrad_reference::parse64(text, "inline", &file, &error));
    EXPECT_NE(error.find("schema 4"), std::string::npos) << error;
}

TEST(ReferenceCsv, ReadsBoolAndInt64Fp64Outputs) {
    const std::string text =
        "# schema: 4\n"
        "# function: service64\n"
        "# arity: 1\n"
        "# outputs: 2\n"
        "# output_types: bool,int64\n"
        "# points: 2\n"
        "# columns: input1_bits_hex,output1_bool_hex,output2_int64_hex\n"
        "3ff0000000000000,1,ffffffffffffffff\n"
        "7ff0000000000000,0,7fffffffffffffff\n";
    ulpgrad_reference::File64 file;
    std::string error;
    ASSERT_TRUE(ulpgrad_reference::parse64(text, "inline", &file, &error)) << error;
    EXPECT_EQ(file.schema, 4);
    EXPECT_EQ(file.output_type(0), ulpgrad_reference::OutputType::kBool);
    EXPECT_EQ(file.output_type(1), ulpgrad_reference::OutputType::kInt64);
    EXPECT_TRUE(file.output_bool(0, 0));
    EXPECT_FALSE(file.output_bool(1, 0));
    EXPECT_EQ(file.output_int64(0, 1), -1);
    EXPECT_EQ(file.output_int64(1, 1), INT64_MAX);
    EXPECT_EQ(file.output_raw(0, 1), 0xFFFFFFFFFFFFFFFFull);
    EXPECT_EQ(file.output_raw(1, 1), 0x7FFFFFFFFFFFFFFFull);
}

TEST(ReferenceCsv, RefusesBinary32InTheFloat64Reader) {
    const std::string text =
        "# schema: 4\n"
        "# function: binary64\n"
        "# arity: 1\n"
        "# outputs: 1\n"
        "# output_types: binary32\n"
        "# points: 1\n"
        "# columns: input1_bits_hex,output1_bits_hex\n"
        "3ff0000000000000,4000000000000000\n";
    ulpgrad_reference::File64 file;
    std::string error;
    EXPECT_FALSE(ulpgrad_reference::parse64(text, "inline", &file, &error));
    EXPECT_NE(error.find("unknown output type"), std::string::npos) << error;
    EXPECT_NE(error.find("binary32"), std::string::npos) << error;
}

TEST(ReferenceCsv, ReadsMixedBinary64AndBoolFp64Outputs) {
    const std::string text =
        "# schema: 4\n"
        "# function: mixed64\n"
        "# arity: 1\n"
        "# outputs: 2\n"
        "# output_types: binary64,bool\n"
        "# points: 1\n"
        "# columns: input1_bits_hex,output1_bits_hex,output2_bool_hex\n"
        "3ff0000000000000,400921fb54442d18,1\n";
    ulpgrad_reference::File64 file;
    std::string error;
    ASSERT_TRUE(ulpgrad_reference::parse64(text, "inline", &file, &error)) << error;
    EXPECT_EQ(file.output_type(0), ulpgrad_reference::OutputType::kBinary64);
    EXPECT_EQ(file.output_type(1), ulpgrad_reference::OutputType::kBool);
    EXPECT_EQ(file.output_bits(0, 0), 0x400921FB54442D18ull);
    EXPECT_TRUE(file.output_bool(0, 1));
}

TEST(ReferenceCsv, ReadsSchema4WithoutOutputTypesIsRefusedInBothReaders) {
    const std::string text =
        "# schema: 4\n"
        "# function: exp\n"
        "# arity: 1\n"
        "# outputs: 1\n"
        "# points: 1\n"
        "# columns: input1_bits_hex,output1_bits_hex\n"
        "3f800000,402df854\n";
    ulpgrad_reference::File file;
    std::string error;
    EXPECT_FALSE(ulpgrad_reference::parse(text, "inline", &file, &error));
    EXPECT_NE(error.find("output_types"), std::string::npos) << error;
}

TEST(ReferenceCsv, ReadsTheTypedFp64Fixture) {
    ulpgrad_reference::File64 file;
    std::string error;
    ASSERT_TRUE(ulpgrad_reference::read64(typed64_path(), &file, &error)) << error;
    EXPECT_EQ(file.function, "typed64");
    EXPECT_EQ(file.arity, 1);
    EXPECT_EQ(file.outputs, 2);
    EXPECT_EQ(file.output_type(0), ulpgrad_reference::OutputType::kBool);
    EXPECT_EQ(file.output_type(1), ulpgrad_reference::OutputType::kInt64);
    ASSERT_EQ(file.rows(), 8u);
    EXPECT_EQ(file.input(0, 0), 0x3FF0000000000000ull);
    EXPECT_FALSE(file.output_bool(0, 0));
    EXPECT_EQ(file.output_raw(0, 1), 0x3FF0000000000000ull);
    EXPECT_TRUE(file.output_bool(1, 0));
    EXPECT_EQ(file.output_int64(1, 1), static_cast<std::int64_t>(0xBFF0000000000000ull));
}

TEST(ReferenceCsv, RefusesSchema3InTheFloat32Reader) {
    const std::string text =
        "# schema: 3\n"
        "# function: exp\n"
        "# arity: 1\n"
        "# outputs: 1\n"
        "# points: 1\n"
        "# columns: input1_bits_hex,output1_bits_hex\n"
        "3ff0000000000000,4000000000000000\n";
    const std::string error = expect_parse_error(text);
    EXPECT_NE(error.find("schema 4"), std::string::npos) << error;
}

TEST(ReferenceCsv, RefusesMalformedOutputTypeLists) {
    struct Case {
        const char* list;
        const char* expected;
    };
    const Case cases[] = {
        {"binary32, binary32", "unknown output type"},
        {"binary32,", "unknown output type"},
        {",binary32", "unknown output type"},
        {"", "output_types is empty"},
    };
    for (const Case& item : cases) {
        const std::string text = std::string(
                                     "# schema: 4\n"
                                     "# function: exp\n"
                                     "# arity: 1\n"
                                     "# outputs: 1\n"
                                     "# output_types: ") +
                                 item.list +
                                 "\n"
                                 "# points: 1\n"
                                 "# columns: input1_bits_hex,output1_bits_hex\n"
                                 "3f800000,402df854\n";
        const std::string error = expect_parse_error(text);
        EXPECT_NE(error.find(item.expected), std::string::npos)
            << "list '" << item.list << "': " << error;
    }
}

TEST(ReferenceCsv, RefusesTooManyOutputTypes) {
    const std::string text =
        "# schema: 4\n"
        "# function: exp\n"
        "# arity: 1\n"
        "# outputs: 1\n"
        "# output_types: binary32,binary32\n"
        "# points: 1\n"
        "# columns: input1_bits_hex,output1_bits_hex\n"
        "3f800000,402df854\n";
    const std::string error = expect_parse_error(text);
    EXPECT_NE(error.find("output_types lists 2 types"), std::string::npos) << error;
    EXPECT_NE(error.find("outputs is 1"), std::string::npos) << error;
}

TEST(ReferenceCsv, RefusesADuplicateOutputTypesLine) {
    const std::string text =
        "# schema: 4\n"
        "# function: exp\n"
        "# arity: 1\n"
        "# outputs: 1\n"
        "# output_types: binary32\n"
        "# output_types: bool\n"
        "# points: 1\n"
        "# columns: input1_bits_hex,output1_bits_hex\n"
        "3f800000,402df854\n";
    const std::string error = expect_parse_error(text);
    EXPECT_NE(error.find("duplicate"), std::string::npos) << error;
    EXPECT_NE(error.find("output_types"), std::string::npos) << error;
}

TEST(ReferenceCsv, RefusesADuplicateFunctionLine) {
    const std::string text =
        "# schema: 4\n"
        "# function: exp\n"
        "# function: log\n"
        "# arity: 1\n"
        "# outputs: 1\n"
        "# output_types: binary32\n"
        "# points: 1\n"
        "# columns: input1_bits_hex,output1_bits_hex\n"
        "3f800000,402df854\n";
    const std::string error = expect_parse_error(text);
    EXPECT_NE(error.find("duplicate"), std::string::npos) << error;
    EXPECT_NE(error.find("function"), std::string::npos) << error;
}

TEST(ReferenceCsv, AcceptsOutputTypesBeforeOutputs) {
    const std::string text =
        "# schema: 4\n"
        "# output_types: bool\n"
        "# function: predicate\n"
        "# columns: input1_bits_hex,output1_bool_hex\n"
        "# outputs: 1\n"
        "# arity: 1\n"
        "# points: 1\n"
        "3f800000,1\n";
    ulpgrad_reference::File file;
    ASSERT_TRUE(parse_text(text, &file));
    EXPECT_EQ(file.output_type(0), ulpgrad_reference::OutputType::kBool);
    EXPECT_TRUE(file.output_bool(0, 0));
}

TEST(ReferenceCsv, RefusesAHeaderLineAfterTheFirstRecord) {
    const std::string text =
        "# schema: 4\n"
        "# function: exp\n"
        "# arity: 1\n"
        "# outputs: 1\n"
        "# output_types: binary32\n"
        "# points: 2\n"
        "# columns: input1_bits_hex,output1_bits_hex\n"
        "3f800000,402df854\n"
        "# seed: 0x00000000\n"
        "40000000,40300000\n";
    const std::string error = expect_parse_error(text);
    EXPECT_NE(error.find("header line after the first record"), std::string::npos) << error;
}

TEST(ReferenceCsv, RequiresOutputTypesEvenWithoutRecords) {
    const std::string text =
        "# schema: 4\n"
        "# function: exp\n"
        "# arity: 1\n"
        "# outputs: 1\n"
        "# points: 0\n"
        "# columns: input1_bits_hex,output1_bits_hex\n";
    const std::string error = expect_parse_error(text);
    EXPECT_NE(error.find("no '# output_types:' line"), std::string::npos) << error;
}

// ----------------------------------------------------------------------------- //
// Two arguments, two results
// ----------------------------------------------------------------------------- //

TEST(ReferenceCsv, ReadsTwoArgumentsAndTwoResults) {
    ulpgrad_reference::File file;
    std::string error;
    ASSERT_TRUE(ulpgrad_reference::read(pair_path(), &file, &error)) << error;
    EXPECT_EQ(file.arity, 2);
    EXPECT_EQ(file.outputs, 2);
    EXPECT_EQ(file.output_type(0), ulpgrad_reference::OutputType::kBinary32);
    EXPECT_EQ(file.output_type(1), ulpgrad_reference::OutputType::kBinary32);
    ASSERT_EQ(file.rows(), 6u);

    // The first record, column by column: 1.5 + 2.25 = 3.75 and 1.5 * 2.25 = 3.375,
    // both exact, so the ordering of the four columns is what this reads.
    EXPECT_EQ(file.input(0, 0), 0x3FC00000u);
    EXPECT_EQ(file.input(0, 1), 0x40100000u);
    EXPECT_EQ(file.output(0, 0), 0x40700000u);
    EXPECT_EQ(file.output(0, 1), 0x40580000u);

    // Signed zeros survive the round trip: 0 + -0 is +0 and 0 * -0 is -0, so the
    // reader is not reinterpreting a pattern as a number on the way through.
    EXPECT_EQ(file.input(2, 0), 0x00000000u);
    EXPECT_EQ(file.input(2, 1), 0x80000000u);
    EXPECT_EQ(file.output(2, 0), 0x00000000u);
    EXPECT_EQ(file.output(2, 1), 0x80000000u);
}

TEST(ReferenceCsv, ReadsFourArgumentsAndFourResults) {
    ulpgrad_reference::File file;
    std::string error;
    ASSERT_TRUE(ulpgrad_reference::read(quad_path(), &file, &error)) << error;
    EXPECT_EQ(file.arity, 4);
    EXPECT_EQ(file.outputs, 4);
    for (int o = 0; o < file.outputs; ++o) {
        EXPECT_EQ(file.output_type(o), ulpgrad_reference::OutputType::kBinary32);
    }
    ASSERT_EQ(file.rows(), 6u);
    EXPECT_EQ(file.input(0, 0), 0x3F800000u);
    EXPECT_EQ(file.input(0, 1), 0x40000000u);
    EXPECT_EQ(file.input(0, 2), 0x40400000u);
    EXPECT_EQ(file.input(0, 3), 0x3F000000u);
    EXPECT_EQ(file.output(0, 0), 0x40800000u);
    EXPECT_EQ(file.output(0, 1), 0x40200000u);
    EXPECT_EQ(file.output(0, 2), 0xC0000000u);
    EXPECT_EQ(file.output(0, 3), 0x3FC00000u);

    ulpgrad_measure::Result result;
    ulpgrad_measure::measure(
        file,
        [](const float* in, float* out) {
            out[0] = in[0] + in[2];
            out[1] = in[1] + in[3];
            out[2] = in[0] - in[2];
            out[3] = in[1] - in[3];
        },
        &result);
    EXPECT_EQ(result.arity, 4);
    EXPECT_EQ(result.outputs, 4);
    EXPECT_EQ(result.points, 6);
    for (int o = 0; o < 4; ++o) {
        EXPECT_EQ(result.output[o].max_ulp, 0u) << "output " << o;
        EXPECT_EQ(result.output[o].measured, 6) << "output " << o;
    }
}

TEST(ReferenceCsv, ReadsThreeArguments) {
    ulpgrad_reference::File file;
    std::string error;
    ASSERT_TRUE(ulpgrad_reference::read(triple_path(), &file, &error)) << error;
    EXPECT_EQ(file.arity, 3);
    EXPECT_EQ(file.outputs, 1);
    EXPECT_EQ(file.output_type(0), ulpgrad_reference::OutputType::kBinary32);
    ASSERT_EQ(file.rows(), 6u);

    EXPECT_EQ(file.input(0, 0), 0x3FC00000u);
    EXPECT_EQ(file.input(0, 1), 0x40100000u);
    EXPECT_EQ(file.input(0, 2), 0x40700000u);
    EXPECT_EQ(file.output(0, 0), 0x40F00000u);

    EXPECT_EQ(file.input(2, 0), 0x00000000u);
    EXPECT_EQ(file.input(2, 1), 0x80000000u);
    EXPECT_EQ(file.input(2, 2), 0x00000000u);
    EXPECT_EQ(file.output(2, 0), 0x00000000u);

    ulpgrad_measure::Result result;
    ulpgrad_measure::measure(
        file,
        [](const float* in, float* out) { out[0] = in[0] + in[1] + in[2]; }, &result);
    EXPECT_EQ(result.arity, 3);
    EXPECT_EQ(result.outputs, 1);
    EXPECT_EQ(result.points, 6);
    EXPECT_EQ(result.output[0].max_ulp, 0u);
    EXPECT_EQ(result.output[0].measured, 6);
    EXPECT_EQ(result.output[0].exact, 6);
}

TEST(Measurement, CountsEachOutputSeparately) {
    ulpgrad_reference::File file;
    std::string error;
    ASSERT_TRUE(ulpgrad_reference::read(pair_path(), &file, &error)) << error;

    ulpgrad_measure::Result result;
    ulpgrad_measure::measure(file, evaluate_pair, &result);

    ASSERT_EQ(result.arity, 2);
    ASSERT_EQ(result.outputs, 2);
    EXPECT_EQ(result.points, 6);
    EXPECT_EQ(result.nan_arguments, 0) << "the fixture holds no NaN: a bare sum's payload is the "
                                          "hardware's, and the two targets disagree about it";
    for (int output = 0; output < 2; ++output) {
        EXPECT_EQ(result.output[output].max_ulp, 0u)
            << "output " << output << " is exact in float32, so a nonzero distance is the harness";
        EXPECT_EQ(result.output[output].measured, 6) << "output " << output;
        EXPECT_EQ(result.output[output].nan_results, 0)
            << "output " << output << ": no reference result is a NaN here";
        EXPECT_EQ(result.output[output].nan_mismatches, 0) << "output " << output;
        EXPECT_EQ(result.output[output].exact, 6) << "output " << output;
        EXPECT_EQ(bucket_points(result.output[output]), 6) << "output " << output;
    }
}

TEST(Measurement, ComparesANaNArgumentBitForBitInEveryOutput) {
    // A NaN argument is not on the ULP scale, so every output is compared on the
    // patterns. The evaluator passes the argument through: no arithmetic, so this
    // measures the harness and not what the FPU does with a NaN.
    const std::string text =
        "# schema: 4\n"
        "# function: passthrough\n"
        "# arity: 1\n"
        "# outputs: 2\n"
        "# output_types: binary32,binary32\n"
        "# points: 1\n"
        "# columns: input1_bits_hex,output1_bits_hex,output2_bits_hex\n"
        "7fc00000,7fc00000,7fc00000\n";
    ulpgrad_reference::File file;
    ASSERT_TRUE(parse_text(text, &file));

    ulpgrad_measure::Result result;
    ulpgrad_measure::measure(
        file,
        [](const float* in, float* out) {
            out[0] = in[0];
            out[1] = in[0];
        },
        &result);

    EXPECT_EQ(result.nan_arguments, 1);
    for (int output = 0; output < 2; ++output) {
        EXPECT_EQ(result.output[output].measured, 0)
            << "output " << output << ": a NaN carries no ULP distance";
        EXPECT_EQ(result.output[output].nan_mismatches, 0) << "output " << output;
    }
}

TEST(Measurement, SeesOneUlpOfDamageInTheSecondOutput) {
    // The mutation control for the whole harness: an evaluator one ULP off in
    // output 1 must be reported as exactly one ULP there and as nothing in output
    // 0. A measurement that summed or reused one accumulator for both outputs
    // passes neither half of this.
    ulpgrad_reference::File file;
    std::string error;
    ASSERT_TRUE(ulpgrad_reference::read(pair_path(), &file, &error)) << error;

    ulpgrad_measure::Result result;
    ulpgrad_measure::measure(file, evaluate_pair_damaged, &result);

    EXPECT_EQ(result.output[0].max_ulp, 0u) << "output 0 was not touched";
    EXPECT_EQ(result.output[1].max_ulp, 1u) << "one ULP of damage must measure as one ULP";
    EXPECT_EQ(result.output[1].exact, 0) << "no point of output 1 is exact any more";
}

TEST(Measurement, BucketsByTheLargestArgument) {
    // A two-argument point is bucketed by the larger magnitude: here x0 is 1.0 and
    // x1 is 1000.0, so the point belongs to [64, inf) and not to [0, 1). The
    // expected result is exact, so only the bucket assignment is being read.
    const std::string text =
        "# schema: 4\n"
        "# function: sum\n"
        "# arity: 2\n"
        "# outputs: 1\n"
        "# output_types: binary32\n"
        "# points: 1\n"
        "# columns: input1_bits_hex,input2_bits_hex,output1_bits_hex\n"
        "3f800000,447a0000,447a4000\n";
    ulpgrad_reference::File file;
    ASSERT_TRUE(parse_text(text, &file));

    ulpgrad_measure::Result result;
    ulpgrad_measure::measure(file, evaluate_pair, &result);

    const ulpgrad_measure::OutputResult& output = result.output[0];
    EXPECT_EQ(output.max_ulp, 0u);
    ASSERT_EQ(output.buckets[ulpgrad_measure::kBucketCount - 1].points, 1);
    for (int bucket = 0; bucket + 1 < ulpgrad_measure::kBucketCount; ++bucket) {
        EXPECT_EQ(output.buckets[bucket].points, 0) << "bucket " << bucket;
    }
}

TEST(Measurement, ReadsBoolAndInt64OutputsRawAndCountsMismatches) {
    const std::string text =
        "# schema: 4\n"
        "# function: service\n"
        "# arity: 1\n"
        "# outputs: 2\n"
        "# output_types: bool,int64\n"
        "# points: 2\n"
        "# columns: input1_bits_hex,output1_bool_hex,output2_int64_hex\n"
        "3f800000,0,000000003f800000\n"
        "bf800000,1,ffffffffbf800000\n";
    ulpgrad_reference::File file;
    ASSERT_TRUE(parse_text(text, &file));

    ulpgrad_measure::Result result;
    ASSERT_TRUE(ulpgrad_measure::measure(
        file, nullptr,
        [](const float* in, std::uint64_t* out) {
            const std::uint32_t bits = ulpgrad::detail::float_to_bit_pattern(in[0]);
            const bool negative = (bits & 0x80000000u) != 0u;
            out[0] = negative ? 1u : 0u;
            out[1] = (negative ? 0xFFFFFFFF00000000ull : 0ull) | bits;
        },
        &result));
    EXPECT_EQ(result.points, 2);
    for (int o = 0; o < 2; ++o) {
        EXPECT_EQ(result.output[o].mismatches, 0) << "output " << o;
        EXPECT_EQ(result.output[o].measured, 0) << "output " << o;
        EXPECT_EQ(bucket_points(result.output[o]), 2) << "output " << o;
    }

    ulpgrad_measure::Result damaged;
    ASSERT_TRUE(ulpgrad_measure::measure(
        file, nullptr,
        [](const float* in, std::uint64_t* out) {
            const std::uint32_t bits = ulpgrad::detail::float_to_bit_pattern(in[0]);
            const bool negative = (bits & 0x80000000u) != 0u;
            out[0] = negative ? 0u : 1u;
            out[1] = (negative ? 0xFFFFFFFF00000000ull : 0ull) | bits;
        },
        &damaged));
    EXPECT_EQ(damaged.output[0].mismatches, 2);
    EXPECT_EQ(damaged.output[1].mismatches, 0);

    ulpgrad_measure::Result missing;
    EXPECT_FALSE(ulpgrad_measure::measure(file, nullptr, nullptr, &missing));
    EXPECT_FALSE(ulpgrad_measure::measure(file, nullptr, &missing));
}

TEST(Measurement64, ReadsBoolAndInt64OutputsRawAndCountsMismatches) {
    const std::string text =
        "# schema: 4\n"
        "# function: service64\n"
        "# arity: 2\n"
        "# outputs: 2\n"
        "# output_types: bool,int64\n"
        "# points: 2\n"
        "# columns: input1_bits_hex,input2_bits_hex,output1_bool_hex,output2_int64_hex\n"
        "3ff0000000000000,bff0000000000000,0,bff0000000000000\n"
        "bff0000000000000,3ff0000000000000,1,3ff0000000000000\n";
    ulpgrad_reference::File64 file;
    std::string error;
    ASSERT_TRUE(ulpgrad_reference::parse64(text, "inline", &file, &error)) << error;

    ulpgrad_measure64::Result result;
    ASSERT_TRUE(ulpgrad_measure64::measure(
        file, nullptr,
        [](const double* in, std::uint64_t* out) {
            const std::uint64_t first = ulpgrad::fp64::detail::double_to_bit_pattern(in[0]);
            const std::uint64_t second = ulpgrad::fp64::detail::double_to_bit_pattern(in[1]);
            out[0] = (first & 0x8000000000000000ull) != 0ull ? 1u : 0u;
            out[1] = second;
        },
        &result));
    EXPECT_EQ(result.points, 2);
    for (int o = 0; o < 2; ++o) {
        EXPECT_EQ(result.output[o].mismatches, 0) << "output " << o;
        EXPECT_EQ(result.output[o].measured, 0) << "output " << o;
        EXPECT_EQ(bucket_points64(result.output[o]), 2) << "output " << o;
    }

    ulpgrad_measure64::Result damaged;
    ASSERT_TRUE(ulpgrad_measure64::measure(
        file, nullptr,
        [](const double* in, std::uint64_t* out) {
            const std::uint64_t first = ulpgrad::fp64::detail::double_to_bit_pattern(in[0]);
            const std::uint64_t second = ulpgrad::fp64::detail::double_to_bit_pattern(in[1]);
            out[0] = (first & 0x8000000000000000ull) != 0ull ? 0u : 1u;
            out[1] = second;
        },
        &damaged));
    EXPECT_EQ(damaged.output[0].mismatches, 2);
    EXPECT_EQ(damaged.output[1].mismatches, 0);

    ulpgrad_measure64::Result missing;
    EXPECT_FALSE(ulpgrad_measure64::measure(file, nullptr, nullptr, &missing));
    ulpgrad_measure64::Result missing_binary;
    EXPECT_FALSE(ulpgrad_measure64::measure(file, nullptr, &missing_binary));
}
