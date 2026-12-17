// The golden reference format and the measurement built on it.
//
// M6 gave the harness the two numbers trig needs before trig exists: how many
// arguments a point carries and how many results it has. Neither is exercised by
// the 13 shipped functions, so the suites that own them are here rather than in
// tests/test_exp.cpp: a path only a future function would call is a path nobody
// has run.
//
// What is checked:
//
//   * every committed golden file parses, with the arity and output count it says
//     it has, and its declared point count matches its records -- the 13 functions
//     keep arity 1 and one output;
//   * the reader refuses the ways a file would lie: no schema line, an arity past
//     the limit, a column list that disagrees with the counts, a record with the
//     wrong number of fields, a point count that does not match, an unknown header
//     field;
//   * a two-argument, two-result file reads back in order (tests/data/pair.csv);
//   * the measurement counts each output separately and sees one ULP of damage --
//     the mutation control: without it, a measurement that returned zero for
//     everything would pass every other test in this file.
//
// The fixture is `y0 = x0 + x1`, `y1 = x0 * x1` on points where both are exact in
// float32; it is not a library function and no bound is declared for it.

#include "measurement.h"
#include "reference_csv.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace {

// The committed golden files, by stem. The same list tests/test_table_freshness.cpp
// uses: one entry per shipped function.
constexpr const char* kFunctions[] = {
    "erf", "erfc", "exp", "exp2", "expm1", "gelu_tanh", "log",
    "log1p", "log2", "rsqrt", "sigmoid", "silu", "tanh",
};

std::string golden_path(const char* name) {
    return std::string(ULPGRAD_TEST_DATA_DIR) + "/reference/" + name + ".csv";
}

std::string pair_path() { return std::string(ULPGRAD_SOURCE_DIR) + "/tests/data/pair.csv"; }
std::string triple_path() { return std::string(ULPGRAD_SOURCE_DIR) + "/tests/data/triple.csv"; }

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

}  // namespace

// ----------------------------------------------------------------------------- //
// The committed files
// ----------------------------------------------------------------------------- //

TEST(ReferenceCsv, EveryCommittedGoldenFileParses) {
    for (const char* name : kFunctions) {
        const std::string path = golden_path(name);
        ulpgrad_reference::File file;
        std::string error;
        ASSERT_TRUE(ulpgrad_reference::read(path, &file, &error)) << error;
        EXPECT_EQ(file.schema, 2) << path;
        EXPECT_EQ(file.function, name) << path;
        EXPECT_EQ(file.arity, 1) << path << " is not a one-argument function";
        EXPECT_EQ(file.outputs, 1) << path << " is not a one-result function";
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

// ----------------------------------------------------------------------------- //
// What the reader refuses
// ----------------------------------------------------------------------------- //

TEST(ReferenceCsv, RefusesAFileWithoutTheSchemaLine) {
    // Schema 1 had no arity and no outputs: reading it as schema 2 would take the
    // second column of a two-argument file as its result.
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
        "# schema: 2\n"
        "# function: quad\n"
        "# arity: 4\n"
        "# outputs: 1\n"
        "# points: 1\n"
        "# columns: input1_bits_hex,input2_bits_hex,input3_bits_hex,input4_bits_hex,"
        "output1_bits_hex\n"
        "3f800000,3f800000,3f800000,3f800000,40800000\n";
    const std::string error = expect_parse_error(text);
    EXPECT_NE(error.find("arity"), std::string::npos) << error;
}

TEST(ReferenceCsv, RefusesColumnsThatDisagreeWithTheCounts) {
    // The column list is derived from arity and outputs; a file that keeps the old
    // one is a file written against the old schema.
    const std::string text =
        "# schema: 2\n"
        "# function: exp\n"
        "# arity: 1\n"
        "# outputs: 1\n"
        "# points: 1\n"
        "# columns: input_bits_hex,output_bits_hex\n"
        "3f800000,402df854\n";
    const std::string error = expect_parse_error(text);
    EXPECT_NE(error.find("columns"), std::string::npos) << error;
}

TEST(ReferenceCsv, RefusesARecordWithTooFewFields) {
    const std::string text =
        "# schema: 2\n"
        "# function: pair\n"
        "# arity: 2\n"
        "# outputs: 2\n"
        "# points: 1\n"
        "# columns: input1_bits_hex,input2_bits_hex,output1_bits_hex,output2_bits_hex\n"
        "3f800000,3f800000,40000000\n";
    const std::string error = expect_parse_error(text);
    EXPECT_NE(error.find("fields"), std::string::npos) << error;
}

TEST(ReferenceCsv, RefusesARecordWithTooManyFields) {
    const std::string text =
        "# schema: 2\n"
        "# function: exp\n"
        "# arity: 1\n"
        "# outputs: 1\n"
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
        "# schema: 2\n"
        "# function: exp\n"
        "# arity: 1\n"
        "# outputs: 1\n"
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
        "# schema: 2\n"
        "# function: exp\n"
        "# arity: 1\n"
        "# output: 1\n"
        "# points: 1\n"
        "# columns: input1_bits_hex,output1_bits_hex\n"
        "3f800000,402df854\n";
    const std::string error = expect_parse_error(text);
    EXPECT_NE(error.find("output"), std::string::npos) << error;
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

TEST(ReferenceCsv, ReadsThreeArguments) {
    ulpgrad_reference::File file;
    std::string error;
    ASSERT_TRUE(ulpgrad_reference::read(triple_path(), &file, &error)) << error;
    EXPECT_EQ(file.arity, 3);
    EXPECT_EQ(file.outputs, 1);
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
        "# schema: 2\n"
        "# function: passthrough\n"
        "# arity: 1\n"
        "# outputs: 2\n"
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
        "# schema: 2\n"
        "# function: sum\n"
        "# arity: 2\n"
        "# outputs: 1\n"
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
