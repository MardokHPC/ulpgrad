#include <ulpgrad/fp64/detail/fp64_bits.h>
#include <ulpgrad/fp64/tables64.h>
#include <ulpgrad/fp64/trig.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "measurement64.h"

namespace {

using ulpgrad::fp64::detail::bit_pattern_to_double;
using ulpgrad::fp64::detail::double_to_bit_pattern;
using ulpgrad::fp64::detail::ulp_distance64;
using ulpgrad_measure64::bucket_of;
using ulpgrad_measure64::is_nan_bits;

constexpr int kBucketCount = ulpgrad::fp64::sin_error_bounds_count;
static_assert(ulpgrad::fp64::cos_error_bounds_count == kBucketCount &&
                  ulpgrad::fp64::sincos_out0_error_bounds_count == kBucketCount &&
                  ulpgrad::fp64::sincos_out1_error_bounds_count == kBucketCount &&
                  ulpgrad::fp64::tan_error_bounds_count == kBucketCount,
              "the trig functions must be bucketed the same way");

struct Point {
    std::uint64_t input;
    std::uint64_t expected;
};

struct Stats {
    std::uint64_t max_ulp = 0;
    std::uint64_t worst_input = 0;
    long long measured = 0;
    long long exact = 0;
    long long nan_inputs = 0;
    long long nan_outputs = 0;
    long long nan_mismatches = 0;
    std::uint64_t bucket_max[kBucketCount] = {};
    long long bucket_points[kBucketCount] = {};
};

using Evaluator = void (*)(double, double*);

void eval_sin(double x, double* out) { out[0] = ulpgrad::fp64::sin(x); }
void eval_cos(double x, double* out) { out[0] = ulpgrad::fp64::cos(x); }
void eval_tan(double x, double* out) { out[0] = ulpgrad::fp64::tan(x); }
void eval_sincos_sine(double x, double* out) {
    double cosine = 0.0;
    ulpgrad::fp64::sincos(x, &out[0], &cosine);
}
void eval_sincos_cosine(double x, double* out) {
    double sine = 0.0;
    ulpgrad::fp64::sincos(x, &sine, &out[0]);
}

std::vector<Point> read_golden(const std::string& path, int output, int expected_outputs,
                               std::string* error) {
    ulpgrad_reference::File64 file;
    std::vector<Point> points;
    if (!ulpgrad_reference::read64(path, &file, error)) {
        return points;
    }
    if (file.arity != 1 || file.outputs != expected_outputs) {
        *error = path + " declares arity " + std::to_string(file.arity) + " and " +
                 std::to_string(file.outputs) + " outputs, this suite compares one input and " +
                 std::to_string(expected_outputs) + " outputs";
        return points;
    }
    points.reserve(file.rows());
    for (std::size_t row = 0; row < file.rows(); ++row) {
        points.push_back(Point{file.input(row, 0), file.output(row, output)});
    }
    return points;
}

Stats measure(const std::vector<Point>& points, Evaluator evaluate) {
    Stats stats;
    for (const Point& point : points) {
        const double x = bit_pattern_to_double(point.input);
        double got = 0.0;
        evaluate(x, &got);
        const std::uint64_t got_bits = double_to_bit_pattern(got);
        if (is_nan_bits(point.input) || is_nan_bits(point.expected)) {
            if (is_nan_bits(point.input)) {
                ++stats.nan_inputs;
            } else {
                ++stats.nan_outputs;
            }
            if (got_bits != point.expected) {
                ++stats.nan_mismatches;
            }
            continue;
        }
        const std::uint64_t distance =
            ulp_distance64(got, bit_pattern_to_double(point.expected));
        ++stats.measured;
        if (distance == 0ull) {
            ++stats.exact;
        }
        if (distance > stats.max_ulp) {
            stats.max_ulp = distance;
            stats.worst_input = point.input;
        }
        const int bucket = bucket_of(point.input & 0x7FFFFFFFFFFFFFFFull);
        ++stats.bucket_points[bucket];
        if (distance > stats.bucket_max[bucket]) {
            stats.bucket_max[bucket] = distance;
        }
    }
    return stats;
}

void check_golden(const char* name, const char* file_name, int output, int outputs,
                  Evaluator evaluate, const ulpgrad::fp64::ErrorBound* bounds,
                  int declared_max_ulp, long long expected_points, long long expected_nan_inputs,
                  long long expected_nan_outputs) {
    std::string error;
    const std::vector<Point> points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference64/" + file_name + ".csv",
                    output, outputs, &error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_FALSE(points.empty());

    const Stats stats = measure(points, evaluate);
    SCOPED_TRACE(std::string(name) + ", golden points " + std::to_string(points.size()));
    EXPECT_EQ(points.size(), static_cast<std::size_t>(expected_points));
    EXPECT_EQ(stats.nan_inputs, expected_nan_inputs);
    EXPECT_EQ(stats.nan_outputs, expected_nan_outputs);
    EXPECT_EQ(stats.nan_mismatches, 0);
    EXPECT_EQ(stats.measured + stats.nan_inputs + stats.nan_outputs,
              static_cast<long long>(points.size()));
    EXPECT_LE(stats.max_ulp, static_cast<std::uint64_t>(declared_max_ulp))
        << "worst input 0x" << std::hex << stats.worst_input << std::dec << ", measured "
        << stats.max_ulp << " ULP against a declared " << declared_max_ulp;
    EXPECT_GT(stats.measured, 5000);
    for (int bucket = 0; bucket < kBucketCount; ++bucket) {
        EXPECT_EQ(stats.bucket_points[bucket], bounds[bucket].points)
            << name << " bucket " << bounds[bucket].range;
        EXPECT_GT(bounds[bucket].points, 0) << name << " bucket " << bounds[bucket].range;
        EXPECT_LE(stats.bucket_max[bucket], static_cast<std::uint64_t>(bounds[bucket].max_ulp))
            << name << " bucket " << bounds[bucket].range;
    }
}

constexpr std::uint64_t kPosZero = 0x0000000000000000ull;
constexpr std::uint64_t kNegZero = 0x8000000000000000ull;
constexpr std::uint64_t kPosInf = 0x7FF0000000000000ull;
constexpr std::uint64_t kNegInf = 0xFFF0000000000000ull;
constexpr std::uint64_t kQuietNan = 0x7FF8000000000000ull;

double from_bits(std::uint64_t bits) { return bit_pattern_to_double(bits); }

std::uint64_t bits_of(double value) { return double_to_bit_pattern(value); }

void expect_bits(double actual, std::uint64_t expected) {
    EXPECT_EQ(bits_of(actual), expected)
        << "got 0x" << std::hex << bits_of(actual) << ", expected 0x" << expected << std::dec;
}

std::uint64_t next_random(std::uint64_t* state) {
    *state = *state * 6364136223846793005ull + 1442695040888963407ull;
    return *state;
}

}  // namespace

TEST(Fp64Trig, SinGoldenReferenceWithinDeclaredBoundAndBuckets) {
    check_golden("sin", "sin", 0, 1, &eval_sin, ulpgrad::fp64::sin_error_bounds,
                 ulpgrad::fp64::sin_max_ulp, 13482, 17, 4);
    EXPECT_EQ(ulpgrad::fp64::sin_max_ulp, 1);
}

TEST(Fp64Trig, CosGoldenReferenceWithinDeclaredBoundAndBuckets) {
    check_golden("cos", "cos", 0, 1, &eval_cos, ulpgrad::fp64::cos_error_bounds,
                 ulpgrad::fp64::cos_max_ulp, 13482, 17, 4);
    EXPECT_EQ(ulpgrad::fp64::cos_max_ulp, 1);
}

TEST(Fp64Trig, SinCosGoldenReferenceBothOutputsWithinBound) {
    check_golden("sincos[0]", "sincos", 0, 2, &eval_sincos_sine,
                 ulpgrad::fp64::sincos_out0_error_bounds, ulpgrad::fp64::sincos_out0_max_ulp,
                 13482, 17, 4);
    check_golden("sincos[1]", "sincos", 1, 2, &eval_sincos_cosine,
                 ulpgrad::fp64::sincos_out1_error_bounds, ulpgrad::fp64::sincos_out1_max_ulp,
                 13482, 17, 4);
    EXPECT_EQ(ulpgrad::fp64::sincos_out0_max_ulp, 1);
    EXPECT_EQ(ulpgrad::fp64::sincos_out1_max_ulp, 1);
}

TEST(Fp64Trig, TanGoldenReferenceWithinDeclaredBoundAndBuckets) {
    check_golden("tan", "tan", 0, 1, &eval_tan, ulpgrad::fp64::tan_error_bounds,
                 ulpgrad::fp64::tan_max_ulp, 13482, 17, 4);
    EXPECT_EQ(ulpgrad::fp64::tan_max_ulp, 3);
}

TEST(Fp64Trig, SinCosReturnsTheSameBitsAsSinAndCos) {
    std::string error;
    const std::vector<Point> sine_points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference64/sincos.csv", 0, 2, &error);
    ASSERT_TRUE(error.empty()) << error;
    const std::vector<Point> cosine_points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference64/sincos.csv", 1, 2, &error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_EQ(sine_points.size(), cosine_points.size());
    for (std::size_t i = 0; i < sine_points.size(); ++i) {
        const double x = bit_pattern_to_double(sine_points[i].input);
        double s = 0.0;
        double c = 0.0;
        ulpgrad::fp64::sincos(x, &s, &c);
        expect_bits(s, bits_of(ulpgrad::fp64::sin(x)));
        expect_bits(c, bits_of(ulpgrad::fp64::cos(x)));
    }
    std::uint64_t state = 0x5EED1234CAFEF00Dull;
    for (int i = 0; i < 4000; ++i) {
        const std::uint64_t bits = next_random(&state);
        const double x = from_bits(bits);
        double s = 0.0;
        double c = 0.0;
        ulpgrad::fp64::sincos(x, &s, &c);
        expect_bits(s, bits_of(ulpgrad::fp64::sin(x)));
        expect_bits(c, bits_of(ulpgrad::fp64::cos(x)));
    }
}

TEST(Fp64Trig, SpecialValuesPayloadsAndSmallArguments) {
    expect_bits(ulpgrad::fp64::sin(from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::fp64::sin(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::cos(from_bits(kPosZero)), bits_of(1.0));
    expect_bits(ulpgrad::fp64::cos(from_bits(kNegZero)), bits_of(1.0));
    expect_bits(ulpgrad::fp64::tan(from_bits(kPosZero)), kPosZero);
    expect_bits(ulpgrad::fp64::tan(from_bits(kNegZero)), kNegZero);
    expect_bits(ulpgrad::fp64::sin(from_bits(kPosInf)), kQuietNan);
    expect_bits(ulpgrad::fp64::sin(from_bits(kNegInf)), kQuietNan);
    expect_bits(ulpgrad::fp64::cos(from_bits(kPosInf)), kQuietNan);
    expect_bits(ulpgrad::fp64::cos(from_bits(kNegInf)), kQuietNan);
    expect_bits(ulpgrad::fp64::tan(from_bits(kPosInf)), kQuietNan);
    expect_bits(ulpgrad::fp64::tan(from_bits(kNegInf)), kQuietNan);
    expect_bits(ulpgrad::fp64::sin(from_bits(0x7FF8000000000001ull)), 0x7FF8000000000001ull);
    expect_bits(ulpgrad::fp64::cos(from_bits(0xFFF123456789ABCDull)), 0xFFF123456789ABCDull);
    expect_bits(ulpgrad::fp64::tan(from_bits(0x7FF0000000000001ull)), 0x7FF0000000000001ull);
    double s = 0.0;
    double c = 0.0;
    ulpgrad::fp64::sincos(from_bits(0xFFF123456789ABCDull), &s, &c);
    expect_bits(s, 0xFFF123456789ABCDull);
    expect_bits(c, 0xFFF123456789ABCDull);
    ulpgrad::fp64::sincos(from_bits(kNegInf), &s, &c);
    expect_bits(s, kQuietNan);
    expect_bits(c, kQuietNan);

    // |x| < 2^-27: sin x = x, cos x = 1, tan x = x exactly.
    const double small = std::ldexp(1.0, -40);
    expect_bits(ulpgrad::fp64::sin(small), bits_of(small));
    expect_bits(ulpgrad::fp64::sin(-small), bits_of(-small));
    expect_bits(ulpgrad::fp64::cos(small), bits_of(1.0));
    expect_bits(ulpgrad::fp64::tan(small), bits_of(small));
    expect_bits(ulpgrad::fp64::sin(from_bits(1ull)), 1ull);
    expect_bits(ulpgrad::fp64::cos(from_bits(1ull)), bits_of(1.0));
}

TEST(Fp64Trig, OddAndEvenSymmetry) {
    const double values[] = {0.25, 1.0, 3.0, 12345.678, 1.0e9, -2.5};
    for (const double x : values) {
        expect_bits(ulpgrad::fp64::sin(-x), bits_of(ulpgrad::fp64::sin(x)) ^ 0x8000000000000000ull);
        expect_bits(ulpgrad::fp64::cos(-x), bits_of(ulpgrad::fp64::cos(x)));
        expect_bits(ulpgrad::fp64::tan(-x), bits_of(ulpgrad::fp64::tan(x)) ^ 0x8000000000000000ull);
    }
}

TEST(Fp64Trig, TanIsSinOverCosBitForBit) {
    std::string error;
    const std::vector<Point> points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference64/tan.csv", 0, 1, &error);
    ASSERT_TRUE(error.empty()) << error;
    for (std::size_t i = 0; i < points.size(); i += 7) {
        const double x = bit_pattern_to_double(points[i].input);
        const double sine = ulpgrad::fp64::sin(x);
        const double cosine = ulpgrad::fp64::cos(x);
        if (cosine == 0.0 || std::isnan(sine) || std::isnan(cosine)) {
            continue;
        }
        expect_bits(ulpgrad::fp64::tan(x), bits_of(sine / cosine));
    }
}
