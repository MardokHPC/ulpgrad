// Complex binary64: the operators and functions of ulpgrad/fp64/complex.h
// against the committed golden files, the bit-level helpers, the special table
// and the PR #2788 division cases in binary64.
#include <ulpgrad/fp64/complex.h>
#include <ulpgrad/fp64/detail/fp64_bits.h>
#include <ulpgrad/fp64/tables64.h>

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include "measurement64.h"
#include "reference_csv.h"

namespace {

using ulpgrad::fp64::complex;
using ulpgrad::fp64::detail::bit_pattern_to_double;
using ulpgrad::fp64::detail::complex_div_ieee;
using ulpgrad::fp64::detail::complex_exponent_of;
using ulpgrad::fp64::detail::complex_product_ieee;
using ulpgrad::fp64::detail::complex_scale_value;
using ulpgrad::fp64::detail::complex_sum_ieee;
using ulpgrad::fp64::detail::double_to_bit_pattern;
using ulpgrad::fp64::detail::is_nan_bits;
using ulpgrad::fp64::detail::ulp_distance64;

constexpr std::uint64_t kPosZero = 0x0000000000000000ull;
constexpr std::uint64_t kNegZero = 0x8000000000000000ull;
constexpr std::uint64_t kPosInf = 0x7FF0000000000000ull;
constexpr std::uint64_t kNegInf = 0xFFF0000000000000ull;
constexpr std::uint64_t kQuietNan = 0x7FF8000000000000ull;
constexpr std::uint64_t kOne = 0x3FF0000000000000ull;
constexpr std::uint64_t kTwo = 0x4000000000000000ull;
constexpr std::uint64_t kThree = 0x4008000000000000ull;
constexpr std::uint64_t kMinSubnormal = 0x0000000000000001ull;
constexpr std::uint64_t kMinNormal = 0x0010000000000000ull;
constexpr std::uint64_t kMax = 0x7FEFFFFFFFFFFFFFull;
constexpr std::uint64_t kNegOne = 0xBFF0000000000000ull;
constexpr int kBucketCount = 8;

static_assert(sizeof(complex) == 16, "two binary64 components and no padding");
static_assert(std::is_standard_layout<complex>::value, "complex is an aggregate of two doubles");
static_assert(std::is_trivially_copyable<complex>::value, "complex is trivially copyable");
static_assert(noexcept(complex{0.0, 0.0} + complex{0.0, 0.0}), "operator+ cannot throw");
static_assert(noexcept(complex{0.0, 0.0} - complex{0.0, 0.0}), "operator- cannot throw");
static_assert(noexcept(-complex{0.0, 0.0}), "unary operator- cannot throw");
static_assert(noexcept(complex{0.0, 0.0} * complex{0.0, 0.0}), "operator* cannot throw");
static_assert(noexcept(complex{0.0, 0.0} / complex{0.0, 0.0}), "operator/ cannot throw");
static_assert(noexcept(complex{0.0, 0.0} == complex{0.0, 0.0}), "operator== cannot throw");
static_assert(noexcept(complex{0.0, 0.0} != complex{0.0, 0.0}), "operator!= cannot throw");
static_assert(noexcept(ulpgrad::fp64::abs(complex{0.0, 0.0})), "abs cannot throw");
static_assert(noexcept(ulpgrad::fp64::arg(complex{0.0, 0.0})), "arg cannot throw");
static_assert(noexcept(ulpgrad::fp64::conj(complex{0.0, 0.0})), "conj cannot throw");
static_assert(noexcept(ulpgrad::fp64::norm(complex{0.0, 0.0})), "norm cannot throw");
static_assert(noexcept(ulpgrad::fp64::proj(complex{0.0, 0.0})), "proj cannot throw");
static_assert(noexcept(ulpgrad::fp64::polar(0.0, 0.0)), "polar cannot throw");

double from_bits(std::uint64_t bits) { return bit_pattern_to_double(bits); }

std::uint64_t bits_of(double value) { return double_to_bit_pattern(value); }

std::uint64_t g_rng = 0x9E3779B97F4A7C15ull;

std::uint64_t next_u64() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return g_rng;
}

std::uint64_t random_finite_bits() {
    std::uint64_t b = next_u64();
    if ((b & 0x7FF0000000000000ull) == 0x7FF0000000000000ull) {
        b &= 0xFFEFFFFFFFFFFFFFull;  // exponent 0x7FF -> 0x7FE: finite
    }
    return b;
}

std::uint64_t random_subnormal_bits() {
    const std::uint64_t sign = next_u64() & 0x8000000000000000ull;
    const std::uint64_t magnitude = (next_u64() & 0x000FFFFFFFFFFFFFull) | 1ull;
    return sign | magnitude;
}

void expect_close_to_double(double got, double expected, const char* what) {
    SCOPED_TRACE(what);
    if (std::isnan(expected)) {
        EXPECT_TRUE(std::isnan(got));
        return;
    }
    if (std::isinf(expected)) {
        EXPECT_EQ(bits_of(got), bits_of(expected));
        return;
    }
    if (expected == 0.0) {
        EXPECT_LE(std::fabs(got), 1.0e-15);
        return;
    }
    EXPECT_LE(ulp_distance64(got, expected), 4ull)
        << "got " << got << " expected " << expected;
}

void expect_complex_close(complex got, std::complex<double> expected, const char* what) {
    SCOPED_TRACE(what);
    expect_close_to_double(got.re, expected.real(), what);
    expect_close_to_double(got.im, expected.imag(), what);
}

// ----------------------------------------------------------------------------- //
// Golden checks
// ----------------------------------------------------------------------------- //

using Eval = void (*)(const double*, double*);
using EvalExact = void (*)(const double*, std::uint64_t*);

void eval_complex_abs(const double* in, double* out) {
    out[0] = ulpgrad::fp64::abs(complex{in[0], in[1]});
}

void eval_complex_arg(const double* in, double* out) {
    out[0] = ulpgrad::fp64::arg(complex{in[0], in[1]});
}

void eval_complex_conj(const double* in, double* out) {
    const complex z = ulpgrad::fp64::conj(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_norm(const double* in, double* out) {
    out[0] = ulpgrad::fp64::norm(complex{in[0], in[1]});
}

void eval_complex_proj(const double* in, double* out) {
    const complex z = ulpgrad::fp64::proj(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_polar(const double* in, double* out) {
    const complex z = ulpgrad::fp64::polar(in[0], in[1]);
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_add(const double* in, double* out) {
    const complex z = complex{in[0], in[1]} + complex{in[2], in[3]};
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_sub(const double* in, double* out) {
    const complex z = complex{in[0], in[1]} - complex{in[2], in[3]};
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_neg(const double* in, double* out) {
    const complex z = -complex{in[0], in[1]};
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_mul(const double* in, double* out) {
    const complex z = complex{in[0], in[1]} * complex{in[2], in[3]};
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_div(const double* in, double* out) {
    const complex z = complex{in[0], in[1]} / complex{in[2], in[3]};
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_eq(const double* in, std::uint64_t* out) {
    out[0] = (complex{in[0], in[1]} == complex{in[2], in[3]}) ? 1u : 0u;
}

void eval_complex_ne(const double* in, std::uint64_t* out) {
    out[0] = (complex{in[0], in[1]} != complex{in[2], in[3]}) ? 1u : 0u;
}

struct Binary64Spec {
    int output;
    const ulpgrad::fp64::ErrorBound* buckets;
    int bucket_count;
    int declared;
    const char* label;
};

struct ExactSpec {
    int output;
    const ulpgrad::fp64::ExactBound* buckets;
    int bucket_count;
    int declared;
    const char* label;
};

struct Stats {
    std::uint64_t max_ulp = 0;
    long long measured = 0;
    long long nan_inputs = 0;
    long long nan_results = 0;
    long long nan_mismatches = 0;
    long long bucket_points[kBucketCount] = {};
    std::uint64_t bucket_max[kBucketCount] = {};
    long long bucket_mismatches[kBucketCount] = {};
};

void check_golden64(const char* name, int arity, int outputs, bool bool_outputs, Eval eval,
                    EvalExact eval_exact, const std::vector<Binary64Spec>& binary,
                    const std::vector<ExactSpec>& exact) {
    const std::string path = std::string(ULPGRAD_TEST_DATA_DIR) + "/reference64/" + name + ".csv";
    ulpgrad_reference::File64 file;
    std::string error;
    ASSERT_TRUE(ulpgrad_reference::read64(path, &file, &error)) << error;
    ASSERT_EQ(file.function, name);
    ASSERT_EQ(file.arity, arity);
    ASSERT_EQ(file.outputs, outputs);
    for (int o = 0; o < outputs; ++o) {
        EXPECT_EQ(file.output_type(o), bool_outputs ? ulpgrad_reference::OutputType::kBool
                                                    : ulpgrad_reference::OutputType::kBinary64);
    }
    std::vector<Stats> stats(static_cast<std::size_t>(outputs));
    std::vector<long long> mismatches(static_cast<std::size_t>(outputs), 0);
    const std::size_t rows = file.rows();
    for (std::size_t row = 0; row < rows; ++row) {
        double arguments[4] = {};
        bool argument_is_nan = false;
        std::uint64_t magnitude = 0ull;
        for (int a = 0; a < arity; ++a) {
            const std::uint64_t bits = file.input(row, a);
            arguments[a] = bit_pattern_to_double(bits);
            argument_is_nan = argument_is_nan || is_nan_bits(bits);
            const std::uint64_t absolute = bits & 0x7FFFFFFFFFFFFFFFull;
            if (absolute > magnitude) {
                magnitude = absolute;
            }
        }
        double results[4] = {};
        std::uint64_t exact_results[4] = {};
        if (eval != nullptr) {
            eval(arguments, results);
        }
        if (eval_exact != nullptr) {
            eval_exact(arguments, exact_results);
        }
        const int bucket = ulpgrad_measure64::bucket_of(magnitude);
        for (int o = 0; o < outputs; ++o) {
            Stats& s = stats[static_cast<std::size_t>(o)];
            if (bool_outputs) {
                ++s.bucket_points[bucket];
                if (exact_results[o] != file.output_raw(row, o)) {
                    ++mismatches[static_cast<std::size_t>(o)];
                    ++s.bucket_mismatches[bucket];
                }
                continue;
            }
            const std::uint64_t expected = file.output(row, o);
            const std::uint64_t got = double_to_bit_pattern(results[o]);
            if (argument_is_nan || is_nan_bits(expected) || is_nan_bits(got)) {
                if (argument_is_nan) {
                    ++s.nan_inputs;
                } else {
                    ++s.nan_results;
                }
                if (got != expected) {
                    ++s.nan_mismatches;
                }
                continue;
            }
            const std::uint64_t distance =
                ulp_distance64(bit_pattern_to_double(got), bit_pattern_to_double(expected));
            ++s.measured;
            if (distance > s.max_ulp) {
                s.max_ulp = distance;
            }
            ++s.bucket_points[bucket];
            if (distance > s.bucket_max[bucket]) {
                s.bucket_max[bucket] = distance;
            }
        }
    }
    for (const Binary64Spec& spec : binary) {
        SCOPED_TRACE(spec.label);
        const Stats& s = stats[static_cast<std::size_t>(spec.output)];
        EXPECT_EQ(s.nan_mismatches, 0) << "a NaN result must match the reference bits";
        EXPECT_EQ(s.measured, static_cast<long long>(rows) - s.nan_inputs - s.nan_results);
        EXPECT_GT(s.measured, 5000);
        EXPECT_LE(s.max_ulp, static_cast<std::uint64_t>(spec.declared))
            << "measured " << s.max_ulp << " ULP against declared "
            << static_cast<std::uint64_t>(spec.declared);
        ASSERT_EQ(spec.bucket_count, kBucketCount);
        for (int b = 0; b < kBucketCount; ++b) {
            EXPECT_EQ(s.bucket_points[b], spec.buckets[b].points)
                << "bucket " << spec.buckets[b].range
                << ": the test and tools/measure_bounds_fp64.cpp disagree on the sample";
            EXPECT_LE(s.bucket_max[b], static_cast<std::uint64_t>(spec.buckets[b].max_ulp))
                << "bucket " << spec.buckets[b].range << " measured " << s.bucket_max[b]
                << " ULP against declared " << spec.buckets[b].max_ulp;
        }
    }
    for (const ExactSpec& spec : exact) {
        SCOPED_TRACE(spec.label);
        const Stats& s = stats[static_cast<std::size_t>(spec.output)];
        EXPECT_EQ(mismatches[static_cast<std::size_t>(spec.output)], 0);
        EXPECT_LE(mismatches[static_cast<std::size_t>(spec.output)], spec.declared);
        ASSERT_EQ(spec.bucket_count, kBucketCount);
        for (int b = 0; b < kBucketCount; ++b) {
            EXPECT_EQ(s.bucket_points[b], spec.buckets[b].points) << "bucket " << b;
            EXPECT_LE(s.bucket_mismatches[b],
                      static_cast<long long>(spec.buckets[b].max_mismatches))
                << "bucket " << spec.buckets[b].range;
        }
    }
}

}  // namespace

// ----------------------------------------------------------------------------- //
// Type and contract
// ----------------------------------------------------------------------------- //

TEST(Fp64ComplexType, LayoutAndNoexceptContract) {
    const complex z{1.5, -2.5};
    EXPECT_EQ(z.re, 1.5);
    EXPECT_EQ(z.im, -2.5);
    EXPECT_EQ(bits_of(ulpgrad::fp64::abs(complex{3.0, 4.0})), 0x4014000000000000ull);
}

TEST(Fp64ComplexType, HeadersUseNoStdComplexAndOnlyFp64Includes) {
    const std::string source = ULPGRAD_SOURCE_DIR;
    const char* headers[] = {"include/ulpgrad/fp64/complex.h",
                             "include/ulpgrad/fp64/detail/complex_ops.h"};
    for (const char* header : headers) {
        std::ifstream stream(source + "/" + header);
        ASSERT_TRUE(stream.good()) << "cannot open " << header;
        std::string line;
        while (std::getline(stream, line)) {
            EXPECT_EQ(line.find("<complex>"), std::string::npos)
                << header << " mentions <complex>: " << line;
            EXPECT_EQ(line.find("std::complex"), std::string::npos)
                << header << " mentions std::complex: " << line;
            const std::size_t include_at = line.find("#include");
            if (include_at == std::string::npos) {
                continue;
            }
            const std::size_t open = line.find('<', include_at);
            const std::size_t close = line.find('>', open == std::string::npos ? include_at : open);
            ASSERT_NE(open, std::string::npos) << header << ": " << line;
            ASSERT_NE(close, std::string::npos) << header << ": " << line;
            const std::string target = line.substr(open + 1, close - open - 1);
            const bool ulpgrad_header = target == "ulpgrad/config.h" ||
                                        target.rfind("ulpgrad/fp64/", 0) == 0;
            const bool standard_header = target.find('/') == std::string::npos &&
                                         target != "complex" && target != "complex.h";
            EXPECT_TRUE(ulpgrad_header || standard_header)
                << header << " includes " << target
                << ", which is not config.h, fp64/ or a standard header";
        }
    }
}

// ----------------------------------------------------------------------------- //
// Golden reference
// ----------------------------------------------------------------------------- //

TEST(Fp64ComplexGolden, EveryFileMatchesDeclaredBound) {
    check_golden64(
        "complex_abs", 2, 1, false, eval_complex_abs, nullptr,
        {{0, ulpgrad::fp64::complex_abs_error_bounds,
          ulpgrad::fp64::complex_abs_error_bounds_count, ulpgrad::fp64::complex_abs_max_ulp,
          "complex_abs"}},
        {});
    check_golden64(
        "complex_arg", 2, 1, false, eval_complex_arg, nullptr,
        {{0, ulpgrad::fp64::complex_arg_error_bounds,
          ulpgrad::fp64::complex_arg_error_bounds_count, ulpgrad::fp64::complex_arg_max_ulp,
          "complex_arg"}},
        {});
    check_golden64(
        "complex_conj", 2, 2, false, eval_complex_conj, nullptr,
        {{0, ulpgrad::fp64::complex_conj_re_error_bounds,
          ulpgrad::fp64::complex_conj_re_error_bounds_count,
          ulpgrad::fp64::complex_conj_re_max_ulp, "complex_conj re"},
         {1, ulpgrad::fp64::complex_conj_im_error_bounds,
          ulpgrad::fp64::complex_conj_im_error_bounds_count,
          ulpgrad::fp64::complex_conj_im_max_ulp, "complex_conj im"}},
        {});
    check_golden64(
        "complex_norm", 2, 1, false, eval_complex_norm, nullptr,
        {{0, ulpgrad::fp64::complex_norm_error_bounds,
          ulpgrad::fp64::complex_norm_error_bounds_count, ulpgrad::fp64::complex_norm_max_ulp,
          "complex_norm"}},
        {});
    check_golden64(
        "complex_proj", 2, 2, false, eval_complex_proj, nullptr,
        {{0, ulpgrad::fp64::complex_proj_re_error_bounds,
          ulpgrad::fp64::complex_proj_re_error_bounds_count,
          ulpgrad::fp64::complex_proj_re_max_ulp, "complex_proj re"},
         {1, ulpgrad::fp64::complex_proj_im_error_bounds,
          ulpgrad::fp64::complex_proj_im_error_bounds_count,
          ulpgrad::fp64::complex_proj_im_max_ulp, "complex_proj im"}},
        {});
    check_golden64(
        "complex_polar", 2, 2, false, eval_complex_polar, nullptr,
        {{0, ulpgrad::fp64::complex_polar_re_error_bounds,
          ulpgrad::fp64::complex_polar_re_error_bounds_count,
          ulpgrad::fp64::complex_polar_re_max_ulp, "complex_polar re"},
         {1, ulpgrad::fp64::complex_polar_im_error_bounds,
          ulpgrad::fp64::complex_polar_im_error_bounds_count,
          ulpgrad::fp64::complex_polar_im_max_ulp, "complex_polar im"}},
        {});
    check_golden64(
        "complex_add", 4, 2, false, eval_complex_add, nullptr,
        {{0, ulpgrad::fp64::complex_add_re_error_bounds,
          ulpgrad::fp64::complex_add_re_error_bounds_count,
          ulpgrad::fp64::complex_add_re_max_ulp, "complex_add re"},
         {1, ulpgrad::fp64::complex_add_im_error_bounds,
          ulpgrad::fp64::complex_add_im_error_bounds_count,
          ulpgrad::fp64::complex_add_im_max_ulp, "complex_add im"}},
        {});
    check_golden64(
        "complex_sub", 4, 2, false, eval_complex_sub, nullptr,
        {{0, ulpgrad::fp64::complex_sub_re_error_bounds,
          ulpgrad::fp64::complex_sub_re_error_bounds_count,
          ulpgrad::fp64::complex_sub_re_max_ulp, "complex_sub re"},
         {1, ulpgrad::fp64::complex_sub_im_error_bounds,
          ulpgrad::fp64::complex_sub_im_error_bounds_count,
          ulpgrad::fp64::complex_sub_im_max_ulp, "complex_sub im"}},
        {});
    check_golden64(
        "complex_neg", 2, 2, false, eval_complex_neg, nullptr,
        {{0, ulpgrad::fp64::complex_neg_re_error_bounds,
          ulpgrad::fp64::complex_neg_re_error_bounds_count,
          ulpgrad::fp64::complex_neg_re_max_ulp, "complex_neg re"},
         {1, ulpgrad::fp64::complex_neg_im_error_bounds,
          ulpgrad::fp64::complex_neg_im_error_bounds_count,
          ulpgrad::fp64::complex_neg_im_max_ulp, "complex_neg im"}},
        {});
    check_golden64(
        "complex_mul", 4, 2, false, eval_complex_mul, nullptr,
        {{0, ulpgrad::fp64::complex_mul_re_error_bounds,
          ulpgrad::fp64::complex_mul_re_error_bounds_count,
          ulpgrad::fp64::complex_mul_re_max_ulp, "complex_mul re"},
         {1, ulpgrad::fp64::complex_mul_im_error_bounds,
          ulpgrad::fp64::complex_mul_im_error_bounds_count,
          ulpgrad::fp64::complex_mul_im_max_ulp, "complex_mul im"}},
        {});
    check_golden64(
        "complex_div", 4, 2, false, eval_complex_div, nullptr,
        {{0, ulpgrad::fp64::complex_div_re_error_bounds,
          ulpgrad::fp64::complex_div_re_error_bounds_count,
          ulpgrad::fp64::complex_div_re_max_ulp, "complex_div re"},
         {1, ulpgrad::fp64::complex_div_im_error_bounds,
          ulpgrad::fp64::complex_div_im_error_bounds_count,
          ulpgrad::fp64::complex_div_im_max_ulp, "complex_div im"}},
        {});
    check_golden64(
        "complex_eq", 4, 1, true, nullptr, eval_complex_eq, {},
        {{0, ulpgrad::fp64::complex_eq_exact_bounds,
          ulpgrad::fp64::complex_eq_exact_bounds_count,
          ulpgrad::fp64::complex_eq_max_mismatches, "complex_eq"}});
    check_golden64(
        "complex_ne", 4, 1, true, nullptr, eval_complex_ne, {},
        {{0, ulpgrad::fp64::complex_ne_exact_bounds,
          ulpgrad::fp64::complex_ne_exact_bounds_count,
          ulpgrad::fp64::complex_ne_max_mismatches, "complex_ne"}});
}

// ----------------------------------------------------------------------------- //
// Special table
// ----------------------------------------------------------------------------- //

TEST(Fp64ComplexOperators, SignedZerosFollowIeee) {
    const complex zpos{from_bits(kPosZero), from_bits(kPosZero)};
    const complex zneg{from_bits(kNegZero), from_bits(kNegZero)};
    complex r = zpos + zneg;
    EXPECT_EQ(bits_of(r.re), kPosZero);
    EXPECT_EQ(bits_of(r.im), kPosZero);
    r = zneg + zneg;
    EXPECT_EQ(bits_of(r.re), kNegZero);
    EXPECT_EQ(bits_of(r.im), kNegZero);
    r = zneg - zpos;
    EXPECT_EQ(bits_of(r.re), kNegZero);
    EXPECT_EQ(bits_of(r.im), kNegZero);
    r = zpos - zneg;
    EXPECT_EQ(bits_of(r.re), kPosZero);
    EXPECT_EQ(bits_of(r.im), kPosZero);
    r = -zneg;
    EXPECT_EQ(bits_of(r.re), kPosZero);
    EXPECT_EQ(bits_of(r.im), kPosZero);
    r = ulpgrad::fp64::conj(zneg);
    EXPECT_EQ(bits_of(r.re), kNegZero);
    EXPECT_EQ(bits_of(r.im), kPosZero);
    const complex m = complex{from_bits(kNegZero), from_bits(kPosZero)} *
                      complex{from_bits(kOne), from_bits(kPosZero)};
    EXPECT_EQ(bits_of(m.re), kNegZero);
    EXPECT_EQ(bits_of(m.im), kPosZero);
    const complex q = complex{from_bits(kNegZero), from_bits(kPosZero)} /
                      complex{from_bits(kOne), from_bits(kPosZero)};
    EXPECT_EQ(bits_of(q.re), kNegZero);
    EXPECT_EQ(bits_of(q.im), kPosZero);
    const complex q2 = complex{from_bits(kOne), from_bits(kPosZero)} /
                       complex{from_bits(kPosZero), from_bits(kOne)};
    EXPECT_EQ(bits_of(q2.re), kPosZero);
    EXPECT_EQ(bits_of(q2.im), kNegOne);
    const complex p1 = ulpgrad::fp64::polar(from_bits(kNegZero), from_bits(kPosZero));
    EXPECT_EQ(bits_of(p1.re), kNegZero);
    EXPECT_EQ(bits_of(p1.im), kNegZero);
    const complex p2 = ulpgrad::fp64::polar(from_bits(kPosZero), from_bits(kNegZero));
    EXPECT_EQ(bits_of(p2.re), kPosZero);
    EXPECT_EQ(bits_of(p2.im), kNegZero);
}

TEST(Fp64ComplexOperators, NaNPayloadsStayPerComponent) {
    const std::uint64_t payloads[] = {0x7FF8000000000000ull, 0x7FF8000000000001ull,
                                      0x7FF0000000000001ull, 0xFFF8000000000000ull,
                                      0xFFF123456789ABCDull};
    for (const std::uint64_t p : payloads) {
        SCOPED_TRACE("payload 0x" + std::to_string(p));
        const complex z{from_bits(p), from_bits(kOne)};
        complex r = z + complex{from_bits(kTwo), from_bits(kThree)};
        EXPECT_EQ(bits_of(r.re), p);
        EXPECT_EQ(bits_of(r.im), 0x4010000000000000ull);  // 4.0
        r = complex{from_bits(kTwo), from_bits(kThree)} + z;
        EXPECT_EQ(bits_of(r.re), p);
        EXPECT_EQ(bits_of(r.im), 0x4010000000000000ull);
        r = z - complex{from_bits(kTwo), from_bits(kThree)};
        EXPECT_EQ(bits_of(r.re), p);
        EXPECT_EQ(bits_of(r.im), 0xC000000000000000ull);  // -2.0
        r = -z;
        EXPECT_EQ(bits_of(r.re), p ^ 0x8000000000000000ull);
        EXPECT_EQ(bits_of(r.im), kNegOne);
        r = ulpgrad::fp64::conj(complex{from_bits(kOne), from_bits(p)});
        EXPECT_EQ(bits_of(r.re), kOne);
        EXPECT_EQ(bits_of(r.im), p ^ 0x8000000000000000ull);
        EXPECT_EQ(bits_of(ulpgrad::fp64::norm(z)), p);
        EXPECT_EQ(bits_of(ulpgrad::fp64::norm(complex{from_bits(kOne), from_bits(p)})), p);
        EXPECT_EQ(bits_of(ulpgrad::fp64::abs(z)), p);
        EXPECT_EQ(bits_of(ulpgrad::fp64::abs(complex{from_bits(kOne), from_bits(p)})), p);
        EXPECT_EQ(bits_of(ulpgrad::fp64::arg(z)), p);
        EXPECT_EQ(bits_of(ulpgrad::fp64::arg(complex{from_bits(kOne), from_bits(p)})), p);
        r = ulpgrad::fp64::polar(from_bits(p), 0.5);
        EXPECT_EQ(bits_of(r.re), p);
        EXPECT_EQ(bits_of(r.im), p);
        r = ulpgrad::fp64::polar(1.0, from_bits(p));
        EXPECT_EQ(bits_of(r.re), p);
        EXPECT_EQ(bits_of(r.im), p);
        r = z * complex{from_bits(kOne), from_bits(kPosZero)};
        EXPECT_EQ(bits_of(r.re), p);
        EXPECT_EQ(bits_of(r.im), p);
        r = z / complex{from_bits(kOne), from_bits(kPosZero)};
        EXPECT_EQ(bits_of(r.re), p);
        EXPECT_EQ(bits_of(r.im), p);
        EXPECT_FALSE(z == z);
        EXPECT_TRUE(z != z);
    }
}

TEST(Fp64ComplexOperators, PairedNaNRuleAndCanonicalComputedQnan) {
    const complex a{from_bits(kOne), from_bits(0x7FF8000000000002ull)};
    const complex b{from_bits(0x7FF8000000000003ull), from_bits(kThree)};
    complex m = a * b;
    EXPECT_EQ(bits_of(m.re), 0x7FF8000000000002ull);
    EXPECT_EQ(bits_of(m.im), 0x7FF8000000000002ull);
    complex q = a / b;
    EXPECT_EQ(bits_of(q.re), 0x7FF8000000000002ull);
    EXPECT_EQ(bits_of(q.im), 0x7FF8000000000002ull);
    const complex a2{from_bits(0x7FF8000000000005ull), from_bits(kTwo)};
    const complex b2{from_bits(0x7FF8000000000006ull), from_bits(0x7FF8000000000007ull)};
    m = a2 * b2;
    EXPECT_EQ(bits_of(m.re), 0x7FF8000000000005ull);
    EXPECT_EQ(bits_of(m.im), 0x7FF8000000000005ull);
    const complex a3{from_bits(kOne), from_bits(kTwo)};
    const complex b3{from_bits(0x7FF8000000000008ull), from_bits(0x7FF8000000000009ull)};
    q = a3 / b3;
    EXPECT_EQ(bits_of(q.re), 0x7FF8000000000008ull);
    EXPECT_EQ(bits_of(q.im), 0x7FF8000000000008ull);
    // A computed qNaN is always the positive canonical pattern, never a negated one.
    q = complex{from_bits(kOne), from_bits(kOne)} /
        complex{from_bits(kPosZero), from_bits(kPosZero)};
    EXPECT_EQ(bits_of(q.re), kQuietNan);
    EXPECT_EQ(bits_of(q.im), kQuietNan);
    q = complex{from_bits(kOne), from_bits(kPosZero)} /
        complex{from_bits(kPosZero), from_bits(kNegZero)};
    EXPECT_EQ(bits_of(q.re), kQuietNan);
    EXPECT_EQ(bits_of(q.im), kQuietNan);
    q = complex{from_bits(kPosInf), from_bits(kOne)} *
        complex{from_bits(kPosZero), from_bits(kOne)};
    EXPECT_EQ(bits_of(q.re), kQuietNan);
    EXPECT_EQ(bits_of(q.im), kPosInf);  // only the real part multiplies inf by zero
    q = complex{from_bits(kOne), from_bits(kPosInf)} /
        complex{from_bits(kPosZero), from_bits(kPosZero)};
    EXPECT_EQ(bits_of(q.re), kQuietNan);
    EXPECT_EQ(bits_of(q.im), kQuietNan);
    q = complex{from_bits(kOne), from_bits(kPosZero)} /
        complex{from_bits(kPosZero), from_bits(kOne)};
    EXPECT_EQ(bits_of(q.im), kNegOne);  // -1, negated result of a non-NaN
}

TEST(Fp64ComplexFunctions, AbsArgNormProjPolarSpecials) {
    const std::uint64_t payload = 0x7FF8000000000001ull;
    const std::uint64_t payload2 = 0xFFF123456789ABCDull;
    const std::uint64_t kPi = 0x400921FB54442D18ull;
    const std::uint64_t kPiOverTwo = 0x3FF921FB54442D18ull;
    const std::uint64_t kNegPiOverTwo = 0xBFF921FB54442D18ull;
    const std::uint64_t kNegPi = 0xC00921FB54442D18ull;

    EXPECT_EQ(bits_of(ulpgrad::fp64::abs(complex{3.0, 4.0})), 0x4014000000000000ull);  // 5.0
    EXPECT_EQ(bits_of(ulpgrad::fp64::abs(complex{from_bits(kPosZero), from_bits(kNegZero)})),
              kPosZero);
    EXPECT_EQ(bits_of(ulpgrad::fp64::abs(complex{from_bits(kPosInf), from_bits(payload)})),
              kPosInf);
    EXPECT_EQ(bits_of(ulpgrad::fp64::abs(complex{from_bits(payload), from_bits(kNegInf)})),
              kPosInf);
    EXPECT_EQ(bits_of(ulpgrad::fp64::abs(complex{from_bits(payload), from_bits(payload2)})),
              payload);
    EXPECT_EQ(bits_of(ulpgrad::fp64::abs(complex{from_bits(kOne), from_bits(payload)})),
              payload);
    EXPECT_EQ(bits_of(ulpgrad::fp64::abs(complex{from_bits(kMax), from_bits(kMax)})), kPosInf);
    // The subnormal pair scales to 3u and 4u: |(3u, 4u)| = 5u exactly.
    EXPECT_EQ(bits_of(ulpgrad::fp64::abs(
                  complex{from_bits(3ull), from_bits(4ull)})),
              5ull);

    EXPECT_EQ(bits_of(ulpgrad::fp64::arg(complex{from_bits(kOne), from_bits(kPosZero)})),
              kPosZero);
    EXPECT_EQ(bits_of(ulpgrad::fp64::arg(complex{from_bits(kOne), from_bits(kNegZero)})),
              kNegZero);
    EXPECT_EQ(bits_of(ulpgrad::fp64::arg(complex{from_bits(kNegOne), from_bits(kPosZero)})),
              kPi);
    EXPECT_EQ(bits_of(ulpgrad::fp64::arg(complex{from_bits(kNegZero), from_bits(kNegZero)})),
              kNegPi);
    EXPECT_EQ(bits_of(ulpgrad::fp64::arg(complex{from_bits(kPosZero), from_bits(kOne)})),
              kPiOverTwo);
    EXPECT_EQ(
        bits_of(ulpgrad::fp64::arg(complex{from_bits(kPosZero), from_bits(kNegOne)})),
        kNegPiOverTwo);
    EXPECT_EQ(bits_of(ulpgrad::fp64::arg(complex{from_bits(payload), from_bits(kPosInf)})),
              payload);
    EXPECT_EQ(bits_of(ulpgrad::fp64::arg(complex{from_bits(kPosInf), from_bits(payload)})),
              payload);

    EXPECT_EQ(bits_of(ulpgrad::fp64::norm(complex{3.0, 4.0})), 0x4039000000000000ull);  // 25.0
    EXPECT_EQ(bits_of(ulpgrad::fp64::norm(
                  complex{from_bits(kNegZero), from_bits(kNegZero)})),
              kPosZero);
    EXPECT_EQ(bits_of(ulpgrad::fp64::norm(complex{from_bits(kMax), from_bits(kPosZero)})),
              kPosInf);
    EXPECT_EQ(bits_of(ulpgrad::fp64::norm(complex{from_bits(kPosInf), from_bits(payload)})),
              payload);
    EXPECT_EQ(bits_of(ulpgrad::fp64::norm(complex{from_bits(payload), from_bits(kPosInf)})),
              payload);
    // Stepwise IEEE: both squares underflow to zero, so the sum is +0.
    EXPECT_EQ(bits_of(ulpgrad::fp64::norm(complex{from_bits(3ull), from_bits(4ull)})),
              kPosZero);

    const complex proj_inf = ulpgrad::fp64::proj(complex{from_bits(kNegInf), -2.0});
    EXPECT_EQ(bits_of(proj_inf.re), kPosInf);
    EXPECT_EQ(bits_of(proj_inf.im), kNegZero);
    const complex proj_im_inf = ulpgrad::fp64::proj(complex{from_bits(kOne), from_bits(kPosInf)});
    EXPECT_EQ(bits_of(proj_im_inf.re), kPosInf);
    EXPECT_EQ(bits_of(proj_im_inf.im), kPosZero);
    const complex proj_nan = ulpgrad::fp64::proj(complex{from_bits(payload), -2.0});
    EXPECT_EQ(bits_of(proj_nan.re), payload);
    EXPECT_EQ(bits_of(proj_nan.im), bits_of(-2.0));
    const complex proj_nan_im = ulpgrad::fp64::proj(complex{from_bits(kOne), from_bits(payload)});
    EXPECT_EQ(bits_of(proj_nan_im.re), kOne);
    EXPECT_EQ(bits_of(proj_nan_im.im), payload);

    const complex p0 = ulpgrad::fp64::polar(2.0, from_bits(kPosZero));
    EXPECT_EQ(bits_of(p0.re), kTwo);
    EXPECT_EQ(bits_of(p0.im), kPosZero);
    const complex pn0 = ulpgrad::fp64::polar(2.0, from_bits(kNegZero));
    EXPECT_EQ(bits_of(pn0.re), kTwo);
    EXPECT_EQ(bits_of(pn0.im), kNegZero);
    const complex pinf = ulpgrad::fp64::polar(from_bits(kPosInf), 1.0);
    EXPECT_EQ(bits_of(pinf.re), kPosInf);
    EXPECT_EQ(bits_of(pinf.im), kPosInf);
    const complex pninf = ulpgrad::fp64::polar(from_bits(kNegInf), -1.5);
    EXPECT_EQ(bits_of(pninf.re), kNegInf);
    EXPECT_EQ(bits_of(pninf.im), kPosInf);
    const complex pinf_zero = ulpgrad::fp64::polar(from_bits(kPosInf), from_bits(kPosZero));
    EXPECT_EQ(bits_of(pinf_zero.re), kPosInf);
    EXPECT_EQ(bits_of(pinf_zero.im), kQuietNan);
    complex pinf_theta = ulpgrad::fp64::polar(1.0, from_bits(kPosInf));
    EXPECT_EQ(bits_of(pinf_theta.re), kQuietNan);
    EXPECT_EQ(bits_of(pinf_theta.im), kQuietNan);
    pinf_theta = ulpgrad::fp64::polar(from_bits(kPosInf), from_bits(kNegInf));
    EXPECT_EQ(bits_of(pinf_theta.re), kQuietNan);
    EXPECT_EQ(bits_of(pinf_theta.im), kQuietNan);
}

TEST(Fp64ComplexEquality, BitLevelIeeeRules) {
    const complex a{from_bits(kOne), from_bits(kTwo)};
    const complex same{from_bits(kOne), from_bits(kTwo)};
    const complex other{from_bits(kOne), from_bits(kThree)};
    EXPECT_TRUE(a == same);
    EXPECT_FALSE(a == other);
    const complex pz_nz{from_bits(kPosZero), from_bits(kNegZero)};
    const complex nz_pz{from_bits(kNegZero), from_bits(kPosZero)};
    EXPECT_TRUE(pz_nz == nz_pz);
    const complex zero_pair{from_bits(kPosZero), from_bits(kPosZero)};
    const complex sub_pair{from_bits(kMinSubnormal), from_bits(kPosZero)};
    EXPECT_FALSE(zero_pair == sub_pair);
    const complex sub_both{from_bits(kMinSubnormal), from_bits(kMinSubnormal)};
    EXPECT_TRUE(sub_both == sub_both);
    const complex inf_pair{from_bits(kPosInf), from_bits(kNegInf)};
    EXPECT_TRUE(inf_pair == inf_pair);
    const complex diff_payload{from_bits(0x7FF8000000000001ull), from_bits(kOne)};
    const complex diff_payload2{from_bits(0x7FF8000000000002ull), from_bits(kOne)};
    EXPECT_FALSE(diff_payload == diff_payload2);
    for (const std::uint64_t p :
         {0x7FF8000000000000ull, 0x7FF8000000000001ull, 0xFFF123456789ABCDull}) {
        const complex z{from_bits(p), from_bits(kOne)};
        const complex z_same{from_bits(p), from_bits(kOne)};
        const complex z_other{from_bits(kOne), from_bits(p)};
        EXPECT_FALSE(z == z_same);
        EXPECT_TRUE(z != z_same);
        EXPECT_FALSE(z == z_other);
    }
    const complex one_one{from_bits(kOne), from_bits(kOne)};
    const complex one_zero{from_bits(kOne), from_bits(kPosZero)};
    EXPECT_TRUE(one_one != one_zero);
}

// ----------------------------------------------------------------------------- //
// PR #2788 division cases in binary64
// ----------------------------------------------------------------------------- //

TEST(Fp64ComplexDivision, Pr2788SubnormalCasesBitExact) {
    const double u = from_bits(kMinSubnormal);
    auto expect_pair = [](complex q, std::uint64_t re, std::uint64_t im, const char* what) {
        EXPECT_EQ(bits_of(q.re), re) << what << " real";
        EXPECT_EQ(bits_of(q.im), im) << what << " imag";
    };
    expect_pair(complex{u, u} / complex{u, u}, 0x3FF0000000000000ull, kPosZero,
                "(u,u)/(u,u)");
    expect_pair(complex{4.0 * u, 0.0} / complex{2.0, 2.0}, kMinSubnormal,
                0x8000000000000001ull, "(4u,0)/(2,2)");
    const double y = 0x1.8p-1060;
    const double big_den = 0x1p-1000;
    const double small_den = 0x1p-1001;
    expect_pair(complex{-2.0 * u, y} / complex{big_den, small_den},
                0x3C23326666666666ull, 0x3C33336666666666ull, "partialUnderflow 1");
    expect_pair(complex{y, -2.0 * u} / complex{small_den, big_den},
                0x3C23326666666666ull, 0xBC33336666666666ull, "partialUnderflow 2");
    const double a_exact = from_bits(0x800FFFFFFFFFFFFFull);
    const double b_exact = 0x1.8p-976;
    const double c_exact = 0x1.8p-975;
    const double d_exact = 0x1.8p-1023;
    expect_pair(complex{a_exact, b_exact} / complex{c_exact, d_exact},
                0xBCEAAAAAAAAAAAA8ull, 0x3FE0000000000000ull, "exactSubnormalProduct 1");
    expect_pair(complex{b_exact, a_exact} / complex{d_exact, c_exact},
                0xBCEAAAAAAAAAAAA8ull, 0xBFE0000000000000ull, "exactSubnormalProduct 2");
    const double big = from_bits(0x7FE0000000000000ull);  // 2^1023
    expect_pair(complex{u, big} / complex{1.0, 0.0}, kMinSubnormal,
                0x7FE0000000000000ull, "axisAligned 1");
    expect_pair(complex{big, u} / complex{1.0, 0.0}, 0x7FE0000000000000ull,
                kMinSubnormal, "axisAligned 2");
    expect_pair(complex{u, big} / complex{0.0, 1.0}, 0x7FE0000000000000ull,
                0x8000000000000001ull, "axisAligned 3");
}

TEST(Fp64ComplexDivision, Pr2788NormalSelfDivisionWithinTolerance) {
    const double max_f = std::numeric_limits<double>::max();
    const double min_f = std::numeric_limits<double>::min();
    const double tolerance = 4.0 * std::numeric_limits<double>::epsilon();
    const complex cases[] = {
        complex{min_f, -min_f},
        complex{0.75 * max_f, 0.75 * max_f},
        complex{-max_f, 0.5 * max_f},
    };
    for (const complex& z : cases) {
        const complex q = z / z;
        EXPECT_LE(std::fabs(q.re - 1.0), tolerance);
        EXPECT_LE(std::fabs(q.im), tolerance);
    }
}

bool scaled_reference(complex a, complex b, double* expected_re, double* expected_im,
                      double* magnitude) {
    const double mag_a = std::fmax(std::fabs(a.re), std::fabs(a.im));
    const double mag_b = std::fmax(std::fabs(b.re), std::fabs(b.im));
    if (!(mag_a > 0.0) || !(mag_b > 0.0)) {
        return false;
    }
    int ea = 0;
    int eb = 0;
    std::frexp(mag_a, &ea);
    std::frexp(mag_b, &eb);
    const double ar = std::ldexp(a.re, -ea);
    const double ai = std::ldexp(a.im, -ea);
    const double br = std::ldexp(b.re, -eb);
    const double bi = std::ldexp(b.im, -eb);
    const double den = br * br + bi * bi;
    if (!(den > 0.0) || !std::isfinite(den)) {
        return false;
    }
    const double re_s = (ar * br + ai * bi) / den;
    const double im_s = (ai * br - ar * bi) / den;
    const int shift = ea - eb;
    const double mag_s = std::sqrt(re_s * re_s + im_s * im_s);
    const double mag = std::ldexp(mag_s, shift);
    const double min_normal = std::numeric_limits<double>::min();
    const double max_f = std::numeric_limits<double>::max();
    if (!std::isfinite(mag) || mag < min_normal || mag > max_f) {
        return false;
    }
    *expected_re = std::ldexp(re_s, shift);
    *expected_im = std::ldexp(im_s, shift);
    *magnitude = mag;
    return true;
}

TEST(Fp64ComplexDivision, Pr2788RangeWithinEightEps) {
    const double values[5][2] = {
        {3e300, 4e300}, {-4e300, 3e300}, {3e-300, -4e-300}, {4e-300, 3e-300}, {1.5, -2.5},
    };
    const double eps = std::numeric_limits<double>::epsilon();
    int tested = 0;
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 5; ++j) {
            double exp_re = 0.0;
            double exp_im = 0.0;
            double mag = 0.0;
            const complex a{values[i][0], values[i][1]};
            const complex b{values[j][0], values[j][1]};
            if (!scaled_reference(a, b, &exp_re, &exp_im, &mag)) {
                continue;
            }
            const complex q = a / b;
            const double tol = 8.0 * eps * mag;
            EXPECT_LE(std::fabs(q.re - exp_re), tol) << i << "," << j;
            EXPECT_LE(std::fabs(q.im - exp_im), tol) << i << "," << j;
            ++tested;
        }
        double exp_re = 0.0;
        double exp_im = 0.0;
        double mag = 0.0;
        const complex a{2.0, 0.0};
        const complex b{values[i][0], values[i][1]};
        if (scaled_reference(a, b, &exp_re, &exp_im, &mag)) {
            const complex q = a / b;
            const double tol = 8.0 * eps * mag;
            EXPECT_LE(std::fabs(q.re - exp_re), tol) << "2/v " << i;
            EXPECT_LE(std::fabs(q.im - exp_im), tol) << "2/v " << i;
            ++tested;
        }
    }
    EXPECT_GT(tested, 10);
}

// ----------------------------------------------------------------------------- //
// Helpers against the hardware and the subnormal grid
// ----------------------------------------------------------------------------- //

// Exact RNE of x * 2^k on the bit pattern: the test oracle, because the MSVC CRT
// ldexp loses one ULP on a subnormal result.
std::uint64_t exact_scale_bits(std::uint64_t bits, int k) {
    const std::uint64_t sign = bits & 0x8000000000000000ull;
    const std::uint64_t magnitude = bits & 0x7FFFFFFFFFFFFFFFull;
    if (magnitude == 0ull || magnitude >= 0x7FF0000000000000ull) {
        return bits;
    }
    std::uint64_t sig = 0ull;
    int exponent = 0;
    const std::uint64_t field = magnitude >> 52;
    if (field != 0ull) {
        sig = (magnitude & 0x000FFFFFFFFFFFFFull) | 0x0010000000000000ull;
        exponent = static_cast<int>(field) - 1023;
    } else {
        int width = 0;
        std::uint64_t value = magnitude;
        while (value != 0ull) {
            value >>= 1;
            ++width;
        }
        sig = magnitude << (53 - width);
        exponent = width - 1075;
    }
    const int e = exponent + k;
    if (e > 1023) {
        return sign | 0x7FF0000000000000ull;
    }
    if (e >= -1022) {
        return sign | (static_cast<std::uint64_t>(e + 1023) << 52) |
               (sig & 0x000FFFFFFFFFFFFFull);
    }
    const int shift = -1022 - e;
    if (shift > 53) {
        return sign;
    }
    std::uint64_t q = sig >> shift;
    const std::uint64_t rem = sig & ((1ull << shift) - 1ull);
    const std::uint64_t half = 1ull << (shift - 1);
    if (rem > half || (rem == half && (q & 1ull) != 0ull)) {
        ++q;
    }
    if (q >= 0x0010000000000000ull) {
        return sign | 0x0010000000000000ull;
    }
    return sign | q;
}

TEST(Fp64ComplexHelpers, ScaleValueMatchesLdexpAndSubnormalCases) {
    EXPECT_EQ(bits_of(complex_scale_value(from_bits(kPosZero), 5)), kPosZero);
    EXPECT_EQ(bits_of(complex_scale_value(from_bits(kNegZero), 5)), kNegZero);
    EXPECT_EQ(bits_of(complex_scale_value(from_bits(kPosInf), -5)), kPosInf);
    EXPECT_EQ(bits_of(complex_scale_value(from_bits(kNegInf), -5)), kNegInf);
    EXPECT_EQ(bits_of(complex_scale_value(from_bits(0x7FF8000000000001ull), 5)),
              0x7FF8000000000001ull);
    EXPECT_EQ(bits_of(complex_scale_value(from_bits(kMinSubnormal), 1)), 0x2ull);
    EXPECT_EQ(bits_of(complex_scale_value(from_bits(kMinSubnormal), -1)), kPosZero);
    EXPECT_EQ(bits_of(complex_scale_value(from_bits(0x8000000000000003ull), -1)),
              0x8000000000000002ull);
    EXPECT_EQ(bits_of(complex_scale_value(from_bits(3ull), -1)), 0x2ull);
    EXPECT_EQ(bits_of(complex_scale_value(from_bits(kMinSubnormal), 52)), kMinNormal);
    EXPECT_EQ(bits_of(complex_scale_value(from_bits(kMinSubnormal), 105)),
              0x0360000000000000ull);
    EXPECT_EQ(bits_of(complex_scale_value(from_bits(kMax), 1)), kPosInf);
    EXPECT_EQ(bits_of(complex_scale_value(from_bits(kMax | 0x8000000000000000ull), 1)), kNegInf);
    for (int i = 0; i < 200000; ++i) {
        const std::uint64_t bits =
            (i % 4 == 0) ? random_subnormal_bits() : random_finite_bits();
        const double x = from_bits(bits);
        const int k = static_cast<int>(next_u64() % 2401ull) - 1200;
        const std::uint64_t exact = exact_scale_bits(bits, k);
        EXPECT_EQ(bits_of(complex_scale_value(x, k)), exact)
            << "x=0x" << std::hex << bits << " k=" << std::dec << k;
        const double expected = std::ldexp(x, k);
        const bool exact_subnormal =
            (exact & 0x7FF0000000000000ull) == 0ull && (exact & 0x7FFFFFFFFFFFFFFFull) != 0ull;
        if (!exact_subnormal) {
            EXPECT_EQ(bits_of(expected), exact)
                << "ldexp x=0x" << std::hex << bits << " k=" << std::dec << k;
        }
    }
}

TEST(Fp64ComplexHelpers, ProductSumDivIeeeSpecials) {
    // Product: invalid is the canonical positive qNaN, never a hardware choice.
    EXPECT_EQ(bits_of(complex_product_ieee(from_bits(kPosInf), from_bits(kPosZero))), kQuietNan);
    EXPECT_EQ(bits_of(complex_product_ieee(from_bits(kPosZero), from_bits(kNegInf))), kQuietNan);
    EXPECT_EQ(bits_of(complex_product_ieee(from_bits(kNegInf), from_bits(kNegZero))), kQuietNan);
    EXPECT_EQ(bits_of(complex_product_ieee(from_bits(0x7FF8000000000001ull),
                                           from_bits(kPosInf))),
              0x7FF8000000000001ull);
    EXPECT_EQ(bits_of(complex_product_ieee(1.0, from_bits(0x7FF8000000000003ull))),
              0x7FF8000000000003ull);
    // Signed zeros of the product, including (-0)*(-0) = +0 and (-0)*2 = -0.
    EXPECT_EQ(bits_of(complex_product_ieee(from_bits(kNegZero), from_bits(kNegZero))),
              kPosZero);
    EXPECT_EQ(bits_of(complex_product_ieee(from_bits(kNegZero), from_bits(kTwo))), kNegZero);
    EXPECT_EQ(bits_of(complex_product_ieee(from_bits(kTwo), from_bits(kNegZero))), kNegZero);
    EXPECT_EQ(bits_of(complex_product_ieee(from_bits(kPosZero), -3.0)), kNegZero);
    EXPECT_EQ(bits_of(complex_product_ieee(from_bits(kNegZero), -2.0)), kPosZero);
    // Infinities and subnormal products.
    EXPECT_EQ(bits_of(complex_product_ieee(from_bits(kPosInf), -2.0)), kNegInf);
    EXPECT_EQ(bits_of(complex_product_ieee(from_bits(kNegInf), -2.0)), kPosInf);
    EXPECT_EQ(bits_of(complex_product_ieee(from_bits(kNegInf), from_bits(kPosInf))), kNegInf);
    EXPECT_EQ(bits_of(complex_product_ieee(from_bits(kMinSubnormal), 0.5)), kPosZero);
    EXPECT_EQ(bits_of(complex_product_ieee(from_bits(kMinSubnormal), 2.0)), 0x2ull);
    EXPECT_EQ(bits_of(complex_product_ieee(from_bits(3ull), 0.5)), 0x2ull);

    // Sum.
    EXPECT_EQ(bits_of(complex_sum_ieee(from_bits(kPosInf), from_bits(kNegInf))), kQuietNan);
    EXPECT_EQ(bits_of(complex_sum_ieee(from_bits(kNegInf), from_bits(kPosInf))), kQuietNan);
    EXPECT_EQ(bits_of(complex_sum_ieee(from_bits(kPosZero), from_bits(kNegZero))), kPosZero);
    EXPECT_EQ(bits_of(complex_sum_ieee(from_bits(kNegZero), from_bits(kNegZero))), kNegZero);
    EXPECT_EQ(bits_of(complex_sum_ieee(from_bits(0x7FF8000000000001ull),
                                       from_bits(0x7FF8000000000002ull))),
              0x7FF8000000000001ull);
    EXPECT_EQ(bits_of(complex_sum_ieee(1.0, from_bits(0x7FF8000000000002ull))),
              0x7FF8000000000002ull);
    EXPECT_EQ(bits_of(complex_sum_ieee(from_bits(kPosInf),
                                       from_bits(0xFFF123456789ABCDull))),
              0xFFF123456789ABCDull);
    EXPECT_EQ(bits_of(complex_sum_ieee(from_bits(kMinSubnormal), from_bits(kMinSubnormal))),
              0x2ull);
    EXPECT_EQ(bits_of(complex_sum_ieee(from_bits(kMinSubnormal),
                                       from_bits(kMinSubnormal | 0x8000000000000000ull))),
              kPosZero);
    EXPECT_EQ(bits_of(complex_sum_ieee(1.0, -1.0)), kPosZero);

    // Division.
    EXPECT_EQ(bits_of(complex_div_ieee(from_bits(kPosZero), from_bits(kPosZero))), kQuietNan);
    EXPECT_EQ(bits_of(complex_div_ieee(from_bits(kNegZero), from_bits(kPosZero))), kQuietNan);
    EXPECT_EQ(bits_of(complex_div_ieee(from_bits(kPosInf), from_bits(kNegInf))), kQuietNan);
    EXPECT_EQ(bits_of(complex_div_ieee(from_bits(kOne), from_bits(kPosZero))), kPosInf);
    EXPECT_EQ(bits_of(complex_div_ieee(from_bits(kNegOne), from_bits(kPosZero))), kNegInf);
    EXPECT_EQ(bits_of(complex_div_ieee(from_bits(kNegZero), from_bits(kOne))), kNegZero);
    EXPECT_EQ(bits_of(complex_div_ieee(from_bits(kOne), from_bits(kPosInf))), kPosZero);
    EXPECT_EQ(bits_of(complex_div_ieee(from_bits(kNegOne), from_bits(kPosInf))), kNegZero);
    EXPECT_EQ(bits_of(complex_div_ieee(from_bits(0x7FF8000000000001ull),
                                       from_bits(kPosInf))),
              0x7FF8000000000001ull);
    EXPECT_EQ(bits_of(complex_div_ieee(1.0, from_bits(0x7FF8000000000002ull))),
              0x7FF8000000000002ull);
}

TEST(Fp64ComplexHelpers, ExponentOfFollowsFloorLog2) {
    EXPECT_EQ(complex_exponent_of(1.0), 0);
    EXPECT_EQ(complex_exponent_of(2.0), 1);
    EXPECT_EQ(complex_exponent_of(0.5), -1);
    EXPECT_EQ(complex_exponent_of(from_bits(kMinNormal)), -1022);
    EXPECT_EQ(complex_exponent_of(from_bits(kMax)), 1023);
    EXPECT_EQ(complex_exponent_of(from_bits(0x7FE0000000000000ull)), 1023);
    EXPECT_EQ(complex_exponent_of(from_bits(kMinSubnormal)), -1074);
    EXPECT_EQ(complex_exponent_of(from_bits(0x8000000000000001ull)), -1074);
    EXPECT_EQ(complex_exponent_of(from_bits(0x000FFFFFFFFFFFFFull)), -1023);
    for (int p = 1; p <= 52; ++p) {
        const std::uint64_t magnitude = 1ull << (p - 1);
        EXPECT_EQ(complex_exponent_of(from_bits(magnitude)), p - 1075) << "p=" << p;
        const std::uint64_t near_top = (magnitude << 1) - 1ull;
        if (near_top != 0ull) {
            EXPECT_EQ(complex_exponent_of(from_bits(near_top)), p - 1075) << "top p=" << p;
        }
    }
}

TEST(Fp64ComplexIdentities, StdComplexDoubleMatchesC1) {
    const complex points[] = {{0.6, 0.8},  {0.45, -0.75}, {-0.35, 0.55},
                              {1.25, 0.6}, {-1.4, 0.9}};
    const complex w{1.3, 0.7};
    const std::complex<double> cw{w.re, w.im};
    for (const complex z : points) {
        const std::complex<double> cz{z.re, z.im};
        expect_close_to_double(ulpgrad::fp64::abs(z), std::abs(cz), "abs");
        expect_close_to_double(ulpgrad::fp64::arg(z), std::arg(cz), "arg");
        expect_complex_close(ulpgrad::fp64::conj(z), std::conj(cz), "conj");
        expect_close_to_double(ulpgrad::fp64::norm(z), std::norm(cz), "norm");
        expect_complex_close(ulpgrad::fp64::proj(z), std::proj(cz), "proj");
        expect_close_to_double(ulpgrad::fp64::polar(1.3, 0.7).re, std::polar(1.3, 0.7).real(),
                               "polar re");
        expect_close_to_double(ulpgrad::fp64::polar(1.3, 0.7).im, std::polar(1.3, 0.7).imag(),
                               "polar im");
        expect_complex_close(z + w, cz + cw, "+");
        expect_complex_close(z - w, cz - cw, "-");
        expect_complex_close(z * w, cz * cw, "*");
        expect_complex_close(z / w, cz / cw, "/");
        EXPECT_EQ(z == w, cz == cw);
        const complex same{z.re, z.im};
        const std::complex<double> csame{cz.real(), cz.imag()};
        EXPECT_EQ(z == same, cz == csame);
    }
}
