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
constexpr std::uint64_t kPiBits = 0x400921FB54442D18ull;
constexpr std::uint64_t kHalfPiBits = 0x3FF921FB54442D18ull;
constexpr std::uint64_t kQuarterPiBits = 0x3FE921FB54442D18ull;
constexpr std::uint64_t kThreeQuarterPiBits = 0x4002D97C7F3321D2ull;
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
static_assert(noexcept(ulpgrad::fp64::exp(complex{0.0, 0.0})), "complex exp cannot throw");
static_assert(noexcept(ulpgrad::fp64::log(complex{0.0, 0.0})), "complex log cannot throw");
static_assert(noexcept(ulpgrad::fp64::log2(complex{0.0, 0.0})), "complex log2 cannot throw");
static_assert(noexcept(ulpgrad::fp64::log10(complex{0.0, 0.0})), "complex log10 cannot throw");
static_assert(noexcept(ulpgrad::fp64::sqrt(complex{0.0, 0.0})), "complex sqrt cannot throw");
static_assert(noexcept(ulpgrad::fp64::rsqrt(complex{0.0, 0.0})), "complex rsqrt cannot throw");
static_assert(noexcept(ulpgrad::fp64::pow(complex{0.0, 0.0}, complex{0.0, 0.0})),
              "complex pow cannot throw");
static_assert(noexcept(ulpgrad::fp64::sin(complex{0.0, 0.0})), "complex sin cannot throw");
static_assert(noexcept(ulpgrad::fp64::cos(complex{0.0, 0.0})), "complex cos cannot throw");
static_assert(noexcept(ulpgrad::fp64::sincos(complex{0.0, 0.0}, nullptr, nullptr)),
              "complex sincos cannot throw");
static_assert(noexcept(ulpgrad::fp64::tan(complex{0.0, 0.0})), "complex tan cannot throw");
static_assert(noexcept(ulpgrad::fp64::asin(complex{0.0, 0.0})), "complex asin cannot throw");
static_assert(noexcept(ulpgrad::fp64::acos(complex{0.0, 0.0})), "complex acos cannot throw");
static_assert(noexcept(ulpgrad::fp64::atan(complex{0.0, 0.0})), "complex atan cannot throw");
static_assert(noexcept(ulpgrad::fp64::sinh(complex{0.0, 0.0})), "complex sinh cannot throw");
static_assert(noexcept(ulpgrad::fp64::cosh(complex{0.0, 0.0})), "complex cosh cannot throw");
static_assert(noexcept(ulpgrad::fp64::tanh(complex{0.0, 0.0})), "complex tanh cannot throw");
static_assert(noexcept(ulpgrad::fp64::asinh(complex{0.0, 0.0})), "complex asinh cannot throw");
static_assert(noexcept(ulpgrad::fp64::acosh(complex{0.0, 0.0})), "complex acosh cannot throw");
static_assert(noexcept(ulpgrad::fp64::atanh(complex{0.0, 0.0})), "complex atanh cannot throw");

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

void expect_analytic_close_to_double(double got, double expected, const char* what) {
    SCOPED_TRACE(what);
    if (std::isnan(expected)) {
        EXPECT_TRUE(std::isnan(got));
        return;
    }
    if (std::isinf(expected)) {
        EXPECT_EQ(bits_of(got), bits_of(expected));
        return;
    }
    EXPECT_FALSE(std::isnan(got));
    if (expected == 0.0) {
        EXPECT_LE(std::fabs(got), 1.0e-12);
        return;
    }
    EXPECT_TRUE(ulp_distance64(got, expected) <= 64ull ||
                std::fabs(got - expected) <= 1.0e-12 * std::fabs(expected))
        << "got " << got << " expected " << expected;
}

void expect_analytic_complex_close(complex got, std::complex<double> expected,
                                   const char* what) {
    SCOPED_TRACE(what);
    expect_analytic_close_to_double(got.re, expected.real(), what);
    expect_analytic_close_to_double(got.im, expected.imag(), what);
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

void eval_complex_exp(const double* in, double* out) {
    const complex z = ulpgrad::fp64::exp(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_log(const double* in, double* out) {
    const complex z = ulpgrad::fp64::log(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_log2(const double* in, double* out) {
    const complex z = ulpgrad::fp64::log2(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_log10(const double* in, double* out) {
    const complex z = ulpgrad::fp64::log10(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_sqrt(const double* in, double* out) {
    const complex z = ulpgrad::fp64::sqrt(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_rsqrt(const double* in, double* out) {
    const complex z = ulpgrad::fp64::rsqrt(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_pow(const double* in, double* out) {
    const complex z = ulpgrad::fp64::pow(complex{in[0], in[1]}, complex{in[2], in[3]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_sin(const double* in, double* out) {
    const complex z = ulpgrad::fp64::sin(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_cos(const double* in, double* out) {
    const complex z = ulpgrad::fp64::cos(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_sincos(const double* in, double* out) {
    complex s{0.0, 0.0};
    complex c{0.0, 0.0};
    ulpgrad::fp64::sincos(complex{in[0], in[1]}, &s, &c);
    out[0] = s.re;
    out[1] = s.im;
    out[2] = c.re;
    out[3] = c.im;
}

void eval_complex_tan(const double* in, double* out) {
    const complex z = ulpgrad::fp64::tan(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_asin(const double* in, double* out) {
    const complex z = ulpgrad::fp64::asin(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_acos(const double* in, double* out) {
    const complex z = ulpgrad::fp64::acos(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_atan(const double* in, double* out) {
    const complex z = ulpgrad::fp64::atan(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_sinh(const double* in, double* out) {
    const complex z = ulpgrad::fp64::sinh(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_cosh(const double* in, double* out) {
    const complex z = ulpgrad::fp64::cosh(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_tanh(const double* in, double* out) {
    const complex z = ulpgrad::fp64::tanh(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_asinh(const double* in, double* out) {
    const complex z = ulpgrad::fp64::asinh(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_acosh(const double* in, double* out) {
    const complex z = ulpgrad::fp64::acosh(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_atanh(const double* in, double* out) {
    const complex z = ulpgrad::fp64::atanh(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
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

TEST(Fp64ComplexAnalyticGolden, EveryFileMatchesDeclaredBound) {
    check_golden64(
        "complex_exp", 2, 2, false, eval_complex_exp, nullptr,
        {{0, ulpgrad::fp64::complex_exp_re_error_bounds,
          ulpgrad::fp64::complex_exp_re_error_bounds_count,
          ulpgrad::fp64::complex_exp_re_max_ulp, "complex_exp re"},
         {1, ulpgrad::fp64::complex_exp_im_error_bounds,
          ulpgrad::fp64::complex_exp_im_error_bounds_count,
          ulpgrad::fp64::complex_exp_im_max_ulp, "complex_exp im"}},
        {});
    check_golden64(
        "complex_log", 2, 2, false, eval_complex_log, nullptr,
        {{0, ulpgrad::fp64::complex_log_re_error_bounds,
          ulpgrad::fp64::complex_log_re_error_bounds_count,
          ulpgrad::fp64::complex_log_re_max_ulp, "complex_log re"},
         {1, ulpgrad::fp64::complex_log_im_error_bounds,
          ulpgrad::fp64::complex_log_im_error_bounds_count,
          ulpgrad::fp64::complex_log_im_max_ulp, "complex_log im"}},
        {});
    check_golden64(
        "complex_log2", 2, 2, false, eval_complex_log2, nullptr,
        {{0, ulpgrad::fp64::complex_log2_re_error_bounds,
          ulpgrad::fp64::complex_log2_re_error_bounds_count,
          ulpgrad::fp64::complex_log2_re_max_ulp, "complex_log2 re"},
         {1, ulpgrad::fp64::complex_log2_im_error_bounds,
          ulpgrad::fp64::complex_log2_im_error_bounds_count,
          ulpgrad::fp64::complex_log2_im_max_ulp, "complex_log2 im"}},
        {});
    check_golden64(
        "complex_log10", 2, 2, false, eval_complex_log10, nullptr,
        {{0, ulpgrad::fp64::complex_log10_re_error_bounds,
          ulpgrad::fp64::complex_log10_re_error_bounds_count,
          ulpgrad::fp64::complex_log10_re_max_ulp, "complex_log10 re"},
         {1, ulpgrad::fp64::complex_log10_im_error_bounds,
          ulpgrad::fp64::complex_log10_im_error_bounds_count,
          ulpgrad::fp64::complex_log10_im_max_ulp, "complex_log10 im"}},
        {});
    check_golden64(
        "complex_sqrt", 2, 2, false, eval_complex_sqrt, nullptr,
        {{0, ulpgrad::fp64::complex_sqrt_re_error_bounds,
          ulpgrad::fp64::complex_sqrt_re_error_bounds_count,
          ulpgrad::fp64::complex_sqrt_re_max_ulp, "complex_sqrt re"},
         {1, ulpgrad::fp64::complex_sqrt_im_error_bounds,
          ulpgrad::fp64::complex_sqrt_im_error_bounds_count,
          ulpgrad::fp64::complex_sqrt_im_max_ulp, "complex_sqrt im"}},
        {});
    check_golden64(
        "complex_rsqrt", 2, 2, false, eval_complex_rsqrt, nullptr,
        {{0, ulpgrad::fp64::complex_rsqrt_re_error_bounds,
          ulpgrad::fp64::complex_rsqrt_re_error_bounds_count,
          ulpgrad::fp64::complex_rsqrt_re_max_ulp, "complex_rsqrt re"},
         {1, ulpgrad::fp64::complex_rsqrt_im_error_bounds,
          ulpgrad::fp64::complex_rsqrt_im_error_bounds_count,
          ulpgrad::fp64::complex_rsqrt_im_max_ulp, "complex_rsqrt im"}},
        {});
    check_golden64(
        "complex_pow", 4, 2, false, eval_complex_pow, nullptr,
        {{0, ulpgrad::fp64::complex_pow_re_error_bounds,
          ulpgrad::fp64::complex_pow_re_error_bounds_count,
          ulpgrad::fp64::complex_pow_re_max_ulp, "complex_pow re"},
         {1, ulpgrad::fp64::complex_pow_im_error_bounds,
          ulpgrad::fp64::complex_pow_im_error_bounds_count,
          ulpgrad::fp64::complex_pow_im_max_ulp, "complex_pow im"}},
        {});
    check_golden64(
        "complex_sin", 2, 2, false, eval_complex_sin, nullptr,
        {{0, ulpgrad::fp64::complex_sin_re_error_bounds,
          ulpgrad::fp64::complex_sin_re_error_bounds_count,
          ulpgrad::fp64::complex_sin_re_max_ulp, "complex_sin re"},
         {1, ulpgrad::fp64::complex_sin_im_error_bounds,
          ulpgrad::fp64::complex_sin_im_error_bounds_count,
          ulpgrad::fp64::complex_sin_im_max_ulp, "complex_sin im"}},
        {});
    check_golden64(
        "complex_cos", 2, 2, false, eval_complex_cos, nullptr,
        {{0, ulpgrad::fp64::complex_cos_re_error_bounds,
          ulpgrad::fp64::complex_cos_re_error_bounds_count,
          ulpgrad::fp64::complex_cos_re_max_ulp, "complex_cos re"},
         {1, ulpgrad::fp64::complex_cos_im_error_bounds,
          ulpgrad::fp64::complex_cos_im_error_bounds_count,
          ulpgrad::fp64::complex_cos_im_max_ulp, "complex_cos im"}},
        {});
    check_golden64(
        "complex_sincos", 2, 4, false, eval_complex_sincos, nullptr,
        {{0, ulpgrad::fp64::complex_sincos_sin_re_error_bounds,
          ulpgrad::fp64::complex_sincos_sin_re_error_bounds_count,
          ulpgrad::fp64::complex_sincos_sin_re_max_ulp, "complex_sincos sin_re"},
         {1, ulpgrad::fp64::complex_sincos_sin_im_error_bounds,
          ulpgrad::fp64::complex_sincos_sin_im_error_bounds_count,
          ulpgrad::fp64::complex_sincos_sin_im_max_ulp, "complex_sincos sin_im"},
         {2, ulpgrad::fp64::complex_sincos_cos_re_error_bounds,
          ulpgrad::fp64::complex_sincos_cos_re_error_bounds_count,
          ulpgrad::fp64::complex_sincos_cos_re_max_ulp, "complex_sincos cos_re"},
         {3, ulpgrad::fp64::complex_sincos_cos_im_error_bounds,
          ulpgrad::fp64::complex_sincos_cos_im_error_bounds_count,
          ulpgrad::fp64::complex_sincos_cos_im_max_ulp, "complex_sincos cos_im"}},
        {});
    check_golden64(
        "complex_tan", 2, 2, false, eval_complex_tan, nullptr,
        {{0, ulpgrad::fp64::complex_tan_re_error_bounds,
          ulpgrad::fp64::complex_tan_re_error_bounds_count,
          ulpgrad::fp64::complex_tan_re_max_ulp, "complex_tan re"},
         {1, ulpgrad::fp64::complex_tan_im_error_bounds,
          ulpgrad::fp64::complex_tan_im_error_bounds_count,
          ulpgrad::fp64::complex_tan_im_max_ulp, "complex_tan im"}},
        {});
    check_golden64(
        "complex_asin", 2, 2, false, eval_complex_asin, nullptr,
        {{0, ulpgrad::fp64::complex_asin_re_error_bounds,
          ulpgrad::fp64::complex_asin_re_error_bounds_count,
          ulpgrad::fp64::complex_asin_re_max_ulp, "complex_asin re"},
         {1, ulpgrad::fp64::complex_asin_im_error_bounds,
          ulpgrad::fp64::complex_asin_im_error_bounds_count,
          ulpgrad::fp64::complex_asin_im_max_ulp, "complex_asin im"}},
        {});
    check_golden64(
        "complex_acos", 2, 2, false, eval_complex_acos, nullptr,
        {{0, ulpgrad::fp64::complex_acos_re_error_bounds,
          ulpgrad::fp64::complex_acos_re_error_bounds_count,
          ulpgrad::fp64::complex_acos_re_max_ulp, "complex_acos re"},
         {1, ulpgrad::fp64::complex_acos_im_error_bounds,
          ulpgrad::fp64::complex_acos_im_error_bounds_count,
          ulpgrad::fp64::complex_acos_im_max_ulp, "complex_acos im"}},
        {});
    check_golden64(
        "complex_atan", 2, 2, false, eval_complex_atan, nullptr,
        {{0, ulpgrad::fp64::complex_atan_re_error_bounds,
          ulpgrad::fp64::complex_atan_re_error_bounds_count,
          ulpgrad::fp64::complex_atan_re_max_ulp, "complex_atan re"},
         {1, ulpgrad::fp64::complex_atan_im_error_bounds,
          ulpgrad::fp64::complex_atan_im_error_bounds_count,
          ulpgrad::fp64::complex_atan_im_max_ulp, "complex_atan im"}},
        {});
    check_golden64(
        "complex_sinh", 2, 2, false, eval_complex_sinh, nullptr,
        {{0, ulpgrad::fp64::complex_sinh_re_error_bounds,
          ulpgrad::fp64::complex_sinh_re_error_bounds_count,
          ulpgrad::fp64::complex_sinh_re_max_ulp, "complex_sinh re"},
         {1, ulpgrad::fp64::complex_sinh_im_error_bounds,
          ulpgrad::fp64::complex_sinh_im_error_bounds_count,
          ulpgrad::fp64::complex_sinh_im_max_ulp, "complex_sinh im"}},
        {});
    check_golden64(
        "complex_cosh", 2, 2, false, eval_complex_cosh, nullptr,
        {{0, ulpgrad::fp64::complex_cosh_re_error_bounds,
          ulpgrad::fp64::complex_cosh_re_error_bounds_count,
          ulpgrad::fp64::complex_cosh_re_max_ulp, "complex_cosh re"},
         {1, ulpgrad::fp64::complex_cosh_im_error_bounds,
          ulpgrad::fp64::complex_cosh_im_error_bounds_count,
          ulpgrad::fp64::complex_cosh_im_max_ulp, "complex_cosh im"}},
        {});
    check_golden64(
        "complex_tanh", 2, 2, false, eval_complex_tanh, nullptr,
        {{0, ulpgrad::fp64::complex_tanh_re_error_bounds,
          ulpgrad::fp64::complex_tanh_re_error_bounds_count,
          ulpgrad::fp64::complex_tanh_re_max_ulp, "complex_tanh re"},
         {1, ulpgrad::fp64::complex_tanh_im_error_bounds,
          ulpgrad::fp64::complex_tanh_im_error_bounds_count,
          ulpgrad::fp64::complex_tanh_im_max_ulp, "complex_tanh im"}},
        {});
    check_golden64(
        "complex_asinh", 2, 2, false, eval_complex_asinh, nullptr,
        {{0, ulpgrad::fp64::complex_asinh_re_error_bounds,
          ulpgrad::fp64::complex_asinh_re_error_bounds_count,
          ulpgrad::fp64::complex_asinh_re_max_ulp, "complex_asinh re"},
         {1, ulpgrad::fp64::complex_asinh_im_error_bounds,
          ulpgrad::fp64::complex_asinh_im_error_bounds_count,
          ulpgrad::fp64::complex_asinh_im_max_ulp, "complex_asinh im"}},
        {});
    check_golden64(
        "complex_acosh", 2, 2, false, eval_complex_acosh, nullptr,
        {{0, ulpgrad::fp64::complex_acosh_re_error_bounds,
          ulpgrad::fp64::complex_acosh_re_error_bounds_count,
          ulpgrad::fp64::complex_acosh_re_max_ulp, "complex_acosh re"},
         {1, ulpgrad::fp64::complex_acosh_im_error_bounds,
          ulpgrad::fp64::complex_acosh_im_error_bounds_count,
          ulpgrad::fp64::complex_acosh_im_max_ulp, "complex_acosh im"}},
        {});
    check_golden64(
        "complex_atanh", 2, 2, false, eval_complex_atanh, nullptr,
        {{0, ulpgrad::fp64::complex_atanh_re_error_bounds,
          ulpgrad::fp64::complex_atanh_re_error_bounds_count,
          ulpgrad::fp64::complex_atanh_re_max_ulp, "complex_atanh re"},
         {1, ulpgrad::fp64::complex_atanh_im_error_bounds,
          ulpgrad::fp64::complex_atanh_im_error_bounds_count,
          ulpgrad::fp64::complex_atanh_im_max_ulp, "complex_atanh im"}},
        {});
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

namespace {

void expect_pow_bits(complex base, complex exponent, std::uint64_t re, std::uint64_t im,
                     const char* what) {
    SCOPED_TRACE(what);
    const complex got = ulpgrad::fp64::pow(base, exponent);
    EXPECT_EQ(bits_of(got.re), re) << what;
    EXPECT_EQ(bits_of(got.im), im) << what;
}

void expect_pair_bits(complex got, std::uint64_t re, std::uint64_t im, const char* what) {
    SCOPED_TRACE(what);
    EXPECT_EQ(bits_of(got.re), re) << what;
    EXPECT_EQ(bits_of(got.im), im) << what;
}

}  // namespace

TEST(Fp64ComplexAnalyticSpecials, ExpLogRootsTable) {
    const double pi = from_bits(kPiBits);
    expect_pair_bits(ulpgrad::fp64::exp(complex{from_bits(kPosInf), 0.0}), kPosInf,
                     kPosZero, "exp(+inf,+0)");
    expect_pair_bits(ulpgrad::fp64::exp(complex{from_bits(kNegInf), -0.0}), kPosZero,
                     kNegZero, "exp(-inf,-0)");
    expect_pair_bits(ulpgrad::fp64::exp(complex{from_bits(kPosInf), from_bits(kPosInf)}),
                     kPosInf, kQuietNan, "exp(+inf,+inf)");
    expect_pair_bits(ulpgrad::fp64::exp(complex{from_bits(kNegInf), from_bits(kPosInf)}),
                     kPosZero, kPosZero, "exp(-inf,+inf)");
    expect_pair_bits(ulpgrad::fp64::exp(complex{from_bits(kNegInf), from_bits(kNegInf)}),
                     kPosZero, kNegZero, "exp(-inf,-inf)");
    expect_pair_bits(ulpgrad::fp64::exp(complex{1.0, from_bits(kPosInf)}), kQuietNan,
                     kQuietNan, "exp(1,+inf)");
    expect_pair_bits(ulpgrad::fp64::log(complex{0.0, 0.0}), 0xFFF0000000000000ull,
                     kPosZero, "log(+0,+0)");
    expect_pair_bits(ulpgrad::fp64::log(complex{0.0, -0.0}), 0xFFF0000000000000ull,
                     kNegZero, "log(+0,-0)");
    expect_pair_bits(ulpgrad::fp64::log(complex{-0.0, 0.0}), 0xFFF0000000000000ull,
                     kPiBits, "log(-0,+0)");
    expect_pair_bits(ulpgrad::fp64::log(complex{-0.0, -0.0}), 0xFFF0000000000000ull,
                     kPiBits | 0x8000000000000000ull, "log(-0,-0)");
    expect_pair_bits(ulpgrad::fp64::log(complex{from_bits(kPosInf), 0.0}), kPosInf,
                     kPosZero, "log(+inf,+0)");
    expect_pair_bits(ulpgrad::fp64::log(complex{from_bits(kNegInf), 0.0}), kPosInf,
                     kPiBits, "log(-inf,+0)");
    expect_pair_bits(ulpgrad::fp64::log(complex{from_bits(kNegInf), -0.0}), kPosInf,
                     kPiBits | 0x8000000000000000ull, "log(-inf,-0)");
    expect_pair_bits(ulpgrad::fp64::log(complex{from_bits(kNegInf), 2.0}), kPosInf,
                     kPiBits, "log(-inf,2)");
    expect_pair_bits(ulpgrad::fp64::log(complex{2.0, from_bits(kPosInf)}), kPosInf,
                     kHalfPiBits, "log(2,+inf)");
    expect_pair_bits(ulpgrad::fp64::log(complex{-2.0, from_bits(kNegInf)}), kPosInf,
                     kHalfPiBits | 0x8000000000000000ull, "log(-2,-inf)");
    expect_pair_bits(ulpgrad::fp64::log(complex{0.0, 1.0}), 0, kHalfPiBits,
                     "log(+0,1)");
    expect_pair_bits(ulpgrad::fp64::log(complex{-0.0, -1.0}), 0,
                     kHalfPiBits | 0x8000000000000000ull, "log(-0,-1)");
    expect_pair_bits(ulpgrad::fp64::log2(complex{0.0, 0.0}), 0xFFF0000000000000ull,
                     kPosZero, "log2(+0,+0)");
    expect_pair_bits(ulpgrad::fp64::log2(complex{1.0, -0.0}), kPosZero, kNegZero,
                     "log2(1,-0)");
    expect_pair_bits(ulpgrad::fp64::log10(complex{0.0, -0.0}), 0xFFF0000000000000ull,
                     kNegZero, "log10(+0,-0)");
    expect_pair_bits(ulpgrad::fp64::log10(complex{1.0, 0.0}), kPosZero, kPosZero,
                     "log10(1,+0)");
    expect_pair_bits(ulpgrad::fp64::sqrt(complex{0.0, 0.0}), kPosZero, kPosZero,
                     "sqrt(+0,+0)");
    expect_pair_bits(ulpgrad::fp64::sqrt(complex{0.0, -0.0}), kPosZero, kNegZero,
                     "sqrt(+0,-0)");
    expect_pair_bits(ulpgrad::fp64::sqrt(complex{-0.0, 0.0}), kPosZero, kPosZero,
                     "sqrt(-0,+0)");
    expect_pair_bits(ulpgrad::fp64::sqrt(complex{-0.0, -0.0}), kPosZero, kNegZero,
                     "sqrt(-0,-0)");
    expect_pair_bits(ulpgrad::fp64::sqrt(complex{4.0, 0.0}), kTwo, kPosZero,
                     "sqrt(4,+0)");
    expect_pair_bits(ulpgrad::fp64::sqrt(complex{4.0, -0.0}), kTwo, kNegZero,
                     "sqrt(4,-0)");
    expect_pair_bits(ulpgrad::fp64::sqrt(complex{-4.0, 0.0}), kPosZero, kTwo,
                     "sqrt(-4,+0)");
    expect_pair_bits(ulpgrad::fp64::sqrt(complex{-4.0, -0.0}), kPosZero,
                     kTwo | 0x8000000000000000ull, "sqrt(-4,-0)");
    expect_pair_bits(ulpgrad::fp64::sqrt(complex{from_bits(kPosInf), 3.0}), kPosInf,
                     kPosZero, "sqrt(+inf,3)");
    expect_pair_bits(ulpgrad::fp64::sqrt(complex{from_bits(kPosInf), -3.0}), kPosInf,
                     kNegZero, "sqrt(+inf,-3)");
    expect_pair_bits(ulpgrad::fp64::sqrt(complex{from_bits(kNegInf), 3.0}), kPosZero,
                     kPosInf, "sqrt(-inf,3)");
    expect_pair_bits(ulpgrad::fp64::sqrt(complex{from_bits(kNegInf), -3.0}), kPosZero,
                     kNegInf, "sqrt(-inf,-3)");
    expect_pair_bits(ulpgrad::fp64::sqrt(complex{2.0, from_bits(kPosInf)}), kPosInf,
                     kPosInf, "sqrt(2,+inf)");
    expect_pair_bits(ulpgrad::fp64::sqrt(complex{-2.0, from_bits(kNegInf)}), kPosInf,
                     kNegInf, "sqrt(-2,-inf)");
    expect_pair_bits(ulpgrad::fp64::rsqrt(complex{0.0, 0.0}), kPosInf, kPosZero,
                     "rsqrt(+0,+0)");
    expect_pair_bits(ulpgrad::fp64::rsqrt(complex{-0.0, -0.0}), kPosInf, kPosZero,
                     "rsqrt(-0,-0)");
    expect_pair_bits(ulpgrad::fp64::rsqrt(complex{4.0, 0.0}), 0x3FE0000000000000ull,
                     kPosZero, "rsqrt(4,+0)");
    expect_pair_bits(ulpgrad::fp64::rsqrt(complex{-4.0, 0.0}), kPosZero,
                     0xBFE0000000000000ull, "rsqrt(-4,+0)");
    (void)pi;
}

TEST(Fp64ComplexAnalyticSpecials, TrigAndHyperbolicTable) {
    complex s{0.0, 0.0};
    complex c{0.0, 0.0};
    ulpgrad::fp64::sincos(complex{from_bits(kPosInf), 0.0}, &s, &c);
    expect_pair_bits(s, kQuietNan, kPosZero, "sincos(+inf,+0) sin");
    expect_pair_bits(c, kQuietNan, kNegZero, "sincos(+inf,+0) cos");
    ulpgrad::fp64::sincos(complex{from_bits(kPosInf), -0.0}, &s, &c);
    expect_pair_bits(s, kQuietNan, kNegZero, "sincos(+inf,-0) sin");
    expect_pair_bits(c, kQuietNan, kPosZero, "sincos(+inf,-0) cos");
    ulpgrad::fp64::sincos(complex{from_bits(kNegInf), 0.0}, &s, &c);
    expect_pair_bits(c, kQuietNan, kPosZero, "sincos(-inf,+0) cos");
    ulpgrad::fp64::sincos(complex{from_bits(kPosInf), from_bits(kPosInf)}, &s, &c);
    expect_pair_bits(s, kQuietNan, kPosInf, "sincos(+inf,+inf) sin");
    expect_pair_bits(c, kPosInf, kQuietNan, "sincos(+inf,+inf) cos");
    ulpgrad::fp64::sincos(complex{from_bits(kPosInf), from_bits(kNegInf)}, &s, &c);
    expect_pair_bits(s, kQuietNan, kNegInf, "sincos(+inf,-inf) sin");
    expect_pair_bits(c, kPosInf, kQuietNan, "sincos(+inf,-inf) cos");
    ulpgrad::fp64::sincos(complex{from_bits(kPosInf), 2.0}, &s, &c);
    expect_pair_bits(s, kQuietNan, kQuietNan, "sincos(+inf,2) sin");
    expect_pair_bits(c, kQuietNan, kQuietNan, "sincos(+inf,2) cos");

    expect_pair_bits(ulpgrad::fp64::sin(complex{-0.0, 1.5}), kNegZero,
                     bits_of(ulpgrad::fp64::sinh(1.5)), "sin(-0,1.5)");
    expect_pair_bits(ulpgrad::fp64::cos(complex{0.0, 1.5}),
                     bits_of(ulpgrad::fp64::cosh(1.5)), kNegZero, "cos(+0,1.5)");
    expect_pair_bits(ulpgrad::fp64::cos(complex{0.0, -1.5}),
                     bits_of(ulpgrad::fp64::cosh(1.5)), kPosZero, "cos(+0,-1.5)");
    expect_pair_bits(ulpgrad::fp64::tan(complex{from_bits(kPosInf), from_bits(kPosInf)}),
                     kPosZero, kOne, "tan(+inf,+inf)");
    expect_pair_bits(ulpgrad::fp64::tan(complex{from_bits(kNegInf), from_bits(kPosInf)}),
                     kNegZero, kOne, "tan(-inf,+inf)");
    expect_pair_bits(ulpgrad::fp64::tan(complex{from_bits(kNegInf), from_bits(kNegInf)}),
                     kNegZero, kNegOne, "tan(-inf,-inf)");
    expect_pair_bits(ulpgrad::fp64::tan(complex{from_bits(kPosInf), 0.0}), kQuietNan,
                     kQuietNan, "tan(+inf,+0)");
    expect_pair_bits(ulpgrad::fp64::tan(complex{from_bits(kPosInf), 2.0}), kQuietNan,
                     kQuietNan, "tan(+inf,2)");
    expect_pair_bits(ulpgrad::fp64::tan(complex{0.0, from_bits(kPosInf)}), kPosZero,
                     kOne, "tan(0,+inf)");
    expect_pair_bits(ulpgrad::fp64::tan(complex{-0.0, from_bits(kNegInf)}), kNegZero,
                     kNegOne, "tan(-0,-inf)");
    expect_pair_bits(ulpgrad::fp64::tan(complex{0.0, 800.0}), kPosZero, kOne,
                     "tan(0,800)");
    expect_pair_bits(ulpgrad::fp64::tan(complex{-0.0, -800.0}), kNegZero, kNegOne,
                     "tan(-0,-800)");
    expect_pair_bits(ulpgrad::fp64::tan(complex{2.0, 0.0}),
                     bits_of(ulpgrad::fp64::tan(2.0)), kPosZero, "tan(2,+0)");
    expect_pair_bits(ulpgrad::fp64::tan(complex{2.0, -0.0}),
                     bits_of(ulpgrad::fp64::tan(2.0)), kNegZero, "tan(2,-0)");

    expect_pair_bits(ulpgrad::fp64::sinh(complex{0.0, from_bits(kPosInf)}),
                     kPosZero, kQuietNan, "sinh(+0,+inf)");
    expect_pair_bits(ulpgrad::fp64::sinh(complex{-0.0, from_bits(kPosInf)}),
                     kNegZero, kQuietNan, "sinh(-0,+inf)");
    expect_pair_bits(ulpgrad::fp64::cosh(complex{0.0, from_bits(kPosInf)}),
                     kQuietNan, kPosZero, "cosh(+0,+inf)");
    expect_pair_bits(ulpgrad::fp64::cosh(complex{-0.0, from_bits(kPosInf)}),
                     kQuietNan, kNegZero, "cosh(-0,+inf)");
    expect_pair_bits(ulpgrad::fp64::sinh(complex{from_bits(kPosInf), from_bits(kNegInf)}),
                     kPosInf, kQuietNan, "sinh(+inf,-inf)");
    expect_pair_bits(ulpgrad::fp64::sinh(complex{from_bits(kNegInf), from_bits(kPosInf)}),
                     kNegInf, kQuietNan, "sinh(-inf,+inf)");
    expect_pair_bits(ulpgrad::fp64::cosh(complex{from_bits(kNegInf), from_bits(kPosInf)}),
                     kPosInf, kQuietNan, "cosh(-inf,+inf)");
    expect_pair_bits(ulpgrad::fp64::sinh(complex{from_bits(kPosInf), -0.0}), kPosInf,
                     kNegZero, "sinh(+inf,-0)");
    expect_pair_bits(ulpgrad::fp64::cosh(complex{from_bits(kPosInf), 0.0}), kPosInf,
                     kPosZero, "cosh(+inf,+0)");
    expect_pair_bits(ulpgrad::fp64::cosh(complex{from_bits(kNegInf), 0.0}), kPosInf,
                     kNegZero, "cosh(-inf,+0)");
    expect_pair_bits(ulpgrad::fp64::sinh(complex{from_bits(kNegInf), 1.0}), kNegInf,
                     kPosInf, "sinh(-inf,1)");
    expect_pair_bits(ulpgrad::fp64::cosh(complex{from_bits(kNegInf), 1.0}), kPosInf,
                     kNegInf, "cosh(-inf,1)");
    expect_pair_bits(ulpgrad::fp64::sinh(complex{800.0, 3.0}), kNegInf, kPosInf,
                     "sinh(800,3)");
    expect_pair_bits(ulpgrad::fp64::cosh(complex{800.0, 3.0}), kNegInf, kPosInf,
                     "cosh(800,3)");
    expect_pair_bits(ulpgrad::fp64::sinh(complex{800.0, 0.0}), kPosInf, kPosZero,
                     "sinh(800,+0)");
    expect_pair_bits(ulpgrad::fp64::cosh(complex{-800.0, 0.0}), kPosInf, kNegZero,
                     "cosh(-800,+0)");

    expect_pair_bits(ulpgrad::fp64::tanh(complex{from_bits(kPosInf), from_bits(kPosInf)}),
                     kOne, kPosZero, "tanh(+inf,+inf)");
    expect_pair_bits(ulpgrad::fp64::tanh(complex{from_bits(kNegInf), from_bits(kNegInf)}),
                     kNegOne, kNegZero, "tanh(-inf,-inf)");
    expect_pair_bits(ulpgrad::fp64::tanh(complex{from_bits(kPosInf), 2.0}), kOne,
                     kNegZero, "tanh(+inf,2)");
    expect_pair_bits(ulpgrad::fp64::tanh(complex{from_bits(kNegInf), 2.0}), kNegOne,
                     kNegZero, "tanh(-inf,2)");
    expect_pair_bits(ulpgrad::fp64::tanh(complex{2.0, from_bits(kPosInf)}), kQuietNan,
                     kQuietNan, "tanh(2,+inf)");
    expect_pair_bits(ulpgrad::fp64::tanh(complex{2.0, from_bits(kNegInf)}), kQuietNan,
                     kQuietNan, "tanh(2,-inf)");
    expect_pair_bits(ulpgrad::fp64::tanh(complex{2.0, 0.0}),
                     bits_of(ulpgrad::fp64::tanh(2.0)), kPosZero, "tanh(2,+0)");
    expect_pair_bits(ulpgrad::fp64::tanh(complex{0.0, 2.0}), kPosZero,
                     bits_of(ulpgrad::fp64::tan(2.0)), "tanh(+0,2)");
    expect_pair_bits(ulpgrad::fp64::tanh(complex{-0.0, -0.0}), kNegZero, kNegZero,
                     "tanh(-0,-0)");
    expect_pair_bits(ulpgrad::fp64::tanh(complex{0.0, -0.0}), kPosZero, kNegZero,
                     "tanh(+0,-0)");
    expect_pair_bits(ulpgrad::fp64::tanh(complex{800.0, 2.0}), kOne, kNegZero,
                     "tanh(800,2)");
    expect_pair_bits(ulpgrad::fp64::tanh(complex{-800.0, 2.0}), kNegOne, kNegZero,
                     "tanh(-800,2)");
    expect_pair_bits(ulpgrad::fp64::tanh(complex{800.0, 1.0}), kOne, kPosZero,
                     "tanh(800,1)");
    expect_pair_bits(ulpgrad::fp64::tanh(complex{800.0, 0.0}),
                     bits_of(ulpgrad::fp64::tanh(800.0)), kPosZero, "tanh(800,+0)");
}

TEST(Fp64ComplexAnalyticSpecials, InverseTrigTable) {
    const std::uint64_t neg_half_pi = kHalfPiBits | 0x8000000000000000ull;
    const std::uint64_t neg_pi = kPiBits | 0x8000000000000000ull;
    const std::uint64_t neg_quarter_pi = kQuarterPiBits | 0x8000000000000000ull;
    const std::uint64_t neg_three_quarter_pi = kThreeQuarterPiBits | 0x8000000000000000ull;
    const double ac2 = ulpgrad::fp64::acosh(2.0);
    expect_pair_bits(ulpgrad::fp64::asin(complex{1.0, 0.0}), kHalfPiBits, kPosZero,
                     "asin(1,+0)");
    expect_pair_bits(ulpgrad::fp64::asin(complex{1.0, -0.0}), kHalfPiBits, kNegZero,
                     "asin(1,-0)");
    expect_pair_bits(ulpgrad::fp64::asin(complex{-1.0, 0.0}), neg_half_pi, kPosZero,
                     "asin(-1,+0)");
    expect_pair_bits(ulpgrad::fp64::asin(complex{2.0, 0.0}), kHalfPiBits, bits_of(ac2),
                     "asin(2,+0)");
    expect_pair_bits(ulpgrad::fp64::asin(complex{2.0, -0.0}), kHalfPiBits,
                     bits_of(-ac2), "asin(2,-0)");
    expect_pair_bits(ulpgrad::fp64::asin(complex{-2.0, 0.0}), neg_half_pi, bits_of(ac2),
                     "asin(-2,+0)");
    expect_pair_bits(ulpgrad::fp64::asin(complex{0.0, 0.5}), kPosZero,
                     bits_of(ulpgrad::fp64::asinh(0.5)), "asin(0,0.5)");
    expect_pair_bits(ulpgrad::fp64::asin(complex{-0.0, from_bits(kPosInf)}), kNegZero,
                     kPosInf, "asin(-0,+inf)");
    expect_pair_bits(ulpgrad::fp64::asin(complex{2.0, from_bits(kPosInf)}), kPosZero,
                     kPosInf, "asin(2,+inf)");
    expect_pair_bits(ulpgrad::fp64::asin(complex{-2.0, from_bits(kNegInf)}), kNegZero,
                     kNegInf, "asin(-2,-inf)");
    expect_pair_bits(ulpgrad::fp64::asin(complex{from_bits(kPosInf), from_bits(kPosInf)}),
                     kQuarterPiBits, kPosInf, "asin(+inf,+inf)");
    expect_pair_bits(ulpgrad::fp64::asin(complex{from_bits(kNegInf), from_bits(kNegInf)}),
                     neg_quarter_pi, kNegInf, "asin(-inf,-inf)");
    expect_pair_bits(ulpgrad::fp64::asin(complex{from_bits(kNegInf), 2.0}), neg_half_pi,
                     kPosInf, "asin(-inf,2)");
    expect_pair_bits(ulpgrad::fp64::acos(complex{2.0, 0.0}), kPosZero, bits_of(-ac2),
                     "acos(2,+0)");
    expect_pair_bits(ulpgrad::fp64::acos(complex{2.0, -0.0}), kPosZero, bits_of(ac2),
                     "acos(2,-0)");
    expect_pair_bits(ulpgrad::fp64::acos(complex{-2.0, 0.0}), kPiBits, bits_of(-ac2),
                     "acos(-2,+0)");
    expect_pair_bits(ulpgrad::fp64::acos(complex{1.0, 0.0}), kPosZero, kNegZero,
                     "acos(1,+0)");
    expect_pair_bits(ulpgrad::fp64::acos(complex{0.0, 0.0}), kHalfPiBits, kNegZero,
                     "acos(0,+0)");
    expect_pair_bits(ulpgrad::fp64::acos(complex{-1.0, 0.0}), kPiBits, kNegZero,
                     "acos(-1,+0)");
    expect_pair_bits(ulpgrad::fp64::acos(complex{2.0, from_bits(kPosInf)}), kHalfPiBits,
                     kNegInf, "acos(2,+inf)");
    expect_pair_bits(ulpgrad::fp64::acos(complex{from_bits(kNegInf), from_bits(kPosInf)}),
                     kThreeQuarterPiBits, kNegInf, "acos(-inf,+inf)");
    expect_pair_bits(ulpgrad::fp64::acos(complex{from_bits(kPosInf), from_bits(kNegInf)}),
                     kQuarterPiBits, kPosInf, "acos(+inf,-inf)");
    expect_pair_bits(ulpgrad::fp64::acos(complex{0.0, 2.0}), kHalfPiBits,
                     bits_of(-ulpgrad::fp64::asinh(2.0)), "acos(0,2)");
    expect_pair_bits(ulpgrad::fp64::acos(complex{0.0, -2.0}), kHalfPiBits,
                     bits_of(ulpgrad::fp64::asinh(2.0)), "acos(0,-2)");
    expect_pair_bits(ulpgrad::fp64::acos(complex{from_bits(kPosInf), 0.0}), kPosZero,
                     kNegInf, "acos(+inf,+0)");
    expect_pair_bits(ulpgrad::fp64::acos(complex{from_bits(kNegInf), 0.0}), kPiBits,
                     kNegInf, "acos(-inf,+0)");
    expect_pair_bits(ulpgrad::fp64::acos(complex{from_bits(kPosInf), 2.0}), kPosZero,
                     kNegInf, "acos(+inf,2)");
    expect_pair_bits(ulpgrad::fp64::acos(complex{from_bits(kNegInf), 2.0}), kPiBits,
                     kNegInf, "acos(-inf,2)");
    expect_pair_bits(ulpgrad::fp64::acos(complex{from_bits(kPosInf), -2.0}), kPosZero,
                     kPosInf, "acos(+inf,-2)");
    expect_pair_bits(ulpgrad::fp64::acos(complex{from_bits(kNegInf), -2.0}), kPiBits,
                     kPosInf, "acos(-inf,-2)");

    {
        const complex z = ulpgrad::fp64::atan(complex{-0.0, 2.0});
        EXPECT_EQ(bits_of(z.re), neg_half_pi);
        const double expected = 0.5 * std::log1p(2.0);
        EXPECT_LE(ulp_distance64(z.im, expected), 2ull);
    }
    expect_pair_bits(ulpgrad::fp64::atan(complex{0.0, 1.0}), kPosZero, kPosInf,
                     "atan(+0,1)");
    expect_pair_bits(ulpgrad::fp64::atan(complex{-0.0, 1.0}), kNegZero, kPosInf,
                     "atan(-0,1)");
    expect_pair_bits(ulpgrad::fp64::atan(complex{-0.0, -1.0}), kNegZero, kNegInf,
                     "atan(-0,-1)");
    expect_pair_bits(ulpgrad::fp64::atan(complex{0.0, from_bits(kPosInf)}), kHalfPiBits,
                     kPosZero, "atan(+0,+inf)");
    expect_pair_bits(ulpgrad::fp64::atan(complex{-0.0, from_bits(kNegInf)}), neg_half_pi,
                     kNegZero, "atan(-0,-inf)");
    expect_pair_bits(ulpgrad::fp64::atan(complex{2.0, from_bits(kPosInf)}), kHalfPiBits,
                     kPosZero, "atan(2,+inf)");
    expect_pair_bits(ulpgrad::fp64::atan(complex{-2.0, from_bits(kNegInf)}), neg_half_pi,
                     kNegZero, "atan(-2,-inf)");
    expect_pair_bits(ulpgrad::fp64::atan(complex{from_bits(kPosInf), 2.0}), kHalfPiBits,
                     kPosZero, "atan(+inf,2)");
    expect_pair_bits(ulpgrad::fp64::atan(complex{from_bits(kNegInf), 2.0}), neg_half_pi,
                     kPosZero, "atan(-inf,2)");
    expect_pair_bits(ulpgrad::fp64::atan(complex{from_bits(kNegInf), -2.0}), neg_half_pi,
                     kNegZero, "atan(-inf,-2)");
    expect_pair_bits(ulpgrad::fp64::atan(complex{2.0, 0.0}),
                     bits_of(ulpgrad::fp64::atan(2.0)), kPosZero, "atan(2,+0)");
    {
        const complex z = ulpgrad::fp64::atan(complex{0.8, 0.35});
        const double ratio =
            ((1.35 * 1.35) + 0.64) / ((0.65 * 0.65) + 0.64);
        const double expected_im = 0.25 * std::log(ratio);
        EXPECT_LE(ulp_distance64(z.im, expected_im), 4ull);
    }

    expect_pair_bits(ulpgrad::fp64::asinh(complex{2.0, 0.0}),
                     bits_of(ulpgrad::fp64::asinh(2.0)), kPosZero, "asinh(2,+0)");
    expect_pair_bits(ulpgrad::fp64::asinh(complex{-0.0, 0.5}), kNegZero,
                     bits_of(ulpgrad::fp64::asin(0.5)), "asinh(-0,0.5)");
    expect_pair_bits(ulpgrad::fp64::asinh(complex{0.0, 2.0}), bits_of(ac2),
                     kHalfPiBits, "asinh(+0,2)");
    expect_pair_bits(ulpgrad::fp64::asinh(complex{-0.0, 2.0}), bits_of(-ac2),
                     kHalfPiBits, "asinh(-0,2)");
    expect_pair_bits(ulpgrad::fp64::asinh(complex{-2.0, from_bits(kPosInf)}),
                     kNegInf, kHalfPiBits, "asinh(-2,+inf)");
    expect_pair_bits(ulpgrad::fp64::asinh(complex{2.0, from_bits(kNegInf)}),
                     kPosInf, neg_half_pi, "asinh(2,-inf)");
    expect_pair_bits(ulpgrad::fp64::asinh(complex{from_bits(kPosInf), 2.0}),
                     kPosInf, kPosZero, "asinh(+inf,2)");
    expect_pair_bits(ulpgrad::fp64::asinh(complex{from_bits(kNegInf), -2.0}),
                     kNegInf, kNegZero, "asinh(-inf,-2)");
    expect_pair_bits(ulpgrad::fp64::asinh(complex{from_bits(kNegInf), from_bits(kPosInf)}),
                     kNegInf, kQuarterPiBits, "asinh(-inf,+inf)");
    expect_pair_bits(ulpgrad::fp64::asinh(complex{from_bits(kPosInf), from_bits(kNegInf)}),
                     kPosInf, neg_quarter_pi, "asinh(+inf,-inf)");

    expect_pair_bits(ulpgrad::fp64::acosh(complex{2.0, 0.0}), bits_of(ac2), kPosZero,
                     "acosh(2,+0)");
    expect_pair_bits(ulpgrad::fp64::acosh(complex{2.0, -0.0}), bits_of(ac2), kNegZero,
                     "acosh(2,-0)");
    expect_pair_bits(ulpgrad::fp64::acosh(complex{1.0, 0.0}), kPosZero, kPosZero,
                     "acosh(1,+0)");
    expect_pair_bits(ulpgrad::fp64::acosh(complex{1.0, -0.0}), kPosZero, kNegZero,
                     "acosh(1,-0)");
    expect_pair_bits(ulpgrad::fp64::acosh(complex{0.5, 0.0}), kPosZero,
                     bits_of(ulpgrad::fp64::acos(0.5)), "acosh(0.5,+0)");
    expect_pair_bits(ulpgrad::fp64::acosh(complex{0.5, -0.0}), kPosZero,
                     bits_of(-ulpgrad::fp64::acos(0.5)), "acosh(0.5,-0)");
    expect_pair_bits(ulpgrad::fp64::acosh(complex{-2.0, 0.0}), bits_of(ac2), kPiBits,
                     "acosh(-2,+0)");
    expect_pair_bits(ulpgrad::fp64::acosh(complex{-2.0, -0.0}), bits_of(ac2), neg_pi,
                     "acosh(-2,-0)");
    expect_pair_bits(ulpgrad::fp64::acosh(complex{2.0, from_bits(kPosInf)}), kPosInf,
                     kHalfPiBits, "acosh(2,+inf)");
    expect_pair_bits(ulpgrad::fp64::acosh(complex{from_bits(kPosInf), from_bits(kPosInf)}),
                     kPosInf, kQuarterPiBits, "acosh(+inf,+inf)");
    expect_pair_bits(ulpgrad::fp64::acosh(complex{from_bits(kNegInf), from_bits(kPosInf)}),
                     kPosInf, kThreeQuarterPiBits, "acosh(-inf,+inf)");
    expect_pair_bits(ulpgrad::fp64::acosh(complex{from_bits(kNegInf), from_bits(kNegInf)}),
                     kPosInf, neg_three_quarter_pi, "acosh(-inf,-inf)");
    expect_pair_bits(ulpgrad::fp64::acosh(complex{0.0, 2.0}),
                     bits_of(ulpgrad::fp64::asinh(2.0)), kHalfPiBits, "acosh(0,2)");
    expect_pair_bits(ulpgrad::fp64::acosh(complex{0.0, -2.0}),
                     bits_of(ulpgrad::fp64::asinh(2.0)), neg_half_pi, "acosh(0,-2)");
    expect_pair_bits(ulpgrad::fp64::acosh(complex{from_bits(kPosInf), 2.0}), kPosInf,
                     kPosZero, "acosh(+inf,2)");
    expect_pair_bits(ulpgrad::fp64::acosh(complex{from_bits(kNegInf), 2.0}), kPosInf,
                     kPiBits, "acosh(-inf,2)");
    expect_pair_bits(ulpgrad::fp64::acosh(complex{from_bits(kNegInf), -2.0}), kPosInf,
                     neg_pi, "acosh(-inf,-2)");
    expect_pair_bits(ulpgrad::fp64::acosh(complex{-1.0, from_bits(kPosInf)}), kPosInf,
                     kHalfPiBits, "acosh(-1,+inf)");

    expect_pair_bits(ulpgrad::fp64::atanh(complex{0.5, 0.0}),
                     bits_of(ulpgrad::fp64::atanh(0.5)), kPosZero, "atanh(0.5,+0)");
    expect_pair_bits(ulpgrad::fp64::atanh(complex{1.0, 0.0}), kPosInf, kPosZero,
                     "atanh(1,+0)");
    expect_pair_bits(ulpgrad::fp64::atanh(complex{-1.0, 0.0}), kNegInf, kPosZero,
                     "atanh(-1,+0)");
    expect_pair_bits(ulpgrad::fp64::atanh(complex{1.0, -0.0}), kPosInf, kNegZero,
                     "atanh(1,-0)");
    {
        const complex z1 = ulpgrad::fp64::atanh(complex{2.0, 0.0});
        const double expected_half = 0.5 * std::log(3.0);
        EXPECT_LE(ulp_distance64(z1.re, expected_half), 2ull);
        EXPECT_EQ(bits_of(z1.im), kHalfPiBits);
        const complex z2 = ulpgrad::fp64::atanh(complex{-2.0, 0.0});
        EXPECT_LE(ulp_distance64(z2.re, -expected_half), 2ull);
        EXPECT_EQ(bits_of(z2.im), kHalfPiBits);
        const complex z3 = ulpgrad::fp64::atanh(complex{0.8, 0.35});
        const double expected_im =
            0.5 * (std::atan2(0.35, 1.8) + std::atan2(0.35, 0.2));
        EXPECT_LE(ulp_distance64(z3.im, expected_im), 4ull);
    }
    expect_pair_bits(ulpgrad::fp64::atanh(complex{2.0, from_bits(kPosInf)}), kPosZero,
                     kHalfPiBits, "atanh(2,+inf)");
    expect_pair_bits(ulpgrad::fp64::atanh(complex{-2.0, from_bits(kPosInf)}), kNegZero,
                     kHalfPiBits, "atanh(-2,+inf)");
    expect_pair_bits(ulpgrad::fp64::atanh(complex{2.0, from_bits(kNegInf)}), kPosZero,
                     neg_half_pi, "atanh(2,-inf)");
    expect_pair_bits(ulpgrad::fp64::atanh(complex{0.0, 2.0}), kPosZero,
                     bits_of(ulpgrad::fp64::atan(2.0)), "atanh(0,2)");
    expect_pair_bits(ulpgrad::fp64::atanh(complex{-0.0, -2.0}), kNegZero,
                     bits_of(-ulpgrad::fp64::atan(2.0)), "atanh(-0,-2)");
}

TEST(Fp64ComplexAnalyticSpecials, AtanAtanhSubnormalSquaresStayFinite) {
    const double magnitudes[] = {std::ldexp(1.0, -537), std::ldexp(1.0, -520),
                                 std::ldexp(1.0, -511)};
    const std::uint64_t sign_bit = 0x8000000000000000ull;
    for (double magnitude : magnitudes) {
        for (double direction : {1.0, -1.0}) {
            const double value = direction * magnitude;
            const double expected = 0.5 * std::log(2.0 / magnitude);
            const std::uint64_t signed_quarter_pi =
                direction > 0.0 ? kQuarterPiBits : (kQuarterPiBits | sign_bit);
            const complex atan_z = ulpgrad::fp64::atan(complex{value, 1.0});
            EXPECT_FALSE(is_nan_bits(bits_of(atan_z.re)));
            EXPECT_FALSE(is_nan_bits(bits_of(atan_z.im)));
            EXPECT_EQ(bits_of(atan_z.re), signed_quarter_pi);
            EXPECT_LE(ulp_distance64(atan_z.im, expected), 4ull);
            const complex atanh_z = ulpgrad::fp64::atanh(complex{1.0, value});
            EXPECT_FALSE(is_nan_bits(bits_of(atanh_z.re)));
            EXPECT_FALSE(is_nan_bits(bits_of(atanh_z.im)));
            EXPECT_LE(ulp_distance64(atanh_z.re, expected), 4ull);
            EXPECT_EQ(bits_of(atanh_z.im), signed_quarter_pi);
        }
    }
}

TEST(Fp64ComplexAnalyticNan, FirstPayloadPoisonsBothComponents) {
    using Unary = complex (*)(complex);
    const Unary functions[] = {
        &ulpgrad::fp64::exp,  &ulpgrad::fp64::log,   &ulpgrad::fp64::log2,
        &ulpgrad::fp64::log10, &ulpgrad::fp64::sqrt, &ulpgrad::fp64::rsqrt,
        &ulpgrad::fp64::sin,  &ulpgrad::fp64::cos,   &ulpgrad::fp64::tan,
        &ulpgrad::fp64::asin, &ulpgrad::fp64::acos,  &ulpgrad::fp64::atan,
        &ulpgrad::fp64::sinh, &ulpgrad::fp64::cosh,  &ulpgrad::fp64::tanh,
        &ulpgrad::fp64::asinh, &ulpgrad::fp64::acosh, &ulpgrad::fp64::atanh,
    };
    const std::uint64_t payloads[] = {0x7FF8000000000002ull, 0xFFF123456789ABCDull,
                                      0x7FF0000000000001ull};
    for (const Unary function : functions) {
        for (const std::uint64_t p : payloads) {
            const std::uint64_t q = 0x7FF8000000000003ull;
            complex r = function(complex{from_bits(p), 2.0});
            EXPECT_EQ(bits_of(r.re), p) << "first NaN in re";
            EXPECT_EQ(bits_of(r.im), p) << "first NaN in re";
            r = function(complex{2.0, from_bits(p)});
            EXPECT_EQ(bits_of(r.re), p) << "NaN in im";
            EXPECT_EQ(bits_of(r.im), p) << "NaN in im";
            r = function(complex{from_bits(p), from_bits(q)});
            EXPECT_EQ(bits_of(r.re), p) << "first NaN is re";
            EXPECT_EQ(bits_of(r.im), p) << "first NaN is re";
        }
    }
    const std::uint64_t p = 0x7FF8000000000002ull;
    const std::uint64_t q = 0xFFF123456789ABCDull;
    complex s{0.0, 0.0};
    complex c{0.0, 0.0};
    ulpgrad::fp64::sincos(complex{from_bits(p), 2.0}, &s, &c);
    EXPECT_EQ(bits_of(s.re), p);
    EXPECT_EQ(bits_of(s.im), p);
    EXPECT_EQ(bits_of(c.re), p);
    EXPECT_EQ(bits_of(c.im), p);
    ulpgrad::fp64::sincos(complex{2.0, from_bits(q)}, &s, &c);
    EXPECT_EQ(bits_of(s.re), q);
    EXPECT_EQ(bits_of(s.im), q);
    EXPECT_EQ(bits_of(c.re), q);
    EXPECT_EQ(bits_of(c.im), q);
    ulpgrad::fp64::sincos(complex{from_bits(p), from_bits(q)}, &s, &c);
    EXPECT_EQ(bits_of(s.re), p);
    EXPECT_EQ(bits_of(c.im), p);
}

TEST(Fp64ComplexPow, P1P2P3P4AndP7RuleOrder) {
    const std::uint64_t p1 = 0x7FF8000000000002ull;
    const std::uint64_t p2 = 0xFFF123456789ABCDull;
    const std::uint64_t p3 = 0x7FF8000000000004ull;
    const std::uint64_t p4 = 0x7FF8000000000005ull;
    expect_pow_bits(complex{from_bits(p1), 2.0}, complex{0.0, 0.0}, kOne, kPosZero,
                    "P1 over NaN base");
    expect_pow_bits(complex{2.0, 3.0}, complex{-0.0, 0.0}, kOne, kPosZero,
                    "P1 over -0 real");
    expect_pow_bits(complex{2.0, 3.0}, complex{0.0, -0.0}, kOne, kPosZero,
                    "P1 over -0 imag");
    expect_pow_bits(complex{from_bits(kOne), 0.0}, complex{from_bits(p1), 2.0}, kOne,
                    kPosZero, "P2 over NaN exponent");
    expect_pow_bits(complex{from_bits(kOne), -0.0}, complex{from_bits(kPosInf), 2.0},
                    kOne, kPosZero, "P2 over infinite exponent");
    expect_pow_bits(complex{from_bits(kOne), 0.0}, complex{from_bits(kNegInf), -2.0},
                    kOne, kPosZero, "P2 over -inf exponent");
    expect_pow_bits(complex{from_bits(p1), 2.0}, complex{3.0, 4.0}, p1, p1,
                    "P3 first NaN re");
    expect_pow_bits(complex{2.0, from_bits(p2)}, complex{3.0, 4.0}, p2, p2,
                    "P3 first NaN im");
    expect_pow_bits(complex{2.0, 3.0}, complex{from_bits(p3), 4.0}, p3, p3,
                    "P3 first NaN exponent re");
    expect_pow_bits(complex{2.0, 3.0}, complex{4.0, from_bits(p4)}, p4, p4,
                    "P3 first NaN exponent im");
    expect_pow_bits(complex{from_bits(p1), from_bits(p2)},
                    complex{from_bits(p3), from_bits(p4)}, p1, p1, "P3 all NaN order");

    for (const double sx : {0.0, -0.0}) {
        for (const double sy : {0.0, -0.0}) {
            const complex zero{sx, sy};
            expect_pow_bits(zero, complex{2.0, 0.0}, kPosZero, kPosZero, "P4 positive");
            expect_pow_bits(zero, complex{-2.0, 0.0}, kPosInf, kPosZero,
                            "P4 negative");
            expect_pow_bits(zero, complex{from_bits(kPosInf), 0.0}, kPosZero, kPosZero,
                            "P4 +inf");
            expect_pow_bits(zero, complex{from_bits(kNegInf), 0.0}, kPosInf, kPosZero,
                            "P4 -inf");
            expect_pow_bits(zero, complex{2.0, 2.0}, kQuietNan, kQuietNan,
                            "P4 non-real exponent");
            expect_pow_bits(zero, complex{0.0, 2.0}, kQuietNan, kQuietNan,
                            "P4 pure imaginary exponent");
        }
    }
    expect_pow_bits(complex{from_bits(kTwo), 0.0}, complex{from_bits(kPosInf), 0.0},
                    kPosInf, kPosZero, "P7 2^+inf");
    expect_pow_bits(complex{from_bits(kTwo), -0.0}, complex{from_bits(kNegInf), 0.0},
                    kPosZero, kPosZero, "P7 2^-inf");
    expect_pow_bits(complex{0.5, 0.0}, complex{from_bits(kPosInf), 0.0}, kPosZero,
                    kPosZero, "P7 0.5^+inf");
    expect_pow_bits(complex{from_bits(kPosInf), 0.0}, complex{from_bits(kPosInf), 0.0},
                    kPosInf, kPosZero, "P7 +inf^+inf");
    expect_pow_bits(complex{from_bits(kPosInf), -0.0}, complex{from_bits(kNegInf), -0.0},
                    kPosZero, kPosZero, "P7 +inf^-inf");
}

TEST(Fp64ComplexPow, P5IntegerExponentPinnedBitExact) {
    const complex z06{0.6, 0.8};
    expect_pow_bits(complex{0.0, 1.0}, complex{2.0, 0.0}, 0xBFF0000000000000ull,
                    kPosZero, "i^2");
    expect_pow_bits(z06, complex{3.0, 0.0}, 0xBFEDF3B645A1CAC1ull,
                    0x3FD6872B020C49B8ull, "(0.6+0.8i)^3");
    expect_pow_bits(z06, complex{-3.0, 0.0}, 0xBFEDF3B645A1CAC1ull,
                    0xBFD6872B020C49B1ull, "(0.6+0.8i)^-3");
    expect_pow_bits(z06, complex{1048576.0, 0.0}, 0xBFE47B1B781C94D8ull,
                    0xBFE8965681CE481Cull, "(0.6+0.8i)^2^20");
    expect_pow_bits(z06, complex{4503599627370496.0, 0.0}, 0x3FEC2A1B5E36DA34ull,
                    0x3FE5D25E18B343FBull, "(0.6+0.8i)^2^52");
    expect_pow_bits(z06, complex{-4503599627370496.0, 0.0}, 0x3FDE02DE4D42F89Cull,
                    0xBFEAF3D0CF3C2D38ull, "(0.6+0.8i)^-2^52");
    expect_pow_bits(complex{-1.0, 0.0}, complex{3.0, 0.0}, 0xBFF0000000000000ull,
                    kPosZero, "(-1)^3");
    expect_pow_bits(complex{-1.0, 0.0}, complex{-3.0, 0.0}, 0xBFF0000000000000ull,
                    kNegZero, "(-1)^-3");
    expect_pow_bits(complex{0.0, 2.0}, complex{2.0, 0.0}, 0xC010000000000000ull,
                    kPosZero, "(2i)^2");
    expect_pow_bits(complex{from_bits(kMax), 0.0}, complex{-2.0, 0.0}, kPosZero,
                    kPosZero, "(max)^-2");
    expect_pow_bits(complex{from_bits(0x47EC363CBF21F28Aull),
                           from_bits(0x47D2CED32A16A1B1ull)},
                    complex{7.0, 0.0}, 0xF7D821CA4D614F12ull, 0x77DDC0CB28EA1881ull,
                    "(3e38+1e38i)^7");
}

TEST(Fp64ComplexPow, P6HalfIntegersGuardsAndSignedZeros) {
    expect_pow_bits(complex{-4.0, 0.0}, complex{0.5, 0.0}, kPosZero, kTwo,
                    "P6 (-4,+0)^0.5");
    expect_pow_bits(complex{-4.0, -0.0}, complex{0.5, 0.0}, kPosZero,
                    kTwo | 0x8000000000000000ull, "P6 (-4,-0)^0.5");
    expect_pow_bits(complex{-4.0, 0.0}, complex{1.5, 0.0}, kPosZero,
                    0xC020000000000000ull, "P6 (-4,+0)^1.5");
    expect_pow_bits(complex{-4.0, -0.0}, complex{1.5, 0.0}, kPosZero,
                    0x4020000000000000ull, "P6 (-4,-0)^1.5");
    expect_pow_bits(complex{-4.0, 0.0}, complex{2.5, 0.0}, kPosZero,
                    0x4040000000000000ull, "P6 (-4,+0)^2.5");
    expect_pow_bits(complex{-4.0, -0.0}, complex{2.5, 0.0}, kPosZero,
                    0xC040000000000000ull, "P6 (-4,-0)^2.5");
    expect_pow_bits(complex{-4.0, 0.0}, complex{-0.5, 0.0}, kPosZero,
                    0xBFE0000000000000ull, "P6 (-4,+0)^-0.5");
    expect_pow_bits(complex{-4.0, -0.0}, complex{-0.5, 0.0}, kPosZero,
                    0x3FE0000000000000ull, "P6 (-4,-0)^-0.5");
    expect_pow_bits(complex{-4.0, 0.0}, complex{-1.5, 0.0}, kPosZero,
                    0x3FC0000000000000ull, "P6 (-4,+0)^-1.5");
    expect_pow_bits(complex{from_bits(0xFFEFFFFFFFFFFFFFull), 0.0},
                    complex{2.5, 0.0}, kPosZero, kPosInf,
                    "P6 (-max,+0)^2.5 guard_zero");
    expect_pow_bits(complex{from_bits(0xFFEFFFFFFFFFFFFFull), 0.0},
                    complex{1.5, 0.0}, kPosZero, kNegInf,
                    "P6 (-max,+0)^1.5 guard_zero");
    expect_pow_bits(complex{from_bits(0xFFEFFFFFFFFFFFFFull), 0.0},
                    complex{-2.5, 0.0}, kPosZero, kNegZero,
                    "P6 (-max,+0)^-2.5 guard_zero");
    expect_pow_bits(complex{4.0, -0.0}, complex{0.5, 0.0}, kTwo, kNegZero,
                    "P6 (4,-0)^0.5 signed zero");
    expect_pow_bits(complex{4.0, 0.0}, complex{-0.5, 0.0}, 0x3FE0000000000000ull,
                    kNegZero, "P6 (4,+0)^-0.5 signed zero");
}

TEST(Fp64ComplexPow, P8SaturationAndDirectBoundary) {
    expect_pow_bits(complex{1.5, 0.0}, complex{2000.5, 0.1}, kPosInf, kPosInf,
                    "P8 A>800 positive phase");
    expect_pow_bits(complex{1.5, 0.0}, complex{2000.5, -0.1}, kPosInf, kNegInf,
                    "P8 A>800 negative phase");
    expect_pow_bits(complex{1.5, 0.0}, complex{-2000.5, 0.1}, kPosZero, kPosZero,
                    "P8 A<-800 positive phase");
    expect_pow_bits(complex{1.5, 0.0}, complex{-2000.5, -0.1}, kPosZero, kNegZero,
                    "P8 A<-800 negative phase");
    expect_pow_bits(complex{1.5, 0.0}, complex{1152921504606846976.0, 0.5}, kPosInf,
                    kPosInf, "P8 direct |w| >= 2^60");
}

TEST(Fp64ComplexAnalyticIdentities, StdComplexDoubleMatchesTwentyFunctions) {
    const complex points[] = {{0.6, 0.8},  {0.45, -0.75}, {-0.35, 0.55},
                              {1.25, 0.6}, {-1.4, 0.9}};
    const complex w{1.3, 0.7};
    const std::complex<double> cw{w.re, w.im};
    const double half_pi = std::acos(-1.0) / 2.0;
    for (const complex z : points) {
        const std::complex<double> cz{z.re, z.im};
        expect_analytic_complex_close(ulpgrad::fp64::exp(z), std::exp(cz), "exp");
        expect_analytic_complex_close(ulpgrad::fp64::log(z), std::log(cz), "log");
        expect_analytic_complex_close(ulpgrad::fp64::log2(z),
                                      std::log(cz) / std::log(2.0), "log2");
        expect_analytic_complex_close(ulpgrad::fp64::log10(z),
                                      std::log(cz) / std::log(10.0), "log10");
        expect_analytic_complex_close(ulpgrad::fp64::sqrt(z), std::sqrt(cz), "sqrt");
        expect_analytic_complex_close(ulpgrad::fp64::rsqrt(z), 1.0 / std::sqrt(cz),
                                      "rsqrt");
        expect_analytic_complex_close(ulpgrad::fp64::pow(z, w), std::pow(cz, cw),
                                      "pow(z,w)");
        expect_analytic_complex_close(ulpgrad::fp64::sin(z), std::sin(cz), "sin");
        expect_analytic_complex_close(ulpgrad::fp64::cos(z), std::cos(cz), "cos");
        complex s{0.0, 0.0};
        complex c{0.0, 0.0};
        ulpgrad::fp64::sincos(z, &s, &c);
        expect_analytic_complex_close(s, std::sin(cz), "sincos sin");
        expect_analytic_complex_close(c, std::cos(cz), "sincos cos");
        expect_analytic_complex_close(ulpgrad::fp64::tan(z), std::tan(cz), "tan");
        expect_analytic_complex_close(ulpgrad::fp64::asin(z), std::asin(cz), "asin");
        expect_analytic_complex_close(ulpgrad::fp64::acos(z), std::acos(cz), "acos");
        expect_analytic_complex_close(ulpgrad::fp64::atan(z), std::atan(cz), "atan");
        expect_analytic_complex_close(ulpgrad::fp64::sinh(z), std::sinh(cz), "sinh");
        expect_analytic_complex_close(ulpgrad::fp64::cosh(z), std::cosh(cz), "cosh");
        expect_analytic_complex_close(ulpgrad::fp64::tanh(z), std::tanh(cz), "tanh");
        expect_analytic_complex_close(ulpgrad::fp64::asinh(z), std::asinh(cz), "asinh");
        expect_analytic_complex_close(ulpgrad::fp64::acosh(z), std::acosh(cz), "acosh");
        expect_analytic_complex_close(ulpgrad::fp64::atanh(z), std::atanh(cz), "atanh");

        const complex sn = ulpgrad::fp64::sin(z);
        const complex cs = ulpgrad::fp64::cos(z);
        expect_analytic_complex_close(sn * sn + cs * cs,
                                      std::complex<double>(1.0, 0.0),
                                      "sin^2+cos^2");
        const complex sh = ulpgrad::fp64::sinh(z);
        const complex ch = ulpgrad::fp64::cosh(z);
        expect_analytic_complex_close(ch * ch - sh * sh,
                                      std::complex<double>(1.0, 0.0),
                                      "cosh^2-sinh^2");
        expect_analytic_complex_close(ulpgrad::fp64::exp(ulpgrad::fp64::log(z)), cz,
                                      "exp(log z)");
        const complex root = ulpgrad::fp64::sqrt(z);
        expect_analytic_complex_close(root * root, cz, "sqrt(z)^2");
        expect_analytic_complex_close(ulpgrad::fp64::tanh(z),
                                      std::sinh(cz) / std::cosh(cz), "tanh=sinh/cosh");
        expect_analytic_complex_close(ulpgrad::fp64::acos(z),
                                      std::complex<double>(half_pi, 0.0) - std::asin(cz),
                                      "acos=pi/2-asin");
        expect_analytic_complex_close(ulpgrad::fp64::pow(z, complex{1.0, 0.0}), cz,
                                      "pow(z,1)");
        expect_analytic_complex_close(ulpgrad::fp64::pow(z, complex{0.0, 0.0}),
                                      std::complex<double>(1.0, 0.0), "pow(z,0)");
        expect_analytic_complex_close(ulpgrad::fp64::pow(z, complex{-1.0, 0.0}), 1.0 / cz,
                                      "pow(z,-1)");
    }
}

TEST(Fp64ComplexAnalyticConditioning, PowP5AndP8MeasuredOutsideSample) {
    const complex z06{0.6, 0.8};
    const complex p100 = ulpgrad::fp64::pow(z06, complex{100.0, 0.0});
    EXPECT_EQ(ulp_distance64(p100.re, from_bits(0x3FAAE3294349B300ull)), 456ull);
    EXPECT_EQ(ulp_distance64(p100.im, from_bits(0xBFEFF4B2491B4785ull)), 1ull);
    const complex p2_20 = ulpgrad::fp64::pow(z06, complex{1048576.0, 0.0});
    EXPECT_EQ(ulp_distance64(p2_20.re, from_bits(0xBFE47B1B781FFFF2ull)), 224026ull);
    EXPECT_EQ(ulp_distance64(p2_20.im, from_bits(0xBFE8965681CB2001ull)), 206875ull);
    const complex p8 = ulpgrad::fp64::pow(z06, complex{1.0e9, 1.0});
    EXPECT_EQ(ulp_distance64(p8.re, from_bits(0xBFCDA752914CFF60ull)), 1ull);
    EXPECT_EQ(ulp_distance64(p8.im, from_bits(0xBFD4864D0C0CA8B6ull)), 0ull);
    const complex p8_50 = ulpgrad::fp64::pow(z06, complex{1125899906842624.0, 0.5});
    EXPECT_EQ(ulp_distance64(p8_50.re, from_bits(0xBFB527C15A2CDF2Aull)), 0ull);
    EXPECT_EQ(ulp_distance64(p8_50.im, from_bits(0x3FE47788A1D50F6Cull)), 1ull);
}
