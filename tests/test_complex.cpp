// Complex float32: the operators and functions of ulpgrad/complex.h against the
// committed golden files, the bit-level helpers against the hardware, the special
// table and the PR #2788 division cases.
#include <ulpgrad/complex.h>
#include <ulpgrad/detail/bits.h>
#include <ulpgrad/tables.h>

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include "reference_csv.h"

namespace {

using ulpgrad::complex;
using ulpgrad::detail::add_ieee;
using ulpgrad::detail::bit_pattern_to_float;
using ulpgrad::detail::divide_ieee;
using ulpgrad::detail::float_to_bit_pattern;
using ulpgrad::detail::multiply_ieee;
using ulpgrad::detail::scale_value;
using ulpgrad::detail::ulp_distance;

constexpr std::uint32_t kPosZero = 0x00000000u;
constexpr std::uint32_t kNegZero = 0x80000000u;
constexpr std::uint32_t kPosInf = 0x7F800000u;
constexpr std::uint32_t kNegInf = 0xFF800000u;
constexpr std::uint32_t kQuietNan = 0x7FC00000u;
constexpr std::uint32_t kOne = 0x3F800000u;
constexpr std::uint32_t kMinSubnormal = 0x00000001u;
constexpr int kBucketCount = 8;

static_assert(sizeof(complex) == 8, "two float32 components and no padding");
static_assert(std::is_standard_layout<complex>::value, "complex is an aggregate of two floats");
static_assert(std::is_trivially_copyable<complex>::value, "complex is trivially copyable");
static_assert(noexcept(complex{0.0f, 0.0f} + complex{0.0f, 0.0f}), "operator+ cannot throw");
static_assert(noexcept(complex{0.0f, 0.0f} - complex{0.0f, 0.0f}), "operator- cannot throw");
static_assert(noexcept(-complex{0.0f, 0.0f}), "unary operator- cannot throw");
static_assert(noexcept(complex{0.0f, 0.0f} * complex{0.0f, 0.0f}), "operator* cannot throw");
static_assert(noexcept(complex{0.0f, 0.0f} / complex{0.0f, 0.0f}), "operator/ cannot throw");
static_assert(noexcept(complex{0.0f, 0.0f} == complex{0.0f, 0.0f}), "operator== cannot throw");
static_assert(noexcept(complex{0.0f, 0.0f} != complex{0.0f, 0.0f}), "operator!= cannot throw");
static_assert(noexcept(ulpgrad::abs(complex{0.0f, 0.0f})), "abs cannot throw");
static_assert(noexcept(ulpgrad::arg(complex{0.0f, 0.0f})), "arg cannot throw");
static_assert(noexcept(ulpgrad::conj(complex{0.0f, 0.0f})), "conj cannot throw");
static_assert(noexcept(ulpgrad::norm(complex{0.0f, 0.0f})), "norm cannot throw");
static_assert(noexcept(ulpgrad::proj(complex{0.0f, 0.0f})), "proj cannot throw");
static_assert(noexcept(ulpgrad::polar(0.0f, 0.0f)), "polar cannot throw");

float from_bits(std::uint32_t bits) { return bit_pattern_to_float(bits); }

std::uint32_t bits_of(float value) { return float_to_bit_pattern(value); }

bool is_nan_bits(std::uint32_t bits) {
    return (bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u;
}

int bucket_of(std::uint32_t magnitude) {
    const std::uint32_t field = magnitude >> 23;
    if (field == 0xFFu) {
        return kBucketCount - 1;
    }
    const int exponent = static_cast<int>(field) - 127;
    if (exponent < 0) {
        return 0;
    }
    const int index = exponent + 1;
    return index < kBucketCount ? index : kBucketCount - 1;
}

std::uint32_t g_rng = 0x12345678u;

std::uint32_t next_u32() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}

std::uint32_t random_finite_bits() {
    std::uint32_t b = next_u32();
    if ((b & 0x7F800000u) == 0x7F800000u) {
        b &= 0xFEFFFFFFu;
    }
    return b;
}

std::uint32_t random_normal_bits() {
    std::uint32_t b = random_finite_bits();
    if ((b & 0x7F800000u) == 0u) {
        b |= 0x00800000u;
    }
    return b;
}

void expect_close_to_double(float got, double expected, const char* what) {
    SCOPED_TRACE(what);
    const float target = static_cast<float>(expected);
    if (std::isnan(target)) {
        EXPECT_TRUE(std::isnan(got));
        return;
    }
    if (std::isinf(target)) {
        EXPECT_EQ(bits_of(got), bits_of(target));
        return;
    }
    if (target == 0.0f) {
        EXPECT_LE(std::fabs(static_cast<double>(got)), 1.0e-6);
        return;
    }
    EXPECT_LE(ulp_distance(got, target), 16u)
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

using Eval = void (*)(const float*, float*);
using EvalExact = void (*)(const float*, std::uint64_t*);

void eval_complex_abs(const float* in, float* out) {
    out[0] = ulpgrad::abs(complex{in[0], in[1]});
}

void eval_complex_arg(const float* in, float* out) {
    out[0] = ulpgrad::arg(complex{in[0], in[1]});
}

void eval_complex_conj(const float* in, float* out) {
    const complex z = ulpgrad::conj(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_norm(const float* in, float* out) {
    out[0] = ulpgrad::norm(complex{in[0], in[1]});
}

void eval_complex_proj(const float* in, float* out) {
    const complex z = ulpgrad::proj(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_polar(const float* in, float* out) {
    const complex z = ulpgrad::polar(in[0], in[1]);
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_add(const float* in, float* out) {
    const complex z = complex{in[0], in[1]} + complex{in[2], in[3]};
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_sub(const float* in, float* out) {
    const complex z = complex{in[0], in[1]} - complex{in[2], in[3]};
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_neg(const float* in, float* out) {
    const complex z = -complex{in[0], in[1]};
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_mul(const float* in, float* out) {
    const complex z = complex{in[0], in[1]} * complex{in[2], in[3]};
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_div(const float* in, float* out) {
    const complex z = complex{in[0], in[1]} / complex{in[2], in[3]};
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_eq(const float* in, std::uint64_t* out) {
    out[0] = (complex{in[0], in[1]} == complex{in[2], in[3]}) ? 1u : 0u;
}

void eval_complex_ne(const float* in, std::uint64_t* out) {
    out[0] = (complex{in[0], in[1]} != complex{in[2], in[3]}) ? 1u : 0u;
}

void eval_complex_exp(const float* in, float* out) {
    const complex z = ulpgrad::exp(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_log(const float* in, float* out) {
    const complex z = ulpgrad::log(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_log2(const float* in, float* out) {
    const complex z = ulpgrad::log2(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_log10(const float* in, float* out) {
    const complex z = ulpgrad::log10(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_sqrt(const float* in, float* out) {
    const complex z = ulpgrad::sqrt(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_rsqrt(const float* in, float* out) {
    const complex z = ulpgrad::rsqrt(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_pow(const float* in, float* out) {
    const complex z = ulpgrad::pow(complex{in[0], in[1]}, complex{in[2], in[3]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_sin(const float* in, float* out) {
    const complex z = ulpgrad::sin(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_cos(const float* in, float* out) {
    const complex z = ulpgrad::cos(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_sincos(const float* in, float* out) {
    complex sine{0.0f, 0.0f};
    complex cosine{0.0f, 0.0f};
    ulpgrad::sincos(complex{in[0], in[1]}, &sine, &cosine);
    out[0] = sine.re;
    out[1] = sine.im;
    out[2] = cosine.re;
    out[3] = cosine.im;
}

void eval_complex_tan(const float* in, float* out) {
    const complex z = ulpgrad::tan(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_asin(const float* in, float* out) {
    const complex z = ulpgrad::asin(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_acos(const float* in, float* out) {
    const complex z = ulpgrad::acos(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_atan(const float* in, float* out) {
    const complex z = ulpgrad::atan(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_sinh(const float* in, float* out) {
    const complex z = ulpgrad::sinh(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_cosh(const float* in, float* out) {
    const complex z = ulpgrad::cosh(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_tanh(const float* in, float* out) {
    const complex z = ulpgrad::tanh(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_asinh(const float* in, float* out) {
    const complex z = ulpgrad::asinh(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_acosh(const float* in, float* out) {
    const complex z = ulpgrad::acosh(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

void eval_complex_atanh(const float* in, float* out) {
    const complex z = ulpgrad::atanh(complex{in[0], in[1]});
    out[0] = z.re;
    out[1] = z.im;
}

struct Binary32Spec {
    int output;
    const ulpgrad::ErrorBound* buckets;
    int bucket_count;
    int declared;
    const char* label;
};

struct ExactSpec {
    int output;
    const ulpgrad::ExactBound* buckets;
    int bucket_count;
    int declared;
    const char* label;
};

struct Stats {
    unsigned max_ulp = 0;
    long long measured = 0;
    long long nan_inputs = 0;
    long long nan_results = 0;
    long long nan_mismatches = 0;
    long long bucket_points[kBucketCount] = {};
    unsigned bucket_max[kBucketCount] = {};
    long long bucket_mismatches[kBucketCount] = {};
};

void check_golden(const char* name, int arity, int outputs, bool bool_outputs, Eval eval,
                  EvalExact eval_exact, const std::vector<Binary32Spec>& binary,
                  const std::vector<ExactSpec>& exact) {
    const std::string path = std::string(ULPGRAD_TEST_DATA_DIR) + "/reference/" + name + ".csv";
    ulpgrad_reference::File file;
    std::string error;
    ASSERT_TRUE(ulpgrad_reference::read(path, &file, &error)) << error;
    ASSERT_EQ(file.function, name);
    ASSERT_EQ(file.arity, arity);
    ASSERT_EQ(file.outputs, outputs);
    for (int o = 0; o < outputs; ++o) {
        EXPECT_EQ(file.output_type(o), bool_outputs ? ulpgrad_reference::OutputType::kBool
                                                    : ulpgrad_reference::OutputType::kBinary32);
    }
    std::vector<Stats> stats(static_cast<std::size_t>(outputs));
    std::vector<long long> mismatches(static_cast<std::size_t>(outputs), 0);
    const std::size_t rows = file.rows();
    for (std::size_t row = 0; row < rows; ++row) {
        float arguments[4] = {};
        bool argument_is_nan = false;
        std::uint32_t magnitude = 0u;
        for (int a = 0; a < arity; ++a) {
            const std::uint32_t bits = file.input(row, a);
            arguments[a] = bit_pattern_to_float(bits);
            argument_is_nan = argument_is_nan || is_nan_bits(bits);
            const std::uint32_t absolute = bits & 0x7FFFFFFFu;
            if (absolute > magnitude) {
                magnitude = absolute;
            }
        }
        float results[4] = {};
        std::uint64_t exact_results[4] = {};
        if (eval != nullptr) {
            eval(arguments, results);
        }
        if (eval_exact != nullptr) {
            eval_exact(arguments, exact_results);
        }
        const int bucket = bucket_of(magnitude);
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
            const std::uint32_t expected = file.output(row, o);
            const std::uint32_t got = float_to_bit_pattern(results[o]);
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
            const unsigned distance =
                ulp_distance(bit_pattern_to_float(got), bit_pattern_to_float(expected));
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
    for (const Binary32Spec& spec : binary) {
        SCOPED_TRACE(spec.label);
        const Stats& s = stats[static_cast<std::size_t>(spec.output)];
        EXPECT_EQ(s.nan_mismatches, 0) << "a NaN result must match the reference bits";
        EXPECT_EQ(s.measured, static_cast<long long>(rows) - s.nan_inputs - s.nan_results);
        EXPECT_GT(s.measured, 5000);
        EXPECT_LE(s.max_ulp, static_cast<unsigned>(spec.declared))
            << "measured " << s.max_ulp << " ULP against declared "
            << static_cast<unsigned>(spec.declared);
        ASSERT_EQ(spec.bucket_count, kBucketCount);
        for (int b = 0; b < kBucketCount; ++b) {
            EXPECT_EQ(s.bucket_points[b], spec.buckets[b].points)
                << "bucket " << spec.buckets[b].range
                << ": the test and tools/measure_bounds.cpp disagree on the sample";
            EXPECT_LE(s.bucket_max[b], static_cast<unsigned>(spec.buckets[b].max_ulp))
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

TEST(ComplexType, LayoutAndNoexceptContract) {
    const complex z{1.5f, -2.5f};
    EXPECT_EQ(z.re, 1.5f);
    EXPECT_EQ(z.im, -2.5f);
    EXPECT_EQ(bits_of(ulpgrad::abs(complex{3.0f, 4.0f})), 0x40A00000u);
}

// ----------------------------------------------------------------------------- //
// Golden reference
// ----------------------------------------------------------------------------- //

TEST(ComplexGolden, EveryFileMatchesDeclaredBound) {
    check_golden(
        "complex_abs", 2, 1, false, eval_complex_abs, nullptr,
        {{0, ulpgrad::complex_abs_error_bounds, ulpgrad::complex_abs_error_bounds_count,
          ulpgrad::complex_abs_max_ulp, "complex_abs"}},
        {});
    check_golden(
        "complex_arg", 2, 1, false, eval_complex_arg, nullptr,
        {{0, ulpgrad::complex_arg_error_bounds, ulpgrad::complex_arg_error_bounds_count,
          ulpgrad::complex_arg_max_ulp, "complex_arg"}},
        {});
    check_golden(
        "complex_conj", 2, 2, false, eval_complex_conj, nullptr,
        {{0, ulpgrad::complex_conj_re_error_bounds,
          ulpgrad::complex_conj_re_error_bounds_count, ulpgrad::complex_conj_re_max_ulp,
          "complex_conj re"},
         {1, ulpgrad::complex_conj_im_error_bounds,
          ulpgrad::complex_conj_im_error_bounds_count, ulpgrad::complex_conj_im_max_ulp,
          "complex_conj im"}},
        {});
    check_golden(
        "complex_norm", 2, 1, false, eval_complex_norm, nullptr,
        {{0, ulpgrad::complex_norm_error_bounds, ulpgrad::complex_norm_error_bounds_count,
          ulpgrad::complex_norm_max_ulp, "complex_norm"}},
        {});
    check_golden(
        "complex_proj", 2, 2, false, eval_complex_proj, nullptr,
        {{0, ulpgrad::complex_proj_re_error_bounds,
          ulpgrad::complex_proj_re_error_bounds_count, ulpgrad::complex_proj_re_max_ulp,
          "complex_proj re"},
         {1, ulpgrad::complex_proj_im_error_bounds,
          ulpgrad::complex_proj_im_error_bounds_count, ulpgrad::complex_proj_im_max_ulp,
          "complex_proj im"}},
        {});
    check_golden(
        "complex_polar", 2, 2, false, eval_complex_polar, nullptr,
        {{0, ulpgrad::complex_polar_re_error_bounds,
          ulpgrad::complex_polar_re_error_bounds_count, ulpgrad::complex_polar_re_max_ulp,
          "complex_polar re"},
         {1, ulpgrad::complex_polar_im_error_bounds,
          ulpgrad::complex_polar_im_error_bounds_count, ulpgrad::complex_polar_im_max_ulp,
          "complex_polar im"}},
        {});
    check_golden(
        "complex_add", 4, 2, false, eval_complex_add, nullptr,
        {{0, ulpgrad::complex_add_re_error_bounds, ulpgrad::complex_add_re_error_bounds_count,
          ulpgrad::complex_add_re_max_ulp, "complex_add re"},
         {1, ulpgrad::complex_add_im_error_bounds, ulpgrad::complex_add_im_error_bounds_count,
          ulpgrad::complex_add_im_max_ulp, "complex_add im"}},
        {});
    check_golden(
        "complex_sub", 4, 2, false, eval_complex_sub, nullptr,
        {{0, ulpgrad::complex_sub_re_error_bounds, ulpgrad::complex_sub_re_error_bounds_count,
          ulpgrad::complex_sub_re_max_ulp, "complex_sub re"},
         {1, ulpgrad::complex_sub_im_error_bounds, ulpgrad::complex_sub_im_error_bounds_count,
          ulpgrad::complex_sub_im_max_ulp, "complex_sub im"}},
        {});
    check_golden(
        "complex_neg", 2, 2, false, eval_complex_neg, nullptr,
        {{0, ulpgrad::complex_neg_re_error_bounds, ulpgrad::complex_neg_re_error_bounds_count,
          ulpgrad::complex_neg_re_max_ulp, "complex_neg re"},
         {1, ulpgrad::complex_neg_im_error_bounds, ulpgrad::complex_neg_im_error_bounds_count,
          ulpgrad::complex_neg_im_max_ulp, "complex_neg im"}},
        {});
    check_golden(
        "complex_mul", 4, 2, false, eval_complex_mul, nullptr,
        {{0, ulpgrad::complex_mul_re_error_bounds, ulpgrad::complex_mul_re_error_bounds_count,
          ulpgrad::complex_mul_re_max_ulp, "complex_mul re"},
         {1, ulpgrad::complex_mul_im_error_bounds, ulpgrad::complex_mul_im_error_bounds_count,
          ulpgrad::complex_mul_im_max_ulp, "complex_mul im"}},
        {});
    check_golden(
        "complex_div", 4, 2, false, eval_complex_div, nullptr,
        {{0, ulpgrad::complex_div_re_error_bounds, ulpgrad::complex_div_re_error_bounds_count,
          ulpgrad::complex_div_re_max_ulp, "complex_div re"},
         {1, ulpgrad::complex_div_im_error_bounds, ulpgrad::complex_div_im_error_bounds_count,
          ulpgrad::complex_div_im_max_ulp, "complex_div im"}},
        {});
    check_golden(
        "complex_eq", 4, 1, true, nullptr, eval_complex_eq, {},
        {{0, ulpgrad::complex_eq_exact_bounds, ulpgrad::complex_eq_exact_bounds_count,
          ulpgrad::complex_eq_max_mismatches, "complex_eq"}});
    check_golden(
        "complex_ne", 4, 1, true, nullptr, eval_complex_ne, {},
        {{0, ulpgrad::complex_ne_exact_bounds, ulpgrad::complex_ne_exact_bounds_count,
          ulpgrad::complex_ne_max_mismatches, "complex_ne"}});
}

TEST(ComplexGolden, TranscendentalFilesMatchDeclaredBound) {
    check_golden(
        "complex_exp", 2, 2, false, eval_complex_exp, nullptr,
        {{0, ulpgrad::complex_exp_re_error_bounds, ulpgrad::complex_exp_re_error_bounds_count,
          ulpgrad::complex_exp_re_max_ulp, "complex_exp re"},
         {1, ulpgrad::complex_exp_im_error_bounds, ulpgrad::complex_exp_im_error_bounds_count,
          ulpgrad::complex_exp_im_max_ulp, "complex_exp im"}},
        {});
    check_golden(
        "complex_log", 2, 2, false, eval_complex_log, nullptr,
        {{0, ulpgrad::complex_log_re_error_bounds, ulpgrad::complex_log_re_error_bounds_count,
          ulpgrad::complex_log_re_max_ulp, "complex_log re"},
         {1, ulpgrad::complex_log_im_error_bounds, ulpgrad::complex_log_im_error_bounds_count,
          ulpgrad::complex_log_im_max_ulp, "complex_log im"}},
        {});
    check_golden(
        "complex_log2", 2, 2, false, eval_complex_log2, nullptr,
        {{0, ulpgrad::complex_log2_re_error_bounds,
          ulpgrad::complex_log2_re_error_bounds_count, ulpgrad::complex_log2_re_max_ulp,
          "complex_log2 re"},
         {1, ulpgrad::complex_log2_im_error_bounds,
          ulpgrad::complex_log2_im_error_bounds_count, ulpgrad::complex_log2_im_max_ulp,
          "complex_log2 im"}},
        {});
    check_golden(
        "complex_log10", 2, 2, false, eval_complex_log10, nullptr,
        {{0, ulpgrad::complex_log10_re_error_bounds,
          ulpgrad::complex_log10_re_error_bounds_count, ulpgrad::complex_log10_re_max_ulp,
          "complex_log10 re"},
         {1, ulpgrad::complex_log10_im_error_bounds,
          ulpgrad::complex_log10_im_error_bounds_count, ulpgrad::complex_log10_im_max_ulp,
          "complex_log10 im"}},
        {});
    check_golden(
        "complex_sqrt", 2, 2, false, eval_complex_sqrt, nullptr,
        {{0, ulpgrad::complex_sqrt_re_error_bounds, ulpgrad::complex_sqrt_re_error_bounds_count,
          ulpgrad::complex_sqrt_re_max_ulp, "complex_sqrt re"},
         {1, ulpgrad::complex_sqrt_im_error_bounds, ulpgrad::complex_sqrt_im_error_bounds_count,
          ulpgrad::complex_sqrt_im_max_ulp, "complex_sqrt im"}},
        {});
    check_golden(
        "complex_rsqrt", 2, 2, false, eval_complex_rsqrt, nullptr,
        {{0, ulpgrad::complex_rsqrt_re_error_bounds,
          ulpgrad::complex_rsqrt_re_error_bounds_count, ulpgrad::complex_rsqrt_re_max_ulp,
          "complex_rsqrt re"},
         {1, ulpgrad::complex_rsqrt_im_error_bounds,
          ulpgrad::complex_rsqrt_im_error_bounds_count, ulpgrad::complex_rsqrt_im_max_ulp,
          "complex_rsqrt im"}},
        {});
    check_golden(
        "complex_pow", 4, 2, false, eval_complex_pow, nullptr,
        {{0, ulpgrad::complex_pow_re_error_bounds, ulpgrad::complex_pow_re_error_bounds_count,
          ulpgrad::complex_pow_re_max_ulp, "complex_pow re"},
         {1, ulpgrad::complex_pow_im_error_bounds, ulpgrad::complex_pow_im_error_bounds_count,
          ulpgrad::complex_pow_im_max_ulp, "complex_pow im"}},
        {});
    check_golden(
        "complex_sin", 2, 2, false, eval_complex_sin, nullptr,
        {{0, ulpgrad::complex_sin_re_error_bounds, ulpgrad::complex_sin_re_error_bounds_count,
          ulpgrad::complex_sin_re_max_ulp, "complex_sin re"},
         {1, ulpgrad::complex_sin_im_error_bounds, ulpgrad::complex_sin_im_error_bounds_count,
          ulpgrad::complex_sin_im_max_ulp, "complex_sin im"}},
        {});
    check_golden(
        "complex_cos", 2, 2, false, eval_complex_cos, nullptr,
        {{0, ulpgrad::complex_cos_re_error_bounds, ulpgrad::complex_cos_re_error_bounds_count,
          ulpgrad::complex_cos_re_max_ulp, "complex_cos re"},
         {1, ulpgrad::complex_cos_im_error_bounds, ulpgrad::complex_cos_im_error_bounds_count,
          ulpgrad::complex_cos_im_max_ulp, "complex_cos im"}},
        {});
    check_golden(
        "complex_sincos", 2, 4, false, eval_complex_sincos, nullptr,
        {{0, ulpgrad::complex_sincos_sin_re_error_bounds,
          ulpgrad::complex_sincos_sin_re_error_bounds_count,
          ulpgrad::complex_sincos_sin_re_max_ulp, "complex_sincos sin re"},
         {1, ulpgrad::complex_sincos_sin_im_error_bounds,
          ulpgrad::complex_sincos_sin_im_error_bounds_count,
          ulpgrad::complex_sincos_sin_im_max_ulp, "complex_sincos sin im"},
         {2, ulpgrad::complex_sincos_cos_re_error_bounds,
          ulpgrad::complex_sincos_cos_re_error_bounds_count,
          ulpgrad::complex_sincos_cos_re_max_ulp, "complex_sincos cos re"},
         {3, ulpgrad::complex_sincos_cos_im_error_bounds,
          ulpgrad::complex_sincos_cos_im_error_bounds_count,
          ulpgrad::complex_sincos_cos_im_max_ulp, "complex_sincos cos im"}},
        {});
    check_golden(
        "complex_tan", 2, 2, false, eval_complex_tan, nullptr,
        {{0, ulpgrad::complex_tan_re_error_bounds, ulpgrad::complex_tan_re_error_bounds_count,
          ulpgrad::complex_tan_re_max_ulp, "complex_tan re"},
         {1, ulpgrad::complex_tan_im_error_bounds, ulpgrad::complex_tan_im_error_bounds_count,
          ulpgrad::complex_tan_im_max_ulp, "complex_tan im"}},
        {});
    check_golden(
        "complex_asin", 2, 2, false, eval_complex_asin, nullptr,
        {{0, ulpgrad::complex_asin_re_error_bounds, ulpgrad::complex_asin_re_error_bounds_count,
          ulpgrad::complex_asin_re_max_ulp, "complex_asin re"},
         {1, ulpgrad::complex_asin_im_error_bounds, ulpgrad::complex_asin_im_error_bounds_count,
          ulpgrad::complex_asin_im_max_ulp, "complex_asin im"}},
        {});
    check_golden(
        "complex_acos", 2, 2, false, eval_complex_acos, nullptr,
        {{0, ulpgrad::complex_acos_re_error_bounds, ulpgrad::complex_acos_re_error_bounds_count,
          ulpgrad::complex_acos_re_max_ulp, "complex_acos re"},
         {1, ulpgrad::complex_acos_im_error_bounds, ulpgrad::complex_acos_im_error_bounds_count,
          ulpgrad::complex_acos_im_max_ulp, "complex_acos im"}},
        {});
    check_golden(
        "complex_atan", 2, 2, false, eval_complex_atan, nullptr,
        {{0, ulpgrad::complex_atan_re_error_bounds, ulpgrad::complex_atan_re_error_bounds_count,
          ulpgrad::complex_atan_re_max_ulp, "complex_atan re"},
         {1, ulpgrad::complex_atan_im_error_bounds, ulpgrad::complex_atan_im_error_bounds_count,
          ulpgrad::complex_atan_im_max_ulp, "complex_atan im"}},
        {});
    check_golden(
        "complex_sinh", 2, 2, false, eval_complex_sinh, nullptr,
        {{0, ulpgrad::complex_sinh_re_error_bounds, ulpgrad::complex_sinh_re_error_bounds_count,
          ulpgrad::complex_sinh_re_max_ulp, "complex_sinh re"},
         {1, ulpgrad::complex_sinh_im_error_bounds, ulpgrad::complex_sinh_im_error_bounds_count,
          ulpgrad::complex_sinh_im_max_ulp, "complex_sinh im"}},
        {});
    check_golden(
        "complex_cosh", 2, 2, false, eval_complex_cosh, nullptr,
        {{0, ulpgrad::complex_cosh_re_error_bounds, ulpgrad::complex_cosh_re_error_bounds_count,
          ulpgrad::complex_cosh_re_max_ulp, "complex_cosh re"},
         {1, ulpgrad::complex_cosh_im_error_bounds, ulpgrad::complex_cosh_im_error_bounds_count,
          ulpgrad::complex_cosh_im_max_ulp, "complex_cosh im"}},
        {});
    check_golden(
        "complex_tanh", 2, 2, false, eval_complex_tanh, nullptr,
        {{0, ulpgrad::complex_tanh_re_error_bounds, ulpgrad::complex_tanh_re_error_bounds_count,
          ulpgrad::complex_tanh_re_max_ulp, "complex_tanh re"},
         {1, ulpgrad::complex_tanh_im_error_bounds, ulpgrad::complex_tanh_im_error_bounds_count,
          ulpgrad::complex_tanh_im_max_ulp, "complex_tanh im"}},
        {});
    check_golden(
        "complex_asinh", 2, 2, false, eval_complex_asinh, nullptr,
        {{0, ulpgrad::complex_asinh_re_error_bounds,
          ulpgrad::complex_asinh_re_error_bounds_count, ulpgrad::complex_asinh_re_max_ulp,
          "complex_asinh re"},
         {1, ulpgrad::complex_asinh_im_error_bounds,
          ulpgrad::complex_asinh_im_error_bounds_count, ulpgrad::complex_asinh_im_max_ulp,
          "complex_asinh im"}},
        {});
    check_golden(
        "complex_acosh", 2, 2, false, eval_complex_acosh, nullptr,
        {{0, ulpgrad::complex_acosh_re_error_bounds,
          ulpgrad::complex_acosh_re_error_bounds_count, ulpgrad::complex_acosh_re_max_ulp,
          "complex_acosh re"},
         {1, ulpgrad::complex_acosh_im_error_bounds,
          ulpgrad::complex_acosh_im_error_bounds_count, ulpgrad::complex_acosh_im_max_ulp,
          "complex_acosh im"}},
        {});
    check_golden(
        "complex_atanh", 2, 2, false, eval_complex_atanh, nullptr,
        {{0, ulpgrad::complex_atanh_re_error_bounds,
          ulpgrad::complex_atanh_re_error_bounds_count, ulpgrad::complex_atanh_re_max_ulp,
          "complex_atanh re"},
         {1, ulpgrad::complex_atanh_im_error_bounds,
          ulpgrad::complex_atanh_im_error_bounds_count, ulpgrad::complex_atanh_im_max_ulp,
          "complex_atanh im"}},
        {});
}

// ----------------------------------------------------------------------------- //
// Special table
// ----------------------------------------------------------------------------- //

TEST(ComplexOperators, SignedZerosFollowIeee) {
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
    r = ulpgrad::conj(zneg);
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
    EXPECT_EQ(bits_of(q2.im), 0xBF800000u);
    const complex p1 = ulpgrad::polar(from_bits(kNegZero), from_bits(kPosZero));
    EXPECT_EQ(bits_of(p1.re), kNegZero);
    EXPECT_EQ(bits_of(p1.im), kNegZero);
    const complex p2 = ulpgrad::polar(from_bits(kPosZero), from_bits(kNegZero));
    EXPECT_EQ(bits_of(p2.re), kPosZero);
    EXPECT_EQ(bits_of(p2.im), kNegZero);
}

TEST(ComplexOperators, NaNPayloadsStayPerComponent) {
    const std::uint32_t payloads[] = {0x7FC00000u, 0x7FC00001u, 0x7F800001u, 0xFFC00000u,
                                      0xFFA12345u};
    for (const std::uint32_t p : payloads) {
        SCOPED_TRACE("payload 0x" + std::to_string(p));
        const complex z{from_bits(p), from_bits(kOne)};
        complex r = z + complex{from_bits(0x40000000u), from_bits(0x40400000u)};
        EXPECT_EQ(bits_of(r.re), p);
        EXPECT_EQ(bits_of(r.im), 0x40800000u);
        r = complex{from_bits(0x40000000u), from_bits(0x40400000u)} + z;
        EXPECT_EQ(bits_of(r.re), p);
        EXPECT_EQ(bits_of(r.im), 0x40800000u);
        r = z - complex{from_bits(0x40000000u), from_bits(0x40400000u)};
        EXPECT_EQ(bits_of(r.re), p);
        EXPECT_EQ(bits_of(r.im), 0xC0000000u);
        r = -z;
        EXPECT_EQ(bits_of(r.re), p ^ 0x80000000u);
        EXPECT_EQ(bits_of(r.im), 0xBF800000u);
        r = ulpgrad::conj(complex{from_bits(kOne), from_bits(p)});
        EXPECT_EQ(bits_of(r.re), kOne);
        EXPECT_EQ(bits_of(r.im), p ^ 0x80000000u);
        EXPECT_EQ(bits_of(ulpgrad::norm(z)), p);
        EXPECT_EQ(bits_of(ulpgrad::norm(complex{from_bits(kOne), from_bits(p)})), p);
        EXPECT_EQ(bits_of(ulpgrad::abs(z)), p);
        EXPECT_EQ(bits_of(ulpgrad::abs(complex{from_bits(kOne), from_bits(p)})), p);
        EXPECT_EQ(bits_of(ulpgrad::arg(z)), p);
        EXPECT_EQ(bits_of(ulpgrad::arg(complex{from_bits(kOne), from_bits(p)})), p);
        r = ulpgrad::polar(from_bits(p), 0.5f);
        EXPECT_EQ(bits_of(r.re), p);
        EXPECT_EQ(bits_of(r.im), p);
        r = ulpgrad::polar(1.0f, from_bits(p));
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

TEST(ComplexOperators, PairedNaNRuleAndInfinityTable) {
    const complex a{from_bits(kOne), from_bits(0x7FC00002u)};
    const complex b{from_bits(0x7FC00003u), from_bits(0x40800000u)};
    complex m = a * b;
    EXPECT_EQ(bits_of(m.re), 0x7FC00002u);
    EXPECT_EQ(bits_of(m.im), 0x7FC00002u);
    complex q = a / b;
    EXPECT_EQ(bits_of(q.re), 0x7FC00002u);
    EXPECT_EQ(bits_of(q.im), 0x7FC00002u);
    const complex a2{from_bits(0x7FC00005u), from_bits(0x40000000u)};
    const complex b2{from_bits(0x7FC00006u), from_bits(0x7FC00007u)};
    m = a2 * b2;
    EXPECT_EQ(bits_of(m.re), 0x7FC00005u);
    EXPECT_EQ(bits_of(m.im), 0x7FC00005u);
    const complex a3{from_bits(kOne), from_bits(0x40000000u)};
    const complex b3{from_bits(0x7FC00008u), from_bits(0x7FC00009u)};
    q = a3 / b3;
    EXPECT_EQ(bits_of(q.re), 0x7FC00008u);
    EXPECT_EQ(bits_of(q.im), 0x7FC00008u);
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
}

TEST(ComplexFunctions, AbsArgNormProjPolarSpecials) {
    const std::uint32_t payload = 0x7FC00001u;
    const std::uint32_t payload2 = 0xFFA12345u;
    EXPECT_EQ(bits_of(ulpgrad::abs(complex{3.0f, 4.0f})), 0x40A00000u);
    EXPECT_EQ(bits_of(ulpgrad::abs(complex{from_bits(kPosZero), from_bits(kNegZero)})), kPosZero);
    EXPECT_EQ(bits_of(ulpgrad::abs(complex{from_bits(kPosInf), from_bits(payload)})), kPosInf);
    EXPECT_EQ(bits_of(ulpgrad::abs(complex{from_bits(payload), from_bits(kNegInf)})), kPosInf);
    EXPECT_EQ(bits_of(ulpgrad::abs(complex{from_bits(payload), from_bits(payload2)})), payload);

    EXPECT_EQ(bits_of(ulpgrad::arg(complex{from_bits(kOne), from_bits(kPosZero)})), kPosZero);
    EXPECT_EQ(bits_of(ulpgrad::arg(complex{from_bits(0xBF800000u), from_bits(kPosZero)})),
              0x40490FDBu);
    EXPECT_EQ(bits_of(ulpgrad::arg(complex{from_bits(kNegZero), from_bits(kNegZero)})),
              0xC0490FDBu);
    EXPECT_EQ(bits_of(ulpgrad::arg(complex{from_bits(kPosZero), from_bits(kOne)})), 0x3FC90FDBu);
    EXPECT_EQ(bits_of(ulpgrad::arg(complex{from_bits(kPosZero), from_bits(0xBF800000u)})),
              0xBFC90FDBu);
    EXPECT_EQ(bits_of(ulpgrad::arg(complex{from_bits(payload), from_bits(kPosInf)})), payload);
    EXPECT_EQ(bits_of(ulpgrad::arg(complex{from_bits(kPosInf), from_bits(payload)})), payload);

    EXPECT_EQ(bits_of(ulpgrad::norm(complex{3.0f, 4.0f})), 0x41C80000u);
    EXPECT_EQ(bits_of(ulpgrad::norm(complex{from_bits(kNegZero), from_bits(kNegZero)})), kPosZero);
    EXPECT_EQ(bits_of(ulpgrad::norm(complex{from_bits(0x7F7FFFFFu), from_bits(kPosZero)})), kPosInf);
    EXPECT_EQ(bits_of(ulpgrad::norm(complex{from_bits(kPosInf), from_bits(payload)})), payload);
    EXPECT_EQ(bits_of(ulpgrad::norm(complex{from_bits(payload), from_bits(kPosInf)})), payload);

    const complex proj_inf = ulpgrad::proj(complex{from_bits(kNegInf), from_bits(0xC0000000u)});
    EXPECT_EQ(bits_of(proj_inf.re), kPosInf);
    EXPECT_EQ(bits_of(proj_inf.im), kNegZero);
    const complex proj_im_inf = ulpgrad::proj(complex{from_bits(kOne), from_bits(kPosInf)});
    EXPECT_EQ(bits_of(proj_im_inf.re), kPosInf);
    EXPECT_EQ(bits_of(proj_im_inf.im), kPosZero);
    const complex proj_nan = ulpgrad::proj(complex{from_bits(payload), from_bits(0xC0000000u)});
    EXPECT_EQ(bits_of(proj_nan.re), payload);
    EXPECT_EQ(bits_of(proj_nan.im), 0xC0000000u);

    const complex p0 = ulpgrad::polar(2.0f, from_bits(kPosZero));
    EXPECT_EQ(bits_of(p0.re), 0x40000000u);
    EXPECT_EQ(bits_of(p0.im), kPosZero);
    const complex pn0 = ulpgrad::polar(2.0f, from_bits(kNegZero));
    EXPECT_EQ(bits_of(pn0.re), 0x40000000u);
    EXPECT_EQ(bits_of(pn0.im), kNegZero);
    const complex pinf = ulpgrad::polar(from_bits(kPosInf), 1.0f);
    EXPECT_EQ(bits_of(pinf.re), kPosInf);
    EXPECT_EQ(bits_of(pinf.im), kPosInf);
    const complex pninf = ulpgrad::polar(from_bits(kNegInf), from_bits(0xBFC00000u));
    EXPECT_EQ(bits_of(pninf.re), kNegInf);
    EXPECT_EQ(bits_of(pninf.im), kPosInf);
    complex pinf_theta = ulpgrad::polar(1.0f, from_bits(kPosInf));
    EXPECT_EQ(bits_of(pinf_theta.re), kQuietNan);
    EXPECT_EQ(bits_of(pinf_theta.im), kQuietNan);
    pinf_theta = ulpgrad::polar(from_bits(kPosInf), from_bits(kNegInf));
    EXPECT_EQ(bits_of(pinf_theta.re), kQuietNan);
    EXPECT_EQ(bits_of(pinf_theta.im), kQuietNan);
}

TEST(ComplexEquality, BitLevelIeeeRules) {
    const complex a{from_bits(kOne), from_bits(0x40000000u)};
    const complex same{from_bits(kOne), from_bits(0x40000000u)};
    const complex other{from_bits(kOne), from_bits(0x40400000u)};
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
    for (const std::uint32_t p : {0x7FC00000u, 0x7FC00001u, 0xFFA12345u}) {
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
// PR #2788 division cases
// ----------------------------------------------------------------------------- //

TEST(ComplexDivision, Pr2788SubnormalCasesBitExact) {
    const float u = from_bits(kMinSubnormal);
    auto expect_pair = [](complex q, std::uint32_t re, std::uint32_t im, const char* what) {
        EXPECT_EQ(bits_of(q.re), re) << what << " real";
        EXPECT_EQ(bits_of(q.im), im) << what << " imag";
    };
    expect_pair(complex{u, u} / complex{u, u}, 0x3F800000u, kPosZero, "(u,u)/(u,u)");
    expect_pair(complex{4.0f * u, 0.0f} / complex{2.0f, 2.0f}, kMinSubnormal,
                0x80000001u, "(4u,0)/(2,2)");
    const float b = 0x1.8p-80f;
    const float c = 0x1p-80f;
    expect_pair(complex{-2.0f * u, b} / complex{c, u}, 0x9C800000u, 0x3FC00000u,
                "partialUnderflow 1");
    expect_pair(complex{b, -2.0f * u} / complex{u, c}, 0x9C800000u, 0xBFC00000u,
                "partialUnderflow 2");
    const float a_exact = from_bits(0x802FFFFFu);
    const float b_exact = 0x1.8p-80f;
    const float c_exact = 0x1.8p-79f;
    const float d_exact = 0x1.8p-127f;
    expect_pair(complex{a_exact, b_exact} / complex{c_exact, d_exact}, 0x1C2AAAABu,
                0x3F000000u, "exactSubnormalProduct 1");
    expect_pair(complex{b_exact, a_exact} / complex{d_exact, c_exact}, 0x1C2AAAABu,
                0xBF000000u, "exactSubnormalProduct 2");
    const float big = 0x1p127f;
    expect_pair(complex{u, big} / complex{1.0f, 0.0f}, kMinSubnormal, 0x7F000000u,
                "axisAligned 1");
    expect_pair(complex{big, u} / complex{1.0f, 0.0f}, 0x7F000000u, kMinSubnormal,
                "axisAligned 2");
    expect_pair(complex{u, big} / complex{0.0f, 1.0f}, 0x7F000000u, 0x80000001u,
                "axisAligned 3");
}

TEST(ComplexDivision, Pr2788NormalSelfDivisionWithinTolerance) {
    const float max_f = std::numeric_limits<float>::max();
    const float min_f = std::numeric_limits<float>::min();
    const float tolerance = 4.0f * std::numeric_limits<float>::epsilon();
    const complex cases[] = {
        complex{min_f, -min_f},
        complex{0.75f * max_f, 0.75f * max_f},
        complex{-max_f, 0.5f * max_f},
    };
    for (const complex& z : cases) {
        const complex q = z / z;
        EXPECT_LE(std::fabs(q.re - 1.0f), tolerance);
        EXPECT_LE(std::fabs(q.im), tolerance);
    }
}

TEST(ComplexDivision, Pr2788RangeWithinEightEps) {
    const float values[5][2] = {
        {3e19f, 4e19f}, {-4e19f, 3e19f}, {3e-25f, -4e-25f}, {4e-25f, 3e-25f}, {1.5f, -2.5f},
    };
    const double eps = static_cast<double>(std::numeric_limits<float>::epsilon());
    const double min_f = static_cast<double>(std::numeric_limits<float>::min());
    const double max_f = static_cast<double>(std::numeric_limits<float>::max());
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 5; ++j) {
            const double ar = static_cast<double>(values[i][0]);
            const double ai = static_cast<double>(values[i][1]);
            const double br = static_cast<double>(values[j][0]);
            const double bi = static_cast<double>(values[j][1]);
            const double den = br * br + bi * bi;
            const double exp_re = (ar * br + ai * bi) / den;
            const double exp_im = (ai * br - ar * bi) / den;
            const double mag = std::sqrt(exp_re * exp_re + exp_im * exp_im);
            if (!std::isfinite(mag) || mag < min_f || mag > max_f) {
                continue;
            }
            const complex q = complex{values[i][0], values[i][1]} /
                              complex{values[j][0], values[j][1]};
            const double tol = 8.0 * eps * mag;
            EXPECT_LE(std::fabs(static_cast<double>(q.re) - exp_re), tol) << i << "," << j;
            EXPECT_LE(std::fabs(static_cast<double>(q.im) - exp_im), tol) << i << "," << j;
        }
        const double ar = static_cast<double>(values[i][0]);
        const double ai = static_cast<double>(values[i][1]);
        const double den = ar * ar + ai * ai;
        const double exp_re = 2.0 * ar / den;
        const double exp_im = -2.0 * ai / den;
        const double mag = std::sqrt(exp_re * exp_re + exp_im * exp_im);
        if (std::isfinite(mag) && mag <= max_f) {
            const complex q = complex{2.0f, 0.0f} / complex{values[i][0], values[i][1]};
            const double tol = 8.0 * eps * mag;
            EXPECT_LE(std::fabs(static_cast<double>(q.re) - exp_re), tol) << "2/v " << i;
            EXPECT_LE(std::fabs(static_cast<double>(q.im) - exp_im), tol) << "2/v " << i;
        }
    }
}

// ----------------------------------------------------------------------------- //
// Helpers against the hardware and the subnormal grid
// ----------------------------------------------------------------------------- //

TEST(ComplexHelpers, AddIeeeMatchesHardwareAndSpecials) {
    EXPECT_EQ(bits_of(add_ieee(from_bits(kPosZero), from_bits(kNegZero))), kPosZero);
    EXPECT_EQ(bits_of(add_ieee(from_bits(kNegZero), from_bits(kNegZero))), kNegZero);
    EXPECT_EQ(bits_of(add_ieee(from_bits(kPosInf), from_bits(kNegInf))), kQuietNan);
    EXPECT_EQ(bits_of(add_ieee(from_bits(kPosInf), from_bits(0xFFC12345u))), 0xFFC12345u);
    EXPECT_EQ(bits_of(add_ieee(from_bits(0x7FC00001u), 1.0f)), 0x7FC00001u);
    EXPECT_EQ(bits_of(add_ieee(1.0f, from_bits(0x7FC00001u))), 0x7FC00001u);
    EXPECT_EQ(bits_of(add_ieee(from_bits(0x7FC00001u), from_bits(0x7FC00002u))), 0x7FC00001u);
    EXPECT_EQ(bits_of(add_ieee(from_bits(kMinSubnormal), from_bits(kMinSubnormal))), 0x00000002u);
    EXPECT_EQ(bits_of(add_ieee(from_bits(kMinSubnormal), from_bits(kMinSubnormal | 0x80000000u))),
              kPosZero);
    EXPECT_EQ(bits_of(add_ieee(1.0f, from_bits(0x33000000u))), kOne);
    EXPECT_EQ(bits_of(add_ieee(1.0f, from_bits(0x33800000u))), kOne);
    EXPECT_EQ(bits_of(add_ieee(1.0f, from_bits(0x33C00000u))), 0x3F800001u);
    EXPECT_EQ(bits_of(add_ieee(from_bits(0x7F7FFFFFu), from_bits(0x7F7FFFFFu))), kPosInf);
    for (int i = 0; i < 1000000; ++i) {
        const std::uint32_t ab = (i % 4 == 0)
                                     ? ((next_u32() & 0x80000000u) | (next_u32() % 0x00800000u))
                                     : random_finite_bits();
        const std::uint32_t bb = random_finite_bits();
        const float a = from_bits(ab);
        const float b = from_bits(bb);
        volatile float va = a;
        volatile float vb = b;
        const float hardware = va + vb;
        EXPECT_EQ(bits_of(add_ieee(a, b)), bits_of(hardware))
            << "a=0x" << std::hex << ab << " b=0x" << bb;
    }
}

void expect_subnormal_rounding(float got, float hardware, std::uint32_t a, std::uint32_t b,
                               const char* what) {
    const std::uint32_t gb = bits_of(got);
    const std::uint32_t hb = bits_of(hardware);
    if (gb == hb) {
        return;
    }
    const bool both_tiny =
        (gb & 0x7F800000u) == 0u && (hb & 0x7F800000u) == 0u;
    const bool same_sign = ((gb ^ hb) & 0x80000000u) == 0u;
    EXPECT_TRUE(both_tiny && same_sign && ulp_distance(got, hardware) <= 1u)
        << what << " a=0x" << std::hex << a << " b=0x" << b << " got=0x" << gb << " hw=0x"
        << hb;
}

TEST(ComplexHelpers, MultiplyIeeeMatchesHardwareAndSpecials) {
    EXPECT_EQ(bits_of(multiply_ieee(from_bits(kPosInf), from_bits(kPosZero), 0)), kQuietNan);
    EXPECT_EQ(bits_of(multiply_ieee(from_bits(kPosZero), from_bits(kNegInf), 0)), kQuietNan);
    EXPECT_EQ(bits_of(multiply_ieee(from_bits(0x7FC00001u), from_bits(kPosInf), 0)),
              0x7FC00001u);
    EXPECT_EQ(bits_of(multiply_ieee(1.0f, from_bits(0x7FC00003u), 0)), 0x7FC00003u);
    EXPECT_EQ(bits_of(multiply_ieee(from_bits(kNegZero), 2.0f, 0)), kNegZero);
    EXPECT_EQ(bits_of(multiply_ieee(from_bits(kMinSubnormal), 0.5f, 0)), kPosZero);
    EXPECT_EQ(bits_of(multiply_ieee(from_bits(kMinSubnormal), 2.0f, 0)), 0x00000002u);
    EXPECT_EQ(bits_of(multiply_ieee(from_bits(0x3FC00000u), from_bits(0x40000000u), 1)),
              0x40C00000u);
    for (int i = 0; i < 1000000; ++i) {
        const std::uint32_t ab = random_finite_bits();
        const std::uint32_t bb = (i % 4 == 0)
                                     ? ((next_u32() & 0x80000000u) | (next_u32() % 0x00800000u))
                                     : random_finite_bits();
        const float a = from_bits(ab);
        const float b = from_bits(bb);
        volatile float va = a;
        volatile float vb = b;
        const float hardware = va * vb;
        expect_subnormal_rounding(multiply_ieee(a, b, 0), hardware, ab, bb, "multiply");
    }
}

TEST(ComplexHelpers, DivideIeeeMatchesHardwareAndSpecials) {
    EXPECT_EQ(bits_of(divide_ieee(from_bits(kPosZero), from_bits(kPosZero), 0)), kQuietNan);
    EXPECT_EQ(bits_of(divide_ieee(from_bits(kPosInf), from_bits(kPosInf), 0)), kQuietNan);
    EXPECT_EQ(bits_of(divide_ieee(from_bits(kOne), from_bits(kPosZero), 0)), kPosInf);
    EXPECT_EQ(bits_of(divide_ieee(from_bits(0xBF800000u), from_bits(kPosZero), 0)), kNegInf);
    EXPECT_EQ(bits_of(divide_ieee(from_bits(kPosZero), from_bits(kOne), 0)), kPosZero);
    EXPECT_EQ(bits_of(divide_ieee(from_bits(kOne), from_bits(kPosInf), 0)), kPosZero);
    EXPECT_EQ(bits_of(divide_ieee(from_bits(0xBF800000u), from_bits(kPosInf), 0)), kNegZero);
    EXPECT_EQ(bits_of(divide_ieee(from_bits(0x7FC00001u), from_bits(kPosInf), 0)), 0x7FC00001u);
    EXPECT_EQ(bits_of(divide_ieee(from_bits(kMinSubnormal), 2.0f, 0)), kPosZero);
    EXPECT_EQ(bits_of(divide_ieee(from_bits(0x00000003u), 2.0f, 0)), 0x00000002u);
    EXPECT_EQ(bits_of(divide_ieee(from_bits(kOne), from_bits(kMinSubnormal), 0)), kPosInf);
    EXPECT_EQ(bits_of(divide_ieee(from_bits(0x40000000u), from_bits(0x40000000u), 1)),
              0x40000000u);
    EXPECT_EQ(bits_of(divide_ieee(from_bits(0x40000000u), from_bits(0x40000000u), -1)),
              0x3F000000u);
    EXPECT_EQ(bits_of(divide_ieee(from_bits(0x7FC00001u), from_bits(kOne), 3)), 0x7FC00001u);
    for (int i = 0; i < 1000000; ++i) {
        const std::uint32_t ab = random_finite_bits();
        const std::uint32_t bb = random_finite_bits();
        if ((bb & 0x7FFFFFFFu) == 0u) {
            continue;
        }
        const float a = from_bits(ab);
        const float b = from_bits(bb);
        volatile float va = a;
        volatile float vb = b;
        const float hardware = va / vb;
        expect_subnormal_rounding(divide_ieee(a, b, 0), hardware, ab, bb, "divide");
    }
}

TEST(ComplexHelpers, ScaleValueMatchesLdexpAndSubnormalCases) {
    EXPECT_EQ(bits_of(scale_value(from_bits(kPosZero), 5)), kPosZero);
    EXPECT_EQ(bits_of(scale_value(from_bits(kNegZero), 5)), kNegZero);
    EXPECT_EQ(bits_of(scale_value(from_bits(kPosInf), -5)), kPosInf);
    EXPECT_EQ(bits_of(scale_value(from_bits(0x7FC00001u), 5)), 0x7FC00001u);
    EXPECT_EQ(bits_of(scale_value(from_bits(kMinSubnormal), 1)), 0x00000002u);
    EXPECT_EQ(bits_of(scale_value(from_bits(kMinSubnormal), -1)), kPosZero);
    EXPECT_EQ(bits_of(scale_value(from_bits(0x00000003u), -1)), 0x00000002u);
    EXPECT_EQ(bits_of(scale_value(from_bits(kMinSubnormal), 23)), 0x00800000u);
    EXPECT_EQ(bits_of(scale_value(from_bits(kMinSubnormal), 47)), 0x0C800000u);
    EXPECT_EQ(bits_of(scale_value(from_bits(0x7F7FFFFFu), 1)), kPosInf);
    EXPECT_EQ(bits_of(scale_value(from_bits(0x7F7FFFFFu | 0x80000000u), 1)), kNegInf);
    for (int i = 0; i < 200000; ++i) {
        const float x = from_bits(random_normal_bits());
        const int k = static_cast<int>(next_u32() % 301u) - 150;
        const float expected = static_cast<float>(std::ldexp(static_cast<double>(x), k));
        EXPECT_EQ(bits_of(scale_value(x, k)), bits_of(expected))
            << "x=0x" << std::hex << bits_of(x) << " k=" << std::dec << k;
    }
}

TEST(ComplexIdentities, StdComplexDoubleMatchesTwentyFunctionsAndIdentities) {
    using ulpgrad::complex;
    const complex points[] = {{0.6f, 0.8f},  {0.45f, -0.75f}, {-0.35f, 0.55f},
                              {1.25f, 0.6f}, {-1.4f, 0.9f}};
    const complex w{1.3f, 0.7f};
    const std::complex<double> cw{static_cast<double>(w.re), static_cast<double>(w.im)};
    const double half_pi = std::acos(-1.0) / 2.0;
    for (const complex z : points) {
        const std::complex<double> cz{static_cast<double>(z.re), static_cast<double>(z.im)};
        expect_complex_close(ulpgrad::exp(z), std::exp(cz), "exp");
        expect_complex_close(ulpgrad::log(z), std::log(cz), "log");
        expect_complex_close(ulpgrad::log2(z), std::log(cz) / std::log(2.0), "log2");
        expect_complex_close(ulpgrad::log10(z), std::log(cz) / std::log(10.0), "log10");
        expect_complex_close(ulpgrad::sqrt(z), std::sqrt(cz), "sqrt");
        expect_complex_close(ulpgrad::rsqrt(z), 1.0 / std::sqrt(cz), "rsqrt");
        expect_complex_close(ulpgrad::pow(z, w), std::pow(cz, cw), "pow(z,w)");
        expect_complex_close(ulpgrad::sin(z), std::sin(cz), "sin");
        expect_complex_close(ulpgrad::cos(z), std::cos(cz), "cos");
        expect_complex_close(ulpgrad::tan(z), std::tan(cz), "tan");
        expect_complex_close(ulpgrad::asin(z), std::asin(cz), "asin");
        expect_complex_close(ulpgrad::acos(z), std::acos(cz), "acos");
        expect_complex_close(ulpgrad::atan(z), std::atan(cz), "atan");
        expect_complex_close(ulpgrad::sinh(z), std::sinh(cz), "sinh");
        expect_complex_close(ulpgrad::cosh(z), std::cosh(cz), "cosh");
        expect_complex_close(ulpgrad::tanh(z), std::tanh(cz), "tanh");
        expect_complex_close(ulpgrad::asinh(z), std::asinh(cz), "asinh");
        expect_complex_close(ulpgrad::acosh(z), std::acosh(cz), "acosh");
        expect_complex_close(ulpgrad::atanh(z), std::atanh(cz), "atanh");

        const complex s = ulpgrad::sin(z);
        const complex c = ulpgrad::cos(z);
        expect_complex_close(s * s + c * c, std::complex<double>(1.0, 0.0),
                             "sin^2+cos^2");
        const complex sh = ulpgrad::sinh(z);
        const complex ch = ulpgrad::cosh(z);
        expect_complex_close(ch * ch - sh * sh, std::complex<double>(1.0, 0.0),
                             "cosh^2-sinh^2");
        expect_complex_close(ulpgrad::exp(ulpgrad::log(z)), cz, "exp(log z)");
        const complex root = ulpgrad::sqrt(z);
        expect_complex_close(root * root, cz, "sqrt(z)^2");
        expect_complex_close(ulpgrad::tanh(z), std::sinh(cz) / std::cosh(cz),
                             "tanh=sinh/cosh");
        expect_complex_close(ulpgrad::acos(z),
                             std::complex<double>(half_pi, 0.0) - std::asin(cz),
                             "acos=pi/2-asin");
        expect_complex_close(ulpgrad::pow(z, complex{1.0f, 0.0f}), cz, "pow(z,1)");
        expect_complex_close(ulpgrad::pow(z, complex{0.0f, 0.0f}),
                             std::complex<double>(1.0, 0.0), "pow(z,0)");
        expect_complex_close(ulpgrad::pow(z, complex{-1.0f, 0.0f}), 1.0 / cz,
                             "pow(z,-1)");
    }
}

TEST(ComplexGolden, PowP6NearTieReachesTheDeclaredThreeUlpBucket) {
    // Real base and real non-integer exponent: pow(|x|, a) with |x| = 1 + 2^-23
    // rounds to 1.0 (one ULP below the reference) and the product lands three ULP off.
    const complex z{from_bits(0xBF800001u), from_bits(0x00000000u)};
    const complex w{from_bits(0x3F000001u), from_bits(0x00000000u)};
    const complex p = ulpgrad::pow(z, w);
    EXPECT_EQ(ulp_distance(p.re, from_bits(0xB4490FDDu)), 3u);
    EXPECT_EQ(ulp_distance(p.im, from_bits(0x3F800001u)), 1u);
    EXPECT_EQ(static_cast<unsigned>(ulpgrad::complex_pow_re_error_bounds[1].max_ulp), 3u);
    EXPECT_LE(ulp_distance(p.re, from_bits(0xB4490FDDu)),
              static_cast<unsigned>(ulpgrad::complex_pow_re_error_bounds[1].max_ulp));
}

TEST(ComplexConditioning, PowP5AndP8MeasuredOutsideSample) {
    using ulpgrad::complex;
    const complex z5{from_bits(0x3F19999Au), from_bits(0x3F4CCCCDu)};
    const complex p100 = ulpgrad::pow(z5, complex{100.0f, 0.0f});
    EXPECT_EQ(ulp_distance(p100.re, from_bits(0x3D57182Cu)), 580u);
    EXPECT_EQ(ulp_distance(p100.im, from_bits(0xBF7FA5BBu)), 10u);
    const complex p2_20 = ulpgrad::pow(z5, complex{1048576.0f, 0.0f});
    EXPECT_EQ(ulp_distance(p2_20.re, from_bits(0xBF2A80B0u)), 359048u);
    EXPECT_EQ(ulp_distance(p2_20.im, from_bits(0xBF478FD6u)), 177166u);
    const complex z8{from_bits(0x3F519AEFu), from_bits(0x3F12F99Bu)};
    const complex w8{from_bits(0x4E6E6B28u), from_bits(0x3F800000u)};
    const complex p8 = ulpgrad::pow(z8, w8);
    EXPECT_EQ(ulp_distance(p8.re, from_bits(0xBF937484u)), 761u);
    EXPECT_EQ(ulp_distance(p8.im, from_bits(0x42D3E8F4u)), 1u);
    const complex w16{from_bits(0x506E6B28u), from_bits(0x3F800000u)};
    const complex p16 = ulpgrad::pow(z8, w16);
    EXPECT_EQ(ulp_distance(p16.re, from_bits(0x7BE6BD85u)), 38u);
    EXPECT_EQ(ulp_distance(p16.im, from_bits(0x7AA230DDu)), 882u);
    const complex w25{from_bits(0x50BA43B7u), from_bits(0x3F800000u)};
    const complex p25 = ulpgrad::pow(z8, w25);
    EXPECT_EQ(bits_of(p25.re), 0xFF800000u);
    EXPECT_EQ(bits_of(p25.im), 0x7F800000u);
}
