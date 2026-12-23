// The shipped functions on the device, measured against the golden reference.
//
// The driver -- one golden file per function, host against device bit for bit, the
// device against the mpmath reference, the declared bound read from the generated
// table -- is tests/device/harness.h, shared with harness_selfcheck.cu. This file
// is what belongs to these functions: the slot table and the kernel.
//
// The kernel is written out one assignment per slot and output, never a
// combination: `exp(x) + 3.0f * exp2(x)` is a product-plus-add, and nvcc contracts
// it into an fma while the host compiler does not. That single line of test code
// once reported a parity failure that belonged to the harness, not to the library.
//
// Slot layout: argument `a` of point `i` is `x[a * n + i]`, result `o` of slot `s`
// is `y[(s * kMaxOutputs + o) * n + i]`. The kernel is told the file's arity, so
// the two-argument `atan2` line only runs on the atan2 file: the other files
// upload one column, and reading the second one anyway would read past it.
//
// Exit codes: 0 pass, 1 failure, 77 skipped because there is no device.
//
// Build and run: tests\device\run.bat (Windows) or bash tests/device/run.sh.
//
//   nvcc -arch=sm_75 -std=c++17 -O2 -I include -I tools -o exp_smoke exp_smoke.cu
//   ./exp_smoke ../../data/reference

#include "harness.h"

#include <ulpgrad/complex.h>
#include <ulpgrad/erf.h>
#include <ulpgrad/exp.h>
#include <ulpgrad/fma.h>
#include <ulpgrad/gelu.h>
#include <ulpgrad/hyperbolic.h>
#include <ulpgrad/hypot.h>
#include <ulpgrad/inverse_hyperbolic.h>
#include <ulpgrad/inverse_trig.h>
#include <ulpgrad/log.h>
#include <ulpgrad/minmax.h>
#include <ulpgrad/pow.h>
#include <ulpgrad/predicates.h>
#include <ulpgrad/remainder.h>
#include <ulpgrad/roots.h>
#include <ulpgrad/rounding.h>
#include <ulpgrad/rsqrt.h>
#include <ulpgrad/sigmoid.h>
#include <ulpgrad/sign.h>
#include <ulpgrad/silu.h>
#include <ulpgrad/tables.h>
#include <ulpgrad/tanh.h>
#include <ulpgrad/trig.h>

#include <cstdint>
#include <cstdio>

namespace {

constexpr int kSlotOutputs = ulpgrad_harness::kMaxOutputs;

// One entry per shipped function: the CSV stem, the arity, the output count, the
// host evaluator and the bound the header declares. The bound is read from the
// generated table, never copied here, so a stale number is impossible. The order
// of this table is the order of the kernel's assignments below: a slot without a
// line in the kernel reads whatever the previous slot left there.
constexpr ulpgrad_harness::Slot kSlots[] = {
    {"erf", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::erf(in[0]); },
     {ulpgrad::erf_max_ulp, 0}},
    {"erfc", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::erfc(in[0]); },
     {ulpgrad::erfc_max_ulp, 0}},
    {"exp", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::exp(in[0]); },
     {ulpgrad::exp_max_ulp, 0}},
    {"exp2", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::exp2(in[0]); },
     {ulpgrad::exp2_max_ulp, 0}},
    {"expm1", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::expm1(in[0]); },
     {ulpgrad::expm1_max_ulp, 0}},
    {"gelu_tanh", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::gelu_tanh(in[0]); },
     {ulpgrad::gelu_tanh_max_ulp, 0}},
    {"log", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::log(in[0]); },
     {ulpgrad::log_max_ulp, 0}},
    {"log2", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::log2(in[0]); },
     {ulpgrad::log2_max_ulp, 0}},
    {"log1p", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::log1p(in[0]); },
     {ulpgrad::log1p_max_ulp, 0}},
    {"rsqrt", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::rsqrt(in[0]); },
     {ulpgrad::rsqrt_max_ulp, 0}},
    {"sigmoid", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::sigmoid(in[0]); },
     {ulpgrad::sigmoid_max_ulp, 0}},
    {"silu", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::silu(in[0]); },
     {ulpgrad::silu_max_ulp, 0}},
    {"tanh", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::tanh(in[0]); },
     {ulpgrad::tanh_max_ulp, 0}},
    {"cos", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::cos(in[0]); },
     {ulpgrad::cos_max_ulp, 0}},
    {"sin", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::sin(in[0]); },
     {ulpgrad::sin_max_ulp, 0}},
    {"sincos", 1, 2, [](const float* in, float* out) { ulpgrad::sincos(in[0], &out[0], &out[1]); },
     {ulpgrad::sincos_out0_max_ulp, ulpgrad::sincos_out1_max_ulp}},
    {"acos", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::acos(in[0]); },
     {ulpgrad::acos_max_ulp, 0}},
    {"asin", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::asin(in[0]); },
     {ulpgrad::asin_max_ulp, 0}},
    {"atan2", 2, 1, [](const float* in, float* out) { out[0] = ulpgrad::atan2(in[0], in[1]); },
     {ulpgrad::atan2_max_ulp, 0}},
    {"hypot", 2, 1, [](const float* in, float* out) { out[0] = ulpgrad::hypot(in[0], in[1]); },
     {ulpgrad::hypot_max_ulp, 0}},
    {"pow", 2, 1, [](const float* in, float* out) { out[0] = ulpgrad::pow(in[0], in[1]); },
     {ulpgrad::pow_max_ulp, 0}},
    {"atan", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::atan(in[0]); },
     {ulpgrad::atan_max_ulp, 0}},
    {"log10", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::log10(in[0]); },
     {ulpgrad::log10_max_ulp, 0}},
    {"sqrt", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::sqrt(in[0]); },
     {ulpgrad::sqrt_max_ulp, 0}},
    {"tan", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::tan(in[0]); },
     {ulpgrad::tan_max_ulp, 0}},
    {"acosh", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::acosh(in[0]); },
     {ulpgrad::acosh_max_ulp, 0}},
    {"asinh", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::asinh(in[0]); },
     {ulpgrad::asinh_max_ulp, 0}},
    {"atanh", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::atanh(in[0]); },
     {ulpgrad::atanh_max_ulp, 0}},
    {"cosh", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::cosh(in[0]); },
     {ulpgrad::cosh_max_ulp, 0}},
    {"sinh", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::sinh(in[0]); },
     {ulpgrad::sinh_max_ulp, 0}},
    {"cbrt", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::cbrt(in[0]); },
     {ulpgrad::cbrt_max_ulp, 0}},
    {"fmod", 2, 1, [](const float* in, float* out) { out[0] = ulpgrad::fmod(in[0], in[1]); },
     {ulpgrad::fmod_max_ulp, 0}},
    {"remainder", 2, 1,
     [](const float* in, float* out) { out[0] = ulpgrad::remainder(in[0], in[1]); },
     {ulpgrad::remainder_max_ulp, 0}},
    {"fma", 3, 1,
     [](const float* in, float* out) { out[0] = ulpgrad::fma(in[0], in[1], in[2]); },
     {ulpgrad::fma_max_ulp, 0}},
    {"abs", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::abs(in[0]); },
     {ulpgrad::abs_max_ulp, 0}},
    {"copysign", 2, 1,
     [](const float* in, float* out) { out[0] = ulpgrad::copysign(in[0], in[1]); },
     {ulpgrad::copysign_max_ulp, 0}},
    {"isnan", 1, 1, nullptr, {ulpgrad::isnan_max_mismatches, 0},
     [](const float* in, std::uint64_t* out) { out[0] = ulpgrad::isnan(in[0]) ? 1u : 0u; },
     {ulpgrad_reference::OutputType::kBool, ulpgrad_reference::OutputType::kBool}},
    {"isinf", 1, 1, nullptr, {ulpgrad::isinf_max_mismatches, 0},
     [](const float* in, std::uint64_t* out) { out[0] = ulpgrad::isinf(in[0]) ? 1u : 0u; },
     {ulpgrad_reference::OutputType::kBool, ulpgrad_reference::OutputType::kBool}},
    {"isfinite", 1, 1, nullptr, {ulpgrad::isfinite_max_mismatches, 0},
     [](const float* in, std::uint64_t* out) { out[0] = ulpgrad::isfinite(in[0]) ? 1u : 0u; },
     {ulpgrad_reference::OutputType::kBool, ulpgrad_reference::OutputType::kBool}},
    {"ceil", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::ceil(in[0]); },
     {ulpgrad::ceil_max_ulp, 0}},
    {"floor", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::floor(in[0]); },
     {ulpgrad::floor_max_ulp, 0}},
    {"trunc", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::trunc(in[0]); },
     {ulpgrad::trunc_max_ulp, 0}},
    {"round", 1, 1, [](const float* in, float* out) { out[0] = ulpgrad::round(in[0]); },
     {ulpgrad::round_max_ulp, 0}},
    {"lround", 1, 1, nullptr, {ulpgrad::lround_max_mismatches, 0},
     [](const float* in, std::uint64_t* out) {
         out[0] = static_cast<std::uint64_t>(static_cast<std::int64_t>(ulpgrad::lround(in[0])));
     },
     {ulpgrad_reference::OutputType::kInt64, ulpgrad_reference::OutputType::kInt64}},
    {"llround", 1, 1, nullptr, {ulpgrad::llround_max_mismatches, 0},
     [](const float* in, std::uint64_t* out) {
         out[0] = static_cast<std::uint64_t>(static_cast<std::int64_t>(ulpgrad::llround(in[0])));
     },
     {ulpgrad_reference::OutputType::kInt64, ulpgrad_reference::OutputType::kInt64}},
    {"min", 2, 1,
     [](const float* in, float* out) { out[0] = ulpgrad::min(in[0], in[1]); },
     {ulpgrad::min_max_ulp, 0}},
    {"max", 2, 1,
     [](const float* in, float* out) { out[0] = ulpgrad::max(in[0], in[1]); },
     {ulpgrad::max_max_ulp, 0}},
    {"complex_abs", 2, 1,
     [](const float* in, float* out) {
         out[0] = ulpgrad::abs(ulpgrad::complex{in[0], in[1]});
     },
     {ulpgrad::complex_abs_max_ulp, 0}},
    {"complex_arg", 2, 1,
     [](const float* in, float* out) {
         out[0] = ulpgrad::arg(ulpgrad::complex{in[0], in[1]});
     },
     {ulpgrad::complex_arg_max_ulp, 0}},
    {"complex_conj", 2, 2,
     [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::conj(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::complex_conj_re_max_ulp, ulpgrad::complex_conj_im_max_ulp}},
    {"complex_norm", 2, 1,
     [](const float* in, float* out) {
         out[0] = ulpgrad::norm(ulpgrad::complex{in[0], in[1]});
     },
     {ulpgrad::complex_norm_max_ulp, 0}},
    {"complex_proj", 2, 2,
     [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::proj(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::complex_proj_re_max_ulp, ulpgrad::complex_proj_im_max_ulp}},
    {"complex_polar", 2, 2,
     [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::polar(in[0], in[1]);
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::complex_polar_re_max_ulp, ulpgrad::complex_polar_im_max_ulp}},
    {"complex_add", 4, 2,
     [](const float* in, float* out) {
         const ulpgrad::complex z =
             ulpgrad::complex{in[0], in[1]} + ulpgrad::complex{in[2], in[3]};
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::complex_add_re_max_ulp, ulpgrad::complex_add_im_max_ulp}},
    {"complex_sub", 4, 2,
     [](const float* in, float* out) {
         const ulpgrad::complex z =
             ulpgrad::complex{in[0], in[1]} - ulpgrad::complex{in[2], in[3]};
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::complex_sub_re_max_ulp, ulpgrad::complex_sub_im_max_ulp}},
    {"complex_neg", 2, 2,
     [](const float* in, float* out) {
         const ulpgrad::complex z = -ulpgrad::complex{in[0], in[1]};
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::complex_neg_re_max_ulp, ulpgrad::complex_neg_im_max_ulp}},
    {"complex_mul", 4, 2,
     [](const float* in, float* out) {
         const ulpgrad::complex z =
             ulpgrad::complex{in[0], in[1]} * ulpgrad::complex{in[2], in[3]};
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::complex_mul_re_max_ulp, ulpgrad::complex_mul_im_max_ulp}},
    {"complex_div", 4, 2,
     [](const float* in, float* out) {
         const ulpgrad::complex z =
             ulpgrad::complex{in[0], in[1]} / ulpgrad::complex{in[2], in[3]};
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::complex_div_re_max_ulp, ulpgrad::complex_div_im_max_ulp}},
    {"complex_eq", 4, 1, nullptr, {ulpgrad::complex_eq_max_mismatches, 0},
     [](const float* in, std::uint64_t* out) {
         out[0] = (ulpgrad::complex{in[0], in[1]} == ulpgrad::complex{in[2], in[3]}) ? 1u : 0u;
     },
     {ulpgrad_reference::OutputType::kBool, ulpgrad_reference::OutputType::kBool}},
    {"complex_ne", 4, 1, nullptr, {ulpgrad::complex_ne_max_mismatches, 0},
     [](const float* in, std::uint64_t* out) {
         out[0] = (ulpgrad::complex{in[0], in[1]} != ulpgrad::complex{in[2], in[3]}) ? 1u : 0u;
     },
     {ulpgrad_reference::OutputType::kBool, ulpgrad_reference::OutputType::kBool}},
};

constexpr int kSlotCount = static_cast<int>(sizeof kSlots / sizeof kSlots[0]);

// `arity` is the number of input columns the file being run carries: a slot that
// needs two arguments cannot be evaluated on a one-argument file, and reading the
// second column anyway would read past the upload.
__global__ void apply(const float* x, float* y, std::uint64_t* raw, int n, int arity) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (arity == 1) {
            y[(0 * kSlotOutputs + 0) * n + i] = ulpgrad::erf(x[i]);
            y[(1 * kSlotOutputs + 0) * n + i] = ulpgrad::erfc(x[i]);
            y[(2 * kSlotOutputs + 0) * n + i] = ulpgrad::exp(x[i]);
            y[(3 * kSlotOutputs + 0) * n + i] = ulpgrad::exp2(x[i]);
            y[(4 * kSlotOutputs + 0) * n + i] = ulpgrad::expm1(x[i]);
            y[(5 * kSlotOutputs + 0) * n + i] = ulpgrad::gelu_tanh(x[i]);
            y[(6 * kSlotOutputs + 0) * n + i] = ulpgrad::log(x[i]);
            y[(7 * kSlotOutputs + 0) * n + i] = ulpgrad::log2(x[i]);
            y[(8 * kSlotOutputs + 0) * n + i] = ulpgrad::log1p(x[i]);
            y[(9 * kSlotOutputs + 0) * n + i] = ulpgrad::rsqrt(x[i]);
            y[(10 * kSlotOutputs + 0) * n + i] = ulpgrad::sigmoid(x[i]);
            y[(11 * kSlotOutputs + 0) * n + i] = ulpgrad::silu(x[i]);
            y[(12 * kSlotOutputs + 0) * n + i] = ulpgrad::tanh(x[i]);
            y[(13 * kSlotOutputs + 0) * n + i] = ulpgrad::cos(x[i]);
            y[(14 * kSlotOutputs + 0) * n + i] = ulpgrad::sin(x[i]);
            float sine = 0.0f;
            float cosine = 0.0f;
            ulpgrad::sincos(x[i], &sine, &cosine);
            y[(15 * kSlotOutputs + 0) * n + i] = sine;
            y[(15 * kSlotOutputs + 1) * n + i] = cosine;
            y[(16 * kSlotOutputs + 0) * n + i] = ulpgrad::acos(x[i]);
            y[(17 * kSlotOutputs + 0) * n + i] = ulpgrad::asin(x[i]);
            y[(21 * kSlotOutputs + 0) * n + i] = ulpgrad::atan(x[i]);
            y[(22 * kSlotOutputs + 0) * n + i] = ulpgrad::log10(x[i]);
            y[(23 * kSlotOutputs + 0) * n + i] = ulpgrad::sqrt(x[i]);
            y[(24 * kSlotOutputs + 0) * n + i] = ulpgrad::tan(x[i]);
            y[(25 * kSlotOutputs + 0) * n + i] = ulpgrad::acosh(x[i]);
            y[(26 * kSlotOutputs + 0) * n + i] = ulpgrad::asinh(x[i]);
            y[(27 * kSlotOutputs + 0) * n + i] = ulpgrad::atanh(x[i]);
            y[(28 * kSlotOutputs + 0) * n + i] = ulpgrad::cosh(x[i]);
            y[(29 * kSlotOutputs + 0) * n + i] = ulpgrad::sinh(x[i]);
            y[(30 * kSlotOutputs + 0) * n + i] = ulpgrad::cbrt(x[i]);
            y[(34 * kSlotOutputs + 0) * n + i] = ulpgrad::abs(x[i]);
            raw[(36 * kSlotOutputs + 0) * n + i] = ulpgrad::isnan(x[i]) ? 1u : 0u;
            raw[(37 * kSlotOutputs + 0) * n + i] = ulpgrad::isinf(x[i]) ? 1u : 0u;
            raw[(38 * kSlotOutputs + 0) * n + i] = ulpgrad::isfinite(x[i]) ? 1u : 0u;
            y[(39 * kSlotOutputs + 0) * n + i] = ulpgrad::ceil(x[i]);
            y[(40 * kSlotOutputs + 0) * n + i] = ulpgrad::floor(x[i]);
            y[(41 * kSlotOutputs + 0) * n + i] = ulpgrad::trunc(x[i]);
            y[(42 * kSlotOutputs + 0) * n + i] = ulpgrad::round(x[i]);
            raw[(43 * kSlotOutputs + 0) * n + i] = static_cast<std::uint64_t>(
                static_cast<std::int64_t>(ulpgrad::lround(x[i])));
            raw[(44 * kSlotOutputs + 0) * n + i] = static_cast<std::uint64_t>(
                static_cast<std::int64_t>(ulpgrad::llround(x[i])));
        } else if (arity == 2) {
            y[(18 * kSlotOutputs + 0) * n + i] = ulpgrad::atan2(x[i], x[1 * n + i]);
            y[(19 * kSlotOutputs + 0) * n + i] = ulpgrad::hypot(x[i], x[1 * n + i]);
            y[(20 * kSlotOutputs + 0) * n + i] = ulpgrad::pow(x[i], x[1 * n + i]);
            y[(31 * kSlotOutputs + 0) * n + i] = ulpgrad::fmod(x[i], x[1 * n + i]);
            y[(32 * kSlotOutputs + 0) * n + i] = ulpgrad::remainder(x[i], x[1 * n + i]);
            y[(35 * kSlotOutputs + 0) * n + i] = ulpgrad::copysign(x[i], x[1 * n + i]);
            y[(45 * kSlotOutputs + 0) * n + i] = ulpgrad::min(x[i], x[1 * n + i]);
            y[(46 * kSlotOutputs + 0) * n + i] = ulpgrad::max(x[i], x[1 * n + i]);
            const ulpgrad::complex z{x[i], x[1 * n + i]};
            y[(47 * kSlotOutputs + 0) * n + i] = ulpgrad::abs(z);
            y[(48 * kSlotOutputs + 0) * n + i] = ulpgrad::arg(z);
            const ulpgrad::complex cj = ulpgrad::conj(z);
            y[(49 * kSlotOutputs + 0) * n + i] = cj.re;
            y[(49 * kSlotOutputs + 1) * n + i] = cj.im;
            y[(50 * kSlotOutputs + 0) * n + i] = ulpgrad::norm(z);
            const ulpgrad::complex pj = ulpgrad::proj(z);
            y[(51 * kSlotOutputs + 0) * n + i] = pj.re;
            y[(51 * kSlotOutputs + 1) * n + i] = pj.im;
            const ulpgrad::complex pw = ulpgrad::polar(x[i], x[1 * n + i]);
            y[(52 * kSlotOutputs + 0) * n + i] = pw.re;
            y[(52 * kSlotOutputs + 1) * n + i] = pw.im;
            const ulpgrad::complex ng = -z;
            y[(55 * kSlotOutputs + 0) * n + i] = ng.re;
            y[(55 * kSlotOutputs + 1) * n + i] = ng.im;
        } else if (arity == 3) {
            y[(33 * kSlotOutputs + 0) * n + i] =
                ulpgrad::fma(x[i], x[1 * n + i], x[2 * n + i]);
        } else {
            const ulpgrad::complex a{x[i], x[1 * n + i]};
            const ulpgrad::complex b{x[2 * n + i], x[3 * n + i]};
            const ulpgrad::complex sum = a + b;
            y[(53 * kSlotOutputs + 0) * n + i] = sum.re;
            y[(53 * kSlotOutputs + 1) * n + i] = sum.im;
            const ulpgrad::complex diff = a - b;
            y[(54 * kSlotOutputs + 0) * n + i] = diff.re;
            y[(54 * kSlotOutputs + 1) * n + i] = diff.im;
            const ulpgrad::complex prod = a * b;
            y[(56 * kSlotOutputs + 0) * n + i] = prod.re;
            y[(56 * kSlotOutputs + 1) * n + i] = prod.im;
            const ulpgrad::complex quot = a / b;
            y[(57 * kSlotOutputs + 0) * n + i] = quot.re;
            y[(57 * kSlotOutputs + 1) * n + i] = quot.im;
            raw[(58 * kSlotOutputs + 0) * n + i] = (a == b) ? 1u : 0u;
            raw[(59 * kSlotOutputs + 0) * n + i] = (a != b) ? 1u : 0u;
        }
    }
}

void launch(const float* x, float* y, std::uint64_t* raw, int n, int arity) {
    apply<<<(n + 255) / 256, 256>>>(x, y, raw, n, arity);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr,
                     "usage: %s <reference-dir>\n"
                     "  <reference-dir> is the directory holding the golden CSVs,\n"
                     "  for example data/reference or ..\\..\\data\\reference\n",
                     argv[0]);
        return 1;
    }
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::printf("[ SKIPPED ] no CUDA device available\n");
        return 77;
    }
    // Who ran this: a report from a backend this project does not own has to name its device.
    cudaDeviceProp properties{};
    int driver = 0;
    int runtime = 0;
    if (cudaGetDeviceProperties(&properties, 0) == cudaSuccess) {
        cudaDriverGetVersion(&driver);
        cudaRuntimeGetVersion(&runtime);
        std::printf("device: %s, sm_%d%d, CUDA driver %d.%d, runtime %d.%d\n", properties.name,
                    properties.major, properties.minor, driver / 1000, (driver % 1000) / 10,
                    runtime / 1000, (runtime % 1000) / 10);
    }
    return ulpgrad_harness::check(argv[1], kSlots, kSlotCount, launch);
}
