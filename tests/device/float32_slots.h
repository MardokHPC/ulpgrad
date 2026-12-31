// The float32 line: the eighty golden slots and the device body that evaluates
// them. Shared by tests/device/exp_smoke.cu (CUDA) and the HIP/SYCL device check
// under tests/contrib so the slot table, the bounds and the assignment order have
// one owner.
//
// The kernel body is written out one assignment per slot and output, never a
// combination: `exp(x) + 3.0f * exp2(x)` is a product-plus-add, and nvcc contracts
// it into an fma while the host compiler does not. That single line of test code
// once reported a parity failure that belonged to the harness, not to the library.
//
// Slot layout: argument `a` of point `i` is `x[a * n + i]`, result `o` of slot `s`
// is `y[(s * kMaxOutputs + o) * n + i]`. The body is told the file's arity, so the
// two-argument `atan2` line only runs when the file carries two columns: the other
// files upload one column, and reading the second one anyway would read past it.
// The order of kFloat32Slots is the order of the assignments below: a slot without
// a line in the body reads whatever the previous slot left there.

#pragma once

#include "harness.h"

#include <ulpgrad/complex.h>
#include <ulpgrad/config.h>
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

namespace ulpgrad_harness {

// One entry per shipped float32 function: the CSV stem, the arity, the output
// count, the host evaluator and the bound the header declares. The bound is read
// from the generated table, never copied here, so a stale number is impossible.
inline constexpr Slot kFloat32Slots[] = {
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
    {"complex_exp", 2, 2,
     [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::exp(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::complex_exp_re_max_ulp, ulpgrad::complex_exp_im_max_ulp}},
    {"complex_log", 2, 2,
     [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::log(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::complex_log_re_max_ulp, ulpgrad::complex_log_im_max_ulp}},
    {"complex_log2", 2, 2,
     [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::log2(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::complex_log2_re_max_ulp, ulpgrad::complex_log2_im_max_ulp}},
    {"complex_log10", 2, 2,
     [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::log10(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::complex_log10_re_max_ulp, ulpgrad::complex_log10_im_max_ulp}},
    {"complex_sqrt", 2, 2,
     [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::sqrt(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::complex_sqrt_re_max_ulp, ulpgrad::complex_sqrt_im_max_ulp}},
    {"complex_rsqrt", 2, 2,
     [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::rsqrt(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::complex_rsqrt_re_max_ulp, ulpgrad::complex_rsqrt_im_max_ulp}},
    {"complex_pow", 4, 2,
     [](const float* in, float* out) {
         const ulpgrad::complex z =
             ulpgrad::pow(ulpgrad::complex{in[0], in[1]}, ulpgrad::complex{in[2], in[3]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::complex_pow_re_max_ulp, ulpgrad::complex_pow_im_max_ulp}},
    {"complex_sin", 2, 2,
     [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::sin(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::complex_sin_re_max_ulp, ulpgrad::complex_sin_im_max_ulp}},
    {"complex_cos", 2, 2,
     [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::cos(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::complex_cos_re_max_ulp, ulpgrad::complex_cos_im_max_ulp}},
    {"complex_sincos", 2, 4,
     [](const float* in, float* out) {
         ulpgrad::complex sine{0.0f, 0.0f};
         ulpgrad::complex cosine{0.0f, 0.0f};
         ulpgrad::sincos(ulpgrad::complex{in[0], in[1]}, &sine, &cosine);
         out[0] = sine.re;
         out[1] = sine.im;
         out[2] = cosine.re;
         out[3] = cosine.im;
     },
     {ulpgrad::complex_sincos_sin_re_max_ulp, ulpgrad::complex_sincos_sin_im_max_ulp,
      ulpgrad::complex_sincos_cos_re_max_ulp, ulpgrad::complex_sincos_cos_im_max_ulp}},
    {"complex_tan", 2, 2,
     [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::tan(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::complex_tan_re_max_ulp, ulpgrad::complex_tan_im_max_ulp}},
    {"complex_asin", 2, 2,
     [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::asin(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::complex_asin_re_max_ulp, ulpgrad::complex_asin_im_max_ulp}},
    {"complex_acos", 2, 2,
     [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::acos(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::complex_acos_re_max_ulp, ulpgrad::complex_acos_im_max_ulp}},
    {"complex_atan", 2, 2,
     [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::atan(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::complex_atan_re_max_ulp, ulpgrad::complex_atan_im_max_ulp}},
    {"complex_sinh", 2, 2,
     [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::sinh(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::complex_sinh_re_max_ulp, ulpgrad::complex_sinh_im_max_ulp}},
    {"complex_cosh", 2, 2,
     [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::cosh(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::complex_cosh_re_max_ulp, ulpgrad::complex_cosh_im_max_ulp}},
    {"complex_tanh", 2, 2,
     [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::tanh(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::complex_tanh_re_max_ulp, ulpgrad::complex_tanh_im_max_ulp}},
    {"complex_asinh", 2, 2,
     [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::asinh(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::complex_asinh_re_max_ulp, ulpgrad::complex_asinh_im_max_ulp}},
    {"complex_acosh", 2, 2,
     [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::acosh(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::complex_acosh_re_max_ulp, ulpgrad::complex_acosh_im_max_ulp}},
    {"complex_atanh", 2, 2,
     [](const float* in, float* out) {
         const ulpgrad::complex z = ulpgrad::atanh(ulpgrad::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::complex_atanh_re_max_ulp, ulpgrad::complex_atanh_im_max_ulp}},
};

inline constexpr int kFloat32SlotCount =
    static_cast<int>(sizeof kFloat32Slots / sizeof kFloat32Slots[0]);

// Evaluates every slot allowed by the file's arity for point `i`. Callers guard
// `i < n` and own the kernel launch; this body is the one both backends call.
ULPGRAD_HD inline void apply_float32(const float* x, float* y, std::uint64_t* raw, int n, int i,
                                     int arity) {
    if (arity == 1) {
        y[(0 * kMaxOutputs + 0) * n + i] = ulpgrad::erf(x[i]);
        y[(1 * kMaxOutputs + 0) * n + i] = ulpgrad::erfc(x[i]);
        y[(2 * kMaxOutputs + 0) * n + i] = ulpgrad::exp(x[i]);
        y[(3 * kMaxOutputs + 0) * n + i] = ulpgrad::exp2(x[i]);
        y[(4 * kMaxOutputs + 0) * n + i] = ulpgrad::expm1(x[i]);
        y[(5 * kMaxOutputs + 0) * n + i] = ulpgrad::gelu_tanh(x[i]);
        y[(6 * kMaxOutputs + 0) * n + i] = ulpgrad::log(x[i]);
        y[(7 * kMaxOutputs + 0) * n + i] = ulpgrad::log2(x[i]);
        y[(8 * kMaxOutputs + 0) * n + i] = ulpgrad::log1p(x[i]);
        y[(9 * kMaxOutputs + 0) * n + i] = ulpgrad::rsqrt(x[i]);
        y[(10 * kMaxOutputs + 0) * n + i] = ulpgrad::sigmoid(x[i]);
        y[(11 * kMaxOutputs + 0) * n + i] = ulpgrad::silu(x[i]);
        y[(12 * kMaxOutputs + 0) * n + i] = ulpgrad::tanh(x[i]);
        y[(13 * kMaxOutputs + 0) * n + i] = ulpgrad::cos(x[i]);
        y[(14 * kMaxOutputs + 0) * n + i] = ulpgrad::sin(x[i]);
        float sine = 0.0f;
        float cosine = 0.0f;
        ulpgrad::sincos(x[i], &sine, &cosine);
        y[(15 * kMaxOutputs + 0) * n + i] = sine;
        y[(15 * kMaxOutputs + 1) * n + i] = cosine;
        y[(16 * kMaxOutputs + 0) * n + i] = ulpgrad::acos(x[i]);
        y[(17 * kMaxOutputs + 0) * n + i] = ulpgrad::asin(x[i]);
        y[(21 * kMaxOutputs + 0) * n + i] = ulpgrad::atan(x[i]);
        y[(22 * kMaxOutputs + 0) * n + i] = ulpgrad::log10(x[i]);
        y[(23 * kMaxOutputs + 0) * n + i] = ulpgrad::sqrt(x[i]);
        y[(24 * kMaxOutputs + 0) * n + i] = ulpgrad::tan(x[i]);
        y[(25 * kMaxOutputs + 0) * n + i] = ulpgrad::acosh(x[i]);
        y[(26 * kMaxOutputs + 0) * n + i] = ulpgrad::asinh(x[i]);
        y[(27 * kMaxOutputs + 0) * n + i] = ulpgrad::atanh(x[i]);
        y[(28 * kMaxOutputs + 0) * n + i] = ulpgrad::cosh(x[i]);
        y[(29 * kMaxOutputs + 0) * n + i] = ulpgrad::sinh(x[i]);
        y[(30 * kMaxOutputs + 0) * n + i] = ulpgrad::cbrt(x[i]);
        y[(34 * kMaxOutputs + 0) * n + i] = ulpgrad::abs(x[i]);
        raw[(36 * kMaxOutputs + 0) * n + i] = ulpgrad::isnan(x[i]) ? 1u : 0u;
        raw[(37 * kMaxOutputs + 0) * n + i] = ulpgrad::isinf(x[i]) ? 1u : 0u;
        raw[(38 * kMaxOutputs + 0) * n + i] = ulpgrad::isfinite(x[i]) ? 1u : 0u;
        y[(39 * kMaxOutputs + 0) * n + i] = ulpgrad::ceil(x[i]);
        y[(40 * kMaxOutputs + 0) * n + i] = ulpgrad::floor(x[i]);
        y[(41 * kMaxOutputs + 0) * n + i] = ulpgrad::trunc(x[i]);
        y[(42 * kMaxOutputs + 0) * n + i] = ulpgrad::round(x[i]);
        raw[(43 * kMaxOutputs + 0) * n + i] =
            static_cast<std::uint64_t>(static_cast<std::int64_t>(ulpgrad::lround(x[i])));
        raw[(44 * kMaxOutputs + 0) * n + i] =
            static_cast<std::uint64_t>(static_cast<std::int64_t>(ulpgrad::llround(x[i])));
    } else if (arity == 2) {
        y[(18 * kMaxOutputs + 0) * n + i] = ulpgrad::atan2(x[i], x[1 * n + i]);
        y[(19 * kMaxOutputs + 0) * n + i] = ulpgrad::hypot(x[i], x[1 * n + i]);
        y[(20 * kMaxOutputs + 0) * n + i] = ulpgrad::pow(x[i], x[1 * n + i]);
        y[(31 * kMaxOutputs + 0) * n + i] = ulpgrad::fmod(x[i], x[1 * n + i]);
        y[(32 * kMaxOutputs + 0) * n + i] = ulpgrad::remainder(x[i], x[1 * n + i]);
        y[(35 * kMaxOutputs + 0) * n + i] = ulpgrad::copysign(x[i], x[1 * n + i]);
        y[(45 * kMaxOutputs + 0) * n + i] = ulpgrad::min(x[i], x[1 * n + i]);
        y[(46 * kMaxOutputs + 0) * n + i] = ulpgrad::max(x[i], x[1 * n + i]);
        const ulpgrad::complex z{x[i], x[1 * n + i]};
        y[(47 * kMaxOutputs + 0) * n + i] = ulpgrad::abs(z);
        y[(48 * kMaxOutputs + 0) * n + i] = ulpgrad::arg(z);
        const ulpgrad::complex cj = ulpgrad::conj(z);
        y[(49 * kMaxOutputs + 0) * n + i] = cj.re;
        y[(49 * kMaxOutputs + 1) * n + i] = cj.im;
        y[(50 * kMaxOutputs + 0) * n + i] = ulpgrad::norm(z);
        const ulpgrad::complex pj = ulpgrad::proj(z);
        y[(51 * kMaxOutputs + 0) * n + i] = pj.re;
        y[(51 * kMaxOutputs + 1) * n + i] = pj.im;
        const ulpgrad::complex pw = ulpgrad::polar(x[i], x[1 * n + i]);
        y[(52 * kMaxOutputs + 0) * n + i] = pw.re;
        y[(52 * kMaxOutputs + 1) * n + i] = pw.im;
        const ulpgrad::complex ng = -z;
        y[(55 * kMaxOutputs + 0) * n + i] = ng.re;
        y[(55 * kMaxOutputs + 1) * n + i] = ng.im;
        const ulpgrad::complex ce = ulpgrad::exp(z);
        y[(60 * kMaxOutputs + 0) * n + i] = ce.re;
        y[(60 * kMaxOutputs + 1) * n + i] = ce.im;
        const ulpgrad::complex cl = ulpgrad::log(z);
        y[(61 * kMaxOutputs + 0) * n + i] = cl.re;
        y[(61 * kMaxOutputs + 1) * n + i] = cl.im;
        const ulpgrad::complex cl2 = ulpgrad::log2(z);
        y[(62 * kMaxOutputs + 0) * n + i] = cl2.re;
        y[(62 * kMaxOutputs + 1) * n + i] = cl2.im;
        const ulpgrad::complex cl10 = ulpgrad::log10(z);
        y[(63 * kMaxOutputs + 0) * n + i] = cl10.re;
        y[(63 * kMaxOutputs + 1) * n + i] = cl10.im;
        const ulpgrad::complex csq = ulpgrad::sqrt(z);
        y[(64 * kMaxOutputs + 0) * n + i] = csq.re;
        y[(64 * kMaxOutputs + 1) * n + i] = csq.im;
        const ulpgrad::complex crs = ulpgrad::rsqrt(z);
        y[(65 * kMaxOutputs + 0) * n + i] = crs.re;
        y[(65 * kMaxOutputs + 1) * n + i] = crs.im;
        const ulpgrad::complex csn = ulpgrad::sin(z);
        y[(67 * kMaxOutputs + 0) * n + i] = csn.re;
        y[(67 * kMaxOutputs + 1) * n + i] = csn.im;
        const ulpgrad::complex ccs = ulpgrad::cos(z);
        y[(68 * kMaxOutputs + 0) * n + i] = ccs.re;
        y[(68 * kMaxOutputs + 1) * n + i] = ccs.im;
        ulpgrad::complex scs{0.0f, 0.0f};
        ulpgrad::complex scc{0.0f, 0.0f};
        ulpgrad::sincos(z, &scs, &scc);
        y[(69 * kMaxOutputs + 0) * n + i] = scs.re;
        y[(69 * kMaxOutputs + 1) * n + i] = scs.im;
        y[(69 * kMaxOutputs + 2) * n + i] = scc.re;
        y[(69 * kMaxOutputs + 3) * n + i] = scc.im;
        const ulpgrad::complex ctn = ulpgrad::tan(z);
        y[(70 * kMaxOutputs + 0) * n + i] = ctn.re;
        y[(70 * kMaxOutputs + 1) * n + i] = ctn.im;
        const ulpgrad::complex cas = ulpgrad::asin(z);
        y[(71 * kMaxOutputs + 0) * n + i] = cas.re;
        y[(71 * kMaxOutputs + 1) * n + i] = cas.im;
        const ulpgrad::complex cac = ulpgrad::acos(z);
        y[(72 * kMaxOutputs + 0) * n + i] = cac.re;
        y[(72 * kMaxOutputs + 1) * n + i] = cac.im;
        const ulpgrad::complex cat = ulpgrad::atan(z);
        y[(73 * kMaxOutputs + 0) * n + i] = cat.re;
        y[(73 * kMaxOutputs + 1) * n + i] = cat.im;
        const ulpgrad::complex csh = ulpgrad::sinh(z);
        y[(74 * kMaxOutputs + 0) * n + i] = csh.re;
        y[(74 * kMaxOutputs + 1) * n + i] = csh.im;
        const ulpgrad::complex cch = ulpgrad::cosh(z);
        y[(75 * kMaxOutputs + 0) * n + i] = cch.re;
        y[(75 * kMaxOutputs + 1) * n + i] = cch.im;
        const ulpgrad::complex cth = ulpgrad::tanh(z);
        y[(76 * kMaxOutputs + 0) * n + i] = cth.re;
        y[(76 * kMaxOutputs + 1) * n + i] = cth.im;
        const ulpgrad::complex cash = ulpgrad::asinh(z);
        y[(77 * kMaxOutputs + 0) * n + i] = cash.re;
        y[(77 * kMaxOutputs + 1) * n + i] = cash.im;
        const ulpgrad::complex cach = ulpgrad::acosh(z);
        y[(78 * kMaxOutputs + 0) * n + i] = cach.re;
        y[(78 * kMaxOutputs + 1) * n + i] = cach.im;
        const ulpgrad::complex cath = ulpgrad::atanh(z);
        y[(79 * kMaxOutputs + 0) * n + i] = cath.re;
        y[(79 * kMaxOutputs + 1) * n + i] = cath.im;
    } else if (arity == 3) {
        y[(33 * kMaxOutputs + 0) * n + i] =
            ulpgrad::fma(x[i], x[1 * n + i], x[2 * n + i]);
    } else {
        const ulpgrad::complex a{x[i], x[1 * n + i]};
        const ulpgrad::complex b{x[2 * n + i], x[3 * n + i]};
        const ulpgrad::complex sum = a + b;
        y[(53 * kMaxOutputs + 0) * n + i] = sum.re;
        y[(53 * kMaxOutputs + 1) * n + i] = sum.im;
        const ulpgrad::complex diff = a - b;
        y[(54 * kMaxOutputs + 0) * n + i] = diff.re;
        y[(54 * kMaxOutputs + 1) * n + i] = diff.im;
        const ulpgrad::complex prod = a * b;
        y[(56 * kMaxOutputs + 0) * n + i] = prod.re;
        y[(56 * kMaxOutputs + 1) * n + i] = prod.im;
        const ulpgrad::complex quot = a / b;
        y[(57 * kMaxOutputs + 0) * n + i] = quot.re;
        y[(57 * kMaxOutputs + 1) * n + i] = quot.im;
        raw[(58 * kMaxOutputs + 0) * n + i] = (a == b) ? 1u : 0u;
        raw[(59 * kMaxOutputs + 0) * n + i] = (a != b) ? 1u : 0u;
        const ulpgrad::complex cpow = ulpgrad::pow(a, b);
        y[(66 * kMaxOutputs + 0) * n + i] = cpow.re;
        y[(66 * kMaxOutputs + 1) * n + i] = cpow.im;
    }
}

}  // namespace ulpgrad_harness
