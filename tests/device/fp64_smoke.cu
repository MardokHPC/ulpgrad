// The fp64 line on the device: parity against the host, bit for bit, and the
// declared bound against the committed golden reference.
//
// A separate translation unit on purpose. The float32 smoke file compiles
// forty-seven functions for `sm_75`; adding fifty-two binary64 ones there would put
// the slowest device code in the way of the one every run pays for, and the fp64
// line is opt-in anyway. The driver is tests/device/harness64.h, the binary64
// counterpart of tests/device/harness.h: same arity rules, same typed-output
// columns, same report. This file is what belongs to these functions: the slot
// table and the kernel.
//
// The kernel is written out one assignment per slot and output, never a
// combination, for the same reason the float32 one is: nvcc contracts a free
// product into an adjacent add while the host compiler does not.
//
// Exit codes: 0 pass, 1 failure, 77 skipped because there is no device.
//
// Build and run: tests\device\run.bat (Windows) or bash tests/device/run.sh.
//
//   nvcc -arch=sm_75 -std=c++17 -O2 -I include -I tools -o fp64_smoke fp64_smoke.cu
//   ./fp64_smoke ../../data/reference64

#include "harness64.h"

#include <ulpgrad/fp64/complex.h>
#include <ulpgrad/fp64/erf.h>
#include <ulpgrad/fp64/exp.h>
#include <ulpgrad/fp64/fma.h>
#include <ulpgrad/fp64/hyperbolic.h>
#include <ulpgrad/fp64/inverse_hyperbolic.h>
#include <ulpgrad/fp64/inverse_trig.h>
#include <ulpgrad/fp64/log.h>
#include <ulpgrad/fp64/minmax.h>
#include <ulpgrad/fp64/pow.h>
#include <ulpgrad/fp64/predicates.h>
#include <ulpgrad/fp64/remainder.h>
#include <ulpgrad/fp64/roots.h>
#include <ulpgrad/fp64/rounding.h>
#include <ulpgrad/fp64/rsqrt.h>
#include <ulpgrad/fp64/sign.h>
#include <ulpgrad/fp64/tables64.h>
#include <ulpgrad/fp64/trig.h>

#include <cstdint>
#include <cstdio>

namespace {

constexpr int kSlotOutputs = ulpgrad_harness64::kMaxOutputs;
using ulpgrad_reference::OutputType;

// One entry per shipped fp64 function: the CSV stem, the arity, the output count,
// the host evaluator and the bound the generated table declares. The bound is read
// from tables64.h, never copied here. The order of this table is the order of the
// kernel's assignments below: a slot without a line in the kernel reads whatever
// the previous slot left there.
constexpr ulpgrad_harness64::Slot kSlots[] = {
    {"exp", 1, 1, [](const double* in, double* out) { out[0] = ulpgrad::fp64::exp(in[0]); },
     {ulpgrad::fp64::exp_max_ulp, 0}},
    {"log", 1, 1, [](const double* in, double* out) { out[0] = ulpgrad::fp64::log(in[0]); },
     {ulpgrad::fp64::log_max_ulp, 0}},
    {"abs", 1, 1, [](const double* in, double* out) { out[0] = ulpgrad::fp64::abs(in[0]); },
     {ulpgrad::fp64::abs_max_ulp, 0}},
    {"copysign", 2, 1,
     [](const double* in, double* out) {
         out[0] = ulpgrad::fp64::copysign(in[0], in[1]);
     },
     {ulpgrad::fp64::copysign_max_ulp, 0}},
    {"isnan", 1, 1, nullptr, {ulpgrad::fp64::isnan_max_mismatches, 0},
     [](const double* in, std::uint64_t* out) { out[0] = ulpgrad::fp64::isnan(in[0]) ? 1u : 0u; },
     {OutputType::kBool, OutputType::kBool}},
    {"isinf", 1, 1, nullptr, {ulpgrad::fp64::isinf_max_mismatches, 0},
     [](const double* in, std::uint64_t* out) { out[0] = ulpgrad::fp64::isinf(in[0]) ? 1u : 0u; },
     {OutputType::kBool, OutputType::kBool}},
    {"isfinite", 1, 1, nullptr, {ulpgrad::fp64::isfinite_max_mismatches, 0},
     [](const double* in, std::uint64_t* out) {
         out[0] = ulpgrad::fp64::isfinite(in[0]) ? 1u : 0u;
     },
     {OutputType::kBool, OutputType::kBool}},
    {"ceil", 1, 1, [](const double* in, double* out) { out[0] = ulpgrad::fp64::ceil(in[0]); },
     {ulpgrad::fp64::ceil_max_ulp, 0}},
    {"floor", 1, 1, [](const double* in, double* out) { out[0] = ulpgrad::fp64::floor(in[0]); },
     {ulpgrad::fp64::floor_max_ulp, 0}},
    {"trunc", 1, 1, [](const double* in, double* out) { out[0] = ulpgrad::fp64::trunc(in[0]); },
     {ulpgrad::fp64::trunc_max_ulp, 0}},
    {"round", 1, 1, [](const double* in, double* out) { out[0] = ulpgrad::fp64::round(in[0]); },
     {ulpgrad::fp64::round_max_ulp, 0}},
    {"lround", 1, 1, nullptr, {ulpgrad::fp64::lround_max_mismatches, 0},
     [](const double* in, std::uint64_t* out) {
         out[0] = static_cast<std::uint64_t>(
             static_cast<std::int64_t>(ulpgrad::fp64::lround(in[0])));
     },
     {OutputType::kInt64, OutputType::kInt64}},
    {"llround", 1, 1, nullptr, {ulpgrad::fp64::llround_max_mismatches, 0},
     [](const double* in, std::uint64_t* out) {
         out[0] = static_cast<std::uint64_t>(
             static_cast<std::int64_t>(ulpgrad::fp64::llround(in[0])));
     },
     {OutputType::kInt64, OutputType::kInt64}},
    {"min", 2, 1,
     [](const double* in, double* out) { out[0] = ulpgrad::fp64::min(in[0], in[1]); },
     {ulpgrad::fp64::min_max_ulp, 0}},
    {"max", 2, 1,
     [](const double* in, double* out) { out[0] = ulpgrad::fp64::max(in[0], in[1]); },
     {ulpgrad::fp64::max_max_ulp, 0}},
    {"fma", 3, 1,
     [](const double* in, double* out) {
         out[0] = ulpgrad::fp64::fma(in[0], in[1], in[2]);
     },
     {ulpgrad::fp64::fma_max_ulp, 0}},
    {"fmod", 2, 1,
     [](const double* in, double* out) { out[0] = ulpgrad::fp64::fmod(in[0], in[1]); },
     {ulpgrad::fp64::fmod_max_ulp, 0}},
    {"remainder", 2, 1,
     [](const double* in, double* out) {
         out[0] = ulpgrad::fp64::remainder(in[0], in[1]);
     },
     {ulpgrad::fp64::remainder_max_ulp, 0}},
    {"sqrt", 1, 1, [](const double* in, double* out) { out[0] = ulpgrad::fp64::sqrt(in[0]); },
     {ulpgrad::fp64::sqrt_max_ulp, 0}},
    {"rsqrt", 1, 1, [](const double* in, double* out) { out[0] = ulpgrad::fp64::rsqrt(in[0]); },
     {ulpgrad::fp64::rsqrt_max_ulp, 0}},
    {"cbrt", 1, 1, [](const double* in, double* out) { out[0] = ulpgrad::fp64::cbrt(in[0]); },
     {ulpgrad::fp64::cbrt_max_ulp, 0}},
    {"log2", 1, 1, [](const double* in, double* out) { out[0] = ulpgrad::fp64::log2(in[0]); },
     {ulpgrad::fp64::log2_max_ulp, 0}},
    {"log10", 1, 1, [](const double* in, double* out) { out[0] = ulpgrad::fp64::log10(in[0]); },
     {ulpgrad::fp64::log10_max_ulp, 0}},
    {"sin", 1, 1, [](const double* in, double* out) { out[0] = ulpgrad::fp64::sin(in[0]); },
     {ulpgrad::fp64::sin_max_ulp, 0}},
    {"cos", 1, 1, [](const double* in, double* out) { out[0] = ulpgrad::fp64::cos(in[0]); },
     {ulpgrad::fp64::cos_max_ulp, 0}},
    {"sincos", 1, 2,
     [](const double* in, double* out) { ulpgrad::fp64::sincos(in[0], &out[0], &out[1]); },
     {ulpgrad::fp64::sincos_out0_max_ulp, ulpgrad::fp64::sincos_out1_max_ulp}},
    {"tan", 1, 1, [](const double* in, double* out) { out[0] = ulpgrad::fp64::tan(in[0]); },
     {ulpgrad::fp64::tan_max_ulp, 0}},
    {"atan", 1, 1, [](const double* in, double* out) { out[0] = ulpgrad::fp64::atan(in[0]); },
     {ulpgrad::fp64::atan_max_ulp, 0}},
    {"atan2", 2, 1,
     [](const double* in, double* out) { out[0] = ulpgrad::fp64::atan2(in[0], in[1]); },
     {ulpgrad::fp64::atan2_max_ulp, 0}},
    {"asin", 1, 1, [](const double* in, double* out) { out[0] = ulpgrad::fp64::asin(in[0]); },
     {ulpgrad::fp64::asin_max_ulp, 0}},
    {"acos", 1, 1, [](const double* in, double* out) { out[0] = ulpgrad::fp64::acos(in[0]); },
     {ulpgrad::fp64::acos_max_ulp, 0}},
    {"sinh", 1, 1, [](const double* in, double* out) { out[0] = ulpgrad::fp64::sinh(in[0]); },
     {ulpgrad::fp64::sinh_max_ulp, 0}},
    {"cosh", 1, 1, [](const double* in, double* out) { out[0] = ulpgrad::fp64::cosh(in[0]); },
     {ulpgrad::fp64::cosh_max_ulp, 0}},
    {"tanh", 1, 1, [](const double* in, double* out) { out[0] = ulpgrad::fp64::tanh(in[0]); },
     {ulpgrad::fp64::tanh_max_ulp, 0}},
    {"asinh", 1, 1, [](const double* in, double* out) { out[0] = ulpgrad::fp64::asinh(in[0]); },
     {ulpgrad::fp64::asinh_max_ulp, 0}},
    {"acosh", 1, 1, [](const double* in, double* out) { out[0] = ulpgrad::fp64::acosh(in[0]); },
     {ulpgrad::fp64::acosh_max_ulp, 0}},
    {"atanh", 1, 1, [](const double* in, double* out) { out[0] = ulpgrad::fp64::atanh(in[0]); },
     {ulpgrad::fp64::atanh_max_ulp, 0}},
    {"erf", 1, 1, [](const double* in, double* out) { out[0] = ulpgrad::fp64::erf(in[0]); },
     {ulpgrad::fp64::erf_max_ulp, 0}},
    {"pow", 2, 1,
     [](const double* in, double* out) { out[0] = ulpgrad::fp64::pow(in[0], in[1]); },
     {ulpgrad::fp64::pow_max_ulp, 0}},
    {"complex_abs", 2, 1,
     [](const double* in, double* out) {
         out[0] = ulpgrad::fp64::abs(ulpgrad::fp64::complex{in[0], in[1]});
     },
     {ulpgrad::fp64::complex_abs_max_ulp, 0}},
    {"complex_arg", 2, 1,
     [](const double* in, double* out) {
         out[0] = ulpgrad::fp64::arg(ulpgrad::fp64::complex{in[0], in[1]});
     },
     {ulpgrad::fp64::complex_arg_max_ulp, 0}},
    {"complex_conj", 2, 2,
     [](const double* in, double* out) {
         const ulpgrad::fp64::complex z =
             ulpgrad::fp64::conj(ulpgrad::fp64::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::fp64::complex_conj_re_max_ulp, ulpgrad::fp64::complex_conj_im_max_ulp}},
    {"complex_norm", 2, 1,
     [](const double* in, double* out) {
         out[0] = ulpgrad::fp64::norm(ulpgrad::fp64::complex{in[0], in[1]});
     },
     {ulpgrad::fp64::complex_norm_max_ulp, 0}},
    {"complex_proj", 2, 2,
     [](const double* in, double* out) {
         const ulpgrad::fp64::complex z =
             ulpgrad::fp64::proj(ulpgrad::fp64::complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::fp64::complex_proj_re_max_ulp, ulpgrad::fp64::complex_proj_im_max_ulp}},
    {"complex_polar", 2, 2,
     [](const double* in, double* out) {
         const ulpgrad::fp64::complex z = ulpgrad::fp64::polar(in[0], in[1]);
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::fp64::complex_polar_re_max_ulp, ulpgrad::fp64::complex_polar_im_max_ulp}},
    {"complex_add", 4, 2,
     [](const double* in, double* out) {
         const ulpgrad::fp64::complex z =
             ulpgrad::fp64::complex{in[0], in[1]} + ulpgrad::fp64::complex{in[2], in[3]};
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::fp64::complex_add_re_max_ulp, ulpgrad::fp64::complex_add_im_max_ulp}},
    {"complex_sub", 4, 2,
     [](const double* in, double* out) {
         const ulpgrad::fp64::complex z =
             ulpgrad::fp64::complex{in[0], in[1]} - ulpgrad::fp64::complex{in[2], in[3]};
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::fp64::complex_sub_re_max_ulp, ulpgrad::fp64::complex_sub_im_max_ulp}},
    {"complex_neg", 2, 2,
     [](const double* in, double* out) {
         const ulpgrad::fp64::complex z = -ulpgrad::fp64::complex{in[0], in[1]};
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::fp64::complex_neg_re_max_ulp, ulpgrad::fp64::complex_neg_im_max_ulp}},
    {"complex_mul", 4, 2,
     [](const double* in, double* out) {
         const ulpgrad::fp64::complex z =
             ulpgrad::fp64::complex{in[0], in[1]} * ulpgrad::fp64::complex{in[2], in[3]};
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::fp64::complex_mul_re_max_ulp, ulpgrad::fp64::complex_mul_im_max_ulp}},
    {"complex_div", 4, 2,
     [](const double* in, double* out) {
         const ulpgrad::fp64::complex z =
             ulpgrad::fp64::complex{in[0], in[1]} / ulpgrad::fp64::complex{in[2], in[3]};
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::fp64::complex_div_re_max_ulp, ulpgrad::fp64::complex_div_im_max_ulp}},
    {"complex_eq", 4, 1, nullptr, {ulpgrad::fp64::complex_eq_max_mismatches, 0},
     [](const double* in, std::uint64_t* out) {
         out[0] = (ulpgrad::fp64::complex{in[0], in[1]} ==
                   ulpgrad::fp64::complex{in[2], in[3]}) ? 1u : 0u;
     },
     {OutputType::kBool, OutputType::kBool}},
    {"complex_ne", 4, 1, nullptr, {ulpgrad::fp64::complex_ne_max_mismatches, 0},
     [](const double* in, std::uint64_t* out) {
         out[0] = (ulpgrad::fp64::complex{in[0], in[1]} !=
                   ulpgrad::fp64::complex{in[2], in[3]}) ? 1u : 0u;
     },
     {OutputType::kBool, OutputType::kBool}},
};

constexpr int kSlotCount = static_cast<int>(sizeof kSlots / sizeof kSlots[0]);

// `arity` is the number of input columns the file being run carries: a slot that
// needs two arguments cannot be evaluated on a one-argument file, and reading the
// second column anyway would read past the upload.
__global__ void apply(const double* x, double* y, std::uint64_t* raw, int n, int arity) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (arity == 1) {
            y[(0 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::exp(x[i]);
            y[(1 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::log(x[i]);
            y[(2 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::abs(x[i]);
            raw[(4 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::isnan(x[i]) ? 1u : 0u;
            raw[(5 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::isinf(x[i]) ? 1u : 0u;
            raw[(6 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::isfinite(x[i]) ? 1u : 0u;
            y[(7 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::ceil(x[i]);
            y[(8 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::floor(x[i]);
            y[(9 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::trunc(x[i]);
            y[(10 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::round(x[i]);
            raw[(11 * kSlotOutputs + 0) * n + i] = static_cast<std::uint64_t>(
                static_cast<std::int64_t>(ulpgrad::fp64::lround(x[i])));
            raw[(12 * kSlotOutputs + 0) * n + i] = static_cast<std::uint64_t>(
                static_cast<std::int64_t>(ulpgrad::fp64::llround(x[i])));
            y[(18 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::sqrt(x[i]);
            y[(19 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::rsqrt(x[i]);
            y[(20 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::cbrt(x[i]);
            y[(21 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::log2(x[i]);
            y[(22 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::log10(x[i]);
            y[(23 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::sin(x[i]);
            y[(24 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::cos(x[i]);
            double sine = 0.0;
            double cosine = 0.0;
            ulpgrad::fp64::sincos(x[i], &sine, &cosine);
            y[(25 * kSlotOutputs + 0) * n + i] = sine;
            y[(25 * kSlotOutputs + 1) * n + i] = cosine;
            y[(26 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::tan(x[i]);
            y[(27 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::atan(x[i]);
            y[(29 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::asin(x[i]);
            y[(30 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::acos(x[i]);
            y[(31 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::sinh(x[i]);
            y[(32 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::cosh(x[i]);
            y[(33 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::tanh(x[i]);
            y[(34 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::asinh(x[i]);
            y[(35 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::acosh(x[i]);
            y[(36 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::atanh(x[i]);
            y[(37 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::erf(x[i]);
        } else if (arity == 2) {
            y[(3 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::copysign(x[i], x[1 * n + i]);
            y[(13 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::min(x[i], x[1 * n + i]);
            y[(14 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::max(x[i], x[1 * n + i]);
            y[(16 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::fmod(x[i], x[1 * n + i]);
            y[(17 * kSlotOutputs + 0) * n + i] =
                ulpgrad::fp64::remainder(x[i], x[1 * n + i]);
            y[(28 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::atan2(x[i], x[1 * n + i]);
            y[(38 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::pow(x[i], x[1 * n + i]);
            const ulpgrad::fp64::complex unary{x[i], x[1 * n + i]};
            y[(39 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::abs(unary);
            y[(40 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::arg(unary);
            ulpgrad::fp64::complex c = ulpgrad::fp64::conj(unary);
            y[(41 * kSlotOutputs + 0) * n + i] = c.re;
            y[(41 * kSlotOutputs + 1) * n + i] = c.im;
            y[(42 * kSlotOutputs + 0) * n + i] = ulpgrad::fp64::norm(unary);
            c = ulpgrad::fp64::proj(unary);
            y[(43 * kSlotOutputs + 0) * n + i] = c.re;
            y[(43 * kSlotOutputs + 1) * n + i] = c.im;
            c = ulpgrad::fp64::polar(x[i], x[1 * n + i]);
            y[(44 * kSlotOutputs + 0) * n + i] = c.re;
            y[(44 * kSlotOutputs + 1) * n + i] = c.im;
            c = -unary;
            y[(47 * kSlotOutputs + 0) * n + i] = c.re;
            y[(47 * kSlotOutputs + 1) * n + i] = c.im;
        } else if (arity == 3) {
            y[(15 * kSlotOutputs + 0) * n + i] =
                ulpgrad::fp64::fma(x[i], x[1 * n + i], x[2 * n + i]);
        } else {
            const ulpgrad::fp64::complex a{x[i], x[1 * n + i]};
            const ulpgrad::fp64::complex b{x[2 * n + i], x[3 * n + i]};
            ulpgrad::fp64::complex c = a + b;
            y[(45 * kSlotOutputs + 0) * n + i] = c.re;
            y[(45 * kSlotOutputs + 1) * n + i] = c.im;
            c = a - b;
            y[(46 * kSlotOutputs + 0) * n + i] = c.re;
            y[(46 * kSlotOutputs + 1) * n + i] = c.im;
            c = a * b;
            y[(48 * kSlotOutputs + 0) * n + i] = c.re;
            y[(48 * kSlotOutputs + 1) * n + i] = c.im;
            c = a / b;
            y[(49 * kSlotOutputs + 0) * n + i] = c.re;
            y[(49 * kSlotOutputs + 1) * n + i] = c.im;
            raw[(50 * kSlotOutputs + 0) * n + i] = (a == b) ? 1u : 0u;
            raw[(51 * kSlotOutputs + 0) * n + i] = (a != b) ? 1u : 0u;
        }
    }
}

void launch(const double* x, double* y, std::uint64_t* raw, int n, int arity) {
    apply<<<(n + 255) / 256, 256>>>(x, y, raw, n, arity);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr,
                     "usage: %s <reference-dir>\n"
                     "  <reference-dir> is the directory holding the fp64 golden CSVs,\n"
                     "  for example data/reference64 or ..\\..\\data\\reference64\n",
                     argv[0]);
        return 1;
    }
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::printf("[ SKIPPED ] no CUDA device available\n");
        return 77;
    }
    return ulpgrad_harness64::check(argv[1], kSlots, kSlotCount, launch);
}
