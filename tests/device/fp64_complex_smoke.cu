// The fp64 complex analytic functions on the device: parity against the host,
// bit for bit, and the declared bound against the committed golden reference.
//
// A separate translation unit on purpose: the fifty-two scalar/C1 binary64 slots
// live in fp64_smoke.cu and its harness stays typed the same way. The driver is
// tests/device/harness64.h with kMaxOutputs = 4; complex_sincos writes four
// outputs. Exit codes: 0 pass, 1 failure, 77 skipped because there is no device.
//
// Build and run: tests\device\run.bat (Windows) or bash tests/device/run.sh.
//
//   nvcc -arch=sm_75 -std=c++17 -O2 -I include -I tools -o fp64_complex_smoke fp64_complex_smoke.cu
//   ./fp64_complex_smoke ../../data/reference64

#include "harness64.h"

#include <ulpgrad/fp64/complex.h>
#include <ulpgrad/fp64/tables64.h>

#include <cstdint>
#include <cstdio>

namespace {

constexpr int kSlotOutputs = ulpgrad_harness64::kMaxOutputs;
using ulpgrad::fp64::complex;
using ulpgrad_reference::OutputType;

// Slot order matches tools/measure_bounds_fp64.cpp and the register block below.
constexpr ulpgrad_harness64::Slot kSlots[] = {
    {"complex_exp", 2, 2,
     [](const double* in, double* out) {
         const complex z = ulpgrad::fp64::exp(complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::fp64::complex_exp_re_max_ulp, ulpgrad::fp64::complex_exp_im_max_ulp}},
    {"complex_log", 2, 2,
     [](const double* in, double* out) {
         const complex z = ulpgrad::fp64::log(complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::fp64::complex_log_re_max_ulp, ulpgrad::fp64::complex_log_im_max_ulp}},
    {"complex_log2", 2, 2,
     [](const double* in, double* out) {
         const complex z = ulpgrad::fp64::log2(complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::fp64::complex_log2_re_max_ulp, ulpgrad::fp64::complex_log2_im_max_ulp}},
    {"complex_log10", 2, 2,
     [](const double* in, double* out) {
         const complex z = ulpgrad::fp64::log10(complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::fp64::complex_log10_re_max_ulp, ulpgrad::fp64::complex_log10_im_max_ulp}},
    {"complex_sqrt", 2, 2,
     [](const double* in, double* out) {
         const complex z = ulpgrad::fp64::sqrt(complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::fp64::complex_sqrt_re_max_ulp, ulpgrad::fp64::complex_sqrt_im_max_ulp}},
    {"complex_rsqrt", 2, 2,
     [](const double* in, double* out) {
         const complex z = ulpgrad::fp64::rsqrt(complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::fp64::complex_rsqrt_re_max_ulp, ulpgrad::fp64::complex_rsqrt_im_max_ulp}},
    {"complex_pow", 4, 2,
     [](const double* in, double* out) {
         const complex z =
             ulpgrad::fp64::pow(complex{in[0], in[1]}, complex{in[2], in[3]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::fp64::complex_pow_re_max_ulp, ulpgrad::fp64::complex_pow_im_max_ulp}},
    {"complex_sin", 2, 2,
     [](const double* in, double* out) {
         const complex z = ulpgrad::fp64::sin(complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::fp64::complex_sin_re_max_ulp, ulpgrad::fp64::complex_sin_im_max_ulp}},
    {"complex_cos", 2, 2,
     [](const double* in, double* out) {
         const complex z = ulpgrad::fp64::cos(complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::fp64::complex_cos_re_max_ulp, ulpgrad::fp64::complex_cos_im_max_ulp}},
    {"complex_sincos", 2, 4,
     [](const double* in, double* out) {
         complex s{0.0, 0.0};
         complex c{0.0, 0.0};
         ulpgrad::fp64::sincos(complex{in[0], in[1]}, &s, &c);
         out[0] = s.re;
         out[1] = s.im;
         out[2] = c.re;
         out[3] = c.im;
     },
     {ulpgrad::fp64::complex_sincos_sin_re_max_ulp,
      ulpgrad::fp64::complex_sincos_sin_im_max_ulp,
      ulpgrad::fp64::complex_sincos_cos_re_max_ulp,
      ulpgrad::fp64::complex_sincos_cos_im_max_ulp},
     nullptr,
     {OutputType::kBinary64, OutputType::kBinary64, OutputType::kBinary64,
      OutputType::kBinary64}},
    {"complex_tan", 2, 2,
     [](const double* in, double* out) {
         const complex z = ulpgrad::fp64::tan(complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::fp64::complex_tan_re_max_ulp, ulpgrad::fp64::complex_tan_im_max_ulp}},
    {"complex_asin", 2, 2,
     [](const double* in, double* out) {
         const complex z = ulpgrad::fp64::asin(complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::fp64::complex_asin_re_max_ulp, ulpgrad::fp64::complex_asin_im_max_ulp}},
    {"complex_acos", 2, 2,
     [](const double* in, double* out) {
         const complex z = ulpgrad::fp64::acos(complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::fp64::complex_acos_re_max_ulp, ulpgrad::fp64::complex_acos_im_max_ulp}},
    {"complex_atan", 2, 2,
     [](const double* in, double* out) {
         const complex z = ulpgrad::fp64::atan(complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::fp64::complex_atan_re_max_ulp, ulpgrad::fp64::complex_atan_im_max_ulp}},
    {"complex_sinh", 2, 2,
     [](const double* in, double* out) {
         const complex z = ulpgrad::fp64::sinh(complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::fp64::complex_sinh_re_max_ulp, ulpgrad::fp64::complex_sinh_im_max_ulp}},
    {"complex_cosh", 2, 2,
     [](const double* in, double* out) {
         const complex z = ulpgrad::fp64::cosh(complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::fp64::complex_cosh_re_max_ulp, ulpgrad::fp64::complex_cosh_im_max_ulp}},
    {"complex_tanh", 2, 2,
     [](const double* in, double* out) {
         const complex z = ulpgrad::fp64::tanh(complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::fp64::complex_tanh_re_max_ulp, ulpgrad::fp64::complex_tanh_im_max_ulp}},
    {"complex_asinh", 2, 2,
     [](const double* in, double* out) {
         const complex z = ulpgrad::fp64::asinh(complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::fp64::complex_asinh_re_max_ulp, ulpgrad::fp64::complex_asinh_im_max_ulp}},
    {"complex_acosh", 2, 2,
     [](const double* in, double* out) {
         const complex z = ulpgrad::fp64::acosh(complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::fp64::complex_acosh_re_max_ulp, ulpgrad::fp64::complex_acosh_im_max_ulp}},
    {"complex_atanh", 2, 2,
     [](const double* in, double* out) {
         const complex z = ulpgrad::fp64::atanh(complex{in[0], in[1]});
         out[0] = z.re;
         out[1] = z.im;
     },
     {ulpgrad::fp64::complex_atanh_re_max_ulp, ulpgrad::fp64::complex_atanh_im_max_ulp}},
};

constexpr int kSlotCount = static_cast<int>(sizeof kSlots / sizeof kSlots[0]);

__global__ void apply(const double* x, double* y, std::uint64_t* raw, int n, int arity) {
    (void)raw;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (arity == 2) {
            const complex z{x[i], x[1 * n + i]};
            complex r = ulpgrad::fp64::exp(z);
            y[(0 * kSlotOutputs + 0) * n + i] = r.re;
            y[(0 * kSlotOutputs + 1) * n + i] = r.im;
            r = ulpgrad::fp64::log(z);
            y[(1 * kSlotOutputs + 0) * n + i] = r.re;
            y[(1 * kSlotOutputs + 1) * n + i] = r.im;
            r = ulpgrad::fp64::log2(z);
            y[(2 * kSlotOutputs + 0) * n + i] = r.re;
            y[(2 * kSlotOutputs + 1) * n + i] = r.im;
            r = ulpgrad::fp64::log10(z);
            y[(3 * kSlotOutputs + 0) * n + i] = r.re;
            y[(3 * kSlotOutputs + 1) * n + i] = r.im;
            r = ulpgrad::fp64::sqrt(z);
            y[(4 * kSlotOutputs + 0) * n + i] = r.re;
            y[(4 * kSlotOutputs + 1) * n + i] = r.im;
            r = ulpgrad::fp64::rsqrt(z);
            y[(5 * kSlotOutputs + 0) * n + i] = r.re;
            y[(5 * kSlotOutputs + 1) * n + i] = r.im;
            r = ulpgrad::fp64::sin(z);
            y[(7 * kSlotOutputs + 0) * n + i] = r.re;
            y[(7 * kSlotOutputs + 1) * n + i] = r.im;
            r = ulpgrad::fp64::cos(z);
            y[(8 * kSlotOutputs + 0) * n + i] = r.re;
            y[(8 * kSlotOutputs + 1) * n + i] = r.im;
            complex s{0.0, 0.0};
            complex c{0.0, 0.0};
            ulpgrad::fp64::sincos(z, &s, &c);
            y[(9 * kSlotOutputs + 0) * n + i] = s.re;
            y[(9 * kSlotOutputs + 1) * n + i] = s.im;
            y[(9 * kSlotOutputs + 2) * n + i] = c.re;
            y[(9 * kSlotOutputs + 3) * n + i] = c.im;
            r = ulpgrad::fp64::tan(z);
            y[(10 * kSlotOutputs + 0) * n + i] = r.re;
            y[(10 * kSlotOutputs + 1) * n + i] = r.im;
            r = ulpgrad::fp64::asin(z);
            y[(11 * kSlotOutputs + 0) * n + i] = r.re;
            y[(11 * kSlotOutputs + 1) * n + i] = r.im;
            r = ulpgrad::fp64::acos(z);
            y[(12 * kSlotOutputs + 0) * n + i] = r.re;
            y[(12 * kSlotOutputs + 1) * n + i] = r.im;
            r = ulpgrad::fp64::atan(z);
            y[(13 * kSlotOutputs + 0) * n + i] = r.re;
            y[(13 * kSlotOutputs + 1) * n + i] = r.im;
            r = ulpgrad::fp64::sinh(z);
            y[(14 * kSlotOutputs + 0) * n + i] = r.re;
            y[(14 * kSlotOutputs + 1) * n + i] = r.im;
            r = ulpgrad::fp64::cosh(z);
            y[(15 * kSlotOutputs + 0) * n + i] = r.re;
            y[(15 * kSlotOutputs + 1) * n + i] = r.im;
            r = ulpgrad::fp64::tanh(z);
            y[(16 * kSlotOutputs + 0) * n + i] = r.re;
            y[(16 * kSlotOutputs + 1) * n + i] = r.im;
            r = ulpgrad::fp64::asinh(z);
            y[(17 * kSlotOutputs + 0) * n + i] = r.re;
            y[(17 * kSlotOutputs + 1) * n + i] = r.im;
            r = ulpgrad::fp64::acosh(z);
            y[(18 * kSlotOutputs + 0) * n + i] = r.re;
            y[(18 * kSlotOutputs + 1) * n + i] = r.im;
            r = ulpgrad::fp64::atanh(z);
            y[(19 * kSlotOutputs + 0) * n + i] = r.re;
            y[(19 * kSlotOutputs + 1) * n + i] = r.im;
        } else {
            const complex z{x[i], x[1 * n + i]};
            const complex w{x[2 * n + i], x[3 * n + i]};
            const complex r = ulpgrad::fp64::pow(z, w);
            y[(6 * kSlotOutputs + 0) * n + i] = r.re;
            y[(6 * kSlotOutputs + 1) * n + i] = r.im;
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
