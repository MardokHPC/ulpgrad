// Included by ftz_off.cu and ftz_on.cu, each compiled with its own -ftz flag.
// The anonymous namespace gives every symbol internal linkage, so the two
// translation units link into one binary and the same table runs twice.
//
// FTZ_RUN names the host launcher that main calls; the caller defines it.
#pragma once

#include <ulpgrad/erf.h>
#include <ulpgrad/exp.h>
#include <ulpgrad/gelu.h>
#include <ulpgrad/log.h>
#include <ulpgrad/rsqrt.h>
#include <ulpgrad/sigmoid.h>
#include <ulpgrad/silu.h>
#include <ulpgrad/tanh.h>

#include <cstdint>

namespace {

using Evaluate = float (*)(float);

struct Function {
    const char* name;
    Evaluate evaluate;
};

// The same order as tests/device/exp_smoke.cu: the slot is the position.
constexpr Function kFunctions[] = {
    {"erf", [](float x) { return ulpgrad::erf(x); }},
    {"erfc", [](float x) { return ulpgrad::erfc(x); }},
    {"exp", [](float x) { return ulpgrad::exp(x); }},
    {"exp2", [](float x) { return ulpgrad::exp2(x); }},
    {"expm1", [](float x) { return ulpgrad::expm1(x); }},
    {"gelu_tanh", [](float x) { return ulpgrad::gelu_tanh(x); }},
    {"log", [](float x) { return ulpgrad::log(x); }},
    {"log1p", [](float x) { return ulpgrad::log1p(x); }},
    {"log2", [](float x) { return ulpgrad::log2(x); }},
    {"rsqrt", [](float x) { return ulpgrad::rsqrt(x); }},
    {"sigmoid", [](float x) { return ulpgrad::sigmoid(x); }},
    {"silu", [](float x) { return ulpgrad::silu(x); }},
    {"tanh", [](float x) { return ulpgrad::tanh(x); }},
};

constexpr int kFunctionCount = static_cast<int>(sizeof kFunctions / sizeof kFunctions[0]);

__global__ void apply(const float* x, float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        // One assignment per slot, never a combination: a product plus an add
        // would be contracted and the harness would report its own fma.
        y[0 * n + i] = ulpgrad::erf(x[i]);
        y[1 * n + i] = ulpgrad::erfc(x[i]);
        y[2 * n + i] = ulpgrad::exp(x[i]);
        y[3 * n + i] = ulpgrad::exp2(x[i]);
        y[4 * n + i] = ulpgrad::expm1(x[i]);
        y[5 * n + i] = ulpgrad::gelu_tanh(x[i]);
        y[6 * n + i] = ulpgrad::log(x[i]);
        y[7 * n + i] = ulpgrad::log2(x[i]);
        y[8 * n + i] = ulpgrad::log1p(x[i]);
        y[9 * n + i] = ulpgrad::rsqrt(x[i]);
        y[10 * n + i] = ulpgrad::sigmoid(x[i]);
        y[11 * n + i] = ulpgrad::silu(x[i]);
        y[12 * n + i] = ulpgrad::tanh(x[i]);
    }
}

}  // namespace

void FTZ_RUN(const float* x, float* y, int n) {
    apply<<<(n + 255) / 256, 256>>>(x, y, n);
}
