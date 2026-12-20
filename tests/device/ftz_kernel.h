// Included by ftz_off.cu and ftz_on.cu, each compiled with its own -ftz flag.
// The anonymous namespace gives every symbol internal linkage, so the two
// translation units link into one binary and the same table runs twice.
//
// FTZ_RUN names the host launcher that main calls; the caller defines it.
//
// Layout: slot s writes its output o to y[(s * kSlotOutputs + o) * n + i], the
// same layout as the device harness, because `sincos` has two results and a
// one-result stride would silently compare the sine against the cosine.
#pragma once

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
#include <ulpgrad/tanh.h>
#include <ulpgrad/trig.h>

#include <cstdint>

namespace {

constexpr int kSlotOutputs = 2;

__global__ void apply(const float* x, float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        // One assignment per slot, never a combination: a product plus an add
        // would be contracted and the harness would report its own fma.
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
        y[(18 * kSlotOutputs + 0) * n + i] = ulpgrad::atan(x[i]);
        y[(19 * kSlotOutputs + 0) * n + i] = ulpgrad::log10(x[i]);
        y[(20 * kSlotOutputs + 0) * n + i] = ulpgrad::sqrt(x[i]);
        y[(21 * kSlotOutputs + 0) * n + i] = ulpgrad::tan(x[i]);
        y[(22 * kSlotOutputs + 0) * n + i] = ulpgrad::acosh(x[i]);
        y[(23 * kSlotOutputs + 0) * n + i] = ulpgrad::asinh(x[i]);
        y[(24 * kSlotOutputs + 0) * n + i] = ulpgrad::atanh(x[i]);
        y[(25 * kSlotOutputs + 0) * n + i] = ulpgrad::cosh(x[i]);
        y[(26 * kSlotOutputs + 0) * n + i] = ulpgrad::sinh(x[i]);
        y[(27 * kSlotOutputs + 0) * n + i] = ulpgrad::cbrt(x[i]);
        y[(28 * kSlotOutputs + 0) * n + i] = ulpgrad::abs(x[i]);
        y[(29 * kSlotOutputs + 0) * n + i] = ulpgrad::ceil(x[i]);
        y[(30 * kSlotOutputs + 0) * n + i] = ulpgrad::floor(x[i]);
        y[(31 * kSlotOutputs + 0) * n + i] = ulpgrad::trunc(x[i]);
        y[(32 * kSlotOutputs + 0) * n + i] = ulpgrad::round(x[i]);
    }
}

// atan2 and hypot take two arguments, so each runs on its own pair of columns:
// the main kernel above is one column, and the sweep it belongs to is a grid of
// companions, not the union of the one-argument files.
__global__ void apply_atan2(const float* y_in, const float* x_in, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = ulpgrad::atan2(y_in[i], x_in[i]);
    }
}

__global__ void apply_hypot(const float* y_in, const float* x_in, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = ulpgrad::hypot(y_in[i], x_in[i]);
    }
}

__global__ void apply_pow(const float* base_in, const float* exponent_in, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = ulpgrad::pow(base_in[i], exponent_in[i]);
    }
}

__global__ void apply_fmod(const float* x_in, const float* y_in, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = ulpgrad::fmod(x_in[i], y_in[i]);
    }
}

__global__ void apply_remainder(const float* x_in, const float* y_in, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = ulpgrad::remainder(x_in[i], y_in[i]);
    }
}

__global__ void apply_copysign(const float* mag_in, const float* sgn_in, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = ulpgrad::copysign(mag_in[i], sgn_in[i]);
    }
}

__global__ void apply_min(const float* x_in, const float* y_in, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = ulpgrad::min(x_in[i], y_in[i]);
    }
}

__global__ void apply_max(const float* x_in, const float* y_in, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = ulpgrad::max(x_in[i], y_in[i]);
    }
}

__global__ void apply_typed(const float* x, std::uint64_t* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[(0 * n) + i] = ulpgrad::isnan(x[i]) ? 1u : 0u;
        out[(1 * n) + i] = ulpgrad::isinf(x[i]) ? 1u : 0u;
        out[(2 * n) + i] = ulpgrad::isfinite(x[i]) ? 1u : 0u;
        out[(3 * n) + i] =
            static_cast<std::uint64_t>(static_cast<std::int64_t>(ulpgrad::lround(x[i])));
        out[(4 * n) + i] =
            static_cast<std::uint64_t>(static_cast<std::int64_t>(ulpgrad::llround(x[i])));
    }
}

__global__ void apply_fma(const float* x_in, const float* y_in, const float* z_in, float* out,
                          int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = ulpgrad::fma(x_in[i], y_in[i], z_in[i]);
    }
}

}  // namespace

void FTZ_RUN(const float* x, float* y, int n) {
    apply<<<(n + 255) / 256, 256>>>(x, y, n);
}

void FTZ_RUN_ATAN2(const float* y_in, const float* x_in, float* out, int n) {
    apply_atan2<<<(n + 255) / 256, 256>>>(y_in, x_in, out, n);
}

void FTZ_RUN_HYPOT(const float* y_in, const float* x_in, float* out, int n) {
    apply_hypot<<<(n + 255) / 256, 256>>>(y_in, x_in, out, n);
}

void FTZ_RUN_POW(const float* base_in, const float* exponent_in, float* out, int n) {
    apply_pow<<<(n + 255) / 256, 256>>>(base_in, exponent_in, out, n);
}

void FTZ_RUN_FMOD(const float* x_in, const float* y_in, float* out, int n) {
    apply_fmod<<<(n + 255) / 256, 256>>>(x_in, y_in, out, n);
}

void FTZ_RUN_REMAINDER(const float* x_in, const float* y_in, float* out, int n) {
    apply_remainder<<<(n + 255) / 256, 256>>>(x_in, y_in, out, n);
}

void FTZ_RUN_FMA(const float* x_in, const float* y_in, const float* z_in, float* out, int n) {
    apply_fma<<<(n + 255) / 256, 256>>>(x_in, y_in, z_in, out, n);
}

void FTZ_RUN_COPYSIGN(const float* mag_in, const float* sgn_in, float* out, int n) {
    apply_copysign<<<(n + 255) / 256, 256>>>(mag_in, sgn_in, out, n);
}

void FTZ_RUN_MIN(const float* x_in, const float* y_in, float* out, int n) {
    apply_min<<<(n + 255) / 256, 256>>>(x_in, y_in, out, n);
}

void FTZ_RUN_MAX(const float* x_in, const float* y_in, float* out, int n) {
    apply_max<<<(n + 255) / 256, 256>>>(x_in, y_in, out, n);
}

void FTZ_RUN_TYPED(const float* x, std::uint64_t* out, int n) {
    apply_typed<<<(n + 255) / 256, 256>>>(x, out, n);
}
