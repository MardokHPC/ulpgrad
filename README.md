# ulpgrad

[![CI](https://github.com/MardokHPC/ulpgrad/actions/workflows/ci.yml/badge.svg)](https://github.com/MardokHPC/ulpgrad/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/MardokHPC/ulpgrad)](https://github.com/MardokHPC/ulpgrad/releases)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-blue.svg)](#prerequisites)
[![Header-only](https://img.shields.io/badge/header--only-yes-brightgreen.svg)](#integration)

> Every function declares its maximum error in ULP, the interval where that bound holds, and what it
> does with subnormals, infinities and NaN. The error table is generated from a dense sweep against a
> high-precision reference and lives in [`docs/error-tables.md`](docs/error-tables.md); the build fails
> if the committed table and the measurement disagree.

`ulpgrad` is a header-only C++17 library of approximate `float32` math functions: thirty-four of them,
from `exp`, `log` and `rsqrt` to the trigonometric pair, the inverse trigonometric and hyperbolic
families, `hypot`, `pow`, `fmod`, `remainder`, `fma`, `sqrt`, `cbrt`, `log10`, `atan` and `tan`. One
header compiles on the CPU and on the GPU, it has no link dependencies, and the accuracy claim is a
test rather than a sentence in a README.

`float64` is a second line in the same repository, opt-in and separate: `ulpgrad::fp64::exp` and
`ulpgrad::fp64::log` on `double`, with their own golden reference, their own measurement and their own
table. No `float32` header includes it, and it is two functions on a second word size, not a second
library: [the FP64 line](#fp64-line-opt-in) says the rest.

> **Status: v0.6.5.** `exp`, `exp2` and `expm1` are in `ulpgrad/exp.h`, `rsqrt` in `ulpgrad/rsqrt.h`,
> `sqrt` and `cbrt` in `ulpgrad/roots.h`, `log`, `log2`, `log10` and `log1p` in `ulpgrad/log.h`, `tanh` in
> `ulpgrad/tanh.h`, `sinh` and `cosh` in `ulpgrad/hyperbolic.h`, `asinh`, `acosh` and `atanh` in
> `ulpgrad/inverse_hyperbolic.h`, `sigmoid` and `silu` in `ulpgrad/sigmoid.h` and `ulpgrad/silu.h`,
> the tanh-approximation GELU in `ulpgrad/gelu.h`, `erf` with its complement `erfc` in
> `ulpgrad/erf.h`, `sin`, `cos`, `sincos` and `tan` in `ulpgrad/trig.h`, `atan`, `atan2`, `asin` and
> `acos` in `ulpgrad/inverse_trig.h`, `hypot` in `ulpgrad/hypot.h`, `fmod` and `remainder` in
> `ulpgrad/remainder.h`, `fma` in `ulpgrad/fma.h`, and `pow` in `ulpgrad/pow.h`, with the declared
> bounds in `ulpgrad/tables.h` and the table in
> [`docs/error-tables.md`](docs/error-tables.md), both generated from one measurement against a
> committed golden reference. The `float64` line ships as `ulpgrad/fp64/exp.h` and
> `ulpgrad/fp64/log.h` with `fp64/tables64.h`, on the same terms.

## When to use it

| You want | Use |
|---|---|
| IEEE semantics and published derivations, GPU only | `expf` / `logf` from libdevice |
| Maximum speed, error that grows with the argument | `__expf` and the other fast intrinsics |
| **A bound you can state in a review, identical on CPU and GPU, that still holds under `-ftz=true`** | **ulpgrad** |
| Correctly rounded (0.5 ULP) everywhere | `double` + cast, or MPFR on the CPU |
| A complete vectorised CPU/GPU math library | SLEEF / LLVM libmvec |

`ulpgrad` does not try to replace libdevice. It fills the gap between "`__expf` in a hot loop and no
idea what it costs you" and "adopt an entire math library for the handful of functions your kernel
actually calls": a small header with a bound you can state in a review, that CI refuses to let drift,
and that survives `-ftz=true` — which is where `libdevice`'s own `expf` does not. The
[comparison table](#error-table) says which functions beat libdevice and which only match it; the
numbers are not repeated here.

`silu` sits next to `sigmoid` because it is thin (`x*sigmoid(x)`); `gelu_tanh` has a header of its
own because it is not: the tanh approximation's argument needs a hi+lo pair to stay inside its bound.
`softmax` needs no function at all — per element it is `exp2((x - max) * log2 e)`, built from `exp2`
with the max subtraction left to the caller and the one multiply by `log2 e` as the only extra
rounding.

## Prerequisites

| Requirement | Detail |
|---|---|
| Compiler | C++17. What has actually been built: MSVC 19.44 (VS 2022, toolset 14.44), GCC 11 on Ubuntu 22.04 in CI, GCC 15.2.0 in WSL2, nvcc 11.8 / 12.4.131 / 12.6.20 / 12.8.93 for the device half, clang 21.1.8 to objects only, icpx 2026.0.0 in the oneAPI container for the host suites and a CPU SYCL smoke run (the host suites run with `-fp-model=precise`; the default fast model fails 19 of 28 ctest targets, see [`docs/ftz.md`](docs/ftz.md)). No minimum version is promised: none of the older ones is built anywhere |
| Build system | CMake 3.18+ |
| GPU (optional) | CUDA 11.8+ on Linux; **CUDA 12.4+ on Windows**, because MSVC 14.44's STL headers refuse older CUDA with `STL1002` and `--allow-unsupported-compiler` does not bypass a guard that lives in the STL. The tests never need a GPU |
| Dependencies | none at link time; GoogleTest is fetched only when `ULPGRAD_BUILD_TESTS=ON` |
| alpaka adapter (optional) | C++20, CMake 3.28+, CUDA 12.4+ for the GPU half; `ULPGRAD_BUILD_ALPAKA` is `OFF` by default and the core needs none of it — see [`docs/alpaka.md`](docs/alpaka.md) |

## Quickstart

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DULPGRAD_BUILD_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

## Minimal example

[`examples/minimal.cpp`](examples/minimal.cpp) is this block, line for line: the calls live in
`all_of_them(float x, float y)` and a `main` prints their sum, so the names are declared and the
statements are inside a function. CI compiles that file with `/W4 /WX` on MSVC and with
`-Wall -Wextra -Wpedantic -Werror` on GCC, Clang and icpx, and runs it on every host job, so the
code on this page cannot drift from code that builds.

```cpp
// examples/minimal.cpp: the block README.md quotes, compiled by CI on every host job.
#include <cstdio>

#include <ulpgrad/erf.h>
#include <ulpgrad/exp.h>
#include <ulpgrad/fma.h>
#include <ulpgrad/fp64/exp.h>
#include <ulpgrad/fp64/log.h>
#include <ulpgrad/gelu.h>
#include <ulpgrad/hyperbolic.h>
#include <ulpgrad/hypot.h>
#include <ulpgrad/inverse_hyperbolic.h>
#include <ulpgrad/inverse_trig.h>
#include <ulpgrad/log.h>
#include <ulpgrad/pow.h>
#include <ulpgrad/remainder.h>
#include <ulpgrad/roots.h>
#include <ulpgrad/rsqrt.h>
#include <ulpgrad/sigmoid.h>
#include <ulpgrad/silu.h>
#include <ulpgrad/tanh.h>
#include <ulpgrad/trig.h>

float all_of_them(float x, float y) {
    // float32: thirty-four functions, every header compiles for host and device
    float ex   = ulpgrad::exp(x);        // 1 ULP flat, and the same bound under -ftz=true
    float ex2  = ulpgrad::exp2(x);       // the binary one: the reduction is exact, so less work
    float exm1 = ulpgrad::expm1(x);      // e^x - 1 without cancellation: 1e-30 comes back exact
    float rsq  = ulpgrad::rsqrt(x);      // no division, no SFU: three Newton steps, even exponent
    float sqr  = ulpgrad::sqrt(x);       // correctly rounded, the exponent split on the bits
    float cb   = ulpgrad::cbrt(x);       // exponent mod 3, one fitted polynomial and one Newton step
    float ln   = ulpgrad::log(x);        // one reduction, one atanh series
    float lg2  = ulpgrad::log2(x);       // the same series, scaled by log2(e)
    float lg10 = ulpgrad::log10(x);      // the same series, scaled by log10(e) with hi+lo
    float ln1p = ulpgrad::log1p(x);      // the one to use for log(1 + x): 1e-30 comes back exact
    float th   = ulpgrad::tanh(x);       // polynomial below 0.5, one exp2 and one division above it
    float sh   = ulpgrad::sinh(x);       // expm1 near zero, half exp(|x|) in the tail
    float ch   = ulpgrad::cosh(x);       // even, one rounding: 1 + (expm1(x) + expm1(-x))/2
    float sg   = ulpgrad::sigmoid(x);    // 1/(1+e^-x): two branches, so the tail never overflows
    float sw   = ulpgrad::silu(x);       // x*sigmoid(x), tail scaled once, subnormal stays tight
    float ge   = ulpgrad::gelu_tanh(x);  // the tanh approximation: hi+lo argument, 4 ULP worst
    float ef   = ulpgrad::erf(x);        // odd, and +-0 in gives +-0 out
    float ec   = ulpgrad::erfc(x);       // its own fits: `1 - erf` would cancel eight bits at x = 2
    float sn   = ulpgrad::sin(x);        // 1 ULP: the reduction is what buys it, not the polynomial
    float cs   = ulpgrad::cos(x);        // the same reduction, the other polynomial
    float sn2 = 0.0f, cs2 = 0.0f;        // declared first: sincos writes them
    ulpgrad::sincos(x, &sn2, &cs2);      // one reduction, both answers, same bits as sin and cos
    float tn   = ulpgrad::tan(x);        // the same reduction, then sin over cos on the bits
    float at2  = ulpgrad::atan2(y, x);   // the angle of (x, y), quadrant decided on the bits
    float atn  = ulpgrad::atan(x);       // odd; above one the reciprocal goes through divide_scaled
    float ash  = ulpgrad::asinh(x);      // log1p(a + a^2/(1+sqrt(1+a^2))) below 2^32
    float ach  = ulpgrad::acosh(1.0f + x);  // domain x >= 1; log1p near 1, ln(2x) above 2^32
    float ath  = ulpgrad::atanh(x);      // domain |x| < 1; 0.5 log1p(2x/(1-x)), odd
    float as   = ulpgrad::asin(x);       // half-angle reduction above 0.5
    float ac   = ulpgrad::acos(x);       // the same, and never pi/2 - asin near 1
    float hy   = ulpgrad::hypot(x, y);   // larger magnitude factored out: x^2 + y^2 never formed
    float pw   = ulpgrad::pow(x, y);     // exp(y*ln x) in binary64 inside: 1 ULP on the sample
    float fm   = ulpgrad::fmod(x, y);    // exact integer remainder on the bits, sign of x
    float rm   = ulpgrad::remainder(x, y);  // nearest-even quotient, exact, |r| <= |y|/2
    float fm2  = ulpgrad::fma(x, y, y);  // x*y + y once: ULPGRAD_FMA fast path, exact fallback

    // float64, opt-in: two functions, their own table
    double dex = ulpgrad::fp64::exp(0.5);  // the float32 method one word size up
    double dlg = ulpgrad::fp64::log(1.0);  // +0

    // one sum so that no result is an unused local under /W4 /WX or -Werror
    return ex + ex2 + exm1 + rsq + sqr + cb + ln + lg2 + lg10 + ln1p + th + sh + ch + sg + sw +
           ge + ef + ec + sn + cs + sn2 + cs2 + tn + at2 + atn + ash + ach + ath + as + ac + hy +
           pw + fm + rm + fm2 + static_cast<float>(dex) + static_cast<float>(dlg);
}

int main() {
    std::printf("sum of the thirty-seven results at (0.5, -0.75): %.9g\n",
                static_cast<double>(all_of_them(0.5f, -0.75f)));
    return 0;
}
```

Thirty-three `float32` calls, two `float64` ones, one comment each. The declared bound of every
function is in the [error table](#error-table), so this example repeats only the numbers that
explain a choice.

## A complete kernel

[`examples/cuda/gelu.cu`](examples/cuda/gelu.cu) is one compilable file: a grid-stride kernel, a
`double` reference, and the maximum ULP printed next to the bound the header declares — so the number
you read on your card and the number in `tables.h` are compared by the program, not by you. It is
GELU because `gelu_tanh` is one call per element and the function whose 4 ULP costs the most to hold
(softmax is `exp2` with the max subtraction left to the caller, as above).

```cpp
// examples/cuda/gelu.cu: the kernel, nothing else
__global__ void gelu_kernel(const float* in, float* out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = ulpgrad::gelu_tanh(in[i]);
    }
}
```

```bash
# from the repository root; -arch is your card
nvcc -arch=sm_75 -std=c++17 -O2 -I include examples/cuda/gelu.cu -o gelu
./gelu
```

`examples/cuda/run.bat` is the same two lines on Windows, with the toolchain discovered instead of
assumed. One million points uniform on `[-16, 16)`, RTX 2060 SUPER (sm_75), CUDA 12.6.20, MSVC 14.44:

```text
ulpgrad::gelu_tanh on 1048576 points, uniform on [-16, 16)
  device            NVIDIA GeForce RTX 2060 SUPER, compute 7.5
  declared bound    4 ULP (ulpgrad::gelu_tanh_max_ulp, generated)
  max ULP observed  3 at x = -5.00650215  ulpgrad 0xB46B8190  reference 0xB46B8193
  exactly rounded   82.63 %
  result            PASS (3 <= 4)
```

That `3` belongs to this sample; the bound is the `4`, and it is the number the table ships.

## Integration

### Option A: add_subdirectory

```cmake
add_subdirectory(third_party/ulpgrad)
target_link_libraries(my_target PRIVATE ulpgrad::ulpgrad)
```

### Option B: FetchContent

```cmake
include(FetchContent)
FetchContent_Declare(ulpgrad
    GIT_REPOSITORY https://github.com/MardokHPC/ulpgrad.git
    GIT_TAG v0.6.5)
FetchContent_MakeAvailable(ulpgrad)
target_link_libraries(my_target PRIVATE ulpgrad::ulpgrad)
```

### Option C: installed package

```bash
cmake --install build --prefix /some/prefix
```

```cmake
find_package(ulpgrad CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE ulpgrad::ulpgrad)
```

## alpaka adapter (opt-in)

`include/ulpgrad/alpaka/math_impl.h` lets a kernel that already runs under
[alpaka](https://github.com/alpaka-group/alpaka) 3 call ulpgrad without changing alpaka or the core.
It specializes alpaka's internal math functors for `float` — `Exp`, `Log`, `Log2`, `Rsqrt`, `Sqrt`,
`Cbrt`, `Tanh`, `Sinh`, `Cosh`, `Asinh`, `Acosh`, `Atanh`, `Erf`, `Sin`, `Cos`, `SinCos`, `Tan`,
`Atan`, `Atan2`, `Asin`, `Acos`, `Log10`, `Pow`, `Fmod`, `Remainder`, `Fma` (26 of alpaka's 41 functors)
— and stops there: `alpaka::math::exp(float)` is dispatched by a trait of alpaka on an api type of
alpaka, which an adapter may not specialize, so the other eight functions (`exp2`, `expm1`, `log1p`,
`erfc`, `sigmoid`, `silu`, `gelu_tanh` and `hypot`) are called directly, as `ulpgrad::expm1` or
`ulpgrad::hypot`. It is off by default (`-DULPGRAD_BUILD_ALPAKA=ON`, C++20, CMake
3.28+), while the core stays C++17, CMake 3.18 and free of any alpaka header. `examples/alpaka/` is
the runnable proof on the CPU and CUDA backends; [`docs/alpaka.md`](docs/alpaka.md) has the pinned
commit, the flags and the measured output.

## API reference

| Header | Symbols | Status |
|---|---|---|
| `ulpgrad/config.h` | `ULPGRAD_HD`, `ULPGRAD_FMA`, `ULPGRAD_FORCE_INLINE` | done |
| `ulpgrad/detail/bits.h` | `ulp_distance`, `scale_by_pow2`, the FTZ hoist/multiply/divide, bit casts | done |
| `ulpgrad/detail/coefficients.h` | minimax coefficients, hex pattern next to each | generated |
| `ulpgrad/detail/pow_coefficients.h` | internal binary64 log/exp coefficients of `pow`, hex pattern next to each | generated |
| `ulpgrad/tables.h` | `exp_max_ulp`, `exp2_max_ulp`, `expm1_max_ulp`, `erf_max_ulp`, `erfc_max_ulp`, `gelu_tanh_max_ulp`, `acosh_max_ulp`, `asinh_max_ulp`, `atanh_max_ulp`, `cbrt_max_ulp`, `cosh_max_ulp`, `sinh_max_ulp`, `hypot_max_ulp`, `pow_max_ulp`, `fmod_max_ulp`, `remainder_max_ulp`, `fma_max_ulp`, `sqrt_max_ulp`, `rsqrt_max_ulp`, `log_max_ulp`, `log10_max_ulp`, `log2_max_ulp`, `log1p_max_ulp`, `tanh_max_ulp`, `sigmoid_max_ulp`, `silu_max_ulp`, `sin_max_ulp`, `cos_max_ulp`, `sincos_out0_max_ulp`, `sincos_out1_max_ulp`, `tan_max_ulp`, `atan_max_ulp`, `asin_max_ulp`, `acos_max_ulp`, `atan2_max_ulp`, per-bucket `ErrorBound` rows | generated |
| `ulpgrad/erf.h` | `erf`, `erfc` — one header, one fit per range, `erfc` never as `1 - erf` | done |
| `ulpgrad/exp.h` | `exp`, `exp2`, `expm1` | done |
| `ulpgrad/gelu.h` | `gelu_tanh` — the tanh approximation, argument as hi+lo | done |
| `ulpgrad/hyperbolic.h` | `sinh`, `cosh` — `expm1` near zero, half `exp(|x|)` in the tail, bit guards | done |
| `ulpgrad/hypot.h` | `hypot` — the larger magnitude factored out as `a·sqrt(1+(b/a)^2)`, ratio and product on the bits so neither overflows nor underflows | done |
| `ulpgrad/inverse_hyperbolic.h` | `asinh`, `acosh`, `atanh` — `log1p` near zero and one, `ln(2x)` tail, domain decided on the bits | done |
| `ulpgrad/inverse_trig.h` | `atan`, `atan2`, `asin`, `acos` — one atan core, a half-angle reduction above 0.5, constants as hi+lo | done |
| `ulpgrad/log.h` | `log`, `log10`, `log2`, `log1p` — one reduction, one atanh series, three fits | done |
| `ulpgrad/roots.h` | `sqrt`, `cbrt` — correctly rounded square root; exponent mod 3, fit and Newton for the cube root | done |
| `ulpgrad/rsqrt.h` | `rsqrt` (bit-trick estimate + three Newton steps, no SFU) | done |
| `ulpgrad/tanh.h` | `tanh` — odd polynomial below 0.5, `(u-1)/(u+1)` above | done |
| `ulpgrad/trig.h` | `sin`, `cos`, `sincos`, `tan` — compensated Cody-Waite below `2^24`, Payne-Hanek above, one polynomial pair | done |
| `ulpgrad/sigmoid.h` | `sigmoid` — `1/(1+e^-x)`, two branches so the tail does not overflow | done |
| `ulpgrad/silu.h` | `silu` — `x·sigmoid(x)`, the tail scaled once so the subnormal stays tight | done |
| `ulpgrad/alpaka/math_impl.h` | `ulpgrad::alpaka::MathImpl` — twenty-six `float` functors for alpaka 3, the rest called directly | done, opt-in |
| `ulpgrad/detail/poly.h` | FMA-only polynomial evaluation | not built: a 7-line Horner chain in each function beats a header |
| `ulpgrad/pow.h` | `pow` — the 9.2.1 special table on the bits, then `exp(y·ln|x|)` in internal binary64 fits | done |
| `ulpgrad/remainder.h` | `fmod`, `remainder` — exact integer long division on significand and exponent bits, shared IEEE special table, no fp32 arithmetic | done |
| `ulpgrad/fma.h` | `fma` — `ULPGRAD_FMA` on the guarded normal path, exact 48-bit product plus aligned addend and one rounding otherwise | done |
| `ulpgrad/fp64/detail/fp64_bits.h` | 64-bit bit casts, `monotone_key64` and `ulp_distance64` (unsigned), `scale_by_pow2` | done, opt-in |
| `ulpgrad/fp64/detail/coefficients64.h` | binary64 coefficients and the two `exp` thresholds, hex pattern next to each | generated |
| `ulpgrad/fp64/tables64.h` | `fp64::exp_max_ulp`, `fp64::log_max_ulp`, per-bucket `fp64::ErrorBound` rows | generated |
| `ulpgrad/fp64/exp.h` | `fp64::exp` — exact Cody-Waite reduction, degree-12 fit of `expm1(r)/r`, one fma for the leading term | done, opt-in |
| `ulpgrad/fp64/log.h` | `fp64::log` — one reduction, the atanh series, and the quotient's and denominator's residuals paid back in one correction | done, opt-in |
| `ulpgrad/fp64/pow.h` | `fp64::pow` | not built: the special-case table is bigger than the function, and it is out of M10 |

## Error table

The shipped table is [`docs/error-tables.md`](docs/error-tables.md), generated from
`data/error-bounds.json` and `data/error-bounds-gcc.json`, which are real runs of the headers in this
repository against the golden reference in `data/reference/`. Every `*_max_ulp` in
`include/ulpgrad/tables.h` is that same number -- the maximum over the two compilers -- and
`tests/test_table_freshness.cpp` fails if the header and either measurement disagree. The per-bucket
numbers have one owner, that table: the comparison below reads its ulpgrad column from it and its
libdevice column from NVIDIA's documentation, which is why only one of the two is measured here.

Side by side with the incumbent. The `libdevice` column is the maximum ULP NVIDIA documents for the
same function in the CUDA Programming Guide, appendix *Mathematical Functions*, "Single-Precision
Mathematical Standard Library Functions with Maximum ULP Error"
([CUDA 12.6](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html#mathematical-functions-appendix-standard-functions)).
They are not measured here: check them against your toolkit's table, which is the one place in this
README a number comes from a document instead of a run.

| Function | ulpgrad | `libdevice` | |
|---|---:|---:|---|
| `erf` | 2 | 2 | equal |
| `erfc` | 3 | 4 | better |
| `exp` | 1 | 2 | better |
| `exp2` | 1 | 2 | better |
| `rsqrt` | 1 | 2 | better |
| `sin` | 1 | 2 | better |
| `cos` | 1 | 2 | better |
| `sincos` | 1 / 1 | 2 | better |
| `asin` | 2 | 2 | equal |
| `acos` | 1 | 2 | better |
| `atan2` | 2 | 3 | better |
| `hypot` | 2 | 3 | better |
| `pow` | 1 | 8 | better |
| `log` | 1 | 1 | equal |
| `log2` | 1 | 1 | equal |
| `log1p` | 1 | 1 | equal |
| `tanh` | 2 | 2 | equal |

Eleven better, six equal, none worse. And every function keeps its bound under `-ftz=true`: the same
headers compiled with the flag and without agree **bit for bit** on all 347,384 golden points and on
**every float32 subnormal argument** — 16,777,216 points per one-argument function — plus
1,006,632,960 two-argument pairs that put every subnormal in either position of `atan2`, `hypot`,
`pow`, `fmod` and `remainder`, and the 704,643,072-point reduced ternary grid of `fma` (every
subnormal in each of x, y and z against fourteen companion pairs), on both measured pairs, GCC
15.2.0 with nvcc 12.4.131 in WSL2 and MSVC 14.44 with nvcc 12.6.20 on
Windows. The per-function table from before the fix, the one recipe behind it and the two mutation
controls are in [`docs/ftz.md`](docs/ftz.md).
For scale, the documented figure for `libdevice expf` under `-ftz=true` is not a number at all:
8,388,582 ULP measured on the M0 sample, because FTZ flushes the subnormal results.

Where each bound is spent — the reduction it needs, the quotient it pays for, the input that
decides it — is [`docs/functions.md`](docs/functions.md), one section per function or group, with the
worst inputs at the end:

| Function | Design note |
|---|---|
| `rsqrt` | [enumerated over all `2^24` mantissas, not sampled](docs/functions.md#rsqrt) |
| `log`, `log10`, `log2`, `log1p` | [one reduction, one atanh series, the denominator's residual paid back](docs/functions.md#log-log10-log2-log1p) |
| `expm1` | [never forms `e^x` and subtracts one](docs/functions.md#expm1) |
| `tanh` | [one `exp2` and one division, and the exponential's ULP they keep](docs/functions.md#tanh) |
| `gelu_tanh` | [`t` as hi+lo, because the tail pays absolute error as relative](docs/functions.md#gelu_tanh) |
| `erf`, `erfc` | [two sets of fits, not a function and its complement](docs/functions.md#erf-erfc) |
| `sin`, `cos`, `sincos`, `tan` | [the reduction is what buys the ULP, not the polynomial](docs/functions.md#sin-cos-sincos-tan) |
| `atan`, `atan2`, `asin`, `acos` | [one atan core, a half-angle reduction, constants as hi+lo](docs/functions.md#atan-atan2-asin-acos) |
| `hypot` | [the larger magnitude factored out, both ends of the range](docs/functions.md#hypot) |
| `pow` | [the special table on the bits, then binary64 log and exp so `y·ln x` stays accurate](docs/functions.md#pow) |
| `fmod`, `remainder` | [exact integer long division on the significand bits, shared special table, no fp32 instruction](docs/functions.md#fmod-remainder) |
| `fma` | [guarded `ULPGRAD_FMA` fast path, exact 48-bit integer product and aligned addend otherwise](docs/functions.md#fma) |
| `sqrt` | [the exponent split on the bits, one correctly rounded hardware root](docs/functions.md#sqrt) |
| `cbrt` | [exponent mod 3 on the bits, a fitted polynomial and one Newton residual step](docs/functions.md#cbrt) |
| `sinh`, `cosh` | [`expm1` near zero, half `exp(|x|)` in the tail, the overflow edge](docs/functions.md#sinh-cosh) |
| `asinh`, `acosh`, `atanh` | [`log1p` near zero and one, `ln(2x)` above 2^32, the domain on the bits](docs/functions.md#asinh-acosh-atanh) |
| `fp64::exp`, `fp64::log` | [the float32 algorithms one word size up](docs/fp64.md) |

The M0 spike below is the larger sample that justified the design: 1,009,863 points against the same
kind of reference, on the host and on an RTX 2060 SUPER (sm_75). Method, per-bucket breakdown and
reproduction commands: [`experiments/m0_exp/REPORT.md`](experiments/m0_exp/REPORT.md) and
[`experiments/m0_gpu/REPORT.md`](experiments/m0_gpu/REPORT.md).

| Function | Domain | Max ULP, `-ftz=false` | Max ULP, `-ftz=true` | Exactly rounded, `-ftz=false` |
|---|---|---|---|---|
| `exp` | `[-30, 30]` plus structural and border points | **1** | **1** | 93.94 % |
| `libdevice expf` | same sample | 2 | **8,388,582** | 69.92 % |
| `__expf` | same sample | 63 | **8,388,518** | 13.89 % |

Two things in that table are the whole project:

- **The bound is flat.** Every bucket of `|x|`, from `2^-24` to the overflow edge, sits at 1 ULP.
  `__expf` walks 2, 3, 4, 7, 14, 28, 57 as `|x|` doubles. This is the property being sold.
- **It survives the FTZ flag.** `-ftz=true` flushes subnormal results, and both
  `libdevice expf` and `__expf` collapse to 8.4×10⁶ ULP at `x ≈ -87.34`. `ulpgrad` does not, because
  the final scaling is built on integer bit operations instead of a `mul.f32` that FTZ can flush.

The flag is not an `exp` story. The same translation unit compiled twice, one flag apart, over the
committed golden sample — every point of fourteen files, 142,810 of them — against the same
reference, says what it does to the rest of what a consumer calls:

| Function | `ulpgrad`, bound | `libdevice`, documented | `libdevice`, `-ftz=false` | `libdevice`, `-ftz=true` | intrinsic, `-ftz=false` | intrinsic, `-ftz=true` |
|---|---:|---:|---:|---:|---:|---:|
| `exp` | 1 | 2 | 1 | 8,388,582 | 63 | 8,388,518 |
| `expm1` | 1 | 1 | 1 | 8,386,774 | — | — |
| `log` | 1 | 1 | 1 | 1,020,351,408 | — | — |
| `tanh` | 2 | 2 | 2 | 8,386,774 | — | — |
| `erf` | 2 | 2 | 1 | 9,463,461 | — | — |
| `erfc` | 3 | 4 | 3 | 8,388,591 | — | — |

`ulpgrad` is the only column that does not move: those are the declared bounds, the same with the
flag on, and `tests/device/ftz_check.cu` — the same table compiled twice, compared bit for bit on the
golden sample and on every float32 subnormal argument — is what measures that, not this run.

The comparison table above compares bounds; here the `libdevice` columns are the same sample
measured, so a measured figure can sit below the documented one — `erf` measures 1 against a
documented 2, which stays `equal` in that table, not a win.

Thirteen of the fourteen candidates are past the bound NVIDIA documents for them under the flag,
and none is past it without it; `cos` is the only one that keeps its bits, because the cosine of a
subnormal is 1 and no subnormal reaches an operation. The intrinsic column is `__expf`, the one
intrinsic the appendix gives a full-range ULP figure; the functions not shown here, `log2`, `log1p`,
`rsqrt`, `sin`, `asin`, `atan2` and `hypot`, and the intrinsics documented as an absolute error are
in [`docs/ftz.md`](docs/ftz.md). The `exp` row repeats the M0 table's flagged figure because both
samples contain the same worst point; the unflagged column moves with the sample, 2 there and 1 here.
The same numbers, browsable: https://mardokhpc.github.io/ulpgrad/.

## FP64 line (opt-in)

`ulpgrad::fp64` is a second, separate line in the same repository: `exp` and `log` on `double`, with
the same method and their own everything — headers under `include/ulpgrad/fp64/`, golden files at 70
decimal digits in `data/reference64/`, a measurement of their own
(`tools/measure_bounds_fp64.cpp`) and the generated table `include/ulpgrad/fp64/tables64.h`. No
`float32` header includes it, and `pow` is **not** part of it: its special-case table is larger than
the function, and it was left out of the milestone on purpose.

```cpp
#include <ulpgrad/fp64/exp.h>
#include <ulpgrad/fp64/log.h>

const double y = ulpgrad::fp64::exp(0.5);   // 1 ULP, declared in fp64/tables64.h
const double z = ulpgrad::fp64::log(1.0);   // +0
```

| Function | Max ULP | Exactly rounded | Worst input | vs `libdevice` |
|---|---:|---:|---|---|
| `fp64::exp` | **1** | 95.73 % | `0xBFC3310729DA03DC` (-0.1499) | `exp` documented at 1, equal |
| `fp64::log` | **1** | 98.36 % | `0x3FE5921C386CD4A8` (0.6740) | `log` documented at 1, equal |

Measured on 33,525 and 20,677 golden points, the maximum over MSVC 35229 and GCC 15.2.0, and the
device agrees with the host **bit for bit** on every point of both files (54,202 points, 0 parity
mismatches, `tests/device/fp64_smoke.cu`). The per-bucket table is in
[`docs/error-tables.md`](docs/error-tables.md), generated from `data/error-bounds-fp64.json` and
`data/error-bounds-fp64-gcc.json`; the derived bounds are 1 ULP in every bucket of both functions.

Three things are different at 64 bits, and each is a test:

- **The keys are unsigned.** `monotone_key64` maps `-inf` to `0` and `+inf` to `0xFFE0000000000000`,
  so the span is 1.8·10¹⁹ positions — more than `INT64_MAX`. A signed key would wrap on one side of
  zero and a measured bound would come out smaller than the truth without failing anything.
  `ulp_distance64` returns `std::uint64_t`, and `tests/test_fp64_bits.cpp` asserts the span against
  `INT64_MAX` explicitly.
- **`ULPGRAD_FMA` is a float macro.** `std::fmaf` silently demotes a `double`, so the line uses
  `ULPGRAD_FMA64`, which is `__fma_rn` in the device pass and `std::fma` on the host — one rounding,
  on both targets.
- **`-ftz=true` has no counterpart here.** It is a property of the single-precision hardware; the
  fp64 line is measured with the same flags as everything else, and the FTZ suite is float32 only.

The two algorithms are the float32 ones, one word size up: `exp` reduces with a Cody-Waite split of
`ln2` whose `hi` has 33 bits so that `k*ln2_hi` and `x - k*ln2_hi` are both exact, then evaluates
`expm1(r)/r` with a degree-12 fit and folds the leading term into one `fma`. `log` reduces `x` to
`m ∈ [sqrt(1/2), sqrt(2))` on the bits, evaluates `2 atanh(s)` with `s = t/(2+t)`, and pays back the
three roundings the series cannot see — the denominator's, the quotient's and their product — in one
additive correction before the single `fma` that applies `e·ln2`. Both coefficients and thresholds
are generated: `python experiments/m10_fp64/generate_coefficients64.py`.

## Benchmarks

RTX 2060 SUPER (sm_75), CUDA 12.6, driver 13.3, 16 Mi floats, 10 warmup + 50 measured iterations,
median with p10/p90, two rounds per variant. The floor is a copy kernel moving the same bytes.

<!-- BEGIN benchmarks (generated by tools/gen_table.py from data/benchmarks.json; do not edit) -->
| Kernel shape | ulpgrad | `libdevice expf` | `__expf` |
|---|---|---|---|
| DRAM-bound (67 MB in, 67 MB out), scalar | 98.8 % | 99.8 % | 100.0 % |
| DRAM-bound, `float4` | 99.7 % | 100.0 % | 100.0 % |
| L2-resident scalar ring, 128 repeats | 64.5 % | 100.1 % | 101.1 % |
<!-- END benchmarks -->

Read it as: **in a kernel that waits on memory — the normal case — the function costs 1.2 %**, and
that disappears entirely once the loop is vectorised. The 1.55× exists only in an artificial scalar
ring that re-reads 2 MB from L2 with no instruction-level parallelism to hide the dependency chain.

There is no speed claim here, and there will not be one. `__expf` is two instructions; no polynomial
beats that, and the profiling says the ring is instruction-issue bound, not chain bound — 44.75
instructions per element of which the polynomial is nine. Estrin made it 8 % **slower**. The claim is
accuracy at no measurable cost, not speed.

## What we got wrong

Kept because it is the part that shows the work is measured rather than asserted.

- **The headers did not compile for the device, and nothing noticed for two milestones.** `__fmaf_rn`,
  `__uint_as_float` and `__float_as_uint` are `__device__`-only, and the macro that selected them
  tested `__CUDACC__` — which is defined for the whole nvcc invocation, including the host pass. Every
  `__host__ __device__` function therefore called a device-only intrinsic from host code, eighteen
  errors deep. The switch is `__CUDA_ARCH__`, which exists only in the device pass. The reason it
  survived so long is structural: the suite is host-only by design, so it can never see this. There
  is now a device check in CI that compiles the real headers and compares bits.
- **The parity harness itself was contracting.** The first version of the device check combined the
  two functions as `exp(x) + 3.0f * exp2(x)`, nvcc fused it into an fma, and the harness reported a
  1 ULP parity failure at `x = -12.5` that belonged to the test, not to the library. The rule the
  project imposes on its own code — never write `a * b + c` on floats — applies to the tests too.
- **The library itself was contractible, one level down.** `log2`'s assembly needed the rounded value
  of `two_s * log2_e` twice: once as the leading term and once to recover that product's own rounding
  error. nvcc folded the product into the following addition anyway, which adds the recovered error a
  second time; MSVC with no FMA instruction could not, and the device came back 1 ULP off at
  `x = 88.7`. Writing the product as an `ULPGRAD_FMA` with a zero addend pins it. The lesson is
  narrower than "never contract": it is that an explicitly rounded intermediate has to *say* so,
  because "the compiler is allowed to" is not a bound.
- **The degree-7 Horner chain skipped a coefficient** and measured 34 ULP. It looked plausible — the
  obvious conclusion was "degree 7 is worse". What caught it was the mpmath residual, which said
  4.5e-12, i.e. three orders of magnitude smaller than 34 ULP could allow. Comparing the measurement
  against the error budget before believing an outlier is now a rule.
- **A build step that only runs when a file is missing was never tested**, because the file was always
  there. Deleting `ref.bin` surfaced a path bug in the reference generator immediately. Deleting the
  input is now part of verifying a pipeline.
- **The first `erfc` fits were unusable in a way 40-digit arithmetic cannot see.** The Remez residual
  was 1e-11 and the rendered polynomial measured hundreds of ULP: the fit was fine, the *basis* was
  not, because a degree-12 monomial in `x` over `[2, 4)` has coefficients of order 1e5 and float32
  keeps seven digits. Centring the variable on the range (`x - 3`, an exact subtraction) and pinning
  the one constant that dominates (`1/sqrt(pi)` in the tail, with the fit carried by the residual) is
  what made the rendered coefficients mean what the fit said. A residual measured at 40 digits is a
  statement about the fit, never about the code that ships it.
- **A three-term Cody-Waite is not accurate enough for a float32 sine, and the error budget that says
  it is uses the wrong scale.** Its intermediate sits at `q·2^-24` and its roundings are a fraction of
  that: invisible against a result of 0.5, hundreds of ULP against a result of `2^-25`; both are
  float32 arguments, and the second kind is exactly what the golden sample's near-multiples of
  `pi/2` are for. The fix is compensation (two-products and exact residuals, folded back), not a
  wider polynomial. The same lesson in a smaller place: rounding `q` from one float32 product is off
  by a whole unit at `|q| = 2^23`, and a wrong `q` does not cost one ULP — it moves `r` by `pi/2`.
- **The fp64 polynomial was emitted in the wrong order, and the compiler liked it.** `chebyfit`
  returns the coefficients highest power first; `coefficients64.h` is written ascending to match the
  float32 table, and the first Horner chain started at the constant instead of at the degree-12 term.
  It compiled, it looked exactly like the float32 chain next to it, and it measured 2.6·10¹⁵ ULP —
  the polynomial evaluated a smooth, plausible, completely wrong function. The golden reference
  caught it in one run, which is the whole argument for measuring against something the code did not
  produce.
- **The fp64 `log` correction had the wrong sign and cost 3 ULP instead of 1.** The series evaluates
  the rounded quotient `s`, the answer is at `t/(2+t)`, and the residual has to be *subtracted*; adding
  it doubles the error instead of cancelling it. It showed up as 46 % exactly rounded in `[1, 2)` and
  was found by the measurement, not by reading the formula three times.

Full write-ups: [`m0_exp/REPORT.md` §10](experiments/m0_exp/REPORT.md) and
[`m0_gpu/REPORT.md`](experiments/m0_gpu/REPORT.md).

## Quality

- **25 host suites, 270 cases**, runnable without a GPU: the whole `ctest` run is one to two seconds
  on the i7-8700K with MSVC Release, from 0.9 s warm to 1.8 s with the binaries and golden files cold.
- **A device check that compiles the real headers** (`tests/device/exp_smoke.cu`) and answers two
  questions separately on **every point of the thirty-four golden files** — 347,384 points, 34
  functions, and the totals the harness prints at the end of the run: **7,899,040 parity
  comparisons and 356,912 bound ones**. *Parity*: the device result equals the host result bit for
  bit, so a differing bit fails the build. *Bound*: the device result stays within the number
  declared in `tables.h`, measured against the same reference the host suite uses. NaN
  patterns are compared bit for bit, never on the ULP metric. Every one-argument function runs on
  every one-argument file — 258,833 points, which `sincos` counts twice — while `atan2`, `hypot`,
  `pow`, `fmod` and `remainder` run on the union of the two-argument files only, 76,083 points, and
  `fma` runs on its three-argument file, 12,468 points; the kernel is told the file's arity, so it
  never reads a column that was not uploaded. It exits 77 without a GPU, so CI compiles it anywhere,
  and the reference directory is a command-line argument rather than a compiled-in path.
- **A second device check for the fp64 line** (`tests/device/fp64_smoke.cu`): its own translation
  unit, because two binary64 functions compile slower and use more registers than the thirty-four float32
  ones, and the line is opt-in. Same two questions: host against device bit for bit, and the device
  against the 70-digit reference, on all 54,202 points of both files — 108,404 parity comparisons,
  0 mismatches, 1 ULP on `exp` and `log` against a declared 1. `run.bat` and `run.sh` run it after
  the float32 check; it exits 77 without a GPU.
- **A device check for FTZ** (`tests/device/ftz_check.cu`): the same headers compiled `-ftz=false`
  and `-ftz=true` in one process, compared bit for bit on the golden sample and on every float32
  subnormal argument, with the declared bound checked under `-ftz=true`; `atan2`, `hypot`, `pow`,
  `fmod` and `remainder` get a two-argument block each, every subnormal against six companions in
  both positions — 1,006,632,960 pairs; `fma` gets a reduced ternary grid over every subnormal
  pattern in each of `x`, `y` and `z` against fourteen companion pairs, 704,643,072 points. Run it
  with `tests\device\run.bat --ftz` or
  `bash tests/device/run.sh --ftz`; it exits 1 on a single differing bit, 77 without a GPU. Two fixes
  reverted in a scratch copy fail this check while the plain one still passes, which is the mutation
  control in [`docs/ftz.md`](docs/ftz.md).
- Warnings are fatal everywhere: `-Wall -Wextra -Wpedantic -Werror` for GCC/Clang, `/W4 /WX` for MSVC.
- CI builds and runs the host suites on Ubuntu 22.04 (GCC) and Windows 2022 (MSVC), compiles the
  device check on Ubuntu, and runs a fourth job with icpx 2026.0 inside the
  `intel/oneapi:2026.0.0-devel-ubuntu24.04` container. The oneAPI job runs the host suites with
  `-fp-model=precise` (warning-fatal, 28 of 28 ctest targets pass) and a SYCL kernel compiled with
  `icpx -fsycl` (run on the CPU runtime when present); a probe prints the compiler's default fast
  model, under which 19 of 28 targets fail, recorded in [`docs/ftz.md`](docs/ftz.md). No bound was
  changed.
- **The declared bound is a test.** `tests/test_exp.cpp` reads the committed golden reference and fails
  if the measured maximum exceeds the number in `tables.h`; `tests/test_table_freshness.cpp` fails if
  the header and either committed measurement disagree. Editing any of them by hand breaks the build.
  The same pair exists for fp64 (`tests/test_fp64_exp.cpp`, `tests/test_fp64_log.cpp`,
  `tests/test_fp64_table_freshness.cpp`), against `fp64/tables64.h` and the two
  `error-bounds-fp64*.json` files.
- **The declared bound is per compiler, and the table carries the maximum.** `data/error-bounds.json`
  is the MSVC 35229 measurement on Windows x64; `data/error-bounds-gcc.json` is GCC 15.2.0 on Linux
  x64, built with the flags a consumer build uses (`-O3 -march=native -ffp-contract=off`). `tables.h`
  holds the maximum of the two, per function and per bucket, so a consumer is never promised a number
  that holds only on the compiler we happened to run. On the committed sample the two agree at every
  point, which is a measurement and not the mechanism: adding a compiler means committing its
  measurement next to these two and re-deriving the table from the maximum. The fp64 pair is folded
  the same way, from `data/error-bounds-fp64.json` and `data/error-bounds-fp64-gcc.json`.
- The reference is a correctly rounded round-to-nearest-even computation in 40-digit `mpmath` (70 for
  `sin`, `cos`, `sincos`, `tan`, `atan`, `atan2`, `asin`, `acos`, `hypot` and `pow`: angles near an axis are a constant minus
  a small correction, a sum of two squares has to be exact before it is rooted, a logarithm times a
  huge exponent has to keep its digits, and 40 digits leave the reference's own rounding visible; 70
  for the fp64 line, whose arguments reach 10³⁰⁸), with an explicit single rounding to `float32` — or to `binary64` for fp64 — not a cast through a wider type,
  which would double round. `fmod`, `remainder` and `fma` use exact rational arithmetic from the
  float32 inputs, with no mpmath step: `fmod` and `remainder` results are exactly representable, and
  `fma` is rounded once by the generator's integer rounding.
- Everything is regenerable from committed scripts: `experiments/m0_exp/run.bat`,
  `experiments/m0_gpu/run.bat`, `experiments/m3_fit/` (both word sizes),
  `experiments/m10_fp64/`, `experiments/m12_pow/`, `tools/gen_table.py`.

### The same numbers on seven architectures

`sm_75` is the machine the bounds are measured on, not the only one the check has run on. The same
four device suites have run on seven GPUs, across Turing, Ampere, Ada, Hopper and Blackwell:

| arch | GPU | suites | driver |
|---|---|---|---|
| `sm_75` | Tesla T4 | 4/4 PASS | 620.70.06 |
| `sm_80` | NVIDIA A100-SXM4-40GB | 4/4 PASS | 620.70.10 |
| `sm_86` | NVIDIA A10 | 4/4 PASS | 620.70.06 |
| `sm_89` | NVIDIA L4 | 4/4 PASS | 620.70.06 |
| `sm_90` | NVIDIA H100 80GB HBM3 | 4/4 PASS | 620.70.06 |
| `sm_100` | NVIDIA B200 | 4/4 PASS | 620.70.06 |
| `sm_120` | NVIDIA RTX PRO 6000 Blackwell Server Edition | 4/4 PASS | 620.70.06 |

Every row prints the same totals — 3,131,753 parity comparisons, 202,969 bound comparisons, 0
mismatches — on the twenty-function tree measured at `21c60d9`, before `pow` joined. The declared
bounds do not move with the architecture: they stay the `sm_75` measurement, because these runs say
the code answers the same bits on those cards, not that the error was re-measured there.
[`docs/portability.md`](docs/portability.md) has the matrix and what is still unverified.

`sm_100` and `sm_120` are why `detail::negate` writes its sign flip as inline `xor.b32`: for
Blackwell nvcc 12.8 turns the plain bit xor into `neg.ftz.f32`, which flushes a subnormal operand,
and the first pass of this check read 3/4 on those two architectures while `sm_75` to `sm_90` were
green.

## Limitations

- **The bound is measured, not proven.** `1 ULP` holds on 1,009,863 sample points, roughly one point
  every 6e-5 of the argument. A pathological input sitting on a rounding tie could still reach
  2 ULP. Nothing here is an exhaustive verification, and the README will never claim otherwise.
- **`float32` is the product; `float64` is an opt-in appendix with two functions.** `exp` and `log`
  are shipped in `ulpgrad/fp64/`, 1 ULP each against a 70-digit golden reference, and nothing else:
  no `pow`, no `expm1`, no `log1p`, no vectors, and no alpaka adapter for the line (the adapter
  covers the twenty-six `float32` functors only). The bounds live in `fp64/tables64.h`, so the two claims
  never share a row. No `half`, no vector types.
- **`erfc` is 3 ULP in the tail, 1 to 2 everywhere else.** The decomposition is measured: two
  roundings build the factor (`P/x` and the `e^{-x^2·lo}` fold) and the exponential spends its own
  ULP, so the tail adds up to three of them. Getting to 2 would need a compensated exponential —
  `exp.h`, and every function built on it remeasured — not a better polynomial; the polynomial is
  already a rounding.
- **The CPU is not where this wins.** Platform `expf` already achieves 1 ULP on this sample and is
  faster. The product is the flat bound, the identical result on both targets, and thirty-four
  bounds that still hold under `-ftz=true`, which is where libdevice's own `expf` does not.
- **It is not faster than `__expf`, and it will not be.** Two SFU instructions cannot be beaten by a
  polynomial. If your kernel is arithmetic-bound on `exp`, `__expf` with 63 ULP is the honest choice.
- **`log`, `log2` and `log1p` are 1 ULP, not 0.5.** The honest reason is in the
  [function notes](docs/functions.md#log-log2-log1p): the atanh series argument is a correctly rounded
  division, and its own half ULP is not recovered — doing so needs a compensated quotient, i.e. a
  second division in the hottest function of the header. The other half ULP, the one the rounded
  denominator used to cost, is recovered and paid back for four operations.
- **`tanh`, `sigmoid` and `silu` are 2 ULP.** For `tanh` the 2 comes from the `exp2` it is built
  on, not from its polynomial, which is at 1 ULP. `sigmoid` spends its budget in the one division of
  `1/(1+e^-x)`; folding it into `tanh` as `0.5*(1+tanh(x/2))` would add a cancellation on top instead
  of removing one. `silu` is `x·sigmoid(x)`; its deep negative tail applies `|x|` before the power of
  two, so the subnormal result is rounded once — that is the difference between the 2 declared and the
  ~50 a naive `x·exp(x)` measures.
- **`gelu_tanh` is the tanh approximation, not the exact GELU.** Its bound is against
  `x*sigma(2z)`, the formula the ML stacks call `approximate='tanh'`; the exact
  `0.5*x*(1 + erf(x/sqrt(2)))` differs from it by the approximation's own error, which is orders of
  magnitude larger than the 4 ULP. The exact form is now expressible with `ulpgrad::erf`, and it is
  not shipped as its own function: what it would add is a name, not accuracy.
- **`sin`, `cos` and `sincos` are 1 ULP on the sample, and the reduction is where it would break.**
  The design argument is that the compensated Cody-Waite carries `r` to about `2^-48` and the
  Payne-Hanek stage knows `x·2/pi` to `2^-96` over the whole exponent range; the measurement is 9,528
  points chosen to hunt the failure — the float32 nearest `n·(pi/2)` in every binade, both sides of
  `2^-13` and `2^24` — plus the device parity on every point of all thirty-four golden files. It is not
  an enumeration of `2^32`, and the honest status is the one the library claims: a measured bound, not
  a proof.
- **`atan2`, `asin` and `acos` are 2, 2 and 1 ULP, and the samples are stratified, not complete.**
  `atan2`'s ratio is one correctly rounded division, so its half ULP is already in the answer before
  `atan` adds its own rounding; `asin`'s half-angle reduction carries the square root's half ULP and
  the polynomial's, which is where the 2 comes from. `acos` stays at 1 because its 0.5 split and the
  complementary `pi - 2·asin(s)` never subtract two nearly equal numbers. The golden samples walk the
  quadrants, every `1 - 2^-k`, the values just outside the domain, and the cartesian product of the
  special patterns, but they are samples: a different set could find a 3 ULP point and the table would
  move, which is exactly what the measurement is for.
- **`hypot` is 2 ULP, and the two units are the roundings of the square-root chain.** `1 + r^2` is
  one `fma`, so it costs a half ulp of a value in `[1, 2)`; the square root halves that relative error
  and rounds once more itself, and `a·sqrt(1+r^2)` rounds a third time. The quotient `b/a` is a
  correctly rounded division and reaches the answer at weight `r^2/(1+r^2)`, under a half unit.
  Measured: 85.68 % exactly rounded, worst point `0xE24D441E 0xE375BE91` (`-9.47e20, -4.53e21`), a
  ratio of 0.209 — not the diagonal. What the formula buys is the whole range: `x²+y²` overflows above
  `2^64` and flushes below `2^-64`, and the answer is finite and inside the bound on both ends, in
  either position, with a subnormal ratio.
- **`sqrt` is 0 ULP, `log10` 1 ULP, `atan` 2 ULP and `tan` 3 ULP on the sample.** `sqrt` splits the
  exponent on the bits and hands a normal mantissa to the correctly rounded hardware root, so the
  scaling is exact; the sample measures 100 % correctly rounded, subnormals included. `log10` reuses
  the log reduction with a separately fitted series and a `log10(e)` hi+lo product, 94.33 % exactly
  rounded; `atan` is `atan_unit` below one and a `divide_scaled` reciprocal fold above it, with a
  saturation guard at the last float that rounds to `pi/2`, and spends its 2 ULP in the polynomial
  branch; `tan` is the trig reduction and polynomial pair followed by a scaled ratio, and its worst
  bucket is `[2, 4)` at 3 ULP near the poles. The golden sample walks odd multiples of `pi/2` for
  `tan` and the saturation edge for `atan`.
- **`cbrt` is 1 ULP on the sample, 93.69 % exactly rounded.** The exponent is split mod 3 on the
  bits, so the significand is reduced to `y` in `[1, 8)` and the final `2^k` is an exact exponent-field
  move; `cbrt(2^-149) ~ 2^-49.7` is normal, so no step touches a subnormal. A degree-10 fit in
  `y - 4.5` gives the initial `q`, and one Newton step follows in residual form, `residual = y - q^2*q`
  as one fma and `root = q + residual/(3q^2)`. The worst point is `0xC0E65E66` (-7.19902325), and
  the odd symmetry and the zeros, infinities and NaN payloads are on the bits.
- **`fmod` and `remainder` are 0 ULP and do no fp32 arithmetic at all.** Both are exact, 100 % exactly
  rounded on their 15,444-point samples (15,369 measured, 51 NaN inputs and 24 domain-NaN outputs per
  file). The significands are renormalised to 24 bits on the bits, including subnormals, and the
  remainder comes from integer long division with the quotient parity tracked for `remainder`'s
  ties-to-even; the result pattern is assembled from the integers, so no operand, intermediate or
  result is an fp32 operation and `-ftz=true` has nothing to flush. `fmod` keeps the sign of `x` and
  `|fmod| < |y|`; `remainder` uses the nearest-even quotient and `|remainder| <= |y|/2`, also keeping
  the sign of `x` on zero. The shared special table runs on the bits first: NaN payload, `y = ±0` or
  `x = ±inf` gives the canonical quiet NaN, `y = ±inf` returns `x`, and `x = ±0` returns `±0`.
- **`fma` is 0 ULP and 100 % exactly rounded on 12,468 golden points.** The golden sample includes
  11,619 measured points, 737 NaN inputs and 112 domain-NaN outputs bit for bit, all eight buckets,
  1,200 cancellation pairs whose `z` is the negated rounded product, exact ties, 2,500 subnormal
  placements and 1,000 special triples. The special table runs on the bits: `0 * inf` is the canonical
  quiet NaN even with a NaN addend, otherwise NaN payloads follow argument priority x, y, z;
  opposite-sign infinities are invalid; signed-zero addition follows IEEE. The fast path uses
  `ULPGRAD_FMA` only with normal operands, a normal product exponent range and a finite normal result;
  everything else uses the exact integer path (48-bit product, 512-bit alignment with z, one rounding
  including the subnormal grid and overflow) and never double rounds through binary64. The reduced
  FTZ ternary grid covers every subnormal in each position against fourteen companion pairs,
  704,643,072 points, with 0 mismatches and 0 ULP.
- **`sinh` and `cosh` are 1 ULP, `asinh`, `acosh` and `atanh` are 2 ULP on the sample.** `sinh` and
  `cosh` use `expm1` on both sides of zero below 10 and `exp_times` in the tail; `sinh` returns the
  argument itself below `2^-13` (subnormals included), keeps its sign in the factor, and guards the
  overflow edge at 90 so no inf operand reaches the exponential; `cosh` is even, returns `1` below
  `2^-13` and has no subnormal result. `asinh` uses `log1p(a + a^2/(1+sqrt(1+a^2)))` below `2^32`
  and `log(a) + ln2` above it; `acosh` uses `log1p(t + sqrt(t(x+1)))` near 1 and `log(x) + ln2`
  above `2^32`, with `x < 1`, `-0` and negative arguments the canonical quiet NaN and `x = 1` `+0`;
  `atanh` is `0.5 log1p(2a/(1-a))` through `divide_scaled` with `1-a` exact by Sterbenz near 1,
  `+-1 -> +-inf`, `|x| > 1` canonical NaN, and returns the argument itself below `2^-13`. Their
  golden samples walk the overflow edge, near one, the `2^32` split, the domain edges and the
  subnormals; `acosh` has an empty `[0, 1)` bucket and `atanh` only `[0, 1)` (plus the exact `+-1`
  pair) by domain.
- **`pow` is 1 ULP and computes internally in binary64.** `y·ln|x|` multiplies the error of the
  logarithm by an exponent that can reach `1e38`, while a representable result still has
  `|y·ln|x|| <= 104`: a float32 `log` cannot hold that product. `pow.h` therefore carries its own
  small binary64 log and exp fits (`detail/pow_coefficients.h`, generated at 60 digits, degree 6
  and 9) and rounds once from the double result to float32 on the bits, subnormal grid included.
  The IEEE 754-2019 9.2.1 special table runs first on the bit patterns, so `pow(x, ±0) = 1`,
  `pow(1, y) = 1` and `pow(-1, ±inf) = 1` beat NaN payloads, and the device FTZ sweep covers the
  subnormal base and exponent. Measured: 1 ULP, 99.97 % exactly rounded, worst input
  `0x3F000000 0x43160000` — `0.5^150 = 2^-150`, the exact tie between zero and the smallest
  subnormal, where the double approximation lands one side and the reference the other. The cost
  is binary64 hardware on the device, not float32 only.
- **Nothing is exhaustive.** The sample is stratified, not complete; the only exhaustive parts are the
  `rsqrt` mantissa sweep, the subnormal-input sweep behind the FTZ claim, the reasoning about the
  `2^-126` boundary, and the exhaustive sweep of `[-16, -0.5)` that located `gelu_tanh`'s worst
  points — those patterns are in the golden sample, and the bound is still measured on the sample,
  never on the sweep. A different GPU, a different CUDA version or a different compiler may move the
  numbers, and the harness exists so that finding out costs one command instead of an argument.
- **Two kinds of hardware, and neither is the whole market.** Every bound in `tables.h` is measured on
  this machine: an RTX 2060 SUPER (`sm_75`, driver 610.88) with MSVC 19.44 and nvcc 12.6.20 on
  Windows, and with GCC 15.2.0 and nvcc 12.4.131 in WSL2. The device check has also run on seven
  GPUs — a T4, an A100, an A10, an L4, an H100, a B200 and an RTX PRO 6000 — which says the code is
  bit-identical on Turing, Ampere, Ada, Hopper and Blackwell; it does not re-derive the declared
  numbers, which stay the `sm_75` measurement.
- **What is still not verified.** AMD and Intel GPU devices and CPU vector maths: no `hipcc` build
  exists, and the icpx job in CI measures host code and a CPU SYCL smoke run only, not an Intel GPU
  device. The headers are written to compile off CUDA, but that is a claim about `config.h`; icpx
  2026.0.0's default fast floating-point model fails 19 of the 28 ctest targets, recorded in
  [`docs/ftz.md`](docs/ftz.md), while the CI job runs the suite with `-fp-model=precise` (28 of 28
  targets pass). If you build it with `hipcc` or on a SYCL device and run `tests/device/run.sh` (or
  `tests\device\run.bat`), an issue with the command, the device and the output is worth having.
  `sm_103` and `sm_121`, which need CUDA 12.9 and have no hardware here. Clang, which compiles the
  device translation units to objects and never links them, because the WSL install ships no
  `clang-linker-wrapper`. CUDA 11.8, which is the toolkit of the CI compile job and is not installed
  on this machine, so its compile lines are reproduced with 12.6 at the same `sm_75`.

## Repository structure

```text
ulpgrad/
├── include/ulpgrad/
│   ├── alpaka/
│   │   └── math_impl.h       # opt-in alpaka 3 math implementation, C++20
│   ├── config.h              # ULPGRAD_HD, ULPGRAD_FMA, ULPGRAD_FMA64, ULPGRAD_FORCE_INLINE
│   ├── erf.h                 # erf, erfc, one fit per range
│   ├── exp.h                 # exp, exp2, expm1, exp_times (detail)
│   ├── fma.h                 # fma: guarded ULPGRAD_FMA fast path, exact integer fallback
│   ├── fp64/
│   │   ├── exp.h             # fp64::exp, opt-in: exact reduction, degree-12 fit
│   │   ├── log.h             # fp64::log, opt-in: atanh series with one correction
│   │   ├── tables64.h        # generated: declared fp64 bounds, readable from code
│   │   └── detail/
│   │       ├── coefficients64.h  # generated: binary64 coefficients and thresholds
│   │       └── fp64_bits.h   # 64-bit key and distance (unsigned), bit casts, scale_by_pow2
│   ├── gelu.h                # gelu_tanh, the tanh approximation
│   ├── hyperbolic.h          # sinh, cosh
│   ├── hypot.h               # hypot, both ends of the range in one formula
│   ├── inverse_hyperbolic.h  # asinh, acosh, atanh
│   ├── inverse_trig.h        # atan, atan2, asin, acos
│   ├── log.h                 # log, log10, log2, log1p
│   ├── pow.h                 # pow, the 9.2.1 special table and binary64 internal log/exp
│   ├── remainder.h           # fmod, remainder, exact integer bits and shared special table
│   ├── roots.h               # sqrt, correctly rounded; cbrt, exponent mod 3 and Newton
│   ├── rsqrt.h               # rsqrt
│   ├── sigmoid.h             # sigmoid
│   ├── silu.h                # silu
│   ├── tables.h              # generated: declared bounds, readable from code
│   ├── tanh.h                # tanh
│   ├── trig.h                # sin, cos, sincos, tan, two-stage reduction
│   └── detail/
│       ├── bits.h            # ulp_distance, scale_by_pow2, bit casts, significant_bits
│       ├── coefficients.h    # generated: minimax coefficients
│       └── pow_coefficients.h # generated: binary64 fits inside pow
├── cmake/
│   └── ulpgrad-config.cmake.in
├── data/
│   ├── error-bounds.json     # generated: the MSVC float32 measurement the table is built from
│   ├── error-bounds-gcc.json # generated: the GCC float32 measurement, same sample
│   ├── error-bounds-fp64.json     # generated: the fp64 measurement (MSVC)
│   ├── error-bounds-fp64-gcc.json # generated: the fp64 measurement (GCC)
│   ├── benchmarks.json       # the benchmark numbers the README table is generated from
│   ├── ftz-comparison.json   # generated: libdevice and the intrinsics under -ftz=true
│   ├── ftz-comparison.md     # generated: the same run as a table, with its provenance
│   ├── reference/            # golden float32 reference: one CSV per function
│   └── reference64/          # golden binary64 reference: one CSV per fp64 function
├── docs/
│   ├── alpaka.md             # alpaka 3 adapter: pin, flags, the run and its output
│   ├── compiler-parity.md    # GCC x nvcc: the parity run and the product audit
│   ├── error-tables.md       # generated: the table a human reads, both word sizes
│   ├── fp64.md               # the fp64 line: keys, method, limits, reproduction
│   ├── ftz.md                # -ftz=true: the measurement, the recipe, the test
│   ├── functions.md          # per-function notes: where each bound is spent, and the worst input
│   └── portability.md        # what compiles for which arch, the seven GPUs, the alpaka executors
├── examples/
│   ├── minimal.cpp           # the block the README quotes, compiled and run by CI
│   ├── alpaka/               # the adapter's example: `exp` and `log`, bits printed
│   └── cuda/
│       ├── gelu.cu           # one kernel, a double reference, the max ULP printed
│       └── run.bat           # Windows: build it and run it on the local card
├── experiments/
│   ├── m0_exp/               # host measurement: fit, reference, harness, report
│   ├── m0_gpu/               # device measurement: throughput, ULP, parity, SASS, report
│   ├── m3_fit/               # the golden reference for both word sizes, exp2 fit
│   ├── m4_transcendental/    # coefficient and magic-constant search for rsqrt and the logs
│   ├── m10_fp64/             # binary64 coefficients, thresholds, and the design emulator
│   └── m12_pow/              # binary64 log/exp coefficients inside pow, and the emulator
├── tests/
│   ├── test_main.cpp
│   ├── test_config.cpp
│   ├── test_bits.cpp
│   ├── test_exp.cpp
│   ├── test_erf.cpp
│   ├── test_log.cpp
│   ├── test_rsqrt.cpp
│   ├── test_roots.cpp        # sqrt and cbrt golden bounds, exponents, subnormals
│   ├── test_hyperbolic.cpp   # sinh, cosh golden bounds and parity properties
│   ├── test_tanh.cpp
│   ├── test_trig.cpp
│   ├── test_inverse_trig.cpp
│   ├── test_inverse_hyperbolic.cpp  # asinh, acosh, atanh golden bounds and domains
│   ├── test_hypot.cpp
│   ├── test_pow.cpp
│   ├── test_remainder.cpp    # fmod and remainder golden bounds, ties, subnormals, specials
│   ├── test_fma.cpp          # fma golden bounds, specials, ties, subnormal cancellation
│   ├── test_gelu.cpp
│   ├── test_sigmoid_silu.cpp
│   ├── test_special_cases.cpp
│   ├── test_table_freshness.cpp
│   ├── test_reference_csv.cpp  # the golden reader itself: schema 2 and 3, arity, outputs
│   ├── test_fp64_bits.cpp    # keys, distances, scaling
│   ├── test_fp64_exp.cpp     # golden bound and the two thresholds
│   ├── test_fp64_log.cpp     # golden bound, the branch, the subnormal reduction
│   ├── test_fp64_table_freshness.cpp
│   ├── error_bounds_json.h   # one scanner for both freshness suites
│   ├── oneapi/
│   │   ├── denormal_probe.cpp  # icpx default MXCSR FTZ/DAZ and subnormal arithmetic
│   │   └── sycl_smoke.cpp      # SYCL kernel compiled with icpx -fsycl, run when CPU runtime exists
│   └── device/
│       ├── exp_smoke.cu      # compiles the real float32 headers for sm_75, golden parity + bound
│       ├── fp64_smoke.cu     # the same for the two binary64 functions, own translation unit
│       ├── ftz_check.cu      # -ftz=true against -ftz=false, golden sample + subnormal sweep
│       ├── ftz_kernel.h      # the table, included by the two device halves
│       ├── ftz_libdevice.cu  # libdevice and the intrinsics, the same TU one -ftz flag apart
│       ├── ftz_libdevice.bat # builds the two binaries, runs both, writes data/ftz-comparison.*
│       ├── ftz_off.cu        # the table compiled -ftz=false
│       ├── ftz_on.cu         # the table compiled -ftz=true
│       ├── harness.h         # the driver both suites share: slots, upload, parity, bound, totals
│       ├── harness_selfcheck.cu  # the two-argument, two-output path, on a fixture
│       ├── run.bat           # Windows: plain check (both word sizes), or --ftz
│       └── run.sh            # Linux/WSL: the same two modes, consumer host flags
├── tools/
│   ├── check_release.py      # VERSION, CMake, README tag and CHANGELOG agree, plus the counts
│   ├── measure_bounds.cpp    # runs the float32 library, writes data/error-bounds.json
│   ├── measure_bounds_fp64.cpp    # the same for fp64, writes data/error-bounds-fp64.json
│   ├── measurement.h         # the statistics of one golden file (float32)
│   ├── measurement64.h       # the same on binary64 and 64-bit distances
│   ├── measurement_env.h     # the machine identity both tools write into their JSON
│   ├── reference_csv.h       # the only reader of schema 2 and schema 3
│   ├── ftz_report.py         # joins the two runs and their dumps into data/ftz-comparison.*
│   ├── gen_table.py          # JSON -> tables.h, tables64.h and docs/error-tables.md
│   └── local-ci.bat          # configure, build and ctest with the local MSVC, one command
├── experiments/find_toolchain.bat
├── .github/workflows/ci.yml
├── CMakeLists.txt
├── .clang-format  .editorconfig  .gitattributes  .gitignore
├── README.md  CHANGELOG.md  CONTRIBUTING.md  LICENSE  THIRD_PARTY_NOTICES.md  VERSION
```

## License

MIT — see [LICENSE](LICENSE). The build and test dependencies keep their own licences, listed one
by one in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

NVIDIA, CUDA, GeForce and Tesla are trademarks or registered trademarks of NVIDIA Corporation;
Intel and oneTBB of Intel Corporation; AMD of Advanced Micro Devices, Inc.; GoogleTest of
Google LLC; alpaka is a project of the alpaka-group. These names are used only to describe what
the code builds against or was measured on, and nothing here implies endorsement or affiliation.
