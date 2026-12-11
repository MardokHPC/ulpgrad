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

`ulpgrad` is a header-only C++17 library of approximate `float32` math functions. One header compiles
on the CPU and on the GPU, it has no link dependencies, and the accuracy claim is a test rather than
a sentence in a README.

> **Status: v0.5.0.** `exp`, `exp2` and `expm1` are in `ulpgrad/exp.h`, `rsqrt` in `ulpgrad/rsqrt.h`, `log`, `log2`, `log1p` in
> `ulpgrad/log.h`, `tanh` in `ulpgrad/tanh.h`, `sigmoid` and `silu` in `ulpgrad/sigmoid.h` and
> `ulpgrad/silu.h`, the tanh-approximation GELU in `ulpgrad/gelu.h`, `erf` with its complement
> `erfc` in `ulpgrad/erf.h`, `sin`, `cos` and `sincos` in `ulpgrad/trig.h`, `atan2`, `asin`
> and `acos` in `ulpgrad/inverse_trig.h`, and `hypot` in `ulpgrad/hypot.h`, with the declared bounds
> in `ulpgrad/tables.h` and the table in [`docs/error-tables.md`](docs/error-tables.md), both
> generated from one measurement against a committed golden reference.
>
> A `float64` line is opt-in and separate: `ulpgrad::fp64::exp` and `ulpgrad::fp64::log` in
> `ulpgrad/fp64/`, with their own golden reference, their own measurement and `fp64/tables64.h`. No
> `float32` header includes it. See [the FP64 line](#fp64-line-opt-in).

## When to use it

| You want | Use |
|---|---|
| IEEE correctness and published derivations, GPU only | `expf` / `logf` from libdevice |
| Maximum speed, error that grows with the argument | `__expf` (`2 + floor(1.16·\|x\|)` ULP, up to 57 in `[32, 64)`) |
| **A bound that still holds under `-ftz=true` where libdevice's `expf` does not, identical on CPU and GPU** | **ulpgrad** |
| Correctly rounded (0.5 ULP) everywhere | `double` + cast, or MPFR on the CPU |
| A complete vectorised CPU/GPU math library | SLEEF / LLVM libmvec |

`ulpgrad` does not try to replace libdevice. It fills the gap between "`__expf` in a hot loop and no
idea what it costs you" and "adopt an entire math library for two functions": a small header with a
bound you can state in a review, that CI refuses to let drift, and that survives `-ftz=true` — which
is where `libdevice`'s own `expf` does not.

`silu` sits next to `sigmoid` because it is thin (`x*sigmoid(x)`); `gelu_tanh` has a header of its
own because it is not: the tanh approximation's argument needs a hi+lo pair to stay inside its bound.
`softmax` needs no function at all — per element it is `exp2((x - max) * log2 e)`, built from `exp2`
with the max subtraction left to the caller and the one multiply by `log2 e` as the only extra
rounding.

## Prerequisites

| Requirement | Detail |
|---|---|
| Compiler | C++17: MSVC 2019+, GCC 9+, Clang 10+ |
| Build system | CMake 3.18+ |
| GPU (optional) | CUDA 11.8+ on Linux; **CUDA 12.4+ on Windows**, because MSVC 14.44's STL headers refuse older CUDA with `STL1002` and `--allow-unsupported-compiler` does not bypass a guard that lives in the STL. The tests never need a GPU |
| Dependencies | none at link time; GoogleTest is fetched only when `ULPGRAD_BUILD_TESTS=ON` |
| alpaka adapter (optional) | C++20, CMake 3.25+, CUDA 12.4+ for the GPU half; `ULPGRAD_BUILD_ALPAKA` is `OFF` by default and the core needs none of it — see [`docs/alpaka.md`](docs/alpaka.md) |

## Quickstart

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DULPGRAD_BUILD_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

## Minimal example

```cpp
#include <ulpgrad/erf.h>
#include <ulpgrad/exp.h>
#include <ulpgrad/gelu.h>
#include <ulpgrad/log.h>
#include <ulpgrad/rsqrt.h>
#include <ulpgrad/sigmoid.h>
#include <ulpgrad/silu.h>
#include <ulpgrad/tanh.h>

float y = ulpgrad::exp(x);      // one function, one bound: 1 ULP flat, host and device
float z = ulpgrad::exp2(k);     // the binary one: reduction is exact, so the same bound for less work
float m = ulpgrad::expm1(x);    // e^x - 1 without the cancellation: 1e-30 comes back exact
float r = ulpgrad::rsqrt(x);    // no division, no SFU: three Newton steps on an even exponent
float l = ulpgrad::log1p(x);    // the one to use for log(1 + x): 1e-30 comes back exact
float t = ulpgrad::tanh(x);     // polynomial below 0.5, one exp2 and one division above it
float s = ulpgrad::sigmoid(x);  // 1/(1+e^-x): two branches, so the negative tail never overflows
float u = ulpgrad::silu(x);     // x*sigmoid(x), the tail scaled once so its subnormal stays tight
float g = ulpgrad::gelu_tanh(x);  // the tanh approximation: hi+lo argument, 4 ULP worst
float e = ulpgrad::erf(x);      // 2 ULP, odd, and +-0 in gives +-0 out
float c = ulpgrad::erfc(x);     // its own fits: `1 - erf` would cancel eight bits at x = 2
```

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
    GIT_TAG v0.5.0)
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

## API reference

| Header | Symbols | Status |
|---|---|---|
| `ulpgrad/config.h` | `ULPGRAD_HD`, `ULPGRAD_FMA`, `ULPGRAD_FORCE_INLINE` | done |
| `ulpgrad/detail/bits.h` | `ulp_distance`, `scale_by_pow2`, the FTZ hoist/multiply/divide, bit casts | done |
| `ulpgrad/detail/coefficients.h` | minimax coefficients, hex pattern next to each | generated |
| `ulpgrad/tables.h` | `exp_max_ulp`, `exp2_max_ulp`, `expm1_max_ulp`, `erf_max_ulp`, `erfc_max_ulp`, `gelu_tanh_max_ulp`, `hypot_max_ulp`, `rsqrt_max_ulp`, `log_max_ulp`, `log2_max_ulp`, `log1p_max_ulp`, `tanh_max_ulp`, `sigmoid_max_ulp`, `silu_max_ulp`, `sin_max_ulp`, `cos_max_ulp`, `sincos_out0_max_ulp`, `sincos_out1_max_ulp`, `acos_max_ulp`, `asin_max_ulp`, `atan2_max_ulp`, per-bucket `ErrorBound` rows | generated |
| `ulpgrad/erf.h` | `erf`, `erfc` — one header, one fit per range, `erfc` never as `1 - erf` | done |
| `ulpgrad/exp.h` | `exp`, `exp2`, `expm1` | done |
| `ulpgrad/gelu.h` | `gelu_tanh` — the tanh approximation, argument as hi+lo | done |
| `ulpgrad/hypot.h` | `hypot` — the larger magnitude factored out as `a·sqrt(1+(b/a)^2)`, ratio and product on the bits so neither overflows nor underflows | done |
| `ulpgrad/inverse_trig.h` | `atan2`, `asin`, `acos` — one atan core, a half-angle reduction above 0.5, constants as hi+lo | done |
| `ulpgrad/log.h` | `log`, `log2`, `log1p` — one reduction, one atanh series, two fits | done |
| `ulpgrad/rsqrt.h` | `rsqrt` (bit-trick estimate + three Newton steps, no SFU) | done |
| `ulpgrad/tanh.h` | `tanh` — odd polynomial below 0.5, `(u-1)/(u+1)` above | done |
| `ulpgrad/trig.h` | `sin`, `cos`, `sincos` — compensated Cody-Waite below `2^24`, Payne-Hanek above, one polynomial pair | done |
| `ulpgrad/sigmoid.h` | `sigmoid` — `1/(1+e^-x)`, two branches so the tail does not overflow | done |
| `ulpgrad/silu.h` | `silu` — `x·sigmoid(x)`, the tail scaled once so the subnormal stays tight | done |
| `ulpgrad/detail/poly.h` | FMA-only polynomial evaluation | not built: a 7-line Horner chain in each function beats a header |
| `ulpgrad/pow.h` | `pow`, with the full IEEE special-case table | not built: the one function left in the declared scope, and its table is a milestone of its own |
| `ulpgrad/fp64/detail/fp64_bits.h` | 64-bit bit casts, `monotone_key64` and `ulp_distance64` (unsigned), `scale_by_pow2` | done, opt-in |
| `ulpgrad/fp64/detail/coefficients64.h` | binary64 coefficients and the two `exp` thresholds, hex pattern next to each | generated |
| `ulpgrad/fp64/tables64.h` | `fp64::exp_max_ulp`, `fp64::log_max_ulp`, per-bucket `fp64::ErrorBound` rows | generated |
| `ulpgrad/fp64/exp.h` | `fp64::exp` — exact Cody-Waite reduction, degree-12 fit of `expm1(r)/r`, one fma for the leading term | done, opt-in |
| `ulpgrad/fp64/log.h` | `fp64::log` — one reduction, the atanh series, and the quotient's and denominator's residuals paid back in one correction | done, opt-in |
| `ulpgrad/fp64/pow.h` | `fp64::pow` | not built: the special-case table is bigger than the function, and it is out of M10 |

## Error table

The shipped table is [`docs/error-tables.md`](docs/error-tables.md), generated from
`data/error-bounds.json` and `data/error-bounds-gcc.json`, which are real runs of the headers in this
repository against the golden reference in `data/reference/`. `ulpgrad::exp_max_ulp`,
`ulpgrad::exp2_max_ulp` and `ulpgrad::rsqrt_max_ulp` in `include/ulpgrad/tables.h` are that same
number -- the maximum over the two compilers -- and `tests/test_table_freshness.cpp` fails if the
header and either measurement disagree. That file is the only table: this README does not repeat
it, so a per-function number has exactly one owner.

Side by side with the incumbent (`libdevice` figures are the ones NVIDIA documents in the CUDA Math
API for each function; check them against your toolkit's table, they are not measured here):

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
| `atan2` | 2 | 2 | equal |
| `hypot` | 2 | 3 | better |
| `log` | 1 | 1 | equal |
| `log2` | 1 | 1 | equal |
| `log1p` | 1 | 1 | equal |
| `tanh` | 2 | 2 | equal |

Nine better, seven equal, none worse. And every function keeps its bound under `-ftz=true`: the same
headers compiled with the flag and without agree **bit for bit** on all 193,441 golden points and on
**every float32 subnormal argument** — 16,777,216 points per one-argument function — plus
402,653,184 two-argument pairs that put every subnormal in either position of `atan2` and `hypot`, on
both measured pairs, GCC 15.2.0 with nvcc 12.4.131 in WSL2 and MSVC 14.44 with nvcc 12.6.20 on
Windows. The per-function table from before the fix, the one recipe behind it and the two mutation
controls are in [`docs/ftz.md`](docs/ftz.md).
For scale, the documented figure for `libdevice expf` under `-ftz=true` is not a number at all:
8,388,582 ULP measured on the M0 sample, because FTZ flushes the subnormal results.

`rsqrt` is the one function whose bound is not a sample: the reduction maps every input to a
mantissa in `[1, 4)` and the final scaling is an exact exponent-field move, so the error was
enumerated over all `2^24` mantissas — 16,777,216 points, max 1 ULP, 87.01 % exactly rounded. The
golden row above is the same claim measured through the committed reference, specials included.

`log`, `log2` and `log1p` are 1 ULP, and one of the three sources that used to cost the logs a second
ULP is gone. The series argument `s = (m-1)/(m+1)` has an exact numerator and a **rounded**
denominator; its residual is the two-sum leftover of that very addition, so `log(m)` pays back
`-t*d_lo/(2m)` into the series correction with a degree-2 reciprocal — four operations, no second
division. What is left is the division's own half ULP, which a compensated quotient would recover, and
the rounding at the result's scale. Measured: at most 1 ULP in every bucket, and `log` went from
93.44 % to 94.47 % exactly rounded, `log2` from 92.50 % to 93.84 %.

`expm1` is 1 ULP because it never forms `e^x` and subtracts one: the result is
`(2^k - 1) + 2^k·r·Q(r)`, a single fma over the reduction's own tail, so the near-zero arguments
stay exact instead of cancelling. Measured: 1 ULP in every bucket, 92.21 % exactly rounded.

`tanh` declares 2 ULP, for a different reason, and its worst input in the table names it:
`x = -0.5068`, one ULP above the branch. Above the threshold `tanh` is built on this library's
`exp2`, and `tanh` keeps `(1-t^2)/2` of the exponential's 1 ULP — 0.39 at that point — on top of
its own division rounding. The polynomial branch measures 1 ULP on its own. A 1 ULP `tanh` needs a
compensated exponential, not a better polynomial.

`gelu_tanh` declares 4 ULP, and the bucket table says where it is spent. The approximation is
`x*sigma(t)` with `t = 2*sqrt(2/pi)*(x + 0.044715*x^3)`, and in the negative tail
`dg/g = (1-sigma)*dt = dt`: the **absolute** error of `t` becomes the relative error of the result.
One float32 `t` therefore costs `|t|*2^-24` per rounding — 228 ULP at `t ~ -88`, measured over
every float32 of `[-16, -0.5)` — which is why the header carries `t` as `t_hi + t_lo` and folds `t_lo` into
the exponential's factor with one fma. That removes the argument error: the folded tail, every
float32 from the cut down, measures 2 ULP. What is left is the exponential. Above the cut
`x/(1+e^-t)` transmits the 1 ULP of `exp_times` with weight `1-sigma = 1`, so that side reaches
3 ULP, and 4 in the three patterns just above the cut (1,065 of the 41.9 million floats on the
negative side are above 2). Those patterns are in the golden sample. Getting below that needs a
compensated exponential, exactly as a 1 ULP `tanh` does. Every free product is an `ULPGRAD_FMA`
with a zero addend: without that, nvcc contracts one of them into a residual sum and the
compensation dies on the device while the host keeps it.

`erf` and `erfc` are 2 and 3 ULP, and the distance between those two numbers is the design. They are
two sets of fits, not one function and its complement: at `x = 2`, `erfc` computed as `1 - erf`
cancels eight bits, so a 1 ULP `erf` lands as roughly a hundred ULP of a value of 0.0047. `erfc`
therefore has its own polynomial per range — `[0, 1/2)` and `[1/2, 1)` directly in `x`, `[1, 2)` and
`[2, 4)` as `e^{-x^2}·F(x)`, and `[4, 10.05)` as `x·e^{x^2}·erfc(x)` fitted in `1/x^2` and divided by
`x`. `erf` is `x·P(x^2)` below 1 and `1 - erfc(x)` above it, where that complement *is* safe: there
the absolute error of `erfc` is at most its own value, 0.157, against a result of at least 0.843, so
it costs a fraction of a ULP instead of hundreds.

The tail is the second trap, and it is the one `gelu_tanh` taught. `d(e^{-x^2})/e = -d(x^2)`, so one
float32 `x^2` at `x = 10` — ULP 7.6e-6 — is 64 ULP of the result, in the range where that result is
subnormal. `x^2` is carried as hi+lo and the low part is folded into the factor the exponential
carries, exactly as `gelu.h` folds `t_lo`, so the subnormal grid is rounded once and the factor is
rounded in before the power of two. Two more things came out of the measurement rather than out of
the plan: the polynomial variables are centred (`x - 3` on `[2, 4)`, an exact subtraction), because a
degree-12 monomial fit in `x` over that range has coefficients of order 1e5 and rendering them to
float32 alone measured **885 ULP**; and the tail's constant is pinned to `float32(1/sqrt(pi))` with
the fit carried by the residual, because a free constant pays its own rendering error — 0.8 ULP — on
every point of the range. With both, the worst bucket of `erfc` is 3 ULP, and it is the tail.

`sin`, `cos` and `sincos` are 1 ULP, and the polynomial is not what buys it. The reduction is. `x -
q·(pi/2)` is the hard part of a sine: for a float32 argument the fractional part can be as small as
`2^-25`, and an operation that rounds an intermediate of size `q·2^-24` is invisible against a
result of 0.5 and enormous against a result of `2^-25` — both are real inputs. The first design, a
three-term Cody-Waite in the usual `x - q·p0 - q·p1 - q·p2` form, measured **18,351 ULP** at
`x = 105032.867` in the scratch model of this session, and the shape of the failure is the lesson,
not the number. The header therefore carries the reduction as a pair: every product with `q` is an
exact two-product, every subtraction keeps its residual, and the last two lines fold those residuals
back in. The quotient itself is rounded from two words of `2/pi`, because one float32 product at
`|q| = 2^23` is off by a whole unit, and a wrong `q` leaves `r` near `3·pi/4`, where no polynomial
fitted on `pi/4` is accurate.

Above `|x| = 2^24` the quotient no longer fits in a float32 significand and the bits of `2/pi` do the
multiplication: the Payne-Hanek stage multiplies the 24-bit significand by 224 bits of `2/pi`, so
`x·2/pi` is known to `2^-96` over the whole range, and the fraction below the point is taken to 64
bits and normalised — that is what keeps a small `r` small. The boundary is a measured choice, not a
declared one: the golden sample walks the float32 nearest `n·(pi/2)` in every binade, both sides of
`2^24` and of the small-argument guard at `2^-13`, and the device check runs the same points.

The golden reference is the one place where 40 digits are not enough. The reduction of the reference
has to know `1/pi` to the argument's exponent plus the 24 bits of the result, and the float32
argument reaches `2^128`: `sin`, `cos` and `sincos` are written at 70 digits (about 232 bits) and
every large point was recomputed at 140 digits before committing them — the float32 words agree.

The polynomials are a pair fitted on `|r| <= 0.883`, a hair past `pi/4` because a quotient at a
half-integer may round to either neighbour: `sin(r) = r + r·z·S(z)` and `cos(r) = 1 + z·C(z)` in
`z = r^2`, so the fit models the 10 % (sine) and 30 % (cosine) of the result the correction carries,
and its roundings are damped by that much. `sincos` is the first two-output entry of the measurement
and of the golden format: one reduction, both polynomials, and its two outputs are bit-identical to
`sin` and `cos` on every golden point, which the suite checks. FTZ changes no bit: below `2^-13` the
guard returns the argument itself and `1` without an fp32 operation, and the `r` pair is never
subnormal where the polynomials see it.

`atan2`, `asin` and `acos` are 2, 2 and 1 ULP, and `atan2` is the first row whose argument is a pair.
`atan2(y, x)` is the angle of the point `(x, y)`: the ratio `min(|y|,|x|) / max(|y|,|x|)` is formed
once, through the same FTZ hoist as the rest of the library (`ratio_in_unit`), and `atan` of it is
`t·P(t²)` only below `tan(pi/8)`; above it the identity `atan(t) = pi/4 + atan((t-1)/(t+1))` folds
the argument back under the split, which is what keeps the polynomial short and its coefficient
renderings off the last point. The quadrant is decided before any arithmetic, on the bit patterns:
`-ftz=true` flushes the operand of a float compare, so `|y| <= |x|` on two subnormal magnitudes would
compare `0 <= 0`. The signed zeros are values, not limits — `atan2(-0, -0)` is `-pi`, `atan2(-0, +0)`
is `-0` — and they are a table in `tests/test_inverse_trig.cpp`, not a comment. `pi`, `pi/2` and
`pi/4` are carried as `hi + lo` pairs: an angle near an axis is the constant minus a small
correction, and one float32 of `pi` puts its own half ULP into every such result.

`asin` and `acos` split at `0.5`: below it the polynomial runs on `|x| <= 0.5`, above it
`s = sqrt((1-|x|)/2)` brings the argument back into that interval and the answer is `pi/2 - 2·asin(s)`
for `asin`, `2·asin(s)` or `pi - 2·asin(s)` for `acos`. This is the form that keeps the *relative*
error bounded where the derivative is unbounded: the subtraction `1-|x|` is exact by Sterbenz, the
square root is correctly rounded, and the factor of two is exact; `acos` never uses `pi/2 - asin`
near 1, where that subtraction would cancel. The golden sample walks `1 - 2^-k` for every `k`, and
the values just outside `[-1, 1]`, where the contract is the canonical quiet NaN.

`hypot` is 2 ULP and it is the second row whose argument is a pair. `x²+y²` is never formed: the
larger magnitude comes out as a factor and the answer is `a·sqrt(1+(b/a)^2)`, so the intermediate is
bounded by `[1, 2)` and by `sqrt(2)` no matter where the arguments sit. Both steps that could flush
or overflow go through the bits: the ratio `b/a` through `ratio_in_unit` (it can be subnormal when the
arguments are far apart), the product through `multiply_scaled` (the result can be subnormal when both
arguments are), and the ordering `|x| >= |y|` and the `2^-24` guard on the ratio are comparisons on
the patterns, because `-ftz=true` flushes a subnormal operand of a float compare. Below a ratio of
`2^-24` the guard returns the larger magnitude: `(b/a)^2` is then under half an ulp of 1 and the
square root cannot move the answer. The special cases are the standard's, and the order matters:
an infinite argument makes the result `+inf` **before** a NaN is looked at (IEEE 754-2019 9.2), which
is the one place in the library where a payload does not win — `hypot(inf, NaN)` is `inf`.

The worst inputs are ordinary points, not boundaries: `acos` at `-0.13927181` (1 ULP), `asin` at
`-0.53761470` (2 ULP, just above the split), `atan2` at `(2.405e15, 5.358e15)` — a ratio of 0.4489,
just above `tan(pi/8)`, where the `pi/4` fold and the polynomial roundings add up (2 ULP), `hypot` at
`(-9.47e20, -4.53e21)` — a ratio of 0.209. No bucket grows with the argument.

That is the measurement a consumer runs. The larger sample below is the M0 spike that justified the
design, on 1,009,863 points against the same kind of reference, on the host and on an RTX 2060 SUPER
(sm_75). Method, per-bucket breakdown and reproduction commands:
[`experiments/m0_exp/REPORT.md`](experiments/m0_exp/REPORT.md) and
[`experiments/m0_gpu/REPORT.md`](experiments/m0_gpu/REPORT.md).

| Function | Domain | Max ULP, `-ftz=false` | Max ULP, `-ftz=true` | Exactly rounded |
|---|---|---|---|---|
| `exp` | `[-30, 30]` plus structural and border points | **1** | **1** | 93.94 % |
| `libdevice expf` | same sample | 2 | **8,388,582** | 69.89 % |
| `__expf` | same sample | 63 | **8,388,518** | 13.87 % |

Two things in that table are the whole project:

- **The bound is flat.** Every bucket of `|x|`, from `2^-24` to the overflow edge, sits at 1 ULP.
  `__expf` walks 2, 3, 4, 7, 14, 28, 57 as `|x|` doubles. This is the property being sold.
- **It survives the FTZ flag.** `-ftz=true` flushes subnormal results, and both
  `libdevice expf` and `__expf` collapse to 8.4×10⁶ ULP at `x ≈ -87.34`. `ulpgrad` does not, because
  the final scaling is built on integer bit operations instead of a `mul.f32` that FTZ can flush.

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
| `fp64::exp` | **1** | 95.73 % | `0xBFC3310729DA03DC` (-0.1466) | `exp` documented at 2, better |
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
  was 1e-11 and the rendered polynomial measured 885 ULP: the fit was fine, the *basis* was not,
  because a degree-12 monomial in `x` over `[2, 4)` has coefficients of order 1e5 and float32 keeps
  seven digits. Centring the variable on the range (`x - 3`, an exact subtraction) and pinning the
  one constant that dominates (`1/sqrt(pi)` in the tail, with the fit carried by the residual) is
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

- **19 host suites, 189 cases**, runnable without a GPU in well under a second.
- **A device check that compiles the real headers** (`tests/device/exp_smoke.cu`) and answers two
  questions separately on **every point of the twenty golden files** — 193,441 points, 20
  functions, 3,454,679 comparisons. *Parity*: the device result equals the host result bit for bit,
  so a differing bit fails the build. *Bound*: the device result stays within the number declared in
  `tables.h`, measured against the same mpmath reference the host suite uses. NaN patterns are
  compared bit for bit, never on the ULP metric. `atan2` and `hypot` run on their two columns; the
  kernel is told the file's arity, so it never reads a column that was not uploaded. It exits 77
  without a GPU, so CI compiles it anywhere, and the reference directory is a command-line argument
  rather than a compiled-in path.
- **A second device check for the fp64 line** (`tests/device/fp64_smoke.cu`): its own translation
  unit, because two binary64 functions compile slower and use more registers than the twenty float32
  ones, and the line is opt-in. Same two questions: host against device bit for bit, and the device
  against the 70-digit reference, on all 54,202 points of both files — 108,404 parity comparisons,
  0 mismatches, 1 ULP on `exp` and `log` against a declared 1. `run.bat` and `run.sh` run it after
  the float32 check; it exits 77 without a GPU.
- **A device check for FTZ** (`tests/device/ftz_check.cu`): the same headers compiled `-ftz=false`
  and `-ftz=true` in one process, compared bit for bit on the golden sample and on every float32
  subnormal argument, with the declared bound checked under `-ftz=true`; `atan2` and `hypot` get a
  two-argument block each, every subnormal against six companions in both positions — 402,653,184
  pairs. Run it with `tests\device\run.bat --ftz` or `bash tests/device/run.sh --ftz`; it exits 1 on
  a single differing bit, 77 without a GPU. Two fixes reverted in a scratch copy fail this check
  while the plain one still passes, which is the mutation control in [`docs/ftz.md`](docs/ftz.md).
- Warnings are fatal everywhere: `-Wall -Wextra -Wpedantic -Werror` for GCC/Clang, `/W4 /WX` for MSVC.
- CI builds and runs the host suites on Ubuntu 22.04 (GCC) and Windows 2022 (MSVC), and compiles the
  device check on Ubuntu.
- **The declared bound is a test.** `tests/test_exp.cpp` reads the committed golden reference and fails
  if the measured maximum exceeds the number in `tables.h`; `tests/test_table_freshness.cpp` fails if
  the header and either committed measurement disagree. Editing any of them by hand breaks the build.
  The same pair exists for fp64 (`tests/test_fp64_exp.cpp`, `tests/test_fp64_log.cpp`,
  `tests/test_fp64_table_freshness.cpp`), against `fp64/tables64.h` and the two
  `error-bounds-fp64*.json` files.
- **The declared bound is per compiler, and the table carries the maximum.** `data/error-bounds.json`
  is the MSVC 35229 measurement on Windows x64; `data/error-bounds-gcc.json` is GCC 15.2.0 on Linux
  x64, built with the flags the consumer model uses (`-O3 -march=native -ffp-contract=off`). `tables.h`
  holds the maximum of the two, per function and per bucket, so a consumer is never promised a number
  that holds only on the compiler we happened to run. On the committed sample the two agree at every
  point, which is a measurement and not the mechanism: adding a compiler means committing its
  measurement next to these two and re-deriving the table from the maximum. The fp64 pair is folded
  the same way, from `data/error-bounds-fp64.json` and `data/error-bounds-fp64-gcc.json`.
- The reference is a correctly rounded round-to-nearest-even computation in 40-digit `mpmath` (70 for
  `sin`, `cos`, `sincos`, `atan2`, `asin`, `acos` and `hypot`: angles near an axis are a constant minus
  a small correction, a sum of two squares has to be exact before it is rooted, and 40 digits leave
  the reference's own rounding visible; 70 for the fp64 line, whose arguments reach 10³⁰⁸), with an
  explicit single rounding to `float32` — or to `binary64` for fp64 — not a cast through a wider type,
  which would double round.
- Everything is regenerable from committed scripts: `experiments/m0_exp/run.bat`,
  `experiments/m0_gpu/run.bat`, `experiments/m3_fit/` (both word sizes),
  `experiments/m10_fp64/`, `tools/gen_table.py`.

## Limitations

- **The bound is measured, not proven.** `1 ULP` holds on 1,009,863 sample points, roughly one point
  every 6e-5 in the reduced argument. A pathological input sitting on a rounding tie could still reach
  2 ULP. Nothing here is an exhaustive verification, and the README will never claim otherwise.
- **`float32` is the product; `float64` is an opt-in appendix with two functions.** `exp` and `log`
  are shipped in `ulpgrad/fp64/`, 1 ULP each against a 70-digit golden reference, and nothing else:
  no `pow`, no `expm1`, no `log1p`, no vectors, and no alpaka adapter for the line (the adapter
  covers the six `float32` functors only). The bounds live in `fp64/tables64.h`, so the two claims
  never share a row. No `half`, no vector types.
- **`erfc` is 3 ULP in the tail, 1 to 2 everywhere else.** The decomposition is measured: two
  roundings build the factor (`P/x` and the `e^{-x^2·lo}` fold) and the exponential spends its own
  ULP, so the tail adds up to three of them. Getting to 2 would need a compensated exponential —
  `exp.h`, and every function built on it remeasured — not a better polynomial; the polynomial is
  already a rounding.
- **The CPU is not where this wins.** Platform `expf` already achieves 1 ULP on this sample and is
  faster. The product is the flat bound, the identical result on both targets, and, for `exp` and
  `exp2`, a bound that holds under `-ftz=true` where libdevice's own `expf` does not.
- **It is not faster than `__expf`, and it will not be.** Two SFU instructions cannot be beaten by a
  polynomial. If your kernel is arithmetic-bound on `exp`, `__expf` with 63 ULP is the honest choice.
- **`log`, `log2` and `log1p` are 1 ULP, not 0.5.** The honest reason is in `## Error table`: the
  atanh series argument is a correctly rounded division, and its own half ULP is not recovered —
  doing so needs a compensated quotient, i.e. a second division in the hottest function of the
  header. The other half ULP, the one the rounded denominator used to cost, is recovered and paid
  back for four operations.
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
  `2^-13` and `2^24` — plus the device parity on every point of all twenty golden files. It is not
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
- **Nothing is exhaustive.** The sample is stratified, not complete; the only exhaustive parts are the
  `rsqrt` mantissa sweep, the subnormal-input sweep behind the FTZ claim, the reasoning about the
  `2^-126` boundary, and the exhaustive sweep of `[-16, -0.5)` that located `gelu_tanh`'s worst
  points — those patterns are in the golden sample, and the bound is still measured on the sample,
  never on the sweep. A different GPU, a different CUDA version or a different compiler may move the
  numbers, and the harness exists so that finding out costs one command instead of an argument.

## Repository structure

```text
ulpgrad/
├── include/ulpgrad/
│   ├── alpaka/
│   │   └── math_impl.h       # opt-in alpaka 3 math implementation, C++20
│   ├── config.h              # ULPGRAD_HD, ULPGRAD_FMA, ULPGRAD_FMA64, ULPGRAD_FORCE_INLINE
│   ├── erf.h                 # erf, erfc, one fit per range
│   ├── exp.h                 # exp, exp2, expm1, exp_times (detail)
│   ├── fp64/
│   │   ├── exp.h             # fp64::exp, opt-in: exact reduction, degree-12 fit
│   │   ├── log.h             # fp64::log, opt-in: atanh series with one correction
│   │   ├── tables64.h        # generated: declared fp64 bounds, readable from code
│   │   └── detail/
│   │       ├── coefficients64.h  # generated: binary64 coefficients and thresholds
│   │       └── fp64_bits.h   # 64-bit key and distance (unsigned), bit casts, scale_by_pow2
│   ├── gelu.h                # gelu_tanh, the tanh approximation
│   ├── hypot.h               # hypot, both ends of the range in one formula
│   ├── inverse_trig.h        # atan2, asin, acos
│   ├── log.h                 # log, log2, log1p
│   ├── rsqrt.h               # rsqrt
│   ├── sigmoid.h             # sigmoid
│   ├── silu.h                # silu
│   ├── tables.h              # generated: declared bounds, readable from code
│   ├── tanh.h                # tanh
│   ├── trig.h                # sin, cos, sincos, two-stage reduction
│   └── detail/
│       ├── bits.h            # ulp_distance, scale_by_pow2, bit casts, significant_bits
│       └── coefficients.h    # generated: minimax coefficients
├── cmake/
│   └── ulpgrad-config.cmake.in
├── data/
│   ├── error-bounds.json     # generated: the MSVC float32 measurement the table is built from
│   ├── error-bounds-gcc.json # generated: the GCC float32 measurement, same sample
│   ├── error-bounds-fp64.json     # generated: the fp64 measurement (MSVC)
│   ├── error-bounds-fp64-gcc.json # generated: the fp64 measurement (GCC)
│   ├── reference/            # golden float32 reference: one CSV per function
│   └── reference64/          # golden binary64 reference: one CSV per fp64 function
├── docs/
│   ├── alpaka.md             # alpaka 3 adapter: pin, flags, the run and its output
│   ├── compiler-parity.md    # GCC x nvcc: the parity run and the product audit
│   ├── error-tables.md       # generated: the table a human reads, both word sizes
│   ├── fp64.md               # the fp64 line: keys, method, limits, reproduction
│   └── ftz.md                # -ftz=true: the measurement, the recipe, the test
├── examples/
│   ├── alpaka/               # the adapter's example: `exp` and `log`, bits printed
│   └── cuda/
│       ├── gelu.cu           # one kernel, a double reference, the max ULP printed
│       └── run.bat           # Windows: build it and run it on the local card
├── experiments/
│   ├── m0_exp/               # host measurement: fit, reference, harness, report
│   ├── m0_gpu/               # device measurement: throughput, ULP, parity, SASS, report
│   ├── m3_fit/               # the golden reference for both word sizes, exp2 fit
│   ├── m4_transcendental/    # coefficient and magic-constant search for rsqrt and the logs
│   └── m10_fp64/             # binary64 coefficients, thresholds, and the design emulator
├── tests/
│   ├── test_main.cpp
│   ├── test_config.cpp
│   ├── test_bits.cpp
│   ├── test_exp.cpp
│   ├── test_erf.cpp
│   ├── test_log.cpp
│   ├── test_rsqrt.cpp
│   ├── test_tanh.cpp
│   ├── test_trig.cpp
│   ├── test_inverse_trig.cpp
│   ├── test_hypot.cpp
│   ├── test_gelu.cpp
│   ├── test_sigmoid_silu.cpp
│   ├── test_special_cases.cpp
│   ├── test_table_freshness.cpp
│   ├── test_fp64_bits.cpp    # keys, distances, scaling
│   ├── test_fp64_exp.cpp     # golden bound and the two thresholds
│   ├── test_fp64_log.cpp     # golden bound, the branch, the subnormal reduction
│   ├── test_fp64_table_freshness.cpp
│   ├── error_bounds_json.h   # one scanner for both freshness suites
│   └── device/
│       ├── exp_smoke.cu      # compiles the real float32 headers for sm_75, golden parity + bound
│       ├── fp64_smoke.cu     # the same for the two binary64 functions, own translation unit
│       ├── ftz_check.cu      # -ftz=true against -ftz=false, golden sample + subnormal sweep
│       ├── ftz_kernel.h      # the table, included by the two device halves
│       ├── ftz_off.cu        # the table compiled -ftz=false
│       ├── ftz_on.cu         # the table compiled -ftz=true
│       ├── run.bat           # Windows: plain check (both word sizes), or --ftz
│       └── run.sh            # Linux/WSL: the same two modes, consumer host flags
├── tools/
│   ├── measure_bounds.cpp    # runs the float32 library, writes data/error-bounds.json
│   ├── measure_bounds_fp64.cpp    # the same for fp64, writes data/error-bounds-fp64.json
│   ├── measurement.h         # the statistics of one golden file (float32)
│   ├── measurement64.h       # the same on binary64 and 64-bit distances
│   ├── measurement_env.h     # the machine identity both tools write into their JSON
│   ├── reference_csv.h       # the only reader of schema 2 and schema 3
│   └── gen_table.py          # JSON -> tables.h, tables64.h and docs/error-tables.md
├── experiments/find_toolchain.bat
├── .github/workflows/ci.yml
├── CMakeLists.txt
├── README.md  CHANGELOG.md  CONTRIBUTING.md  LICENSE
```

## License

MIT — see [LICENSE](LICENSE).
