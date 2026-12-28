# ulpgrad

[![CI](https://github.com/MardokHPC/ulpgrad/actions/workflows/ci.yml/badge.svg)](https://github.com/MardokHPC/ulpgrad/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/MardokHPC/ulpgrad)](https://github.com/MardokHPC/ulpgrad/releases)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-blue.svg)](#build-and-test)
[![Header-only](https://img.shields.io/badge/header--only-yes-brightgreen.svg)](#integration)

`ulpgrad` is a header-only C++17 library of approximate `float32` math functions — forty-seven
of them — plus a `ulpgrad::complex` float32 layer (twenty-six functions and seven operators) that
compiles unchanged for the CPU and for CUDA device code. One header per function family, no link
dependencies, and no CUDA header in `include/`.

Every function declares its maximum error in ULP. The bound lives in
[`include/ulpgrad/tables.h`](include/ulpgrad/tables.h), generated from the committed
measurements in `data/error-bounds.json` and `data/error-bounds-gcc.json` against the golden
reference in `data/reference/`, and the tests fail if code, measurement and table disagree.

Status: **v0.12.0**. `float32` is the product; `ulpgrad::fp64` is a separate opt-in
line on `double` with thirty-nine functions (`exp`, `log`, `log2`, `log10`, the roots
`sqrt`, `rsqrt`, `cbrt`, the trig `sin`, `cos`, `sincos`, `tan`, the inverse trig
`atan`, `atan2`, `asin`, `acos`, the hyperbolic `sinh`, `cosh`, `tanh`, the inverse
hyperbolic `asinh`, `acosh`, `atanh`, `erf`, `pow`, the thirteen bit-level service
functions and `fma`, `fmod`, `remainder`) plus the complex layer
(`ulpgrad::fp64::complex`, seven operators, `abs`, `arg`, `conj`, `norm`, `proj`,
`polar` and the twenty analytic functions `exp`, `log`, `log2`, `log10`, `sqrt`,
`rsqrt`, `pow`, `sin`, `cos`, `sincos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`,
`tanh`, `asinh`, `acosh`, `atanh`).

## When to use it

| You want | Use |
|---|---|
| IEEE semantics and published derivations, GPU only | `expf` / `logf` from libdevice |
| Maximum speed, error that grows with the argument | `__expf` and the other fast intrinsics |
| A bound you can state in a review, identical on CPU and GPU, holding under `-ftz=true` | **ulpgrad** |
| Correctly rounded everywhere | `double` and cast, or MPFR on the CPU |
| A complete vectorised math library | SLEEF / LLVM libmvec |

ulpgrad does not replace libdevice. It fills the gap between an intrinsic whose error grows
with the argument and adopting a full math library for a handful of calls: a small header whose
bound is measured, tested and kept under `-ftz=true`. The measured libdevice comparison and the
documented-bound table are in [`docs/ftz.md`](docs/ftz.md).

## Build and test

Requirements: a C++17 compiler and CMake 3.18+. Host tests need no GPU; GoogleTest is fetched
only with `ULPGRAD_BUILD_TESTS=ON`. Device checks need a CUDA toolkit and a GPU, and skip
without one. On Windows with MSVC 2022 use CUDA 12.4+ (older toolkits fail on the STL headers).
The tested compiler and architecture matrix is in [`docs/portability.md`](docs/portability.md).

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DULPGRAD_BUILD_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

On Windows, `tools\local-ci.bat` runs the same steps with the local MSVC, and
`CONTRIBUTING.md` has the `vcvars64` recipe. For the device checks from the repository root:

```bash
bash tests/device/run.sh            # host vs device, then fp64
bash tests/device/run.sh --ftz      # -ftz=false vs -ftz=true
```

```bat
tests\device\run.bat
tests\device\run.bat --ftz
```

## Minimal example

```cpp
// examples/minimal.cpp: the block README.md quotes, compiled by CI on every host job.
#include <cstdio>

#include <ulpgrad/exp.h>
#include <ulpgrad/gelu.h>

int main() {
    const float x = 0.5f;
    std::printf("exp(0.5) = %.9g\ngelu_tanh(0.5) = %.9g\n",
                static_cast<double>(ulpgrad::exp(x)),
                static_cast<double>(ulpgrad::gelu_tanh(x)));
    return 0;
}
```

Compile with `-I include` (or link the CMake target below); there is no source file in the
library. Every public function is `ULPGRAD_HD`, so the same call compiles inside a CUDA kernel:

```cpp
__global__ void gelu_kernel(const float* in, float* out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = ulpgrad::gelu_tanh(in[i]);
    }
}
```

```bash
nvcc -arch=sm_75 -std=c++17 -O2 -I include examples/cuda/gelu.cu -o gelu
./gelu
```

[`examples/all_functions.cpp`](examples/all_functions.cpp) calls every public function in one
file and is built by CI on every host job; [`examples/cuda/gelu.cu`](examples/cuda/gelu.cu) is
the complete kernel program, with a double reference and the maximum ULP printed.

## Integration

The CMake target is `ulpgrad::ulpgrad`, an INTERFACE library adding the include directory and
the C++17 requirement. There is nothing to link.

**add_subdirectory**

```cmake
add_subdirectory(third_party/ulpgrad)
target_link_libraries(my_target PRIVATE ulpgrad::ulpgrad)
```

**FetchContent**

```cmake
include(FetchContent)
FetchContent_Declare(ulpgrad
    GIT_REPOSITORY https://github.com/MardokHPC/ulpgrad.git
    GIT_TAG v0.12.0)
FetchContent_MakeAvailable(ulpgrad)
target_link_libraries(my_target PRIVATE ulpgrad::ulpgrad)
```

**Installed package**

```bash
cmake --install build --prefix /some/prefix
```

```cmake
find_package(ulpgrad CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE ulpgrad::ulpgrad)
```

## Functions and bounds

Declared maximum error per function, the larger of the two committed compiler measurements
(`data/error-bounds.json` MSVC, `data/error-bounds-gcc.json` GCC). Headers live under
`include/`, and the generated bound constants are in
[`include/ulpgrad/tables.h`](include/ulpgrad/tables.h); per-bucket numbers, sample sizes and
the method are in [`docs/error-tables.md`](docs/error-tables.md), and where each bound is spent
is in [`docs/functions.md`](docs/functions.md). `sincos` has one generated bound per output;
the table shows both.

| Function | Header | Max error |
|---|---|---:|
| `abs` | `ulpgrad/sign.h` | 0 ULP |
| `acos` | `ulpgrad/inverse_trig.h` | 1 ULP |
| `acosh` | `ulpgrad/inverse_hyperbolic.h` | 2 ULP |
| `asin` | `ulpgrad/inverse_trig.h` | 2 ULP |
| `asinh` | `ulpgrad/inverse_hyperbolic.h` | 2 ULP |
| `atan` | `ulpgrad/inverse_trig.h` | 2 ULP |
| `atan2` | `ulpgrad/inverse_trig.h` | 2 ULP |
| `atanh` | `ulpgrad/inverse_hyperbolic.h` | 2 ULP |
| `cbrt` | `ulpgrad/roots.h` | 1 ULP |
| `ceil` | `ulpgrad/rounding.h` | 0 ULP |
| `copysign` | `ulpgrad/sign.h` | 0 ULP |
| `cos` | `ulpgrad/trig.h` | 1 ULP |
| `cosh` | `ulpgrad/hyperbolic.h` | 1 ULP |
| `erf` | `ulpgrad/erf.h` | 2 ULP |
| `erfc` | `ulpgrad/erf.h` | 3 ULP |
| `exp` | `ulpgrad/exp.h` | 1 ULP |
| `exp2` | `ulpgrad/exp.h` | 1 ULP |
| `expm1` | `ulpgrad/exp.h` | 1 ULP |
| `floor` | `ulpgrad/rounding.h` | 0 ULP |
| `fma` | `ulpgrad/fma.h` | 0 ULP |
| `fmod` | `ulpgrad/remainder.h` | 0 ULP |
| `gelu_tanh` | `ulpgrad/gelu.h` | 4 ULP |
| `hypot` | `ulpgrad/hypot.h` | 2 ULP |
| `isfinite` | `ulpgrad/predicates.h` | 0 mismatches |
| `isinf` | `ulpgrad/predicates.h` | 0 mismatches |
| `isnan` | `ulpgrad/predicates.h` | 0 mismatches |
| `log` | `ulpgrad/log.h` | 1 ULP |
| `log10` | `ulpgrad/log.h` | 1 ULP |
| `log1p` | `ulpgrad/log.h` | 1 ULP |
| `log2` | `ulpgrad/log.h` | 1 ULP |
| `lround` | `ulpgrad/rounding.h` | 0 mismatches |
| `llround` | `ulpgrad/rounding.h` | 0 mismatches |
| `max` | `ulpgrad/minmax.h` | 0 ULP |
| `min` | `ulpgrad/minmax.h` | 0 ULP |
| `pow` | `ulpgrad/pow.h` | 1 ULP |
| `remainder` | `ulpgrad/remainder.h` | 0 ULP |
| `round` | `ulpgrad/rounding.h` | 0 ULP |
| `rsqrt` | `ulpgrad/rsqrt.h` | 1 ULP |
| `sigmoid` | `ulpgrad/sigmoid.h` | 2 ULP |
| `silu` | `ulpgrad/silu.h` | 2 ULP |
| `sin` | `ulpgrad/trig.h` | 1 ULP |
| `sincos` | `ulpgrad/trig.h` | 1 ULP / 1 ULP |
| `sinh` | `ulpgrad/hyperbolic.h` | 1 ULP |
| `sqrt` | `ulpgrad/roots.h` | 0 ULP |
| `tan` | `ulpgrad/trig.h` | 3 ULP |
| `tanh` | `ulpgrad/tanh.h` | 2 ULP |
| `trunc` | `ulpgrad/rounding.h` | 0 ULP |
| `abs(complex)`, `arg(complex)`, `norm(complex)` | `ulpgrad/complex.h` | 2 / 2 / 1 ULP |
| `conj(complex)`, `proj(complex)`, unary `-` | `ulpgrad/complex.h` | 0 ULP (per component) |
| `polar(rho, theta)` | `ulpgrad/complex.h` | 2 / 2 ULP (re / im) |
| `complex` `operator+`, binary `operator-` | `ulpgrad/complex.h` | 0 ULP (per component) |
| `complex` `operator*` | `ulpgrad/complex.h` | 1 / 1 ULP (re / im) |
| `complex` `operator/` | `ulpgrad/complex.h` | 2 / 1 ULP (re / im) |
| `complex` `operator==`, `operator!=` | `ulpgrad/complex.h` | 0 mismatches |
| `exp(complex)`, `sin(complex)`, `sinh(complex)` | `ulpgrad/complex.h` | 2 / 2 ULP (re / im) |
| `log(complex)` | `ulpgrad/complex.h` | 1 / 2 ULP |
| `log2(complex)`, `log10(complex)`, `sqrt(complex)` | `ulpgrad/complex.h` | 2 / 2 ULP |
| `rsqrt(complex)` | `ulpgrad/complex.h` | 5 / 6 ULP |
| `pow(complex, complex)` | `ulpgrad/complex.h` | 3 / 2 ULP |
| `cos(complex)`, `cosh(complex)` | `ulpgrad/complex.h` | 2 / 3 ULP |
| `sincos(complex)` | `ulpgrad/complex.h` | 2 / 2 / 2 / 3 ULP (sin re, sin im, cos re, cos im) |
| `tan(complex)` | `ulpgrad/complex.h` | 4 / 4 ULP |
| `asin(complex)`, `acos(complex)`, `atan(complex)` | `ulpgrad/complex.h` | 1 / 1 ULP |
| `tanh(complex)` | `ulpgrad/complex.h` | 3 / 4 ULP |
| `asinh(complex)`, `acosh(complex)` | `ulpgrad/complex.h` | 1 / 1 ULP |
| `atanh(complex)` | `ulpgrad/complex.h` | 2 / 2 ULP |
| `fp64::exp` (opt-in) | `ulpgrad/fp64/exp.h` | 1 ULP |
| `fp64::log` (opt-in) | `ulpgrad/fp64/log.h` | 1 ULP |
| `fp64::log2`, `fp64::log10` (opt-in) | `ulpgrad/fp64/log.h` | 1 ULP |
| `fp64::sqrt` (opt-in) | `ulpgrad/fp64/roots.h` | 0 ULP |
| `fp64::cbrt` (opt-in) | `ulpgrad/fp64/roots.h` | 1 ULP |
| `fp64::rsqrt` (opt-in) | `ulpgrad/fp64/rsqrt.h` | 1 ULP |
| `fp64::sin`, `fp64::cos` (opt-in) | `ulpgrad/fp64/trig.h` | 1 ULP |
| `fp64::sincos` (opt-in) | `ulpgrad/fp64/trig.h` | 1 ULP / 1 ULP |
| `fp64::tan` (opt-in) | `ulpgrad/fp64/trig.h` | 3 ULP |
| `fp64::atan` (opt-in) | `ulpgrad/fp64/inverse_trig.h` | 1 ULP |
| `fp64::atan2` (opt-in) | `ulpgrad/fp64/inverse_trig.h` | 2 ULP |
| `fp64::asin` (opt-in) | `ulpgrad/fp64/inverse_trig.h` | 2 ULP |
| `fp64::acos` (opt-in) | `ulpgrad/fp64/inverse_trig.h` | 1 ULP |
| `fp64::sinh`, `fp64::tanh` (opt-in) | `ulpgrad/fp64/hyperbolic.h` | 2 ULP |
| `fp64::cosh` (opt-in) | `ulpgrad/fp64/hyperbolic.h` | 1 ULP |
| `fp64::asinh`, `fp64::acosh`, `fp64::atanh` (opt-in) | `ulpgrad/fp64/inverse_hyperbolic.h` | 2 ULP |
| `fp64::erf` (opt-in) | `ulpgrad/fp64/erf.h` | 1 ULP |
| `fp64::pow` (opt-in) | `ulpgrad/fp64/pow.h` | 1 ULP |
| `fp64::abs`, `fp64::copysign` (opt-in) | `ulpgrad/fp64/sign.h` | 0 ULP |
| `fp64::isnan`, `fp64::isinf`, `fp64::isfinite` (opt-in) | `ulpgrad/fp64/predicates.h` | bool, exact |
| `fp64::ceil`, `fp64::floor`, `fp64::trunc`, `fp64::round` (opt-in) | `ulpgrad/fp64/rounding.h` | 0 ULP |
| `fp64::lround`, `fp64::llround` (opt-in) | `ulpgrad/fp64/rounding.h` | int64, exact |
| `fp64::min`, `fp64::max` (opt-in) | `ulpgrad/fp64/minmax.h` | 0 ULP |
| `fp64::fma` (opt-in) | `ulpgrad/fp64/fma.h` | 0 ULP |
| `fp64::fmod`, `fp64::remainder` (opt-in) | `ulpgrad/fp64/remainder.h` | 0 ULP |
| `fp64::abs(fp64::complex)`, `fp64::arg(fp64::complex)` (opt-in) | `ulpgrad/fp64/complex.h` | 1 / 2 ULP |
| `fp64::norm(fp64::complex)` (opt-in) | `ulpgrad/fp64/complex.h` | 0 ULP |
| `fp64::conj`, `fp64::proj`, unary `-` on `fp64::complex` (opt-in) | `ulpgrad/fp64/complex.h` | 0 ULP (per component) |
| `fp64::polar(rho, theta)` (opt-in) | `ulpgrad/fp64/complex.h` | 2 / 2 ULP (re / im) |
| `fp64::complex` `operator+`, binary `operator-` (opt-in) | `ulpgrad/fp64/complex.h` | 0 ULP (per component) |
| `fp64::complex` `operator*`, `operator/` (opt-in) | `ulpgrad/fp64/complex.h` | 0 / 0 ULP (re / im) |
| `fp64::complex` `operator==`, `operator!=` (opt-in) | `ulpgrad/fp64/complex.h` | 0 mismatches |
| `fp64::exp`, `fp64::sqrt` on `fp64::complex` (opt-in) | `ulpgrad/fp64/complex.h` | 2 / 2 ULP (re / im) |
| `fp64::log` on `fp64::complex` (opt-in) | `ulpgrad/fp64/complex.h` | 2 / 2 ULP |
| `fp64::log2`, `fp64::log10` on `fp64::complex` (opt-in) | `ulpgrad/fp64/complex.h` | 2 / 1 ULP |
| `fp64::rsqrt` on `fp64::complex` (opt-in) | `ulpgrad/fp64/complex.h` | 6 / 6 ULP |
| `fp64::pow(complex, complex)` (opt-in) | `ulpgrad/fp64/complex.h` | 3 / 3 ULP |
| `fp64::sin`, `fp64::cos` on `fp64::complex` (opt-in) | `ulpgrad/fp64/complex.h` | 2 / 4 and 2 / 3 ULP |
| `fp64::sincos` on `fp64::complex` (opt-in) | `ulpgrad/fp64/complex.h` | 2 / 4 / 2 / 3 ULP (sin re, sin im, cos re, cos im) |
| `fp64::tan` on `fp64::complex` (opt-in) | `ulpgrad/fp64/complex.h` | 4 / 5 ULP |
| `fp64::asin`, `fp64::acos` on `fp64::complex` (opt-in) | `ulpgrad/fp64/complex.h` | 1 / 2 ULP |
| `fp64::atan` on `fp64::complex` (opt-in) | `ulpgrad/fp64/complex.h` | 1 / 1 ULP |
| `fp64::sinh`, `fp64::cosh` on `fp64::complex` (opt-in) | `ulpgrad/fp64/complex.h` | 3 / 2 and 2 / 3 ULP |
| `fp64::tanh` on `fp64::complex` (opt-in) | `ulpgrad/fp64/complex.h` | 3 / 3 ULP |
| `fp64::asinh`, `fp64::acosh` on `fp64::complex` (opt-in) | `ulpgrad/fp64/complex.h` | 2 / 1 ULP |
| `fp64::atanh` on `fp64::complex` (opt-in) | `ulpgrad/fp64/complex.h` | 1 / 1 ULP |

A declared bound of 0 ULP means every sampled result was the correctly rounded one. `abs` and
`copysign` are bit-level operations on the sign; `min` and `max` are bit-level `fmin`/`fmax`
selections on the pair (one NaN yields the other operand, both NaN the first argument's bits,
signed zeros pick `-0` for `min` and `+0` for `max`); `ceil`, `floor`, `trunc` and `round` are exact
integer rounding (non-FTZ inline PTX `cvt` on the device, bit-level on the host); `isnan`, `isinf`
and `isfinite` are exact bool comparisons, and `lround` and `llround` are exact int64 results (out
of range or `+-inf`/NaN returns the minimum of the return type, `LONG_MIN`/`LLONG_MIN`), carried as
`ExactBound` rows in `tables.h`.
A Windows consumer that includes `<windows.h>` without `NOMINMAX` must call `min` and `max` as
`(ulpgrad::min)(x, y)` and `(ulpgrad::max)(x, y)` or define `NOMINMAX`, as with `std::min`.
`silu` is `x * sigmoid(x)`; `gelu_tanh` is the tanh approximation, not the exact GELU. Softmax
needs no function: per element it is `exp2((x - max) * log2 e)`, with the max subtraction left to
the caller. `ulpgrad::complex` is a plain aggregate `{float re; float im;}` in `ulpgrad/complex.h`:
the arithmetic operators and `abs`, `arg`, `conj`, `norm`, `proj` and `polar` work on the bit
patterns with the IEEE special table, so `-ftz=true` cannot flush a subnormal component; `+`,
binary `-`, unary `-`, `conj` and `proj` are exact, `*` uses the paired NaN rule (any NaN poisons
both components with the first payload in `a.re, a.im, b.re, b.im` order) and the usual
`(ac - bd, ad + bc)` formula, and `/` is Smith's algorithm with power-of-two prescaling on the
bits, with the PR #2788 subnormal cases bit-exact (`docs/functions.md` has the derivation,
semantics and the double-rounding caveat on the subnormal grid). The twenty analytic complex
functions (`exp`, `log`, `log2`, `log10`, `sqrt`, `rsqrt`, `pow`, `sin`, `cos`, `sincos`, `tan`,
`asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`) are `ULPGRAD_HD` and
`noexcept`; zeros, infinities, cuts, axes and overflow rows are decided on the bit patterns and
their finite interior values are computed with binary64 helpers where cancellation is possible
(`asin`/`acos`, `asinh`/`acosh`, `atan`/`atanh`, `tan`/`tanh`, and the P8 algebra of `pow`).
`pow` keeps its contract table P1-P4 first (P1/P2 before the NaN rule; P3 is the NaN rule; P4
zero base) — C11 G.6.4.1 does not define a `cpow` special table — pins its real integer P5 branch
on the exact squaring algorithm (its phase grows with the exponent and cannot be compared at
fixed digits), uses `exp(w log z)` for the finite interior, and falls back to the direct binary32
formula for non-finite or very large exponents; the committed sample includes integer,
half-integer, special, threshold and subnormal strata. Bounds for complex results are per
component, named `_re` and `_im` in `tables.h` (and `_sin_re`, `_sin_im`, `_cos_re`, `_cos_im`
for `complex_sincos`). The opt-in `float64` line has its own headers,
golden files, measurement and table (`include/ulpgrad/fp64/tables64.h`); it carries the same
bit-level service semantics on `double` (threshold `2^52`, `LONG_MIN` width for `lround`,
`ExactBound` rows for the
predicates and integer rounding), the roots, the scaled logs, the trig and inverse trig, the
hyperbolic and inverse hyperbolic, `erf` and `pow`, plus exact `fma`, `fmod` and `remainder`,
and the complex layer (`ulpgrad/fp64/complex.h`: the `ulpgrad::fp64::complex` aggregate,
seven operators, `abs`, `arg`, `conj`, `norm`, `proj`, `polar`, and the twenty analytic
functions whose finite interior is computed in binary64 double-double, with computed
qNaNs the positive canonical `0x7FF8000000000000`, unlike the float32 C1 layer); no
`float32` header includes it.

## How the bound is verified

The golden reference in `data/reference/` (80 files, 997,543 points; `data/reference64/`
holds the 72-file fp64 set, 1,142,821 points) is computed with `mpmath` at 40 decimal digits (70 for `sin`, `cos`, `sincos`,
`tan`, `atan`, `atan2`, `asin`, `acos`, `hypot`, `pow` and the fp64 scalar analytic functions; 140 for
the float32 complex analytic files; 400 for the fp64 trig files, whose arguments reach 2^1023, and the
fp64 complex analytic files) and
rounded directly to `float32` or `binary64` by round-to-nearest-even, never through a wider cast.
`fma`, `fmod` and `remainder` use exact `Fraction` arithmetic from the float32 or binary64
inputs with no mpmath step; `lround` and `llround` use exact `Fraction` rounding halfway away
from zero; `ceil`, `floor`, `trunc` and `round` use exact bit-level integer rounding; `min` and
`max` use exact bit-level `fmin`/`fmax` selection on the pair; `abs`, `copysign` and the three
predicates use bit-level references (no arithmetic); the float32 complex files use binary32 IEEE
operations on exact `Fraction` values with direct RNE and the signed-zero/NaN rules,
`hypot`/`atan2` at 70 digits for `abs`/`arg`, mpmath at 70 digits for `polar`, and the exact
bit-level Smith formula for division; the float32 complex analytic files use mpmath at 140 digits for
finite interior points and deterministic C11 G.6 binary32 pattern tables for zeros, infinities,
axes, cuts, signed zeros and the documented first-NaN exceptions, and `pow` checks its contract
P1/P2 before the NaN rule (P3), pins its real integer P5 branch on exact fractions, and keeps
the non-finite/very large P8 direct formula on binary32 bits; the P5/P8 bound is a sample
maximum (`pow` conditioning is documented in `docs/functions.md`).
The fp64 files carry schema 4 with `# output_types:` and
16 hex digits per field; the same references run on the binary64 patterns, and the complex
fp64 files use the same column convention and reference families as the float32 complex
files (exact `Fraction` IEEE arithmetic, mpmath 70 digits for `abs`/`arg` and 400 for
`polar`, the exact bit-level Smith formula for division). The twenty fp64 complex analytic
files use mpmath at 400 decimal digits for the finite interior and deterministic binary64
pattern hooks for special rows (the C11 G.6 table and exact product tables); `complex_pow`
pins the P5 squaring algorithm on exact fractions, keeps exact half-integers for P6 and uses
the direct binary64 formula for non-finite components or `|w| >= 2^60`; the files carry
14,512 points each (25,660 for `complex_pow`). `tools/measure_bounds.cpp` runs the float32
headers against the reference and writes the JSON across 1,494,323 bound comparisons;
`tools/measure_bounds_fp64.cpp` writes the fp64 JSON across 1,621,563 bound comparisons
(103 records); `tools/gen_table.py` derives `tables.h`, `tables64.h` and
`docs/error-tables.md`. `tests/test_table_freshness.cpp` and
`tests/test_fp64_table_freshness.cpp` fail if the generated header and either
committed measurement disagree.

- **Host suites:** 45 host suites, 481 cases, no GPU needed. Warnings are fatal on GCC, Clang
  and IntelLLVM (`-Wall -Wextra -Wpedantic -Werror`) and MSVC (`/W4 /WX`). CI runs them on
  Ubuntu and Windows.
- **Device check:** `tests/device/exp_smoke.cu` compiles the real headers and checks, on every
  point of the eighty float32 golden files — 997,543 points — that the device result
  equals the host result bit for bit and stays within `tables.h`. On the WSL2 pair (GCC 15.2.0
  host flags, nvcc 12.4.131, `sm_75`) the run printed 43,886,841 parity comparisons, 0 mismatch,
  and 1,408,668 bound comparisons (1,313,466 by ULP, 95,202 bit for bit), plus 85,655 exact
  bool/int64 comparisons, 0 mismatch; `sincos` and the complex outputs have up to four results.
  `fp64_smoke.cu` does the same for the fifty-two fp64 functions on 841,433 points:
  20,771,706 parity comparisons, 0 mismatch, and 847,562 bound comparisons (766,520 by ULP
  and 81,042 bit for bit) plus 142,201 exact bool/int64 comparisons, 0 mismatch;
  `fp64_complex_smoke.cu` covers the twenty complex analytic functions in its own
  translation unit on 301,388 points: 11,080,440 parity comparisons, 0 mismatch, and
  631,800 bound comparisons (609,910 by ULP and 21,890 bit for bit), 20 of 20 passing, so
  the two fp64 translation units cover 72 functions; `fp64_selfcheck.cu` drives the typed
  bool/int64 fixture with its mutation control. The harnesses are told the file's arity,
  so one- to four-argument functions never read a column that was not uploaded.
- **FTZ check:** `tests/device/ftz_check.cu` compiles the same headers with `-ftz=false` and
  `-ftz=true` and compares bits on the golden sample, on every float32 subnormal argument
  (16,777,216 per one-argument function, 33 unary arithmetic functions), on 201,326,592
  companion pairs per two-argument function (eight blocks, including `copysign`, `min` and
  `max`), on the 704,643,072-point reduced ternary grid of `fma`, on the five typed unary
  outputs (three predicates and `lround`/`llround`), and on the complex golden files and
  subnormal placements (every float32 subnormal in each unary and binary complex column against
  fixed companions); the bound is checked under `-ftz=true`.
- **Release hygiene:** `python tools/check_release.py` checks the version, the README tag, the
  case count, the quoted counts, the structure tree, the minimal example and the call-sheet
  example, and that no personal path ships.

## Portability, FTZ and CI

- **Host and device agree bit for bit.** All public functions are `ULPGRAD_HD`, no CUDA header
  is included in `include/`, and every product with an adjacent addition is pinned with
  `ULPGRAD_FMA` so the compiler cannot contract it behind the bound. The GCC host against nvcc
  run and the audit of every free product are in
  [`docs/compiler-parity.md`](docs/compiler-parity.md).
- **No FTZ dependence.** ulpgrad does not use flush-to-zero: the same headers compiled with
  `-ftz=false` and `-ftz=true` produce the same bits on the golden sample and on every float32
  subnormal argument, and the declared bound holds under both. libdevice's functions do not
  keep their documented bounds under `-ftz=true`, except `cos`; the measurement, the per-target
  icpx record and the documented comparison are in [`docs/ftz.md`](docs/ftz.md). The FTZ suite
  is float32 only; the fp64 line has no `-ftz` counterpart.
- **Seven GPUs on the 0.7.0 tree; the rest compile-only.** The device checks passed on seven real
  GPUs — Tesla T4 (`sm_75`), A100 (`sm_80`), A10 (`sm_86`), L4 (`sm_89`), H100 (`sm_90`), B200
  (`sm_100`) and RTX PRO 6000 Blackwell (`sm_120`) — at `ab8b227` on the thirty-four-function
  tree: 347,384 golden points, 7,899,040 parity comparisons and 356,912 bound comparisons on
  every row, plus the two `fp64` functions on 54,202 points; the declared bounds stay the
  `sm_75` measurement. The compile matrix covers CUDA 11.8 through 12.8; `sm_103` and `sm_121`
  need CUDA 12.9 and have no hardware here; clang 21.1.8 compiles the device translation units
  to objects only; AMD and Intel GPU devices are unverified. Details:
  [`docs/portability.md`](docs/portability.md).
- **Blackwell sign xor.** `sm_100` and `sm_120` are why `detail::negate` writes its sign flip as
  inline `xor.b32`: for Blackwell nvcc 12.8 turns the plain bit xor into `neg.ftz.f32`, which
  flushes a subnormal operand, and the first pass of that check read 3/4 on those two
  architectures while `sm_75` to `sm_90` were green. Detail:
  [`docs/portability.md`](docs/portability.md#nvcc-128-rewrites-the-sign-xor-for-blackwell).
- **CI: four jobs.** `host-only` runs the suites on Ubuntu 22.04 (GCC) and Windows 2022
  (MSVC); `device-compile` builds the device suites on Ubuntu 22.04 with CUDA 11.8 and runs the
  check only up to the no-GPU skip; `oneapi` runs icpx 2026.0 in its container. No CI job has a
  GPU.

### oneAPI / icpx

`icpx` is Intel oneAPI DPC++/C++ 2026.0.0 (build `2026.0.0.20260331`), used in
`intel/oneapi:2026.0.0-devel-ubuntu24.04`. The recorded run is the 0.7.0 tree (28 ctest targets).
Its default fast model leaves MXCSR `0x00009fc0` (FTZ=1, DAZ=1) and enables reassociation,
approximate functions and SVML; on that tree `ctest` passes 9 of 28 targets and fails 19. The CI
`oneapi` job configures with `-DCMAKE_CXX_FLAGS=-fno-fast-math`, keeps warnings fatal and
passes 48 of 48 targets on the current tree (28 of 28 on the recorded 0.7.0 tree);
`-fno-fast-math` leaves MXCSR `0x00001f80` (FTZ=0, DAZ=0), the same probe output and ctest run as
`-fp-model=precise`. A
run with `-fp-model=precise -fdenormal-fp-math=preserve-sign,preserve-sign` puts back only the
flush (MXCSR `0x00009fc0`), passes 16 of 28 targets and fails 12 subnormal-specific tests; every
golden bound test passes, and this configuration is not the gate. `tests/oneapi/sycl_smoke.cpp`
compiles with `icpx -fsycl` and runs on the container's CPU runtime with 0 mismatches on 20
results; no Intel GPU device was exercised and no bound was changed. Per-target failures and
the probe output are in [`docs/ftz.md`](docs/ftz.md).

## fp64 and alpaka (opt-in)

`ulpgrad::fp64` is a separate, opt-in line on `double`: thirty-nine functions (`exp`, `log`,
`log2`, `log10`, the roots `sqrt`, `rsqrt`, `cbrt`, the trig `sin`, `cos`, `sincos`, `tan`,
the inverse trig `atan`, `atan2`, `asin`, `acos`, the hyperbolic `sinh`, `cosh`, `tanh`, the
inverse hyperbolic `asinh`, `acosh`, `atanh`, `erf`, `pow`, the thirteen bit-level service
functions and `fma`, `fmod`, `remainder`) plus the complex layer (`ulpgrad/fp64/complex.h`:
`ulpgrad::fp64::complex`, seven operators, `abs`, `arg`, `conj`, `norm`, `proj`, `polar` and
the twenty analytic functions `exp`, `log`, `log2`, `log10`, `sqrt`, `rsqrt`, `pow`, `sin`,
`cos`, `sincos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`,
`atanh`), with their own headers under
`include/ulpgrad/fp64/`, golden files in `data/reference64/` (72 files, 1,142,821 points,
schema 4 with typed outputs), measurement and generated table `include/ulpgrad/fp64/tables64.h`
(103 records). No `float32` header includes it; there is no `expm1`, no `log1p`, no vectors,
no `half`. The opt-in adapters for alpaka are
`include/ulpgrad/alpaka/math_impl_fp64.h` and, for `ulpgrad::fp64::complex`,
`include/ulpgrad/alpaka/math_impl_fp64_complex.h`, below.
Method, limits and post-mortems: [`docs/fp64.md`](docs/fp64.md).

`include/ulpgrad/alpaka/math_impl.h` adapts alpaka 3: it specializes 39 of alpaka's 41 functors
for `float` — `Exp`, `Log`, `Log2`, `Rsqrt`, `Sqrt`, `Cbrt`, `Tanh`, `Sinh`, `Cosh`, `Asinh`,
`Acosh`, `Atanh`, `Erf`, `Sin`, `Cos`, `SinCos`, `Tan`, `Atan`, `Atan2`, `Asin`, `Acos`, `Log10`,
`Pow`, `Fmod`, `Remainder`, `Fma`, `Abs`, `Copysign`, `Isnan`, `Isinf`, `Isfinite`, `Ceil`,
`Floor`, `Trunc`, `Round`, `Lround`, `Llround`, `Min`, `Max` — covering 39 of `ulpgrad`'s 47
float32 functions. The other eight (`exp2`, `expm1`, `log1p`, `erfc`, `sigmoid`, `silu`, `gelu_tanh`, `hypot`) have
no `alpaka::math` counterpart and are called directly.
`include/ulpgrad/alpaka/math_impl_fp64.h` is the double half, a separate header so `math_impl.h`
stays the float one: the same 39 functors specialized for `double` on the same `MathImpl` tag, each
dispatching to `ulpgrad::fp64::*`, covering all 39 fp64 functions, plus the 20 mixed float/double
forms (`Atan2`, `Pow`, `Fmod`, `Remainder`, `Copysign`, `Min`, `Max` in both orders and the six
mixed `Fma` triples) promoted to double; `Arg` and `Conj` remain the two alpaka functors with no
counterpart in the float and double headers. `include/ulpgrad/alpaka/math_impl_complex.h` is the
complex half on the same tag: the 23 complex functors `alpaka::math::Complex` lists — `Abs`
through `Tanh`, `Arg` and `Conj` included — specialized for `ulpgrad::complex` and dispatching to
`ulpgrad::*` (19 return `ulpgrad::complex`, `Abs` and `Arg` return `float`, `SinCos` writes both
outputs, `Pow` claims `(complex, complex)`, `(complex, float)` and `(float, complex)`;
`alpaka::math::Complex` is not used or specialized). `include/ulpgrad/alpaka/math_impl_fp64_complex.h`
is the same set of 23 functors for `ulpgrad::fp64::complex`, dispatching to `ulpgrad::fp64::*`,
plus the double and cross-precision mixed `Pow` forms (`(fp64::complex, double)`,
`(double, fp64::complex)`, and the pairs with `ulpgrad::complex` and float/double promoted to
double). `include/ulpgrad/alpaka/math_impl_simd.h` and
`include/ulpgrad/alpaka/math_impl_fp64_simd.h` add the 29 unary functors of
`alpaka/simd/math.hpp` (the only SIMD functors at the pin; no binary SIMD functor exists there)
for `alpaka::Simd<float, W, S>` and `alpaka::Simd<double, W, S>` lane by lane, with partial
specializations more specialized than alpaka's generic `ALPAKA_SIMD_MATH_UNARY_OP`.
`include/ulpgrad/alpaka/use.h` is the opt-in translation-unit switch (include it before any alpaka
header, in every translation unit of the program): normal `alpaka::math::*` calls on float, double,
our complex types and Simd types then go through ulpgrad, including the 29 unary Simd functors;
`alpaka::math::Complex` is not touched. The adapters are off by default
(`-DULPGRAD_BUILD_ALPAKA=ON`, C++20, CMake 3.28+); the core stays C++17, CMake 3.18 and free of
alpaka headers. The six headers carry 212 specializations (39 float, 59 double-side,
25 `ulpgrad::complex`, 31 `ulpgrad::fp64::complex`, 29 Simd float, 29 Simd double). The example's
original target wires 124 of them one by one (39 float, 39 double, 23 complex, 23 fp64 complex)
plus the 2 ADL probes = 126 counters; `ulpgrad_alpaka_extras` wires the other 88 (58 SIMD, 20 mixed
real, 10 mixed complex `Pow`); `ulpgrad_alpaka_switch` checks representative calls of all six
argument categories through normal `alpaka::math::*` calls (8 groups, 114 checks per point, 912/912
at 8 points). It runs on CPU and CUDA backends in WSL2; Windows is blocked inside alpaka. Pinned
commit, flags and output: [`docs/alpaka.md`](docs/alpaka.md).

## Benchmarks

Measured on an RTX 2060 SUPER (`sm_75`), CUDA 12.6; the floor is a copy kernel moving the same
bytes. Source snapshot: `data/benchmarks.json`. There is no speed claim: `__expf` is faster; in
a memory-bound kernel the difference is small, and the scalar L2 ring is an artificial
instruction-issue case.

<!-- BEGIN benchmarks (generated by tools/gen_table.py from data/benchmarks.json; do not edit) -->
| Kernel shape | ulpgrad | `libdevice expf` | `__expf` |
|---|---|---|---|
| DRAM-bound (67 MB in, 67 MB out), scalar | 98.8 % | 99.8 % | 100.0 % |
| DRAM-bound, `float4` | 99.7 % | 100.0 % | 100.0 % |
| L2-resident scalar ring, 128 repeats | 64.5 % | 100.1 % | 101.1 % |
<!-- END benchmarks -->

## Limitations

- **Measured, not proven.** The declared bounds are measured on the committed golden sample
  (997,543 float32 points); the exhaustive parts — the `rsqrt` mantissa enumeration, the
  subnormal sweep behind the FTZ claim, the `gelu_tanh` tail scan — are in
  [`docs/functions.md`](docs/functions.md) and [`docs/ftz.md`](docs/ftz.md). A different input
  on a rounding tie can still reach the next ULP; the sample is stratified, not complete.
  The complex multiply and divide carry the same double rounding on the subnormal grid as the
  rest of the library; the complex analytic functions (float32 and fp64) use binary64
  helper cores and bit-pattern special branches, the fp64 layer in double-double, and
  `pow`'s integer P5 branch pins the squaring algorithm. The float32 complex `pow` bound (3 / 2 ULP) is a sample maximum,
  not a global bound in |w|: the random P8 blocks have |w| <= 8 and the threshold blocks reach
  |w| = 254 (finite results within the 3 / 2 ULP sample maximum); |w| >= 2^119 uses the direct
  binary32 path, outside the bound in |w|. With the pinned P5 algorithm a 160-digit reference
  gives 580 / 10 ULP for `(0.6 + 0.8i)^100` and 359,048 / 177,166 ULP for `(0.6 + 0.8i)^2^20`,
  and P8 phase error grows roughly linearly with |w| (761 ULP on the real part at
  `z=(0x3f519aef,0x3f12f99b)`, `w=(0x4e6e6b28,0x3f800000)`). The fp64 complex `pow` bound
  (3 / 3 ULP) is likewise a sample maximum of its P1-P8 contract: P5 is pinned bit-exact
  against the squaring algorithm, the non-direct P8 threshold blocks reach |w| of order
  10^2-10^3 around A = +-709.4 / -745.0 (the double-double phase error grows about
  |B| * 2^-105), while bases near 1 (such as 1 + 2^-52 and 1 - 2^-53) carry |w| >= 2^60
  and take the direct branch; non-finite components or |w| >= 2^60 use the direct binary64
  path outside the bound in |w|. C11 G.6.4.1 leaves `cpow`
  implementation-defined; `pow` uses its contract table P1-P4 (`docs/functions.md` records the
  per-component bounds and the conditioning details).
- **`float32` is the product.** `float64` is an opt-in line (thirty-nine scalar functions
  plus the complex layer: `ulpgrad::fp64::complex`, seven operators, `abs`, `arg`, `conj`,
  `norm`, `proj`, `polar` and the twenty analytic functions `exp`...`atanh`), with no
  `expm1`, no `log1p`, no vectors, no `half`; the double, complex, SIMD and switch alpaka adapters
  are opt-in as well. The fp64 complex layer is measured, not proven, like the rest: its computed
  qNaNs are the positive canonical `0x7FF8000000000000` (a deliberate difference from the float32
  C1 layer, which can return a negative computed qNaN on some rows). `erfc` is 3 ULP in the
  tail; `tanh`, `sigmoid` and `silu` are 2 ULP (the reasons are in
  [`docs/functions.md`](docs/functions.md)); `gelu_tanh` is the tanh approximation, not the
  exact GELU; `log`, `log2`, `log10` and `log1p` are 1 ULP, not correctly rounded;
  `pow` evaluates its log and exp in float32 double-float pairs and needs no binary64 hardware on
  the device (the complex analytic layer and `fp64` still do);
  `sqrt`, `fmod`, `remainder` and `fma` declare 0 ULP on the sample; `abs`, `copysign`, `min`,
  `max`, `ceil`, `floor`, `trunc`, `round` and the three predicates are exact; `lround` and
  `llround` are exact integers in range and return the minimum of the return type outside it.
- **The CPU is not where it wins.** Platform `expf` is already 1 ULP on this sample; the reason
  to use ulpgrad is the flat bound, identical host/device bits and the FTZ guarantee. It is not
  faster than `__expf`. The per-function reasons behind these numbers are in
  [`docs/functions.md`](docs/functions.md).
- **Not the whole market.** AMD and Intel GPU devices are unverified; the icpx job covers host
  code and a CPU SYCL smoke run only. Clang compiles the device translation units to objects
  only, CUDA 11.8 is the CI compile toolkit and is reproduced locally with 12.6, and `sm_103`
  and `sm_121` need CUDA 12.9. See [`docs/portability.md`](docs/portability.md).

## Repository structure

```text
ulpgrad/
├── include/ulpgrad/           # public headers, tables.h, detail/, fp64/, alpaka/
├── data/
│   ├── error-bounds.json      # float32 measurement (MSVC; -gcc is the GCC run)
│   ├── error-bounds-fp64.json # fp64 measurement (MSVC; -gcc is the GCC run)
│   ├── benchmarks.json        # snapshot quoted above
│   ├── ftz-comparison.json    # libdevice and intrinsics under -ftz=true
│   ├── reference/             # golden float32 CSVs, one per function
│   └── reference64/           # golden binary64 CSVs
├── docs/                      # error-tables.md, functions.md, ftz.md, compiler-parity.md,
│                              # fp64.md, alpaka.md, portability.md
├── examples/                  # minimal.cpp, all_functions.cpp, cuda/gelu.cu, alpaka/
├── tests/                     # host suites; oneapi/ (denormal probe, SYCL smoke);
│                              # device/ (exp_smoke.cu, fp64_smoke.cu, fp64_complex_smoke.cu, ftz_check.cu)
├── tools/                     # check_release.py, measure_bounds*.cpp, gen_table.py, local-ci.bat
├── experiments/               # reports and coefficient generators
├── .github/workflows/ci.yml
├── CMakeLists.txt
└── README.md  CHANGELOG.md  CONTRIBUTING.md  LICENSE  THIRD_PARTY_NOTICES.md  VERSION
```

## License

MIT — see [LICENSE](LICENSE). Build and test dependencies keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

NVIDIA, CUDA, GeForce and Tesla are trademarks or registered trademarks of NVIDIA Corporation;
Intel and oneTBB of Intel Corporation; AMD of Advanced Micro Devices, Inc.; GoogleTest of
Google LLC; alpaka is a project of the alpaka-group. These names are used only to describe what
the code builds against or was measured on, and nothing here implies endorsement or affiliation.
