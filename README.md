# ulpgrad

[![CI](https://github.com/MardokHPC/ulpgrad/actions/workflows/ci.yml/badge.svg)](https://github.com/MardokHPC/ulpgrad/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/MardokHPC/ulpgrad)](https://github.com/MardokHPC/ulpgrad/releases)
![C++17 header-only](https://img.shields.io/badge/C%2B%2B17-header--only-blue.svg)
![alpaka 3 adapter](https://img.shields.io/badge/alpaka%203-adapter%20opt--in-blue.svg)

Header-only C++17 math for CPU and CUDA, with a measured ULP bound on every function, and an
opt-in adapter that routes alpaka 3's math to it. The core carries the bounds; the adapter is how
an alpaka kernel gets them.

| | |
|---|---|
| `float32` scalar | 47 functions, 21 headers |
| `float32` complex | 26 functions and 7 operators, `ulpgrad/complex.h` |
| `fp64`, opt-in | 39 scalar functions, 26 complex functions, 7 operators |
| `alpaka 3` adapter, opt-in | 212 specialisations, six headers plus `use.h` |
| Golden reference | 997,543 `float32` points (80 files) and 1,142,821 `fp64` points (72 files) |
| Bound comparisons | 1,494,323 `float32` and 1,621,563 `fp64` |
| Verified on | seven GPUs, `sm_75` to `sm_120`: 43,886,841 parity comparisons, 0 mismatch |

Status: **v0.13.0**. Every bound is generated into `include/ulpgrad/tables.h` from the committed
measurements, and the tests fail when code, measurement and table disagree.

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

Compile with `-I include` or link `ulpgrad::ulpgrad`; there is no source file. Every public
function is `ULPGRAD_HD`, so the same call compiles in a CUDA kernel.
[`examples/cuda/gelu.cu`](examples/cuda/gelu.cu) is the complete kernel program;
[`examples/all_functions.cpp`](examples/all_functions.cpp) calls every function and CI builds it.

## alpaka 3 adapter

`include/ulpgrad/alpaka/` adds `ulpgrad::alpaka::MathImpl`, a math implementation for alpaka 3,
specialising `alpaka::math::Op<MathImpl, ...>`. The core stays C++17 and never includes alpaka; a
consumer that never includes the adapter never pays for it. `alpaka::math::Complex` is neither
used nor specialised: the complex types are `ulpgrad::complex` and `ulpgrad::fp64::complex`.

**Per call: the `Op<MathImpl, ...>` functor.** Include the header of the type and call the
functor with the tag; a binary functor takes its two arguments after the tag.

```cpp
#include <alpaka/alpaka.hpp>
#include <ulpgrad/alpaka/math_impl.h>

ALPAKA_FN_ACC float exp_adapter(float x)
{
    auto const mathImpl = ulpgrad::alpaka::mathImpl;
    return alpaka::math::internal::Exp::Op<ulpgrad::alpaka::MathImpl, float>{}(mathImpl, x);
}
```

**Whole translation unit: `use.h`.** Include the switch before any alpaka header, in every
translation unit of the program; normal `alpaka::math::*` calls on all six argument categories
then dispatch to `MathImpl`. Without it alpaka's default math path is unchanged, and mixing
translation units with and without it violates the ODR on the `alpaka::math::*` instantiations.

```cpp
#include <ulpgrad/alpaka/use.h>
#include <alpaka/alpaka.hpp>

ALPAKA_FN_ACC float exp_switch(float x)
{
    return alpaka::math::exp(x);
}
```

The six headers under `include/ulpgrad/alpaka/` carry 212 specialisations; the per-header counts,
the functor lists, the pin, the flags and the example's four targets are in
[`docs/alpaka.md`](docs/alpaka.md). The adapter needs C++20; the example and the
`-DULPGRAD_BUILD_ALPAKA=ON` option need CMake 3.28+ (the core stays C++17 and CMake 3.18).

## alpaka verification and status

The adapter and the example run green on CPU and CUDA backends in WSL2 and on seven GPU
architectures (`sm_75` to `sm_120`); the four targets, the counters and the seven-GPU record are in
[`docs/alpaka.md`](docs/alpaka.md) and
[`docs/portability.md`](docs/portability.md#the-seven-architectures-on-real-gpus). Status: Windows
does not build because alpaka at the pin fails there (MSVC on `#warning`, nvcc on `ssize_t`,
`__restrict`, `__attribute__` and `__pragma`). Limits: wiring is not a bound check; the mixed,
SIMD and complex adapters add no bound and dispatch to the measured functions; no binary SIMD
functor is claimed, the HIP and SYCL backends were compiled only (no AMD or Intel GPU), and none
of this is a speed claim.

## Using it in a project

The CMake target is `ulpgrad::ulpgrad`, an INTERFACE library adding the include directory and the
C++17 requirement; there is nothing to link. Use `add_subdirectory(third_party/ulpgrad)` or, after
`cmake --install build --prefix /some/prefix`, `find_package(ulpgrad CONFIG REQUIRED)`; or fetch
it:

```cmake
include(FetchContent)
FetchContent_Declare(ulpgrad
    GIT_REPOSITORY https://github.com/MardokHPC/ulpgrad.git
    GIT_TAG v0.13.0)
FetchContent_MakeAvailable(ulpgrad)
target_link_libraries(my_target PRIVATE ulpgrad::ulpgrad)
```

On CUDA the same headers compile unchanged; no CUDA header is in `include/`:

```cpp
__global__ void gelu_kernel(const float* in, float* out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = ulpgrad::gelu_tanh(in[i]);
    }
}
```

```bash
nvcc -arch=sm_75 -std=c++17 -O2 -I include examples/cuda/gelu.cu -o gelu
```

## Functions and bounds

Bounds are the larger of the two committed measurements (`data/error-bounds.json` MSVC,
`data/error-bounds-gcc.json` GCC), generated into [`include/ulpgrad/tables.h`](include/ulpgrad/tables.h).

No ULP number is written by hand here: per-function values, sample sizes and method are in
[`docs/error-tables.md`](docs/error-tables.md); where each bound is spent is in
[`docs/functions.md`](docs/functions.md).

| Family | Functions | Header |
|---|---|---|
| Exponential and logarithm | `exp`, `exp2`, `expm1`, `log`, `log2`, `log10`, `log1p` | `exp.h`, `log.h` |
| Roots | `sqrt`, `rsqrt`, `cbrt` | `roots.h`, `rsqrt.h` |
| Trigonometry | `sin`, `cos`, `sincos`, `tan` | `trig.h` |
| Inverse trigonometry | `asin`, `acos`, `atan`, `atan2`, `hypot` | `inverse_trig.h`, `hypot.h` |
| Hyperbolic | `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` | `hyperbolic.h`, `tanh.h`, `inverse_hyperbolic.h` |
| Integral | `erf`, `erfc` | `erf.h` |
| Power | `pow` | `pow.h` |
| Sign, order and predicates | `abs`, `copysign`, `min`, `max`, `isnan`, `isinf`, `isfinite` | `sign.h`, `minmax.h`, `predicates.h` |
| Rounding | `ceil`, `floor`, `trunc`, `round`, `lround`, `llround` | `rounding.h` |
| Exact arithmetic | `fma`, `fmod`, `remainder` | `fma.h`, `remainder.h` |
| ML | `sigmoid`, `silu`, `gelu_tanh` | `sigmoid.h`, `silu.h`, `gelu.h` |

The `ulpgrad::complex` layer in [`ulpgrad/complex.h`](include/ulpgrad/complex.h) adds seven
operators, `abs`, `arg`, `conj`, `norm`, `proj`, `polar` and the twenty analytic functions on bit
patterns, so `-ftz=true` cannot flush a subnormal component.

The opt-in `fp64` line has its own headers, golden files and table
(`include/ulpgrad/fp64/tables64.h`): 39 scalar functions plus `ulpgrad::fp64::complex`; no `float32`
header includes it ([`docs/fp64.md`](docs/fp64.md)).

`docs/functions.md` carries the per-function semantics, the Windows `min`/`max` note and the
softmax recipe.

## Verification

45 host suites, 481 cases, warnings fatal on GCC, Clang, IntelLLVM and MSVC; host tests need no
GPU, and GoogleTest is fetched only with `ULPGRAD_BUILD_TESTS=ON`. Build and test commands, and
`tools\local-ci.bat` on Windows: [`CONTRIBUTING.md`](CONTRIBUTING.md#build-and-test).

Device checks need a CUDA toolkit and a GPU and skip without one; commands and the `--ftz` check
are in [`docs/ftz.md`](docs/ftz.md#the-test) and the porting matrix in
[`docs/portability.md`](docs/portability.md). On an AMD or Intel GPU, `tests/contrib/run.sh` runs
the 80-slot `float32` golden check for `hipcc` or `icpx`; see
[`CONTRIBUTING.md`](CONTRIBUTING.md#running-the-device-check-on-your-gpu).

CI runs five jobs (host-only on Ubuntu and Windows, device-compile, oneapi, hip-compile); none has
a GPU. Matrix, the seven-GPU record and the per-flag records:
[`docs/portability.md`](docs/portability.md), [`docs/ftz.md`](docs/ftz.md),
[`docs/compiler-parity.md`](docs/compiler-parity.md). The version, tag, counts and structure are
checked by `python tools/check_release.py`.

## Benchmarks

Measured on an RTX 2060 SUPER (`sm_75`), CUDA 12.6; the floor is a copy kernel moving the same
bytes. Source: `data/benchmarks.json`. No speed claim: `__expf` is faster; in a memory-bound kernel
the difference is small, and the scalar L2 ring is an artificial instruction-issue case.

<!-- BEGIN benchmarks (generated by tools/gen_table.py from data/benchmarks.json; do not edit) -->
| Kernel shape | ulpgrad | `libdevice expf` | `__expf` |
|---|---|---|---|
| DRAM-bound (67 MB in, 67 MB out), scalar | 98.8 % | 99.8 % | 100.0 % |
| DRAM-bound, `float4` | 99.7 % | 100.0 % | 100.0 % |
| L2-resident scalar ring, 128 repeats | 64.5 % | 100.1 % | 101.1 % |
<!-- END benchmarks -->

## Limitations

- **Measured, not proven.** The bounds are measured on the committed golden sample; the
  exhaustive parts are in [`docs/functions.md`](docs/functions.md) and
  [`docs/ftz.md`](docs/ftz.md). A different input on a rounding tie can still reach the next ULP.
- **Sample maxima.** The `pow` bounds, float32 and fp64 complex, are sample maxima of their
  contract, not global guarantees in `|w|`; the conditioning details are in
  [`docs/functions.md`](docs/functions.md).
- **`float32` is the product.** `fp64` and the alpaka adapters are opt-in
  ([`docs/fp64.md`](docs/fp64.md), [`docs/alpaka.md`](docs/alpaka.md)).
- **The CPU is not where it wins.** Platform `expf` is already accurate on this sample; ulpgrad
  wins on the flat bound, identical host/device bits and the FTZ guarantee, not on speed.
- **Not the whole market.** AMD and Intel GPU devices are unverified; clang compiles device
  translation units to objects only; `sm_103` and `sm_121` need CUDA 12.9. See
  [`docs/portability.md`](docs/portability.md#what-is-not-verifiable-on-this-machine).

## Documentation

| Document | Contents |
|---|---|
| [`docs/alpaka.md`](docs/alpaka.md) | the alpaka 3 adapter: pin, flags, output, limits, Windows |
| [`docs/error-tables.md`](docs/error-tables.md) | every declared bound, per function and per bucket |
| [`docs/functions.md`](docs/functions.md) | where each bound is spent, and the deciding input |
| [`docs/ftz.md`](docs/ftz.md) | `-ftz=true` measurement, libdevice comparison, icpx record |
| [`docs/portability.md`](docs/portability.md) | compiler, CUDA and GPU matrix |
| [`docs/compiler-parity.md`](docs/compiler-parity.md) | host/device parity and the free-product audit |
| [`docs/fp64.md`](docs/fp64.md) | the opt-in `fp64` line: method, limits, post-mortems |

## Repository structure

```text
ulpgrad/
├── include/ulpgrad/           # public headers, tables.h, detail/
│   ├── alpaka/                # six adapter headers plus use.h, opt-in
│   ├── fp64/                  # opt-in float64 line, tables64.h
│   └── detail/                # shared internals
├── data/
│   ├── error-bounds.json      # float32 measurement (MSVC; -gcc is the GCC run)
│   ├── error-bounds-fp64.json # fp64 measurement (MSVC; -gcc is the GCC run)
│   ├── benchmarks.json        # snapshot quoted above
│   ├── ftz-comparison.json    # libdevice and intrinsics under -ftz=true
│   ├── modal-device-check.json # seven-GPU record
│   ├── reference/             # golden float32 CSVs, one per function
│   └── reference64/           # golden binary64 CSVs
├── docs/                      # alpaka.md, error-tables.md, functions.md, ftz.md,
│                              # compiler-parity.md, fp64.md, portability.md
├── examples/                  # minimal.cpp, all_functions.cpp, cuda/gelu.cu, alpaka/
├── tests/                     # host suites; oneapi/; contrib/; device/
├── tools/                     # check_release.py, measure_bounds*.cpp, gen_table.py, local-ci.bat
├── experiments/               # reports and coefficient generators
├── .github/workflows/ci.yml
├── CMakeLists.txt
└── README.md  CHANGELOG.md  CONTRIBUTING.md  LICENSE  THIRD_PARTY_NOTICES.md  VERSION
```

## License

MIT: [LICENSE](LICENSE). Build and test dependencies keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

NVIDIA, CUDA, GeForce and Tesla are trademarks of NVIDIA Corporation; Intel and oneTBB of Intel
Corporation; AMD of Advanced Micro Devices, Inc.; GoogleTest of Google LLC; alpaka is a project of
the alpaka-group. These names only describe what the code builds against or was measured on; no
endorsement or affiliation is implied.
