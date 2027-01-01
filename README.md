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

The six adapter headers under `include/ulpgrad/alpaka/` carry 212 specialisations:

| Category | Specialisations | Header |
|---|---:|---|
| `float` scalar | 39 | `math_impl.h` |
| `double` scalar and mixed real | 59 (39 + 20 mixed) | `math_impl_fp64.h` |
| `ulpgrad::complex` | 25 (23 + 2 mixed `Pow`) | `math_impl_complex.h` |
| `ulpgrad::fp64::complex` | 31 (23 + 8 mixed `Pow`) | `math_impl_fp64_complex.h` |
| `alpaka::Simd<float, W, S>` | 29 | `math_impl_simd.h` |
| `alpaka::Simd<double, W, S>` | 29 | `math_impl_fp64_simd.h` |
| Total | 212 | six headers plus `use.h` |

The 39 float functors are 39 of alpaka's 41 (the real ones; `Arg` and `Conj` are claimed for the
complex types). The other eight `float32` functions (`exp2`, `expm1`, `log1p`, `erfc`, `sigmoid`,
`silu`, `gelu_tanh`, `hypot`) have no functor and are called directly; `norm`, `proj` and `polar`
have none either.

The adapter needs C++20; the example and the `-DULPGRAD_BUILD_ALPAKA=ON` option need CMake 3.28+
(the core stays C++17 and CMake 3.18). Build the example from `examples/alpaka` with CMake and
Ninja: `-DULPGRAD_ALPAKA_EXAMPLE_WITH_CUDA=ON` or `OFF` for the backend, and optionally
`-DFETCHCONTENT_SOURCE_DIR_ALPAKA=<dir>` for an extracted pin.

`run.bat cpu` and `run.bat cuda` are the equivalent scripts. The measured run is on WSL2 (Linux).

The example pins alpaka `dev_v3.x` at commit `f008697fe6c9efc0e7ecad546cf25c93754e8fa9` (version
header 3.1.0, dated 2026-12-07) and fetches it with FetchContent: one 2.4 MB zip, 6.7 MB and
679 files extracted. The adapter installs with the package whether or not alpaka is present.

## alpaka verification and status

`examples/alpaka` builds four targets; the counters are computed inside the kernels on the CPU
(`CpuSerial`) and CUDA (`GpuCuda`) backends with the same executable:

| Target | What it checks | Counters |
|---|---|---:|
| `ulpgrad_alpaka_example` | 39 float, 39 fp64, 23 complex, 23 fp64 complex plus 2 ADL probes | 126/126 |
| `ulpgrad_alpaka_all_functions` | 47 functions, 48 outputs under every enabled CPU executor, bit for bit | parity |
| `ulpgrad_alpaka_extras` | 58 SIMD, 20 mixed real, 10 mixed complex `Pow` | 88/88 |
| `ulpgrad_alpaka_switch` | 8 groups, 114 checks per point, 8 points through `use.h` | 912/912 |

The 126 counters are the 124 specialisations wired one by one in the original target plus 2 ADL
probes; with the 88 extras, all 212 specialisations are checked against the direct call. The
switch target includes `use.h` in its own translation unit and compares public `alpaka::math::*`
calls bit for bit.

The adapter ran in WSL2 (Ubuntu 26.04.1, GCC 15.2.0, CUDA 12.4.131) on an `sm_75` GPU, CPU and CUDA
backends; a `-ftz=true` CUDA build prints the same counts. It also compiled and ran on seven GPU
architectures, one CUDA build per architecture (image `nvidia/cuda:12.8.1-devel-ubuntu24.04`, nvcc
12.8, GCC 13.3 host): `sm_75` Tesla T4, `sm_80` NVIDIA A100-SXM4-40GB, `sm_86` NVIDIA A10, `sm_89`
NVIDIA L4, `sm_90` NVIDIA H200, `sm_100` NVIDIA B200, `sm_120` NVIDIA RTX PRO 6000 Blackwell Server
Edition. The four targets pass on all seven, the 126 and 88 counters 8/8 each on Host and Cuda, the
switch 912/912, the CPU parity line PASS. The core device suites pass on the same seven
(43,886,841 parity comparisons, 0 mismatch; `data/modal-device-check.json`), and the declared
bounds stay the `sm_75` measurement. `ulpgrad` is bit-identical across host and device;
`alpaka::math` differs in the last bit.

Status: all targets green on CPU and CUDA in WSL2 and on seven GPU architectures; Windows does
not build because alpaka `dev_v3.x` at the pin fails there (MSVC on `#warning`, nvcc on `ssize_t`,
`__restrict`, `__attribute__` and `__pragma`).

Limits: wiring is not a bound check; the mixed, SIMD and complex adapters add no bound and
dispatch to the measured functions. No binary SIMD functor is claimed, the HIP and SYCL backends
were compiled only (no AMD or Intel GPU), and none of this is a speed claim; subnormal immunity is
the core FTZ check's job.
Details: [`docs/alpaka.md`](docs/alpaka.md).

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
(`include/ulpgrad/fp64/tables64.h`): 39 scalar functions plus `ulpgrad::fp64::complex` (7
operators, 6 C1 and 20 analytic functions); no `expm1`, `log1p`, vectors or `half`, and no
`float32` header includes it ([`docs/fp64.md`](docs/fp64.md)).

`docs/functions.md` carries the per-function semantics, the Windows `min`/`max` note and the
softmax recipe.

## Verification

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DULPGRAD_BUILD_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

45 host suites, 481 cases, warnings fatal on GCC, Clang, IntelLLVM and MSVC; host tests need no
GPU, and GoogleTest is fetched only with `ULPGRAD_BUILD_TESTS=ON`. On Windows use
`tools\local-ci.bat`; [`CONTRIBUTING.md`](CONTRIBUTING.md) has the `vcvars64` recipe.

```bash
bash tests/device/run.sh            # host vs device, then fp64
bash tests/device/run.sh --ftz      # -ftz=false vs -ftz=true
```

Device checks need a CUDA toolkit and a GPU and skip without one. `--ftz` compiles the same headers
with `-ftz=false` and `-ftz=true` and requires the same bits on the golden sample and on every
`float32` subnormal argument. On an AMD or Intel GPU, `tests/contrib/run.sh` runs the 80-slot
`float32` golden check for `hipcc` or `icpx`; see [`CONTRIBUTING.md`](CONTRIBUTING.md#running-the-device-check-on-your-gpu).

The golden reference is 80 files and 997,543 `float32` points plus 72 files and 1,142,821 `fp64`
points; `tools/measure_bounds.cpp` writes 111 records across 1,494,323 bound comparisons and
`tools/measure_bounds_fp64.cpp` writes 103 records across 1,621,563.

The seven-GPU record ([`data/modal-device-check.json`](data/modal-device-check.json)) passes on
`sm_75` to `sm_120` with 43,886,841 parity comparisons, 0 mismatch; the declared bounds stay the
`sm_75` measurement.

CI runs five jobs: host-only on Ubuntu and Windows, device-compile (CUDA 11.8), oneapi (icpx
2026.0) and hip-compile (ROCm 6.4.2, `gfx906`); none has a GPU. Matrix and records:
[`docs/portability.md`](docs/portability.md), [`docs/ftz.md`](docs/ftz.md),
[`docs/compiler-parity.md`](docs/compiler-parity.md); the version, tag, counts and structure are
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
- **`float32` is the product.** `fp64` and the alpaka adapters are opt-in; the fp64 line has no
  `expm1`, `log1p`, vectors or `half`. The adapter is verified on Linux/WSL2 only: Windows fails
  inside alpaka at the pin, and the HIP and SYCL backends were compiled only, not run (no AMD or
  Intel GPU).
- **The CPU is not where it wins.** Platform `expf` is already accurate on this sample; ulpgrad
  wins on the flat bound, identical host/device bits and the FTZ guarantee, not on speed.
- **Not the whole market.** AMD and Intel GPU devices are unverified; clang compiles device
  translation units to objects only; `sm_103` and `sm_121` need CUDA 12.9. See
  [`docs/portability.md`](docs/portability.md).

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
