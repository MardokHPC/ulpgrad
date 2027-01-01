# The alpaka 3 adapter

`include/ulpgrad/alpaka/math_impl.h` lets a kernel that runs under
[alpaka](https://github.com/alpaka-group/alpaka) call ulpgrad's `float` functions without changing
alpaka and without changing ulpgrad's core. `include/ulpgrad/alpaka/math_impl_fp64.h` does the same
for the thirty-nine `double` functions of the fp64 line, plus the twenty mixed `float`/`double`
forms promoted to `double`: a separate header, so `math_impl.h` stays the float one, and it
includes it for the shared `MathImpl` tag. `include/ulpgrad/alpaka/math_impl_complex.h` adds the
23 complex functors of `alpaka::math::Complex` for `ulpgrad::complex`, dispatching to `ulpgrad::*`,
including `Pow` on `(complex, float)` and `(float, complex)`;
`include/ulpgrad/alpaka/math_impl_fp64_complex.h` does the same for `ulpgrad::fp64::complex`,
dispatching to `ulpgrad::fp64::*`, including the double and cross-precision mixed `Pow` forms
promoted to double. `include/ulpgrad/alpaka/math_impl_simd.h` and
`include/ulpgrad/alpaka/math_impl_fp64_simd.h` add the 29 unary functors of alpaka's
`simd/math.hpp` for `alpaka::Simd<float, W, S>` and `alpaka::Simd<double, W, S>`, lane by lane.
`include/ulpgrad/alpaka/use.h` is the opt-in translation-unit switch: included in every
translation unit of the program before any alpaka header, it makes normal `alpaka::math::*` calls
on all six argument categories dispatch to `ulpgrad::alpaka::MathImpl`.

The six adapter headers carry 212 specializations in total: 39 `float`, 59 double-side (39
`double` plus 20 mixed real), 25 `ulpgrad::complex` (23 functors plus 2 mixed `Pow`), 31
`ulpgrad::fp64::complex` (23 functors plus 8 mixed `Pow`), 29 `Simd<float, W, S>` and 29
`Simd<double, W, S>`. `examples/alpaka/` is the proof, with its four targets in this order:
`ulpgrad_alpaka_example`, `ulpgrad_alpaka_all_functions`, `ulpgrad_alpaka_extras` and
`ulpgrad_alpaka_switch`. The original four kernels of the example print the `exp` and `log` bits
and check 126 wiring counters (41 float, 39 fp64, 23 complex, 23 fp64 complex): 124 in the
original target (39 float, 39 double, 23 complex, 23 fp64 complex) plus the 2 ADL probes. The
third target `ulpgrad_alpaka_extras` checks the 58 SIMD specializations (29 float and 29 double,
default and `EmuSimd` storage, 8 points per function), the 20 mixed real specializations and the
10 mixed complex `Pow` specializations through 88 extras counters, so the 212 specializations
are wired one by one (124 + 88). The fourth target `ulpgrad_alpaka_switch` includes `use.h` in
its own translation unit and checks representative calls of all six argument categories through
normal `alpaka::math::*` functions (8 groups, 114 checks per point, 8 points, 912/912 on the
measured run).

The adapter is opt-in. Nothing under `include/ulpgrad/` outside `include/ulpgrad/alpaka/` includes
alpaka, and the core stays C++17 with `cmake_minimum_required(VERSION 3.18)`.

## Versions

| Thing | Value |
|---|---|
| alpaka | branch `dev_v3.x`, commit `f008697fe6c9efc0e7ecad546cf25c93754e8fa9`, dated 2026-12-07, version header says 3.1.0 |
| Pin | `examples/alpaka/CMakeLists.txt`, `FetchContent` on the archive of that commit, 2.4 MB zipped / 6.7 MB and 679 files extracted |
| Language | C++20 for the example and the adapter, C++17 for everything else |
| Host of the measured run | WSL2, Ubuntu 26.04.1 LTS, kernel 6.18.58.1-microsoft-standard-WSL2 |
| Host compiler | GCC 15.2.0, both for the build and as the host compiler nvcc invokes (`/usr/bin/gcc` is `x86_64-linux-gnu-gcc-15`); `--gnu_version=130400` is only the version `cicc` is told to emulate |
| CUDA | 12.4.131, Ubuntu's `nvidia-cuda-toolkit`, `-arch=sm_75`; Windows floor is still 12.4 |
| GPU | RTX 2060 SUPER 8 GiB, Windows driver 610.88 passed through to WSL, no Linux driver installed |
| Seven-architecture run | image `nvidia/cuda:12.8.1-devel-ubuntu24.04`, nvcc 12.8.93, host GCC 13.3.0, cmake 3.28.3 and ninja 1.11.1, one container per GPU, `sm_75` to `sm_120`, 2026-12-30 |
| oneAPI compile-only | container `intel/oneapi:2026.0.0-devel-ubuntu24.04`, icpx 2026.0.0, 2026-12-31 |
| HIP compile-only | container `rocm/dev-ubuntu-24.04:6.4.2`, `hipcc` 6.4.43484 (AMD clang 19), cmake 3.28.3, ninja 1.11.1, `gfx906`, 2026-12-31 |
| CMake | 4.2.3 on the measured run; the example requires 3.28+, the core still 3.18; the two containers used cmake 3.28.3 |

The pin is a commit and not a branch on purpose: `dev_v3.x` moves, and everything below was read and
measured against this one.

## Status

| Piece | State |
|---|---|
| `include/ulpgrad/alpaka/math_impl.h` | compiles and dispatches the 39 `float` functors to ulpgrad, on the host and in device code |
| `include/ulpgrad/alpaka/math_impl_fp64.h` | compiles and dispatches the 39 `double` functors and the 20 mixed float/double forms to `ulpgrad::fp64`, on the host and in device code |
| `include/ulpgrad/alpaka/math_impl_complex.h` | compiles and dispatches the 23 complex functors plus the 2 float mixed `Pow` forms to `ulpgrad::*` for `ulpgrad::complex`, on the host and in device code |
| `include/ulpgrad/alpaka/math_impl_fp64_complex.h` | compiles and dispatches the 23 complex functors plus the 8 double/cross-precision mixed `Pow` forms to `ulpgrad::fp64::*` for `ulpgrad::fp64::complex`, on the host and in device code |
| `include/ulpgrad/alpaka/math_impl_simd.h` | compiles and dispatches the 29 unary SIMD functors lane by lane to `ulpgrad::*` for `alpaka::Simd<float, W, S>`, on the host and in device code |
| `include/ulpgrad/alpaka/math_impl_fp64_simd.h` | compiles and dispatches the 29 unary SIMD functors lane by lane to `ulpgrad::fp64::*` for `alpaka::Simd<double, W, S>`, on the host and in device code |
| `include/ulpgrad/alpaka/use.h` | opt-in translation-unit switch: normal `alpaka::math::*` calls on float, double, our complex types and Simd types dispatch to `MathImpl` when included in every translation unit of the program before any alpaka header |
| `examples/alpaka/` | compiles and runs four targets, CPU backend and CUDA backend, on WSL2; compiles for oneAPI (objects) and HIP (four targets linked), not run |
| CPU backend run | green: `api Host, device Cpu, executor alpaka::exec::CpuSerial`, 8/8 on all 126 original counters, 8/8 on all 88 extras counters, switch 912/912 |
| CPU executor parity | green: `CpuOmpBlocks`, `CpuTbbBlocks` and `CpuSerial`, 126 counters 8/8, 88 extras 8/8, switch 912/912, 0 bit mismatches over the 3,145,728 values of `ulpgrad_alpaka_all_functions` (47 functions, 48 outputs); see `docs/portability.md` |
| CUDA backend run | green: `api Cuda, device NvidiaGpu, executor alpaka::exec::GpuCuda`, 8/8 on all 126 original counters, 8/8 on all 88 extras counters, switch 912/912 |
| Seven-architecture run (seven architectures) | green on 2026-12-30: image `nvidia/cuda:12.8.1-devel-ubuntu24.04` (nvcc 12.8.93, host GCC 13.3.0), one CUDA build per architecture, `sm_75` to `sm_120`; four targets, 126 and 88 counters 8/8 on Host and Cuda, switch 912/912, CPU parity PASS; `data/modal-device-check.json` |
| oneAPI backend (compile-only) | four targets' objects compile with icpx 2026.0.0, `-fno-fast-math`, `-Werror`: 0 warnings, 146 s with `-j4`; the link (`opencl-aot --device=cpu`) did not finish in 420 s; not run, no Intel GPU |
| HIP backend (compile-only) | four targets compile and link (4/4, under 1 s each) with ROCm 6.4.2, `gfx906`, `-Werror`: 0 warnings; not run, no AMD GPU |
| Windows | does not build, and the reason is in alpaka: see [Windows](#windows) |

The adapter is header-only, so `find_package(ulpgrad)` installs it whether or not alpaka is present; a
consumer that never includes it never pays for it.

## Commands

The measured run was made inside WSL2, on the Ubuntu distro, from a copy of the tree in the Linux
filesystem (`~/ulpgrad-alpaka-complete`, the six-header adapter tree): building through `/mnt/c`
works but pays the 9p filesystem on every file. The alpaka pin was already extracted by an earlier
run and passed through `FETCHCONTENT_SOURCE_DIR_ALPAKA`; without that variable the first configure
downloads the archive. The build has four targets, in this order: `ulpgrad_alpaka_example` (the
original 126 counters), `ulpgrad_alpaka_all_functions` (CPU executor parity),
`ulpgrad_alpaka_extras` (the 88 SIMD and mixed counters) and `ulpgrad_alpaka_switch` (the 114
switch checks per point through `ulpgrad/alpaka/use.h`).

```bash
# inside WSL: copy the branch into the Linux filesystem, .git not needed
cd /path/to/ulpgrad
mkdir -p ~/ulpgrad-alpaka-complete
tar -cf - --exclude=.git --exclude='build*' --exclude='*.exe' --exclude='*.obj' . | (cd ~/ulpgrad-alpaka-complete && tar -xf -)
cd ~/ulpgrad-alpaka-complete/examples/alpaka
ALPAKA_SRC=~/ulpgrad-alpaka/examples/alpaka/build-cuda/_deps/alpaka-src

# host-only build, no CUDA language at all
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DULPGRAD_ALPAKA_EXAMPLE_WITH_CUDA=OFF \
      -DFETCHCONTENT_SOURCE_DIR_ALPAKA="$ALPAKA_SRC"
cmake --build build-cpu
./build-cpu/ulpgrad_alpaka_example
./build-cpu/ulpgrad_alpaka_extras
./build-cpu/ulpgrad_alpaka_switch

# the CUDA backend, same executables run both backends
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DULPGRAD_ALPAKA_EXAMPLE_WITH_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES=75 \
      -DFETCHCONTENT_SOURCE_DIR_ALPAKA="$ALPAKA_SRC"
cmake --build build-cuda
./build-cuda/ulpgrad_alpaka_example
./build-cuda/ulpgrad_alpaka_extras
./build-cuda/ulpgrad_alpaka_switch
```

The same CUDA build was also measured with `-ftz=true` in `build-cuda-ftz` (the flag is in
`build.ninja`) and prints the same counts on the Host and Cuda backends: 126 counters 8/8 on
`ulpgrad_alpaka_example`, 88 8/8 on `ulpgrad_alpaka_extras`, 912/912 on `ulpgrad_alpaka_switch`:

```bash
# the CUDA backend under -ftz=true, same three executables and counters
cmake -S . -B build-cuda-ftz -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DULPGRAD_ALPAKA_EXAMPLE_WITH_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES=75 \
      -DCMAKE_CUDA_FLAGS=-ftz=true \
      -DFETCHCONTENT_SOURCE_DIR_ALPAKA="$ALPAKA_SRC"
cmake --build build-cuda-ftz
./build-cuda-ftz/ulpgrad_alpaka_example
./build-cuda-ftz/ulpgrad_alpaka_extras
./build-cuda-ftz/ulpgrad_alpaka_switch
```

On Windows the same thing is behind two scripts, which fail today for the reason in
[Windows](#windows):

```bat
examples\alpaka\run.bat cpu
examples\alpaka\run.bat cuda
```

`run.bat` finds the toolchain through `experiments/find_toolchain.bat`, configures Ninja in
`build-cpu` or `build-cuda`, builds, and runs. From the repository root the same target is behind one
option, `OFF` by default:

```bat
cmake -S . -B build -DULPGRAD_BUILD_ALPAKA=ON
```

Flags the example sets on its own, with the reason:

| Flag | Why |
|---|---|
| `alpaka_DEP_CUDA=ON\|OFF` | the only switch that decides whether the CUDA backend is compiled in |
| `ULPGRAD_ALPAKA_EXAMPLE_WITH_OMP=OFF` | sets `alpaka_DEP_OMP`; the default keeps the CPU side at `exec::cpuSerial`, because with an MSVC host compiler alpaka passes `-Xcompiler -fopenmp` to nvcc and `cl.exe` rejects it |
| `ULPGRAD_ALPAKA_EXAMPLE_WITH_TBB=OFF` | sets `alpaka_DEP_TBB`; not needed for the default run, and off is alpaka's default anyway |
| `ULPGRAD_ALPAKA_EXAMPLE_WITH_ONEAPI=OFF` | sets `alpaka_DEP_ONEAPI`; needs the SYCL compiler (`-DCMAKE_CXX_COMPILER=icpx`, `IntelLLVM` checked at configure) and turns the CUDA backend off, because alpaka links one GPU API per target; measured with `-fno-fast-math` and compile-only (the link runs `opencl-aot`) |
| `ULPGRAD_ALPAKA_EXAMPLE_WITH_HIP=OFF` | sets `alpaka_DEP_HIP`; finds `hipcc` or a HIP-capable `clang++` (`-DCMAKE_PREFIX_PATH=/opt/rocm`, `-DCMAKE_HIP_ARCHITECTURES=gfx906`) and turns the CUDA backend off; the two GPU options cannot both be `ON` |
| `CMAKE_CUDA_ARCHITECTURES=native` | the default in `run.bat`; one machine, one GPU. On Linux pass `75` explicitly |
| `EXCLUDE_FROM_ALL` on the alpaka FetchContent | keeps alpaka's headers out of this project's install tree; it needs CMake 3.28 and the example refuses to configure below that |

On a Linux host compiler the two executor options can be turned on with
`-DULPGRAD_ALPAKA_EXAMPLE_WITH_OMP=ON -DULPGRAD_ALPAKA_EXAMPLE_WITH_TBB=ON`: the existing
example then prints its `exp` / `log` tables and wiring checks under every enabled executor, and
`ulpgrad_alpaka_all_functions` (`src/all_functions.cpp`) compares all forty-seven float32 scalar
functions (forty-eight outputs, complex layer excluded) bit for bit across them (recorded in
`docs/portability.md`); the float adapter covers 39 of alpaka's 41 functors, and the two complex
adapters claim the 23 complex functors each (float32 and fp64). The `extras` and `switch` targets
also run under every enabled executor on the CPU and CUDA backends; their checks are computed
inside the kernels like the original counters.

### Seven architectures

The four targets also build and run on seven GPU architectures, one container per architecture, each
with its own CUDA build (`-DCMAKE_CUDA_ARCHITECTURES=<cc>`), the six core device suites in the same
container. The six core suites and these targets run in one container per architecture.

The run of 2026-12-30 at `327105d` covered `sm_75` to `sm_120` (Tesla T4, NVIDIA A100-SXM4-40GB,
NVIDIA A10, NVIDIA L4, NVIDIA H200, NVIDIA B200, NVIDIA RTX PRO 6000 Blackwell Server Edition; the
`sm_90` request was answered with an H200): configure 6.4-11.3 s, build
56.4-417.8 s, four runs 0.8-4.0 s per arch, container 107.2-674.9 s; four targets 4/4 PASS on all
seven, 126 and 88 counters at 8/8 and the switch at 912/912 on Host and Cuda, CPU parity PASS. The
image installs cmake 3.28.3 and ninja 1.11.1 from Ubuntu 24.04 and the container fetches the pinned
alpaka archive with FetchContent. Results in `data/modal-device-check.json` and
`data/modal-device-check.md`.

### oneAPI and HIP (compile-only)

Both options are off by default, turn the CUDA backend off when enabled and cannot both be `ON`.
No AMD or Intel GPU was available: the targets were compiled, not run, and no bound is claimed on
those devices.

```bash
# oneAPI backend, objects only (icpx 2026.0.0 container; the device link runs opencl-aot)
cmake -S examples/alpaka -B build-oneapi-example -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_COMPILER=icpx \
      -DCMAKE_CXX_FLAGS="-Wall -Wextra -Wpedantic -Werror -fno-fast-math" \
      -DULPGRAD_ALPAKA_EXAMPLE_WITH_ONEAPI=ON
cmake --build build-oneapi-example --target \
  CMakeFiles/ulpgrad_alpaka_example.dir/src/main.cpp.o \
  CMakeFiles/ulpgrad_alpaka_all_functions.dir/src/all_functions.cpp.o \
  CMakeFiles/ulpgrad_alpaka_extras.dir/src/extras.cpp.o \
  CMakeFiles/ulpgrad_alpaka_switch.dir/src/switch.cpp.o

# HIP backend, compile and link (rocm/dev-ubuntu-24.04:6.4.2 container)
cmake -S examples/alpaka -B build-hip -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DULPGRAD_ALPAKA_EXAMPLE_WITH_HIP=ON \
      -DCMAKE_PREFIX_PATH=/opt/rocm \
      -DCMAKE_HIP_ARCHITECTURES=gfx906 \
      -DGPU_TARGETS=gfx906 \
      -DCMAKE_CXX_FLAGS="-Wall -Wextra -Wpedantic -Werror" \
      -DCMAKE_HIP_FLAGS="-Wall -Wextra -Wpedantic -Werror"
cmake --build build-hip
```

| step | oneAPI (icpx 2026.0.0) | HIP (ROCm 6.4.2, `gfx906`) |
|---|---|---|
| toolchain install | in the image (cmake, ninja, python3 apt) | cmake 3.28.3 + ninja 1.11.1, 42 s |
| configure | 4.0 s | 8 s |
| objects, sequential | 47.7 / 43.2 / 47.3 / 21.2 s = 159 s | 49 / 22 / 37 / 46 s = 154 s (107 s with `-Werror`) |
| objects, `-j4` | 146 s | not measured |
| link | not finished in 420 s (`opencl-aot --device=cpu`) | 4/4 rc 0, under 1 s each |
| warnings with `-Werror` | 0 | 0 |
| run | not run | not run |
| CPU default unaffected | OMP OFF 5.0 / 25.4 s, OMP ON 4.2 / 20.4, TBB ON 3.8 / 25.4; 126 / 88 counters 8/8, switch 912/912, `all_functions` PASS | default CPU/CUDA configuration unchanged |

icpx's device pass has two limits, recorded in
[`portability.md`](portability.md#hip-and-sycl-compile-only): a call to any function named `sqrt`
(or `/`) is rewritten to `llvm.fpbuiltin.sqrt.f32` (`fdiv.f32`), and the default fast model
(FTZ/DAZ, reassociation) applies in device code, which is why the example and the CI SYCL steps
use `-fno-fast-math`.

## What it proves

1. A kernel written for alpaka can call `ulpgrad::exp` / `ulpgrad::log` and get the ulpgrad answer,
   on the CPU backend and on the CUDA backend, with no change to alpaka and no change to the header.
   It works because `ULPGRAD_HD` makes every function `__host__ __device__` under nvcc, which is the
   same thing alpaka's own `ALPAKA_FN_ACC` does.
2. `ulpgrad::alpaka::MathImpl` plugs into alpaka's internal functors: the 39 `float` specializations
   (`Exp`, `Log`, `Log2`, `Rsqrt`, `Sqrt`, `Cbrt`, `Tanh`, `Sinh`, `Cosh`, `Asinh`, `Acosh`, `Atanh`,
   `Erf`, `Sin`, `Cos`, `SinCos`, `Tan`, `Atan`, `Atan2`, `Asin`, `Acos`, `Log10`, `Pow`, `Fmod`,
   `Remainder`, `Fma`, `Abs`, `Copysign`, `Isnan`, `Isinf`, `Isfinite`, `Ceil`, `Floor`, `Trunc`,
   `Round`, `Lround`, `Llround`, `Min`, `Max`) all dispatch to ulpgrad,
   and any other argument type falls through to alpaka's primary template instead of narrowing to
   `float`. The 59 double-side specializations of `math_impl_fp64.h` — the same 39 functor list
   dispatching to `ulpgrad::fp64::`, plus the 20 mixed float/double forms of `Atan2`, `Pow`, `Fmod`,
   `Remainder`, `Copysign`, `Min`, `Max` and `Fma` promoted to double — are keyed on the same
   `MathImpl` tag: alpaka's `math.hpp` at the pin declares every functor as a primary template over
   `T_MathImpl` and the argument types and carries no explicit `float` or `double` specialization of
   its own, so the sets coexist and a consumer includes one header or both. The 25 specializations
   of `math_impl_complex.h` — every functor `alpaka::math::Complex` lists, `Arg` and `Conj` included,
   plus the two float mixed `Pow` forms — accept only `ulpgrad::complex` and dispatch to
   `ulpgrad::*` on the same tag; a consumer includes that header when it wants them. The 31 fp64
   complex specializations of `math_impl_fp64_complex.h` are the same functor list keyed on
   `ulpgrad::fp64::complex`, plus the two double mixed forms and the six cross-precision `Pow` forms
   promoted to double, each dispatching to its `ulpgrad::fp64::` function (or to
   `ulpgrad::fp64::pow`) on the same tag. `math_impl_simd.h` and `math_impl_fp64_simd.h` add 29
   partial specializations each on `alpaka::Simd<float, W, S>` and `alpaka::Simd<double, W, S>`:
   every unary functor `alpaka/simd/math.hpp` defines at the pin (`Abs`, `Sin`, `Acosh`, `Asinh`,
   `Sinh`, `Atan`, `Trunc`, `Isinf`, `Isfinite`, `Atanh`, `Tanh`, `Cbrt`, `Ceil`, `Round`, `Lround`,
   `Llround`, `Exp`, `Sqrt`, `Cos`, `Cosh`, `Erf`, `Floor`, `Log`, `Log2`, `Log10`, `Tan`, `Acos`,
   `Asin`, `Isnan`) dispatches lane by lane to the scalar function of the lane type and stores the
   result back into the same `Simd` type, with the scalar fallback conversion for the bool and
   integer results; these partial specializations are more specialized than alpaka's generic
   `ALPAKA_SIMD_MATH_UNARY_OP` partial specialization, which can call `std::` on native storage.
3. **The 212 specializations are wired to ulpgrad**: 126 counters in the original target (41
   float — 39 float functors plus the 2 ADL probes — 39 fp64, 23 complex, 23 fp64 complex), 88 in
   `ulpgrad_alpaka_extras` (58 SIMD, 20 mixed real, 10 mixed complex `Pow`). That is 124
   specializations in the original target (39 float, 39 double, 23 complex, 23 fp64 complex) wired
   one by one plus the 2 ADL probes = 126 counters, and 88 extras, so all 212 are covered; each is
   compared bit for bit with the direct call inside the kernel on the CPU and CUDA backends, with
   default and explicit `EmuSimd` storage for SIMD.
4. **`ulpgrad/alpaka/use.h` routes normal `alpaka::math::*` calls in a translation unit.** The
   switch target includes it before any alpaka header and checks representative calls through the
   public `alpaka::math::*` functions on `float`, `double`, `ulpgrad::complex`,
   `ulpgrad::fp64::complex`, `Simd<float,4>` and `Simd<double,4>`: 8 groups, 114 checks per point
   over 8 points, 912/912 on both backends. The header is opt-in; a program that includes it must
   include it in every translation unit of the program, before any alpaka header, because mixing
   translation units with and without the switch violates the ODR on the `alpaka::math::*`
   instantiations. Without it alpaka's default math path is unchanged.
5. The two answers are different, and the example prints both bit patterns and the ULP distance so
   the difference is visible instead of argued.
6. **ulpgrad returns the same bits on the CPU and on the GPU**, which is the property the library
   claims and the one `alpaka::math` does not have: in the table below the `ulpgrad` columns of the
   two backends are identical, the `alpaka::math` columns are not.

## Measured output

Host-only build, `api Host, device Cpu, executor alpaka::exec::CpuSerial`:

```text
exp
  x              ulpgrad::exp   bits        alpaka::math::exp bits         dULP
  -3              0.049787067    0x3d4bed86  0.049787067    0x3d4bed86      0
  -1              0.36787945     0x3ebc5ab2  0.36787945     0x3ebc5ab2      0
  -0.5            0.60653067     0x3f1b4598  0.60653067     0x3f1b4598      0
  0               1              0x3f800000  1              0x3f800000      0
  0.5             1.6487212      0x3fd3094c  1.6487212      0x3fd3094c      0
  1               2.7182817      0x402df854  2.7182817      0x402df854      0
  2               7.3890562      0x40ec7326  7.3890562      0x40ec7326      0
  10              22026.467      0x46ac14ef  22026.465      0x46ac14ee      1

log
  x              ulpgrad::log   bits        alpaka::math::log bits         dULP
  -3              nan            0x7fc00000  nan            0xffc00000      -
  -1              nan            0x7fc00000  nan            0xffc00000      -
  -0.5            nan            0x7fc00000  nan            0xffc00000      -
  0               -inf           0xff800000  -inf           0xff800000      0
  0.5             -0.69314718    0xbf317218  -0.69314718    0xbf317218      0
  1               0              0x00000000  0              0x00000000      0
  2               0.69314718     0x3f317218  0.69314718     0x3f317218      0
  10              2.3025851      0x40135d8e  2.3025851      0x40135d8e      0

wiring on the device, 8 points
  Exp::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::exp : 8/8
  Log::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::log : 8/8
  ADL through alpaka::math::exp(probe::TaggedFloat) : 8/8
  ADL through alpaka::math::log(probe::TaggedFloat) : 8/8
  Log2::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::log2 : 8/8
  Rsqrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::rsqrt : 8/8
  Tanh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::tanh : 8/8
  Erf::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::erf : 8/8
  Sin::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::sin : 8/8
  Cos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::cos : 8/8
  SinCos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::sincos : 8/8
  Atan2::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::atan2 : 8/8
  Asin::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::asin : 8/8
  Acos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::acos : 8/8
  Pow::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::pow : 8/8
  Sqrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::sqrt : 8/8
  Cbrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::cbrt : 8/8
  Tan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::tan : 8/8
  Atan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::atan : 8/8
  Sinh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::sinh : 8/8
  Cosh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::cosh : 8/8
  Asinh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::asinh : 8/8
  Acosh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::acosh : 8/8
  Atanh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::atanh : 8/8
  Log10::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::log10 : 8/8
  Fmod::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fmod : 8/8
  Remainder::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::remainder : 8/8
  Fma::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fma : 8/8
  Abs::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::abs : 8/8
  Copysign::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::copysign : 8/8
  Isnan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::isnan : 8/8
  Isinf::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::isinf : 8/8
  Isfinite::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::isfinite : 8/8
  Ceil::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::ceil : 8/8
  Floor::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::floor : 8/8
  Trunc::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::trunc : 8/8
  Round::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::round : 8/8
  Lround::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::lround : 8/8
  Llround::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::llround : 8/8
  Min::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::min : 8/8
  Max::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::max : 8/8

fp64 wiring on the device, 8 points
  fp64 Exp::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::exp : 8/8
  fp64 Log::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::log : 8/8
  fp64 Log2::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::log2 : 8/8
  fp64 Rsqrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::rsqrt : 8/8
  fp64 Tanh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::tanh : 8/8
  fp64 Erf::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::erf : 8/8
  fp64 Sin::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::sin : 8/8
  fp64 Cos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::cos : 8/8
  fp64 SinCos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::sincos : 8/8
  fp64 Atan2::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::atan2 : 8/8
  fp64 Asin::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::asin : 8/8
  fp64 Acos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::acos : 8/8
  fp64 Pow::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::pow : 8/8
  fp64 Sqrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::sqrt : 8/8
  fp64 Cbrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::cbrt : 8/8
  fp64 Tan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::tan : 8/8
  fp64 Atan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::atan : 8/8
  fp64 Sinh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::sinh : 8/8
  fp64 Cosh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::cosh : 8/8
  fp64 Asinh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::asinh : 8/8
  fp64 Acosh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::acosh : 8/8
  fp64 Atanh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::atanh : 8/8
  fp64 Log10::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::log10 : 8/8
  fp64 Fmod::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::fmod : 8/8
  fp64 Remainder::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::remainder : 8/8
  fp64 Fma::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::fma : 8/8
  fp64 Abs::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::abs : 8/8
  fp64 Copysign::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::copysign : 8/8
  fp64 Isnan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::isnan : 8/8
  fp64 Isinf::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::isinf : 8/8
  fp64 Isfinite::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::isfinite : 8/8
  fp64 Ceil::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::ceil : 8/8
  fp64 Floor::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::floor : 8/8
  fp64 Trunc::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::trunc : 8/8
  fp64 Round::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::round : 8/8
  fp64 Lround::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::lround : 8/8
  fp64 Llround::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::llround : 8/8
  fp64 Min::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::min : 8/8
  fp64 Max::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::max : 8/8

complex wiring on the device, 8 points
  Complex Abs::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::abs : 8/8
  Complex Acos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::acos : 8/8
  Complex Acosh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::acosh : 8/8
  Complex Arg::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::arg : 8/8
  Complex Asin::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::asin : 8/8
  Complex Asinh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::asinh : 8/8
  Complex Atan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::atan : 8/8
  Complex Atanh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::atanh : 8/8
  Complex Conj::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::conj : 8/8
  Complex Cos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::cos : 8/8
  Complex Cosh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::cosh : 8/8
  Complex Exp::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::exp : 8/8
  Complex Log::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::log : 8/8
  Complex Log2::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::log2 : 8/8
  Complex Log10::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::log10 : 8/8
  Complex Pow::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::pow : 8/8
  Complex Rsqrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::rsqrt : 8/8
  Complex Sin::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::sin : 8/8
  Complex Sinh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::sinh : 8/8
  Complex SinCos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::sincos : 8/8
  Complex Sqrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::sqrt : 8/8
  Complex Tan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::tan : 8/8
  Complex Tanh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::tanh : 8/8

fp64 complex wiring on the device, 8 points
  Fp64Complex Abs::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::abs : 8/8
  Fp64Complex Acos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::acos : 8/8
  Fp64Complex Acosh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::acosh : 8/8
  Fp64Complex Arg::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::arg : 8/8
  Fp64Complex Asin::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::asin : 8/8
  Fp64Complex Asinh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::asinh : 8/8
  Fp64Complex Atan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::atan : 8/8
  Fp64Complex Atanh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::atanh : 8/8
  Fp64Complex Conj::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::conj : 8/8
  Fp64Complex Cos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::cos : 8/8
  Fp64Complex Cosh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::cosh : 8/8
  Fp64Complex Exp::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::exp : 8/8
  Fp64Complex Log::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::log : 8/8
  Fp64Complex Log2::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::log2 : 8/8
  Fp64Complex Log10::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::log10 : 8/8
  Fp64Complex Pow::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::pow : 8/8
  Fp64Complex Rsqrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::rsqrt : 8/8
  Fp64Complex Sin::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::sin : 8/8
  Fp64Complex Sinh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::sinh : 8/8
  Fp64Complex SinCos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::sincos : 8/8
  Fp64Complex Sqrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::sqrt : 8/8
  Fp64Complex Tan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::tan : 8/8
  Fp64Complex Tanh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::tanh : 8/8
```

CUDA build, the same executable, second backend — `api Cuda, device NvidiaGpu, executor alpaka::exec::GpuCuda`:

```text
exp
  x              ulpgrad::exp   bits        alpaka::math::exp bits         dULP
  -3              0.049787067    0x3d4bed86  0.049787067    0x3d4bed86      0
  -1              0.36787945     0x3ebc5ab2  0.36787948     0x3ebc5ab3      1
  -0.5            0.60653067     0x3f1b4598  0.60653067     0x3f1b4598      0
  0               1              0x3f800000  1              0x3f800000      0
  0.5             1.6487212      0x3fd3094c  1.6487212      0x3fd3094c      0
  1               2.7182817      0x402df854  2.7182817      0x402df854      0
  2               7.3890562      0x40ec7326  7.3890562      0x40ec7326      0
  10              22026.467      0x46ac14ef  22026.467      0x46ac14ef      0

log
  x              ulpgrad::log   bits        alpaka::math::log bits         dULP
  -3              nan            0x7fc00000  nan            0x7fffffff      -
  -1              nan            0x7fc00000  nan            0x7fffffff      -
  -0.5            nan            0x7fc00000  nan            0x7fffffff      -
  0               -inf           0xff800000  -inf           0xff800000      0
  0.5             -0.69314718    0xbf317218  -0.69314718    0xbf317218      0
  1               0              0x00000000  0              0x00000000      0
  2               0.69314718     0x3f317218  0.69314718     0x3f317218      0
  10              2.3025851      0x40135d8e  2.3025851      0x40135d8e      0

wiring on the device, 8 points
  Exp::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::exp : 8/8
  Log::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::log : 8/8
  ADL through alpaka::math::exp(probe::TaggedFloat) : 8/8
  ADL through alpaka::math::log(probe::TaggedFloat) : 8/8
  Log2::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::log2 : 8/8
  Rsqrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::rsqrt : 8/8
  Tanh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::tanh : 8/8
  Erf::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::erf : 8/8
  Sin::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::sin : 8/8
  Cos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::cos : 8/8
  SinCos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::sincos : 8/8
  Atan2::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::atan2 : 8/8
  Asin::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::asin : 8/8
  Acos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::acos : 8/8
  Pow::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::pow : 8/8
  Sqrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::sqrt : 8/8
  Cbrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::cbrt : 8/8
  Tan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::tan : 8/8
  Atan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::atan : 8/8
  Sinh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::sinh : 8/8
  Cosh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::cosh : 8/8
  Asinh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::asinh : 8/8
  Acosh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::acosh : 8/8
  Atanh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::atanh : 8/8
  Log10::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::log10 : 8/8
  Fmod::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fmod : 8/8
  Remainder::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::remainder : 8/8
  Fma::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fma : 8/8
  Abs::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::abs : 8/8
  Copysign::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::copysign : 8/8
  Isnan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::isnan : 8/8
  Isinf::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::isinf : 8/8
  Isfinite::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::isfinite : 8/8
  Ceil::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::ceil : 8/8
  Floor::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::floor : 8/8
  Trunc::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::trunc : 8/8
  Round::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::round : 8/8
  Lround::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::lround : 8/8
  Llround::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::llround : 8/8
  Min::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::min : 8/8
  Max::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::max : 8/8

fp64 wiring on the device, 8 points
  fp64 Exp::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::exp : 8/8
  fp64 Log::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::log : 8/8
  fp64 Log2::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::log2 : 8/8
  fp64 Rsqrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::rsqrt : 8/8
  fp64 Tanh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::tanh : 8/8
  fp64 Erf::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::erf : 8/8
  fp64 Sin::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::sin : 8/8
  fp64 Cos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::cos : 8/8
  fp64 SinCos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::sincos : 8/8
  fp64 Atan2::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::atan2 : 8/8
  fp64 Asin::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::asin : 8/8
  fp64 Acos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::acos : 8/8
  fp64 Pow::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::pow : 8/8
  fp64 Sqrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::sqrt : 8/8
  fp64 Cbrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::cbrt : 8/8
  fp64 Tan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::tan : 8/8
  fp64 Atan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::atan : 8/8
  fp64 Sinh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::sinh : 8/8
  fp64 Cosh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::cosh : 8/8
  fp64 Asinh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::asinh : 8/8
  fp64 Acosh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::acosh : 8/8
  fp64 Atanh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::atanh : 8/8
  fp64 Log10::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::log10 : 8/8
  fp64 Fmod::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::fmod : 8/8
  fp64 Remainder::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::remainder : 8/8
  fp64 Fma::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::fma : 8/8
  fp64 Abs::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::abs : 8/8
  fp64 Copysign::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::copysign : 8/8
  fp64 Isnan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::isnan : 8/8
  fp64 Isinf::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::isinf : 8/8
  fp64 Isfinite::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::isfinite : 8/8
  fp64 Ceil::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::ceil : 8/8
  fp64 Floor::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::floor : 8/8
  fp64 Trunc::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::trunc : 8/8
  fp64 Round::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::round : 8/8
  fp64 Lround::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::lround : 8/8
  fp64 Llround::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::llround : 8/8
  fp64 Min::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::min : 8/8
  fp64 Max::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::max : 8/8

complex wiring on the device, 8 points
  Complex Abs::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::abs : 8/8
  Complex Acos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::acos : 8/8
  Complex Acosh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::acosh : 8/8
  Complex Arg::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::arg : 8/8
  Complex Asin::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::asin : 8/8
  Complex Asinh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::asinh : 8/8
  Complex Atan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::atan : 8/8
  Complex Atanh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::atanh : 8/8
  Complex Conj::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::conj : 8/8
  Complex Cos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::cos : 8/8
  Complex Cosh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::cosh : 8/8
  Complex Exp::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::exp : 8/8
  Complex Log::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::log : 8/8
  Complex Log2::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::log2 : 8/8
  Complex Log10::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::log10 : 8/8
  Complex Pow::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::pow : 8/8
  Complex Rsqrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::rsqrt : 8/8
  Complex Sin::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::sin : 8/8
  Complex Sinh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::sinh : 8/8
  Complex SinCos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::sincos : 8/8
  Complex Sqrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::sqrt : 8/8
  Complex Tan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::tan : 8/8
  Complex Tanh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::tanh : 8/8

fp64 complex wiring on the device, 8 points
  Fp64Complex Abs::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::abs : 8/8
  Fp64Complex Acos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::acos : 8/8
  Fp64Complex Acosh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::acosh : 8/8
  Fp64Complex Arg::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::arg : 8/8
  Fp64Complex Asin::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::asin : 8/8
  Fp64Complex Asinh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::asinh : 8/8
  Fp64Complex Atan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::atan : 8/8
  Fp64Complex Atanh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::atanh : 8/8
  Fp64Complex Conj::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::conj : 8/8
  Fp64Complex Cos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::cos : 8/8
  Fp64Complex Cosh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::cosh : 8/8
  Fp64Complex Exp::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::exp : 8/8
  Fp64Complex Log::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::log : 8/8
  Fp64Complex Log2::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::log2 : 8/8
  Fp64Complex Log10::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::log10 : 8/8
  Fp64Complex Pow::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::pow : 8/8
  Fp64Complex Rsqrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::rsqrt : 8/8
  Fp64Complex Sin::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::sin : 8/8
  Fp64Complex Sinh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::sinh : 8/8
  Fp64Complex SinCos::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::sincos : 8/8
  Fp64Complex Sqrt::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::sqrt : 8/8
  Fp64Complex Tan::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::tan : 8/8
  Fp64Complex Tanh::Op<ulpgrad::alpaka::MathImpl> == ulpgrad::fp64::tanh : 8/8
```

What the four tables say, read row by row and not summed:

- **`ulpgrad` is bit-identical across the two backends** on all sixteen values, `0x3d4bed86` through
  `0x46ac14ef`. That is GCC 15.2 on the host and `nvcc 12.4` with the same GCC 15.2 as its host compiler on
  the device, in one process.
- **`alpaka::math` is not**: `exp(-1)` is `0x3ebc5ab2` on the host and `0x3ebc5ab3` on the device, and
  `exp(10)` is `0x46ac14ee` on the host and `0x46ac14ef` on the device. One ULP each way, in opposite
  directions, from `std::exp` versus `::expf`.
- **`ulpgrad` is not always the correctly rounded answer, and does not claim to be.** At `x = 10` the
  host `std::exp` is exact and ulpgrad is 1 ULP high — inside the declared 1 ULP bound, and visible
  here rather than argued.
- **NaN payloads differ and the column shows it**: ulpgrad's `log` of a negative returns
  `0x7fc00000` on both backends, the host `std::log` returns `0xffc00000` (sign bit set) and the device
  `::logf` returns `0x7fffffff`. All three are NaN; the dULP column prints `-` because a payload is not
  a distance. This is why the wiring counters compare NaN-aware values and not bits.

The 126 counters at the bottom are computed **inside the kernels** and written to a buffer, so
they prove the adapter where the code runs, not on the host. On the float side, all 39 wired functor
specializations — `Exp`, `Log`, `Log2`, `Rsqrt`, `Tanh`, `Erf`, `Sin`, `Cos`, `SinCos` (both
outputs), `Atan2`, `Asin`, `Acos`, `Pow`, `Sqrt`, `Cbrt`, `Tan`, `Atan`, `Sinh`, `Cosh`, `Asinh`,
`Acosh`, `Atanh`, `Log10`, `Fmod`, `Remainder`, `Fma`, `Abs`, `Copysign`, `Isnan`, `Isinf`,
`Isfinite`, `Ceil`, `Floor`, `Trunc`, `Round`, `Lround`, `Llround`, `Min` and `Max` — return what
the direct call returns, and the two ADL probes on `probe::TaggedFloat` go through `alpaka::math`
and land in the same place. On the fp64 side, a second kernel wires **all 39** specializations of
`math_impl_fp64.h` against `ulpgrad::fp64::*`: `SinCos` compares both outputs, the binary and ternary
functors take the same `(x, y)` point as the float ones, and the predicates and `lround`/`llround`
compare their `bool` and integer results directly. There is no ADL probe for `double`, for the same
reason there is none that could redirect a `float`: a built-in type has no associated namespace.
On the complex side, a third kernel (`ComplexProbeKernel`) wires **all 23** specializations of
`math_impl_complex.h` against the direct `ulpgrad::*` calls on 8 points `(z, w)`: `Abs` and `Arg`
compare a `float`, the 19 complex-returning functors compare both components, `SinCos` compares both
outputs in sin/cos order, and `Pow` compares the `(complex, complex)` result of `(z, w)`. The 23
complex rows are identical on the CPU and CUDA backends. On the fp64 complex side, a fourth kernel
(`Fp64ComplexProbeKernel`) wires **all 23** specializations of `math_impl_fp64_complex.h` against
the direct `ulpgrad::fp64::*` calls on the same 8 points `(z, w)`: `Abs` and `Arg` compare a
`double`, the 19 complex-returning functors compare both components of `ulpgrad::fp64::complex`,
`SinCos` compares both outputs in sin/cos order, and `Pow` compares the `(complex, complex)` result
of `(z, w)`. The 23 fp64 complex rows are identical on the CPU and CUDA backends.

### Extras output (88 counters, SIMD and mixed forms)

`ulpgrad_alpaka_extras` runs three kernels on the same 8 points. `SimdProbeKernel` checks the 29
`Simd<float, 4>` and 29 `Simd<double, 4>` partial specializations lane by lane, bit for bit against
`ulpgrad::*` and `ulpgrad::fp64::*`, with the default storage and with an explicit
`alpaka::internal::EmuSimd` storage: `Lround`, `Llround`, `Isinf`, `Isfinite` and `Isnan` are
compared after the conversion to the lane type, as the adapter performs it. The 58 Simd counters
cover 8 points × 4 lanes per function. `MixedRealProbeKernel` checks the 20 mixed real
specializations (`Atan2`, `Pow`, `Fmod`, `Remainder`, `Copysign`, `Min`, `Max` in both float/double
orders and the six mixed `Fma` triples) bit for bit against `ulpgrad::fp64::*`.
`MixedComplexProbeKernel` checks the 10 mixed complex `Pow` specializations against the direct
`ulpgrad::pow` / `ulpgrad::fp64::pow` call, including the six cross-precision pairs. The same 88
counters are 8/8 on the CPU and CUDA backends (see [Extras measured output](#extras-measured-output)).

### Switch output (114 checks per point through `alpaka::math::*`)

`ulpgrad_alpaka_switch` includes `<ulpgrad/alpaka/use.h>` before any alpaka header. Eight small
kernels call the public `alpaka::math::*` functions on `float`, `double`, mixed float/double,
`ulpgrad::complex`, `ulpgrad::fp64::complex`, mixed complex `Pow`, `Simd<float,4>` and
`Simd<double,4>` and compare every result bit for bit with the direct ulpgrad call. The groups
check 22 float functors, 22 double functors, 10 mixed real specializations, 13 `ulpgrad::complex`
functors, 13 `ulpgrad::fp64::complex` functors, all 10 mixed complex `Pow` forms, 12
`Simd<float,4>` functors and 12 `Simd<double,4>` functors: 114 checks per point, 8 points,
912/912 on the CPU and CUDA backends. The 212 specializations are wired one by one: 124 in the
original target plus the 2 ADL probes = 126 counters, and 88 in `ulpgrad_alpaka_extras`; this
target proves the switch routing on every category.

### Extras measured output

`ulpgrad_alpaka_extras`, host-only build, `api Host, device Cpu, executor alpaka::exec::CpuSerial`:

```text
backend: api Host, device Cpu, executor alpaka::exec::CpuSerial

simd wiring on the device, 8 points
  Simd<float,4> Abs == ulpgrad::abs : 8/8
  Simd<double,4> Abs == ulpgrad::fp64::abs : 8/8
  Simd<float,4> Sin == ulpgrad::sin : 8/8
  Simd<double,4> Sin == ulpgrad::fp64::sin : 8/8
  Simd<float,4> Acosh == ulpgrad::acosh : 8/8
  Simd<double,4> Acosh == ulpgrad::fp64::acosh : 8/8
  Simd<float,4> Asinh == ulpgrad::asinh : 8/8
  Simd<double,4> Asinh == ulpgrad::fp64::asinh : 8/8
  Simd<float,4> Sinh == ulpgrad::sinh : 8/8
  Simd<double,4> Sinh == ulpgrad::fp64::sinh : 8/8
  Simd<float,4> Atan == ulpgrad::atan : 8/8
  Simd<double,4> Atan == ulpgrad::fp64::atan : 8/8
  Simd<float,4> Trunc == ulpgrad::trunc : 8/8
  Simd<double,4> Trunc == ulpgrad::fp64::trunc : 8/8
  Simd<float,4> Isinf == ulpgrad::isinf : 8/8
  Simd<double,4> Isinf == ulpgrad::fp64::isinf : 8/8
  Simd<float,4> Isfinite == ulpgrad::isfinite : 8/8
  Simd<double,4> Isfinite == ulpgrad::fp64::isfinite : 8/8
  Simd<float,4> Atanh == ulpgrad::atanh : 8/8
  Simd<double,4> Atanh == ulpgrad::fp64::atanh : 8/8
  Simd<float,4> Tanh == ulpgrad::tanh : 8/8
  Simd<double,4> Tanh == ulpgrad::fp64::tanh : 8/8
  Simd<float,4> Cbrt == ulpgrad::cbrt : 8/8
  Simd<double,4> Cbrt == ulpgrad::fp64::cbrt : 8/8
  Simd<float,4> Ceil == ulpgrad::ceil : 8/8
  Simd<double,4> Ceil == ulpgrad::fp64::ceil : 8/8
  Simd<float,4> Round == ulpgrad::round : 8/8
  Simd<double,4> Round == ulpgrad::fp64::round : 8/8
  Simd<float,4> Lround == ulpgrad::lround : 8/8
  Simd<double,4> Lround == ulpgrad::fp64::lround : 8/8
  Simd<float,4> Llround == ulpgrad::llround : 8/8
  Simd<double,4> Llround == ulpgrad::fp64::llround : 8/8
  Simd<float,4> Exp == ulpgrad::exp : 8/8
  Simd<double,4> Exp == ulpgrad::fp64::exp : 8/8
  Simd<float,4> Sqrt == ulpgrad::sqrt : 8/8
  Simd<double,4> Sqrt == ulpgrad::fp64::sqrt : 8/8
  Simd<float,4> Cos == ulpgrad::cos : 8/8
  Simd<double,4> Cos == ulpgrad::fp64::cos : 8/8
  Simd<float,4> Cosh == ulpgrad::cosh : 8/8
  Simd<double,4> Cosh == ulpgrad::fp64::cosh : 8/8
  Simd<float,4> Erf == ulpgrad::erf : 8/8
  Simd<double,4> Erf == ulpgrad::fp64::erf : 8/8
  Simd<float,4> Floor == ulpgrad::floor : 8/8
  Simd<double,4> Floor == ulpgrad::fp64::floor : 8/8
  Simd<float,4> Log == ulpgrad::log : 8/8
  Simd<double,4> Log == ulpgrad::fp64::log : 8/8
  Simd<float,4> Log2 == ulpgrad::log2 : 8/8
  Simd<double,4> Log2 == ulpgrad::fp64::log2 : 8/8
  Simd<float,4> Log10 == ulpgrad::log10 : 8/8
  Simd<double,4> Log10 == ulpgrad::fp64::log10 : 8/8
  Simd<float,4> Tan == ulpgrad::tan : 8/8
  Simd<double,4> Tan == ulpgrad::fp64::tan : 8/8
  Simd<float,4> Acos == ulpgrad::acos : 8/8
  Simd<double,4> Acos == ulpgrad::fp64::acos : 8/8
  Simd<float,4> Asin == ulpgrad::asin : 8/8
  Simd<double,4> Asin == ulpgrad::fp64::asin : 8/8
  Simd<float,4> Isnan == ulpgrad::isnan : 8/8
  Simd<double,4> Isnan == ulpgrad::fp64::isnan : 8/8

mixed real wiring on the device, 8 points
  Mixed Atan2<float, double> == ulpgrad::fp64::atan2 : 8/8
  Mixed Atan2<double, float> == ulpgrad::fp64::atan2 : 8/8
  Mixed Pow<float, double> == ulpgrad::fp64::pow : 8/8
  Mixed Pow<double, float> == ulpgrad::fp64::pow : 8/8
  Mixed Fmod<float, double> == ulpgrad::fp64::fmod : 8/8
  Mixed Fmod<double, float> == ulpgrad::fp64::fmod : 8/8
  Mixed Remainder<float, double> == ulpgrad::fp64::remainder : 8/8
  Mixed Remainder<double, float> == ulpgrad::fp64::remainder : 8/8
  Mixed Copysign<float, double> == ulpgrad::fp64::copysign : 8/8
  Mixed Copysign<double, float> == ulpgrad::fp64::copysign : 8/8
  Mixed Min<float, double> == ulpgrad::fp64::min : 8/8
  Mixed Min<double, float> == ulpgrad::fp64::min : 8/8
  Mixed Max<float, double> == ulpgrad::fp64::max : 8/8
  Mixed Max<double, float> == ulpgrad::fp64::max : 8/8
  Mixed Fma<float, float, double> == ulpgrad::fp64::fma : 8/8
  Mixed Fma<float, double, float> == ulpgrad::fp64::fma : 8/8
  Mixed Fma<double, float, float> == ulpgrad::fp64::fma : 8/8
  Mixed Fma<float, double, double> == ulpgrad::fp64::fma : 8/8
  Mixed Fma<double, float, double> == ulpgrad::fp64::fma : 8/8
  Mixed Fma<double, double, float> == ulpgrad::fp64::fma : 8/8

mixed complex wiring on the device, 8 points
  Complex Pow<complex, float> == ulpgrad::pow : 8/8
  Complex Pow<float, complex> == ulpgrad::pow : 8/8
  Fp64Complex Pow<fp64::complex, double> == ulpgrad::fp64::pow : 8/8
  Fp64Complex Pow<double, fp64::complex> == ulpgrad::fp64::pow : 8/8
  MixedPow<complex, double> == ulpgrad::fp64::pow : 8/8
  MixedPow<double, complex> == ulpgrad::fp64::pow : 8/8
  MixedPow<fp64::complex, float> == ulpgrad::fp64::pow : 8/8
  MixedPow<float, fp64::complex> == ulpgrad::fp64::pow : 8/8
  MixedPow<complex, fp64::complex> == ulpgrad::fp64::pow : 8/8
  MixedPow<fp64::complex, complex> == ulpgrad::fp64::pow : 8/8
```

`ulpgrad_alpaka_extras`, CUDA build, `api Cuda, device NvidiaGpu, executor alpaka::exec::GpuCuda`:

```text
backend: api Cuda, device NvidiaGpu, executor alpaka::exec::GpuCuda

simd wiring on the device, 8 points
  Simd<float,4> Abs == ulpgrad::abs : 8/8
  Simd<double,4> Abs == ulpgrad::fp64::abs : 8/8
  Simd<float,4> Sin == ulpgrad::sin : 8/8
  Simd<double,4> Sin == ulpgrad::fp64::sin : 8/8
  Simd<float,4> Acosh == ulpgrad::acosh : 8/8
  Simd<double,4> Acosh == ulpgrad::fp64::acosh : 8/8
  Simd<float,4> Asinh == ulpgrad::asinh : 8/8
  Simd<double,4> Asinh == ulpgrad::fp64::asinh : 8/8
  Simd<float,4> Sinh == ulpgrad::sinh : 8/8
  Simd<double,4> Sinh == ulpgrad::fp64::sinh : 8/8
  Simd<float,4> Atan == ulpgrad::atan : 8/8
  Simd<double,4> Atan == ulpgrad::fp64::atan : 8/8
  Simd<float,4> Trunc == ulpgrad::trunc : 8/8
  Simd<double,4> Trunc == ulpgrad::fp64::trunc : 8/8
  Simd<float,4> Isinf == ulpgrad::isinf : 8/8
  Simd<double,4> Isinf == ulpgrad::fp64::isinf : 8/8
  Simd<float,4> Isfinite == ulpgrad::isfinite : 8/8
  Simd<double,4> Isfinite == ulpgrad::fp64::isfinite : 8/8
  Simd<float,4> Atanh == ulpgrad::atanh : 8/8
  Simd<double,4> Atanh == ulpgrad::fp64::atanh : 8/8
  Simd<float,4> Tanh == ulpgrad::tanh : 8/8
  Simd<double,4> Tanh == ulpgrad::fp64::tanh : 8/8
  Simd<float,4> Cbrt == ulpgrad::cbrt : 8/8
  Simd<double,4> Cbrt == ulpgrad::fp64::cbrt : 8/8
  Simd<float,4> Ceil == ulpgrad::ceil : 8/8
  Simd<double,4> Ceil == ulpgrad::fp64::ceil : 8/8
  Simd<float,4> Round == ulpgrad::round : 8/8
  Simd<double,4> Round == ulpgrad::fp64::round : 8/8
  Simd<float,4> Lround == ulpgrad::lround : 8/8
  Simd<double,4> Lround == ulpgrad::fp64::lround : 8/8
  Simd<float,4> Llround == ulpgrad::llround : 8/8
  Simd<double,4> Llround == ulpgrad::fp64::llround : 8/8
  Simd<float,4> Exp == ulpgrad::exp : 8/8
  Simd<double,4> Exp == ulpgrad::fp64::exp : 8/8
  Simd<float,4> Sqrt == ulpgrad::sqrt : 8/8
  Simd<double,4> Sqrt == ulpgrad::fp64::sqrt : 8/8
  Simd<float,4> Cos == ulpgrad::cos : 8/8
  Simd<double,4> Cos == ulpgrad::fp64::cos : 8/8
  Simd<float,4> Cosh == ulpgrad::cosh : 8/8
  Simd<double,4> Cosh == ulpgrad::fp64::cosh : 8/8
  Simd<float,4> Erf == ulpgrad::erf : 8/8
  Simd<double,4> Erf == ulpgrad::fp64::erf : 8/8
  Simd<float,4> Floor == ulpgrad::floor : 8/8
  Simd<double,4> Floor == ulpgrad::fp64::floor : 8/8
  Simd<float,4> Log == ulpgrad::log : 8/8
  Simd<double,4> Log == ulpgrad::fp64::log : 8/8
  Simd<float,4> Log2 == ulpgrad::log2 : 8/8
  Simd<double,4> Log2 == ulpgrad::fp64::log2 : 8/8
  Simd<float,4> Log10 == ulpgrad::log10 : 8/8
  Simd<double,4> Log10 == ulpgrad::fp64::log10 : 8/8
  Simd<float,4> Tan == ulpgrad::tan : 8/8
  Simd<double,4> Tan == ulpgrad::fp64::tan : 8/8
  Simd<float,4> Acos == ulpgrad::acos : 8/8
  Simd<double,4> Acos == ulpgrad::fp64::acos : 8/8
  Simd<float,4> Asin == ulpgrad::asin : 8/8
  Simd<double,4> Asin == ulpgrad::fp64::asin : 8/8
  Simd<float,4> Isnan == ulpgrad::isnan : 8/8
  Simd<double,4> Isnan == ulpgrad::fp64::isnan : 8/8

mixed real wiring on the device, 8 points
  Mixed Atan2<float, double> == ulpgrad::fp64::atan2 : 8/8
  Mixed Atan2<double, float> == ulpgrad::fp64::atan2 : 8/8
  Mixed Pow<float, double> == ulpgrad::fp64::pow : 8/8
  Mixed Pow<double, float> == ulpgrad::fp64::pow : 8/8
  Mixed Fmod<float, double> == ulpgrad::fp64::fmod : 8/8
  Mixed Fmod<double, float> == ulpgrad::fp64::fmod : 8/8
  Mixed Remainder<float, double> == ulpgrad::fp64::remainder : 8/8
  Mixed Remainder<double, float> == ulpgrad::fp64::remainder : 8/8
  Mixed Copysign<float, double> == ulpgrad::fp64::copysign : 8/8
  Mixed Copysign<double, float> == ulpgrad::fp64::copysign : 8/8
  Mixed Min<float, double> == ulpgrad::fp64::min : 8/8
  Mixed Min<double, float> == ulpgrad::fp64::min : 8/8
  Mixed Max<float, double> == ulpgrad::fp64::max : 8/8
  Mixed Max<double, float> == ulpgrad::fp64::max : 8/8
  Mixed Fma<float, float, double> == ulpgrad::fp64::fma : 8/8
  Mixed Fma<float, double, float> == ulpgrad::fp64::fma : 8/8
  Mixed Fma<double, float, float> == ulpgrad::fp64::fma : 8/8
  Mixed Fma<float, double, double> == ulpgrad::fp64::fma : 8/8
  Mixed Fma<double, float, double> == ulpgrad::fp64::fma : 8/8
  Mixed Fma<double, double, float> == ulpgrad::fp64::fma : 8/8

mixed complex wiring on the device, 8 points
  Complex Pow<complex, float> == ulpgrad::pow : 8/8
  Complex Pow<float, complex> == ulpgrad::pow : 8/8
  Fp64Complex Pow<fp64::complex, double> == ulpgrad::fp64::pow : 8/8
  Fp64Complex Pow<double, fp64::complex> == ulpgrad::fp64::pow : 8/8
  MixedPow<complex, double> == ulpgrad::fp64::pow : 8/8
  MixedPow<double, complex> == ulpgrad::fp64::pow : 8/8
  MixedPow<fp64::complex, float> == ulpgrad::fp64::pow : 8/8
  MixedPow<float, fp64::complex> == ulpgrad::fp64::pow : 8/8
  MixedPow<complex, fp64::complex> == ulpgrad::fp64::pow : 8/8
  MixedPow<fp64::complex, complex> == ulpgrad::fp64::pow : 8/8
```

### Switch measured output

`ulpgrad_alpaka_switch`, host-only build, `api Host, device Cpu, executor alpaka::exec::CpuSerial`:

```text
backend: api Host, device Cpu, executor alpaka::exec::CpuSerial

switch wiring on the device, 8 points
  float scalar (representative functors) : 176/176
  double scalar (representative functors) : 176/176
  mixed float/double real (representative specializations) : 80/80
  ulpgrad::complex (representative functors) : 104/104
  ulpgrad::fp64::complex (representative functors) : 104/104
  mixed complex Pow (all 10 forms) : 80/80
  Simd<float,4> (representative functors) : 96/96
  Simd<double,4> (representative functors) : 96/96
  all alpaka::math::* call checks : 912/912
```

`ulpgrad_alpaka_switch`, CUDA build, `api Cuda, device NvidiaGpu, executor alpaka::exec::GpuCuda`:

```text
backend: api Cuda, device NvidiaGpu, executor alpaka::exec::GpuCuda

switch wiring on the device, 8 points
  float scalar (representative functors) : 176/176
  double scalar (representative functors) : 176/176
  mixed float/double real (representative specializations) : 80/80
  ulpgrad::complex (representative functors) : 104/104
  ulpgrad::fp64::complex (representative functors) : 104/104
  mixed complex Pow (all 10 forms) : 80/80
  Simd<float,4> (representative functors) : 96/96
  Simd<double,4> (representative functors) : 96/96
  all alpaka::math::* call checks : 912/912
```

## What it does not prove

- **Not that the default `alpaka::math` path changes.** Without including `ulpgrad/alpaka/use.h`
  in every translation unit of the program, before any alpaka header, `alpaka::math::exp(float)` is
  still `StlMath` on the host and `CudaHipMath` on a device. `use.h` must be included in every
  translation unit of the program, and mixing translation units with and without the switch
  violates the ODR on the `alpaka::math::*` instantiations.
- **Not that the example builds on Windows.** It does not, for reasons that live in alpaka; see
  [Windows](#windows). The run above is WSL2.
- **No ULP bound is claimed for `alpaka::math`.** The adapter gives a function that has one; alpaka's
  own path has none. The mixed, SIMD and complex adapters add no measurement of their own either:
  the bounds are the scalar fp64 bounds in [`fp64.md`](fp64.md) and the complex bounds in
  [`functions.md`](functions.md) and [`fp64.md`](fp64.md), measured by their own suites and device
  checks.
- **The double, mixed, SIMD and complex wiring is wiring.** The counters and checks show that each
  specialization returns what the direct `ulpgrad::*` / `ulpgrad::fp64::*` call returns on the CPU
  and CUDA backends; wiring is not a bound check. Host/device parity of the scalar fp64 and complex
  functions themselves is the device check's job (`docs/fp64.md`).
- **No bound is added by the mixed complex `Pow` forms.** They compose the measured
  `ulpgrad::pow(complex, complex)` and `ulpgrad::fp64::pow(complex, complex)` with exact
  float-to-double conversions and an exact real-to-complex zero imaginary part; no new public
  function, golden file or bound was created. No mixed operators or other mixed complex functors
  are claimed (only `Pow`), and no specialization targets `alpaka::math::Complex`: ulpgrad's own
  complex types are the complex types used with the adapter.
- **No binary SIMD functors.** At the pin `alpaka/simd/math.hpp` defines only the 29 unary
  functors; the SIMD adapter claims those and no binary operation. The SIMD specializations are
  lane-by-lane scalar calls, not a new vectorized kernel and not a speed claim.
- **HIP and SYCL are compile-only.** `MathImpl` is one type; the switch names `api::Host`,
  `api::Cuda`, `api::Hip` and `api::OneApi`. With `-DULPGRAD_ALPAKA_EXAMPLE_WITH_HIP=ON` the
  four targets compile and link for `gfx906` (ROCm 6.4.2, 4/4); with
  `-DULPGRAD_ALPAKA_EXAMPLE_WITH_ONEAPI=ON` the four objects compile with icpx 2026.0.0 and
  the device link does not finish on the CPU-only container. Neither backend ran on a device:
  there is no AMD or Intel GPU here, so no counter and no bound is claimed on them; the icpx
  device-pass limits are in [`portability.md`](portability.md#hip-and-sycl-compile-only).
- **Not a speed claim.** No benchmark was run, and none of this makes `exp` faster than libdevice.
- **Not that the example's counters exercise subnormals.** The default build uses nvcc's default
  flags, so `-ftz=false`. A build with `-DCMAKE_CUDA_FLAGS=-ftz=true` in `build-cuda-ftz` prints
  the same counts on Host and Cuda — 126 counters 8/8, 88 extras 8/8, switch 912/912 — on the
  same normal-range points. The subnormal immunity of the functions is measured by the core device
  check (`bash tests/device/run.sh --ftz`, [`ftz.md`](ftz.md)), not here: PASS, 0 mismatches
  between `-ftz=false` and `-ftz=true` on the golden sample, the subnormal sweep and host/device,
  and 0 points past the declared bound, the complex block included (1,019,632 golden points and
  134,217,728 subnormal placements).

## Why not `alpaka::math`

`alpaka::math` is not a competitor: it is the portability layer, and it is good at that. It has no
bound to compete with.

1. **Nothing is measured.** Every operation forwards to `std::` on the host (`StlMath`,
   `include/alpaka/math/internal/stlMathImpl.hpp`) and to the C intrinsic on the device
   (`CudaHipMath`, `include/alpaka/api/unifiedCudaHip/math.hpp:255`). The number a reviewer wants —
   "how wrong is this, at worst" — does not exist anywhere in alpaka, and cannot: it would be a
   property of the C library plus the driver.
2. **Host and device differ in the last bit, and here it is measured.** `alpaka::math::exp` picks its
   implementation from `thisApi()` (`include/alpaka/api/api.hpp:26`): on the host that is `StlMath`,
   which calls `std::exp`; in device code it is `CudaHipMath`, which calls `::expf`. Two different
   implementations, two different last bits: in [Measured output](#measured-output) `exp(-1)` lands on
   `0x3ebc5ab2` on the host and `0x3ebc5ab3` on the device, `exp(10)` on `0x46ac14ee` and
   `0x46ac14ef`. Nothing in alpaka compares them.
3. **A consumer cannot select ulpgrad for one `float` call through `alpaka::math`, only per
   translation unit.** `alpaka::math::exp` builds its implementation from
   `trait::getMathImpl(thisApi())` (`include/alpaka/math.hpp:17`), and `GetMathImpl` maps each *api*
   to one implementation (`include/alpaka/api/trait.hpp:20`): the primary template gives `StlMath`,
   and `api/cuda/math.hpp:14`, `api/hip/math.hpp:14` and `api/oneApi/math.hpp:14` explicitly
   specialize `GetMathImpl::Op` for `Cuda`, `Hip` and `OneApi` to `cudaHipMath`. `thisApi()`
   (`include/alpaka/api/api.hpp:26-37`) returns only one of the four built-in api types, never a
   consumer-defined api, so there is no custom-api route either. The two real routes are the opt-in
   translation-unit switch shipped as `include/ulpgrad/alpaka/use.h` and a consumer-side override of
   the same four api types; the switch is the supported one, and it changes every `alpaka::math`
   call in the program (it must be included in every translation unit of the program, before any
   alpaka header; mixing translation units with and without it violates the ODR on the
   `alpaka::math::*` instantiations), not the ones that want a bound (call ulpgrad directly or the
   `Op<MathImpl, ...>` functors for per-call selection).

## How the injection actually works in alpaka 3

Read from the pinned commit, not from memory, and each statement has its file and line:

- Every operation is a functor `X::Op<T_MathImpl, T_Arg>` and the implementation is the first
  parameter: `include/alpaka/math/internal/math.hpp:19-37`,
  `template<typename T_MathImpl, typename T_Arg> struct Op`. When
  `std::same_as<T_MathImpl, StlMath>` the body pulls `std::` into scope with `using std::exp;`
  (`:29`); for any other implementation it is the plain unqualified call (`:34`).
- Not `StlMath` therefore means **ADL on the argument**. That is the documented way to supply your own
  math, and alpaka tests it with an enum-typed argument in
  `test/unit/math/ADL.cpp`.
- ADL works on a class or enum type, because it looks in the argument's namespace. A `float` has no
  associated namespace, so `alpaka::math::exp(3.0f)` can never reach a `ulp…` function through ADL,
  however it is declared. `examples/alpaka/src/main.cpp` carries both halves: `probe::TaggedFloat` is
  redirected through `alpaka::math` and counted, `float` is not.
- The implementation itself comes from the api, not from the accelerator: `thisApi()` is a
  compile-time switch on the compilation pass (`include/alpaka/api/api.hpp:26-37`) and
  `GetMathImpl::Op` maps `api::Host` to `stlMath` and `api::Cuda` / `api::Hip` / `api::OneApi` to
  `cudaHipMath` (`include/alpaka/api/cuda/math.hpp:14`, `…/hip/math.hpp:14`,
  `…/oneApi/math.hpp:14`). There is no per-accelerator `MathImpl` parameter in this design.
- Consequence for a consumer that owns its own `alpaka::concepts::Api` type: there is no route
  through `thisApi()`. `thisApi()` returns only `api::Host`, `api::Cuda`, `api::Hip` or
  `api::OneApi` (`include/alpaka/api/api.hpp:26-37`), selected by the compilation pass, so a
  consumer-defined api is never observed by `alpaka::math`. The real options are the opt-in switch in
  `ulpgrad/alpaka/use.h` or a consumer-side specialization of `GetMathImpl::Op` on those four built-in
  api types; the latter cannot re-specialize `Op<api::Cuda>`, `Op<api::Hip>` or `Op<api::OneApi>` at
  this pin because `api/{cuda,hip,oneApi}/math.hpp` already explicitly specialize them (included
  unconditionally through `api/math.hpp`), which is why the switch uses the primary-template
  specialization for `Op<api::Host>` and non-template `getMathImpl` overloads for the other three.

### Which functions the adapter covers

`Exp`, `Log`, `Log2`, `Rsqrt`, `Sqrt`, `Cbrt`, `Tanh`, `Sinh`, `Cosh`, `Asinh`, `Acosh`, `Atanh`,
`Erf`, `Sin`, `Cos`, `SinCos`, `Tan`, `Atan`, `Atan2`, `Asin`, `Acos`, `Log10`, `Pow`, `Fmod`,
`Remainder`, `Fma`, `Abs`, `Copysign`, `Isnan`, `Isinf`, `Isfinite`, `Ceil`, `Floor`, `Trunc`,
`Round`, `Lround`, `Llround`, `Min`, `Max` — thirty-nine of ulpgrad's
forty-seven `float32` functions, because those are the functors alpaka has. The other eight
(`exp2`, `expm1`, `log1p`, `erfc`, `sigmoid`, `silu`, `gelu_tanh` and `hypot`) have no
`alpaka::math` counterpart at this commit; a kernel calls `ulpgrad::expm1` and the rest directly,
which is what point 1 above is about.

The count runs the other way too. `include/alpaka/math/internal/math.hpp` at the pin defines 41
functors, and the 2 left over are the two complex ones (`Arg`, `Conj`). `math_impl.h` claims the 39
real functors for `float`; `Atan2`, `Pow`, `Fmod`, `Remainder`, `Copysign`, `Min` and `Max` claim
`(float, float)`, `Fma` claims `(float, float, float)`, and every other type falls through to
alpaka's primary template.

`math_impl_fp64.h` claims the same 39 functors for `double`, and nothing is left out: the fp64 line
has exactly those 39 functions, every one of them with an alpaka functor, so the double adapter
covers the whole line. It also claims the 20 mixed float/double forms: `Op<MathImpl, float, double>`
and `Op<MathImpl, double, float>` for each of the seven binary functors, and the six mixed triples
of `Fma` out of the eight combinations, all promoted to `double` and dispatched to
`ulpgrad::fp64::*` (see [Mixed real forms](#mixed-real-forms)). `Arg` and `Conj` stay out of the
float and double headers (the complex adapter claims them for `ulpgrad::complex`), and `expm1`,
`log1p` and `erfc` do not exist in the fp64 line to be covered. The specializations are
`Op<MathImpl, ...>` on the same `ulpgrad::alpaka::MathImpl` tag: the functor templates at the pin
have no explicit `float` or `double` specialization anywhere, so nothing is being replaced. No bound
is added here: the fp64 numbers are the ones in [`fp64.md`](fp64.md).

`math_impl_complex.h` claims the 23 functors `alpaka::math::Complex` lists — `Abs` through `Tanh`,
`Arg` and `Conj` included — for `ulpgrad::complex`, plus the two float mixed `Pow` forms; see
[Complex functors](#complex-functors). `math_impl_fp64_complex.h` claims the same 23 functors for
`ulpgrad::fp64::complex`, plus the double and cross-precision mixed `Pow` forms; see
[Complex fp64 functors](#complex-fp64-functors). `math_impl_simd.h` and `math_impl_fp64_simd.h`
claim the 29 unary functors of `alpaka/simd/math.hpp` each for `alpaka::Simd<float, W, S>` and
`alpaka::Simd<double, W, S>`; see [SIMD functors](#simd-functors). No bound is added in any of
these headers: the float32 complex bounds are in [`functions.md`](functions.md) and the fp64 bounds
in [`fp64.md`](fp64.md).

## Complex functors

`include/ulpgrad/alpaka/math_impl_complex.h` claims the 23 functors `alpaka/math/Complex.hpp` lists
for `ulpgrad::complex` (the three `Pow` forms count as one functor), plus the two float mixed `Pow`
forms `(complex, float)` and `(float, complex)`. All specializations live in
`alpaka::math::internal` on the `ulpgrad::alpaka::MathImpl` tag; the header includes
`ulpgrad/alpaka/math_impl.h` for the tag and the C++20 gate, and `ulpgrad/complex.h` for the
functions. `MathImpl` below is `ulpgrad::alpaka::MathImpl` and `C` is `ulpgrad::complex`.

| Functor | `Op` specialization | Returns | Dispatches to |
|---|---|---|---|
| `Abs` | `Abs::Op<MathImpl, C>` | `float` | `ulpgrad::abs(z)` |
| `Acos` | `Acos::Op<MathImpl, C>` | `C` | `ulpgrad::acos(z)` |
| `Acosh` | `Acosh::Op<MathImpl, C>` | `C` | `ulpgrad::acosh(z)` |
| `Arg` | `Arg::Op<MathImpl, C>` | `float` | `ulpgrad::arg(z)` |
| `Asin` | `Asin::Op<MathImpl, C>` | `C` | `ulpgrad::asin(z)` |
| `Asinh` | `Asinh::Op<MathImpl, C>` | `C` | `ulpgrad::asinh(z)` |
| `Atan` | `Atan::Op<MathImpl, C>` | `C` | `ulpgrad::atan(z)` |
| `Atanh` | `Atanh::Op<MathImpl, C>` | `C` | `ulpgrad::atanh(z)` |
| `Conj` | `Conj::Op<MathImpl, C>` | `C` | `ulpgrad::conj(z)` |
| `Cos` | `Cos::Op<MathImpl, C>` | `C` | `ulpgrad::cos(z)` |
| `Cosh` | `Cosh::Op<MathImpl, C>` | `C` | `ulpgrad::cosh(z)` |
| `Exp` | `Exp::Op<MathImpl, C>` | `C` | `ulpgrad::exp(z)` |
| `Log` | `Log::Op<MathImpl, C>` | `C` | `ulpgrad::log(z)` |
| `Log2` | `Log2::Op<MathImpl, C>` | `C` | `ulpgrad::log2(z)` |
| `Log10` | `Log10::Op<MathImpl, C>` | `C` | `ulpgrad::log10(z)` |
| `Pow` | `Pow::Op<MathImpl, C, C>` | `C` | `ulpgrad::pow(base, exponent)` |
| `Pow` | `Pow::Op<MathImpl, C, float>` | `C` | `ulpgrad::pow(base, C{exponent, 0.0f})` |
| `Pow` | `Pow::Op<MathImpl, float, C>` | `C` | `ulpgrad::pow(C{base, 0.0f}, exponent)` |
| `Rsqrt` | `Rsqrt::Op<MathImpl, C>` | `C` | `ulpgrad::rsqrt(z)` |
| `Sin` | `Sin::Op<MathImpl, C>` | `C` | `ulpgrad::sin(z)` |
| `Sinh` | `Sinh::Op<MathImpl, C>` | `C` | `ulpgrad::sinh(z)` |
| `SinCos` | `SinCos::Op<MathImpl, C>` | `void` | `ulpgrad::sincos(z, &resultSin, &resultCos)` |
| `Sqrt` | `Sqrt::Op<MathImpl, C>` | `C` | `ulpgrad::sqrt(z)` |
| `Tan` | `Tan::Op<MathImpl, C>` | `C` | `ulpgrad::tan(z)` |
| `Tanh` | `Tanh::Op<MathImpl, C>` | `C` | `ulpgrad::tanh(z)` |

Nineteen unary functors return `ulpgrad::complex`, `Abs` and `Arg` return `float`, `SinCos` takes
`(MathImpl, C const&, C&, C&)` and writes both outputs in sin/cos order, and `Pow` takes two complex
arguments or a complex and a real float; the mixed float forms build the exact complex `{v, 0.0f}`
and call the measured `ulpgrad::pow(complex, complex)`. The complex list is exactly those 23: `Pow`
has three forms in alpaka (`complex-complex`, `complex-real`, `real-complex`) and all three are
claimed for float. `norm`, `polar` and `proj` exist in alpaka's `Complex.hpp` but have no functor in
`math.hpp`, and `Min`, `Max`, `Fma`, `Fmod` and `Remainder` are not defined for complex in alpaka;
none of them is claimed for `ulpgrad::complex`. The double and cross-precision mixed `Pow` forms
live in [Complex fp64 functors](#complex-fp64-functors); no other mixed complex operator is claimed.

Conflict check: alpaka's own complex functor specializations at the pin are partial specializations
`Op<T_MathImpl, Complex<T>>` (and the three `Pow` forms) under
`#if ALPAKA_LANG_CUDA || ALPAKA_LANG_HIP || ALPAKA_LANG_SYCL` in
`include/alpaka/math/internal/Complex.hpp`, keyed on `alpaka::math::Complex<T>`. That type is not
`ulpgrad::complex`, so those partial specializations do not match our argument type and the full
specializations on `ulpgrad::complex` do not overlap them; no specialization targets
`alpaka::math::Complex`, which is left untouched and is not the type used here. The adapter header
does not include `alpaka/math/Complex.hpp`.

## Complex fp64 functors

`include/ulpgrad/alpaka/math_impl_fp64_complex.h` claims the same 23 functors `alpaka/math/Complex.hpp`
lists for `ulpgrad::fp64::complex` (the three `Pow` forms count as one functor), plus the two double
mixed `Pow` forms and the six cross-precision `Pow` forms involving `ulpgrad::complex`, all promoted
to double. All specializations live in `alpaka::math::internal` on the
`ulpgrad::alpaka::MathImpl` tag; the header includes `ulpgrad/alpaka/math_impl_fp64.h` for the tag
and the C++20 gate, `ulpgrad/complex.h` for the float complex operand type and
`ulpgrad/fp64/complex.h` for the functions. `MathImpl` below is `ulpgrad::alpaka::MathImpl` and
`C64` is `ulpgrad::fp64::complex`; `C` is `ulpgrad::complex`.

| Functor | `Op` specialization | Returns | Dispatches to |
|---|---|---|---|
| `Abs` | `Abs::Op<MathImpl, C64>` | `double` | `ulpgrad::fp64::abs(z)` |
| `Acos` | `Acos::Op<MathImpl, C64>` | `C64` | `ulpgrad::fp64::acos(z)` |
| `Acosh` | `Acosh::Op<MathImpl, C64>` | `C64` | `ulpgrad::fp64::acosh(z)` |
| `Arg` | `Arg::Op<MathImpl, C64>` | `double` | `ulpgrad::fp64::arg(z)` |
| `Asin` | `Asin::Op<MathImpl, C64>` | `C64` | `ulpgrad::fp64::asin(z)` |
| `Asinh` | `Asinh::Op<MathImpl, C64>` | `C64` | `ulpgrad::fp64::asinh(z)` |
| `Atan` | `Atan::Op<MathImpl, C64>` | `C64` | `ulpgrad::fp64::atan(z)` |
| `Atanh` | `Atanh::Op<MathImpl, C64>` | `C64` | `ulpgrad::fp64::atanh(z)` |
| `Conj` | `Conj::Op<MathImpl, C64>` | `C64` | `ulpgrad::fp64::conj(z)` |
| `Cos` | `Cos::Op<MathImpl, C64>` | `C64` | `ulpgrad::fp64::cos(z)` |
| `Cosh` | `Cosh::Op<MathImpl, C64>` | `C64` | `ulpgrad::fp64::cosh(z)` |
| `Exp` | `Exp::Op<MathImpl, C64>` | `C64` | `ulpgrad::fp64::exp(z)` |
| `Log` | `Log::Op<MathImpl, C64>` | `C64` | `ulpgrad::fp64::log(z)` |
| `Log2` | `Log2::Op<MathImpl, C64>` | `C64` | `ulpgrad::fp64::log2(z)` |
| `Log10` | `Log10::Op<MathImpl, C64>` | `C64` | `ulpgrad::fp64::log10(z)` |
| `Pow` | `Pow::Op<MathImpl, C64, C64>` | `C64` | `ulpgrad::fp64::pow(base, exponent)` |
| `Pow` | `Pow::Op<MathImpl, C64, double>` | `C64` | `ulpgrad::fp64::pow(base, C64{exponent, 0.0})` |
| `Pow` | `Pow::Op<MathImpl, double, C64>` | `C64` | `ulpgrad::fp64::pow(C64{base, 0.0}, exponent)` |
| `Pow` | `Pow::Op<MathImpl, C, double>` | `C64` | `ulpgrad::fp64::pow(C64{double(base.re), double(base.im)}, C64{exponent, 0.0})` |
| `Pow` | `Pow::Op<MathImpl, double, C>` | `C64` | `ulpgrad::fp64::pow(C64{base, 0.0}, C64{double(exponent.re), double(exponent.im)})` |
| `Pow` | `Pow::Op<MathImpl, C64, float>` | `C64` | `ulpgrad::fp64::pow(base, C64{double(exponent), 0.0})` |
| `Pow` | `Pow::Op<MathImpl, float, C64>` | `C64` | `ulpgrad::fp64::pow(C64{double(base), 0.0}, exponent)` |
| `Pow` | `Pow::Op<MathImpl, C, C64>` | `C64` | `ulpgrad::fp64::pow(C64{double(base.re), double(base.im)}, exponent)` |
| `Pow` | `Pow::Op<MathImpl, C64, C>` | `C64` | `ulpgrad::fp64::pow(base, C64{double(exponent.re), double(exponent.im)})` |
| `Rsqrt` | `Rsqrt::Op<MathImpl, C64>` | `C64` | `ulpgrad::fp64::rsqrt(z)` |
| `Sin` | `Sin::Op<MathImpl, C64>` | `C64` | `ulpgrad::fp64::sin(z)` |
| `Sinh` | `Sinh::Op<MathImpl, C64>` | `C64` | `ulpgrad::fp64::sinh(z)` |
| `SinCos` | `SinCos::Op<MathImpl, C64>` | `void` | `ulpgrad::fp64::sincos(z, &resultSin, &resultCos)` |
| `Sqrt` | `Sqrt::Op<MathImpl, C64>` | `C64` | `ulpgrad::fp64::sqrt(z)` |
| `Tan` | `Tan::Op<MathImpl, C64>` | `C64` | `ulpgrad::fp64::tan(z)` |
| `Tanh` | `Tanh::Op<MathImpl, C64>` | `C64` | `ulpgrad::fp64::tanh(z)` |

Nineteen unary functors return `ulpgrad::fp64::complex`, `Abs` and `Arg` return `double`, `SinCos`
takes `(MathImpl, C64 const&, C64&, C64&)` and writes both outputs in sin/cos order, and `Pow` takes
two complex arguments or a complex and a real argument; the real arguments are converted to double
exactly and the float-complex components to double exactly, then `ulpgrad::fp64::pow` is called with
an exact `{v, 0.0}` where a real operand becomes complex. The promotion matches alpaka: a result is
`C64` unless every component is float, in which case the float header returns `ulpgrad::complex`.
`norm`, `polar` and `proj` exist in alpaka's `Complex.hpp` but have no functor in `math.hpp`, and
`Min`, `Max`, `Fma`, `Fmod` and `Remainder` are not defined for complex in alpaka; none of them is
claimed for `ulpgrad::fp64::complex`. No bound is added here: the mixed forms compose the measured
`ulpgrad::fp64::pow(complex, complex)` and the fp64 complex bounds are in [`fp64.md`](fp64.md). No
other mixed complex operator or functor is claimed.

Conflict check: the same as for [Complex functors](#complex-functors). alpaka's own complex functor
specializations at the pin are partial specializations `Op<T_MathImpl, Complex<T>>` keyed on
`alpaka::math::Complex<T>`, which is neither `ulpgrad::complex` nor `ulpgrad::fp64::complex`, so
they do not match our argument type and the full specializations on `ulpgrad::fp64::complex` do not
overlap them; no specialization targets `alpaka::math::Complex`. The fp64 complex adapter coexists
with the float, double, complex fp32 and SIMD headers, because the argument types are distinct.

## Mixed real forms

`math_impl_fp64.h` adds the 20 mixed float/double specializations that alpaka's `CudaHipMath` and
`StlMath` accept with promotion: `Atan2`, `Pow`, `Fmod`, `Remainder`, `Copysign`, `Min` and `Max`
for `(float, double)` and `(double, float)`, and `Fma` for the six mixed triples out of eight
(`(float, float, double)`, `(float, double, float)`, `(double, float, float)`, `(float, double,
double)`, `(double, float, double)`, `(double, double, float)`). Every specialization casts the
float arguments to double exactly and calls the matching `ulpgrad::fp64::*` function, returning
`double`; the all-float and all-double pairs are the existing `math_impl.h` and `math_impl_fp64.h`
specializations. No new bound is added: the results are the measured fp64 functions of
[`fp64.md`](fp64.md).

## SIMD functors

`include/ulpgrad/alpaka/math_impl_simd.h` includes `math_impl.h`, `alpaka/Simd.hpp` and
`alpaka/simd/math.hpp`, and defines partial specializations
`Op<ulpgrad::alpaka::MathImpl, alpaka::Simd<float, T_width, T_storage>>` for all 29 unary functors
of `alpaka/simd/math.hpp` at the pin: `Abs`, `Sin`, `Acosh`, `Asinh`, `Sinh`, `Atan`, `Trunc`,
`Isinf`, `Isfinite`, `Atanh`, `Tanh`, `Cbrt`, `Ceil`, `Round`, `Lround`, `Llround`, `Exp`, `Sqrt`,
`Cos`, `Cosh`, `Erf`, `Floor`, `Log`, `Log2`, `Log10`, `Tan`, `Acos`, `Asin`, `Isnan`.
`include/ulpgrad/alpaka/math_impl_fp64_simd.h` includes `math_impl_fp64.h` and the same two alpaka
headers, and does the same for `alpaka::Simd<double, T_width, T_storage>` dispatching to
`ulpgrad::fp64::*`. Each lane calls the scalar ulpgrad function for the lane type and stores the
result back into the same `Simd` type; `Lround`, `Llround`, `Isinf`, `Isfinite` and `Isnan` follow
the scalar fallback and return the converted value in the `Simd` value type. The partial
specializations accept any storage `T_storage` (the default storage and `alpaka::internal::EmuSimd`
are both tested) and are more specialized than alpaka's generic
`ALPAKA_SIMD_MATH_UNARY_OP` partial specialization, which checks native SIMD math first and can call
`std::` instead of the `MathImpl` tag; the example's compile-time `ulpgrad_adapter` marker asserts
that the adapter specializations, not the generic one, are selected. The pin defines only the 29
unary SIMD functors: no binary SIMD functor exists there and none is claimed. No bound is added:
each lane is the measured scalar function.

## The `use.h` switch

`include/ulpgrad/alpaka/use.h` includes all six adapter headers (float, fp64, complex, fp64 complex,
SIMD float, SIMD fp64), then `<alpaka/api/api.hpp>` and `<alpaka/api/trait.hpp>`, installs the
switch, and finally includes `<alpaka/alpaka.hpp>`. **It must be included in every translation unit
of the program and before any other alpaka header**: `alpaka::math::exp` and the other functions
resolve `trait::getMathImpl(thisApi())` when `alpaka/math.hpp` is parsed, so overloads declared
after that are not seen by the already-defined functions, and mixing translation units with and
without the switch violates the ODR on the `alpaka::math::*` instantiations. Without the header
nothing in alpaka changes; with it in every translation unit the switch affects every
`alpaka::math::*` call in the program (on `float`, `double`, `ulpgrad::complex`,
`ulpgrad::fp64::complex`, `alpaka::Simd<float, W, S>` and `alpaka::Simd<double, W, S>`, including
the 29 unary SIMD functors and the mixed forms). `alpaka::math::Complex` is not touched: the complex
types routed by the switch are `ulpgrad::complex` and `ulpgrad::fp64::complex`.

At the pin `GetMathImpl` is a primary template mapping any api to `StlMath`, with explicit
specializations `GetMathImpl::Op<api::Cuda>`, `Op<api::Hip>` and `Op<api::OneApi>` already defined
in `alpaka/api/cuda/math.hpp:14`, `alpaka/api/hip/math.hpp:14` and
`alpaka/api/oneApi/math.hpp:14` (included unconditionally by `alpaka/api/math.hpp`). Re-specializing
those three is a redefinition, so `use.h` specializes `GetMathImpl::Op<alpaka::api::Host>` (the one
with no explicit specialization) and declares non-template `getMathImpl(api::Cuda/Hip/OneApi const)`
overloads returning `ulpgrad::alpaka::MathImpl{}`; the overloads are exact matches and win over the
`getMathImpl` function template of `api/trait.hpp`. All four carry `ULPGRAD_HD` and `constexpr`, so
the same definitions work in the host-only build and in the CUDA device pass. The switch target
(`src/switch.cpp`) static-asserts that `trait::getMathImpl` returns `MathImpl` for all four api
types and verifies the dispatch on all six argument categories through representative calls of the
public `alpaka::math::*` functions (114 checks per point, 912/912 at 8 points) on the CPU and CUDA
backends.

## Dependencies and cost of the FetchContent

Measured on the machine that wrote this, with the commands above (the pin already extracted, no
download), on WSL2:

| Item | Value |
|---|---|
| Download | one 2.4 MB zip, no git clone and no submodules. It happens during configure when `FETCHCONTENT_SOURCE_DIR_ALPAKA` is not set |
| Extracted | 6.7 MB, 679 files |
| First configure, host only | 2.8 s with the pin already extracted (download not included) |
| First build, host only | 9.0 s on the four-kernel tree (four build steps, two translation units); the current tree adds the extras and switch targets (two more translation units). Measured run of the current tree: configure 3.0 s, eight build steps. A warm rebuild after touching `src/main.cpp`: 8.4 s |
| First configure, CUDA | 7.6 s on the four-kernel tree, most of it CMake's CUDA compiler detection; current tree measured configure 8.3 s. Warm: 1.9 s |
| First build, CUDA | 186.3 s on the four-kernel tree (`main.cpp` alone occupies the 186.0 s; `all_functions.cpp` 13.8 s in parallel, link 0.3 s; the current tree adds `extras.cpp` and `switch.cpp`). Warm rebuild: 185.3 s |
| First configure and build, oneAPI (objects only) | 4.0 s configure, four objects 47.7 / 43.2 / 47.3 / 21.2 s (159 s sequential, 146 s `-j4`); the link did not finish in 420 s |
| First configure and build, HIP | 8 s configure, four objects 49 / 22 / 37 / 46 s (154 s sequential, 107 s with `-Werror`), link 4/4 under 1 s each |
| Boost | not needed. It is only a fallback for `std::atomic_ref`, which both MSVC 19.44 and GCC 15 have |
| oneTBB | not needed, `alpaka_DEP_TBB=OFF` by default |
| hwloc | optional via pkg-config; absent on both machines, so `deviceKind::numaCpu` is simply unavailable |
| OpenMP | required by default (`alpaka_DEP_OMP=ON`). Not used by this example, see the flags table |

The fourth kernel is what raises the CUDA build from the earlier 168.8 s: the four kernels compile
in one translation unit, and `main.cpp` alone occupies 186.0 s of the 186.3 (168.5 s with three
kernels, 17.5 s for the fourth). `Fp64ComplexProbeKernel` uses 87 registers and a 448-byte stack
frame, with 378 `LDL` and 983 `STL` in the SASS; `ComplexProbeKernel` stays at 74 registers, a
176-byte stack frame, 175 `LDL` and 83 `STL`; `Fp64ProbeKernel` is the heaviest in registers with
245 registers, an 896-byte stack frame, 928 `LDL` and 536 `STL`; `ProbeKernel` uses 60 registers, a
160-byte stack frame, 192 `LDL` and 84 `STL`. None of the four declares local memory (`LOCAL:0`).
`alpaka_finalize` compiles a copy under `build-cuda/alpaka_build_files/`, so a warm rebuild needs a
touch there, not on `src/main.cpp`.

## Windows

alpaka `dev_v3.x` does not compile on Windows at the pinned commit, in either configuration, and its
CI has no Windows job at all: `.github/workflows/ci.yml` and `job-generator.yml` run on
`ubuntu-latest` / `ubuntu-24.04` only. The failures are in alpaka's headers, not in ulpgrad. Nothing
below was fixed by this repository, and the run in [Measured output](#measured-output) was made on
WSL2.

Host-only build (MSVC, no CUDA), the first error and the file that has to change:

```text
alpaka/core/common.hpp(132): fatal error C1021: comando per il preprocessore 'warning' non valido
```

(the message is localized; it reads *invalid preprocessor command 'warning'*). `#warning` is a
GCC/Clang extension and MSVC has `#pragma message`. It arrives through the `#else` arm of
`ALPAKA_LAMBDA_INLINE_WITH_SPECIFIERS`, introduced by commit `c617e6a6` (*Optimize KernelBundle*,
#699), which is an ancestor of the pin and 73 commits behind it.

CUDA build (nvcc 12.6 with the MSVC host compiler), first errors of each kind:

```text
alpaka/core/Dict.hpp(31): error: identifier "ssize_t" is undefined
alpaka/core/RemoveRestrict.hpp(20): error: a template argument list is not allowed in a declaration of a primary template
alpaka/KernelBundle.hpp(137): error: expected a "{"
        ... constexpr __attribute__((always_inline))
alpaka/operation.hpp(46): error: this pragma must immediately precede a declaration
        __pragma(hd_warning_disable)
```

`ssize_t` is POSIX, `__restrict` inside a partial-specialization pattern and `__attribute__` inside a
lambda declarator are GCC/Clang shapes, and `__pragma(hd_warning_disable)` is not something nvcc
accepts in the device pass. Patching the `#warning` alone was tried, as a diagnostic, in a scratch
copy of the extracted tree: the compile then produced more than a hundred errors of the four kinds
above. This is a port, not a flag.

### What closing it needs

The Windows blocker is **closed for the run** and **open for Windows**: M3 was executed on WSL2 (see
[Measured output](#measured-output)), where alpaka is supported and CUDA is the Windows driver passed
through. A native Windows build still needs one of:

1. an upstream fix in alpaka `dev_v3.x`, then re-pin and re-measure — the pin is one line;
2. dropping the Windows half entirely, and saying so, which is what this document does.

Until then, on Windows the example is compile-blocked inside alpaka, and the adapter's wiring was
checked there against a verbatim extraction of alpaka's functor definitions (the 284 lines of
`include/alpaka/math/internal/math.hpp` from the `namespace alpaka::math::internal` line to its
closing brace) plus a `StlMath` and an `ALPAKA_FN_INLINE`, which is all the adapter touches. That
check is not committed: it duplicates alpaka's source, and a copy inside this repository would be a
second owner of facts that live in the pin. What it established, for the six specializations the
adapter had then, each dispatching to the same bits as the direct call and `double` falling through
to the primary template:

```text
x=   1.000  exp=0x402df854 log=0x00000000 log2=0x00000000 rsqrt=0x3f800000 tanh=0x3f42f7d6 erf=0x3f57bb3d
double fallback: type is double, value 2.7182818284590451
adapter wiring: OK
```

That check is now redundant on Linux, where the real headers compile: it is kept as the Windows-side
evidence, not as the primary one.
