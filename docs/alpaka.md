# The alpaka 3 adapter

`include/ulpgrad/alpaka/math_impl.h` lets a kernel that runs under
[alpaka](https://github.com/alpaka-group/alpaka) call ulpgrad's `float` functions without changing
alpaka and without changing ulpgrad's core. `include/ulpgrad/alpaka/math_impl_fp64.h` does the same
for the thirty-nine `double` functions of the fp64 line: a separate header, so `math_impl.h` stays
the float one, and it includes it for the shared `MathImpl` tag. `examples/alpaka/` is the proof: a
kernel that computes `exp` and `log` twice, prints the bit pattern of both answers, checks 35 of the
float functor specializations against the direct calls through 37 wiring counters (35 functors plus
2 ADL probes), and checks all 39 fp64 specializations against `ulpgrad::fp64::*` through 39 more
counters in a second kernel.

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
| CMake | 4.2.3 on the measured run; the example requires 3.28+, the core still 3.18 |

The pin is a commit and not a branch on purpose: `dev_v3.x` moves, and everything below was read and
measured against this one.

## Status

| Piece | State |
|---|---|
| `include/ulpgrad/alpaka/math_impl.h` | compiles and dispatches the 39 `float` functors to ulpgrad, on the host and in device code |
| `include/ulpgrad/alpaka/math_impl_fp64.h` | compiles and dispatches the 39 `double` functors to `ulpgrad::fp64`, on the host and in device code |
| `examples/alpaka/` | compiles and runs, CPU backend and CUDA backend, on WSL2 |
| CPU backend run | green: `api Host, device Cpu, executor alpaka::exec::CpuSerial`, 8/8 on all 76 wiring checks (37 float, 39 fp64) |
| CPU executor parity | green: `CpuOmpBlocks`, `CpuTbbBlocks` and `CpuSerial`, 8/8 each on the four counters of that run and 0 bit mismatches over 1,376,256 values; see `docs/portability.md` |
| CUDA backend run | green: `api Cuda, device NvidiaGpu, executor alpaka::exec::GpuCuda`, 8/8 on all 76 wiring checks (37 float, 39 fp64) |
| Windows | does not build, and the reason is in alpaka: see [Windows](#windows) |

The adapter is header-only, so `find_package(ulpgrad)` installs it whether or not alpaka is present; a
consumer that never includes it never pays for it.

## Commands

The measured run was made inside WSL2, on the Ubuntu distro, from a copy of the tree in the Linux
filesystem (`~/ulpgrad-alpaka`): building through `/mnt/c` works but pays the 9p filesystem on every
file.

```bash
# inside WSL: copy the branch into the Linux filesystem, .git not needed
cd /mnt/c/src/ulpgrad
mkdir -p ~/ulpgrad-alpaka
tar -cf - --exclude=.git --exclude='build' --exclude='build-*' . | (cd ~/ulpgrad-alpaka && tar -xf -)
cd ~/ulpgrad-alpaka/examples/alpaka

# host-only build, no CUDA language at all
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DULPGRAD_ALPAKA_EXAMPLE_WITH_CUDA=OFF
cmake --build build-cpu
./build-cpu/ulpgrad_alpaka_example

# the CUDA backend, same binary runs both backends
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DULPGRAD_ALPAKA_EXAMPLE_WITH_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build-cuda
./build-cuda/ulpgrad_alpaka_example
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
| `CMAKE_CUDA_ARCHITECTURES=native` | the default in `run.bat`; one machine, one GPU. On Linux pass `75` explicitly |
| `EXCLUDE_FROM_ALL` on the alpaka FetchContent | keeps alpaka's headers out of this project's install tree; it needs CMake 3.28 and the example refuses to configure below that |

On a Linux host compiler the two executor options can be turned on with
`-DULPGRAD_ALPAKA_EXAMPLE_WITH_OMP=ON -DULPGRAD_ALPAKA_EXAMPLE_WITH_TBB=ON`: the existing
example then prints its `exp` / `log` tables and wiring checks under every enabled executor, and
`ulpgrad_alpaka_all_functions` (`src/all_functions.cpp`) compares the twenty-one functions of its
older parity snapshot bit for bit across them (recorded in `docs/portability.md`); the adapter now
covers 39 of alpaka's 41 functors.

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
   `float`. The 39 `double` specializations of `math_impl_fp64.h` — the same functor list, each
   dispatching to its `ulpgrad::fp64::` function — are keyed on the same `MathImpl` tag: alpaka's
   `math.hpp` at the pin declares every functor as a primary template over `T_MathImpl` and the
   argument types and carries no explicit `float` or `double` specialization of its own, so the two
   sets coexist and a consumer includes one header or both.
3. The two answers are different, and the example prints both bit patterns and the ULP distance so
   the difference is visible instead of argued.
4. **ulpgrad returns the same bits on the CPU and on the GPU**, which is the property the library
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

The 76 counters at the bottom are computed **inside the kernels** and written to a buffer, so
they prove the adapter where the code runs, not on the host. On the float side, the 35 wired functor
specializations — `Exp`, `Log`, `Sin`, `Cos`, `SinCos` (both outputs), `Atan2`, `Asin`, `Acos`, `Pow`,
`Sqrt`, `Cbrt`, `Tan`, `Atan`, `Sinh`, `Cosh`, `Asinh`, `Acosh`, `Atanh`, `Log10`, `Fmod`,
`Remainder`, `Fma`, `Abs`, `Copysign`, `Isnan`, `Isinf`, `Isfinite`, `Ceil`, `Floor`, `Trunc`,
`Round`, `Lround`, `Llround`, `Min` and `Max` — return what the direct call returns, and the two ADL
probes on `probe::TaggedFloat` go through `alpaka::math` and land in the same place; the remaining
four float adapter functors (`Log2`, `Rsqrt`, `Tanh`, `Erf`) are specializations in the header with
no wiring counter there. On the fp64 side, a second kernel wires **all 39** specializations of
`math_impl_fp64.h` against `ulpgrad::fp64::*`: `SinCos` compares both outputs, the binary and ternary
functors take the same `(x, y)` point as the float ones, and the predicates and `lround`/`llround`
compare their `bool` and integer results directly. There is no ADL probe for `double`, for the same
reason there is none that could redirect a `float`: a built-in type has no associated namespace.

## What it does not prove

- **Not that `alpaka::math::exp(float)` can be redirected to ulpgrad.** It cannot, without
  specializing a trait of alpaka on an api type of alpaka; see below.
- **Not that the example builds on Windows.** It does not, for reasons that live in alpaka; see
  [Windows](#windows). The run above is WSL2.
- **No ULP bound is claimed for `alpaka::math`.** The adapter gives a function that has one; alpaka's
  own path has none. The double adapter adds no measurement of its own either: the fp64 bounds are
  the ones in [`fp64.md`](fp64.md), measured by the fp64 suites and the device check.
- **The double wiring is wiring.** The 39 fp64 counters show that each `Op<MathImpl, double>`
  returns what the direct `ulpgrad::fp64::` call returns on the CPU and CUDA backends; host/device
  parity of the fp64 functions themselves is the fp64 device check's job (`docs/fp64.md`).
- **No HIP, no SYCL.** `MathImpl` is one type; a second backend is a second specialization set, and
  neither toolchain is installed on the machine this was written on.
- **Not a speed claim.** No benchmark was run, and none of this makes `exp` faster than libdevice.
- **Nothing about subnormals or `-ftz=true`**: the example uses nvcc's default flags, so `-ftz` is
  false. FTZ is M5 in the contract and is measured with the device check, not here.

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
3. **A consumer cannot select ulpgrad for a `float`.** `alpaka::math::exp` builds its implementation
   from `trait::getMathImpl(thisApi())` (`include/alpaka/math.hpp:17`), and `GetMathImpl` maps each
   *api* to one implementation (`include/alpaka/api/trait.hpp:20`). Redirecting it means specializing
   `GetMathImpl::Op<alpaka::api::Host>` and `Op<alpaka::api::Cuda>`: a translation-unit-wide override
   of a trait of alpaka, keyed on a type of alpaka. That is what the project's contract forbids, and
   it is also the wrong shape — it would change every math call in the consumer's build, not the ones
   that want a bound.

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
- Consequence for a consumer that owns its own `alpaka::concepts::Api` type: it can specialize
  `alpaka::trait::GetMathImpl::Op<ItsOwnApi>` to return `ulpgrad::alpaka::mathImpl` and then call
  `alpaka::math::exp(x)` for a `float` and get ulpgrad. It is a specialization on *its* type, which
  the contract allows. ulpgrad has no api of its own and does not ship that specialization: writing
  one would mean reimplementing the device, queue and memory traits of an api.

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
functors, and the 2 left over are the two complex ones (`Arg`, `Conj`). Each
specialization claims only `float`; `Atan2`, `Pow`, `Fmod`, `Remainder`, `Copysign`, `Min` and
`Max` claim `(float, float)`, `Fma` claims `(float, float, float)`, and every other type falls
through to alpaka's primary template.

`math_impl_fp64.h` claims the same 39 functors for `double`, and nothing is left out: the fp64 line
has exactly those 39 functions, every one of them with an alpaka functor, so the double adapter
covers the whole line. `Arg` and `Conj` stay out for the same reason as on the float side, and
`expm1`, `log1p` and `erfc` do not exist in the fp64 line to be covered. The specializations are
`Op<MathImpl, double>`, `Op<MathImpl, double, double>` and `Op<MathImpl, double, double, double>`
on the same `ulpgrad::alpaka::MathImpl` tag: the functor templates at the pin have no explicit
`double` specialization anywhere, so nothing is being replaced, and `float` and `double` resolve to
different specializations of the same primary template. No bound is added here: the fp64 numbers are
the ones in [`fp64.md`](fp64.md).

## Dependencies and cost of the FetchContent

Measured on the machine that wrote this, with the commands above, on WSL2:

| Item | Value |
|---|---|
| Download | one 2.4 MB zip, no git clone and no submodules. It happens during configure |
| Extracted | 6.7 MB, 679 files |
| First configure, host only | 4.2 s, download included |
| First build, host only | 5.8 s, one translation unit, `main.cpp` only. A warm rebuild of the same tree: 4.4 s |
| First configure, CUDA | 8.8 s, most of it CMake's CUDA compiler detection. Warm: 8.6 s |
| First build, CUDA | 17.4 s, nvcc host pass plus `cicc` for `sm_75`. Warm: 11.9 s |
| Boost | not needed. It is only a fallback for `std::atomic_ref`, which both MSVC 19.44 and GCC 15 have |
| oneTBB | not needed, `alpaka_DEP_TBB=OFF` by default |
| hwloc | optional via pkg-config; absent on both machines, so `deviceKind::numaCpu` is simply unavailable |
| OpenMP | required by default (`alpaka_DEP_OMP=ON`). Not used by this example, see the flags table |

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
