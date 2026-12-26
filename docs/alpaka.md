# The alpaka 3 adapter

`include/ulpgrad/alpaka/math_impl.h` lets a kernel that runs under
[alpaka](https://github.com/alpaka-group/alpaka) call ulpgrad's `float` functions without changing
alpaka and without changing ulpgrad's core. `include/ulpgrad/alpaka/math_impl_fp64.h` does the same
for the thirty-nine `double` functions of the fp64 line: a separate header, so `math_impl.h` stays
the float one, and it includes it for the shared `MathImpl` tag.
`include/ulpgrad/alpaka/math_impl_complex.h` adds the 23 complex functors of
`alpaka::math::Complex` for `ulpgrad::complex`, dispatching to `ulpgrad::*`.
`include/ulpgrad/alpaka/math_impl_fp64_complex.h` does the same for `ulpgrad::fp64::complex`,
dispatching to `ulpgrad::fp64::*`. `examples/alpaka/` is the proof: a kernel that computes `exp`
and `log` twice, prints the bit pattern of both answers, checks 35 of the float functor
specializations against the direct calls through 37 wiring counters (35 functors plus 2 ADL
probes), checks all 39 fp64 specializations against `ulpgrad::fp64::*` through 39 more counters
in a second kernel, checks all 23 complex specializations against `ulpgrad::*` through 23 more
counters in a third kernel, and checks all 23 fp64 complex specializations against
`ulpgrad::fp64::*` through 23 more counters in a fourth kernel — 122 counters in total (37 float,
39 fp64, 23 complex, 23 fp64 complex).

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
| `include/ulpgrad/alpaka/math_impl_complex.h` | compiles and dispatches the 23 complex functors to `ulpgrad::*` for `ulpgrad::complex`, on the host and in device code |
| `include/ulpgrad/alpaka/math_impl_fp64_complex.h` | compiles and dispatches the 23 complex functors to `ulpgrad::fp64::*` for `ulpgrad::fp64::complex`, on the host and in device code |
| `examples/alpaka/` | compiles and runs, CPU backend and CUDA backend, on WSL2 |
| CPU backend run | green: `api Host, device Cpu, executor alpaka::exec::CpuSerial`, 8/8 on all 122 wiring checks (37 float, 39 fp64, 23 complex, 23 fp64 complex) |
| CPU executor parity | green: `CpuOmpBlocks`, `CpuTbbBlocks` and `CpuSerial`, 8/8 each on the four counters of that run and 0 bit mismatches over 1,376,256 values; see `docs/portability.md` |
| CUDA backend run | green: `api Cuda, device NvidiaGpu, executor alpaka::exec::GpuCuda`, 8/8 on all 122 wiring checks (37 float, 39 fp64, 23 complex, 23 fp64 complex) |
| Windows | does not build, and the reason is in alpaka: see [Windows](#windows) |

The adapter is header-only, so `find_package(ulpgrad)` installs it whether or not alpaka is present; a
consumer that never includes it never pays for it.

## Commands

The measured run was made inside WSL2, on the Ubuntu distro, from a copy of the tree in the Linux
filesystem (`~/ulpgrad-complex-d3`, the four-kernel tree for d3): building through `/mnt/c`
works but pays the 9p filesystem on every file. The alpaka pin was already extracted by an earlier
run and passed through `FETCHCONTENT_SOURCE_DIR_ALPAKA`; without that variable the first configure
downloads the archive.

```bash
# inside WSL: copy the branch into the Linux filesystem, .git not needed
cd /path/to/ulpgrad
mkdir -p ~/ulpgrad-complex-d3
tar -cf - --exclude=.git --exclude='build*' --exclude='*.exe' --exclude='*.obj' . | (cd ~/ulpgrad-complex-d3 && tar -xf -)
cd ~/ulpgrad-complex-d3/examples/alpaka
ALPAKA_SRC=~/ulpgrad-alpaka/examples/alpaka/build-cuda/_deps/alpaka-src

# host-only build, no CUDA language at all
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DULPGRAD_ALPAKA_EXAMPLE_WITH_CUDA=OFF \
      -DFETCHCONTENT_SOURCE_DIR_ALPAKA="$ALPAKA_SRC"
cmake --build build-cpu
./build-cpu/ulpgrad_alpaka_example

# the CUDA backend, same binary runs both backends
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DULPGRAD_ALPAKA_EXAMPLE_WITH_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES=75 \
      -DFETCHCONTENT_SOURCE_DIR_ALPAKA="$ALPAKA_SRC"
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
older parity snapshot bit for bit across them (recorded in `docs/portability.md`); the float adapter
covers 39 of alpaka's 41 functors, and the two complex adapters claim the 23 complex functors each
(float32 and fp64).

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
   sets coexist and a consumer includes one header or both. The 23 complex specializations of
   `math_impl_complex.h` — every functor `alpaka::math::Complex` lists, `Arg` and `Conj` included —
   accept only `ulpgrad::complex` and dispatch to `ulpgrad::*` on the same tag; a consumer includes
   that header when it wants them. The 23 fp64 complex specializations of
   `math_impl_fp64_complex.h` are the same functor list keyed on `ulpgrad::fp64::complex`, each
   dispatching to its `ulpgrad::fp64::` function on the same tag; a consumer includes that header
   when it wants them.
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

The 122 counters at the bottom are computed **inside the kernels** and written to a buffer, so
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
- **The complex wiring is wiring, with no new bound.** The 23 complex counters show that each
  `Op<MathImpl, ulpgrad::complex>` returns what the direct `ulpgrad::*` call returns on the CPU and
  CUDA backends; the complex bounds are the measured ones in [`functions.md`](functions.md), and
  wiring is not a bound check. No specialization targets `alpaka::math::Complex`, and the mixed
  `Pow` forms `(complex, float)` and `(float, complex)` are not claimed. The same holds for
  `ulpgrad::fp64::complex`: the 23 fp64 complex counters show that each
  `Op<MathImpl, ulpgrad::fp64::complex>` returns what the direct `ulpgrad::fp64::*` call returns on
  the CPU and CUDA backends, their bounds are the measured ones in [`fp64.md`](fp64.md), no
  specialization targets `alpaka::math::Complex`, and the mixed `Pow` forms `(complex, double)` and
  `(double, complex)` are not claimed.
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
covers the whole line. `Arg` and `Conj` stay out of the float and double headers (the complex
adapter claims them for `ulpgrad::complex`), and `expm1`, `log1p` and `erfc` do not exist in the
fp64 line to be covered. The specializations are `Op<MathImpl, double>`,
`Op<MathImpl, double, double>` and `Op<MathImpl, double, double, double>` on the same
`ulpgrad::alpaka::MathImpl` tag: the functor templates at the pin have no explicit `double`
specialization anywhere, so nothing is being replaced, and `float` and `double` resolve to
different specializations of the same primary template. No bound is added here: the fp64 numbers are
the ones in [`fp64.md`](fp64.md).

`math_impl_complex.h` claims the 23 functors `alpaka::math::Complex` lists — `Abs` through `Tanh`,
`Arg` and `Conj` included — for `ulpgrad::complex` only; see [Complex functors](#complex-functors).
`math_impl_fp64_complex.h` claims the same 23 functors for `ulpgrad::fp64::complex` only; see
[Complex fp64 functors](#complex-fp64-functors). No bound is added in either header: the float32
complex bounds are in [`functions.md`](functions.md) and the fp64 bounds in [`fp64.md`](fp64.md).

## Complex functors

`include/ulpgrad/alpaka/math_impl_complex.h` claims the 23 functors `alpaka/math/Complex.hpp` lists
for `ulpgrad::complex` (the three `Pow` forms count as one functor). All specializations live in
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
| `Rsqrt` | `Rsqrt::Op<MathImpl, C>` | `C` | `ulpgrad::rsqrt(z)` |
| `Sin` | `Sin::Op<MathImpl, C>` | `C` | `ulpgrad::sin(z)` |
| `Sinh` | `Sinh::Op<MathImpl, C>` | `C` | `ulpgrad::sinh(z)` |
| `SinCos` | `SinCos::Op<MathImpl, C>` | `void` | `ulpgrad::sincos(z, &resultSin, &resultCos)` |
| `Sqrt` | `Sqrt::Op<MathImpl, C>` | `C` | `ulpgrad::sqrt(z)` |
| `Tan` | `Tan::Op<MathImpl, C>` | `C` | `ulpgrad::tan(z)` |
| `Tanh` | `Tanh::Op<MathImpl, C>` | `C` | `ulpgrad::tanh(z)` |

Nineteen unary functors return `ulpgrad::complex`, `Abs` and `Arg` return `float`, `SinCos` takes
`(MathImpl, C const&, C&, C&)` and writes both outputs in sin/cos order, and `Pow` takes two complex
arguments. The complex list is exactly those 23: `Pow` has three forms in alpaka
(`complex-complex`, `complex-real`, `real-complex`) and only the `(complex, complex)` pair is
claimed — the mixed forms are not. `norm`, `polar` and `proj` exist in alpaka's `Complex.hpp` but
have no functor in `math.hpp`, and `Min`, `Max`, `Fma`, `Fmod` and `Remainder` are not defined for
complex in alpaka; none of them is claimed for `ulpgrad::complex`.

Conflict check: alpaka's own complex functor specializations at the pin are partial specializations
`Op<T_MathImpl, Complex<T>>` (and the three `Pow` forms) under
`#if ALPAKA_LANG_CUDA || ALPAKA_LANG_HIP || ALPAKA_LANG_SYCL` in
`include/alpaka/math/internal/Complex.hpp`, keyed on `alpaka::math::Complex<T>`. That type is not
`ulpgrad::complex`, so those partial specializations do not match our argument type and the full
specializations on `ulpgrad::complex` do not overlap them; no specialization targets
`alpaka::math::Complex`. The adapter header does not include `alpaka/math/Complex.hpp`.

## Complex fp64 functors

`include/ulpgrad/alpaka/math_impl_fp64_complex.h` claims the same 23 functors `alpaka/math/Complex.hpp`
lists for `ulpgrad::fp64::complex` (the three `Pow` forms count as one functor). All specializations
live in `alpaka::math::internal` on the `ulpgrad::alpaka::MathImpl` tag; the header includes
`ulpgrad/alpaka/math_impl_fp64.h` for the tag and the C++20 gate, and `ulpgrad/fp64/complex.h` for
the functions. `MathImpl` below is `ulpgrad::alpaka::MathImpl` and `C64` is `ulpgrad::fp64::complex`.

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
| `Rsqrt` | `Rsqrt::Op<MathImpl, C64>` | `C64` | `ulpgrad::fp64::rsqrt(z)` |
| `Sin` | `Sin::Op<MathImpl, C64>` | `C64` | `ulpgrad::fp64::sin(z)` |
| `Sinh` | `Sinh::Op<MathImpl, C64>` | `C64` | `ulpgrad::fp64::sinh(z)` |
| `SinCos` | `SinCos::Op<MathImpl, C64>` | `void` | `ulpgrad::fp64::sincos(z, &resultSin, &resultCos)` |
| `Sqrt` | `Sqrt::Op<MathImpl, C64>` | `C64` | `ulpgrad::fp64::sqrt(z)` |
| `Tan` | `Tan::Op<MathImpl, C64>` | `C64` | `ulpgrad::fp64::tan(z)` |
| `Tanh` | `Tanh::Op<MathImpl, C64>` | `C64` | `ulpgrad::fp64::tanh(z)` |

Nineteen unary functors return `ulpgrad::fp64::complex`, `Abs` and `Arg` return `double`, `SinCos`
takes `(MathImpl, C64 const&, C64&, C64&)` and writes both outputs in sin/cos order, and `Pow` takes
two complex arguments. The list is exactly those 23: `Pow` claims only the `(complex, complex)` pair
— the mixed `(complex, double)` and `(double, complex)` forms are not claimed. `norm`, `polar` and
`proj` exist in alpaka's `Complex.hpp` but have no functor in `math.hpp`, and `Min`, `Max`, `Fma`,
`Fmod` and `Remainder` are not defined for complex in alpaka; none of them is claimed for
`ulpgrad::fp64::complex`. No bound is added here: the fp64 complex bounds are in
[`fp64.md`](fp64.md).

Conflict check: the same as for [Complex functors](#complex-functors). alpaka's own complex functor
specializations at the pin are partial specializations `Op<T_MathImpl, Complex<T>>` keyed on
`alpaka::math::Complex<T>`, which is neither `ulpgrad::complex` nor `ulpgrad::fp64::complex`, so
they do not match our argument type and the full specializations on `ulpgrad::fp64::complex` do not
overlap them; no specialization targets `alpaka::math::Complex`. The fp64 complex adapter coexists
with the float, double and complex fp32 headers, because the four argument types (`float`,
`double`, `ulpgrad::complex`, `ulpgrad::fp64::complex`) are distinct.

## Dependencies and cost of the FetchContent

Measured on the machine that wrote this, with the commands above (the pin already extracted, no
download), on WSL2:

| Item | Value |
|---|---|
| Download | one 2.4 MB zip, no git clone and no submodules. It happens during configure when `FETCHCONTENT_SOURCE_DIR_ALPAKA` is not set |
| Extracted | 6.7 MB, 679 files |
| First configure, host only | 2.8 s with the pin already extracted (download not included) |
| First build, host only | 9.0 s, both example targets (four build steps, two translation units). A warm rebuild after touching `src/main.cpp`: 8.4 s |
| First configure, CUDA | 7.6 s, most of it CMake's CUDA compiler detection. Warm: 1.9 s |
| First build, CUDA | 186.3 s (`main.cpp` alone occupies the 186.0 s; `all_functions.cpp` 13.8 s in parallel, link 0.3 s). Warm rebuild: 185.3 s |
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
