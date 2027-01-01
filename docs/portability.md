# Portability of the device checks

Where the device translation units compile, what a newer toolkit would add, whether the
device suites ran on seven real GPUs, and whether the alpaka example can prove bit
parity on CPU executors. Every number here was measured, and nothing in this page was
estimated: the Windows, clang and alpaka runs on 2026-12-11 from a worktree of `fbf3c52`; the
12.8 rows after the rebase onto `3a579b8`; the earlier seven-GPU rows at `718f5d5` on the
twenty-function tree and at `ab8b227` on the 0.7.0 tree on 2026-12-17; the seven-GPU table
below from the 2026-12-30 run at `327105d`. The
ptx sign xor in `detail/bits.h` is the fix the first seven-GPU pass needed on `sm_100` and
`sm_120`, and no compile matrix, executor measurement or bound depends on it.
The subject is the six device suites under `tests/device/`: `exp_smoke.cu`,
`harness_selfcheck.cu`, `fp64_smoke.cu`, `fp64_selfcheck.cu`, `fp64_complex_smoke.cu`,
`ftz_check.cu`, where `ftz_check` is three translation units built with different `-ftz` flags
plus a link, the way `run.bat` builds it. The compile matrices below were compiled, not run;
the seven-GPU section is the one that
runs the binaries, on hardware this machine does not have. The compile matrices are from the
twenty-function tree at `718f5d5`, before M12 (`pow`), M13 L1 (`sqrt`, `log10`, `atan`, `tan`),
M13 L2 (`sinh`, `cosh`, `asinh`, `acosh`, `atanh`), M13 L3 (`cbrt`), M13 L4 (`fmod`, `remainder`),
M13 L5 (`fma`), M14 L1 (`abs`, `copysign`, `isnan`, `isinf`, `isfinite`), M14 L2 (`ceil`,
`floor`, `trunc`, `round`, `lround`, `llround`) and M14 L3 (`min`, `max`). The current device checks
cover eighty golden files — the forty-seven float32 functions and the thirty-three complex
files — 997,543 golden points, 43,886,841 parity comparisons and 1,408,668 bound comparisons; the
`docs/compiler-parity.md` pair run is the 47-function scalar one (465,163 points). The d2 addition
brought `tests/device/fp64_complex_smoke.cu` (the twenty complex analytic binary64
functions in their own translation unit, 20 slots; `fp64_smoke.cu` stays at 52 slots), so
the current tree has 72 fp64 slots across two TUs. On the RTX 2060 SUPER with nvcc 12.6
and `sm_75` the plain run of `run.bat` passed `fp64_complex_smoke` 20/20 on 301,388
golden points: 11,080,440 parity comparisons with 0 mismatch and 631,800 bound
comparisons (609,910 by ULP and 21,890 bit for bit).

## Machine and toolchains

| Item | Windows | WSL2 Ubuntu |
|---|---|---|
| CPU | Intel i7-8700K, 12 logical CPUs | same, 12 |
| OS | Windows, native filesystem | Ubuntu 26.04.1 LTS, kernel 6.18.58.1-microsoft-standard-WSL2 |
| Host compiler | MSVC 19.44.35229 (VS 2022 BuildTools, chosen by `find_toolchain.bat`) | GCC 15.2.0 |
| CUDA toolkit used | 12.6.20 (installed: 12.1.66, 12.4.131, 12.6.20) | 12.4.131, Ubuntu's `nvidia-cuda-toolkit` |
| CMake / ninja | not used here | 4.2.3 / 1.13.2 |
| GPU | RTX 2060 SUPER 8 GiB, driver 610.88, sm_75 | same card through the Windows driver |

`find_toolchain.bat` walks toolkit versions newest-first, so 12.6 wins here; the 12.4 and
12.1 entries are listed because they were probed too: 12.4 builds the same TU, 12.1 does
not.

## Compile matrix, zero GPU

Method: one `nvcc` invocation per suite and link,
`-arch=sm_XX -std=c++17 -O2 -cudart=static -I include -I tools`, wall clock taken around
the whole process. The table is a second pass on a warm filesystem cache: the first row of
the first pass (`exp_smoke`, `sm_75`) took 7.92 s and the same row warm took 5.69 s and
6.15 s in two later passes, so treat a cell as ±0.5 s. Every cell below is exit code 0.

| arch | exp_smoke | harness_selfcheck | fp64_smoke | ftz_check (3 compiles + link) | all four |
|---|---|---|---|---|---|
| sm_75 | 6.15 | 5.29 | 5.13 | 15.00 | 31.57 |
| sm_80 | 5.72 | 5.98 | 6.07 | 14.57 | 32.34 |
| sm_86 | 6.03 | 5.29 | 5.27 | 15.38 | 31.97 |
| sm_89 | 6.12 | 5.37 | 5.36 | 15.63 | 33.12 |
| sm_90 | 6.17 | 5.75 | 5.38 | 15.98 | 33.40 |

The `ftz_check` column is the sum of `ftz_off` (`-ftz=false`), `ftz_on` (`-ftz=true`),
the host-side `ftz_check.cu`, and the final link. Measured per piece for `sm_75`:
3.23 + 3.85 + 5.92 + 2.00.

Two neighbouring data points, measured the same way:

| case | seconds | note |
|---|---|---|
| `exp_smoke`, `sm_70`, nvcc 12.6 | 6.26 | the CI target before the move to `sm_75`, with a newer toolkit |
| `exp_smoke`, `sm_75`, nvcc 12.4.131 | 7.87 | first use of 12.4 in the session; it compiles the same TU |
| `exp_smoke`, `sm_75`, nvcc 12.1.66 | 4.22 | fails, see below |

## Which toolkit each architecture needs

`nvcc --list-gpu-arch` measured on this machine, verbatim: 12.6.20 lists
`compute_50 compute_52 compute_53 compute_60 compute_61 compute_62 compute_70 compute_72
compute_75 compute_80 compute_86 compute_87 compute_89 compute_90`; 12.4.131 lists the
same. Neither knows a Blackwell target, and the compiler says so:

```text
nvcc fatal   : Value 'sm_100' is not defined for option 'gpu-architecture'
nvcc fatal   : Value 'sm_103' is not defined for option 'gpu-architecture'
nvcc fatal   : Value 'sm_120' is not defined for option 'gpu-architecture'
```

| arch | compiled here | minimum toolkit (NVIDIA release notes) |
|---|---|---|
| sm_75, sm_80, sm_86, sm_89, sm_90 | yes, 12.4 and 12.6 | every installed toolkit accepts them |
| sm_100 | yes, 12.8 here, and it ran on a device | CUDA 12.8 added SM_100 and SM_101 |
| sm_101 | not tested | CUDA 12.8 added SM_100 and SM_101 |
| sm_120 | yes, 12.8 here, and it ran on a device | CUDA 12.8 added SM_120 |
| sm_103, sm_121 | no | CUDA 12.9 added SM_103 and SM_121 |

CUDA 13.0 removes offline compilation below compute capability 7.5 (NVIDIA's
architecture-support note, August 2025): `sm_75` survives into 13.x, `sm_70` does not.
That is why the CI compile step below runs at `sm_75` and not at the older target.

Weight, measured as HTTP `Content-Length` on the NVIDIA download server on the same day:

| artifact | bytes | GiB |
|---|---|---|
| CUDA 12.8.0 Windows installer | 3,383,388,152 | 3.15 |
| CUDA 12.9.0 Windows installer | 3,556,838,488 | 3.31 |
| CUDA 12.8.0 Linux runfile | 5,412,604,598 | 5.04 |
| CUDA 12.9.0 Linux runfile | 5,839,691,742 | 5.44 |

For WSL2 the compiler subset alone is enough for these device suites. The package closure
measured from NVIDIA's `wsl-ubuntu` index is 328 MiB installed: `cuda-nvcc-12-8` 170 MiB,
`cuda-nvvm-12-8` 136 MiB, `cuda-cccl-12-8` 12 MiB, `cuda-cudart-dev-12-8` 7.7 MiB,
`cuda-cudart-12-8` 0.8 MiB, and `cuda-crt-12-8` plus `cuda-driver-dev-12-8` under 1 MiB
together. The 12.8 packages live in NVIDIA's `wsl-ubuntu` repo; the `ubuntu2604` repo
configured on this machine carries 13.x only. No driver change is needed: 12.8 asks for
driver branch 570 or newer and 12.9 for 575 or newer, and this machine runs 610.88.
12.8 was not installed: it was extracted without root, see below. 12.9 remains a
decision, not a build step.

The host-compiler pairing is the other half. CUDA 12.1 with MSVC 19.44 fails before it
reaches the code, with `host_config.h` refusing the Visual Studio version, and with
`--allow-unsupported-compiler` it dies in the STL instead:

```text
...\include\yvals_core.h(902): error: static assertion failed with
"error STL1002: Unexpected compiler version, expected CUDA 12.4 or newer."
```

CUDA 12.4 is therefore the floor with a current MSVC, which is what `find_toolchain.bat`
already encodes.

### CUDA 12.8 without root

The 12.8 packages were fetched over plain HTTP from the `wsl-ubuntu` index and unpacked
with `dpkg -x` under `~/.local/cuda-12.8`; nothing on the system changed and no root was
asked. Seven packages: `cuda-nvcc-12-8`, `cuda-nvvm-12-8`, `cuda-crt-12-8`,
`cuda-cudart-dev-12-8`, `cuda-cudart-12-8`, `cuda-cccl-12-8`, `cuda-driver-dev-12-8`.
The unpacked tree is 330 MiB, the seven `.deb` files 79 MiB, the index's installed-size
sum 328 MiB. No apt, no keyring, no `sources.list`.

The compiler runs from the extraction unchanged: `~/.local/cuda-12.8/usr/local/cuda-12.8/bin/nvcc`
answers `12.8.93` and its `--list-gpu-arch` ends at `compute_120`, with `compute_103`
absent. Two host-pass flags were needed, both on the command line, neither patching the
extraction:

- `-ccbin /usr/bin/g++-13`: the default GCC 15 is refused by `host_config.h` ("gcc
  versions later than 14 are not supported"); GCC 13.4 passes the check with no override.
- `-Xcompiler -U_GNU_SOURCE -Xcompiler -D_POSIX_C_SOURCE=200809L`: glibc 2.43 declares the
  C23 `cospi`, `sinpi` and `rsqrt` with `noexcept`, CUDA 12.8 declares them without, and
  the two exception specifications collide in every TU that includes the CUDA runtime
  headers. Undefining `_GNU_SOURCE` hides the glibc declarations; adding `_POSIX_C_SOURCE`
  keeps the POSIX ones libstdc++ needs (`pthread_mutex_timedlock`,
  `PTHREAD_MUTEX_RECURSIVE`). No header was patched and no `LD_LIBRARY_PATH` was set.

| arch | exp_smoke | harness_selfcheck | fp64_smoke | ftz_check (3 compiles + link) | all four |
|---|---|---|---|---|---|
| sm_100 | 3.45 | 2.45 | 2.27 | 5.76 | 13.93 |
| sm_120 | 3.49 | 2.46 | 2.27 | 5.74 | 13.96 |

`sm_103` is not a 12.8 target: the compiler answers `nvcc fatal : Unsupported gpu
architecture 'sm_103'`, so that row stays open for 12.9. These rows are compile-only here,
and their seconds are not comparable with the Windows table: different OS, different host
compiler (GCC 13.4 against MSVC 19.44), different filesystem. The same two architectures
also ran a binary, in the section that follows.

## The seven architectures on real GPUs

The six suites and the four alpaka targets are built and run in one container per architecture,
in `nvidia/cuda:12.8.1-devel-ubuntu24.04` (nvcc 12.8): the host half is built inside the container
with `-O3 -march=native -ffp-contract=off`, the device half per `-arch`, the suites read
`data/reference` and `data/reference64` from the mounted tree, and the alpaka example gets one
CUDA build per architecture (`-DCMAKE_CUDA_ARCHITECTURES=<cc>`). This is the one table on this
page whose numbers come from executing a device binary. The record is committed as
`data/modal-device-check.json` and `data/modal-device-check.md`, with the per-suite seconds and
the alpaka steps beside the table; all seven rows were measured on 2026-12-30 at `327105d`. The
previous table, at `ab8b227` on the thirty-four-function tree with four suites, is in git history.

| arch | GPU | CC | driver | suites | parity comparisons | bound comparisons | container s |
|---|---|---|---|---|---|---|---|
| sm_75 | Tesla T4 | 7.5 | 620.70.10 | 6/6 PASS | 43,886,841 | 1,408,668 | 601.3 |
| sm_80 | NVIDIA A100-SXM4-40GB | 8.0 | 620.70.10 | 6/6 PASS | 43,886,841 | 1,408,668 | 485.5 |
| sm_86 | NVIDIA A10 | 8.6 | 620.70.10 | 6/6 PASS | 43,886,841 | 1,408,668 | 433.4 |
| sm_89 | NVIDIA L4 | 8.9 | 620.70.10 | 6/6 PASS | 43,886,841 | 1,408,668 | 674.9 |
| sm_90 | NVIDIA H200 | 9.0 | 620.70.10 | 6/6 PASS | 43,886,841 | 1,408,668 | 617.7 |
| sm_100 | NVIDIA B200 | 10.0 | 620.70.10 | 6/6 PASS | 43,886,841 | 1,408,668 | 158.4 |
| sm_120 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 12.0 | 620.70.10 | 6/6 PASS | 43,886,841 | 1,408,668 | 107.2 |

The `sm_80` request for `A100-40GB` came back as an `NVIDIA A100-SXM4-40GB` in this pass (the
17/12 pass had received an `A100-SXM4-80GB`), and the `sm_90` request for `H100` was answered
with an `NVIDIA H200`.

Every row is green on every suite: `exp_smoke` 80 of 80 functions, `harness_selfcheck` 4 of 4
(pair, triple and typed), `fp64_smoke` 52 of 52, `fp64_selfcheck` 1 of 1, `fp64_complex_smoke`
20 of 20, and `ftz_check` ending in `Totals: 0 golden + 0 sweep mismatching points, 0 host
mismatches, 0 points outside the bound, atan2 ok, hypot ok, pow ok, fmod ok, remainder ok, fma ok,
copysign ok, min ok, max ok, typed ok (golden 0, sweep 0), complex ok (golden 1019632 pts/0
failures, sweep 134217728 inputs/0)`. The parity and bound columns are the `exp_smoke` line,
identical on all seven architectures because they are the same 997,543 golden points (the 80
float32 files) and 1,408,668 bound comparisons; the fp64 suites add 1,142,821 golden points,
31,852,146 parity comparisons and 1,479,362 bound comparisons (52 slots 20,771,706 / 847,562,
20 analytic 11,080,440 / 631,800). The four alpaka targets pass 4/4 on all seven, 126 and 88
counters at 8/8 on Host and Cuda, the switch at 912/912 and the CPU parity line PASS; see
[`alpaka.md`](alpaka.md#seven-architectures). The `container s` column is the measured body, the
six suites plus the alpaka configure, build and four runs; one pass produced the seven rows.

### nvcc 12.8 rewrites the sign xor for Blackwell

The first pass of this check, on the twenty-function tree at `718f5d5`, read 3/4 on `sm_100`
and `sm_120` while `sm_75` to `sm_90` were green. `ftz_check` failed with 4,423 golden and
8,388,607 sweep mismatching points, 249 points outside the bound, `atan2` 159 of them: at
`y=0x803DB06C x=0x3F0345DE` the two builds answered `0x80784D5E` and `0x80000000`, and `asin`
answered `-0` for the smallest
negative subnormal `0x807FFFFF`. The header flips the sign by xoring the bit pattern, which
is an integer operation on `sm_75` to `sm_90`; for `sm_100` and `sm_120` nvcc 12.8
canonicalises that xor into `neg.ftz.f32`, the fp32 negation, and that instruction flushes
a subnormal operand. The fix is in `include/ulpgrad/detail/bits.h`: `detail::negate` writes
the `xor.b32` as inline ptx under `__CUDA_ARCH__`, where no later pass can turn it back
into a float negate, and the host path keeps the plain xor. Nothing else moved: `sm_75` to
`sm_90` answered the same bits before and after, and the seven rows above are measured with
the patch. A consumer of 12.8 building for `sm_100` or `sm_120` gets the ptx path without
asking.

Two further 12.8 folds on the same two architectures, both fixed in the complex headers. A sign
xor on a binary64 pattern is rewritten into `neg.f64` (a `DADD` with `-0` in SASS), which
canonicalises a NaN and drops its payload: `complex_negate` in
`include/ulpgrad/fp64/detail/complex_ops.h` writes `xor.b64` as inline ptx under `__CUDA_ARCH__`,
the fp64 twin of `detail::negate` above. Under `-ftz=true`, a sign clear on a float pattern is
lowered to `abs.ftz.f32`, which flushes a subnormal magnitude to zero:
`complex_magnitude_float` in `include/ulpgrad/detail/complex_ops.h` writes `and.b32` as inline
ptx under `__CUDA_ARCH__`, like `detail::negate` above, and `complex_sqrt_impl` uses it at its
three call sites. An empty asm (`"+f"`) is no barrier: NVVM emits `abs.ftz.f32` from the bit
mask and the asm carries no instruction, so the subnormal numerator of `complex_sqrt` reached
`divide_ieee` as zero.

## CI and the local script

`tests/device/run.bat` builds `sm_75`. `.github/workflows/ci.yml` used to build only
`exp_smoke` at `sm_70` with CUDA 11.8; it now builds all five suites at `sm_75`, with
`exp_smoke` linked because the next step runs its binary, and the other six translation
units compiled to objects (`harness_selfcheck`, `fp64_smoke`, `fp64_complex_smoke`,
`ftz_off`, `ftz_on`, `ftz_check`). CUDA 11.8 accepts `sm_75`, so the job's toolkit did not
move. The compile matrices above were recorded on the earlier trees before the d2
`fp64_complex_smoke.cu`; the new translation unit compiles with the same `nvcc` flags.

The workflow has five jobs: `host-only` on `ubuntu-22.04` and `windows-2022`, `device-compile`,
`oneapi` and `hip-compile`; none has a GPU. `hip-compile` configures and builds the four alpaka
example targets for `gfx906` in `rocm/dev-ubuntu-24.04:6.4.2` with warnings fatal, and links them;
it does not run them (no AMD GPU).

The remaining gap is a device. CI still never runs a binary (the run step exits 77), so
the bound in `data/error-bounds.json` is a device measurement at `sm_75` that CI
recompiles but never re-derives.

The `oneapi` job in the same workflow runs on `ubuntu-latest` in
`intel/oneapi:2026.0.0-devel-ubuntu24.04`, the container the alpaka pin uses for icpx
2026.0 (Docker Hub manifest digest
`sha256:5a71507a519c7c05302b53fa32487304df2ee211d6d737d7d948eb53726d4d6f`, 3,709,746,510
bytes compressed). It installs Ninja and refreshes the image's CMake/Python, prints the
default denormal mode with `tests/oneapi/denormal_probe.cpp`, configures the host suites
with `-DCMAKE_CXX_COMPILER=icpx` and `-DCMAKE_CXX_FLAGS=-fno-fast-math` plus the same
fatal warnings as GCC/Clang (plus `IntelLLVM` in `CMakeLists.txt`), builds and runs
`ctest`, compiles `tests/oneapi/sycl_smoke.cpp` and `tests/oneapi/sycl_broad.cpp` with
`icpx -fsycl -fno-fast-math`, and compiles the four alpaka example objects for the oneAPI
backend (compile-only: `opencl-aot` does not finish on the CPU-only runner). The runner has no
GPU; the smoke kernel runs on the image's `opencl:cpu` runtime when `sycl-ls` reports one.

Measured inside that container on 2026-12-17 on the 0.7.0 tree (25 suites, 28 ctest targets):
icpx 2026.0.0 defaults to its fast floating-point model (MXCSR FTZ=1 DAZ=1, plus reassociation,
no signed zeros and approximate/reciprocal transformations), and under that default 19 of 28
ctest targets fail; the job's gate runs `-fno-fast-math` and passes 28 of 28 targets on that tree
(0.48 s), 48 of 48 on the current tree (1.99 s); `-fno-fast-math` leaves MXCSR `0x00001f80`
(FTZ=0, DAZ=0), the same probe output as `-fp-model=precise`, with the fatal warnings still on
the compile lines. A separate run with `-fp-model=precise` and
`-fdenormal-fp-math=preserve-sign,preserve-sign` (flush only) leaves every golden bound
test passing but still fails 12 of 28 targets in subnormal-specific harness tests; it is
not a clean suite and not the gate. The SYCL smoke compiles, links and runs on the CPU
runtime with 0 mismatches on 5 points x 215 checks. [`ftz.md`](ftz.md) has the per-target failures
and the probe output.

## clang++ in CUDA mode

On Windows there is no clang to test: `clang` is not on `PATH`, and the usual install
locations (`C:\Program Files\LLVM`, Visual Studio's bundled `Llvm`) do not exist.

In WSL2, clang 21.1.8 is present and compiled the six device translation units of that
tree for all five architectures, with one warning on every call (`CUDA version 12.4 is
only partially
supported`). It cannot link them: clang's CUDA driver ends in `clang-linker-wrapper`, and
the clang-21 package installed here does not ship it (`/usr/lib/llvm-21/bin` has no such
binary, and it is not on `PATH`), so the link fails with `unable to execute command:
posix_spawn failed: No such file or directory`. The matrix below is compile-only (`-c`),
which is what CI uses anyway.

Flag spelling differs: nvcc's `-ftz=true` is clang's `-fgpu-flush-denormals-to-zero`, and
clang's default matches `-ftz=false`. Compiling `ftz_on.cu` with `--ftz=true` is rejected
as an unknown argument, in 0.16 s.

| arch | exp_smoke | harness_selfcheck | fp64_smoke | ftz_check (3 compiles, no link) | all four |
|---|---|---|---|---|---|
| sm_75 | 4.22 | 3.44 | 3.35 | 8.53 | 19.54 |
| sm_80 | 4.85 | 4.02 | 3.52 | 8.32 | 20.71 |
| sm_86 | 4.16 | 3.69 | 3.62 | 8.42 | 19.89 |
| sm_89 | 4.24 | 3.36 | 3.25 | 8.58 | 19.43 |
| sm_90 | 4.16 | 3.47 | 3.34 | 9.00 | 19.97 |

These seconds are not comparable to the nvcc table: the clang run reads the sources
through `/mnt/c` and stops at the object file. They say the headers are clang-clean, not
that clang is faster.

## alpaka on CPU executors

The example was built in WSL2 on the same tree, CUDA language off, OpenMP and TBB on:

```bash
cmake -S examples/alpaka -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DULPGRAD_ALPAKA_EXAMPLE_WITH_CUDA=OFF \
      -DULPGRAD_ALPAKA_EXAMPLE_WITH_OMP=ON \
      -DULPGRAD_ALPAKA_EXAMPLE_WITH_TBB=ON
cmake --build build-cpu
```

alpaka 3.1.0 (the pinned `f008697`), OpenMP 4.5 from GCC 15.2, oneTBB 2022.3.0. The two
executor dependencies are now CMake options, default `OFF`, so the Windows default and
`docs/alpaka.md` remain true: with a Windows host compiler alpaka hands `-fopenmp` to
nvcc and `cl.exe` rejects it.

Two binaries ran:

- `ulpgrad_alpaka_example` (the existing M3 proof) now walks every enabled executor and
  prints, per executor, the same `exp` / `log` bit table and the wiring counters. At the time
  of this run there were four counters; the example now carries 126 (41 float — all 39 wired
  float functors, from Exp through Max, plus 2 ADL probes — 39 fp64 from the double adapter, 23
  complex from the opt-in complex adapter, and 23 complex binary64 from its opt-in adapter), and
  the current CPU/CUDA run answers 8/8 on all 126. The current tree also adds
  `ulpgrad_alpaka_extras` (88 counters for SIMD and mixed forms) and `ulpgrad_alpaka_switch` (114
  representative checks per point through `alpaka::math::*`, 912/912 at 8 points); both are green
  on the CPU and CUDA runs recorded in [`alpaka.md`](alpaka.md).
  `CpuOmpBlocks`, `CpuTbbBlocks` and `CpuSerial` each
  answered 8/8 on all four counters of that run, and the `ulpgrad` bit patterns are identical
  across the three. Wall under 0.01 s.
- `ulpgrad_alpaka_all_functions` (`src/all_functions.cpp`) is the separate CPU parity target
  recorded here. At the time of this run it carried twenty functions and twenty-one numbers
  per point (`sincos` carries two); M12 added `pow`, so the source carries twenty-one
  functions and twenty-two outputs (1,441,792 float values per executor at 65,536 points),
  compared bit for bit against the `CpuSerial` executor and against the same calls in a plain
  host loop; the table below is the earlier 21-output run, 1,376,256 values per executor.
  M13's and M14's new functions are exercised by the adapter wiring counters in `main.cpp`;
  this older parity target was not widened for them.
  The grid is built from sixteen special bit patterns (zeros, both subnormal bounds,
  infinities, a quiet NaN, ±1, ±2, 1e30), a uniform band over `[-32, 32]`, random bit
  patterns, powers of two from `2^-149` to `2^127`, and a tiny band around `2^-20`. The target
  compiles with `-ffp-contract=off`, so a contraction difference cannot pass for an
  executor difference.

| executor | points per output | values compared | mismatches vs CpuSerial | mismatches vs scalar loop | kernel ms, median of 3 runs | range |
|---|---|---|---|---|---|---|
| CpuOmpBlocks | 65,536 | 1,376,256 | 0 | 0 | 9.57 | 8.46–9.92 |
| CpuTbbBlocks | 65,536 | 1,376,256 | 0 | 0 | 5.16 | 5.15–5.20 |
| CpuSerial | 65,536 | 1,376,256 | 0 | 0 | 21.85 | 21.59–22.08 |

`bit parity across 3 enabled CPU executor(s): PASS`, program wall 0.08 s. That is the
claim: the parallel executors do not change a single bit, NaN payloads and subnormals
included, and the numbers are the same ones the scalar loop produces.

## HIP and SYCL (compile-only)

The core headers build in the device pass of three toolchains: nvcc, HIP clang and icpx
(SYCL). The 2026-12-31 tree was compiled in the oneAPI 2026.0.0 container and the ROCm
6.4.2 container under WSL2 Docker, with no AMD or Intel GPU: the binaries were compiled,
not run, and no bound is claimed for those device targets. What was checked is that the
device pass reaches no `std::` call, uses only builtins the compiler defines, and that the
existing backends are unchanged (WSL2 GCC ctest 47/47 in 29.1 s, Windows MSVC local CI
47/47 in 9.3 s; `tools/check_release.py` exit 0, `tools/gen_table.py --self-test` ok).
The contributor-facing version of the 80-slot float32 check on AMD (HIP) and Intel (SYCL) GPUs
is `tests/contrib/run.sh` ([`CONTRIBUTING.md`](../CONTRIBUTING.md)); the 0.13.0 CHANGELOG
records the SYCL `opencl:cpu` run (79 of 80 slots, the `sqrt` slot from the icpx rewrite) and
the HIP compile.

### Device guards

| piece | nvcc | HIP | SYCL |
|---|---|---|---|
| device pass macro | `__CUDA_ARCH__` | `__HIP_DEVICE_COMPILE__` | `__SYCL_DEVICE_ONLY__` |
| `ULPGRAD_HD` | `__host__ __device__` under `__CUDACC__` | `__attribute__((host)) __attribute__((device))` under `__HIP__`, `__HIPCC__` or `__HIP_DEVICE_COMPILE__` | empty |
| `ULPGRAD_FMA` / `ULPGRAD_FMA64` | `__fmaf_rn` / `__fma_rn` | `__builtin_fmaf` / `__builtin_fma` in the device pass | `__builtin_fmaf` / `__builtin_fma` in the device pass |
| bit cast, 32 and 64 bits | `__uint_as_float`, `__float_as_uint`, `__longlong_as_double`, `__double_as_longlong` | `__builtin_bit_cast` | `__builtin_bit_cast` |
| rounding and roots | `rintf`, `rint`, `sqrtf`, `__dsqrt_rn`, `::sqrt` | `__builtin_rintf`, `__builtin_rint`, `__builtin_sqrtf`, `__builtin_sqrt` | `__builtin_rintf`, `__builtin_rint`, `__builtin_sqrtf`, `__builtin_sqrt` |
| compile flags measured | `-arch=sm_75 -std=c++17 -O2` | `hipcc --offload-arch=gfx906`; example `-DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_ARCHITECTURES=gfx906 -DGPU_TARGETS=gfx906` | `icpx -fsycl -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror -I include` (CI adds `-fno-fast-math`) |

On the host every macro falls back to `std::` and `std::memcpy` as before; the device guards
live in `include/ulpgrad/config.h`, `detail/bits.h`, `detail/complex_math.h`, `pow.h`,
`fp64/detail/fp64_bits.h` and `fp64/roots.h`.

### What was measured

| check | result |
|---|---|
| SYCL core probe (`sycl_smoke`, 5 points x 215 checks) on `opencl:cpu`, oneAPI 2026.0.0 | 0 mismatches; compile 9.9 s + run 51.1 s (compile-only 9.5 s) |
| SYCL core probe with `-fno-fast-math` | 0 mismatches; compile 9.5 s + run 58.5 s |
| `sycl_broad.cpp` compile | 7.0 s |
| device pass and `std::` | 0 tokens in the device preprocess of the headers, 0 `_ZSt` in the device bitcode |
| CUDA after the guards (RTX 2060 SUPER, `sm_75`, nvcc 12.6) | `exp_smoke` 43,886,841 parity comparisons 0 mismatch (80/80), `fp64_smoke` 20,771,706 0 mismatch (52/52), `fp64_complex_smoke` 11,080,440 0 mismatch (20/20); host preprocess and canonical PTX of the three suites identical to `4bc8ee4` |
| SYCL example (`-DULPGRAD_ALPAKA_EXAMPLE_WITH_ONEAPI=ON`, default OFF) | configure 4.0 s; four objects 47.7 / 43.2 / 47.3 / 21.2 s (159 s sequential, 146 s `-j4`), 0 warnings with `-Werror`; the link runs `opencl-aot --device=cpu` and did not finish in 420 s, so compile-only |
| CPU default after the option | OMP OFF 5.0 s configure / 25.4 s build, OMP ON 4.2 / 20.4, TBB ON 3.8 / 25.4; binaries 126 counters 8/8, extras 88 8/8, switch 912/912, `all_functions` PASS |
| HIP core probe (`hipcc` 6.4.43484, AMD clang 19, `--offload-arch=gfx906`) | host+device 33 s, device-only 34 s, 0 errors, 0 warnings |
| HIP example (`-DULPGRAD_ALPAKA_EXAMPLE_WITH_HIP=ON`, default OFF) | cmake 3.28.3 and ninja 1.11.1 installed in 42 s, configure 8 s, four objects 49 / 22 / 37 / 46 s (154 s sequential, 107 s with `-Werror`), 0 warnings, link 4/4 rc 0 under 1 s; not run (no AMD GPU). The single CMake `GPU_TARGETS` warning disappears with `-DGPU_TARGETS=gfx906` |
| default CPU/CUDA configurations of the example | unchanged |

### What is not verified, and the icpx limits

- **No AMD GPU and no Intel GPU.** gfx906 and the SYCL CPU runtime compiled the headers and
  the example; no device binary ran on AMD or Intel hardware, and no ULP bound is declared
  on those devices. The HIP example links (4/4) and the SYCL example stops after the four
  objects because the device link does not finish on the CPU-only container.
- **icpx rewrites any call to a function named `sqrt`** into `llvm.fpbuiltin.sqrt.f32`, even
  `ulpgrad::sqrt`: in the device pass `sqrt(-x)` returns `-NaN` instead of the canonical
  `+NaN`, and the declared max error on that path is 3 ULP. The same rewrite sends `/` to
  `llvm.fpbuiltin.fdiv.f32` (declared max error 2.5).
- **icpx's default fast model applies in device code too.** MXCSR FTZ/DAZ, reassociation
  and approximate operations are on by default in the SYCL device pass as on the host, so
  the SYCL steps in CI run with `-fno-fast-math` like the host suites.

## What is not verifiable on this machine

- **No Ampere, Ada or Hopper device here.** `sm_80`–`sm_90` are compile-only on this
  machine; the seven-GPU section ran them on an A100, an A10, an L4 and an H100, so what is
  missing here is the hardware, not the measurement.
- **No Blackwell device here.** 12.8 compiles `sm_100` and `sm_120` from a user extraction
  on this machine; both ran on the cards above, and `sm_103` is not a 12.8 target.
- **No clang on Windows** and **no `clang-linker-wrapper` in WSL**, so clang parity is
  object-code-only, and no clang-built binary was executed.
- **icpx is container-only here.** The oneAPI runs happen inside the
  `intel/oneapi:2026.0.0-devel-ubuntu24.04` container through WSL2's Docker, not from a
  host installation. The job covers host code, a CPU SYCL smoke run and a compile-only
  build of the alpaka example objects; no Intel GPU device was exercised.
- **No AMD GPU here.** The HIP runs happen inside the `rocm/dev-ubuntu-24.04:6.4.2`
  container through WSL2's Docker. The core probe and the four example targets compile and
  link for `gfx906`; nothing was executed on an AMD device and no bound is claimed there.
- **CUDA 11.8 is not installed.** CI's exact compiler is not reproduced; its compile
  lines are exercised here with 12.6 at the same `sm_75`.
- **MSVC 14.51 (VS 18) is not tested.** `find_toolchain.bat` pins VS 2022 by path; the
  newer toolset is known to crash nvcc 12.6's `cudafe++`, and nothing here rechecks it.
- **alpaka on Windows** is blocked inside alpaka (`docs/alpaka.md`), and this page did
  not retest it. The CPU executor run is Linux/GCC only; MSVC + OpenMP is exactly the
  pairing the example avoids.
- **Nothing on this machine ran a device binary.** The run-time numbers in the seven-GPU
  section come from hardware this machine does not have; the declared bound still lives in
  `data/error-bounds.json`, measured here at `sm_75` on the RTX 2060 SUPER.

## What this page needed

New files: `docs/portability.md`, `examples/alpaka/src/all_functions.cpp`. Changed:
`examples/alpaka/CMakeLists.txt`, which gains the two executor options (default `OFF`)
and the `ulpgrad_alpaka_all_functions` target; `docs/alpaka.md`, whose flags table and
status row now name the options; `.github/workflows/ci.yml`, whose device compile step
builds all four suites at `sm_75`. Nothing under `include/`, no `README.md`, no
`AGENTS.md`.
Later, the seven-GPU section brought the run's script and its two records under `data/`, and the
seven-line ptx xor in `include/ulpgrad/detail/bits.h`. The 0.7.0 seven-GPU re-run on the
thirty-four-function tree rewrote the two records under `data/` and the seven-GPU table of this
page at `ab8b227`; no other file.
The oneAPI addition brought `tests/oneapi/denormal_probe.cpp`, `tests/oneapi/sycl_smoke.cpp`, the
`oneapi` job in `.github/workflows/ci.yml`, `IntelLLVM` in the `CMakeLists.txt` warning list, and
the icpx section in `docs/ftz.md`; nothing under `include/`.
The HIP/SYCL addition (2026-12-31) brought device guards in six core headers (`config.h`,
`detail/bits.h`, `detail/complex_math.h`, `pow.h`, `fp64/detail/fp64_bits.h`, `fp64/roots.h`),
the extended `tests/oneapi/sycl_smoke.cpp` and the new `tests/oneapi/sycl_broad.cpp`,
`ULPGRAD_ALPAKA_EXAMPLE_WITH_ONEAPI` and `ULPGRAD_ALPAKA_EXAMPLE_WITH_HIP` in
`examples/alpaka/CMakeLists.txt` with `#undef printf` in the four example sources, the SYCL
`-fno-fast-math` flags, the compile-only oneAPI example step and the `hip-compile` job in
`.github/workflows/ci.yml`, this section, `docs/alpaka.md`, `README.md`,
`examples/alpaka/README.md` and `CHANGELOG.md`. No bound, golden file or table changed.
