# Changelog

## [0.5.0] - 2026-12-10

- No new function, and no declared bound moved: the thirteen bounds are the numbers 0.4.1 shipped.
  The four things below are what had to exist before trig. `erf`'s exactly-rounded percentage is the
  only number that moved, 77.86 % to 77.80 %, because the subnormal-safe scaling below rounds on the
  subnormal grid instead of in one hardware step.
- The harness carries two arguments and two results: the golden format is schema 2 (`# arity` and
  `# outputs` say how to split a record), one reader in `tools/reference_csv.h` serves the host tools,
  every host suite and the device suites, and the measurement is one record per (function, output), so
  a two-output function declares one bound per result. `tools/gen_table.py --self-test` and
  `tests/test_reference_csv.cpp` exercise that path now, on a two-argument, two-output function in
  `tests/data/pair.csv`, rather than leaving it to the first trig commit.
- Bounds under `-ftz=true`: five of the thirteen (`erf`, `gelu_tanh`, `silu`, `tanh`, `sigmoid`) were
  outside their declared bound once nvcc flushed subnormal operands and results. One recipe —
  `hoist_to_normal`, `multiply_scaled`, `divide_scaled`, and a bit-level test for zero — fixed all
  five; `tests/device/run.bat --ftz` compiles the same headers twice, one flag apart, and requires the
  same bits on the golden sample and on each of the 16,777,216 subnormal arguments, with a mutation
  control for the table. `docs/ftz.md` has the per-function before/after table.
- GCC parity, the consumer model: `data/error-bounds-gcc.json` is committed, measured with
  `-O3 -march=native -ffp-contract=off`, and the declared bound is the maximum across the compilers
  measured instead of the number of whichever one ran last. Host results agree with nvcc bit for bit
  on the golden sample; `docs/compiler-parity.md` says what that does and does not prove.
- Opt-in alpaka 3 adapter: `include/ulpgrad/alpaka/` and `examples/alpaka/` compile and run on the CPU
  and on CUDA, print the bits of `exp` and `log`, and stay out of the core's C++17, CMake 3.18 and
  "no CUDA header" requirements. `docs/alpaka.md` records the pinned commit, the flags, the commands
  and why the adapter does not use `alpaka::math`.

## [0.4.1] - 2026-12-08

- Release hygiene: no function changed and no measured number moved. `VERSION` ships and is the only
  owner of the version, read by `CMakeLists.txt` before `project()`, so `PROJECT_VERSION`, the
  installed package config and the tests cannot disagree with it; `tools/check_release.py`, registered
  in ctest as `test_release_versions`, fails when the version in VERSION, what CMake resolves, the
  README `GIT_TAG` and the newest heading here drift apart. `find_package(ulpgrad 0.4 CONFIG REQUIRED)`
  resolves an installed tree again, which it did not before. `tools/local-ci.bat` runs configure,
  build and ctest with the toolset it discovers rather than with a path. `CONTRIBUTING.md` lost a
  machine path and gained the no-LGPL, no-vendored-headers rule. CI moved to
  `actions/checkout@v5` and `actions/upload-artifact@v5` and states what belongs in the matrix: the
  full one, GPU included, runs on a release commit.

## [0.4.0] - 2026-12-03

- `erf` at 2 ULP and `erfc` at 3 ULP, each with its own fits: `erfc` is never computed as `1 - erf`,
  which cancels eight bits at `x = 2`. The tail carries `x^2` as `hi + lo` and folds the low part into
  the exponential's factor, so the subnormal result is rounded once. Golden reference, host suite,
  freshness test and the device slots come with them; the other eleven functions keep their measured
  bounds. `erfc` at 3 beats the 4 ULP libdevice declares, without double.

## [0.3.0] - 2026-12-03

- `gelu_tanh`, the tanh approximation of GELU, at 4 ULP. The argument is carried as a `hi + lo` pair:
  in the negative tail an absolute error of the argument is a relative error of the result, and one
  float32 argument measures 228 ULP over `[-16, -0.5)`. The folded tail measures 2 ULP and the
  exponential sets the 4. Golden reference, host suite, freshness test and the device slot come with
  it; the other ten functions keep their measured bounds.

## [0.2.0] - 2026-12-03

- `expm1` at 1 ULP: `(2^k - 1) + 2^k·r·Q(r)` over the reduction `exp` already performs, so no extra
  fit and no cancellation near zero. Golden reference, host suite, freshness test and the device
  slot come with it; the other nine functions keep their measured bounds.

## [0.1.0] - 2026-11-16

- `exp`, `exp2`, `rsqrt`, `log`, `log2`, `log1p` at 1 ULP; `tanh`, `sigmoid`, `silu` at 2 ULP.
  Header-only, no CUDA header in the public API. Bounds live in `ulpgrad/tables.h`, generated from
  `data/error-bounds.json` and checked by CI.
- Golden `float32` reference (mpmath, 40 digits) under `data/reference/`, with host test suites and a
  device parity check over all golden points.
- CI: host suites on Ubuntu and Windows, device compile on Ubuntu.
