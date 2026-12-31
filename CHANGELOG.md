# Changelog

## [0.13.0] - 2026-12-31

- HIP and SYCL device guards in the core headers: `config.h` adds the HIP `__attribute__((host))
  __attribute__((device))` spelling of `ULPGRAD_HD` and `__builtin_fmaf` / `__builtin_fma` for
  `ULPGRAD_FMA` / `ULPGRAD_FMA64` under `__HIP_DEVICE_COMPILE__` or `__SYCL_DEVICE_ONLY__`;
  `detail/bits.h`, `detail/complex_math.h`, `pow.h`, `fp64/detail/fp64_bits.h` and
  `fp64/roots.h` use `__builtin_bit_cast`, `__builtin_rintf`, `__builtin_rint`,
  `__builtin_sqrtf` and `__builtin_sqrt` in the HIP and SYCL device passes. No bound, golden
  file or table changes; CUDA device output (host preprocess and canonical PTX of the three
  suites) is identical to `4bc8ee4`, and WSL2 GCC ctest 47/47, MSVC local CI 47/47.
- `tests/oneapi/sycl_smoke.cpp` grows to 5 points x 215 checks (0 mismatches on `opencl:cpu`,
  with and without `-fno-fast-math`) and `tests/oneapi/sycl_broad.cpp` is new (compiles in 7.0 s
  with icpx); the device preprocess of the headers reaches no `std::` token and the device
  bitcode no `_ZSt`.
- The alpaka example gains `ULPGRAD_ALPAKA_EXAMPLE_WITH_ONEAPI` and
  `ULPGRAD_ALPAKA_EXAMPLE_WITH_HIP` (both default `OFF`, each turns CUDA off, not both on) plus
  `#undef printf` in the four sources for alpaka's SYCL device macro. oneAPI compiles the four
  objects in 146 s with `-j4` and `-Werror` (link via `opencl-aot` did not finish in 420 s:
  compile-only); HIP compiles and links 4/4 (ROCm 6.4.2, `gfx906`, 0 warnings). Neither ran on
  a GPU: no AMD or Intel device, no bound claimed there.
- CI: the `oneapi` job runs the SYCL steps with `-fno-fast-math` (the fast model applies in
  device code) and adds a compile-only step for the alpaka example objects; a new `hip-compile`
  job builds all four example targets in `rocm/dev-ubuntu-24.04:6.4.2` for `gfx906`. Docs:
  `docs/portability.md` gains the HIP/SYCL compile-only section (device-guard table, measured
  numbers, the icpx `sqrt`/`fdiv` fpbuiltin and fast-model limits); `docs/alpaka.md`,
  `README.md` and `examples/alpaka/README.md` updated.
- The contributor device check runs the committed float32 golden files on AMD (HIP) and Intel
  (SYCL) GPUs: `tests/contrib/run.sh` (`--hip`, `--sycl`, `--docker`, `--arch`, `--device cpu`,
  `--build-only`, `--json`; exit 0 pass, 1 failure, 77 no device), the shared report in
  `tests/contrib/device_check.h` and one driver per backend (`device_check_hip.hip`,
  `device_check_sycl.cpp`). `tests/device/harness.h` takes an abstract device backend
  (`tests/device/harness_cuda.h` supplies the CUDA one) and the 80 float32 slots move to
  `tests/device/float32_slots.h`; `exp_smoke.cu` is byte-identical to `42b679f`. On SYCL
  `opencl:cpu` 79 of 80 slots pass, the `sqrt` slot failing from icpx's `sqrt` rewrite
  (`sqrt(-x)` returns `-NaN`); HIP compiles with 0 warnings and exits 77 with no device.
  `CONTRIBUTING.md` documents the script.

## [0.12.1] - 2026-12-30

- `complex_pow_impl` returns its `complex_value` by value instead of writing through two local out
  pointers: ptxas 12.4/12.8 for `sm_80`, `sm_86` and `sm_89` kept those pointers in uniform
  registers, and a divergent P8 return subtracted the local base twice and wrote `STL [0]`, an
  illegal memory access. `apply_complex_binary` goes from 26 `STL [UR]` and a 48-byte frame to 0
  and 32 bytes. Host bits and bounds unchanged.
- `complex_magnitude_float` writes `and.b32` as inline ptx under `__CUDA_ARCH__`: nvcc 12.8
  lowered the plain sign mask to `abs.ftz.f32` on `sm_100` and `sm_120`, flushing the subnormal
  numerator of `complex_sqrt` and `complex_rsqrt` under `-ftz=true`. The fp64 `complex_negate`
  writes `xor.b64` as inline ptx: the plain sign xor folded into `neg.f64`, which canonicalises a
  NaN and drops its payload on the same two architectures. `docs/portability.md` records all
  three folds. Bounds unchanged.
- The device run script covers `fp64_complex_smoke` beside `fp64_smoke`, compiles with two
  nvcc workers and adds `--diagnose <arch>` for a failing `ftz_check` (focused repro,
  compute-sanitizer, `-Xptxas -O1` A/B). `data/modal-device-check.json` and `.md` record the
  2026-12-30 run at `45a8108` on seven GPUs: 6/6 suites PASS on `sm_75` through `sm_120` with
  driver 620.70.10, `ftz_check` complex ok at 1019632 points / 0 failures.

## [0.12.0] - 2026-12-28

- The opt-in alpaka adapter is complete: no function is added, no bound moves, and the golden
  files, the error tables and the core headers are untouched. The adapter is still off by default
  (`-DULPGRAD_BUILD_ALPAKA=ON`, C++20, CMake 3.28+); the core stays C++17, CMake 3.18 and free of
  alpaka headers. The six headers under `include/ulpgrad/alpaka/` carry 212 specializations on the
  `ulpgrad::alpaka::MathImpl` tag: 39 `float` in `math_impl.h`; 59 in `math_impl_fp64.h` (the 39
  `double` functors plus the 20 mixed float/double forms — `Atan2`, `Pow`, `Fmod`, `Remainder`,
  `Copysign`, `Min` and `Max` in both orders and the six mixed `Fma` triples — promoted to
  `double` and dispatched to `ulpgrad::fp64::*`); 25 in `math_impl_complex.h` (the 23 complex
  functors plus `Pow` `(complex, float)` and `(float, complex)`); 31 in
  `math_impl_fp64_complex.h` (the 23 `ulpgrad::fp64::complex` functors plus the two double mixed
  `Pow` forms and the six cross-precision ones promoted to double); 29 SIMD `float` and 29 SIMD
  `double` in the two new SIMD headers. No header uses or specializes `alpaka::math::Complex`: the
  complex types are `ulpgrad::complex` and `ulpgrad::fp64::complex`.
- `include/ulpgrad/alpaka/math_impl_simd.h` and `math_impl_fp64_simd.h` add partial
  specializations `Op<MathImpl, alpaka::Simd<float, W, S>>` and `<..., alpaka::Simd<double, W, S>>`
  for the 29 unary functors `alpaka/simd/math.hpp` defines at the pin (`Abs` through `Isnan`; no
  binary SIMD functor exists there). They are more specialized than alpaka's generic
  `ALPAKA_SIMD_MATH_UNARY_OP`, accept any storage (the default and `alpaka::internal::EmuSimd` are
  both tested) and dispatch lane by lane to the scalar `ulpgrad::*` / `ulpgrad::fp64::*` function
  of the lane type; `Lround`, `Llround`, `Isinf`, `Isfinite` and `Isnan` follow the scalar
  fallback conversion. No bound is added and no vectorized kernel is claimed.
- `include/ulpgrad/alpaka/use.h` is the opt-in translation-unit switch: included before any alpaka
  header in every translation unit of the program, it includes the six adapter headers and
  installs `MathImpl` for the four alpaka api types — a `GetMathImpl::Op<api::Host>`
  specialization plus non-template `getMathImpl(api::Cuda/Hip/OneApi const)` overloads, because
  alpaka already specializes those three — so normal `alpaka::math::*` calls on `float`,
  `double`, `ulpgrad::complex`, `ulpgrad::fp64::complex` and `alpaka::Simd<float/double, W, S>`
  route through ulpgrad. `alpaka::math::Complex` is not touched; without the header nothing
  changes, and mixing translation units with and without it violates the ODR on the
  `alpaka::math::*` instantiations. HIP and OneApi compile in the host-only and CUDA builds, not
  run.
- The example grows to four targets and wires all 212 specializations one by one.
  `ulpgrad_alpaka_example` now wires all 39 float functors (`Log2`, `Rsqrt`, `Tanh` and `Erf`
  added to the kernel) for its 126 counters (41 float including the 2 ADL probes, 39 fp64, 23
  complex, 23 fp64 complex); `ulpgrad_alpaka_extras` (`examples/alpaka/src/extras.cpp`) wires the
  other 88 (58 SIMD lane by lane with default and `EmuSimd` storage, 20 mixed real, 10 mixed
  complex `Pow`); `ulpgrad_alpaka_switch` (`examples/alpaka/src/switch.cpp`) includes `use.h`
  before any alpaka header, static-asserts `getMathImpl` returns `MathImpl` for all four api types
  and checks representative `alpaka::math::*` calls of all six argument categories (8 groups, 114
  checks per point, 8 points). Measured on WSL2 (Ubuntu 26.04.1, GCC 15.2.0, CUDA 12.4.131,
  `sm_75`): 126 counters 8/8, 88 extras counters 8/8 and 912/912 switch checks on the Host and on
  the Cuda backend; `docs/alpaka.md` records the same counts with `-ftz=true` on the same
  normal-range points.
- `docs/alpaka.md` is rewritten around the complete adapter (the six headers, the measured output
  of the four targets on both backends, mixed real forms, SIMD functors, complex fp64 functors,
  the `use.h` switch mechanics, what it does not prove, Windows still blocked inside alpaka);
  `README.md`, `docs/fp64.md`, `docs/functions.md`, `docs/portability.md` and
  `examples/alpaka/README.md` are updated to match. No new bound, test, golden file or table;
  counts unchanged: 80 float32 golden files / 997,543 points / 1,494,323 bound comparisons / 111
  records, 72 fp64 golden files / 1,142,821 points / 103 records / 1,621,563 bound comparisons;
  45 host suites / 481 cases, 47 ctest tests, MSVC and WSL2 GCC.

## [0.11.0] - 2026-12-28

- The `float32` line takes its performance pass: no function is added, no bound moves and every
  golden point answers the same bit, but the hot paths change. Rounding (`ceil`, `floor`, `trunc`,
  `round`) rounds on the device with the non-FTZ inline PTX `cvt.rpi`/`cvt.rmi`/`cvt.rzi.f32.f32`
  plus a bit select for the NaN payload (`round` selects halfway away from zero on the exact
  `x - trunc(x)`), while the host and the bit-level fallback stay integer manipulation of exponent
  and significand; `fma` tries the hardware FMA first when every operand is normal, the product
  exponent lies in `[-126, 125]` and the result is normal, and takes the exact integer path
  otherwise; `sqrt` sends a positive normal argument straight to the correctly rounded hardware
  root, leaving the subnormal renormalisation on the bits unchanged.
- The scaling helpers gain their normal-range fast paths (`scale_by_pow2`, `hoist_to_normal`,
  `multiply_scaled`, `divide_scaled`, `ratio_in_unit`, `scale_value`): when the exponent fields
  guarantee normal operands, intermediates and result, the operation is the plain exponent add or
  the float multiply/divide followed by the power-of-two add, and anything else takes the
  hoist-and-scale path unchanged. The new `quotient_normal` forms `a / b` on the device with
  `rcp.approx` and two FMA correction steps (a plain divide on the host) in the moderate exponent
  band where every intermediate stays normal. `min` and `max` become branchless on an unsigned
  order key (`minmax_order_key`: negatives flip every bit, positives flip the sign bit) and keep
  the `std::fmin`/`std::fmax` contract bit for bit: one NaN yields the other operand, two NaNs
  the first argument, `min(+-0) = -0`, `max(+-0) = +0`.
- `sinh` and `cosh` share one reduction in `detail::expm1_pair` (one `rint`, the two Cody-Waite
  FMAs, two polynomial chains) and take their tail from `exp_times_half`, which folds the exact
  `0.5*y` product into an exponent move and ORs the sign onto the result bits; `log`, `log2`,
  `log10` and `log1p` classify zero, negative, infinity and NaN with one range check on the bits
  and form the series argument with `quotient_normal`; `fmod` and `remainder` gain a float32 fast
  path where a normal quotient and a normal remainder are guaranteed (`q = trunc(x/y)` or
  `round_to_nearest_even(x/y)`, one `ULPGRAD_FMA(-q, y, x)` and one exact correction step), with
  the integer long-division fallback untouched for everyone else; `tan`, `atan`, `atanh`, `asinh`
  and `acosh` use the moderate-band quotient where the operands allow it. Every fast path returns
  the same bit pattern as the full path, and the golden suites and the device runs agree.
- `pow` no longer uses binary64: `ln|x|` and `exp(y*ln|x|)` are evaluated in float32 hi + lo
  (double-float) pairs, so `pow` needs no binary64 hardware on the device. The log reduces `x` to
  `[sqrt(1/2), sqrt(2))` on the bits, forms `s = t/(2+t)` with one reciprocal and a fused residual
  and adds the exact `e*ln2` pair; the exp subtracts a `k*ln2` pair, evaluates a degree-7 Estrin
  chain and applies the power of two through `scale_by_pow2` on the bit pattern (one rounding on
  the subnormal grid, inside the bound). The generated constants live in
  `include/ulpgrad/detail/pow32_coefficients.h`
  (`experiments/m12_pow/generate_coefficients_pow32.py`) and every product feeding an addition is
  a pinned `ULPGRAD_FMA`. The measured bound stays `pow` 1 ULP (99.70 % exactly rounded, worst
  point `0x531715A6 0xC04E8FB0`) and `complex_pow` 3 / 2 ULP; the complex `pow` P6 branch now
  takes `ulpgrad::pow(|x|, a)` and its worst row is the near-tie `0xBF800001 0 0x3F000001 0`.
- Measured on a scratch benchmark over the 39 float32 functions (RTX 2060 SUPER, `sm_75`, CUDA
  12.4.131, WSL2, i7-8700K; median of three process runs; harness not committed; 0.10.0 `b0c68bd`
  against 0.11.0 `fd68246` and against `alpaka::math`, `CudaHipMath` on device, `StlMath` on
  host): GPU geomean speedup against alpaka 0.4347 -> 0.6390 (`-ftz=true` 0.6435), geomean 1.47x
  against the 0.10.0 baseline; `pow` 0.69463 -> 0.03674 ns per call (18.9x), `remainder` 4.07x,
  `fmod` 3.70x, `ceil`/`floor`/`trunc`/`round` 3.3-3.5x, `cosh` 2.34x, `sinh` 1.97x, `sqrt`
  1.46x, `min`/`max` 1.24-1.28x. On the CPU the geomean over the same functions is 1.92x faster
  than 0.10.0 (5.3675 -> 2.7959 ns) and 0.8297 against `std::` (was 0.4322). Five functions stay
  slower than alpaka on the device: `atanh` 0.320, `erf` 0.334, `tan` 0.368, `atan` 0.396,
  `pow` 0.418.
- Tests and docs: two new cases (`tests/test_pow.cpp` documents the seven 1-ULP buckets and the
  `sqrt` near-tie, `tests/test_complex.cpp` the P6 near-tie at 3 ULP; the fp64 freshness scan gains
  `detail/pow32_coefficients.h`) bring the host tree to 45 suites / 481 cases;
  `data/error-bounds.json`, `data/error-bounds-gcc.json`, `tables.h` and `docs/error-tables.md`
  are regenerated (bounds identical, `pow` 1 and `complex_pow` 3 / 2; the `pow` worst input and
  the exactly-rounded percentages moved); `docs/functions.md`, `docs/compiler-parity.md` and
  `docs/ftz.md` describe the fast paths and the double-float `pow`, and the README notes that
  `pow` needs no binary64 hardware on the device. Counts unchanged: 80 float32 golden files /
  997,543 points / 1,494,323 bound comparisons / 111 records, and the fp64 line at 72 golden files
  / 1,142,821 points / 103 records / 1,621,563 bound comparisons.

## [0.10.0] - 2026-12-26

- The `complex` layer closes: `ulpgrad::complex` (`include/ulpgrad/complex.h`) is a plain
  `{float re; float im;}` aggregate with seven operators (`+`, binary `-`, unary `-`, `*`, `/`,
  `==`, `!=`) and twenty-six functions: the six C1 functions `abs`, `arg`, `conj`, `norm`,
  `proj`, `polar` and the twenty principal-branch analytic functions `exp`, `log`, `log2`,
  `log10`, `sqrt`, `rsqrt`, `pow`, `sin`, `cos`, `sincos`, `tan`, `asin`, `acos`, `atan`,
  `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, all `ULPGRAD_HD` and `noexcept` with no
  CUDA header in `include/`. `+`, binary `-`, unary `-`, `conj`, `proj` and `==`/`!=` are exact;
  `conj` and `proj` measure 0 ULP, the other C1 functions 1-2 ULP per component, and the twenty
  analytic functions 1-6 ULP per component (`rsqrt` 5/6, `tan` 4/4, `tanh` 3/4, `pow` 3/2,
  `sincos` 2/2/2/3, the rest 1-3; bounds per component named `_re`/`_im` or
  `_sin_re`/`_sin_im`/`_cos_re`/`_cos_im`). The C1 operations work on the bit patterns with the
  IEEE special table and Smith division with power-of-two prescaling, so `-ftz=true` cannot
  flush a subnormal component; the analytic functions decide zeros, infinities, cuts, axes and
  overflow on the bits and compute their finite interior with binary64 helper cores; `pow`
  keeps its contract table P1-P4 (`P1`/`P2` before the NaN rule, `P3` the NaN rule, `P4` zero
  base), pins the integer `P5` branch on exact squaring, the half-integer `P6` and infinite `P7`,
  and uses binary64 hi+lo for `P8` with a direct binary32 path when non-finite or
  `|w| >= 2^119` (sample maximum; conditioning in `docs/functions.md`); the analytic functions
  return the canonical `0x7FC00000` for a computed qNaN.
- The opt-in binary64 complex layer follows the same contract: `ulpgrad::fp64::complex`
  (`include/ulpgrad/fp64/complex.h`) is a `{double re; double im;}` POD with the seven
  operators, the six C1 functions and the twenty analytic functions; the exact operators and C1
  functions keep the float32 semantics, computed qNaNs are the positive canonical
  `0x7FF8000000000000` (a deliberate difference from the float32 C1 layer), and the analytic
  interior is computed in double-double reusing `fp64/pow.h` helpers. Bounds are 1-6 ULP per
  component (`rsqrt` 6/6, `sin` 2/4, `tan` 4/5, `pow` 3/3, `sincos` 2/4/2/3, the rest 1-3);
  `pow` P5 pins the exact Fraction squaring on blocks in `[2^-500, 2^500]`, P6 the exact
  half-integers, and P8 uses double-double with a direct binary64 path for `|w| >= 2^60`.
- Totals: float32 golden 47 scalar files plus 33 complex files (13 C1 and 20 analytic) = 80
  files, 997,543 points, 1,494,323 bound comparisons, 111 records in `data/error-bounds.json`;
  opt-in fp64 golden 39 scalar plus 33 complex = 72 files, 1,142,821 points, 103 records,
  1,621,563 bound comparisons (the 20 complex analytic files add 301,388 points at mpmath 400
  digits); the host tree is 45 suites / 479 cases. Golden schema 4 and
  `tools/reference_csv.h` throughout, with generated tables from `data/error-bounds.json` and
  `data/error-bounds-fp64.json`. No scalar float32 or fp64 golden file or bound changed.
- Device and CI: `tests/device/exp_smoke.cu` covers the 80 float32 files (997,543 points,
  43,886,841 parity comparisons, 0 mismatch, 1,408,668 bound comparisons plus 85,655 exact
  bool/int64), `fp64_smoke.cu` the 52 fp64 slots (39 scalar + 13 C1; 841,433 points,
  20,771,706 parity comparisons, 0 mismatch) and `fp64_complex_smoke.cu` the 20 complex
  analytic slots (301,388 points, 11,080,440 parity comparisons, 0 mismatch, 631,800 bound
  comparisons); 80 + 52 + 20 slots in three translation units. `ftz_check` covers the complex
  golden files and subnormal placements. The opt-in alpaka 3 adapters gain the complex halves:
  `include/ulpgrad/alpaka/math_impl_complex.h` (23 `Op<MathImpl, ulpgrad::complex>`) and
  `include/ulpgrad/alpaka/math_impl_fp64_complex.h` (23 for `ulpgrad::fp64::complex`), bringing
  the four adapter headers to float 39/41, fp64 39/41, complex float 23 and complex double 23;
  the example's fourth kernel brings the counters to 122 (37 float, 39 fp64, 23 complex, 23
  fp64 complex), 8/8 on CPU and CUDA. The `oneapi` job builds with `-fno-fast-math` and passes
  48/48; CI is four of four jobs.
- Tests and docs: `test_complex.cpp`, `test_fp64_complex.cpp`, the special-case, table
  freshness (111 and 103 records) and reference CSV suites; `docs/functions.md` gets the
  complex derivations and C11 special rows, `docs/error-tables.md` the generated per-component
  tables, and `README.md`, `docs/fp64.md`, `docs/alpaka.md` and `docs/portability.md` the
  complex layers and their limits.

## [0.9.0] - 2026-12-22

- The opt-in `float64` line grows from two functions (`exp`, `log`) to thirty-nine, all under
  `include/ulpgrad/fp64/` with their own golden files, measurement and generated table
  (`include/ulpgrad/fp64/tables64.h`): `log2`, `log10`, `sqrt`, `rsqrt`, `cbrt`, `sin`, `cos`,
  `sincos`, `tan`, `atan`, `atan2`, `asin`, `acos`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`,
  `atanh`, `erf`, `pow`, the thirteen bit-level service functions (`abs`, `copysign`, `isnan`,
  `isinf`, `isfinite`, `ceil`, `floor`, `trunc`, `round`, `lround`, `llround`, `min`, `max`) and
  the exact arithmetic functions `fma`, `fmod`, `remainder`. `sqrt`, `abs`, `copysign`, `ceil`,
  `floor`, `trunc`, `round`, `min`, `max`, `fma`, `fmod` and `remainder` measure 0 ULP;
  `isnan`, `isinf`, `isfinite`, `lround` and `llround` are exact comparisons with 0 mismatches;
  `exp`, `log`, `log2`, `log10`, `rsqrt`, `cbrt`, `sin`, `cos`, both `sincos` outputs, `atan`,
  `acos`, `cosh`, `erf` and `pow` 1 ULP; `atan2`, `asin`, `sinh`, `tanh`, `asinh`, `acosh` and
  `atanh` 2 ULP; `tan` 3 ULP. Totals: 39 functions / 40 records (two `sincos` outputs), 39 golden
  files, 629,193 golden points (schema 4 with typed outputs, mpmath at 70 digits, 400 for the
  trig files), 642,675 bound comparisons; the `float32` line is unchanged at 47 functions, 47
  golden files, 465,163 golden points and 474,691 bound comparisons.
- The fp64 measurement carries the schema and the checks of the float32 one: `output_type` per
  record, `ExactBound` rows for the `bool` and `int64` results, a `measure_bounds_fp64` tool and
  its GCC twin folded by `tools/gen_table.py`, `tests/test_fp64_table_freshness.cpp` comparing
  header and JSONs, and a generated table with one row per `|x|` bucket. The device check
  `tests/device/fp64_smoke.cu` covers the 39 functions on the 629,193 points: 16,605,393 parity
  comparisons host against device with 0 mismatch, and 642,675 bound comparisons (543,666 by ULP
  or bit for bit — 528,228 by ULP and 15,438 bit for bit — plus 99,009 exact), bit-identical on
  host and device; `-ftz=true` remains a float32 property and the fp64 check has no FTZ mode.
- The fp64 line has its own generator side: `experiments/m10_fp64/generate_coefficients64.py`
  fits the polynomials at 60 digits, splits the constants at 450 (four-word `pi/2`, 38 limbs of
  `2/pi`, hi+lo pairs of the log-series and trig constants), bisects the overflow and underflow
  thresholds and the saturation edges, and emulates the headers operation by operation
  (`--simulate`); `gen_golden.py --precision float64` writes the 39 files with the float32 driver
  and leaves the 47 float32 files byte-identical.
- The opt-in alpaka 3 adapter gains a double half: `include/ulpgrad/alpaka/math_impl_fp64.h`, a
  separate header so `math_impl.h` stays float-only, specializes the same 39 functors for
  `double` on the shared `ulpgrad::alpaka::MathImpl` tag, each dispatching to `ulpgrad::fp64::*`:
  all 39 fp64 functions, nothing left out. The functor templates of alpaka at the pin have no
  explicit `double` specialization, so the two sets coexist. `examples/alpaka/` gains a second
  kernel wiring all 39 double specializations: 76 wiring counters (37 float, 39 fp64) pass 8/8 on
  the CPU and CUDA backends in WSL2. `docs/alpaka.md`, `docs/fp64.md`, `examples/alpaka/README.md`
  and the README describe the double adapter and what stays out.
- Tests and docs: the fp64 line brings eighteen host suites (`test_fp64_bits`, `test_fp64_exp`,
  `test_fp64_log`, `test_fp64_sign`, `test_fp64_predicates`, `test_fp64_rounding`,
  `test_fp64_minmax`, `test_fp64_special_cases`, `test_fp64_fma`, `test_fp64_remainder`,
  `test_fp64_roots`, `test_fp64_log_scaled`, `test_fp64_trig`, `test_fp64_inverse_trig`,
  `test_fp64_hyperbolic`, `test_fp64_erf`, `test_fp64_pow` and `test_fp64_table_freshness`),
  bringing the host tree to 43 suites / 418 cases; `docs/fp64.md` records the method, limits and
  post-mortems of the line, and `docs/error-tables.md` its generated tables. No `float32`
  function, bound or golden file changed.

## [0.8.0] - 2026-12-20

- The `float32` API grows from thirty-four functions to forty-seven with thirteen service
  functions: `abs`, `copysign`, `isnan`, `isinf`, `isfinite`, `ceil`, `floor`, `trunc`, `round`,
  `lround`, `llround`, `min` and `max`. Every one is `ULPGRAD_HD` with no CUDA header in
  `include/` and works on the bit patterns with no fp32 arithmetic, so `-ftz=true` has nothing
  to flush: `abs` clears the sign bit, `copysign` takes the magnitude bits of the first argument
  and the sign bit of the second, the three predicates classify on exponent and fraction,
  `ceil`, `floor`, `trunc` and `round` round on exponent and significand keeping signed zeros
  and NaN payloads, `lround`/`llround` round exact `Fraction` results halfway away from zero
  (out of range, `+-inf` or NaN return `LONG_MIN`/`LLONG_MIN`), and `min`/`max` apply
  `std::fmin`/`std::fmax` selection on the bit patterns (one NaN yields the other operand, both
  NaN the first argument's bits, `min(+-0) = -0`, `max(+-0) = +0`). All declare 0 ULP or 0
  mismatches. Totals: 47 functions / 48 outputs, 47 golden files, 465,163 golden points, 474,691
  bound comparisons (432,228 float checks: 424,468 by ULP, 7,760 bit for bit; plus 42,463 exact
  bool/int64 comparisons) and 14,302,926 parity comparisons; `fp64::exp` and `fp64::log` stay
  the opt-in two-function line.
- The float32 golden format becomes schema 4 with a typed `# output_types:` line (`binary32`,
  `bool`, `int64`); `tools/reference_csv.h` reads typed outputs and refuses a schema, a column
  or a token that disagrees with them (the fp64 line keeps schema 3). The 34 existing float32
  golden files gain the line with their data rows byte-identical. The float32 measurement JSON
  moves to schema 3 with `output_type` per record, `tools/gen_table.py` emits `ExactBound` rows
  and `<name>_max_mismatches` for bool/int64 results (`isnan`, `isinf`, `isfinite`, `lround`,
  `llround`), and the device harness carries typed outputs: `harness_selfcheck` adds a
  bool/int64 fixture with a mutation control and `ftz_check` covers five typed unary outputs.
- Tests and device checks widen: new host suites `test_sign`, `test_predicates`,
  `test_rounding` and `test_minmax` bring the host tree to 29 suites / 328 cases; the device
  check covers all 47 `float32` functions (47 golden files, 465,163 points, 47 of 47 PASS) and
  the fp64 line (54,202 points); the FTZ check covers the union of 33 one-argument arithmetic
  files (301,695 points), every float32 subnormal argument, eight two-argument blocks
  (including `copysign`, `min` and `max`) and the 704,643,072-point `fma` ternary grid.
- The opt-in alpaka 3 adapter grows from twenty-six `float` functors to thirty-nine of alpaka's
  forty-one, covering 39 of the 47 `float32` functions: `Abs`, `Copysign`, `Isnan`, `Isinf`,
  `Isfinite`, `Ceil`, `Floor`, `Trunc`, `Round`, `Lround`, `Llround`, `Min` and `Max` join the
  twenty-six, and `Arg` and `Conj` remain out. `examples/alpaka/` exercises 37 counters (35
  wired functors plus 2 ADL probes) on the CPU and CUDA backends; `examples/all_functions.cpp`
  calls all 47 functions (fifty results).
- Docs follow the 47-function tree: README bound table and counts, `docs/functions.md` sections
  for the new functions and their worst inputs, regenerated `docs/error-tables.md`, and updates
  in `docs/ftz.md`, `docs/portability.md`, `docs/compiler-parity.md` (a third M14 tranche),
  `docs/alpaka.md`, `docs/fp64.md` and `examples/alpaka/README.md`.

## [0.7.0] - 2026-12-17

- The `float32` API grows from twenty functions to thirty-four: `pow`, `sqrt`, `log10`, `atan`,
  `tan`, `sinh`, `cosh`, `asinh`, `acosh`, `atanh`, `cbrt`, `fmod`, `remainder` and `fma` join
  the line. Every one declares its bound in `include/ulpgrad/tables.h`, generated from
  `data/error-bounds.json` and `data/error-bounds-gcc.json`: `sqrt`, `fmod`, `remainder` and `fma`
  measure 0 ULP; `pow`, `log10`, `cbrt`, `sinh` and `cosh` 1 ULP; `atan`, `asinh`, `acosh` and
  `atanh` 2 ULP; `tan` 3 ULP. Totals: 34 functions / 35 outputs, 347,384 golden points, 356,912
  bound comparisons; `fp64::exp` and `fp64::log` stay the opt-in two-function line.
- The golden schema gains a third input column (`# arity: 3`), `tools/reference_csv.h` reads
  three-argument rows, and the device harness dispatches arity 3 to `fma`, with a reduced ternary
  subnormal grid of 704,643,072 points in `ftz_check`. `fma`, `fmod` and `remainder` have exact
  `fractions.Fraction` references computed from the float32 input bits instead of an mpmath
  reference: all three declare 0 ULP and measure 100 % exactly rounded.
- Tests and device checks widen: five new host suites (`test_roots`, `test_hyperbolic`,
  `test_inverse_hyperbolic`, `test_remainder`, `test_fma`) bring the host suite to twenty-five
  suites / 270 cases; the device check covers all 34 `float32` functions (347,384 golden points)
  and the fp64 line (54,202 points); the FTZ check covers the golden sample, every float32
  subnormal argument, five two-argument blocks and the `fma` ternary grid.
- The opt-in alpaka 3 adapter grows from six `float` functors to twenty-six of alpaka's forty-one,
  covering twenty-six of the thirty-four `float32` functions: `Exp`, `Log`, `Log2`, `Rsqrt`,
  `Sqrt`, `Cbrt`, `Tanh`, `Sinh`, `Cosh`, `Asinh`, `Acosh`, `Atanh`, `Erf`, `Sin`, `Cos`, `SinCos`,
  `Tan`, `Atan`, `Atan2`, `Asin`, `Acos`, `Log10`, `Pow`, `Fmod`, `Remainder` and `Fma` are
  specialized, and the remaining eight (`exp2`, `expm1`, `log1p`, `erfc`, `sigmoid`, `silu`,
  `gelu_tanh`, `hypot`) are called directly. `examples/alpaka/` exercises 24 counters (22 functors
  plus 2 ADL probes) on the CPU and CUDA backends; the pinned commit and limits are in
  `docs/alpaka.md`.
- CI gains a fourth job, `oneapi`, running the host suites with `icpx` 2026.0 in
  `intel/oneapi:2026.0.0-devel-ubuntu24.04`. Its gate configures `-fp-model=precise` with warnings
  fatal and passes 28 of 28 ctest targets; the default fast model (probed in
  `tests/oneapi/denormal_probe.cpp`) passes 9 of 28 and fails 19, and
  `-fp-model=precise -fdenormal-fp-math=preserve-sign,preserve-sign` passes 16 of 28 with 12
  subnormal-specific failures. The SYCL smoke compiles with `icpx -fsycl` and runs on the
  container's CPU runtime with 0 mismatches on 20 results; no Intel GPU device was tested and no
  bound moved. `docs/ftz.md` records the probe, the per-target failures and the gate.
- README rewritten from 912 to 347 lines: one bound table generated from the measurements,
  sections for build/test, minimal example, integration, function bounds, verification,
  portability/FTZ/CI (`oneAPI / icpx`), opt-in fp64 and alpaka, benchmarks, limitations, structure
  and license. The first-use snippet is now `examples/minimal.cpp` (13 lines), quoted verbatim and
  compiled in CI; the full 76-line call sheet moved to `examples/all_functions.cpp` (built as
  `ulpgrad_example_all_functions`, not a ctest test, so the suite stays at 28 targets), and
  `tools/check_release.py` checks both files and their CMake target. `docs/ftz.md` now carries the
  documented-bound comparison and the icpx section, `docs/functions.md` the `sigmoid`/`silu` notes,
  and `docs/fp64.md` the two fp64 post-mortems.

## [0.6.5] - 2026-12-15

- Tooling and documentation, not library code: `include/` is untouched, no function changed and no
  declared bound moved. The twenty `float32` and two `float64` bounds are the 0.6.4 numbers.
- What `-ftz=true` does to the calls a consumer makes instead of the library:
  `tests/device/ftz_libdevice.cu`, one translation unit compiled twice, measures every point of the
  fourteen committed golden files (142,810 points) through the same golden reader and `ulp_distance`.
  `tests/device/ftz_libdevice.bat` rebuilds the two binaries, and `tools/ftz_report.py` joins their
  dumps into `data/ftz-comparison.json` and its `.md`, nineteen rows in all (fourteen libdevice
  implementations and five intrinsics). Thirteen of the fourteen libdevice rows are past the bound
  NVIDIA documents for them under the flag, and none is past it without it: `expf` moves 1 ->
  8,388,582, `logf` 1 -> 1,020,351,408 and `atan2f` 2 -> 1,070,141,403, while `cosf` keeps its bits.
  `__tanf` is absent on purpose: no `tan` in the library means no golden file whose reference is a
  tangent.
- Every FTZ row now carries the eight buckets of `data/error-bounds.json` —
  `{range, max_ulp_off, max_ulp_on, points}`, same split and criterion. The existing fields and the
  markdown table numbers are unchanged.
- `tools/site_report.py` builds one static English page from the two committed JSON files: computed
  summary, logarithmic per-function bars (`ulpgrad` declared bound against libdevice off/on,
  documented-bound ticks, intrinsic toggle), a per-bucket chart with point counts for the selected
  function, provenance and the measured-versus-documented note. It is published at
  https://mardokhpc.github.io/ulpgrad/ and linked from the README and `docs/ftz.md`. The page states
  that `ulpgrad` does not use FTZ: its declared bound is the same under `-ftz=false` and `-ftz=true`,
  and `tests/device/ftz_check.cu` measures identical bits on both builds.

## [0.6.4] - 2026-12-12

- Documentation, not code: no function changed and no declared bound moved.

## [0.6.3] - 2026-12-12

- Documentation, not code: `include/` is untouched, no function changed and no declared bound moved.
  The twenty `float32` and two `float64` bounds are the 0.6.2 numbers.
- The minimal example is now a file the build tests. `examples/minimal.cpp` is the block the README
  quotes, with the arguments declared and the calls inside a function, and CI compiles and runs it on
  Windows and Linux with warnings fatal (`/W4 /WX`, `-Wall -Wextra -Wpedantic -Werror`). The block it
  replaced did not compile: undeclared names and statements at namespace scope. The file is an opt-in
  CMake target (`ULPGRAD_BUILD_EXAMPLES`, off by default) and the host CI job turns it on, so `ctest`
  runs it; `tools/check_release.py` fails if the page and the file ever disagree again.
- The README says where the check has run. A table of seven architectures, Turing through Blackwell,
  with the same 3,131,753 parity and 202,969 bound comparisons on every row; and the Limitations
  section now separates the hardware the bounds were measured on (`sm_75`) from the hardware the
  check was run on, and names what is still unverified: AMD and Intel, `sm_103`, clang, CUDA 11.8.
- Figures corrected against the artifact that produces them, or removed where no artifact exists: the
  claim about CUDA 13.x and `sincosf` is gone, the case count is 190, the `ctest` time is the measured
  one, the M0 table names the `-ftz=false` build next to its exactly-rounded column, `ftz_check`
  counts eighteen one-argument golden files, and the fp64 paragraph names the schema it reads (3)
  apart from the JSON it writes (2). Three figures with no committed measurement behind them — 228,
  18,351 and 885 ULP — are gone from the prose; this changelog keeps the one it quoted in its own
  history.
- `tools/check_release.py` checks five things beyond the version: the README's suite and case counts
  against the build, every name in the README's structure tree against the tree, the README's minimal
  example against `examples/minimal.cpp`, the key numbers against the golden files and the
  measurements, and a guard that fails on a path of this machine in any tracked file — read from the
  working tree, so a staged file is caught before it is committed.

## [0.6.2] - 2026-12-11

- `asin` and `atan2` are inside their bound under `-ftz=true` on `sm_100` and `sm_120`, where they were
  not: `ftz_check` on Blackwell failed with 249 points outside the bound, `atan2` 159 of them
  (`y=0x803DB06C x=0x3F0345DE` answered `0x80000000` where `-ftz=false` gives `0x80784D5E`) and `asin`
  returning `-0` for the smallest negative subnormal. The arithmetic was right; the codegen was not.
  nvcc 12.8 canonicalises `bits ^ 0x80000000u` into `neg.ftz.f32` for those two architectures, and
  that instruction flushes a subnormal operand. `detail::negate` now writes the xor as inline ptx under
  `__CUDA_ARCH__`, where no later pass can fold it back into a float negate; the host path keeps the
  plain xor. Seven lines in `include/ulpgrad/detail/bits.h`, no coefficient, no golden file, and
  `sm_75` to `sm_90` answer the same bits before and after.
- Two bugs in `silu`'s tail guard, one line of header: `exp_times` cast `x * inv_ln2` to `int`, which
  is undefined for `-1e30` and `-FLT_MAX`, and the early return handed back `+0` where the result is
  `-0`. `silu.h` decides on the bits before that cast and returns the signed zero. The ULP metric
  cannot see the sign, so no bound moved: `silu` re-measured at 2 ULP on MSVC 14.44, GCC 15.2.0 and
  the device (161,463 points, 0 mismatch), and `data/error-bounds.json` is byte-identical.
- The documents quote the runs instead of each other. The count is 3,131,753 parity comparisons and
  202,969 bound comparisons per architecture, the `libdevice` column reads NVIDIA's appendix and is
  marked as documented rather than measured, and `docs/portability.md` gains the seven architectures —
  `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_100`, `sm_120` — each built and run on a real GPU,
  four device suites per row, replacing every "compile-only, no GPU" sentence the runs made false.
- The device run script and `data/modal-device-check.{md,json}` are that run: one container per
  architecture, `exp_smoke`, `harness_selfcheck`, `fp64_smoke` and `ftz_check` on real hardware, host
  against device bit for bit. It found the Blackwell sign flush on its first pass, which no host suite
  and no `sm_75` device run could have.
- CI compiles all four device suites at `sm_75` instead of `exp_smoke` alone, so a header that only
  fails to compile as device code is caught before a card is; `actions/upload-artifact@v7` replaces
  `v5` for the Node 24 runtime.
- Twenty `float32` functions and two `float64` ones, and every declared bound is the 0.6.0 number: this
  release changes documentation, a tail guard and one seven-line bit flip, not a measurement.

## [0.6.1] - 2026-12-11

- Documentation, not code: no function changed, no declared bound moved, and the twenty float32 and
  the two float64 bounds are the 0.6.0 numbers. The README now says what the library is — `float32` is
  the product, twenty functions, and `float64` is an opt-in line of two — its minimal example carries
  every function once, "When to use it" is no longer a paragraph about `exp`, and a new opt-in section
  on the alpaka adapter says what it is, what it does not do and how to turn it on.
- The per-function notes moved from the README to `docs/functions.md`: where each bound is spent,
  which input decides it, and the worst inputs, one section per function. The README keeps a short
  index into them and the comparison table, so the page is an entrance and not a paper.
- Two figures quoted wrong are corrected against the committed tables: `tanh`'s worst input is
  `-0.5073` (`0xBF01DF0C`), not -0.5068, and `fp64::exp`'s is `-0.1499` (`0xBFC3310729DA03DC`), not
  -0.1466, in the README and in `docs/compiler-parity.md`. A `gelu_tanh` count (1,065 of 41.9 million
  floats) that no committed artifact supports is gone; the point it supported stays in the text.

## [0.6.0] - 2026-12-11

- `sin`, `cos` and `sincos` at 1 ULP each, with a two-stage reduction: a compensated Cody-Waite
  below `|x| = 2^24` (exact two-products, every residual kept, `q` rounded from two words of `2/pi`)
  and Payne-Hanek above it, on seven limbs of `2/pi`. The golden reference is at 70 decimal digits,
  because a reduction at the edge of the range does not fit in 40. `sincos` returns the same bits as
  `sin` and `cos`, and the harness learned to carry two results: schema 2 with one bound per output.
- `atan2`, `asin` and `acos` at 2, 2 and 1 ULP: one `atan` core with a half-angle reduction above
  0.5, `asin`/`acos` split at `|x| = 0.5`, constants as `hi + lo`. `atan2` is the first function
  measured on two argument columns, so the harness takes its arity from the file instead of assuming
  one argument.
- `hypot` at 2 ULP without ever forming the squares: the larger magnitude is factored out, so the
  intermediate stays in `[1, 2)` wherever the arguments sit, and `hypot(inf, NaN)` is an infinity by
  IEEE 754-2019 9.2 — the one place in the library where a NaN payload does not win.
- The `float64` line, opt-in: `ulpgrad::fp64::exp` and `ulpgrad::fp64::log` at 1 ULP each, in
  `include/ulpgrad/fp64/`, with their own table (`tables64.h`), their own golden reference at 70
  digits, their own measurement tool and their own device check. No `float32` header includes the
  tree. The ULP distance is taken on unsigned 64-bit keys, because the span from `-inf` to `+inf` is
  1.8e19 positions and an `int64` would wrap. `pow` is not part of the line.
- Twenty `float32` functions and two `float64` ones. The thirteen bounds of 0.5.0 did not move, the
  device check covers 193,441 `float32` golden points and 54,202 `float64` ones with host against
  device bit for bit, the nineteen host suites are the fifteen of 0.5.0 plus four for the new line,
  and every bound still holds under `-ftz=true`.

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
