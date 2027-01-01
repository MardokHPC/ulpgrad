# FTZ: the two directions, measured

`-ftz=true` flushes subnormal **operands** and subnormal **results** of every fp32
operation. The result direction was solved before M5: `scale_by_pow2` builds the
power of two on the bit pattern, so `exp` and `exp2` keep their bound where
`libdevice`'s `expf` collapses. M5 asked the other direction, and the answer is
not a list of functions: it is a measurement, one recipe, and a test that
compares the two compilations.

The consumer this page answers for is a host GCC with device nvcc pair:
`-O3 -march=native -ffp-contract=off`, device nvcc with `-ftz=true`.

## The measurement

Two device translation units include the same kernel header, `tests/device/ftz_off.cu`
compiled with `-ftz=false` and `ftz_on.cu` with `-ftz=true`; `tests/device/ftz_check.cu`
runs both in one process and compares the bits. Nothing but the flag can differ.
Every one of the 13 functions runs on the union of the golden inputs — 112,813
points, the union of the thirteen committed files — and then on **every float32 subnormal
argument**, both signs and the two zeros: 16,777,216 points.

Each mismatching point is classified by which end of the function is subnormal:

- **in_sub** — the argument `x` is subnormal; the hardware flushes an operand.
- **out_sub** — the correctly rounded result is subnormal; it flushes a result.
- **other** — neither end is subnormal; an intermediate was.

A point can be both `in_sub` and `out_sub` (`erf` of a tiny argument), so the
columns are counts, not a partition of the mismatches.

### Before the fix, golden sample

`off!=on` is the number of points where the two compilations differ. `max ULP` is
the distance from the `-ftz=true` build to the mpmath reference; `over` is how
many points exceed the bound declared in `tables.h`.

| function | points | off!=on | in_sub | out_sub | other | max ULP | over |
|---|---:|---:|---:|---:|---:|---:|---:|
| `erf` | 112,813 | 6,720 | 6,720 | 5,967 | 0 | 9,463,461 | 519 |
| `erfc` | 112,813 | 0 | 0 | 0 | 0 | 3 | 0 |
| `exp` | 112,813 | 0 | 0 | 0 | 0 | 1 | 0 |
| `exp2` | 112,813 | 0 | 0 | 0 | 0 | 1 | 0 |
| `expm1` | 112,813 | 0 | 0 | 0 | 0 | 1 | 0 |
| `gelu_tanh` | 112,813 | 7,261 | 6,673 | 7,258 | 3 | 8,048,999 | 638 |
| `log` | 112,813 | 0 | 0 | 0 | 0 | 1 | 0 |
| `log2` | 112,813 | 0 | 0 | 0 | 0 | 1 | 0 |
| `log1p` | 112,813 | 0 | 0 | 0 | 0 | 1 | 0 |
| `rsqrt` | 112,813 | 0 | 0 | 0 | 0 | 1 | 0 |
| `sigmoid` | 112,813 | 1,080 | 0 | 1,080 | 0 | 4,320,840 | 28 |
| `silu` | 112,813 | 7,684 | 6,673 | 7,681 | 3 | 7,710,464 | 532 |
| `tanh` | 112,813 | 6,720 | 6,720 | 6,720 | 0 | 8,386,774 | 516 |

29,465 points differ in total. Eight functions were already safe; five were not,
and only one of those (`sigmoid`) fails on the result side alone. The other four
fail on the argument side.

### Before the fix, subnormal sweep

| function | points | off!=on | in_sub | out_sub | other | max delta |
|---|---:|---:|---:|---:|---:|---:|
| `erf` | 16,777,216 | 16,777,214 | 16,777,214 | 14,868,420 | 0 | 9,465,529 |
| `erfc` | 16,777,216 | 0 | 0 | 0 | 0 | 0 |
| `exp` | 16,777,216 | 0 | 0 | 0 | 0 | 0 |
| `exp2` | 16,777,216 | 0 | 0 | 0 | 0 | 0 |
| `expm1` | 16,777,216 | 0 | 0 | 0 | 0 | 0 |
| `gelu_tanh` | 16,777,216 | 16,777,212 | 16,777,212 | 16,777,212 | 0 | 4,194,304 |
| `log` | 16,777,216 | 0 | 0 | 0 | 0 | 0 |
| `log2` | 16,777,216 | 0 | 0 | 0 | 0 | 0 |
| `log1p` | 16,777,216 | 0 | 0 | 0 | 0 | 0 |
| `rsqrt` | 16,777,216 | 0 | 0 | 0 | 0 | 0 |
| `sigmoid` | 16,777,216 | 0 | 0 | 0 | 0 | 0 |
| `silu` | 16,777,216 | 16,777,212 | 16,777,212 | 16,777,212 | 0 | 4,194,304 |
| `tanh` | 16,777,216 | 16,777,214 | 16,777,214 | 16,777,214 | 0 | 8,388,607 |

67,108,852 points differ. `tanh` is the worst by construction: the flushed answer
is zero against a result of `x`, which is the largest possible distance for a
subnormal. `exp`, `exp2`, `expm1`, `erfc`, `log`, `log2`, `log1p`, `rsqrt` and
`sigmoid` survive every subnormal argument — measured on every one of the
16,777,216, not assumed from a list.

Two details are worth naming because they shaped the fix:

- **`exp_times` does not fail through its current callers.** Its product
  `factor * y` can in principle be subnormal, but none of `gelu_tanh`, `erf`,
  `erfc` and `silu` hands it a subnormal factor or a factor-times-`y` below
  `2^-126` on any measured point. The multiply is still the operation the
  invariant names, so it is gone, and the remeasurement shows it was a no-op:
  same bits on every point.
- **The three `other` points are a normal input whose quotient underflows.**
  At `x = 0x00FFFFFF` (normal, just above `2^-126`) `gelu_tanh` and `silu` return
  `2^-126`; the quotient `x/2` underflows and rounds back up to `2^-126`, so
  neither the argument nor the result is subnormal and `-ftz=true` still flushes
  the intermediate.

## The fix: one recipe, three helpers

The recipe is the one in `MASTERHANDOFF.md` §5.4: hoist the operation into the
normal range on the bits, do the arithmetic there, scale back with
`scale_by_pow2`, which rounds once on the subnormal grid. It lives in
`include/ulpgrad/detail/bits.h` as three functions:

| helper | what it does |
|---|---|
| `hoist_to_normal(v, &shift)` | `v * 2^shift`, exact and bit-level, with `shift` chosen so the result is normal |
| `multiply_scaled(a, b, k)` | `a * b * 2^k` with the significand product formed in `[1, 4)` |
| `divide_scaled(a, b, k)` | `a / b * 2^k` with the quotient formed in `(0.5, 2)`; `b` must be normal and positive |

The callers, one line each:

| function | before | after |
|---|---|---|
| `exp_times` | `scale_by_pow2(factor * y, k)` | `multiply_scaled(factor, y, k)` |
| `sigmoid`, negative branch | `e / (1 + e)` | `divide_scaled(e, 1 + e, 0)` |
| `silu`, middle branch | `x / (1 + e^-x)` | `divide_scaled(x, 1 + e^-x, 0)` |
| `gelu_tanh`, same branch | `x / (1 + exp_times(...))` | `divide_scaled(x, 1 + exp_times(...), 0)` |
| `erf`, `\|x\| < 1` | `x * p` | `multiply_scaled(x, p, 0)` |
| `silu`, tail | `-exp_times(x, -x)` | `exp_times(x, x)` |
| `gelu_tanh`, tail | `-exp_times(t_hi, -x(1+t_lo))` | `exp_times(t_hi, x(1+t_lo))` |
| `tanh`, polynomial branch | `fma(x*square, tail, x)` | return `x` below `2^-126`, where `x^2` underflows and the polynomial is exactly `x` |

Three traps were paid for here, and they are in `AGENTS.md`:

- **A float compare flushes subnormal operands too.** `a == 0.0f` is *true* for a
  subnormal `a` under `-ftz=true`, so a zero test in the helper returned zero for
  every subnormal input. Zero tests are on the bit pattern now.
- **A float negation flushes a subnormal result.** `-exp_times(...)` returned
  `-0` for a subnormal pair, because the negation is a `neg.ftz.f32`. The sign
  now rides on the bits: the factor carries it into `multiply_scaled`.
- **`scale_by_pow2` is for a normal magnitude.** Its subnormal path assumes the
  input is normal, so the helpers never hand it a subnormal; `hoist_to_normal`
  is what puts the value where it belongs.

## After the fix

| sample | points per function | differing bits | out of bound |
|---|---:|---:|---:|
| golden, 13 files | 112,813 | **0** | **0** |
| subnormal sweep | 16,777,216 | **0** | — |

Every function keeps its declared bound under `-ftz=true`: `erf` 2, `erfc` 3,
`exp` 1, `exp2` 1, `expm1` 1, `gelu_tanh` 4, `log` 1, `log2` 1, `log1p` 1,
`rsqrt` 1, `sigmoid` 2, `silu` 2, `tanh` 2 ULP. The same table on Windows
(nvcc 12.6.20, MSVC 14.44) and in WSL2 (nvcc 12.4.131, GCC 15.2.0), on the same
RTX 2060 SUPER (`sm_75`, driver 610.88).

The host numbers moved in exactly one place: `erf`'s exactly-rounded percentage,
77.86 % → 77.80 % overall and 52.89 % → 52.77 % in the `[0, 1)` bucket, the same
delta on both compilers. `max_ulp` did not move (2), no other function moved, and
`data/error-bounds.json`, `data/error-bounds-gcc.json`, `tables.h` and
`docs/error-tables.md` are the remeasured runs of 2026-12-10. The cause is the
double rounding `multiply_scaled` accepts on purpose: the significand product is
rounded in the normal range and the result is rounded again on the subnormal
grid, where the old bare `x * p` did both in one hardware rounding. The bound is
unchanged because the distance stays at 2 ULP; the count of exact points is the
price of taking the product through the normal range.

## The test

`tests/device/run.bat --ftz` and `bash tests/device/run.sh --ftz` build the three
translation units and run `ftz_check`:

- two device builds, one flag apart, compared bit for bit on the golden sample;
- the same comparison on all 16,777,216 subnormal arguments;
- the bound against the reference under `-ftz=true`;
- host against device, so the run also fails if the two ends of the library drift.

Exit code 0 when all four hold, 1 otherwise, 77 without a GPU. The plain
`run.bat` / `bash tests/device/run.sh` stay the golden parity check of M4.

### Mutation control

A test that passes because it compares nothing looks the same as a test that
passes. Two fixes were reverted in a scratch copy and the same commands run:

| mutation | `--ftz` | default check |
|---|---|---|
| `sigmoid` back to `e / (1 + e)` | **exit 1**, 1,080 golden points, 28 over bound | `PASS: 13 of 13` |
| `tanh` subnormal guard removed | **exit 1**, 6,720 golden + 16,777,214 sweep points, 516 over bound | (not rerun) |

The default check still passing on the mutated tree is the point: the M4 harness
cannot see this failure, the FTZ harness does.

## M7: sin, cos and sincos

The check covers sixteen functions and seventeen outputs since M7, and the three
new ones pass it without a special case. On Windows (MSVC 14.44, nvcc 12.6.20,
`sm_75`): 0 mismatching points between `-ftz=false` and `-ftz=true` on the union
of the sixteen golden files — 141,397 points — and 0 on the sweep over all
16,777,216 subnormal arguments and both zeros; 0 host/device differences; every
`max_ulp` within the declared bound under the flag, `sin`, `cos` and both outputs
of `sincos` at 1 ULP. No fp32 operation in the trig path takes or produces a
subnormal on those inputs: below `2^-13` the guard returns the argument and `1`
without arithmetic, and the reduced argument and its residual are normal wherever
the polynomials see them. The table above is the M5 measurement of the thirteen
functions and is kept as the record of that session.

## M8: atan2, asin and acos

The check covers nineteen functions and twenty outputs since M8. `acos` and
`asin` join the union sample; `atan2` gets a block of its own, because the union
carries one argument. On Windows (MSVC 14.44, nvcc 12.6.20, `sm_75`): 0
mismatching points between `-ftz=false` and `-ftz=true` on the union of the
eighteen one-argument golden files — 161,463 points — and 0 on the 16,777,216
subnormal arguments of the sweep; `atan2` adds 11,588 golden pairs and
201,326,592 companion pairs (every subnormal in either position, six companions
each) with 0 mismatches; 0 host/device differences; every `max_ulp` within the
declared bound under the flag — `acos` 1, `asin` 2, `atan2` 2. The FTZ-sensitive
point is the ratio: `y/x` (or `x/y`) is subnormal when one argument is far below
the other, so it is formed with `divide_scaled` after `hoist_to_normal` on both
magnitudes, which rounds the subnormal grid once. The branch on `|y|` vs `|x|`
is an integer compare on the bit patterns, because a float compare flushes a
subnormal operand; the signed-zero and infinity table runs before any arithmetic.
`asin` and `acos` guard on the bit pattern below `2^-13` in the same way. The
table above is the M5 record of the thirteen functions and the M7 section is the
trig record.

## M9: hypot

The check covers twenty functions and twenty-one outputs since M9. `hypot` is
the second two-argument block, one per function, because the union sample carries
one argument. On Windows (MSVC 14.44, nvcc 12.6.20, `sm_75`): 0 mismatching
points between `-ftz=false` and `-ftz=true` on the union of the eighteen
one-argument golden files — 161,463 points — and 0 on the 16,777,216 subnormal
arguments of the sweep; `hypot` adds 20,390 golden pairs and 201,326,592
companion pairs (every subnormal in either position, six companions each) with 0
mismatches, and `atan2` keeps its own; 0 host/device differences; every `max_ulp`
within the declared bound under the flag — `hypot` 2. `hypot` is the function
whose whole subject is the intermediate, so the FTZ exposure is the largest of
the library: `b/a` can be subnormal (arguments far apart), the product
`a·sqrt(1+r²)` can be (both arguments tiny), and the ordering `|x| >= |y|` is a
compare on two subnormal magnitudes. All three go through the bits, and the
`2^-24` guard on the ratio returns the larger argument without an fp32 operation
at all. The table above is the M5 record of the thirteen functions, the M7
section the trig record and the M8 section the inverse-trig one.

## M12: pow

The check covers twenty-one functions and twenty-two outputs since M12. `pow` is the third
two-argument block, because the union sample carries one argument. On Windows (MSVC 14.44,
nvcc 12.6.20, `sm_75`): 0 mismatching points between `-ftz=false` and `-ftz=true` on the union of
the eighteen one-argument golden files — 161,463 points — and 0 on the 16,777,216 subnormal
arguments of the sweep; `pow` adds 13,217 golden pairs and 201,326,592 companion pairs (every
subnormal in either position, six companions each) with 0 mismatches, and `atan2` and `hypot`
keep their own; 0 host/device differences; every `max_ulp` within the declared bound under the
flag — `pow` 1. `pow` evaluates `y·ln|x|` in float32 hi + lo pairs (no binary64 arithmetic on device)
and applies the 9.2.1 special table on the bits before any arithmetic, so the subnormal operand and
result sides are covered by the same sweep as the rest: the base and exponent are decoded with
integer shifts and the final result is rounded to float32 on the bits through `scale_by_pow2` (the
subnormal grid included), never through a float multiply. The 201,326,592 companion pairs plus the
13,217 golden pairs are the third two-argument sweep, and `tests/device/run.bat --ftz` /
`run.sh --ftz` now require its `pow ok` in the totals line.

## M13: sqrt, log10, atan and tan

The check covers twenty-five functions and twenty-six outputs since M13. Four one-argument
functions join the union: `sqrt`, `log10`, `atan` and `tan`. On Windows (MSVC 14.44, nvcc 12.6.20,
`sm_75`) and in WSL2 (GCC 15.2.0, nvcc 12.4.131, `sm_75`): 0 mismatching points between `-ftz=false`
and `-ftz=true` on the union of the twenty-two one-argument golden files — 202,741 points — and 0
on the 16,777,216 subnormal arguments of the sweep; `atan2`, `hypot` and `pow` keep their own
two-argument blocks (201,326,592 companion pairs each, 0 mismatches); 0 host/device differences;
every `max_ulp` within the declared bound under the flag — `atan` 2, `log10` 1, `sqrt` 0, `tan` 3.
Each function's exposure is handled on the bits: `sqrt` renormalises a subnormal mantissa with
integer shifts and scales the normal root on the exponent field; `log10` goes through the same
`reduce_for_log` as the other logarithms; `atan` guards smallness and saturation on the bit pattern
and folds `|x| > 1` through `divide_scaled`; `tan` returns tiny arguments unchanged and forms the
ratio through `ratio_in_unit`, which hoists both magnitudes before dividing. None of the four has a
nonzero mismatch in the golden sample or the subnormal sweep.

## M13 L2: sinh, cosh, asinh, acosh and atanh

The check covers thirty functions and thirty-one outputs since M13 L2. Five one-argument functions
join the union: `sinh`, `cosh`, `asinh`, `acosh` and `atanh`. On Windows (MSVC 14.44, nvcc 12.6.20,
`sm_75`) and in WSL2 (GCC 15.2.0, nvcc 12.4.131, `sm_75`): 0 mismatching points between `-ftz=false`
and `-ftz=true` on the union of the twenty-seven one-argument golden files — 247,623 points — and 0
on the 16,777,216 subnormal arguments of the sweep; `atan2`, `hypot` and `pow` keep their own
two-argument blocks (201,326,592 companion pairs each, 0 mismatches); 0 host/device differences;
every `max_ulp` within the declared bound under the flag — `sinh` 1, `cosh` 1, `asinh` 2, `acosh` 2,
`atanh` 2. Each function's exposure is handled on the bits: `sinh` and `cosh` return the argument
itself / `1` below `2^-13` before any operation (subnormals included), and the tail uses
`exp_times`; `asinh` and `atanh` return the argument itself below their small guards; `acosh`
returns its domain constants before arithmetic; the intermediate ranges of the moderate formulas
are all in the normal range, so no fp32 operation takes or produces a subnormal on the sweep.
None of the five has a nonzero mismatch in the golden sample or the subnormal sweep.

## M13 L3: cbrt

The check covers thirty-one functions and thirty-two outputs since M13 L3. `cbrt` joins the union:
on Windows (MSVC 14.44, nvcc 12.6.20, `sm_75`) and in WSL2 (GCC 15.2.0, nvcc 12.4.131, `sm_75`):
0 mismatching points between `-ftz=false` and `-ftz=true` on the union of the twenty-eight
one-argument golden files — 258,833 points — and 0 on the 16,777,216 subnormal arguments of the
sweep; `atan2`, `hypot` and `pow` keep their own two-argument blocks (201,326,592 companion pairs
each, 0 mismatches); 0 host/device differences; every `max_ulp` within the declared bound under the
flag — `cbrt` 1. The exponent mod 3 reduction and the subnormal renormalisation run on the bit
patterns, so `y` in `[1, 8)` and every result are normal; the polynomial `q`, `q^2`, the residual
and the quotient are all normal or zero, and the final `2^k` scaling is an exponent-field move.
No mismatch on the golden sample or the subnormal sweep.

## M13 L4: fmod and remainder

The check covers thirty-three functions and thirty-four outputs since M13 L4. `fmod` and `remainder`
join the pair blocks: they are integer arithmetic on the significand and exponent bits with no fp32
operation at all, so the two compilations agree by construction and the measured rows are all zeros.
On Windows (MSVC 14.44, nvcc 12.6.20, `sm_75`) and in WSL2 (GCC 15.2.0, nvcc 12.4.131, `sm_75`):
0 mismatching points between `-ftz=false` and `-ftz=true` on the union of the twenty-eight
one-argument golden files — 258,833 points — and 0 on the 16,777,216 subnormal arguments of the
unary sweep; the five two-argument functions keep their own blocks (`atan2`, `hypot`, `pow`, `fmod`
and `remainder`: golden pairs plus 201,326,592 companion pairs each, 0 mismatches; `fmod` and
`remainder` bound 0); 0 host/device differences; every `max_ulp` within the declared bound under the
flag. No mismatch on the golden sample, the subnormal sweep or any pair block.

## M13 L5: fma

The check covers thirty-four functions and thirty-five outputs since M13 L5. `fma` joins the golden
sample on its 12,468-point three-argument file and gets a reduced ternary grid because a full
three-dimensional subnormal sweep is infeasible: every float32 subnormal pattern (both signs, plus
`±0`: 16,777,216 patterns) is placed in each of `x`, `y` and `z` in turn, and the other two arguments
take 14 fixed companion pairs — `(0,0)`, `(+1,0)`, `(-1,0)`, `(+1,+1)`, `(-1,+1)`,
`(+min_subnormal,+1)`, `(-min_subnormal,+1)`, `(+max_finite,+max_finite)`,
`(-max_finite,-max_finite)`, `(+inf,+1)`, `(-inf,-1)`, `(NaN payload,+1)`, and two normal samples
`(1.5,-2.0)` and `(min_normal,0.5)` — so the grid is `16,777,216 × 3 × 14 = 704,643,072` points. On
Windows (MSVC 14.44, nvcc 12.6.20, `sm_75`) and in WSL2 (GCC 15.2.0, nvcc 12.4.131, `sm_75`): 0
mismatching points between `-ftz=false` and `-ftz=true` on the union of the twenty-eight one-argument
golden files — 258,833 points — and 0 on the 16,777,216 unary subnormal arguments; the five
two-argument blocks remain 0 mismatches on their 201,326,592 companion pairs each; `fma` golden
12,468 points and grid 704,643,072 points, 0 mismatches, 0 host/device differences, max_ulp 0
(bound 0). The fast path runs `ULPGRAD_FMA` only when `x`, `y` and `z` are normal, the product
exponent range keeps the product normal, and the result is finite normal; subnormal operands or
results, zero and infinite results and cancellations take the exact integer path, so no subnormal
passes through `fma.rn.ftz.f32`.

## M14 L1: abs, copysign, isnan, isinf, isfinite

The check covers thirty-nine functions and forty outputs since M14 L1. `abs` joins the unary union;
`copysign` is the sixth two-argument block; `isnan`, `isinf` and `isfinite` are bool outputs checked
as typed unary rows. On Windows (MSVC 14.44, nvcc 12.6.20, `sm_75`) and in WSL2 (GCC 15.2.0, nvcc
12.4.131, `sm_75`): 0 mismatching points between `-ftz=false` and `-ftz=true` on the union of the
twenty-nine one-argument arithmetic golden files — 267,379 points — and 0 on the 16,777,216
arguments of the unary sweep; `copysign` adds 8,728 golden pairs and 201,326,592 companion pairs
(every subnormal in either position, six companions each) with 0 mismatches; the three predicates
add 8,546 golden points each and 16,777,216 typed sweep points each with 0 mismatches; the five
existing pair blocks (`atan2`, `hypot`, `pow`, `fmod`, `remainder`) and the `fma` reduced grid
remain 0; 0 host/device differences; every `max_ulp` within the declared bound under the flag —
`abs` 0, `copysign` 0, predicates 0 mismatches. Bit-level functions do no fp32 arithmetic, so there
is nothing to flush: `abs` clears the sign bit, `copysign` joins the magnitude bits of the first
argument to the sign bit of the second, and the predicates test the exponent and fraction fields.
No mismatch on the golden sample, the subnormal sweep or any pair block.

## M14 L2: ceil, floor, trunc, round, lround, llround

The check covers forty-five functions and forty-six outputs since M14 L2. `ceil`, `floor`,
`trunc` and `round` join the unary union; `lround` and `llround` join the typed unary outputs
alongside the three predicates (five typed outputs total). On Windows (MSVC 14.44, nvcc 12.6.20,
`sm_75`) and in WSL2 (GCC 15.2.0, nvcc 12.4.131, `sm_75`): 0 mismatching points between
`-ftz=false` and `-ftz=true` on the thirty-three one-argument arithmetic golden files —
301,695 points — and 0 on each of the 16,777,216 subnormal arguments of the unary sweep;
the six pair blocks and the `fma` reduced grid remain 0; the five typed outputs (three predicates
plus `lround`/`llround`) add golden points per output (8,546 for each predicate, 8,246 for
`lround`, 8,579 for `llround`) and 16,777,216 sweep points each with 0 mismatches; 0 host/device
differences; every `max_ulp` within the declared bound under the flag — `ceil`, `floor`, `trunc`,
`round` 0, `lround`/`llround` 0 mismatches. The four binary32 functions use the non-FTZ inline PTX
`cvt.rpi`/`cvt.rmi`/`cvt.rzi.f32.f32` on the device with a bit select for the NaN payload (and, for
`round`, a bitwise halfway-away select on the exact difference), while the host path and
`lround`/`llround` work on the exponent and significand bits; no operation takes or produces a
subnormal where the result depends on it, `round`/`lround`/`llround` round halfway away from zero on
magnitudes, and the integer range checks are shifts and comparisons before returning the type's
minimum. No mismatch on the golden sample, the subnormal sweep or any pair block.

## M14 L3: min, max

The check covers forty-seven functions and forty-eight outputs since M14 L3. `min` and `max` join
the two-argument blocks, which are eight now (`atan2`, `hypot`, `pow`, `fmod`, `remainder`,
`copysign`, `min`, `max`), each with its own 201,326,592-point subnormal companion sweep. On Windows
(MSVC 14.44, nvcc 12.6.20, `sm_75`) and in WSL2 (GCC 15.2.0, nvcc 12.4.131, `sm_75`): 0 mismatching
points between `-ftz=false` and `-ftz=true` on the union of the thirty-three one-argument arithmetic
golden files — 301,695 points — and 0 on each of the 16,777,216 subnormal arguments of the unary
sweep; the six older pair blocks and the `fma` reduced grid remain 0; `min` and `max` add 11,863
golden pairs each and 201,326,592 companion pairs each (every subnormal in either position, six
companions each) with 0 mismatches; the five typed outputs are unchanged with 0 mismatches; 0
host/device differences; every `max_ulp` within the declared bound under the flag — `min` and `max`
0 ULP. Both functions compare and select on the bit patterns: NaN selection (one NaN yields the
other operand, both NaN the first argument), signed zeros and the order of subnormals and
infinities depend only on bits and no fp32 operation can flush them. No mismatch on the golden
sample, the subnormal sweep or any pair block.

## The complex layer

The complex layer (`ulpgrad::complex`: seven operators, the six C1 functions and the twenty
analytic functions) is checked as its own block, with 33 golden files (`complex_*`, 1,019,632
result points) and a sweep of its own instead of the scalar union. On Windows (MSVC 14.44, nvcc
12.6.20, `sm_75`) and in WSL2 (GCC 15.2.0, nvcc 12.4.131, `sm_75`): 0 mismatching points between
`-ftz=false` and `-ftz=true` on the 33 golden files, 0 on the 134,217,728 subnormal placements —
every float32 subnormal pattern, both signs and `±0` (16,777,216 patterns), in each of the two
input columns of the C1 unary block and in each of the four columns of the binary block
(companions `1`, `2`, `0.5`: six placements, chunks of 2^21, eight chunks), plus each of the two
input columns of the analytic block (chunks of 2^18, 64 chunks) — and 0 host/device differences.
Every per-component `max_ulp` stays within the declared bound under the flag: `abs` 2, `arg` 2,
`conj` 0, `norm` 1, `proj` 0, `polar` 2 (re / im 2 / 2), `+` 0, binary `-` 0, unary `-` 0, `*` 1
(1 / 1), `/` 2 (2 / 1), `==` and `!=` 0 mismatches; `exp` 2, `log` 2, `log2` 2, `log10` 2, `sqrt`
2, `rsqrt` 6, `pow` 3, `sin` 2, `cos` 3, `sincos` 3 (2 / 2 / 2 / 3), `tan` 4, `asin` 1, `acos` 1,
`atan` 1, `sinh` 2, `cosh` 3, `tanh` 4, `asinh` 1, `acosh` 1, `atanh` 2. The layer does no fp32
operation on a subnormal operand or a subnormal result: zero tests, magnitude order, sign flips
and NaN classification are on the bit patterns; `+`, binary `-` and unary `-` are an exact
integer add and a bit xor; `==` and `!=` compare bits; `abs` and `arg` delegate to `hypot` and
`atan2`; `*` and `/` route every multiplication and division through `multiply_ieee` /
`divide_ieee`, which hoist normal operands, compute in the normal range and scale back once on
the subnormal grid, and the division prescaling is a power-of-two move on the exponent field. A
NaN result is compared bit for bit on the golden sample. No mismatch on the golden files, the
subnormal placements or any block.

The twenty analytic complex functions (`exp`, `log`, `log2`, `log10`, `sqrt`, `rsqrt`, `pow`,
`sin`, `cos`, `sincos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`,
`atanh`) follow the same discipline: zero, infinity and magnitude tests are on the bit patterns;
signed zeros, C11 G.6 infinity rows, axis/cut signs and NaN payloads are carried explicitly
(first NaN poisons every component with its payload; computed qNaN is the positive
`0x7FC00000`); every product, quotient and scaling that can meet a subnormal component goes
through `multiply_ieee`, `divide_ieee`, `scale_value` or the double-double helpers built on them;
the binary64 scalar helpers in `detail/complex_math.h` are limited to the cancellation-prone
algebra above the subnormal float32 path (`sqrt(double)` is the device's correctly rounded double
root; no fp32 compare or negation touches a subnormal where the result depends on it). Their
golden files and subnormal placements are in the same `tests/device/exp_smoke.cu` and
`tests/device/ftz_check.cu` block, in the same function order as `tools/measure_bounds.cpp`; the
declared bounds are checked bit for bit under `-ftz=false` and `-ftz=true` by that device run.
`pow`'s P5/P8 conditioning limits are documented in `docs/functions.md`; its declared bound is
the sample maximum, not a global `|w|` guarantee.

## The other side: libdevice and the intrinsics

Every table above compares the library with itself. The question a consumer asks is what
the flag does to what it calls today — libdevice's own functions and the `__` intrinsics.
`tests/device/ftz_libdevice.cu` answers it on the same golden sample: every point of the
44 float32 scalar golden files that have a counterpart, 442,013 points, nothing subsampled,
read by `tools/reference_csv.h` and measured with `ulp_distance`, the two pieces `harness.h`
already uses. One translation unit, two binaries, nothing but the flag apart, and the flag
each one ran with is read back from a kernel and printed instead of trusted from the
command line. Rows are one per implementation and output: 50 binary32 rows — 40 libdevice
rows over 39 functions (`sincos` has two outputs) and 10 intrinsic rows over 9 intrinsics —
and 5 typed rows for the `bool`/`int64` service functions, compared exact against the
golden. `gelu_tanh`, `sigmoid` and `silu` have no libdevice counterpart, so no row measures
them; the complex layer has none either and stays out.

The `ulpgrad` column is the declared bound from `include/ulpgrad/tables.h`, one per function
and therefore repeated on the intrinsic row. The `documented` column is the figure the
CUDA 12.6 Programming Guide appendix gives for that row's implementation — Table 13 for
libdevice, the Intrinsic Functions section for the `__` intrinsics — and it is where the
side-by-side table below takes its `libdevice` column from. `no ULP figure` means the appendix
lists none for that function; `__expf` carries a formula, while `__logf`, `__log2f`,
`__log10f` and the trig intrinsics carry an absolute error on an interval instead of a
full-range ULP figure.

| function | measured on | `ulpgrad`, bound | documented | points | max ULP `-ftz=false` | max ULP `-ftz=true` | differing | over bound, `-ftz=true` |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `abs` | `fabsf` | 0 | no ULP figure in the appendix | 8,546 | 0 | 8,386,774 | 502 | 0 |
| `acos` | `acosf` | 1 | 2 (full range) | 10,033 | 1 | 1 | 0 | 0 |
| `acosh` | `acoshf` | 2 | 4 (full range) | 11,091 | 2 | 2 | 0 | 0 |
| `asin` | `asinf` | 2 | 2 (full range) | 10,033 | 1 | 8,386,774 | 526 | 520 |
| `asinh` | `asinhf` | 2 | 3 (full range) | 10,691 | 1 | 8,388,607 | 530 | 522 |
| `atan` | `atanf` | 2 | 2 (full range) | 10,164 | 1 | 8,386,774 | 529 | 523 |
| `atanh` | `atanhf` | 2 | 3 (full range) | 8,374 | 2 | 8,388,607 | 530 | 522 |
| `cbrt` | `cbrtf` | 1 | 1 (full range) | 11,210 | 1 | 713,031,679 | 703 | 703 |
| `ceil` | `ceilf` | 0 | 0 (full range) | 8,579 | 0 | 1,065,353,216 | 272 | 272 |
| `cos` | `cosf` | 1 | 2 (full range) | 9,528 | 1 | 1 | 0 | 0 |
| `cos` | `__cosf` | 1 | 2^-21.19 absolute on [-pi, pi], larger otherwise | 9,528 | 2,130,706,432 | 2,130,706,432 | 0 | 0 |
| `cosh` | `coshf` | 1 | 2 (full range) | 7,363 | 2 | 2 | 0 | 0 |
| `erf` | `erff` | 2 | 2 (full range) | 10,959 | 1 | 9,463,461 | 525 | 519 |
| `erfc` | `erfcf` | 3 | 4 (full range) | 12,057 | 3 | 8,388,591 | 1,714 | 1,459 |
| `exp` | `expf` | 1 | 2 (full range) | 9,334 | 1 | 8,388,582 | 479 | 423 |
| `exp` | `__expf` | 1 | 2 + floor(abs(1.173 x)) | 9,334 | 63 | 8,388,518 | 477 | 316 |
| `exp2` | `exp2f` | 1 | 2 (full range) | 7,920 | 2 | 8,388,564 | 351 | 318 |
| `expm1` | `expm1f` | 1 | 1 (full range) | 10,649 | 1 | 8,386,774 | 518 | 514 |
| `floor` | `floorf` | 0 | 0 (full range) | 8,579 | 0 | 1,065,353,216 | 250 | 250 |
| `log` | `logf` | 1 | 1 (full range) | 8,213 | 1 | 1,020,351,408 | 511 | 271 |
| `log` | `__logf` | 1 | 2^-21.41 absolute on [0.5, 2], 3 ULP otherwise | 8,213 | 24,321,578 | 1,020,351,408 | 511 | 271 |
| `log10` | `log10f` | 1 | 2 (full range) | 8,213 | 2 | 1,030,244,328 | 511 | 271 |
| `log10` | `__log10f` | 1 | 2^-24 absolute on [0.5, 2], 3 ULP otherwise | 8,213 | 23,699,219 | 1,030,244,328 | 511 | 271 |
| `log1p` | `log1pf` | 1 | 1 (full range) | 7,012 | 1 | 8,388,607 | 523 | 519 |
| `log2` | `log2f` | 1 | 1 (full range) | 8,213 | 1 | 1,015,283,712 | 511 | 271 |
| `log2` | `__log2f` | 1 | 2^-22 absolute on [0.5, 2], 2 ULP otherwise | 8,213 | 23,947,836 | 1,015,283,712 | 511 | 271 |
| `round` | `roundf` | 0 | 0 (full range) | 8,579 | 0 | 0 | 0 | 0 |
| `rsqrt` | `rsqrtf` | 1 | 2 (full range) | 8,073 | 1 | 545,259,519 | 511 | 271 |
| `sin` | `sinf` | 1 | 2 (full range) | 9,528 | 1 | 8,386,774 | 504 | 502 |
| `sin` | `__sinf` | 1 | 2^-21.41 absolute on [-pi, pi], larger otherwise | 9,528 | 2,120,236,319 | 2,120,236,319 | 0 | 0 |
| `sincos` (out 1) | `sincosf` | 1 / 1 | 2 (full range) | 9,528 | 1 | 8,386,774 | 504 | 502 |
| `sincos` (out 2) | `sincosf` | 1 / 1 | 2 (full range) | 9,528 | 1 | 1 | 0 | 0 |
| `sincos` (out 1) | `__sincosf` | 1 / 1 | same as __sinf: 2^-21.41 absolute on [-pi, pi] | 9,528 | 2,120,236,319 | 2,120,236,319 | 0 | 0 |
| `sincos` (out 2) | `__sincosf` | 1 / 1 | same as __cosf: 2^-21.19 absolute on [-pi, pi] | 9,528 | 2,130,706,432 | 2,130,706,432 | 0 | 0 |
| `sinh` | `sinhf` | 1 | 3 (full range) | 7,363 | 2 | 8,388,607 | 530 | 522 |
| `sqrt` | `sqrtf` | 0 | 0 (-prec-sqrt=true default; 1 on sm_5.2+ otherwise) | 8,373 | 0 | 536,870,911 | 511 | 271 |
| `tan` | `tanf` | 3 | 4 (full range) | 14,528 | 2 | 8,386,774 | 504 | 502 |
| `tan` | `__tanf` | 3 | derived from __sinf(x) * (1/__cosf(x)), no figure | 14,528 | 3,408,824,906 | 3,408,824,906 | 0 | 0 |
| `tanh` | `tanhf` | 2 | 2 (full range) | 7,233 | 2 | 8,386,774 | 522 | 516 |
| `trunc` | `truncf` | 0 | 0 (full range) | 8,579 | 0 | 0 | 0 | 0 |
| `atan2` | `atan2f` | 2 | 3 (full range) | 11,588 | 2 | 1,070,141,403 | 1,047 | 1,036 |
| `copysign` | `copysignf` | 0 | no ULP figure in the appendix | 8,728 | 0 | 0 | 0 | 0 |
| `fmod` | `fmodf` | 0 | 0 (full range) | 15,444 | 0 | 2,155,289,972 | 2,549 | 2,549 |
| `hypot` | `hypotf` | 2 | 3 (full range) | 20,390 | 1 | 11,822,445 | 1,239 | 1,037 |
| `max` | `fmaxf` | 0 | no ULP figure in the appendix | 11,863 | 0 | 8,388,607 | 503 | 0 |
| `min` | `fminf` | 0 | no ULP figure in the appendix | 11,863 | 0 | 8,388,607 | 497 | 0 |
| `pow` | `powf` | 1 | 4 (full range) | 13,217 | 1 | 1,073,741,824 | 946 | 608 |
| `pow` | `__powf` | 1 | derived from exp2f(y * __log2f(x)), no figure | 13,217 | 4,286,578,687 | 4,286,578,687 | 902 | 0 |
| `remainder` | `remainderf` | 0 | 0 (full range) | 15,444 | 0 | 2,151,437,056 | 2,606 | 2,606 |
| `fma` | `fmaf` | 0 | 0 (full range) | 12,468 | 0 | 4,286,578,687 | 926 | 924 |

The typed rows are exact with both flags for `__finitef`, `__isinff`, `__isnanf` and
`lroundf`. `llroundf` disagrees with the golden on 1,310 of its 8,579 points with both
flags, the same points: the golden pins `LLONG_MIN` for out-of-range and NaN inputs where the
C standard leaves the value unspecified, so this is a contract difference and not a flush.
No in-range row disagrees.

| function | measured on | type | points | differing | mismatches off | mismatches on |
|---|---|---|---:|---:|---:|---:|
| `isfinite` | `__finitef` | `bool` | 8,546 | 0 | 0 | 0 |
| `isinf` | `__isinff` | `bool` | 8,546 | 0 | 0 | 0 |
| `isnan` | `__isnanf` | `bool` | 8,546 | 0 | 0 | 0 |
| `llround` | `llroundf` | `int64` | 8,579 | 0 | 1,310 | 1,310 |
| `lround` | `lroundf` | `int64` | 8,246 | 0 | 0 | 0 |

**The problem is not `exp`: it is every function that touches a subnormal**, on the
argument side or on the result side. Thirty-two of the thirty-nine rows with a documented ULP
figure are past it once the flag is on, and none of them is past it with the flag off — the
measurement agrees with the incumbent's own table before it is asked to disagree with it.
`ulpgrad` is the column that does not move: its bounds hold under the flag, and what measures
that is `ftz_check` — the same headers compiled twice and compared bit for bit on the golden
sample and on every float32 subnormal argument — not this run.
The `libdevice` columns are the same sample measured, not the bound, so a measured figure
can sit below the documented one: `erf` measures 1 against a documented 2, which the
side-by-side table below reads as `equal`, not a win.
`acosf`, `acoshf`, `cosf`, `coshf`, `roundf`, `sincosf`'s cosine output and `truncf` keep
their bits and their bound; `cos` is still the clearest silence, because the cosine of a
subnormal is 1 and no subnormal reaches an operation. `copysignf`, `__cosf`, `__sinf`,
`__sincosf` and `__tanf` also change none of their points; `roundf` and `truncf` round a
subnormal to a signed zero, and a flushed operand gives the same zero.

One number carries both shapes. `-87.3365` is a subnormal result of `exp` and a subnormal
argument of `log`: `exp` of `0xC2AEAC50` is the subnormal `0x007FFFE6` and the flagged build
answers zero, 8,388,582 ULP away; `log` of `0x007FFFFC` has `-87.3365` as its answer and the
flagged build answers `-inf`, 1,020,351,408 ULP away. `atan2f` is the largest distance of
the run: `(0x00000001, 0x00000000)` has `pi/2` as its answer and the flushed build answers
zero, 1,070,141,403 ULP away. `fmodf` and `remainderf` are the widest damage by count,
2,549 of 15,444 points and 2,606 of 15,444, against a documented 0 ULP.

The appendix does not always promise a ULP figure. `__logf`, `__log2f` and `__log10f` are an
absolute error on `[0.5, 2]` and a ULP figure outside it; `__sinf` and `__cosf` are an
absolute error on `[-pi, pi]` and nothing beyond, which is why 3,149 of their 9,528 points
have no documented bound at all and why their `max ULP` column is a magnitude rather than a
claim — an absolute error of `2^-21` near a zero result is millions of ULP. Only `__expf`
carries a full-range ULP formula, and 316 of its 9,334 points are past it under the flag.
`__tanf` and `__powf` are documented as derived from other intrinsics with no figure of their
own, so they carry no bound; the measurement still records how far they move and how many
points differ.

The record of the run is `data/ftz-comparison.json` and the `data/ftz-comparison.md` it
generates: the same table, the worst input of every row, the points compared bit for bit
because a NaN is at an end, and the provenance. `tests\device\ftz_libdevice.bat` rebuilds
both binaries and rewrites both files; on WSL2 the two nvcc calls are listed in the record.
The same numbers, browsable: https://mardokhpc.github.io/ulpgrad/.

### Documented bounds, side by side

The comparison of the declared ulpgrad bound with the maximum ULP NVIDIA documents for the
same function in the CUDA 12.6 Programming Guide, appendix *Mathematical Functions*,
"Single-Precision Mathematical Standard Library Functions with Maximum ULP Error"
([CUDA 12.6](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html#mathematical-functions-appendix-standard-functions)).
The `ulpgrad` column is the declared bound from `include/ulpgrad/tables.h`; the `libdevice`
column is documented, not measured here: check it against your toolkit's table. The functions
whose appendix entry is `0 (full range)` (`ceil`, `floor`, `trunc`, `round`, `fma`, `fmod`,
`remainder`, `sqrt` under the default `-prec-sqrt=true`) sit at the same zero as the library.
`__tanf`, `__powf`, `fabsf`, `copysignf`, `fmaxf`, `fminf`, the three predicates,
`lroundf`, `llroundf` and the ML functions have no documented ULP figure to compare against,
and the intrinsics and the `sincos` outputs are listed in the table above.

| Function | ulpgrad | `libdevice` | |
|---|---:|---:|---|
| `acos` | 1 | 2 | better |
| `acosh` | 2 | 4 | better |
| `asin` | 2 | 2 | equal |
| `asinh` | 2 | 3 | better |
| `atan` | 2 | 2 | equal |
| `atan2` | 2 | 3 | better |
| `atanh` | 2 | 3 | better |
| `cbrt` | 1 | 1 | equal |
| `ceil` | 0 | 0 | equal |
| `cos` | 1 | 2 | better |
| `cosh` | 1 | 2 | better |
| `erf` | 2 | 2 | equal |
| `erfc` | 3 | 4 | better |
| `exp` | 1 | 2 | better |
| `exp2` | 1 | 2 | better |
| `expm1` | 1 | 1 | equal |
| `floor` | 0 | 0 | equal |
| `fma` | 0 | 0 | equal |
| `fmod` | 0 | 0 | equal |
| `hypot` | 2 | 3 | better |
| `log` | 1 | 1 | equal |
| `log10` | 1 | 2 | better |
| `log1p` | 1 | 1 | equal |
| `log2` | 1 | 1 | equal |
| `pow` | 1 | 4 | better |
| `remainder` | 0 | 0 | equal |
| `round` | 0 | 0 | equal |
| `rsqrt` | 1 | 2 | better |
| `sin` | 1 | 2 | better |
| `sincos` | 1 / 1 | 2 | better |
| `sinh` | 1 | 3 | better |
| `sqrt` | 0 | 0 | equal |
| `tan` | 3 | 4 | better |
| `tanh` | 2 | 2 | equal |
| `trunc` | 0 | 0 | equal |

18 better, 17 equal, 0 worse.

## icpx 2026.0: the fast model on by default, and -fno-fast-math

The other host compiler is `icpx` (Intel oneAPI DPC++/C++ 2026.0.0, build
`2026.0.0.20260331`), in the container `intel/oneapi:2026.0.0-devel-ubuntu24.04`
(Docker Hub digest `sha256:5a71507a519c7c05302b53fa32487304df2ee211d6d737d7d948eb53726d4d6f`).
The `oneapi` job in `.github/workflows/ci.yml` builds with
`-DCMAKE_CXX_COMPILER=icpx`, adds the same fatal warnings as GCC and Clang
(`-Wall -Wextra -Wpedantic -Werror` in `CMakeLists.txt` for `IntelLLVM`), prints
the compiler's default denormal mode with `tests/oneapi/denormal_probe.cpp`, and
configures the suites with `-DCMAKE_CXX_FLAGS=-fno-fast-math`: the probe
documents the default, the gate measures the library without it.

`tests/oneapi/denormal_probe.cpp`, compiled with the same compiler and default
flags, prints what the default leaves on:

| compile flags | MXCSR | FTZ | DAZ | `min_subnormal*2` | `min_normal*0.5` | `fma(min_subnormal, 2, 0)` |
|---|---|---:|---:|---|---|---|
| default (`-O2`) | `0x00009fc0` | 1 | 1 | `0x00000000` | `0x00000000` | `0x00000000` |
| `-fno-fast-math` | `0x00001f80` | 0 | 0 | `0x00000002` | `0x00400000` | `0x00000002` |
| `-fp-model=precise` | `0x00001f80` | 0 | 0 | `0x00000002` | `0x00400000` | `0x00000002` |
| `-fp-model=precise -fdenormal-fp-math=preserve-sign,preserve-sign` | `0x00009fc0` | 1 | 1 | `0x00000000` | `0x00000000` | `0x00000000` |

The default is wider than the flush: `icpx -v` shows `-fapprox-func
-funsafe-math-optimizations -fno-signed-zeros -mreassociate -freciprocal-math
-fdenormal-fp-math=preserve-sign,preserve-sign -ffp-contract=fast-honor-pragmas`
and `-fveclib=SVML` passed to `clang -cc1`. With `-fp-model=precise` none of
those flags is present; adding `-fdenormal-fp-math=preserve-sign,preserve-sign`
puts back only the flush, as `icpx -v` shows `-fdenormal-fp-math` alone. With
`-fno-fast-math`, `icpx -v` shows `-fmath-errno -ffp-contract=on -fno-rounding-math` and the
same `-fveclib=SVML`, with none of the fast-model flags above; it differs from
`-fp-model=precise` only by the explicit `-complex-range=full` (its default), so the two select
the same code generation.

### Measured result, default flags

Run on 2026-12-17 inside the container above (WSL2 Docker, Ubuntu 24.04.4 LTS,
icpx 2026.0.0, CMake 3.28.3, Ninja 1.11.1, Python 3.12.3), on the 0.7.0 tree with 28 ctest
targets (25 suites plus the release, self-test and minimal-example targets; M14's three later
suites were not in that run). Under the default flags
`ctest` passes **9 of 28** targets on that 0.7.0 tree and fails **19**; the list below is the target and
the first failure the suite prints. This is what the probe and this table document;
the CI gate does not run this configuration.

| ctest target | result | measured failure |
|---|---|---|
| `test_exp` | fail | `expm1` 2 ULP against 1 at `0x3EC12223` (0.37721357) |
| `test_erf` | fail | `erfc` 63 ULP against 3 at `0x410D046E` (8.81358147); tail test fails at `x = 9.19454956` on `EXPECT_GT(value, 0.0f)` (prints actual 0 vs 0) |
| `test_log` | fail | `log` 2 ULP against 1 at `0x3F83592B`; `log2` 2 ULP against 1 at `0x3F6C8E5F`; `log1p` 2 ULP against 1 at `0x3F0CCD3B`; `Log2.PowersOfTwoAreExactlyRepresentable` fails |
| `test_rsqrt` | fail | subnormal sweep worst 545,259,513 ULP against 1 at `0x7FFFF1` |
| `test_roots` | fail | `sqrt` subnormal sweep 536,870,897 ULP against 0 at `0x7FFFF1`; `cbrt` bucket `[16, 32)` 1 ULP against 0 |
| `test_hyperbolic` | fail | `cosh` bucket `[8, 16)` 1 ULP against 0 |
| `test_inverse_hyperbolic` | fail | `asinh` 3 ULP against 2 at `0x3EC16F68` (0.37780309) |
| `test_trig` | fail | `sin` 137,639,268 ULP against 1 at `0x47CD246F` (105032.8671875); `cos` 2,090,645,918 ULP against 1 at `0x4B4EE8BB` (13559995) |
| `test_inverse_trig` | fail | `atan` bucket `[4, 8)` 1 ULP against 0 |
| `test_hypot` | fail | `hypot(0x7FFFFF, 0x7FFFFF)` returned `0xB504F2`, 11,863,282 ULP against 2 |
| `test_pow` | fail | reciprocal 16,777,215 ULP against 1; binade square fails from 512 ULP against 1 |
| `test_remainder` | fail | `fmod` random binary64-oracle pairs diverge under the fast model, first `x=0x758154AE y=0xBB9435` (6,747,978 vs 0) |
| `test_fma` | fail | `fma` golden 11,311 of 11,619 exact, max 422 ULP against 0 at `0xB8B6505 0x53A80FEE 0x9FB72F38` |
| `test_gelu` | fail | `gelu_tanh` 141 ULP against 4 at `0xC11567B4` (-9.33781815) |
| `test_sigmoid_silu` | fail | `sigmoid` bucket `[2, 4)` 2 ULP against 1; `silu` passes |
| `test_special_cases` | fail | 5 of 64 tests: `Rsqrt.SubnormalArgumentIsRenormalisedNotFlushed`, `Erfc.ZeroThresholdAndSubnormalOnsetAreExactOnBothSides`, `Sqrt.ExactSquaresAndSubnormalArguments`, `Log10.SubnormalArgumentsStayFiniteAndTight`, `Cbrt.ZerosInfinitiesSubnormalsAndOddness` |
| `test_fp64_bits` | fail | `Fp64Bits.ScaleByPow2IsExactWhereTheResultIsNormal` |
| `test_fp64_exp` | fail | `Fp64Exp.ResultsInTheSubnormalBandArePositiveSubnormals` |
| `test_fp64_log` | fail | `fp64::log` 2 ULP against 1 at `0x3FF5FF25857DF1D1` (1.37479164); subnormal reduction fails |

The 9 passing targets are `test_config`, `test_bits`, `test_tanh`,
`test_table_freshness`, `test_reference_csv`, `test_fp64_table_freshness`,
`test_release_versions`, `test_gen_table_selfcheck` and `example_minimal`.

### The CI gate: -fno-fast-math

Configured exactly as the `oneapi` job does, with
`-DCMAKE_CXX_FLAGS=-fno-fast-math`, `ctest` passes **28 of 28** targets on that 0.7.0 tree in
the same container (measured 2026-12-17, 0.48 s) and **48 of 48** on the current tree (measured
2026-12-24, 1.99 s). Warnings remain fatal: the compile line
carries `-fno-fast-math` before `-std=c++17 -Wall -Wextra -Wpedantic -Werror`,
and the project targets build clean. No bound in `tables.h` or
`data/error-bounds*.json` was changed.

### Precise with FTZ/DAZ only

With
`-DCMAKE_CXX_FLAGS="-fp-model=precise -fdenormal-fp-math=preserve-sign,preserve-sign"`
the probe reports `mxcsr=0x00009fc0 ftz=1 daz=1` and `icpx -v` shows only
`-fdenormal-fp-math=preserve-sign,preserve-sign` added to the precise flags.
`ctest` passes **16 of 28** targets on that 0.7.0 tree and fails **12**: `test_erf`, `test_log`,
`test_rsqrt`, `test_roots`, `test_hypot`, `test_pow`, `test_remainder`,
`test_fma`, `test_special_cases`, `test_fp64_bits`, `test_fp64_exp` and
`test_fp64_log`. Every golden bound test passes; the 12 failures are the
subnormal-specific tests whose own `ldexp`, `1/x`, casts and comparisons run under
DAZ/FTZ. The run is not a clean suite, and it is not the CI gate; it is recorded
because it separates the flush from the rest of the fast model.

### SYCL

The SYCL half compiles `tests/oneapi/sycl_smoke.cpp` and `tests/oneapi/sycl_broad.cpp` with
`icpx -fsycl -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror -fno-fast-math -I include -c`;
`sycl_smoke` links and runs on the container's `opencl:cpu` device (`Intel(R) OpenCL, Intel(R)
Core(TM) i7-8700K CPU`): 5 points x 215 checks, including the subnormal `0x1p-149`, bit for bit
against the host, 0 mismatches (compile 9.5 s + run 58.5 s with `-fno-fast-math`).

## What this does not prove

- **The sample, not the domain.** The float32 golden sample is 997,543 points in 80 files; the
  sweep is exhaustive over subnormal arguments — the scalar functions and the complex blocks
  alike — and silent about the other 4 billion normal floats. A normal argument is covered
  because the golden files contain one, not because anything enumerates them.
- **One toolchain pair per platform.** nvcc 12.4.131 with GCC 15.2.0 in WSL2 and
  nvcc 12.6.20 with MSVC 14.44 on Windows, `sm_75`, driver 610.88. Another CUDA
  release is another measurement, and it is another libdevice: the table in the previous
  section moves with the toolkit too. The icpx run is a host-side measurement in one
  container: the gate runs with `-fno-fast-math`, the default fast model is documented
  by the probe, and it is not a device pair; no bound was re-derived for it.
- **`-ftz=true` is not `-ffast-math`.** This page says nothing about GCC's
  `-ffast-math`, which also reassociates and changes the argument reduction; the
  recipe is for the flush, not for a fast-math build. The icpx section above measures
  the shipped default with the probe and the gate with `-fno-fast-math`, not a GCC
  fast-math build anyone opted into.
- **One rounding on the grid, measured.** `multiply_scaled` and `divide_scaled`
  round the significand in the normal range and the grid afterwards; a tie that
  sat between the two could differ from a single correctly rounded operation.
  None does on the sample or on the sweep, which is a measurement, not a theorem.

## Reproduction

```bash
# WSL2, Ubuntu, the consumer pair
bash tests/device/run.sh --ftz            # golden sample, sweeps, pair blocks and fma grid
bash tests/device/run.sh                  # M4 parity and bound, -ftz=false

# Windows, MSVC host
tests\device\run.bat --ftz
tests\device\run.bat

# oneAPI/icpx host suites, the `oneapi` job in .github/workflows/ci.yml
docker run --rm -v "$PWD:/src:ro" intel/oneapi:2026.0.0-devel-ubuntu24.04 bash -lc '
  apt-get update && apt-get install -y --no-install-recommends ca-certificates cmake ninja-build python3
  cp -a /src /work && cd /work
  icpx -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
       tests/oneapi/denormal_probe.cpp -o /tmp/denormal_probe && /tmp/denormal_probe
  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx \
        -DCMAKE_CXX_FLAGS=-fno-fast-math -DULPGRAD_BUILD_TESTS=ON -DULPGRAD_BUILD_EXAMPLES=ON
  cmake --build build
  icpx -fsycl -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror -I include \
       -c tests/oneapi/sycl_smoke.cpp -o build/sycl_smoke.o
  icpx -fsycl -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror -I include \
       tests/oneapi/sycl_smoke.cpp -o build/sycl_smoke && ./build/sycl_smoke
  ctest --test-dir build --output-on-failure'
```
