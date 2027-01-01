# libdevice and the intrinsics under `-ftz=true`

The golden sample `exp_smoke.cu` runs, every point of the 44 float32 scalar golden files
that have a counterpart and nothing subsampled, measured on the calls a consumer makes
instead of the library: libdevice's own functions and the `__` intrinsic where one exists.
One translation unit, `tests/device/ftz_libdevice.cu`, compiled twice by
`tests/device/ftz_libdevice.bat` (or the same two nvcc calls under WSL2); nothing but the
flag differs.

- generated: 2027-01-01
- commit: `38aae708633dbe8815c37e39b6ce9231149ed83d` on `site-restyle`, with 7 tracked files
  modified at run time: `data/ftz-comparison.json`, `data/ftz-comparison.md`, `docs/ftz.md`,
  `tests/device/ftz_libdevice.bat`, `tests/device/ftz_libdevice.cu`, and more
- device: NVIDIA GeForce RTX 2060 SUPER, sm_75 (the capability both binaries were built for)
- driver: 610.88 (CUDA API 13.3), runtime 12.4, nvcc 12.4.131, host GCC 13.4.0
- sample: 44 golden files, 442,013 points
- the flag in effect, read from a kernel: `-ftz=false` kept, `-ftz=true` flushed

`max ULP` is the distance from the correctly rounded golden value. `differing` is the number
of points whose result changes between the two builds. `over bound` counts the points past
the figure the CUDA Programming Guide documents for that exact implementation; `no bound`
counts the points that documentation does not cover at all, which for a function the
appendix lists no figure for is every measured point. Rows are one per implementation and
output; the `bool` and `int64` service outputs are compared exact and carry `mismatches`
instead of a ULP figure.

| function | implementation | output | points | max ULP, `-ftz=false` | max ULP, `-ftz=true` | differing | documented | over bound off | over bound on | no bound |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| `abs` | `fabsf` | 1/1 | 8,546 | 0 | 8,386,774 | 502 | no ULP figure in the appendix | 0 | 0 | 8,539 |
| `acos` | `acosf` | 1/1 | 10,033 | 1 | 1 | 0 | 2 (full range) | 0 | 0 | 0 |
| `acosh` | `acoshf` | 1/1 | 11,091 | 2 | 2 | 0 | 4 (full range) | 0 | 0 | 0 |
| `asin` | `asinf` | 1/1 | 10,033 | 1 | 8,386,774 | 526 | 2 (full range) | 0 | 520 | 0 |
| `asinh` | `asinhf` | 1/1 | 10,691 | 1 | 8,388,607 | 530 | 3 (full range) | 0 | 522 | 0 |
| `atan` | `atanf` | 1/1 | 10,164 | 1 | 8,386,774 | 529 | 2 (full range) | 0 | 523 | 0 |
| `atanh` | `atanhf` | 1/1 | 8,374 | 2 | 8,388,607 | 530 | 3 (full range) | 0 | 522 | 0 |
| `cbrt` | `cbrtf` | 1/1 | 11,210 | 1 | 713,031,679 | 703 | 1 (full range) | 0 | 703 | 0 |
| `ceil` | `ceilf` | 1/1 | 8,579 | 0 | 1,065,353,216 | 272 | 0 (full range) | 0 | 272 | 0 |
| `cos` | `cosf` | 1/1 | 9,528 | 1 | 1 | 0 | 2 (full range) | 0 | 0 | 0 |
| `cos` | `__cosf` | 1/1 | 9,528 | 2,130,706,432 | 2,130,706,432 | 0 | 2^-21.19 absolute on [-pi, pi], larger otherwise | 0 | 0 | 3,149 |
| `cosh` | `coshf` | 1/1 | 7,363 | 2 | 2 | 0 | 2 (full range) | 0 | 0 | 0 |
| `erf` | `erff` | 1/1 | 10,959 | 1 | 9,463,461 | 525 | 2 (full range) | 0 | 519 | 0 |
| `erfc` | `erfcf` | 1/1 | 12,057 | 3 | 8,388,591 | 1,714 | 4 (full range) | 0 | 1,459 | 0 |
| `exp` | `expf` | 1/1 | 9,334 | 1 | 8,388,582 | 479 | 2 (full range) | 0 | 423 | 0 |
| `exp` | `__expf` | 1/1 | 9,334 | 63 | 8,388,518 | 477 | 2 + floor(abs(1.173 x)) | 0 | 316 | 0 |
| `exp2` | `exp2f` | 1/1 | 7,920 | 2 | 8,388,564 | 351 | 2 (full range) | 0 | 318 | 0 |
| `expm1` | `expm1f` | 1/1 | 10,649 | 1 | 8,386,774 | 518 | 1 (full range) | 0 | 514 | 0 |
| `floor` | `floorf` | 1/1 | 8,579 | 0 | 1,065,353,216 | 250 | 0 (full range) | 0 | 250 | 0 |
| `log` | `logf` | 1/1 | 8,213 | 1 | 1,020,351,408 | 511 | 1 (full range) | 0 | 271 | 0 |
| `log` | `__logf` | 1/1 | 8,213 | 24,321,578 | 1,020,351,408 | 511 | 2^-21.41 absolute on [0.5, 2], 3 ULP otherwise | 0 | 271 | 0 |
| `log10` | `log10f` | 1/1 | 8,213 | 2 | 1,030,244,328 | 511 | 2 (full range) | 0 | 271 | 0 |
| `log10` | `__log10f` | 1/1 | 8,213 | 23,699,219 | 1,030,244,328 | 511 | 2^-24 absolute on [0.5, 2], 3 ULP otherwise | 0 | 271 | 0 |
| `log1p` | `log1pf` | 1/1 | 7,012 | 1 | 8,388,607 | 523 | 1 (full range) | 0 | 519 | 0 |
| `log2` | `log2f` | 1/1 | 8,213 | 1 | 1,015,283,712 | 511 | 1 (full range) | 0 | 271 | 0 |
| `log2` | `__log2f` | 1/1 | 8,213 | 23,947,836 | 1,015,283,712 | 511 | 2^-22 absolute on [0.5, 2], 2 ULP otherwise | 0 | 271 | 0 |
| `round` | `roundf` | 1/1 | 8,579 | 0 | 0 | 0 | 0 (full range) | 0 | 0 | 0 |
| `rsqrt` | `rsqrtf` | 1/1 | 8,073 | 1 | 545,259,519 | 511 | 2 (full range) | 0 | 271 | 0 |
| `sin` | `sinf` | 1/1 | 9,528 | 1 | 8,386,774 | 504 | 2 (full range) | 0 | 502 | 0 |
| `sin` | `__sinf` | 1/1 | 9,528 | 2,120,236,319 | 2,120,236,319 | 0 | 2^-21.41 absolute on [-pi, pi], larger otherwise | 0 | 0 | 3,149 |
| `sincos` | `sincosf` | 1/2 | 9,528 | 1 | 8,386,774 | 504 | 2 (full range) | 0 | 502 | 0 |
| `sincos` | `sincosf` | 2/2 | 9,528 | 1 | 1 | 0 | 2 (full range) | 0 | 0 | 0 |
| `sincos` | `__sincosf` | 1/2 | 9,528 | 2,120,236,319 | 2,120,236,319 | 0 | same as __sinf: 2^-21.41 absolute on [-pi, pi] | 0 | 0 | 3,149 |
| `sincos` | `__sincosf` | 2/2 | 9,528 | 2,130,706,432 | 2,130,706,432 | 0 | same as __cosf: 2^-21.19 absolute on [-pi, pi] | 0 | 0 | 3,149 |
| `sinh` | `sinhf` | 1/1 | 7,363 | 2 | 8,388,607 | 530 | 3 (full range) | 0 | 522 | 0 |
| `sqrt` | `sqrtf` | 1/1 | 8,373 | 0 | 536,870,911 | 511 | 0 (-prec-sqrt=true default; 1 on sm_5.2+ otherwise) | 0 | 271 | 0 |
| `tan` | `tanf` | 1/1 | 14,528 | 2 | 8,386,774 | 504 | 4 (full range) | 0 | 502 | 0 |
| `tan` | `__tanf` | 1/1 | 14,528 | 3,408,824,906 | 3,408,824,906 | 0 | derived from __sinf(x) * (1/__cosf(x)), no figure | 0 | 0 | 14,523 |
| `tanh` | `tanhf` | 1/1 | 7,233 | 2 | 8,386,774 | 522 | 2 (full range) | 0 | 516 | 0 |
| `trunc` | `truncf` | 1/1 | 8,579 | 0 | 0 | 0 | 0 (full range) | 0 | 0 | 0 |
| `atan2` | `atan2f` | 1/1 | 11,588 | 2 | 1,070,141,403 | 1,047 | 3 (full range) | 0 | 1,036 | 0 |
| `copysign` | `copysignf` | 1/1 | 8,728 | 0 | 0 | 0 | no ULP figure in the appendix | 0 | 0 | 8,075 |
| `fmod` | `fmodf` | 1/1 | 15,444 | 0 | 2,155,289,972 | 2,549 | 0 (full range) | 0 | 2,549 | 0 |
| `hypot` | `hypotf` | 1/1 | 20,390 | 1 | 11,822,445 | 1,239 | 3 (full range) | 0 | 1,037 | 0 |
| `max` | `fmaxf` | 1/1 | 11,863 | 0 | 8,388,607 | 503 | no ULP figure in the appendix | 0 | 0 | 11,538 |
| `min` | `fminf` | 1/1 | 11,863 | 0 | 8,388,607 | 497 | no ULP figure in the appendix | 0 | 0 | 11,538 |
| `pow` | `powf` | 1/1 | 13,217 | 1 | 1,073,741,824 | 946 | 4 (full range) | 0 | 608 | 0 |
| `pow` | `__powf` | 1/1 | 13,217 | 4,286,578,687 | 4,286,578,687 | 902 | derived from exp2f(y * __log2f(x)), no figure | 0 | 0 | 11,867 |
| `remainder` | `remainderf` | 1/1 | 15,444 | 0 | 2,151,437,056 | 2,606 | 0 (full range) | 0 | 2,606 | 0 |
| `fma` | `fmaf` | 1/1 | 12,468 | 0 | 4,286,578,687 | 926 | 0 (full range) | 0 | 924 | 0 |

## Typed service outputs, compared exact

These rows return `bool` or `int64`; there is no ULP distance to take, so the measurement
compares the result against the golden value and counts mismatches. A mismatch with
`-ftz=true` that is absent with `-ftz=false` is a flush reaching the result.

| function | implementation | type | points | differing | mismatches off | mismatches on | documented |
|---|---|---|---:|---:|---:|---:|---|
| `isfinite` | `__finitef` | `bool` | 8,546 | 0 | 0 | 0 | no ULP figure; compared exact |
| `isinf` | `__isinff` | `bool` | 8,546 | 0 | 0 | 0 | no ULP figure; compared exact |
| `isnan` | `__isnanf` | `bool` | 8,546 | 0 | 0 | 0 | no ULP figure; compared exact |
| `llround` | `llroundf` | `int64` | 8,579 | 0 | 1,310 | 1,310 | 0 (full range) |
| `lround` | `lroundf` | `int64` | 8,246 | 0 | 0 | 0 | 0 (full range) |

## Coverage of the float32 scalar golden files

44 of the 47 float32 scalar functions in `data/error-bounds.json` have at least one row
here: 50 binary32 rows (libdevice and intrinsic), 5 typed rows.

No comparison exists for `gelu_tanh`, `sigmoid`, `silu`: libdevice ships no function with
that contract, so there is no counterpart to measure. The library's own implementation is
the only one, and `tests/device/ftz_check.cu` measures it against itself under both flags.
The complex layer has no libdevice counterpart either and stays out of this table.

The `__logf`, `__log2f`, `__log10f` and the trig intrinsics carry an absolute-error promise
on an interval instead of a full-range ULP figure; their `max ULP` cell is a magnitude, not
a promise: near a zero result an absolute error of `2^-21` is millions of ULP, which is why
`__logf` shows tens of millions in the unflagged column while `over bound` stays at zero.
`__expf` is the one intrinsic with a full-range ULP formula, `2+floor(abs(1.173x))`, and it
is judged against that formula point by point. `__tanf` and `__powf` are documented as
derived from other intrinsics with no figure of their own, so they carry no bound.

## What the numbers say

- Without the flag, no row with a documented ULP figure is past it: `over bound off` is zero
  on all 39 of them. With it, 32 are past: `asinf`, `asinhf`, `atanf`, `atanhf`, `cbrtf`,
  `ceilf`, `erff`, `erfcf`, `expf`, `exp2f`, `expm1f`, `floorf`, `logf`, `__logf`, `log10f`,
  `__log10f`, `log1pf`, `log2f`, `__log2f`, `rsqrtf`, `sinf`, `sincosf` (output 1), `sinhf`,
  `sqrtf`, `tanf`, `tanhf`, `atan2f`, `fmodf`, `hypotf`, `powf`, `remainderf`, `fmaf`.
- The largest distance is `atan2f` on the `atan2` sample: the point 0x00000001, 0x00000000
  has a golden value of 1.5708 and the flushed build answers 0, 1,070,141,403 ULP away.
- Under the flag 7 documented rows keep their bits and their bound: `acosf`, `acoshf`,
  `cosf`, `coshf`, `roundf`, `sincosf` (output 2), `truncf`.
- `__expf` is the one intrinsic with a full-range ULP figure, and the flag puts 316 of its
  9,334 points past it.
- `__logf` changes 511 of 8,213 points and `logf` changes 511: the same points.
- `__log10f` changes 511 of 8,213 points and `log10f` changes 511: the same points.
- `__log2f` changes 511 of 8,213 points and `log2f` changes 511: the same points.
- `__sinf` changes 0 of 9,528 points and `sinf` changes 504: a different set.
- `__sincosf` changes 0 of 9,528 points and `sincosf` changes 504: a different set.
- `llroundf` disagrees with the golden on 1,310 of 8,579 points with both flags: the flag
  did not move them, so this is a contract difference (a row the C standard leaves
  unspecified, or a pinned convention), not a flush.
- Typed rows exact in both builds: `__finitef`, `__isinff`, `__isnanf`, `lroundf`.

The JSON also carries how many points were compared bit for bit because an argument or the
golden value is a NaN, and how many of those differ: libdevice and the golden generator do
not canonicalise a NaN result the same way, which is not an FTZ question and stays out of
the ULP count. `tests/device/ftz_check.cu` is what measures the library's own headers under
both flags.

## Reproduction

Run from the repository root:

```bash
nvcc -arch=sm_75 -std=c++17 -O2 -I include -I tools -ftz=false -o build/device/ftz_libdevice_off tests/device/ftz_libdevice.cu
nvcc -arch=sm_75 -std=c++17 -O2 -I include -I tools -ftz=true -o build/device/ftz_libdevice_on tests/device/ftz_libdevice.cu
build/device/ftz_libdevice_off data/reference tests/device/ftz_libdevice_off.bin > tests/device/ftz_libdevice_off.log
build/device/ftz_libdevice_on data/reference tests/device/ftz_libdevice_on.bin > tests/device/ftz_libdevice_on.log
python tools/ftz_report.py --off-log tests/device/ftz_libdevice_off.log --off-dump tests/device/ftz_libdevice_off.bin --on-log tests/device/ftz_libdevice_on.log --on-dump tests/device/ftz_libdevice_on.bin --flags "-arch=sm_75 -std=c++17 -O2 -I include -I tools"
```

`tests\device\ftz_libdevice.bat` runs all of it on Windows and writes this file and its
JSON; the JSON carries the worst inputs, the NaN counts, the flag each dump was built with
and the per-bucket maxima for both flags. The dump format is version 2: one uint64 per
point, with the kind of each column in its header.
