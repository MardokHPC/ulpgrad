# libdevice and the intrinsics under `-ftz=true`

The golden sample `exp_smoke.cu` runs, every point of the fourteen committed files named
here and nothing subsampled, measured on the calls a consumer makes instead of the library:
libdevice's own functions and the `__` intrinsic where one exists. One translation unit,
`tests\device\ftz_libdevice.cu`, compiled twice by `tests/device/ftz_libdevice.bat`; nothing
but the flag differs.

- generated: 2026-12-15
- commit: `01c02d038158a97b6c30297170f5cf176152d8f2` on `viz`, with 2 tracked files modified
  at run time: `tests/device/ftz_libdevice.cu`, `tools/ftz_report.py`
- device: NVIDIA GeForce RTX 2060 SUPER, sm_75 (the capability both binaries were built for)
- driver: 610.88 (CUDA API 13.3), runtime 12.6, nvcc 12.6.20, host MSVC 1944
- sample: 14 golden files, 142,810 points
- the flag in effect, read from a kernel: `-ftz=false` kept, `-ftz=true` flushed

`max ULP` is the distance from the correctly rounded golden value. `differing` is the number
of points whose bits change between the two builds. `over bound` counts the points past the
figure the CUDA Programming Guide documents for that exact implementation; `no bound` counts
the points that documentation does not cover at all, which for the trig intrinsics is most
of a sample that reaches `2^24`.

| function | implementation | points | max ULP, `-ftz=false` | max ULP, `-ftz=true` | differing | documented | over bound off | over bound on | no bound |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| `exp` | `expf` | 9,334 | 1 | 8,388,582 | 479 | 2 (full range) | 0 | 423 | 0 |
| `exp` | `__expf` | 9,334 | 63 | 8,388,518 | 477 | 2 + floor(abs(1.173 x)) | 0 | 316 | 0 |
| `log` | `logf` | 8,213 | 1 | 1,020,351,408 | 511 | 1 (full range) | 0 | 271 | 0 |
| `log` | `__logf` | 8,213 | 24,321,578 | 1,020,351,408 | 511 | 2^-21.41 absolute on [0.5, 2], 3 ULP otherwise | 0 | 271 | 0 |
| `log2` | `log2f` | 8,213 | 1 | 1,015,283,712 | 511 | 1 (full range) | 0 | 271 | 0 |
| `log2` | `__log2f` | 8,213 | 23,947,836 | 1,015,283,712 | 511 | 2^-22 absolute on [0.5, 2], 2 ULP otherwise | 0 | 271 | 0 |
| `sin` | `sinf` | 9,528 | 1 | 8,386,774 | 504 | 2 (full range) | 0 | 502 | 0 |
| `sin` | `__sinf` | 9,528 | 2,120,236,319 | 2,120,236,319 | 0 | 2^-21.41 absolute on [-pi, pi], larger otherwise | 0 | 0 | 3,149 |
| `cos` | `cosf` | 9,528 | 1 | 1 | 0 | 2 (full range) | 0 | 0 | 0 |
| `cos` | `__cosf` | 9,528 | 2,130,706,432 | 2,130,706,432 | 0 | 2^-21.19 absolute on [-pi, pi], larger otherwise | 0 | 0 | 3,149 |
| `tanh` | `tanhf` | 7,233 | 2 | 8,386,774 | 522 | 2 (full range) | 0 | 516 | 0 |
| `expm1` | `expm1f` | 10,649 | 1 | 8,386,774 | 518 | 1 (full range) | 0 | 514 | 0 |
| `log1p` | `log1pf` | 7,012 | 1 | 8,388,607 | 523 | 1 (full range) | 0 | 519 | 0 |
| `rsqrt` | `rsqrtf` | 8,073 | 1 | 545,259,519 | 511 | 2 (full range) | 0 | 271 | 0 |
| `erf` | `erff` | 10,959 | 1 | 9,463,461 | 525 | 2 (full range) | 0 | 519 | 0 |
| `erfc` | `erfcf` | 12,057 | 3 | 8,388,591 | 1,714 | 4 (full range) | 0 | 1,459 | 0 |
| `asin` | `asinf` | 10,033 | 1 | 8,386,774 | 526 | 2 (full range) | 0 | 520 | 0 |
| `atan2` | `atan2f` | 11,588 | 2 | 1,070,141,403 | 1,047 | 3 (full range) | 0 | 1,036 | 0 |
| `hypot` | `hypotf` | 20,390 | 1 | 11,822,445 | 1,239 | 3 (full range) | 0 | 1,037 | 0 |

## The documentation is not always a ULP figure

The appendix gives a maximum ULP for every libdevice function above. Four of the intrinsics
are documented as an absolute error on a range instead, `__logf` and `__log2f` on `[0.5, 2]`
and `__sinf` and `__cosf` on `[-pi, pi]`, with no figure beyond it. Their `max ULP` cell is
a magnitude, not a promise: near a zero result an absolute error of `2^-21` is millions of
ULP, which is why `__logf` shows tens of millions in the unflagged column while `over bound`
stays at zero. `__expf` is the only intrinsic with a full-range ULP formula,
`2+floor(abs(1.173x))`, and it is judged against that formula point by point.

`__tanf` is absent on purpose: this run predates the library's `tan`, so no golden file has
a tangent as its reference, and measuring the intrinsic against `tanh`'s sample would
describe a different function.

## What the numbers say

- Without the flag, no libdevice row is past the documented bound: `over bound off` is zero
  on all 14 of them. With it, 13 are past: `expf`, `logf`, `log2f`, `sinf`, `tanhf`,
  `expm1f`, `log1pf`, `rsqrtf`, `erff`, `erfcf`, `asinf`, `atan2f`, `hypotf`.
- `cosf` is the exception: it changes none of its 9,528 points, because `cos` of a subnormal
  is 1 and no subnormal reaches an operation. `__sinf` and `__cosf` change none of theirs
  either, 9,528 points each, while libdevice's `sinf` changes 504.
- The largest distance is `atan2f` on the `atan2` sample: the point 0x00000001, 0x00000000
  has a golden value of 1.5708 and the flushed build answers 0, 1,070,141,403 ULP away.
- `__expf` is the one intrinsic with a full-range ULP figure, and the flag puts 316 of its
  9,334 points past it.
- `__logf` changes 511 of 8,213 points and `logf` changes 511: the same points, down to the
  same `-inf` from a flushed argument. Its `over bound` counts only the points outside the
  range where the appendix states an absolute figure.
- `__log2f` changes 511 of 8,213 points and `log2f` changes 511: the same points, down to
  the same `-inf` from a flushed argument. Its `over bound` counts only the points outside
  the range where the appendix states an absolute figure.

The JSON also carries how many points were compared bit for bit because an argument or the
golden value is a NaN, and how many of those differ: libdevice and the golden generator do
not canonicalise a NaN result the same way, which is not an FTZ question and stays out of
the ULP count.

## Reproduction

Run from the repository root:

```bat
nvcc -arch=sm_75 -std=c++17 -O2 -I include -I tools -ftz=false -o tests\device\ftz_libdevice_off.exe tests\device\ftz_libdevice.cu
nvcc -arch=sm_75 -std=c++17 -O2 -I include -I tools -ftz=true -o tests\device\ftz_libdevice_on.exe tests\device\ftz_libdevice.cu
tests\device\ftz_libdevice_off.exe data\reference tests\device\ftz_libdevice_off.bin
tests\device\ftz_libdevice_on.exe data\reference tests\device\ftz_libdevice_on.bin
python tools\ftz_report.py --off-log <off log> --off-dump tests\device\ftz_libdevice_off.bin --on-log <on log> --on-dump tests\device\ftz_libdevice_on.bin
```

`tests\device\ftz_libdevice.bat` runs all of it and writes this file and its JSON; the JSON
carries the worst inputs, the NaN counts, the flag each dump was built with and the per-
bucket maxima for both flags.
