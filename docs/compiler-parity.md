# Compiler parity: GCC x nvcc

The library claims the same bits on the CPU and on the GPU. That claim is a
measurement, and a measurement is only worth something with the pair of
compilers it was taken on written next to it. This page records the pair the
consumer model uses -- host GCC with its flags, device nvcc with its defaults --
the run that answered it, and the audit of every free product in the headers
that the answer depends on.

## The claim, per pair of compilers

The rows below are the M4 run on the thirteen functions of that milestone; the
M7, M8, M9, M10, M12, M13 and M14 sections at the end carry the same two pairs to
forty-seven float32 functions and 465,163 points, and the fp64 line at M10 to its
own two files and 54,202 points; the page stops there.

| host | device | result |
|---|---|---|
| MSVC 35229, `/O2`, x64 | nvcc, CUDA 12.6, `sm_75` | 0 mismatch on 112,813 points: the device-check run on the thirteen-function sample of [`ftz.md`](ftz.md), taken before this page |
| **GCC 15.2.0, `-O3 -march=native -ffp-contract=off`** | **nvcc 12.4.131, `sm_75`, `-ftz=false -fmad=true`** | **0 mismatch on 112,813 points, below** |
| GCC 15.2.0, same flags | MSVC 35229 (host against host) | 0 mismatch on 112,813 points |

The third row is not a device claim: it is the one that says the two CPU
compilers agree with each other, which is what makes the first two rows one fact
about the library rather than two facts about two builds -- and the second and
third together carry the first by transitivity on the same sample.

## The run

One process, in WSL2: nvcc compiles the device code, and the host half of the
same translation unit goes through GCC with the flags the consumer uses.

```bash
nvcc -arch=sm_75 -std=c++17 -O2 \
     --compiler-options "-O3 -march=native -ffp-contract=off" \
     -I include -o exp_smoke tests/device/exp_smoke.cu
./exp_smoke data/reference
```

`bash tests/device/run.sh` is the same build and run in one command, with the
output directory under `build/`; `bash tests/device/run.sh --ftz` is the FTZ
check in [`ftz.md`](ftz.md).

Output, unedited:

```text
reference: data/reference, 112813 points in 13 golden files
parity: host against device, bit for bit, every function on every point
bound: device against the mpmath reference, declared bound from tables.h
erf    parity 112813 points, 0 mismatch  |  bound  10956 points (+3 NaN), max 2 ulp (bound 2)  ok
erfc   parity 112813 points, 0 mismatch  |  bound  12054 points (+3 NaN), max 3 ulp (bound 3)  ok
exp    parity 112813 points, 0 mismatch  |  bound   9331 points (+3 NaN), max 1 ulp (bound 1)  ok
exp2   parity 112813 points, 0 mismatch  |  bound   7917 points (+3 NaN), max 1 ulp (bound 1)  ok
expm1  parity 112813 points, 0 mismatch  |  bound  10646 points (+3 NaN), max 1 ulp (bound 1)  ok
gelu_tanh  parity 112813 points, 0 mismatch  |  bound   9157 points (+3 NaN), max 4 ulp (bound 4)  ok
log    parity 112813 points, 0 mismatch  |  bound   7969 points (+244 NaN), max 1 ulp (bound 1)  ok
log2   parity 112813 points, 0 mismatch  |  bound   7969 points (+244 NaN), max 1 ulp (bound 1)  ok
log1p  parity 112813 points, 0 mismatch  |  bound   7005 points (+7 NaN), max 1 ulp (bound 1)  ok
rsqrt  parity 112813 points, 0 mismatch  |  bound   7829 points (+244 NaN), max 1 ulp (bound 1)  ok
sigmoid  parity 112813 points, 0 mismatch  |  bound   6992 points (+3 NaN), max 2 ulp (bound 2)  ok
silu   parity 112813 points, 0 mismatch  |  bound   6992 points (+3 NaN), max 2 ulp (bound 2)  ok
tanh   parity 112813 points, 0 mismatch  |  bound   7230 points (+3 NaN), max 2 ulp (bound 2)  ok
PASS: 13 of 13 functions within parity and bound
```

1,466,569 bit comparisons (13 functions on the union of the 112,813 points), none
different. The environment is recorded because the answer depends on it: Ubuntu
26.04.1 in WSL2, CUDA 12.4.131, GCC 15.2.0-16ubuntu1 as the host compiler of
nvcc, `cicc -ftz=0 -prec_div=1 -prec_sqrt=1 -fmad=1` as the device flags, an RTX
2060 SUPER (`sm_75`, driver 610.88) on an i7-8700K.

## The audit: 14 products, none contracted

`-ffp-contract=off` is not what keeps the host and the device equal. It only
tells the host compiler not to fuse, and each free product in the headers is
still a place where the two compilers are allowed to differ. There are 14
`*` operators on `float` in the headers; 3 of them are already inside a fused
operation, and the other 11 are listed here with the reason they are not.

| site | product | why it is not `ULPGRAD_FMA` |
|---|---|---|
| `detail/bits.h` | none | `scale_by_pow2` works on the bit pattern: no `fp32` multiply in the subnormal path |
| `exp.h:24`, `exp.h:56`, `exp.h:92` | `x * inv_ln2` | argument of `round_to_nearest_even`: a call, so there is no addend to fuse with |
| `exp.h:37` | `factor * y` | argument of `scale_by_pow2`, which is bit-level |
| `log.h:65`, `log.h:120` | `z = s * s` | feeds the Horner chain as a multiplicand; a product needs an adjacent addend to be contracted with, and there is none |
| `log.h:72`, `log.h:131` | `two_s * z` | inside `ULPGRAD_FMA(..., 0.0f)`: already pinned |
| `rsqrt.h:44` | `half = 0.5f * m` | exact by the exponent, a power of two changes no bit of the significand |
| `rsqrt.h:47` | `square = y * y` | multiplicand of the Newton step; no adjacent addend |
| `tanh.h:28` | `square = x * x` | same, in the polynomial branch |
| `tanh.h:34` | `x * square` | inside `ULPGRAD_FMA(..., tail, x)`: already pinned |
| `tanh.h:37` | `x * two_log2_e` | argument of `exp2`: a call |
| `sigmoid.h`, `silu.h` | none | both are a division and an `fma`, no product at all |
| `gelu.h` | none | not one `*` operator on a float: every product is written as an argument of `ULPGRAD_FMA` |
| `erf.h:111` | `x * p` | the return value, no adjacent addend -- and pinning it would be wrong, see below |

The table above is an argument. The measurement behind it is a probe: the same
translation unit, host only, compiled four ways, all 112,813 points dumped and
diffed. The dumper is a session artifact of about 60 lines that calls each
function on each golden input and prints `name input_bits output_bits`; it is not
in the repository, so this paragraph records its result rather than handing over
a file to run. The same translation unit is the committed
`tests/device/exp_smoke.cu`, whose host half does the same thing.

```bash
g++ -std=c++17 -O3 -march=native -ffp-contract={off,on,fast} -I include -o dump dump_bits.cpp
./dump data/reference > bits_{off,on,fast}.txt
```

- `off`, `on`, `fast` and the default (`-O3 -march=native` with no flag) produce
  **identical bits** on all 112,813 points.
- Their disassembly is identical too, and all four contain the same 185 `vfmadd`
  instructions: they are the `std::fmaf` calls being inlined, not contractions.
- MSVC's dump of the same points is identical to GCC's, so the two CPU
  compilers do not disagree anywhere on the sample either. The committed
  evidence for that is `data/error-bounds.json` against
  `data/error-bounds-gcc.json`: every `max_ulp`, every bucket bound, every
  bucket's `worst_input` and every `exactly_rounded_pct` is the same number in
  both, which is consistent with bit-identical output but does not prove it: one differing bit
  that leaves the point under the existing maximum, and out of the exactly-rounded count's last
  printed digit, moves none of those fields. The four-way dump above is what proves the bits.

GCC therefore contracts nothing here, with contraction enabled, on this target.
That is the fact that makes `tables.h` able to declare one number for both.

### Why `erf.h:111` stays a bare product

`erf(x) = x * P(x^2)` relies on the sign of a zero riding on the product:
`tests/test_special_cases.cpp:460` requires `erf(-0) == -0`. Pinning it with the
usual `ULPGRAD_FMA(x, p, 0.0f)` would round `-0 * p + 0` to `+0`, and the test
would fail. Measured, not assumed:

```text
(-0.0f) * p               = 0x80000000
std::fmaf(-0.0f, p, 0.0f) = 0x00000000
```

A product whose addend is zero is only value-neutral when the product cannot be
a signed zero, which is exactly why the pins in `gelu.h` are safe and this one
would not be.

## Mutation control

A parity test that passes because it compares nothing looks the same as a parity
test that passes. The control: a scratch copy of the tree, one product unpinned,
the same command.

`gelu.h` loses the pin on `b_hi * x2`, which leaves `u = 1.0f + p` as a free
product adjacent to an addition -- the exact shape nvcc contracts and GCC with
`-ffp-contract=off` does not.

| tree | result |
|---|---|
| scratch copy, unmodified | exit 0, `PASS: 13 of 13` |
| scratch copy, `p = b_hi * x2` | exit 1, **5,071 of 112,813 points differ** on `gelu_tanh`, device up to **119 ulp** from the reference against a declared bound of 4 |

The first five, as the harness prints them:

```text
PARITY  gelu_tanh x=0xBFA3E6A4 host=0xBE039A1C device=0xBE039A1D
PARITY  gelu_tanh x=0xBF11D9AE host=0xBE25F735 device=0xBE25F734
PARITY  gelu_tanh x=0xBF9FA901 host=0xBE07CB1B device=0xBE07CB1A
PARITY  gelu_tanh x=0xBF97B4EC host=0xBE0F6307 device=0xBE0F6308
PARITY  gelu_tanh x=0xBF82093D host=0xBE213CB6 device=0xBE213CB5
```

The other twelve functions stayed at 0 mismatch in the mutated tree, which is
what a mutation control is for: it breaks the function that was touched and
nothing else.

## M7: the trig functions

The sample is sixteen golden files and 141,397 points since M7, and the same two
pairs were run on it. `sin`, `cos` and `sincos` are the new rows:

| host | device | result |
|---|---|---|
| MSVC 35229, `/O2`, x64 | nvcc 12.6.20, `sm_75` | 0 mismatch on 141,397 points |
| GCC 15.2.0, `-O3 -march=native -ffp-contract=off` | nvcc 12.4.131, `sm_75` | 0 mismatch on 141,397 points |

Seventeen outputs over sixteen functions make 2,403,749 bit comparisons per pair
(the two-output `sincos` counts twice), and the two committed measurements are
identical per record again — `max_ulp`, every bucket, every `worst_input`,
`exactly_rounded_pct` — so the two CPU compilers agree on the trig points as they
did on the thirteen. The audit gains three products in `trig.h`, none of them
adjacent to an addend:

| site | product | why it is not `ULPGRAD_FMA` |
|---|---|---|
| `trig.h:73` | `x * two_over_pi_hi` | the rounded product is what the next `fma` turns into an exact two-product: its own rounding is the quantity the compensation recovers, and pinning it would destroy the compensation |
| `trig.h:176` | `(float)word * power_of_two(scale + 24)` | exact: the second factor is a power of two, an exponent-field move, and there is no addend |
| `trig.h:177` | `(float)word * power_of_two(scale)` | same |

## M8: atan2, asin and acos

The sample is nineteen golden files and 173,051 points since M8, and the same two
pairs were run on it. `atan2` is the first two-argument row, so its kernel reads
two uploaded columns:

| host | device | result |
|---|---|---|
| MSVC 35229, `/O2`, x64 | nvcc 12.6.20, `sm_75` | 0 mismatch on 173,051 points |
| GCC 15.2.0, `-O3 -march=native -ffp-contract=off` | nvcc 12.4.131, `sm_75` | 0 mismatch on 173,051 points |

Twenty outputs over nineteen functions make 3,079,385 bit comparisons per pair
(the two-output `sincos` counts twice, and `atan2` runs on its two columns), and
the two committed measurements are identical per record again — `max_ulp`, every
bucket, every `worst_input`, `exactly_rounded_pct` — with `acos` at 1 ULP,
`asin` and `atan2` at 2. The audit gains no free product in `inverse_trig.h`:
every polynomial product is a pinned `ULPGRAD_FMA(a, b, 0)`, and the two
remaining multiplications are exact by construction — `(1-|x|)·0.5` after a
Sterbenz subtraction, and `a + a`, a doubling. The square root is the correctly
rounded one of the toolchain (`sqrtf` on the device, `std::sqrt` on the host).

## M9: hypot

The sample is twenty golden files and 193,441 points since M9, and the same two
pairs were run on it. `hypot` is the second two-argument row, so it runs on the
two uploaded columns exactly as `atan2` does:

| host | device | result |
|---|---|---|
| MSVC 35229, `/O2`, x64 | nvcc 12.6.20, `sm_75` | 0 mismatch on 193,441 points |
| GCC 15.2.0, `-O3 -march=native -ffp-contract=off` | nvcc 12.4.131, `sm_75` | 0 mismatch on 193,441 points |

The harness prints what it compared, so that line is the number and not a sum done by hand:
3,131,753 parity comparisons and 202,969 bound ones, zero mismatches on either question.

```text
total: 3131753 parity comparisons, 0 mismatch  |  202969 bound comparisons (201899 by ulp, 1070 bit for bit)
```

(The totals are from this tree on 2026-12-11, nvcc 12.6.20 with the MSVC 2022 host compiler on the
RTX 2060 SUPER. They count points, not results, so a different pair of compilers does not move them.)

Every output on every golden point of every arity-matching file: the 19 one-argument outputs run on
all 161,463 one-argument points — 161,463 each, `sincos` counting its two results twice — and `atan2`
and `hypot` run on the 31,978 two-argument points, the two two-argument files and nothing else,
because a two-argument slot cannot be evaluated on a one-argument point. The 3,454,679 an earlier
version of this paragraph carried put `atan2` and `hypot` on all 193,441 points: 322,926 comparisons
that never happened.

The two committed measurements are identical per record again — `max_ulp`, every bucket,
every `worst_input`, `exactly_rounded_pct` — with `hypot` at 2 ULP on both
compilers and the same worst input `0xE24D441E 0xE375BE91`. The audit gains one
free product in `hypot.h` and pins it: `ULPGRAD_FMA(ratio, ratio, 1.0f)` is the
single rounding of `1 + r²`, and leaving it as `ratio*ratio` plus an add would
have given the device an `fma` the host does not emit. The product `a·sqrt(...)`
is not a bare multiply either: it is `multiply_scaled`, which forms the
significands in `[1, 4)` and applies the power of two on the bit pattern, so there
is nothing for the compiler to contract and nothing for `-ftz=true` to flush.

## M10: the fp64 line

The sample is two golden files of its own and 54,202 points since M10 --
`data/reference64/exp.csv` with 33,525 and `data/reference64/log.csv` with 20,677,
schema 3, 70 decimal digits -- and the same two pairs were run on it, through their
own device check (`tests/device/fp64_smoke.cu`, a separate translation unit: two
binary64 functions are not worth compiling into the run every float32 function pays
for):

| host | device | result |
|---|---|---|
| MSVC 35229, `/O2`, x64 | nvcc 12.6.20, `sm_75` | 0 mismatch on 54,202 points |
| GCC 15.2.0, `-O3 -march=native -ffp-contract=off` | nvcc 12.4.131, `sm_75` | 0 mismatch on 54,202 points |

Both functions run on both files, so each pair is 108,404 bit comparisons. The two
CPU compilers were also compared **directly against each other**: every result
pattern of both files dumped from a `/O2` MSVC build and from a GCC build with the
consumer flags, then compared line by line -- 108,404 patterns, none different. (The
two runs write the same patterns with different line endings, an artefact of writing
text from two systems: the comparison is on the pattern, and normalising the line
endings is the whole of it.)
The two committed measurements are identical per record again -- `max_ulp`, every
bucket, every `worst_input`, `exactly_rounded_pct` -- with `exp` at 1 ULP at
`0xBFC3310729DA03DC` (-0.1499) and `log` at 1 ULP at `0x3FE5921C386CD4A8` (0.6740),
on both compilers. Device pairs taken on 2026-12-10, the host-against-host dump on
2026-12-11.

Why the pair holds at 64 bits: the chain is built only from operations that are
correctly rounded on both targets -- `fma` (one rounding, `__fma_rn` on the device,
`std::fma` on the host), division, `rint`, and single multiplies and additions
under IEEE with `-ffp-contract=off` on the host -- and no `float` intermediate is in
the way. Four `*` operators on `double` live in the two headers, and one of them is
exact:

| site | product | why it is not `ULPGRAD_FMA64` |
|---|---|---|
| `fp64/exp.h:27` | `x * inv_ln2` | it feeds `rint`, so there is no addend to contract it into; the product has to be the rounded one, because `k` is its nearest integer, and both compilers emit the same single multiply |
| `fp64/log.h:55` | `s * s` | an operand of every `fma` in the Horner chain, never an addend: it has to be materialised, and the polynomial is fitted in `z = s·s`, so the rounded product is the intended one |
| `fp64/log.h:71` | `two_s * z` | first operand of `ULPGRAD_FMA64(two_s * z, p, 0.0)`: the fusion is already explicit and the product is a value the compiler cannot fold into an add |
| `fp64/log.h:75` | `2.0 * (...)` | exact: a power of two, an exponent-field move, nothing for a compiler to round differently |

The divisions in `log.h` (`t / h` and the two in the correction) are correctly
rounded on both sides and a division does not contract. `-ftz=true` is not part of
this table: it is single-precision hardware, so the fp64 line is measured once, with
the flags above, and [`ftz.md`](ftz.md) stays a float32 document.

## M12: pow

The sample is twenty-one golden files and 206,658 points since M12, and the same two
pairs were run on it. `pow` is the third two-argument row, so it runs on the three
two-argument columns exactly as `atan2` and `hypot` do:

| host | device | result |
|---|---|---|
| MSVC 35229, `/O2`, x64 | nvcc 12.6.20, `sm_75` | 0 mismatch on 206,658 points |
| GCC 15.2.0, `-O3 -march=native -ffp-contract=off` | nvcc 12.4.131, `sm_75` | 0 mismatch on 206,658 points |

The harness prints 3,203,382 parity comparisons and 216,186 bound ones on this tree,
zero mismatches on either question; the committed measurements agree per record again
with `pow` at 1 ULP on both compilers and worst input `0x531715A6 0xC04E8FB0`. The audit
extends to `pow.h`: its log and exp cores are float32 double-float (hi + lo) pairs with no
binary64 arithmetic on device, every product that feeds an addition is a pinned `ULPGRAD_FMA`,
the log and exp polynomials use fixed fused chains (the exp tail in Estrin form), and the
special-case table reads only the bit patterns. The final rounding to float32 is
`scale_by_pow2` on the exponent field (including the subnormal grid), a product
below `2^-26` returns 1 before any scaling, and no float32 operation touches a
subnormal operand where the result depends on it, so the device FTZ sweep stays
at 0 mismatches.

## M13: sqrt, log10, atan and tan

The first tranche of M13 adds four one-argument functions — `sqrt`, `log10`, `atan` and `tan` — so
the sample is twenty-five golden files and 247,936 points, and the same two pairs were run on it:

| host | device | result |
|---|---|---|
| MSVC 35229, `/O2`, x64 | nvcc 12.6.20, `sm_75` | 0 mismatch on 247,936 points |
| GCC 15.2.0, `-O3 -march=native -ffp-contract=off` | nvcc 12.4.131, `sm_75` | 0 mismatch on 247,936 points |

The harness prints 4,798,628 parity comparisons and 257,464 bound ones on this tree, zero
mismatches on either question; the committed measurements agree per record again, with `sqrt` 0
ULP, `log10` 1 ULP at `0x3F5A5666`, `atan` 2 ULP at `0xBEDD9229` and `tan` 3 ULP at `0x4017CA70` on
both compilers. The audit gains no new free product shape: `log10` uses the same `s*s` and
`ULPGRAD_FMA(two_s * z, ...)` pattern as `log2`, `atan` and `sqrt` have no float product outside
`ULPGRAD_FMA`, and `tan` divides through `ratio_in_unit` with the sign carried on the bits. The
`-ftz=true` side of the same four functions is in [`ftz.md`](ftz.md).

## M13 L2: sinh, cosh, asinh, acosh and atanh

The second tranche of M13 adds five one-argument functions — `sinh`, `cosh`, `asinh`, `acosh` and
`atanh` — so the sample is thirty golden files and 292,818 points, and the same two pairs were run
on it:

| host | device | result |
|---|---|---|
| MSVC 35229, `/O2`, x64 | nvcc 12.6.20, `sm_75` | 0 mismatch on 292,818 points |
| GCC 15.2.0, `-O3 -march=native -ffp-contract=off` | nvcc 12.4.131, `sm_75` | 0 mismatch on 292,818 points |

The harness prints 7,069,029 parity comparisons and 302,346 bound ones on this tree, zero mismatches
on either question; the committed measurements agree per record again, with `sinh` 1 ULP, `cosh`
1 ULP, `asinh` 2 ULP, `acosh` 2 ULP and `atanh` 2 ULP on both compilers. The audit gains no new
contraction shape: `sinh`'s half factor has no addend, `cosh`'s final `0.5*sum + 1` is one
`ULPGRAD_FMA`, the products in `asinh`/`acosh` are pinned `ULPGRAD_FMA`s, and `atanh` forms its ratio
through `divide_scaled` with the sign on the bits. The `-ftz=true` side of the same five functions is
in [`ftz.md`](ftz.md).

## M13 L3: cbrt

The third tranche of M13 adds one function, `cbrt`, so the sample is thirty-one golden files and
304,028 points, and the same two pairs were run on it:

| host | device | result |
|---|---|---|
| MSVC 35229, `/O2`, x64 | nvcc 12.6.20, `sm_75` | 0 mismatch on 304,028 points |
| GCC 15.2.0, `-O3 -march=native -ffp-contract=off` | nvcc 12.4.131, `sm_75` | 0 mismatch on 304,028 points |

The harness prints 7,641,742 parity comparisons and 313,556 bound ones on this tree, zero mismatches
on either question; the committed measurements agree per record again, with `cbrt` 1 ULP on both
compilers, worst `0xC0E65E66` (-7.19902325) and 93.69 % exactly rounded. The audit gains one pinned
product pair in `roots.h`: `q^2` is `ULPGRAD_FMA(q, q, 0)` and the Newton residual is
`ULPGRAD_FMA(-q2, q, y)`, the correction is a single division by `3*q^2`, and the polynomial chain is
all `ULPGRAD_FMA` with the exponent-mod-3 reduction and the final scaling on the bits. The
`-ftz=true` side of the same function is in [`ftz.md`](ftz.md).

## M13 L4: fmod and remainder

The fourth tranche of M13 adds two functions, `fmod` and `remainder`, so the sample is thirty-three
golden files and 334,916 points, and the same two pairs were run on it:

| host | device | result |
|---|---|---|
| MSVC 35229, `/O2`, x64 | nvcc 12.6.20, `sm_75` | 0 mismatch on 334,916 points |
| GCC 15.2.0, `-O3 -march=native -ffp-contract=off` | nvcc 12.4.131, `sm_75` | 0 mismatch on 334,916 points |

The harness prints 7,886,572 parity comparisons and 344,444 bound ones on this tree, zero mismatches
on either question; the committed measurements agree per record again, with `fmod` and `remainder`
0 ULP on both compilers, 100 % exactly rounded, 15,369 measured points each and no worst input
because every measured point is exact. `include/ulpgrad/remainder.h` forms both results from exact
integer long division on the significand and exponent fields and assembles the result bits directly:
it has no fp32 arithmetic at all, no free product and no contraction shape, and the device FTZ check
confirms the pair sweeps move no bit. The `-ftz=true` side is in [`ftz.md`](ftz.md).

## M13 L5: fma

The fifth tranche of M13 adds one function, `fma`, so the sample is thirty-four golden files and
347,384 points, and the same two pairs were run on it:

| host | device | result |
|---|---|---|
| MSVC 35229, `/O2`, x64 | nvcc 12.6.20, `sm_75` | 0 mismatch on 347,384 points |
| GCC 15.2.0, `-O3 -march=native -ffp-contract=off` | nvcc 12.4.131, `sm_75` | 0 mismatch on 347,384 points |

The harness prints 7,899,040 parity comparisons and 356,912 bound ones on this tree, zero mismatches
on either question; the committed measurements agree per record again, with `fma` 0 ULP on both
compilers, 100 % exactly rounded, 12,468 golden points (11,619 measured) and no worst input because
every measured point is exact. `include/ulpgrad/fma.h` has no free product on its exact integer
fallback and guards its `ULPGRAD_FMA` fast path on normal operands, a normal product exponent range
and a finite normal result; the forced fallback covers subnormal operands/results, zero, infinity and
cancellation. The `-ftz=true` side and reduced ternary grid are in [`ftz.md`](ftz.md).

## M14 L1: abs, copysign, isnan, isinf, isfinite

The first tranche of M14 adds five bit-level functions, so the sample is thirty-nine golden files
and 390,296 points, and the same two pairs were run on it:

| host | device | result |
|---|---|---|
| MSVC 35229, `/O2`, x64 | nvcc 12.6.20, `sm_75` | 0 mismatch on 390,296 points |
| GCC 15.2.0, `-O3 -march=native -ffp-contract=off` | nvcc 12.4.131, `sm_75` | 0 mismatch on 390,296 points |

The harness prints 10,190,895 parity comparisons and 374,186 bound comparisons (367,088 by ULP,
7,098 bit for bit) plus 25,638 exact comparisons on this tree, zero mismatches on either question;
the committed measurements agree per record again, with `abs` and `copysign` 0 ULP on both
compilers (100 % exactly rounded) and the three predicates 0 mismatches; measured points are 8,539
(`abs`), 8,075 (`copysign`) and 8,546 each for the predicates. `include/ulpgrad/sign.h` and
`include/ulpgrad/predicates.h` do no fp32 arithmetic and have no free product: `abs` clears the
sign bit, `copysign` joins the magnitude bits of the first argument to the sign bit of the second,
and the predicates test the exponent and fraction fields. The `-ftz=true` side is in
[`ftz.md`](ftz.md).

## M14 L2: ceil, floor, trunc, round, lround, llround

The second tranche of M14 adds six exact rounding functions, so the sample is forty-five golden
files and 441,437 points, and the same two pairs were run on it:

| host | device | result |
|---|---|---|
| MSVC 35229, `/O2`, x64 | nvcc 12.6.20, `sm_75` | 0 mismatch on 441,437 points |
| GCC 15.2.0, `-O3 -march=native -ffp-contract=off` | nvcc 12.4.131, `sm_75` | 0 mismatch on 441,437 points |

The harness prints 13,943,496 parity comparisons and 408,502 bound comparisons (401,392 by ULP,
7,110 bit for bit) plus 42,463 exact comparisons on this tree, zero mismatches on either question;
the committed measurements agree per record again, with `ceil`, `floor`, `trunc` and `round` 0 ULP
on both compilers (100 % exactly rounded, 8,576 measured points each) and `lround` (8,246 points)
and `llround` (8,579 points) 0 mismatches. `include/ulpgrad/rounding.h` rounds the four binary32
functions with non-FTZ inline PTX `cvt` on the device and integer bit operations on the host, and
uses integer shifts for the two int64 ones; `round`, `lround`
and `llround` round halfway away from zero, signed zeros are kept, and out-of-range / `+-inf` /
NaN returns the minimum of the return type (`LONG_MIN` on a 32-bit `long`, `LLONG_MIN`).
The `-ftz=true` side is in [`ftz.md`](ftz.md).

## M14 L3: min, max

The third tranche of M14 adds two bit-level selection functions, so the sample is forty-seven golden
files and 465,163 points, and the same two pairs were run on it:

| host | device | result |
|---|---|---|
| MSVC 35229, `/O2`, x64 | nvcc 12.6.20, `sm_75` | 0 mismatch on 465,163 points |
| GCC 15.2.0, `-O3 -march=native -ffp-contract=off` | nvcc 12.4.131, `sm_75` | 0 mismatch on 465,163 points |

The harness prints 14,302,926 parity comparisons and 432,228 bound comparisons (424,468 by ULP,
7,760 bit for bit) plus 42,463 exact comparisons on this tree, zero mismatches on either question;
the committed measurements agree per record again, with `min` and `max` 0 ULP on both compilers
(100 % exactly rounded, 11,538 measured points each, 325 NaN inputs each checked bit for bit).
`include/ulpgrad/minmax.h` does no fp32 arithmetic and has no free product: both compare and
select on the bit patterns (one NaN yields the other operand, both NaN the first argument's bits,
signed zeros pick `-0` for `min` and `+0` for `max`). The `-ftz=true` side is in [`ftz.md`](ftz.md).

## What this does not prove

- **The sample, not the domain.** 465,163 points are a sample of `float32`, not
  a proof over it. A point no golden file contains can still differ, and no
  argument here rules it out; the same sentence applies to the bound itself. The
  fp64 row is 54,202 points of its own files: it says nothing about the float32
  sample, and the float32 rows say nothing about binary64.
- **One CPU.** `-march=native` on an i7-8700K means FMA3 present and AVX-512
  absent. Another microarchitecture is another build, and its effects are
  measurable but not guaranteed from here.
- **One device architecture.** `sm_75`, CUDA 12.4.131, driver 610.88. A different
  `cicc` emits different instructions for the same source; a new CUDA version is
  a re-measurement, not a re-read.
- **`-ftz=false` on the device.** This is nvcc's default and the one these
  numbers were taken with. Under `-ftz=true` the device flushes subnormals, so
  this table does not apply to it: that is the separate measurement in
  [`ftz.md`](ftz.md), where the same functions agree bit for bit under both
  flags on this sample and on every subnormal argument (forty-seven functions
  since M14 L3).
- **Add a compiler, re-derive.** The declared bound is the maximum over the
  compilers in `data/error-bounds*.json`. A toolchain that is not one of them is
  not promised the number in `tables.h`, and the way to change that is to commit
  its measurement and regenerate.
