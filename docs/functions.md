# Function notes

Each bound in [the error table](error-tables.md) is spent somewhere: a reduction, a quotient, a way of
carrying a pair. This file says where, and which input decides the number. It is not a second table —
`include/ulpgrad/tables.h` and `error-tables.md` are generated from one measurement and remain the
only copy of every bound.

## `rsqrt`

`rsqrt` is the one function whose bound is not a sample: the reduction maps every input to a mantissa
in `[1, 4)` and the final scaling is an exact exponent-field move, so the error was enumerated over
all `2^24` mantissas — 16,777,216 points, max 1 ULP, 87.01 % exactly rounded. The row for `rsqrt` in
[the error table](error-tables.md#rsqrt) is the same claim measured through the committed reference,
specials included.

## `log`, `log10`, `log2`, `log1p`

`log`, `log10`, `log2` and `log1p` are 1 ULP, and one of the three sources that used to cost the logs a second
ULP is gone. The series argument `s = (m-1)/(m+1)` has an exact numerator and a **rounded**
denominator; its residual is the two-sum leftover of that very addition, so `log(m)` pays back
`-t*d_lo/(2m)` into the series correction with a degree-2 reciprocal — four operations, no second
division. What is left is the division's own half ULP, which a compensated quotient would recover, and
the rounding at the result's scale. Measured: at most 1 ULP in every bucket, and `log` went from
93.44 % to 94.47 % exactly rounded, `log2` from 92.50 % to 93.84 %.

`log10` uses the same reduction and atanh form, with its own degree-4 fit of the series scaled by
`log10(e)` and a separately fitted `log10(2)` split for the exponent term: the high word keeps 12
significand bits so `e·log10_2_hi` is exact for every `|e| <= 149`, and the low word is folded into
the series correction before the final `ULPGRAD_FMA`. The leading `2s·log10(e)` product keeps its
residual through the `log10(e)` hi+lo pair. Measured: 1 ULP in the buckets that carry the error,
94.33 % exactly rounded, worst input `0x3F5A5666` (`0.85288`). The golden sample is the same as the
other two logarithms; subnormal inputs are renormalised by `reduce_for_log` on the bits.

## `expm1`

`expm1` is 1 ULP because it never forms `e^x` and subtracts one: the result is
`(2^k - 1) + 2^k·r·Q(r)`, a single fma over the reduction's own tail, so the near-zero arguments
stay exact instead of cancelling. Measured: 1 ULP in every bucket, 92.21 % exactly rounded.

## `tanh`

`tanh` declares 2 ULP, for a different reason, and its worst input in the table names it:
`x = -0.5073`, just above the 0.5 split. Above the threshold `tanh` is built on this library's
`exp2`, and `tanh` keeps `(1-t^2)/2` of the exponential's 1 ULP — 0.39 at that point — on top of
its own division rounding. The polynomial branch measures 1 ULP on its own. A 1 ULP `tanh` needs a
compensated exponential, not a better polynomial.

## `sigmoid`, `silu`

`sigmoid` and `silu` declare 2 ULP. `sigmoid` spends its budget in the one division of
`1/(1 + e^-x)`; folding it into `tanh` as `0.5*(1 + tanh(x/2))` would add a cancellation instead
of removing one. `silu` is `x * sigmoid(x)`; its deep negative tail applies `|x|` before the
power of two, so the subnormal result is rounded once. That is the difference between the
declared 2 ULP and the roughly 50 ULP a naive `x * exp(x)` measures.

## `gelu_tanh`

`gelu_tanh` declares 4 ULP, and the bucket table says where it is spent. The approximation is
`x*sigma(t)` with `t = 2*sqrt(2/pi)*(x + 0.044715*x^3)`, and in the negative tail
`dg/g = (1-sigma)*dt = dt`: the **absolute** error of `t` becomes the relative error of the result.
One float32 `t` therefore costs `|t|*2^-24` per rounding — hundreds of ULP at `t ~ -88`, measured
over every float32 of `[-16, -0.5)` — which is why the header carries `t` as `t_hi + t_lo` and
folds `t_lo` into the exponential's factor with one fma. That removes the argument error: the
folded tail, every float32 from the cut down, measures 2 ULP. What is left is the exponential.
Above the cut `x/(1+e^-t)` transmits the 1 ULP of `exp_times` with weight `1-sigma = 1`, so that
side reaches 3 ULP, and 4 in the three patterns just above the cut. Those patterns are in the
golden sample.
Getting below that needs a compensated exponential, exactly as a 1 ULP `tanh` does. Every free
product is an `ULPGRAD_FMA` with a zero addend: without that, nvcc contracts one of them into a
residual sum and the compensation dies on the device while the host keeps it.

## `erf`, `erfc`

`erf` and `erfc` are 2 and 3 ULP, and the distance between those two numbers is the design. They are
two sets of fits, not one function and its complement: at `x = 2`, `erfc` computed as `1 - erf`
cancels eight bits, so a 1 ULP `erf` lands as roughly a hundred ULP of a value of 0.0047. `erfc`
therefore has its own polynomial per range — `[0, 1/2)` and `[1/2, 1)` directly in `x`, `[1, 2)` and
`[2, 4)` as `e^{-x^2}·F(x)`, and `[4, 10.05)` as `x·e^{x^2}·erfc(x)` fitted in `1/x^2` and divided by
`x`. `erf` is `x·P(x^2)` below 1 and `1 - erfc(x)` above it, where that complement *is* safe: there
the absolute error of `erfc` is at most its own value, 0.157, against a result of at least 0.843, so
it costs a fraction of a ULP instead of hundreds.

The tail is the second trap, and it is the one `gelu_tanh` taught. `d(e^{-x^2})/e = -d(x^2)`, so one
float32 `x^2` at `x = 10` — ULP 7.6e-6 — is 64 ULP of the result, in the range where that result is
subnormal. `x^2` is carried as hi+lo and the low part is folded into the factor the exponential
carries, exactly as `gelu.h` folds `t_lo`, so the subnormal grid is rounded once and the factor is
rounded in before the power of two. Two more things came out of the measurement rather than out of
the plan: the polynomial variables are centred (`x - 3` on `[2, 4)`, an exact subtraction), because a
degree-12 monomial fit in `x` over that range has coefficients of order 1e5 and rendering them to
float32 alone measured hundreds of ULP; and the tail's constant is pinned to `float32(1/sqrt(pi))`
with the fit carried by the residual, because a free constant pays its own rendering error — 0.8 ULP
— on every point of the range. With both, the worst bucket of `erfc` is 3 ULP, and it is the tail.

## `sin`, `cos`, `sincos`, `tan`

`sin`, `cos` and `sincos` are 1 ULP and `tan` is 3 ULP; the polynomial is not what buys the bound.
The reduction is.
`x - q·(pi/2)` is the hard part of a sine: for a float32 argument the fractional part can be as small
as `2^-25`, and an operation that rounds an intermediate of size `q·2^-24` is invisible against a
result of 0.5 and enormous against a result of `2^-25` — both are real inputs. The first design, a
three-term Cody-Waite in the usual `x - q·p0 - q·p1 - q·p2` form, measured thousands of ULP at
`x = 105032.867` in the scratch model of the session that designed it, and the shape of the failure
is the lesson, not the figure. The header therefore carries the reduction as a pair: every product
with `q` is an exact two-product, every subtraction keeps its residual, and the last two lines fold
those residuals back in. The quotient itself is rounded from two words of `2/pi`, because one float32
product at `|q| = 2^23` is off by a whole unit, and a wrong `q` leaves `r` near `3·pi/4`, where no
polynomial fitted on `pi/4` is accurate.

Above `|x| = 2^24` the quotient no longer fits in a float32 significand and the bits of `2/pi` do the
multiplication: the Payne-Hanek stage multiplies the 24-bit significand by 224 bits of `2/pi`, so
`x·2/pi` is known to `2^-96` over the whole range, and the fraction below the point is taken to 64
bits and normalised — that is what keeps a small `r` small. The boundary is a measured choice, not a
declared one: the golden sample walks the float32 nearest `n·(pi/2)` in every binade, both sides of
`2^24` and of the small-argument guard at `2^-13`, and the device check runs the same points.

The golden reference is the one place where 40 digits are not enough. The reduction of the reference
has to know `1/pi` to the argument's exponent plus the 24 bits of the result, and the float32
argument reaches `2^128`: `sin`, `cos` and `sincos` are written at 70 digits (about 232 bits) and
every large point was recomputed at 140 digits before committing them — the float32 words agree.

The polynomials are a pair fitted on `|r| <= 0.883`, a hair past `pi/4` because a quotient at a
half-integer may round to either neighbour: `sin(r) = r + r·z·S(z)` and `cos(r) = 1 + z·C(z)` in
`z = r^2`, so the fit models the 10 % (sine) and 30 % (cosine) of the result the correction carries,
and its roundings are damped by that much. `sincos` is the first two-output entry of the measurement
and of the golden format: one reduction, both polynomials, and its two outputs are bit-identical to
`sin` and `cos` on every golden point, which the suite checks. FTZ changes no bit: below `2^-13` the
guard returns the argument itself and `1` without an fp32 operation, and the `r` pair is never
subnormal where the polynomials see it.

`tan` reuses the same reduction and polynomial values, then forms `sin/cos` on the magnitudes with
`ratio_in_unit`: both operands are hoisted to the normal range on the bits and divided with
`divide_scaled` (or with `quotient_normal`, the same round-to-nearest division sequence without
FCHK, when both operands sit in a moderate normal band), so neither a subnormal operand nor a
subnormal intermediate can be flushed; the sign is the XOR of the two sign bits and the quadrant
swap bit, and `|x| < 2^-13` returns the argument itself (the polynomial would round to it). The golden
sample is the trig sample plus odd multiples of `pi/2` for small odd `k` with their neighbours, and
the worst bucket is `[2, 4)` at 3 ULP (`0x4017CA70`, `2.37173`), near a pole; 70.88 % exactly rounded
overall. The poles are finite for every float32 argument, and the two infinities return the canonical
quiet NaN.

## `atan`, `atan2`, `asin`, `acos`

`atan`, `atan2`, `asin` and `acos` are 2, 2, 2 and 1 ULP, and `atan2` is the first row whose argument is a pair.
`atan2(y, x)` is the angle of the point `(x, y)`: the ratio `min(|y|,|x|) / max(|y|,|x|)` is formed
once, through the same FTZ hoist as the rest of the library (`ratio_in_unit`), and `atan` of it is
`t·P(t²)` only below `tan(pi/8)`; above it the identity `atan(t) = pi/4 + atan((t-1)/(t+1))` folds
the argument back under the split, which is what keeps the polynomial short and its coefficient
renderings off the last point. The quadrant is decided before any arithmetic, on the bit patterns:
`-ftz=true` flushes the operand of a float compare, so `|y| <= |x|` on two subnormal magnitudes would
compare `0 <= 0`. The signed zeros are values, not limits — `atan2(-0, -0)` is `-pi`, `atan2(-0, +0)`
is `-0` — and they are a table in `tests/test_inverse_trig.cpp`, not a comment. `pi`, `pi/2` and
`pi/4` are carried as `hi + lo` pairs: an angle near an axis is the constant minus a small
correction, and one float32 of `pi` puts its own half ULP into every such result.

`atan` is the same `atan_unit` on `[0, 1]` for `|x| <= 1`; above one the identity `atan(x) =
pi/2 - atan(1/x)` forms the reciprocal on the normal-quotient fast path (`quotient_normal`; the
reciprocal lies in `[2^-26, 1)` so every operand and intermediate is normal), and the saturation guard
returns `pi/2_hi` from the generated bit pattern where the correctly rounded answer is `pi/2` (the
guard is on the magnitude bits). It is odd, `|x| < 2^-13` returns the argument itself so subnormals
are untouched, `±inf -> ±pi/2`, and a NaN keeps its payload. The worst point is `0xBEDD9229`
(`-0.43276`) at 2 ULP in the polynomial branch; 93.69 % exactly rounded overall.

`asin` and `acos` split at `0.5`: below it the polynomial runs on `|x| <= 0.5`, above it
`s = sqrt((1-|x|)/2)` brings the argument back into that interval and the answer is `pi/2 - 2·asin(s)`
for `asin`, `2·asin(s)` or `pi - 2·asin(s)` for `acos`. This is the form that keeps the *relative*
error bounded where the derivative is unbounded: the subtraction `1-|x|` is exact by Sterbenz, the
square root is correctly rounded, and the factor of two is exact; `acos` never uses `pi/2 - asin`
near 1, where that subtraction would cancel. The golden sample walks `1 - 2^-k` for every `k`, and
the values just outside `[-1, 1]`, where the contract is the canonical quiet NaN.

## `hypot`

`hypot` is 2 ULP and it is the second row whose argument is a pair. `x²+y²` is never formed: the
larger magnitude comes out as a factor and the answer is `a·sqrt(1+(b/a)^2)`, so the intermediate is
bounded by `[1, 2)` and by `sqrt(2)` no matter where the arguments sit. Both steps that could flush
or overflow go through the bits: the ratio `b/a` through `ratio_in_unit` (it can be subnormal when the
arguments are far apart), the product through `multiply_scaled` (the result can be subnormal when both
arguments are), and the ordering `|x| >= |y|` and the `2^-24` guard on the ratio are comparisons on
the patterns, because `-ftz=true` flushes a subnormal operand of a float compare. Below a ratio of
`2^-24` the guard returns the larger magnitude: `(b/a)^2` is then under half an ulp of 1 and the
square root cannot move the answer. The special cases are the standard's, and the order matters:
an infinite argument makes the result `+inf` **before** a NaN is looked at (IEEE 754-2019 9.2), which
is the one place in the library where a payload does not win — `hypot(inf, NaN)` is `inf`.

## `sqrt`

`sqrt` is 0 ULP: it is correctly rounded on the whole sample, 100 % exactly rounded, subnormals
included. A positive normal argument goes straight to the correctly rounded hardware root
(`square_root`: `std::sqrt` on the host, `sqrtf` on the device); a positive subnormal is
renormalised with integer shifts so the argument becomes `m * 2^(2k)` with `m` in `[1, 4)` and
normal, the hardware root sees only that normal mantissa, and `scale_by_pow2` applies the even
power of two on the exponent field. The result is always normal (`sqrt(FLT_MAX) ~ 1.84e19`,
`sqrt(2^-149) ~ 3.74e-23`), so the scaling is exact. `sqrt(±0) = ±0`, `sqrt(+inf) = +inf`, a
negative finite argument or `-inf` is the canonical quiet NaN, and a NaN keeps its payload. No fp32
operation takes or produces a subnormal.

## `sinh`, `cosh`

`sinh` and `cosh` are both 1 ULP on the sample: 85.49 % exactly rounded for `sinh`, 88.90 % for
`cosh`. Below 10 they are built on `expm1` — `sinh(a) = (expm1(a) - expm1(-a))/2`, whose linear
terms cancel analytically and whose roundings stay below the result's scale, and
`cosh(a) = 1 + (expm1(a) + expm1(-a))/2`, the final add one `ULPGRAD_FMA` so nvcc cannot contract it.
The pair shares its reduction in `expm1_pair` (one `rint`, the two Cody-Waite FMAs and the
power-of-two scaling on the exponent bits, two polynomial chains). From 10 to the overflow edge the
tail is `exp_times_half(a, sign)` for `sinh` (the sign is OR-ed onto the result bits, never a final
negation) and `exp_times_half(a, 0)` for `cosh`: the same polynomial as `exp_times`, with the exact
`0.5·y` product folded into the exponent move; the neglected `e^{-2a}` term is below 2^-25 relative
from 10 up, so the missing partner is invisible in the rounded result. `sinh` returns
the argument itself below `2^-13` (both zeros and every subnormal included), preserves its sign, and
both functions return `±inf`/`+inf` from 90 up before any exponential sees an infinite operand; the
measured overflow edge near `89.4` stays within the bound on either side. `cosh` is even, maps either
zero to `1`, returns `1` below `2^-13`, and never produces a subnormal result. `sinh(±inf) = ±inf`,
`cosh(±inf) = +inf`, and a NaN keeps its payload. The worst points are `0xC07A952D` (`-3.91535`)
for `sinh` and `0xC05468C0` (`-3.31889`) for `cosh`.

## `asinh`, `acosh`, `atanh`

`asinh`, `acosh` and `atanh` are 2 ULP on the sample: 84.39 %, 80.34 % and 87.19 % exactly rounded.
All three keep `log1p` in front of the cancellation-prone region and use the full-width `ln2` from
the 12-bit high word plus its residual in the large tail.

`asinh` is odd: below `2^-12` the answer rounds to the argument itself, returned with its sign and
verbatim for subnormals and both zeros; in the middle it evaluates
`log1p(a + a^2/(1 + sqrt(1 + a^2)))` with the products pinned by `ULPGRAD_FMA`; from `2^32` up it
uses `log(a) + ln2`, where the `a^2` approximation would start to spend the logarithm's own ULP.
`asinh(±inf) = ±inf` and a NaN keeps its payload; the worst point is `0xBE749F92` (`-0.23889`).

`acosh` lives on `x >= 1`. A NaN keeps its payload before the domain is read; every negative
argument, `-0` and `x < 1` is the canonical quiet NaN, `x = 1` is `+0`, and `+inf` stays `+inf`. Near
one it forms `t = x - 1` (exact by Sterbenz on `[1, 2]`), roots `t·(x+1)` with one pinned product
and returns `log1p(t + root)`, which cancels to the exact `sqrt(2(x-1)) - ...` series inside
`log1p` instead of subtracting two nearly equal numbers; from `2^32` up it uses `log(x) + ln2`. Its
`[0, 1)` bucket is empty by domain, and the worst point is `0x3F803E60` (`1.00190353`) just above
one.

`atanh` is odd on `|x| < 1`: the argument is returned itself below `2^-13` (zeros, subnormals and
tiny values included), and otherwise the ratio `2a/(1-a)` goes through the normal-quotient fast path
— `1 - a` is exact by Sterbenz for `a >= 0.5`, and the quotient is formed where no operand or result
is subnormal — before `0.5·log1p(ratio)`. `±1` returns `±inf`, every `|x| > 1` and `±inf` is the
canonical quiet NaN, and a NaN keeps its payload. Only `[0, 1)` carries measured points (plus the
exact `±1` pair in `[1, 2)`); the higher magnitude buckets are empty by domain, and the worst point
is `0xBEE64919` (`-0.449776`).

## `cbrt`

`cbrt` is 1 ULP on the sample, 93.69 % exactly rounded, and its exponent reduction is on the bits:
`x = m * 2^(3k + r)` with `r` in `{0, 1, 2}`, so `y = m * 2^r` is a normal float in `[1, 8)` and the
final `2^k` is an exact exponent-field move. A subnormal argument is renormalised with integer
shifts first (never a float scale); every result is normal (`cbrt(2^-149) ~ 2^-49.7`,
`cbrt(FLT_MAX) ~ 7.0e12`), so there is no subnormal step anywhere in the pipeline. The estimate is a
degree-10 Remez fit of `cbrt(y)` in the centred variable `t = y - 4.5`
(`detail::cbrt_coeffs` in `ulpgrad/detail/coefficients.h`, generated by
`experiments/m4_transcendental/generate_coefficients.py`; the centring keeps the coefficients
order 1). One Newton step then runs in residual form: `q2 = fma(q, q, 0)`,
`residual = fma(-q2, q, y)`, `root = q + residual/(3*q2)`, with both products pinned by
`ULPGRAD_FMA` so the device and the host round them the same way.
`cbrt(±0) = ±0`, `cbrt(±inf) = ±inf`, a NaN keeps its payload and the sign is applied on the bits.
The worst point is `0xC0E65E66` (`-7.19902325`), in `[4, 8)`.

## `fmod`, `remainder`

`fmod` and `remainder` are 0 ULP: both are exact, 100 % exactly rounded on the sample. For normal
operands, a normal quotient (one exponent apart at most when `|x| < |y|`, below `2^24` when
`|x| >= |y|`) and a normal remainder (guards on the exponent fields), the
remainder is formed in float32: `q = trunc(x/y)` (or `round_to_nearest_even(x/y)` for `remainder`),
`r = ULPGRAD_FMA(-q, y, x)`, then one exact correction step (`r + y` when `r < 0` for `fmod`; compare
`2|r|` with `|y|`, ties to the even quotient, for `remainder`). The FMA and corrections are exact on
that grid, so the fast path returns the same bit pattern as the exact algorithm; everything else
takes the exact fallback below. The fallback reads the sign, exponent and significand from the bit
patterns, renormalises the significand to 24 bits in `[2^23, 2^24)` (subnormals included, with
integer shifts), and forms the remainder by integer long division on
`(significand_x << (e_x - e_y)) / significand_y`, with the quotient parity tracked for the tie. The
result is assembled back into a float32 pattern on the bits, so no operand, intermediate or result
ever reaches an FTZ-flushed fp32 instruction; the quotient is `floor` for `fmod` (nonnegative remainder
magnitude) and the nearest integer with ties to even for `remainder` (compare `2*remainder` with the
divisor; when equal, the floor quotient's parity picks the side), so `|fmod| < |y|` and
`|remainder| <= |y|/2`. `fmod` keeps the sign of `x`; `remainder` keeps it on a zero result, while a
nonzero remainder has the sign of `x - n*y`. The shared special table
runs first on the bits: a NaN keeps its payload, first argument first; `y = ±0` or `x = ±inf` returns
the canonical quiet NaN; `y = ±inf` returns `x`; `x = ±0` returns `±0`. The two-argument golden files
have 15,444 points each: 15,369 measured, 51 NaN inputs and 24 domain-NaN outputs bit for bit, all
eight buckets populated and every point exact.

## `fma`

`fma` is 0 ULP on the sample, 100 % exactly rounded, and computes `x*y + z` with a single rounding on
the full float32 range. Its special table runs on the bit patterns before arithmetic: `0 * inf` is the
canonical quiet NaN `0x7FC00000` even when `z` is a NaN; otherwise a NaN argument keeps its payload,
first argument first in `x, y, z` order; product infinity plus opposite-sign infinity is the canonical
quiet NaN; infinity plus finite keeps the infinite sign; both zero terms follow the signed-zero
addition rule (`-0` only when product and addend are both `-0`, exact cancellation of non-zero terms
is `+0`). The fast path calls `ULPGRAD_FMA` only when `x`, `y` and `z` are normal, the product
exponent range places the exact product in the normal range, and the fast result is itself finite
normal. Every other case — subnormal operands, product or result subnormal or zero, overflow and
cancellation — goes to the exact integer path: 24x24-bit significands form a 48-bit product, the
product and `z` are aligned in a 512-bit magnitude on a common binary exponent, signs are compared
and subtracted or added exactly, and the exact sum is rounded once to float32 including the subnormal
grid and overflow. No double rounding through binary64 occurs; the fast path is rejected if its
result is zero, subnormal, infinity or NaN. The golden file has 12,468 points (11,619 measured, 737
NaN inputs, 112 domain-NaN outputs bit for bit, all eight buckets): 3,500 uniform, 2,500 wide, 1,200
cancellation pairs whose `z` is the negated rounded product, 960 band points, 808 borders including
exact ties, 2,500 subnormal placements and 1,000 special triples; every point is exact.

## `pow`

`pow` is 1 ULP and evaluates `ln|x|` and `exp(y·ln|x|)` in float32 hi + lo (double-float) pairs, with
no binary64 arithmetic on device. The reason is the error budget of `exp(y·ln|x|)`: for a
representable result `|y·ln|x||` is at most about 104, but the logarithm's own rounding is multiplied
by `y`, which can be `1e38` when `x` sits within one float32 ULP of 1 (`ln x` then is about
`2^-24`). The pair keeps about 45 bits: `ln|x|` reduces `x` to `m` in `[sqrt(1/2), sqrt(2))` on the
bits, forms `s = t/(2+t)` with one float32 reciprocal and a fused residual, evaluates
`2s + 2s·z·Q(z)` with `z = s²` and `Q(z) = 1/3 + z/5 + z²(1/7 + z/9 + z²/11 + z³/13)`, and adds the
exact `e·ln2` pair (skipped when `e = 0`); `exp` subtracts a `k·ln2` pair, evaluates
`1 + r + r²/2 + r³·T(r)` with `T` a degree-7 Estrin chain, forms `y_scaled = fl(y_hi + y_lo)` with
one float32 addition, and applies the power of two through `scale_by_pow2` on the bit pattern
(exact for normal results, one rounding on the subnormal grid; the possible double rounding there
stays inside the 1 ULP bound). The constants live in `detail/pow32_coefficients.h`, generated by
`experiments/m12_pow/generate_coefficients_pow32.py`; the pairs stay unnormalized (`|lo|` up to a few
extra ULP of `hi`), and every product that feeds an addition is a pinned `ULPGRAD_FMA`. IEEE
754-2019 9.2.1's special table runs before any arithmetic, on the bit patterns: `pow(x, ±0) = 1` even
for NaN `x`, `pow(1, y) = 1` even for NaN `y`, `pow(-1, ±inf) = 1`, a negative finite base with a
non-integer `y` is the canonical quiet NaN, and odd/even integer parity is read from the bits so
`-0`, `-inf` and huge integers all keep their signs. The sample is 1 ULP overall and 99.70 % exactly
rounded; the worst point is `0x531715A6 0xC04E8FB0` (a subnormal result), the buckets `[0, 1)`,
`[1, 2)`, `[2, 4)`, `[4, 8)`, `[16, 32)`, `[32, 64)` and `[64, inf)` measure 1 ULP each while
`[8, 16)` measures 0, and the `[16, 32)` worst point `0x3C6367C9 0x419929CF` sits 0.0005 ULP from a
rounding boundary; the `[0, 1)` bucket includes the `sqrt(1 - 2^-24)` near-tie at 1 ULP.

## `abs`, `copysign`, `isnan`, `isinf`, `isfinite`

Five bit-level functions, no fp32 arithmetic and no rounding: `abs` clears the sign bit of `x` and
keeps its payload and subnormals, `copysign` takes the magnitude bits of the first argument and the
sign bit of the second, and `isnan`, `isinf`, `isfinite` classify on the exponent and fraction
fields (IEEE 754: exponent all ones with non-zero fraction for `isnan`, exponent all ones with zero
fraction for `isinf`, exponent not all ones for `isfinite`). All five declare 0 ULP (`abs`,
`copysign`) or 0 mismatches (predicates) on their golden files — 8,546 points each, 8,728 for
`copysign`, NaN inputs checked bit for bit — and agree with the reference on both compilers and on
the device under `-ftz=false` and `-ftz=true`. The predicates return `bool` (written as a raw 0/1
column), so the check is exact equality, not a ULP distance.

## `ceil`, `floor`, `trunc`, `round`, `lround`, `llround`

Six rounding functions in `include/ulpgrad/rounding.h`, all exact on their samples. `ceil`,
`floor` and `trunc` round toward positive infinity, negative infinity and zero; `round` rounds
halfway away from zero; all four return a binary32 integral value, keep the sign of a zero result,
return an input NaN with its payload and leave infinities unchanged. On the device the four use the
non-FTZ inline PTX `cvt.rpi`/`cvt.rmi`/`cvt.rzi.f32.f32` with a bit select for the NaN payload, and
`round` selects halfway away from zero on the exact `x - trunc(x)`; the host and non-CUDA path is
integer manipulation of the exponent and significand fields. The result does not depend on
`fesetround` on the host, and no fp32 operation takes or produces a subnormal where the result
depends on it under `-ftz=true`. `lround` and `llround`
round halfway away from zero to `long` and `long long` from exact `Fraction` arithmetic; an
in-range result is exact, and out-of-range, `+-inf` or NaN returns the minimum of the return type
(`LONG_MIN` or `LLONG_MIN`). `lround`'s golden file stays in the common `[-2^31, 2^31)` range
because `long` is 32 bits on Windows and 64 bits on Linux; its out-of-range behaviour is covered
by per-platform tests, while `llround`'s file includes out-of-range and NaN patterns mapping to
`LLONG_MIN`. The samples have 8,579 points each (`lround` 8,246), all eight buckets populated,
with 0 ULP for the four binary32 functions and 0 mismatches for the two int64 ones, on both
compilers and on the device under both `-ftz` flags.

## `min`, `max`

Two bit-level selection functions in `include/ulpgrad/minmax.h`, both 0 ULP on their samples
(100 % exactly rounded). The contract is `std::fmin`/`std::fmax`: with one NaN argument the
other operand comes back, with two NaNs the first argument's bits come back, and `min(±0)` is
`-0` while `max(±0)` is `+0` independently of argument order. Every other pair is ordered on
the bits through the unsigned `minmax_order_key`, so subnormals and infinities compare
exactly as on the real line. The work is integer manipulation on the two patterns — no fp32
operation takes or produces a subnormal and `-ftz=true` has nothing to flush. The golden files
have 11,863 points each (3,500 uniform, 2,500 wide, 4,138 borders, 500 subnormal and 1,225
special pairs), 11,538 measured, 325 NaN inputs checked bit for bit, all eight buckets populated,
on both compilers and on the device under both `-ftz` flags.

A Windows consumer that includes `<windows.h>` without `NOMINMAX` must call `min` and `max` as
`(ulpgrad::min)(x, y)` and `(ulpgrad::max)(x, y)` or define `NOMINMAX`, as with `std::min`.

## Softmax

Softmax needs no function: per element it is `exp2((x - max) * log2 e)`, with the max subtraction
left to the caller.

## `complex` (operators and functions)

`include/ulpgrad/complex.h` adds a `float32` complex layer: `ulpgrad::complex` is a plain aggregate
`{float re; float im;}` (no `std::complex`, no `<complex>` in `include/`), and the operators live
in namespace `ulpgrad` so ADL finds them. The arithmetic operators and `abs`, `arg`, `conj`, `norm`,
`proj`, `polar` are `ULPGRAD_HD` and `noexcept`, and every primitive works on the bit patterns:
zero tests, magnitude order, sign flips and NaN classification never use a float compare or a
negation, so `-ftz=true` cannot flush a subnormal component. The helpers live in
`detail/bits.h` (`add_ieee`, `multiply_ieee`, `divide_ieee`, `scale_value`) and
`detail/complex_ops.h` (`complex_mul`, `complex_div` and the Smith step).

**Golden format and measurement.** A complex argument is two consecutive columns `(re, im)`; two
complex operands are four columns `(a.re, a.im, b.re, b.im)`; `polar` takes `(rho, theta)`; a
complex result is two columns `(re, im)`. Each component is one record in `data/error-bounds.json`
and one bound constant in `tables.h` (`complex_div_re_max_ulp`, `complex_div_im_max_ulp`, and so
on). The measurement bucket is the existing one: the maximum magnitude over all argument columns,
i.e. the larger complex component.

**Semantics and bounds.**

- `+`, binary `-` and unary `-` are exact (0 ULP): componentwise `add_ieee` and `detail::negate`,
  with the IEEE signed-zero rules (`-0 + -0 = -0`, exact cancellation `+0`, `-(-0) = +0`). A NaN
  payload stays on its own component, first operand first.
- `==` and `!=` return `bool` on the bit patterns: a NaN component is never equal, `+0` equals
  `-0`, otherwise the bits must match; `!=` is the negation.
- `*` follows the paired NaN rule: if any of `a.re, a.im, b.re, b.im` is a NaN, both result
  components carry the payload of the first one in that order before any arithmetic. Otherwise
  the usual `(ac - bd, ad + bc)` is formed from `multiply_ieee` and `add_ieee` (with `negate` on
  `bd`), so the IEEE tables for infinities and zeros decide the rest. Measured 1 ULP per
  component (`complex_mul_re`, `complex_mul_im`).
- `/` applies the rules in this order: paired NaN rule first; a divisor whose two components are
  zero (bit test) gives the canonical quiet NaN `0x7FC00000` on both components; an axis divisor
  (`d == 0` or `c == 0` on the bits) divides componentwise through `divide_ieee`; otherwise
  Baudin-Smith with power-of-two prescaling (`up = 2^47`): the overflow/underflow limits are
  tested on the magnitude bit patterns, components are scaled with `scale_value`, then
  `r = small / big`, `den = big + small * r`, and each component is `(x + y*r)/den` with the
  underflow-safe fallbacks (`y*r == 0` splits into `x/den + (y/den)*r`, `r == 0` forms
  `x + small*(y/big)`), all through `add_ieee`, `multiply_ieee`, `divide_ieee`; the result is
  scaled back with `scale_value`. Non-finite operands go through the same formula with the IEEE
  tables — no separate Annex G table — and the special matrix of the golden file pins the NaN
  results bit for bit, the finite ones within the declared bound. Measured 2 ULP on the real
  component and 1 ULP on the imaginary one.
- `abs(z)` is `hypot(re, im)` (2 ULP): an infinite component wins over a NaN (IEEE 754-2019 9.2),
  otherwise a NaN payload is `re` first and `im` second.
  `arg(z)` guards NaN on the bits in `(re, im)` order first, then calls `atan2(im, re)` (2 ULP).
  `conj(z)` flips the imaginary sign bit (0 ULP). `norm(z)` is
  `add_ieee(multiply_ieee(re, re), multiply_ieee(im, im))` (1 ULP; overflow to `+inf` is the
  honest answer, `(±0, ±0)` gives `+0`, a NaN payload is `re` then `im`).
  `proj(z)` follows `std::proj`: an infinite component yields `(+inf, copysign(+0, im))`,
  otherwise the input bits are returned unchanged (0 ULP, NaN payloads included).
  `polar(rho, theta)` guards NaN on the bits in `(rho, theta)` order and returns both components
  with that payload; an infinite `theta` gives the canonical quiet NaN on both (from `sincos`),
  and otherwise `sincos(theta)` supplies `(cos, sin)` and `multiply_ieee(rho, ·)` the two
  products (2 / 2 ULP, measured separately for `re` and `im`).

**PR #2788 cases.** `tests/test_complex.cpp` repeats the float cases of the upstream division
discussion: `(u,u)/(u,u)`, `(4u,0)/(2,2)`, the partial-underflow pair
`(-2u, 0x1.8p-80)/(0x1p-80, u)` and `(0x1.8p-80, -2u)/(u, 0x1p-80)` with `u = 2^-149`, the
exact subnormal product `(0x802fffff, 0x1.8p-80)/(0x1.8p-79, 0x1.8p-127)` and the axis-aligned
triples with `2^127` are checked bit for bit (0 ULP); the normal self-divisions are within
`4 eps` and the `3e19`/`3e-25`/`1.5` range pairs and `2/z` within `8 eps · |expected|` of an
exact binary64 reference. Those points are also rows of the committed `complex_div.csv`.

**Sample and measurements.** The six two-column files (`complex_abs`, `complex_arg`,
`complex_conj`, `complex_norm`, `complex_proj`, `complex_neg`) have 11,088 points each and the
`polar` file 11,600; the six four-column files (`complex_add`, `complex_sub`, `complex_mul`,
`complex_div`, `complex_eq`, `complex_ne`) have 21,596 points each, including the 10×10×10×10
cartesian product of the special patterns. Every file populates all eight buckets: the unary files
have 11,037 measured points per component, `complex_polar` 11,535 (re) and 11,527 (im), the binary
files 13,899 (`add`/`sub`), 12,994 / 13,023 (`mul`), 13,099 (`div`) and 21,596 exact comparisons
each for `eq`/`ne`; NaN points are compared bit for bit with zero mismatches.
Worst measured inputs: `complex_abs` `(0x3A812C77, 0x3BD9D378)`, `complex_arg`
`(0x3414DE13, 0x33921983)`, `complex_norm` `(0x9E4DE4D7, 0x1EC51DC2)`, `complex_polar` re
`(0x3FAD9651, 0xBFF49A41)` and im `(0x3F3ADDC0, 0x5A43F5B9)`, `complex_mul` re
`(0x413A00C6, 0xC032619F, 0x0002528E, 0x80009F16)`, `complex_div` re
`(0xF2DF673A, 0x003D9AB2, 0x0800AAE5, 0x47560C61)` at 2 ULP and im
`(0x0DBDFD0A, 0x0B879A64, 0x4D84B21E, 0xCDF1361C)` at 1 ULP.

**Double rounding on the subnormal grid.** `multiply_ieee` and `divide_ieee` reuse the library's
`multiply_scaled` / `divide_scaled`, which round the significand in the normal range and then
round once on the subnormal grid; a result subnormal to about one binade can therefore differ
from the hardware's single rounding by 1 ULP. That is measured (`tests/test_complex.cpp` checks
the helper sweep against the hardware with at most 1 ULP on subnormal results, and the declared
bound includes it) rather than hidden; `add_ieee` is an exact integer round-to-nearest-even add
and matches the hardware bit for bit on every pair. The device-side `-ftz=true` check for the
complex files and subnormal placements lives in `tests/device/ftz_check.cu`; the measured device
table is recorded in [`docs/ftz.md`](ftz.md) by the device run.

**Computed qNaN sign in C1.** `complex_mul` and `complex_div` return the negative quiet NaN
`0xFFC00000` on 328 and 228 rows of their committed golden files where no input is NaN
(`data/reference/complex_mul.csv`, `data/reference/complex_div.csv`): a negation of a qNaN flips
its sign. The float32 C1 layer keeps these bits; the C2-C4 functions and the fp64 layer return
the positive canonical qNaN.

### Complex analytic functions (C2-C4)

The twenty functions in `include/ulpgrad/complex.h` are `exp`, `log`, `log2`, `log10`, `sqrt`,
`rsqrt`, `pow`, `sin`, `cos`, `sincos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`,
`asinh`, `acosh` and `atanh`. They all take and return `ulpgrad::complex`, are `ULPGRAD_HD` and
`noexcept`, and keep the principal branch. NaN propagation is first-NaN in argument order
(`z.re, z.im`; `pow`: `z.re, z.im, w.re, w.im`): every component carries that payload. `pow`
checks P1 (`w = 0 -> 1`) and P2 (`z = 1 -> 1`) before the NaN rule, P3 is the NaN rule and P4-P8
follow. For the other nineteen functions the NaN rule is the first check, even where C11 G.6
would return a component that is not NaN (the exceptions are listed below). `sincos` takes two
output pointers and writes both components. C11 rows whose sign is unspecified (J.1) are made
deterministic on the bit patterns: `exp(-inf +- i inf) = (+0, copysign(+0, y))`,
`exp(+inf +- i inf) = (+inf, qNaN)`, `sinh(+-0 + i inf) = (x, qNaN)`,
`sinh(+-inf + i inf) = (copysign(+inf, x), qNaN)`,
`cosh(+-0 + i inf) = (qNaN, Z(sb(x) ^ sb(y)))`,
`cosh(+-inf + i inf) = (+inf, qNaN)`, `tanh(+-inf +- i inf) = (copysign(1, x), copysign(+0, y))`,
`tanh(+-inf + i y finite) = (copysign(1, x), Z(sb(sin y) ^ sb(cos y)))`, with the derivative rows
for `sin`/`cos`/`tan` and their `cosh`/`sinh` counterparts fixed by the same identities. All
computed qNaN is the positive canonical `0x7FC00000`; a result negation uses
`complex_negate_unless_nan` and never flips a NaN sign. The implementations are split between
`detail/complex_ops.h` (bit-level primitives, `complex_mul`/`complex_div`, `complex_log_abs`,
`complex_exp_impl`, `complex_sqrt_impl` and `complex_sin_cos_pi_real`) and
`detail/complex_math.h` (binary64 scalar helpers and the per-function branches); no CUDA header
is included and every free binary64 product feeding an addition is `ULPGRAD_FMA64`.

**Branches and bit-pinned specials.** `exp` is `e^x (cos y, sin y)` with `complex_guard_zero`
keeping the signed zero of a trigonometric factor, after the C11 infinity rows above;
`log`/`log2`/`log10` compute `log|z|` and `atan2(y, x)` (the near-unit branch in double-double,
`log2`/`log10` scale in hi + lo and keep the sign of a zero result); `sqrt` normalises on the
exponent bits and falls back to the unscaled `y` division when scaling would push `y` onto the
subnormal grid, and `rsqrt` is the C1 `(1, 0) / sqrt` composition with `(+inf, +0)` for
`(0, 0)`. `sin`/`cos`/`sincos` use the C11 infinity rows first (`x = +-inf` with `y = +-0`,
finite `y`, or `y = +-inf`), then the `(sin x cosh y, cos x sinh y)` product table on the bits;
`sinh`/`cosh` use the C11 infinity rows first, then the `(sinh x cos y, cosh x sin y)` product
table (for `x = +-0` with finite `y`, `cosh` keeps `Im = Z(sb(x) ^ sb(sin y))`, the sign of
`sinh(+-0) * sin y`);
`tan` and `tanh` use the C11 infinity/overflow rows first, then the cancellation-free fraction
`(sin x cos x, sinh y cosh y) / (cos^2 x + sinh^2 y)` and its hyperbolic counterpart, with signed
zeros carried on the bit patterns (a free product that can be `-0` uses `complex_product_double`,
never `FMA(a, b, 0)`). `asin`/`acos` solve the scalar `|1+z|`/`|1-z|` identity in binary64
(`sin(u)`, `cos(u)`, `|v|` from a cancellation-free `M/D` form, then `asinh(|y|/cos(u))`), with
the C11 rows for finite/infinite axes written before the core; `asinh`/`acosh` use the same core
through `-i asin(i z)` and `i acos(z)`, with their C11 infinity rows first (including
`acosh(-1 + i inf) = (+inf, +PI2)`, `acosh(+-inf +- i inf)` with `PI4`/`3PI4`); `atan` uses
`0.5 atan2(2x, 1-x^2-y^2)` and `0.25 log1p(4y/den)` on finite inputs and the C11 rows first, with
`Re = copysign(pi/2, x)` on the imaginary axis (`atan(-0 + 2i) = (-PI2, +0.549306)`); `atanh`
uses `0.5 (atan2(y, 1+x) + atan2(y, 1-x))`, and its `x = +-1`, `x > 1`, `x < -1` rows keep
`Im = copysign(pi/2, y)`. The full C11 signed-zero, axis, cut and infinity table is exercised in
`tests/test_special_cases.cpp`.

**C11 NaN exceptions.** The first-NaN payload rule wins over C11's partial non-NaN result for:
`sqrt(NaN + i inf)`; `exp(+-inf + i NaN)`, `exp(NaN + i 0)`, `exp(NaN + i y)`;
`log(+-inf + i NaN)`, `log(NaN + i inf)`; `acos(+-0 + i NaN)`, `acos(+-inf + i NaN)`,
`acos(NaN + i inf)`, `acos(x + i NaN)`; `acosh(+-inf + i NaN)`, `acosh(NaN + i inf)`,
`acosh(x + i NaN)`; `asinh(+inf + i NaN)`, `asinh(NaN + i 0)`, `asinh(NaN + i inf)`;
`atanh(+inf + i NaN)`, `atanh(NaN + i 0)`, `atanh(NaN + i inf)`; `cosh(+-0 + i NaN)`,
`cosh(+inf + i NaN)`, `cosh(NaN + i 0)`, `cosh(x + i NaN)`; `sinh(+-0 + i NaN)`,
`sinh(+inf + i NaN)`, `sinh(NaN + i 0)`, `sinh(x + i NaN)`; `tanh(+inf + i NaN)`,
`tanh(NaN + i 0)`, `tanh(x + i NaN)`; and the same rule for the G.6 parity derivatives of
`sin`/`cos`/`tan`/`asin`/`atan`, and for `log2`/`log10`/`rsqrt`. `pow` has no exception beyond
P1/P2; its P3 returns the first NaN payload on both components.

**`pow` branches and conditioning.** `pow` evaluates P1-P8 in order: P1 `w = +-0 +- i0 -> (1,
+0)` (before NaN and P4), P2 `z = 1 +- i0 -> (1, +0)` (before NaN and P7), P3 NaN -> both
components carry the first payload in `(z.re, z.im, w.re, w.im)` order, P4 `z = +-0 +- i0` with
`w` real (`w.re > 0` incl `+inf` -> `(+0, +0)`, `w.re < 0` incl `-inf` -> `(+inf, +0)`, `w`
non-real -> `(qNaN, qNaN)`), P5 real finite integer exponent by exponentiation by squaring on
the bits with block rescaling, P6 real base and real finite non-integer exponent by
`r * (cos(pi a), sin(pi a))` with `r = ulpgrad::pow(|x|, a)` from the float32 double-float core and
exact half-integers, P7 real base (positive finite or `+inf`,
`y = +-0`) with real `+-inf` exponent -> `(ulpgrad::pow(x, w.re), Z(sb(z.im) ^ sb(w.re)))`, and
P8 `exp(w log z)` for the rest. P5's golden reference pins the exact squaring formula on
`fractions.Fraction` rather than mpmath's complex power: the error of `exp(w log z)` grows with
`|n|` (phase amplification about `n * eps`), so at `n = 100` the 160-digit reference differs
from the pinned result by 580 ULP (`re`) and 10 ULP (`im`), and at `n = 2^20` by 359,048 and
177,166 ULP; the earlier claim of `~log2|n| ULP + 1` is not what the measurement shows. P8 uses
binary64 `L`, `theta`, `A` and `B` up to `|w| < 2^119`; when `|B| < 2^-8` it evaluates sine and
cosine with a double Taylor polynomial (a float32 `B` would be quantised on its coarse subnormal
grid), otherwise it splits `B` into float32 hi + lo and forms `sin`/`cos` with binary32
`sincos` + `multiply_ieee`/`add_ieee`; for non-finite components or `|w| >= 2^119` it uses the
direct binary32 formula (whose phase accuracy is not claimed). The declared `pow` bound 3 / 2
ULP is a sample maximum: the random P8 blocks have `|w| <= 8` and the threshold blocks reach
`|w| = 254` (finite results within the 3 / 2 ULP sample maximum); `|w| >= 2^119` uses the direct
binary32 path, outside the bound in `|w|`. The P6 near-tie row `0xBF800001 0 0x3F000001 0` puts the
real component at 3 ULP in the `[1, 2)` bucket. The conditioning error grows roughly linearly with
`|w|` and is amplified near zeros of a component: at `z = (0x3f519aef, 0x3f12f99b)`,
`w = (0x4e6e6b28, 0x3f800000)` the real component measures 761 ULP (im 1 ULP), and with
`w.re = 0x506e6b28` (`~1.6e10`) the same point measures 38 / 882 ULP; with `w.re ~ 2.5e10` the
magnitude overflows to `+-inf` for this `z`. Measured bounds on the sample are 3 / 2 ULP for
`pow`, 1 / 1 for
`asin`/`acos`/`atan`/`asinh`/`acosh`, 2 / 2 for `exp`/`sqrt`/`log2`/`log10`/`sin`/`sinh`/`atanh`,
2 / 3 for `cos`/`cosh`, 3 / 4 for `tanh`, 4 / 4 for `tan`, 5 / 6 for `rsqrt`, 1 / 2 for `log`,
and 2 / 2 / 2 / 3 for `sincos` (`sin re`, `sin im`, `cos re`, `cos im`). The sample is stratified
as for C1 (15,664 points per unary file, 27,060 for `pow`) and populates all eight buckets in
every record.

**Conditioning and the 140-digit reference.** The complex files need more than the 70 digits of
the scalar trig reference because one result component can sit far below the ULP of the other:
for `atan`/`atanh` a result as small as `y/x^2` can be about `1e-121` relative to an `O(1)`
sibling, which 70-digit mpmath rounds to the wrong zero sign (the float32 pattern is unchanged
as an ULP of `+-0` is zero, but the sign would drift). The golden files are therefore generated at
140 digits; a 140-digit spot check on the near-axis, near-cut and worst rows resolves those
signs and agrees with the direct float32 rounding, and the remaining conditioning limits are the
input quantisation at poles and branch points (the sample carries the threshold and cut strata
on purpose). The 20 golden files, their 42 measured records in `data/error-bounds.json` (111
total), the `tables.h` constants and the device slots are regenerated from the same measurement;
host and GCC bounds are identical.

**alpaka adapter (opt-in).** `include/ulpgrad/alpaka/math_impl_complex.h` specializes the 23
complex functors for `ulpgrad::complex`; the functor table, the mixed `Pow` forms and the fp64
complex adapter are in [`alpaka.md`](alpaka.md#complex-functors). It adds no new bound — the
measured bounds above are the ones it dispatches to — and it does not specialize or use
`alpaka::math::Complex`.

## `fp64` line

The opt-in `fp64` line has its own page: the thirty-nine scalar functions, the service functions,
`ulpgrad::fp64::complex` (seven operators, six C1 functions, twenty analytic functions), the golden
format, the method and the bounds are in [`fp64.md`](fp64.md). No float32 header includes it.

## The worst inputs

The worst inputs are ordinary points, not boundaries: `acos` at `-0.13927181` (1 ULP), `asin` at
`-0.53761470` (2 ULP, just above the split), `atan2` at `(2.405e15, 5.358e15)` — a ratio of 0.4489,
just above `tan(pi/8)`, where the `pi/4` fold and the polynomial roundings add up (2 ULP), `hypot` at
`(-9.47e20, -4.53e21)` — a ratio of 0.209, and `pow` at `(0.5, 150)`, the exact `2^-150` tie (1 ULP);
the others are named in their sections above (`atan`, `log10`, `tan`, `sinh`, `cosh`, `asinh`,
`acosh`, `atanh`, `cbrt`). `sqrt`, `fmod`, `remainder`, `fma`, `abs`, `copysign`, `min`, `max`,
`ceil`, `floor`, `trunc` and `round` have no worst input because every measured point is exact;
the three predicates and the two integer rounding functions have none either because every
comparison is exact. No bucket grows with the argument.
