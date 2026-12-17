#!/usr/bin/env python3
"""Generated coefficient header for the transcendental functions in ``include/ulpgrad``.

One file, one block per function family. ``exp`` and ``exp2`` are **copied
verbatim** out of the file this script writes, not refitted: their bounds were
measured against those exact bit patterns, and a fit that moved by one ULP would
invalidate ``data/error-bounds.json`` for the two functions that already ship.
Everything else is fitted here, at 40 decimal digits, and then rendered to
float32 and scored as a *pipeline* -- the quantised coefficients are what the
library computes with, so the residual that matters is the one of the assembled
function, not of the 40-digit polynomial.

``rsqrt``
    The Newton iteration converges in three steps from a bit-trick estimate. The
    estimate is ``magic - (bits >> 1)``: ``magic`` is searched here (not copied
    from a folklore constant) to minimise the maximum ULP distance of the whole
    three-step pipeline over ``M`` in ``[1, 4)``, which is the interval the
    function reduces every input to. Because the final ``2^-k`` scaling is an
    exact exponent-field move, that sweep covers every normal float32 and every
    subnormal one: the bound is a complete enumeration, not a sample.

``gelu``
    Not a fit: the two constants of the tanh approximation, ``A = 2*sqrt(2/pi)``
    and ``B = 0.044715``, rendered from 40 digits as exact ``hi + lo`` pairs.
    The golden reference is the formula with the exact constants, and the tail
    amplifies an absolute error of ``t`` into the same relative error of the
    result, so one float32 per constant is a hundred ULP there.

``sin``, ``cos``, ``sincos``
    The correction is what is fitted: ``sin(r) = r + r*z*S(z)`` and
    ``cos(r) = 1 + z*C(z)`` over ``|r| <= 0.883``, plus the reduction constants
    that are rendered, not fitted: ``pi/2`` in three float32 terms, ``2/pi`` in
    two, and the binary expansion of ``2/pi`` the Payne-Hanek stage multiplies.

``atan2``, ``asin``, ``acos``
    ``atan`` is the core of ``atan2`` and is not shipped alone. The polynomial is
    fitted on the *reduced* argument ``|u| <= tan(pi/8)``, because above that the
    identity ``atan(t) = pi/4 + atan((t-1)/(t+1))`` brings every ratio back
    inside; ``asin`` is split at 0.5 and reduces the upper half with
    ``s = sqrt((1-|x|)/2)``. The constants ``pi/2``, ``pi`` and ``pi/4`` are
    rendered as ``hi + lo`` pairs, since an angle near an axis is that constant
    minus a small correction.

Writes ``include/ulpgrad/detail/coefficients.h``. Run from the repository root::

    python experiments/m4_transcendental/generate_coefficients.py
"""

import argparse
import os
import re
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, 'experiments', 'm0_exp'))
sys.path.insert(0, os.path.join(REPO, 'experiments', 'm3_fit'))

import mpmath                       # noqa: E402  (path has to be set first)
import fit_coeffs as fc             # noqa: E402
import gen_reference as gr          # noqa: E402

OUT_PATH = os.path.join(REPO, 'include', 'ulpgrad', 'detail', 'coefficients.h')
MP_DPS = 40

F32 = np.float32


# --------------------------------------------------------------------------- #
# float32 arithmetic model
# --------------------------------------------------------------------------- #


def fma(a, b, c):
    """float32 fused multiply-add: the exact product and sum, rounded once.

    numpy has no float32 fma, and the point of the model is to reproduce what
    ``ULPGRAD_FMA`` does, so the product and the add are formed in binary64 --
    exact for two float32 operands -- and the result is rounded to float32 once.
    """
    return F32(np.float64(a) * np.float64(b) + np.float64(c))


def bits_of(values):
    return np.asarray(values, dtype=np.float32).view(np.uint32)


def ulp_keys(bits):
    """Monotone integer image of a float32 pattern (same metric as the library)."""
    b = np.asarray(bits, dtype=np.uint32)
    signed = b.astype(np.int32).astype(np.int64)
    negative = (b & np.uint32(0x80000000)) != 0
    return np.where(negative, -(b & np.uint32(0x7FFFFFFF)).astype(np.int64), signed)


def ulp_distance(got_bits, ref_bits):
    return np.abs(ulp_keys(got_bits) - ulp_keys(ref_bits))


def score(got, reference_bits_array):
    """(max ULP, points at max, total, exactly rounded count) of a model run.

    `reference_bits_array` is already a uint32 bit-pattern array, which is what
    the metric consumes: converting it to float32 first would reinterpret the
    patterns as *values* and report nonsense.
    """
    distance = ulp_distance(bits_of(got), np.asarray(reference_bits_array, dtype=np.uint32))
    peak = int(distance.max())
    return peak, int(np.count_nonzero(distance == peak)), int(distance.size), \
        int(np.count_nonzero(distance == 0))


# --------------------------------------------------------------------------- #
# error-free helpers
# --------------------------------------------------------------------------- #


def float_literal(value):
    """C++ float literal that round-trips a float32 (%.9g plus a '.' guard)."""
    text = '%.9g' % float(F32(value))
    if ('e' not in text) and ('E' not in text) and ('.' not in text):
        text += '.0'
    return text + 'f'


def hex_of(value):
    return gr.float_to_bits(float(F32(value)))


# --------------------------------------------------------------------------- #
# Remez front end
# --------------------------------------------------------------------------- #


def remez_fit(target, degree, lo, hi, name, verbose=True):
    """Remez exchange on a relative-error metric; returns a small result record.

    The fit machinery is `experiments/m0_exp/fit_coeffs.py`, the one that produced
    the validated `exp` coefficients: it reads the fitted function from a module
    global, so the target is swapped in and swapped back. The residual reported is
    the maximum relative error of the *40-digit* polynomial on a 20001-point grid;
    the float32 rendering and the pipeline model below are what decide whether the
    quantised coefficients still hold the bound.
    """
    original = fc.q_func
    fc.q_func = target
    try:
        coefficients, iterations, converged = fc.remez(degree, lo, hi, max_iter=14,
                                                       verbose=False)
        grid = [lo + (hi - lo) * i / 20000 for i in range(20001)]
        residual = max(abs(error) for error in fc._eval_rel_error(coefficients, grid))
    finally:
        fc.q_func = original
    rendered = fc.to_float32(coefficients)
    if verbose:
        print('%-6s degree %d: %d Remez iteration(s), %s, relative residual %.3e'
              % (name, degree, iterations, 'converged' if converged else 'no convergence',
                 float(residual)))
    return {
        'coefficients': rendered,
        'residual': float(residual),
        'iterations': iterations,
        'converged': converged,
    }


def reference_bits(values, target):
    """Correctly rounded float32 results, or the canonical NaN, for a grid."""
    out = np.empty(len(values), dtype=np.uint32)
    for i, value in enumerate(values):
        result = target(mpmath.mpf(float(value)))
        out[i] = F32_QNAN if mpmath.isnan(result) else gr.round_to_f32_bits(result)
    return out


F32_QNAN = 0x7FC00000


# --------------------------------------------------------------------------- #
# rsqrt
# --------------------------------------------------------------------------- #

# The magic constant is searched, not remembered. The window is wide enough to
# contain the published constants (0x5F3759DF, 0x5F375A86) and narrow enough
# that a brute force over the objective is cheap.
RSQRT_MAGIC_LO = 0x5F370000
RSQRT_MAGIC_HI = 0x5F380000
RSQRT_STEPS = 3


def rsqrt_pipeline(m_values, magic, steps=RSQRT_STEPS):
    """1/sqrt(M) for M in [1, 4), exactly as include/ulpgrad/rsqrt.h computes it."""
    m = np.asarray(m_values, dtype=np.float32)
    y = (np.uint32(magic) - (m.view(np.uint32) >> np.uint32(1))).view(np.float32)
    half = F32(0.5) * m                     # exact: a power-of-two scale
    for _ in range(steps):
        square = F32(y * y)
        correction = fma(-half, square, F32(0.5))
        y = fma(y, correction, y)
    return y


def rsqrt_reference(m):
    """Correctly rounded 1/sqrt(M) via binary64, then a single rounding.

    Binary64 sqrt is correctly rounded and the reciprocal adds at most half an
    ULP of binary64, so the double rounding is 2^-53 away from any float32
    boundary the sweep visits; the committed golden reference, built in mpmath,
    is what the declared bound is finally measured against.
    """
    return (1.0 / np.sqrt(np.asarray(m, dtype=np.float64))).astype(np.float32)


def mantissa_grid(per_binade):
    """M over [1, 4): both exponent fields, `per_binade` mantissas each."""
    out = []
    for field in (127, 128):
        frac = np.linspace(0, (1 << 23) - 1, per_binade).astype(np.uint32)
        out.append(((np.uint32(field) << np.uint32(23)) | frac).view(np.float32))
    return np.concatenate(out)


def fit_rsqrt(verbose=True):
    """Search the magic constant, then verify on the complete [1, 4) sweep."""
    coarse = mantissa_grid(4000)
    coarse_ref = rsqrt_reference(coarse)

    best = None
    for magic in range(RSQRT_MAGIC_LO, RSQRT_MAGIC_HI):
        got = rsqrt_pipeline(coarse, magic)
        distance = ulp_distance(bits_of(got), bits_of(coarse_ref))
        key = (int(distance.max()), -int(np.count_nonzero(distance == 0)))
        if best is None or key < best[0]:
            best = (key, magic)
    magic = best[1]

    # Complete sweep: 2 * 2^23 patterns covers every M the reduction can produce.
    worst = 0
    exact = 0
    total = 0
    for field in (127, 128):
        step = 1 << 20
        for start in range(0, 1 << 23, step):
            frac = np.arange(start, start + step, dtype=np.uint32)
            m = ((np.uint32(field) << np.uint32(23)) | frac).view(np.float32)
            distance = ulp_distance(bits_of(rsqrt_pipeline(m, magic)), bits_of(rsqrt_reference(m)))
            worst = max(worst, int(distance.max()))
            exact += int(np.count_nonzero(distance == 0))
            total += int(distance.size)

    if verbose:
        print('rsqrt: magic 0x%08X over [0x%08X, 0x%08X), %d Newton steps'
              % (magic, RSQRT_MAGIC_LO, RSQRT_MAGIC_HI, RSQRT_STEPS))
        print('rsqrt: complete [1, 4) sweep, %d points, max %d ULP, %.2f %% exactly rounded'
              % (total, worst, 100.0 * exact / total))

    meta = {
        'magic': magic,
        'steps': RSQRT_STEPS,
        'window': (RSQRT_MAGIC_LO, RSQRT_MAGIC_HI),
        'sweep_points': total,
        'sweep_max_ulp': worst,
        'sweep_exact_pct': 100.0 * exact / total,
    }
    return meta


# --------------------------------------------------------------------------- #
# log, log2, log1p
#
# One reduction, one series, two fits. x = m * 2^e with m in [sqrt(1/2), sqrt(2))
# makes (m - 1) exact by Sterbenz, and s = (m - 1)/(m + 1) lands in
# [-0.17157, 0.17157]. Then
#
#     log(m)  = 2 atanh(s)       = 2s + 2s*z*R(z),  z = s^2
#     log2(m) = 2 atanh(s)/ln2   = 2s*log2(e) + 2s*z*R2(z)
#
# `R` and `R2` are fitted separately: folding the 1/ln2 into `R` afterwards would
# cost a product on a value that is already the result, and this file exists to
# keep that kind of rounding out of the hot path.
#
# The denominator is the one quantity in the pipeline that is silently wrong:
# `2 + t` rounds, so `s` is the ratio of an exact numerator to a rounded
# denominator, and the series cannot see it. The residual is exact and free --
# d_lo = (2 - h) + t is the two-sum leftover of that very addition -- so the half
# ULP is recoverable for the price of 1/(2m), and 1/(2 + 2t) as a degree-2 fit
# buys that without a second division.
# --------------------------------------------------------------------------- #

SQRT2 = mpmath.sqrt(2)
S_MAX = (SQRT2 - 1) / (SQRT2 + 1)          # |s| at the edge of the reduction
Z_MAX = S_MAX ** 2
LOG_DEGREE = 4                              # R through z^4, i.e. the series to s^9
LOG2_E = 1 / mpmath.log(2)
LOG10_E = 1 / mpmath.log(10)
LOG10_2 = mpmath.log(2) / mpmath.log(10)

# The range of t = m - 1 under the reduction, which is also the range the
# denominator reciprocal is fitted on.
T_LO = float(mpmath.sqrt(mpmath.mpf(1) / 2) - 1)
T_HI = float(SQRT2 - 1)
INV_TWO_M_DEGREE = 2


def inv_two_m(t):
    """1 / (2 + 2t) = 1/(2m): the factor the denominator correction multiplies."""
    return 1 / (2 + 2 * t)



def r_log_tail(z):
    """R(z) = (atanh(s)/s - 1)/z, the tail of log(m) after its leading 2s."""
    if z == 0:
        return mpmath.mpf(1) / 3
    s = mpmath.sqrt(z)
    return (mpmath.atanh(s) / s - 1) / z


def r_log2_tail(z):
    """R2(z) = (log2(m)/(2s) - log2(e))/z, the tail after the leading 2s*log2(e)."""
    if z == 0:
        return LOG2_E / 3
    s = mpmath.sqrt(z)
    value = mpmath.log((1 + s) / (1 - s)) / (2 * s) / mpmath.log(2)
    return (value - LOG2_E) / z


def r_log10_tail(z):
    """R10(z) = (log10(m)/(2s) - log10(e))/z, the tail after the leading 2s*log10(e)."""
    if z == 0:
        return LOG10_E / 3
    s = mpmath.sqrt(z)
    value = mpmath.log((1 + s) / (1 - s)) / (2 * s) / mpmath.log(10)
    return (value - LOG10_E) / z


def log10_2_parts():
    """log10(2) as hi + lo, hi keeping 12 significand bits so e*hi is exact."""
    raw = gr.float_to_bits(float(mpmath.mpf(float(LOG10_2))))
    high = struct.unpack('<f', struct.pack('<I', raw & 0xFFFFF000))[0]
    low = float(F32(float(LOG10_2 - mpmath.mpf(high))))
    return F32(high), F32(low)


def ln2_parts():
    """ln2 as ln2_hi + ln2_lo, with ln2_hi keeping 12 significand bits.

    Twelve bits is what makes `e * ln2_hi` exact for every |e| <= 149: the
    product needs 8 + 12 bits, which fits in 24. The residual is one float32, and
    it is folded into the series correction rather than added on top of the
    result, where it would cost a rounding at the result's scale.
    """
    raw = gr.float_to_bits(float(mpmath.mpf(float(mpmath.log(2)))))
    high = struct.unpack('<f', struct.pack('<I', raw & 0xFFFFF000))[0]
    low = float(F32(float(mpmath.log(2)) - mpmath.mpf(high)))
    return F32(high), F32(low)


def reduce_for_log(x):
    """x = m * 2^e with m in [sqrt(1/2), sqrt(2)); mirrors detail::reduce_for_log."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    fraction = u & np.uint32(0x007FFFFF)
    exponent = (u >> np.uint32(23)).astype(np.int32) - 127
    high = fraction > np.uint32(0x3504F3)      # m > sqrt(2): halve it, exact
    exponent = exponent + high.astype(np.int32)
    field = np.where(high, np.uint32(126), np.uint32(127)).astype(np.uint32)
    return exponent.astype(np.float32), ((field << np.uint32(23)) | fraction).view(np.float32)


def horner(coefficients, z):
    value = coefficients[-1]
    for index in range(len(coefficients) - 2, -1, -1):
        value = fma(value, z, coefficients[index])
    return value


def atanh_argument(t, inv_two_m_coeffs):
    """(s, residual) for t = m - 1, mirroring `detail::atanh_argument`.

    `h = 2 + t` rounds; `d_lo` is what it dropped, exactly, and the logarithm
    pays `-t*d_lo/(2m)` for it, in the natural-log scale. The reciprocal comes
    from a quadratic, so the correction costs no second division.
    """
    h = F32(F32(2.0) + t)                       # rounded
    d_lo = F32(F32(F32(2.0) - h) + t)           # exact: the two-sum residual
    s = F32(t / h)                              # correctly rounded
    reciprocal = horner(inv_two_m_coeffs, t)
    dropped = fma(t, d_lo, F32(0.0))            # rounded product, as ULPGRAD_FMA(.., 0)
    residual = fma(dropped, F32(-reciprocal), F32(0.0))
    return s, residual


def log_pipeline(x, tail, ln2_hi, ln2_lo, inv_two_m_coeffs):
    exponent, m = reduce_for_log(x)
    s, residual = atanh_argument(F32(m - F32(1.0)), inv_two_m_coeffs)
    z = F32(s * s)
    two_s = F32(s + s)                          # exact
    shift = F32(exponent * ln2_lo)              # fma(e, ln2_lo, 0): rounded, not fused
    correction = F32(F32(two_s * z) * horner(tail, z))   # fma(two_s*z, tail, 0)
    log_m = F32(two_s + F32(F32(shift + residual) + correction))
    return fma(exponent, ln2_hi, log_m)


def log2_pipeline(x, tail, log2_e, inv_two_m_coeffs):
    exponent, m = reduce_for_log(x)
    s, residual = atanh_argument(F32(m - F32(1.0)), inv_two_m_coeffs)
    z = F32(s * s)
    two_s = F32(s + s)
    leading = F32(two_s * log2_e)
    product_residual = fma(two_s, log2_e, -leading)     # the tail of that product
    scaled = F32(residual * log2_e)                     # fma(residual, log2_e, 0)
    delta = fma(F32(two_s * z), horner(tail, z), F32(product_residual + scaled))
    return F32(exponent + F32(leading + delta))


def log10_pipeline(x, tail, log10_e_hi, log10_e_lo, log10_2_hi, log10_2_lo,
                   inv_two_m_coeffs):
    exponent, m = reduce_for_log(x)
    s, residual = atanh_argument(F32(m - F32(1.0)), inv_two_m_coeffs)
    z = F32(s * s)
    two_s = F32(s + s)
    leading = fma(two_s, log10_e_hi, F32(0.0))
    product_residual = fma(two_s, log10_e_hi, -leading)
    scaled = fma(two_s, log10_e_lo, F32(0.0))
    argument_scaled = fma(residual, log10_e_hi, F32(0.0))
    shift = fma(exponent, log10_2_lo, F32(0.0))
    correction_sum = F32(F32(product_residual + scaled) + F32(argument_scaled + shift))
    delta = fma(F32(two_s * z), horner(tail, z), correction_sum)
    log_m = F32(leading + delta)
    return fma(exponent, log10_2_hi, log_m)


def log1p_pipeline(x, tail, ln2_hi, ln2_lo, inv_two_m_coeffs):
    x = np.asarray(x, dtype=np.float32)
    magnitude = x.view(np.uint32) & np.uint32(0x7FFFFFFF)
    small = magnitude <= np.uint32(0x3ED413CD)   # |x| <= sqrt(2) - 1

    # Short branch: t = x and the denominator is 2 + x, so the same correction
    # applies with no reduction at all.
    s, residual = atanh_argument(x, inv_two_m_coeffs)
    z = F32(s * s)
    two_s = F32(s + s)
    short_form = F32(two_s + F32(F32(F32(two_s * z) * horner(tail, z)) + residual))

    # |x| > sqrt(2) - 1: log(1+x) through the same reduction. The rounding of
    # 1+x is recovered exactly by Knuth's two-sum and folded into the series
    # correction, which is what keeps the branch at the same bound as log.
    h = F32(F32(1.0) + x)
    bb = F32(h - x)
    low = F32(F32(x - F32(h - bb)) + F32(F32(1.0) - bb))
    exponent, m = reduce_for_log(h)
    s2, residual2 = atanh_argument(F32(m - F32(1.0)), inv_two_m_coeffs)
    z2 = F32(s2 * s2)
    two_s2 = F32(s2 + s2)
    extra = fma(exponent, ln2_lo, F32(low / h))
    long_form = fma(exponent, ln2_hi,
                    F32(two_s2 + F32(F32(F32(F32(two_s2 * z2) * horner(tail, z2)) +
                                         F32(extra + residual2)))))
    return np.where(small, short_form, long_form)


def log_model_grid(seed=0x10AD0001, count=1200):
    """Stratified x for the model check: every exponent, both sides of 1."""
    rng = np.random.default_rng(seed)
    fields = np.arange(1, 255, 2, dtype=np.uint32)
    fraction = rng.integers(0, 1 << 23, size=fields.size).astype(np.uint32)
    structural = ((fields << np.uint32(23)) | fraction).view(np.float32)
    random = np.exp(rng.uniform(-30.0, 30.0, count)).astype(np.float32)
    around_one = np.arange(np.uint32(0x3F800000) - 64, np.uint32(0x3F800000) + 64,
                           dtype=np.uint32).view(np.float32)
    return np.concatenate([structural, random, around_one])


def fit_log(verbose=True):
    """Fit R and R2, then check both pipelines against mpmath."""
    log_fit = remez_fit(r_log_tail, LOG_DEGREE, mpmath.mpf(0), Z_MAX, 'log')
    log2_fit = remez_fit(r_log2_tail, LOG_DEGREE, mpmath.mpf(0), Z_MAX, 'log2')
    log10_fit = remez_fit(r_log10_tail, LOG_DEGREE, mpmath.mpf(0), Z_MAX, 'log10')
    inv_fit = remez_fit(inv_two_m, INV_TWO_M_DEGREE, mpmath.mpf(T_LO), mpmath.mpf(T_HI),
                        'inv2m')
    tail = log_fit['coefficients']
    tail2 = log2_fit['coefficients']
    tail10 = log10_fit['coefficients']
    inv_two_m_coeffs = inv_fit['coefficients']
    ln2_hi, ln2_lo = ln2_parts()
    log2_e = F32(float(LOG2_E))
    log10_e_hi, log10_e_lo = split_constant(LOG10_E)
    log10_2_hi, log10_2_lo = log10_2_parts()
    series_max = F32(float(SQRT2 - 1))

    xs = log_model_grid()
    reference = reference_bits(xs, mpmath.log)
    peak, at_peak, total, exact = score(log_pipeline(xs, tail, ln2_hi, ln2_lo, inv_two_m_coeffs),
                                        reference)
    if verbose:
        print('log:  model on %d points: max %d ULP (%d at max), %.2f %% exactly rounded'
              % (total, peak, at_peak, 100.0 * exact / total))

    reference2 = reference_bits(xs, lambda value: mpmath.log(value) / mpmath.log(2))
    peak2, at_peak2, total2, exact2 = score(
        log2_pipeline(xs, tail2, log2_e, inv_two_m_coeffs), reference2)
    if verbose:
        print('log2: model on %d points: max %d ULP (%d at max), %.2f %% exactly rounded'
              % (total2, peak2, at_peak2, 100.0 * exact2 / total2))

    reference10 = reference_bits(xs, lambda value: mpmath.log(value) / mpmath.log(10))
    peak10, at_peak10, total10, exact10 = score(
        log10_pipeline(xs, tail10, log10_e_hi, log10_e_lo, log10_2_hi, log10_2_lo,
                       inv_two_m_coeffs), reference10)
    if verbose:
        print('log10: model on %d points: max %d ULP (%d at max), %.2f %% exactly rounded'
              % (total10, peak10, at_peak10, 100.0 * exact10 / total10))

    positive = np.concatenate([
        xs[xs > np.float32(0.5)],
        np.exp(np.random.default_rng(7).uniform(-1.0, 4.0, 400)).astype(F32),
    ])
    reference3 = reference_bits(positive, mpmath.log1p)
    peak3, at_peak3, total3, exact3 = score(
        log1p_pipeline(positive, tail, ln2_hi, ln2_lo, inv_two_m_coeffs), reference3)
    if verbose:
        print('log1p: model on %d points: max %d ULP (%d at max), %.2f %% exactly rounded'
              % (total3, peak3, at_peak3, 100.0 * exact3 / total3))

    return {
        'tail': tail,
        'tail2': tail2,
        'tail10': tail10,
        'log_fit': log_fit,
        'log2_fit': log2_fit,
        'log10_fit': log10_fit,
        'inv_two_m': inv_two_m_coeffs,
        'inv_two_m_fit': inv_fit,
        'ln2_hi': ln2_hi,
        'ln2_lo': ln2_lo,
        'log2_e': log2_e,
        'log10_e': (log10_e_hi, log10_e_lo),
        'log10_2': (log10_2_hi, log10_2_lo),
        'series_max': series_max,
        'model': (peak, at_peak, total, 100.0 * exact / total),
        'model2': (peak2, at_peak2, total2, 100.0 * exact2 / total2),
        'model10': (peak10, at_peak10, total10, 100.0 * exact10 / total10),
        'model1p': (peak3, at_peak3, total3, 100.0 * exact3 / total3),
    }


# --------------------------------------------------------------------------- #
# tanh
#
# Two branches, and the measurement picks them. Below `POLY_MAX` the function is
# an odd polynomial: tanh(x) = x + x^3*R(x^2), with the leading `x` exact and the
# correction at most 12 % of the result, so the roundings of R cost nothing.
# Above it, tanh(x) = (u - 1)/(u + 1) with u = 2^(x*2*log2(e)): the saturation to
# +-1 comes out of the division by itself, and above `SATURATION` no float32
# input can round to anything but +-1, so the branch is a comparison rather than
# an approximation.
# --------------------------------------------------------------------------- #

POLY_MAX = 0.5             # branch, in |x|; also the fit interval for R
POLY_MAX_Y = POLY_MAX ** 2
TANH_DEGREE = 4
TWO_LOG2_E = 2 / mpmath.log(2)


def tanh_tail(y):
    """R(y) = (tanh(sqrt(y)) - sqrt(y)) / sqrt(y)^3, with -1/3 filled in at 0."""
    if y == 0:
        return mpmath.mpf(-1) / 3
    x = mpmath.sqrt(y)
    return (mpmath.tanh(x) - x) / (x ** 3)


def tanh_saturation_bits():
    """Smallest float32 x whose correctly rounded tanh(x) is 1.0."""
    def rounds_to_one(bits):
        value = gr.round_to_f32_bits(mpmath.tanh(mpmath.mpf(gr.bits_to_float(bits))))
        return value == 0x3F800000

    return gr._bisect_bits(0x41000000, 0x41200000, rounds_to_one)   # 8.0 .. 10.0


def tanh_pipeline(x, tail, two_log2_e, saturation_bits, poly_max=POLY_MAX):
    """tanh as include/ulpgrad/tanh.h computes it."""
    x = np.asarray(x, dtype=np.float32)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        y = F32(x * x)
        poly = fma(F32(x * y), horner(tail, y), x)
        w = F32(x * two_log2_e)
        exponent = np.rint(w)
        reduced = F32(w - exponent)
        polynomial = fma(horner(exp2_coefficients(), reduced), reduced, F32(1.0))
        u = np.ldexp(polynomial.astype(np.float64),
                     exponent.astype(np.int32)).astype(np.float32)
        upper = F32((u - F32(1.0)) / (u + F32(1.0)))
    magnitude = x.view(np.uint32) & np.uint32(0x7FFFFFFF)
    upper = np.where(magnitude >= np.uint32(saturation_bits),
                     np.where((x.view(np.uint32) & np.uint32(0x80000000)) != 0,
                              F32(-1.0), F32(1.0)), upper)
    return np.where(np.abs(x) < F32(poly_max), poly, upper)


def exp2_coefficients():
    """The exp2 coefficients the library ships, read back from its own header.

    tanh is built on `exp2`, so the model has to use exactly the bit patterns the
    library computes with; re-fitting them here would model a function that does
    not exist.
    """
    text = read_block(OUT_PATH, 'exp2_coeffs')
    values = []
    for index in range(7):
        match = re.search(r'constexpr float c%d = ([^;]+);' % index, text)
        if match is None:
            raise RuntimeError('exp2_coeffs has no c%d' % index)
        values.append(F32(float(match.group(1).rstrip('f'))))
    return np.array(values, dtype=np.float32)


def fit_tanh(verbose=True):
    """Fit R, find the saturation threshold, and check the pipeline."""
    fit = remez_fit(tanh_tail, TANH_DEGREE, mpmath.mpf(0), mpmath.mpf(POLY_MAX_Y), 'tanh')
    tail = fit['coefficients']
    two_log2_e = F32(float(TWO_LOG2_E))
    saturation = tanh_saturation_bits()

    rng = np.random.default_rng(0x7A4E)
    xs = np.concatenate([
        rng.uniform(-1.5, 1.5, 900).astype(np.float32),
        rng.uniform(-9.5, 9.5, 900).astype(np.float32),
        np.linspace(-1.0, 1.0, 400).astype(np.float32),
        np.array([0.0, -0.0, 0.5, -0.5, 0.4999999, 1e-30, 1e-38, 9.0109, -9.0109,
                  100.0, -100.0, 1e30, 3.0, -3.0], dtype=np.float32)])
    reference = reference_bits(xs, mpmath.tanh)
    peak, at_peak, total, exact = score(tanh_pipeline(xs, tail, two_log2_e, saturation), reference)
    if verbose:
        print('tanh: degree %d on |x| <= %g, saturation 0x%08X (%r)'
              % (TANH_DEGREE, POLY_MAX, saturation, gr.bits_to_float(saturation)))
        print('tanh: model on %d points: max %d ULP (%d at max), %.2f %% exactly rounded'
              % (total, peak, at_peak, 100.0 * exact / total))

    return {
        'tail': tail,
        'fit': fit,
        'two_log2_e': two_log2_e,
        'saturation': saturation,
        'poly_max': F32(POLY_MAX),
        'model': (peak, at_peak, total, 100.0 * exact / total),
    }


# --------------------------------------------------------------------------- #
# erf, erfc
#
# `erfc = 1 - erf` is not a road for erfc. At x = 2 the complement cancels eight
# bits: an error of 1 ULP on erf is 192 ULP on erfc. erfc therefore gets its own
# fits, one per range, and `erf` borrows erfc above 1 -- where the complement is
# safe, because the absolute error of erfc is at most its own value, 0.157, and
# it lands on a result of at least 0.843.
#
# The tail amplifies x^2 the way `gelu_tanh` amplified `t`: d(e^{-x^2})/e is
# -d(x^2), and one float32 x^2 at x = 10 has ULP 7.6e-6, i.e. 64 ULP of the
# result, in the range where that result is subnormal. x^2 is therefore carried
# as hi+lo, and the low part is folded into the exponential's *factor*, so the
# subnormal grid is rounded once instead of being amplified by x^2.
#
# Every polynomial is a 40-digit Remez fit on a relative-error metric, rendered
# to float32 and then refined by the same Ziv coordinate descent
# `experiments/m0_exp/fit_coeffs.py` uses for exp: each coefficient is moved by
# +-2 ULP and the move is kept only if the maximum ULP distance of the whole
# *assembled* pipeline on a tuning grid falls. Rendering alone costs the constant
# term of the tail 0.8 ULP on every point, because 1/sqrt(pi) is not a float32.
#
# The polynomial variables are chosen so that the float32 coefficients are
# meaningful: a monomial fit in x over [2, 4] has coefficients of order 1e5 and
# its rendering alone measured hundreds of ULP. Centred variables (x - 3, x - 1.5,
# x - 0.75), each an exact subtraction by Sterbenz, bring that to 2.
# --------------------------------------------------------------------------- #

ERF_POLY_DEGREE = 6
ERFC_SMALL_DEGREE = 8
ERFC_SMALL_SPLIT = 0.5          # [0, 1) is two direct polynomials, no exponential
ERFC_SMALL_HI_SHIFT = 0.75      # t = x - 0.75 on [0.5, 1), exact
ERFC_MID1_DEGREE = 9
ERFC_MID1_SHIFT = 1.5           # t = x - 1.5 on [1, 2), exact
ERFC_MID2_DEGREE = 12
ERFC_MID2_SHIFT = 3.0           # t = x - 3 on [2, 4), exact
ERFC_TAIL_DEGREE = 5
ERFC_MID1_MAX = 2.0
ERFC_MID2_MAX = 4.0
ZIV_REACH = 2
ZIV_PASSES = 3
ZIV_POINTS = 6001


def tail_c0():
    """float32 of 1/sqrt(pi): the tail's asymptote, pinned instead of fitted.

    The polynomial is fitted on [4, zero_threshold), where u = 1/x^2 never
    reaches 0, so a pinned constant is a constraint the fit absorbs instead of a
    pole. Rendering a *free* constant cost 0.8 ULP on every point of the range,
    because 1/sqrt(pi) is not a float32.
    """
    return F32(float(1 / mpmath.sqrt(mpmath.pi)))


def erf_over_x(y):
    """erf(x)/x with y = x^2: the polynomial the small-argument branch fits."""
    if y == 0:
        return 2 / mpmath.sqrt(mpmath.pi)
    x = mpmath.sqrt(y)
    return mpmath.erf(x) / x


def erfc_direct(x):
    """erfc on the first ranges, where the result is a direct polynomial."""
    return mpmath.erfc(mpmath.mpf(x))


def erfc_direct_hi(t):
    """erfc(x) with t = x - 3/4; the fit is in t, and x - 3/4 is exact."""
    return mpmath.erfc(mpmath.mpf(t) + mpmath.mpf(3) / 4)


def erfc_mid1_target(t):
    """e^{x^2} erfc(x) with x = t + 3/2."""
    x = mpmath.mpf(t) + mpmath.mpf(3) / 2
    return mpmath.exp(x * x) * mpmath.erfc(x)


def erfc_mid2_target(t):
    """e^{x^2} erfc(x) with x = t + 3."""
    x = mpmath.mpf(t) + 3
    return mpmath.exp(x * x) * mpmath.erfc(x)


def erfc_tail_target(u):
    """x e^{x^2} erfc(x) with u = 1/x^2: the tail is a polynomial in 1/x^2."""
    if u == 0:
        return 1 / mpmath.sqrt(mpmath.pi)
    x = 1 / mpmath.sqrt(u)
    return x * mpmath.exp(x * x) * mpmath.erfc(x)


def erfc_tail_residual(u):
    """What the tail polynomial fits once its constant is pinned to 1/sqrt(pi)."""
    return (erfc_tail_target(mpmath.mpf(u)) - mpmath.mpf(float(tail_c0()))) / mpmath.mpf(u)



def _rounded(bits, function):
    return function(mpmath.mpf(gr.bits_to_float(bits)))


def erf_saturation_bits():
    """Smallest float32 x whose correctly rounded erf is 1.0.

    erf(x) rounds to 1 once erfc(x) <= 2^-25, the half ULP of 1: below that the
    answer is a sign, not an approximation.
    """
    def rounds_to_one(bits):
        value = _rounded(bits, mpmath.erf)
        return gr.round_to_f32_bits(value) == 0x3F800000

    return gr._bisect_bits(0x3F000000, 0x41000000, rounds_to_one)   # 0.5 .. 8.0


def erfc_zero_bits():
    """Smallest float32 x whose correctly rounded erfc is +0."""
    def rounds_to_zero(bits):
        value = _rounded(bits, mpmath.erfc)
        return gr.round_to_f32_bits(value) == 0

    return gr._bisect_bits(0x40C00000, 0x41400000, rounds_to_zero)   # 6.0 .. 12.0


def erfc_subnormal_bits():
    """Smallest float32 x whose correctly rounded erfc is subnormal."""
    def is_subnormal(bits):
        value = gr.round_to_f32_bits(_rounded(bits, mpmath.erfc))
        return (value & 0x7F800000) == 0 and (value & 0x007FFFFF) != 0

    return gr._bisect_bits(0x40C00000, erfc_zero_bits(), is_subnormal)


def exp_block_constants():
    """The exp coefficients the library ships, read back from its own header.

    The erfc ranges are built on `detail::exp_times`, so the model has to use
    exactly the bit patterns the library computes with.
    """
    text = read_block(OUT_PATH, 'exp_coeffs')

    def value(name):
        match = re.search(r'constexpr float %s = ([^;]+);' % name, text)
        if match is None:
            raise RuntimeError('exp_coeffs has no %s' % name)
        return F32(float(match.group(1).rstrip('f')))

    return {name: value(name) for name in
            ('c0', 'c1', 'c2', 'c3', 'c4', 'c5', 'c6', 'inv_ln2', 'ln2_hi', 'ln2_lo')}


def exp_times_model(x, factor, exp_coefficients):
    """detail::exp_times in float32 numpy semantics: factor * e^x, one scaling."""
    c = exp_coefficients
    kf = F32(np.rint(F32(x * c['inv_ln2'])))
    r = fma(F32(-kf), c['ln2_hi'], x)
    r = fma(F32(-kf), c['ln2_lo'], r)
    p = c['c6']
    for index in (5, 4, 3, 2, 1, 0):
        p = fma(p, r, c['c%d' % index])
    y = fma(p, r, F32(1.0))
    return F32(np.ldexp(np.float64(F32(factor * y)), kf.astype(np.int32)))


# --------------------------------------------------------------------------- #
# the assembled pipelines, one per range, shared by Ziv and by the model check
# --------------------------------------------------------------------------- #


def erf_poly_pipeline(coeffs, x):
    y = fma(x, x, F32(0.0))
    return F32(x * horner(coeffs, y))


def erfc_direct_pipeline(coeffs, x):
    return horner(coeffs, x)


def erfc_direct_hi_pipeline(coeffs, x):
    return horner(coeffs, F32(x - F32(ERFC_SMALL_HI_SHIFT)))


def erfc_exp_pipeline(coeffs, x, shift, exp_coefficients, divide_by_x=False):
    """erfc = e^{-x^2} * factor: hi+lo x^2, low part folded into the factor."""
    x2 = fma(x, x, F32(0.0))
    x2_lo = fma(x, x, F32(-x2))
    if divide_by_x:
        u = F32(F32(1.0) / x2)
        poly = fma(horner(coeffs, u), u, tail_c0())   # u * Q(u) + float32(1/sqrt(pi))
        factor = F32(poly / x)
    else:
        factor = horner(coeffs, F32(x - F32(shift)))
    factor = fma(F32(-x2_lo), factor, factor)
    return exp_times_model(F32(-x2), factor, exp_coefficients)


def erfc_positive_model(x, coefficients, exp_coefficients):
    """include/ulpgrad/erf.h's detail::erfc_positive, step for step."""
    x = np.asarray(x, dtype=np.float32)
    out = np.empty_like(x)
    small = x < F32(ERFC_SMALL_SPLIT)
    out[small] = erfc_direct_pipeline(coefficients['small'], x[small])
    upper = (x >= F32(ERFC_SMALL_SPLIT)) & (x < F32(1.0))
    out[upper] = erfc_direct_hi_pipeline(coefficients['small_hi'], x[upper])

    exp_part = x >= F32(1.0)
    xe = x[exp_part]
    factor = np.empty_like(xe)
    mid1 = xe < F32(ERFC_MID1_MAX)
    mid2 = (xe >= F32(ERFC_MID1_MAX)) & (xe < F32(ERFC_MID2_MAX))
    tail = xe >= F32(ERFC_MID2_MAX)
    factor[mid1] = horner(coefficients['mid1'], F32(xe[mid1] - F32(ERFC_MID1_SHIFT)))
    factor[mid2] = horner(coefficients['mid2'], F32(xe[mid2] - F32(ERFC_MID2_SHIFT)))
    x2 = fma(xe[tail], xe[tail], F32(0.0))
    u = F32(F32(1.0) / x2)
    poly = fma(horner(coefficients['tail'], u), u, tail_c0())
    factor[tail] = F32(poly / xe[tail])
    x2_all = fma(xe, xe, F32(0.0))
    x2_lo = fma(xe, xe, F32(-x2_all))
    folded = fma(F32(-x2_lo), factor, factor)
    out[exp_part] = exp_times_model(F32(-x2_all), folded, exp_coefficients)
    return out


def erfc_model(x, coefficients, exp_coefficients):
    """include/ulpgrad/erf.h's erfc, step for step: the guard half included."""
    x = np.asarray(x, dtype=np.float32)
    bits = x.view(np.uint32)
    ax = (bits & np.uint32(0x7FFFFFFF)).view(np.float32)
    zero = F32(gr.bits_to_float(erfc_zero_bits()))
    out = np.empty_like(x)
    negative = (bits & np.uint32(0x80000000)) != 0

    positive_side = ~negative
    inside = positive_side & (ax < zero)
    out[inside] = erfc_positive_model(ax[inside], coefficients, exp_coefficients)
    out[positive_side & ~inside] = F32(0.0)

    far = negative & (ax >= zero)
    out[far] = F32(2.0)
    near = negative & ~far
    value = erfc_positive_model(ax[near], coefficients, exp_coefficients)
    out[near] = F32(F32(2.0) - value)
    return out


def erf_model(x, coefficients, saturation, exp_coefficients):
    """include/ulpgrad/erf.h's erf, step for step."""
    x = np.asarray(x, dtype=np.float32)
    bits = x.view(np.uint32)
    ax = (bits & np.uint32(0x7FFFFFFF)).view(np.float32)
    out = np.empty_like(x)

    small = ax < F32(1.0)
    out[small] = erf_poly_pipeline(coefficients['erf'], x[small])

    middle = (~small) & (ax < F32(gr.bits_to_float(saturation)))
    tail = erfc_positive_model(ax[middle], coefficients, exp_coefficients)
    complement = F32(F32(1.0) - tail)
    sign = np.where((bits[middle] & np.uint32(0x80000000)) != 0, F32(-1.0), F32(1.0))
    out[middle] = F32(sign * complement)

    saturated = ~(small | middle)
    out[saturated] = np.where((bits[saturated] & np.uint32(0x80000000)) != 0,
                              F32(-1.0), F32(1.0))
    return out


# --------------------------------------------------------------------------- #
# Ziv refinement
# --------------------------------------------------------------------------- #


def ulp_shift(value, steps):
    """Move a float32 by `steps` ULP of its magnitude, sign untouched."""
    bits = gr.float_to_bits(float(F32(value)))
    sign = bits & 0x80000000
    magnitude = bits & 0x7FFFFFFF
    return F32(gr.bits_to_float(sign | (magnitude + steps)))


def refine(coeffs, grid, reference, evaluate, name, verbose=True):
    """Ziv coordinate descent: +-reach ULP per coefficient, whole pipeline scored."""
    values = [F32(v) for v in coeffs]
    reference = np.asarray(reference, dtype=np.uint32)

    def key(candidate):
        got = evaluate(candidate, grid)
        distance = ulp_distance(bits_of(got), reference)
        return int(distance.max()), -int(np.count_nonzero(distance == 0))

    best_key = key(values)
    start = best_key
    for _ in range(ZIV_PASSES):
        improved = False
        for index in range(len(values)):
            for steps in range(1, ZIV_REACH + 1):
                for direction in (1, -1):
                    candidate = list(values)
                    candidate[index] = ulp_shift(values[index], direction * steps)
                    candidate_key = key(candidate)
                    if candidate_key < best_key:
                        best_key = candidate_key
                        values = candidate
                        improved = True
        if not improved:
            break
    if verbose:
        print('%-6s ziv: max %d -> %d ULP, exactly rounded %.2f %% -> %.2f %%'
              % (name, start[0], best_key[0],
                 -100.0 * start[1] / grid.size, -100.0 * best_key[1] / grid.size))
    return np.array(values, dtype=np.float32), best_key


def tuning_grid(lo, hi, count=ZIV_POINTS):
    """Deterministic, uniformly covering grid: Ziv must not see the golden sample."""
    return np.linspace(lo, hi, count).astype(np.float32)


def region_reference(grid, target):
    return reference_bits(grid, target)


def erf_model_grid(seed=0x0E0F0001, count=2600):
    """Stratified x for the model check: every range edge, both signs, wide."""
    rng = np.random.default_rng(seed)
    uniform = rng.uniform(-1.5, 1.5, count)
    middle = rng.uniform(1.0, 4.2, count)
    wide_signs = rng.choice([-1.0, 1.0], count)
    wide = wide_signs * np.exp(rng.uniform(np.log(1e-30), np.log(1e30), count))
    borders = np.array([0.0, -0.0, 0.5, 0.99999994, 1.0, 1.0000001, 1.5, 2.0, 3.0, 4.0,
                        3.9, 3.9192, 3.919206, 3.92, 5.0, 10.0, 1e-30, 1e-38, 1.0e30,
                        3.4e38, -3.4e38, -3.92, -1.0, -1e-30], dtype=np.float32)
    return np.concatenate([uniform, middle, wide, borders]).astype(np.float32)


def erfc_model_grid(seed=0x0E0F0002, count=2600):
    """Stratified x for erfc: dense on the subnormal window, wide, both signs."""
    rng = np.random.default_rng(seed)
    uniform = rng.uniform(-3.0, 4.0, count)
    tail = rng.uniform(3.5, 10.1, count)
    subnormal = rng.uniform(9.19, 10.055, count)
    wide_signs = rng.choice([-1.0, 1.0], count)
    wide = wide_signs * np.exp(rng.uniform(np.log(1e-30), np.log(1e30), count))
    borders = np.array([0.0, -0.0, 0.25, 0.5, 0.74999994, 0.75, 0.99999994, 1.0, 1.0000001,
                        1.5, 2.0, 3.0, 4.0, 4.0000005, 9.194, 9.1945, 9.19455, 10.05,
                        10.0541, 10.054196, 10.06, 1e-30, 1e-38, 1.0e30, 3.4e38, -1.0,
                        -3.9, -4.0, -10.0, -1.0e30], dtype=np.float32)
    return np.concatenate([uniform, tail, subnormal, wide, borders]).astype(np.float32)


def fit_erf(verbose=True):
    """Fit the four erfc ranges and the erf polynomial, then check both models."""
    saturation = erf_saturation_bits()
    zero = erfc_zero_bits()
    subnormal = erfc_subnormal_bits()
    x_zero = float(gr.bits_to_float(zero))
    tail_lo = 1 / mpmath.mpf(gr.bits_to_float(zero)) ** 2
    tail_hi = mpmath.mpf(1) / 16
    exp_coefficients = exp_block_constants()

    fits = {
        'erf': remez_fit(erf_over_x, ERF_POLY_DEGREE, mpmath.mpf(0), mpmath.mpf(1), 'erf'),
        'small': remez_fit(erfc_direct, ERFC_SMALL_DEGREE, mpmath.mpf(0),
                           mpmath.mpf(ERFC_SMALL_SPLIT), 'erfc0'),
        'small_hi': remez_fit(erfc_direct_hi, ERFC_SMALL_DEGREE,
                              mpmath.mpf(-1) / 4, mpmath.mpf(1) / 4, 'erfc1'),
        'mid1': remez_fit(erfc_mid1_target, ERFC_MID1_DEGREE, mpmath.mpf(-1) / 2,
                          mpmath.mpf(1) / 2, 'erfc2'),
        'mid2': remez_fit(erfc_mid2_target, ERFC_MID2_DEGREE, mpmath.mpf(-1), mpmath.mpf(1),
                          'erfc3'),
        'tail': remez_fit(erfc_tail_residual, ERFC_TAIL_DEGREE, tail_lo, tail_hi, 'erfc4'),
    }

    # Ziv: the objective is the assembled pipeline, not the polynomial.
    experiments = (
        ('erf', 'erf', 0.0, 1.0, mpmath.erf,
         lambda coeffs, grid: erf_poly_pipeline(coeffs, grid)),
        ('small', 'small', 0.0, ERFC_SMALL_SPLIT, mpmath.erfc,
         lambda coeffs, grid: erfc_direct_pipeline(coeffs, grid)),
        ('small_hi', 'small_hi', ERFC_SMALL_SPLIT, 1.0, mpmath.erfc,
         lambda coeffs, grid: erfc_direct_hi_pipeline(coeffs, grid)),
        ('mid1', 'mid1', 1.0, ERFC_MID1_MAX, mpmath.erfc,
         lambda coeffs, grid: erfc_exp_pipeline(coeffs, grid, ERFC_MID1_SHIFT,
                                                exp_coefficients)),
        ('mid2', 'mid2', ERFC_MID1_MAX, ERFC_MID2_MAX, mpmath.erfc,
         lambda coeffs, grid: erfc_exp_pipeline(coeffs, grid, ERFC_MID2_SHIFT,
                                                exp_coefficients)),
        ('tail', 'tail', ERFC_MID2_MAX, x_zero, mpmath.erfc,
         lambda coeffs, grid: erfc_exp_pipeline(coeffs, grid, 0.0, exp_coefficients,
                                                divide_by_x=True)),
    )

    coefficients = {}
    for fit_name, meta_name, lo, hi, target, evaluate in experiments:
        grid = tuning_grid(lo, hi)
        reference = region_reference(grid, target)
        coefficients[meta_name], _ = refine(fits[fit_name]['coefficients'], grid, reference,
                                            evaluate, fit_name, verbose=verbose)

    erf_xs = erf_model_grid()
    erf_peak, erf_at_peak, erf_total, erf_exact = score(
        erf_model(erf_xs, coefficients, saturation, exp_coefficients),
        reference_bits(erf_xs, mpmath.erf))

    erfc_xs = erfc_model_grid()
    erfc_peak, erfc_at_peak, erfc_total, erfc_exact = score(
        erfc_model(erfc_xs, coefficients, exp_coefficients),
        reference_bits(erfc_xs, mpmath.erfc))

    if verbose:
        print('erf: saturation 0x%08X (%r), zero 0x%08X (%r), subnormal onset 0x%08X (%r)'
              % (saturation, gr.bits_to_float(saturation), zero, gr.bits_to_float(zero),
                 subnormal, gr.bits_to_float(subnormal)))
        print('erf:  model on %d points: max %d ULP (%d at max), %.2f %% exactly rounded'
              % (erf_total, erf_peak, erf_at_peak, 100.0 * erf_exact / erf_total))
        print('erfc: model on %d points: max %d ULP (%d at max), %.2f %% exactly rounded'
              % (erfc_total, erfc_peak, erfc_at_peak, 100.0 * erfc_exact / erfc_total))

    return {
        'coefficients': coefficients,
        'fits': fits,
        'saturation': saturation,
        'zero_threshold': zero,
        'subnormal_onset': subnormal,
        'tail_interval': (tail_lo, tail_hi),
        'model': (erf_peak, erf_at_peak, erf_total, 100.0 * erf_exact / erf_total),
        'model_erfc': (erfc_peak, erfc_at_peak, erfc_total, 100.0 * erfc_exact / erfc_total),
    }


def emit_erf(lines, meta):
    peak, at_peak, total, exact_percent = meta['model']
    peak2, at_peak2, total2, exact_percent2 = meta['model_erfc']
    lines.append('/// erf and erfc. Two functions, two declared bounds, and the one design')
    lines.append('/// decision that makes the second one possible: `erfc = 1 - erf` is not')
    lines.append('/// used for erfc. At x = 2 the complement cancels eight bits, so 1 ULP of')
    lines.append('/// erf lands as more than a hundred ULP of erfc, and the ratio grows with')
    lines.append('/// x; erfc gets its own fits instead, and erf borrows erfc above 1, where')
    lines.append('/// the complement is safe because the absolute error of erfc is at most its')
    lines.append('/// value there (0.157) on a result of 0.843.')
    lines.append('///')
    lines.append('/// erfc(x) = direct polynomials on [0, 1), e^{-x^2} * F(x) above it:')
    lines.append('///   [0, 1/2)   a direct polynomial in x, degree %d'
                 % ERFC_SMALL_DEGREE)
    lines.append('///   [1/2, 1)   a direct polynomial in t = x - 3/4, degree %d'
                 % ERFC_SMALL_DEGREE)
    lines.append('///   [1, 2)     e^{x^2} erfc(x) in t = x - 3/2, degree %d' % ERFC_MID1_DEGREE)
    lines.append('///   [2, 4)     e^{x^2} erfc(x) in t = x - 3, degree %d' % ERFC_MID2_DEGREE)
    lines.append('///   [4, zero_threshold)  x e^{x^2} erfc(x) = c0 + u*Q(u) with u = 1/x^2,')
    lines.append('///              degree %d, divided by x; c0 is the pinned asymptote 1/sqrt(pi)'
                 % ERFC_TAIL_DEGREE)
    lines.append('/// The two small ranges carry no exponential because erfc is at least')
    lines.append('/// 0.157 there, and one monomial fit over the whole [0, 1) measured 6 ULP:')
    lines.append('/// erfc falls to 0.157 at the right end and the partial sums cancel. The')
    lines.append('/// split at 1/2, with the upper half in a centred variable, brings it to 2.')
    lines.append('///')
    lines.append('/// The tail is the part that decides whether the bound holds: it amplifies')
    lines.append('/// x^2 the way `gelu_tanh` amplified `t` (d(e^{-x^2})/e = -d(x^2), and one')
    lines.append('/// float32 x^2 at x = 10 has ULP 7.6e-6, i.e. 64 ULP of the result, in the')
    lines.append('/// subnormal range). x^2 is carried as hi+lo and the low part is folded')
    lines.append('/// into the factor, so the exponential sees an exact argument and the')
    lines.append('/// subnormal grid is rounded once. `erf = 1 - erfc` above 1 is the mirror of')
    lines.append('/// the same argument: there the absolute error of erfc weighs at most its')
    lines.append('/// own value.')
    lines.append('///')
    lines.append('/// Each range is a Remez exchange on a relative-error metric at 40 decimal')
    lines.append('/// digits, rendered to float32 and then refined by a Ziv coordinate descent')
    lines.append('/// over +-%d ULP per coefficient: the objective is the maximum ULP distance'
                 % ZIV_REACH)
    lines.append('/// of the whole assembled pipeline, not of the polynomial. The tail fits')
    lines.append('/// the residual after its constant, because a free 1/sqrt(pi) costs its')
    lines.append('/// own rendering error on every point of the range; the descent absorbs')
    lines.append('/// the rest in the neighbouring coefficients.')
    lines.append('///')
    lines.append('/// Saturation is the smallest float32 whose correctly rounded erf is 1.0,')
    lines.append('/// found by bisection over the bit patterns (erf(x) rounds to 1 from the')
    lines.append('/// point where erfc(x) <= 2^-25, the half ULP of 1); above it the answer is')
    lines.append('/// a sign. `zero_threshold` is the smallest float32 whose correctly rounded')
    lines.append('/// erfc is +0, and `subnormal_onset` the smallest whose erfc is subnormal:')
    lines.append('/// the golden sample walks that window, because that is where the bound')
    lines.append('/// breaks in silence.')
    lines.append('///')
    lines.append('/// Modelled over the assembled pipelines: erf %d ULP on %d points (%.2f %%'
                 % (peak, total, exact_percent))
    lines.append('/// exactly rounded), erfc %d ULP on %d points (%.2f %% exactly rounded).'
                 % (peak2, total2, exact_percent2))
    lines.append('/// The declared bounds are the golden measurement, not these models.')
    lines.append('namespace erf_coeffs {')
    lines.append('')
    for prefix, key, comment in (
            ('p', 'erf', 'erf(x) = x * P(x^2), degree %d' % ERF_POLY_DEGREE),
            ('s', 'small', 'erfc on [0, 1/2), direct in x, degree %d' % ERFC_SMALL_DEGREE),
            ('h', 'small_hi', 'erfc on [1/2, 1), direct in t = x - 3/4'),
            ('m', 'mid1', 'erfc on [1, 2): e^{x^2} erfc(x) in t = x - 3/2'),
            ('n', 'mid2', 'erfc on [2, 4): e^{x^2} erfc(x) in t = x - 3'),
            ('t', 'tail', 'erfc on [4, zero_threshold): u*Q(u) + tail_c0, u = 1/x^2')):
        lines.append('// %s' % comment)
        for index, value in enumerate(meta['coefficients'][key]):
            lines.append('constexpr float %s%d = %s;  // 0x%08X'
                         % (prefix, index, float_literal(value), hex_of(value)))
        lines.append('')
    lines.append('constexpr float tail_c0 = %s;  // 0x%08X, float32(1/sqrt(pi)) pinned'
                 % (float_literal(tail_c0()), hex_of(tail_c0())))
    lines.append('')
    lines.append('constexpr float saturation = %s;  // 0x%08X, erf rounds to 1 from here'
                 % (float_literal(gr.bits_to_float(meta['saturation'])),
                    meta['saturation']))
    lines.append('constexpr float zero_threshold = %s;  // 0x%08X, erfc rounds to +0 from here'
                 % (float_literal(gr.bits_to_float(meta['zero_threshold'])),
                    meta['zero_threshold']))
    lines.append('constexpr float subnormal_onset = %s;  // 0x%08X, erfc is subnormal here'
                 % (float_literal(gr.bits_to_float(meta['subnormal_onset'])),
                    meta['subnormal_onset']))
    lines.append('')
    lines.append('}  // namespace erf_coeffs')
    lines.append('')


# --------------------------------------------------------------------------- #
# sin, cos, sincos
#
# One reduction, one pair of polynomials. The fitted variable is z = r^2, and the
# leading terms stay out of the fit:
#
#     sin(r) = r + r*z*S(z),   cos(r) = 1 + z*C(z)
#
# so the polynomial only has to model the 10 % (sin) and 30 % (cos) of the
# result that the correction carries, and its roundings are damped by that much.
#
# The fit interval is wider than pi/4 on purpose. q = round(x*2/pi) is decided by
# a two-word 2/pi, so at a half-integer of x*2/pi the decision can fall on either
# neighbour; the wider side lands at pi/4 plus the size of that decision, and the
# interval covers it at a price of a few units in the 12th digit of the residual.
#
# The reduction constants are not fitted: pi/2 is split into three float32 terms
# and 2/pi into two, and the Payne-Hanek stage is the binary expansion of 2/pi in
# 32-bit limbs. `trig.h` uses them in this order and no other.
# --------------------------------------------------------------------------- #

TRIG_R_MAX = 0.883
TRIG_Z_MAX = mpmath.mpf(TRIG_R_MAX) ** 2
TRIG_SIN_DEGREE = 4
TRIG_COS_DEGREE = 4
PAYNE_HANEK_WORDS = 7


def trig_sin_tail(z):
    """S(z) = (sin(r)/r - 1)/z with r = sqrt(z); -1/6 filled in at 0."""
    if z == 0:
        return mpmath.mpf(-1) / 6
    r = mpmath.sqrt(z)
    return (mpmath.sin(r) / r - 1) / z


def trig_cos_tail(z):
    """C(z) = (cos(r) - 1)/z with r = sqrt(z); -1/2 filled in at 0."""
    if z == 0:
        return mpmath.mpf(-1) / 2
    r = mpmath.sqrt(z)
    return (mpmath.cos(r) - 1) / z


def trig_constants():
    """pi/2 in three float32 terms, 2/pi in two, and the Payne-Hanek limbs."""
    with mpmath.workdps(120):
        pi_over_two = mpmath.pi / 2
        p0 = F32(float(pi_over_two))
        p1 = F32(float(pi_over_two - mpmath.mpf(float(p0))))
        p2 = F32(float(pi_over_two - mpmath.mpf(float(p0)) - mpmath.mpf(float(p1))))
        two_over_pi = 2 / mpmath.pi
        hi = F32(float(two_over_pi))
        lo = F32(float(two_over_pi - mpmath.mpf(float(hi))))
        scale = 32 * PAYNE_HANEK_WORDS
        whole = int(mpmath.floor(two_over_pi * mpmath.mpf(2) ** scale))
        words = [(whole >> (32 * (PAYNE_HANEK_WORDS - 1 - i))) & 0xFFFFFFFF
                 for i in range(PAYNE_HANEK_WORDS)]
        tail = two_over_pi - mpmath.mpf(whole) / mpmath.mpf(2) ** scale
    return {'pi_over_two': (p0, p1, p2), 'two_over_pi': (hi, lo), 'words': words,
            'tail': float(tail)}


def trig_poly_bits(r, sin_coefficients, cos_coefficients):
    """The polynomial pair exactly as include/ulpgrad/trig.h evaluates it."""
    r = np.asarray(r, dtype=np.float32)
    z = fma(r, r, F32(0.0))
    sin_poly = horner(sin_coefficients, z)
    cos_poly = horner(cos_coefficients, z)
    sin_value = fma(F32(r * z), sin_poly, r)
    cos_value = fma(cos_poly, z, F32(1.0))
    return sin_value, cos_value


def fit_trig(verbose=True):
    """Fit S and C, then model the pair on the reduced interval against mpmath."""
    sin_fit = remez_fit(trig_sin_tail, TRIG_SIN_DEGREE, mpmath.mpf(0), TRIG_Z_MAX, 'sin')
    cos_fit = remez_fit(trig_cos_tail, TRIG_COS_DEGREE, mpmath.mpf(0), TRIG_Z_MAX, 'cos')
    sin_coefficients = sin_fit['coefficients']
    cos_coefficients = cos_fit['coefficients']
    constants = trig_constants()

    grid = np.linspace(-TRIG_R_MAX, TRIG_R_MAX, 4001).astype(np.float32)
    got_s, got_c = trig_poly_bits(grid, sin_coefficients, cos_coefficients)
    peak_s, at_s, total, exact_s = score(got_s, reference_bits(grid, mpmath.sin))
    peak_c, at_c, total_c, exact_c = score(got_c, reference_bits(grid, mpmath.cos))
    if verbose:
        p0, p1, p2 = constants['pi_over_two']
        print('trig: pi/2 = %r + %r + %r, tail %.1e'
              % (float(p0), float(p1), float(p2),
                 float(mpmath.pi / 2 - mpmath.mpf(float(p0)) - mpmath.mpf(float(p1)) -
                       mpmath.mpf(float(p2)))))
        print('trig: 2/pi = %r + %r, limbs %s, tail %.1e'
              % (float(constants['two_over_pi'][0]), float(constants['two_over_pi'][1]),
                 ', '.join('0x%08X' % word for word in constants['words']),
                 constants['tail']))
        print('sin: model on %d points of [%g, %g]: max %d ULP (%d at max), %.2f %% exact'
              % (total, -TRIG_R_MAX, TRIG_R_MAX, peak_s, at_s, 100.0 * exact_s / total))
        print('cos: model on %d points of [%g, %g]: max %d ULP (%d at max), %.2f %% exact'
              % (total_c, -TRIG_R_MAX, TRIG_R_MAX, peak_c, at_c, 100.0 * exact_c / total_c))

    return {
        'sin': sin_coefficients,
        'cos': cos_coefficients,
        'sin_fit': sin_fit,
        'cos_fit': cos_fit,
        'constants': constants,
        'model_sin': (peak_s, at_s, total, 100.0 * exact_s / total),
        'model_cos': (peak_c, at_c, total_c, 100.0 * exact_c / total_c),
    }


def emit_trig(lines, meta):
    peak_s, at_s, total, exact_s = meta['model_sin']
    peak_c, at_c, total_c, exact_c = meta['model_cos']
    p0, p1, p2 = meta['constants']['pi_over_two']
    pi_hi, pi_lo = meta['constants']['two_over_pi']
    lines.append('/// sin, cos and sincos: the first functions whose reduction has a period,')
    lines.append('/// not a power of two, and the first two-output entry of the measurement.')
    lines.append('///')
    lines.append('/// The reduction is two-staged and the boundary is measured, not assumed:')
    lines.append('/// below |x| = 2^24 the quotient q = round(x*2/pi) is an exact integer in')
    lines.append('/// float32, so a compensated Cody-Waite carries r = x - q*pi/2 to about')
    lines.append('/// 2^-48 through the cancellation; at and above it q no longer fits and the')
    lines.append('/// Payne-Hanek stage multiplies the 24-bit significand by %d limbs of'
                 % PAYNE_HANEK_WORDS)
    lines.append('/// 2/pi. `docs/error-tables.md` records how the bound behaves on each side.')
    lines.append('///')
    lines.append('/// The stage-1 constants are not fitted: pi/2 = p0 + p1 + p2 with the three')
    lines.append('/// float32 roundings above, and 2/pi = hi + lo, both rendered here. The')
    lines.append('/// quotient is rounded from hi + lo instead of one product, because one')
    lines.append('/// float32 product at |q| = 2^23 is off by a whole unit and the rounding')
    lines.append('/// would decide the quadrant from noise.')
    lines.append('///')
    lines.append('/// The polynomials are Remez fits on a relative-error metric at 40 decimal')
    lines.append('/// digits in z = r^2, degrees %d and %d, over |r| <= %g: wider than pi/4'
                 % (TRIG_SIN_DEGREE, TRIG_COS_DEGREE, TRIG_R_MAX))
    lines.append('/// because a quotient at a half-integer can round to either neighbour and')
    lines.append('/// the far side lands there. Modelled on %d reduced arguments: sin %d ULP'
                 % (total, peak_s))
    lines.append('/// (%.2f %% exactly rounded), cos %d ULP (%.2f %% exactly rounded).'
                 % (exact_s, peak_c, exact_c))
    lines.append('/// The declared bounds are the golden measurement, not this model.')
    lines.append('namespace trig_coeffs {')
    lines.append('')
    lines.append('// pi/2 = p0 + p1 + p2, three float32 roundings of the same value')
    for index, value in enumerate(meta['constants']['pi_over_two']):
        lines.append('constexpr float pi_over_two_%d = %s;  // 0x%08X'
                     % (index, float_literal(value), hex_of(value)))
    lines.append('')
    lines.append('// 2/pi = hi + lo: the quotient of the reduction, to 48 bits')
    for name, value in (('hi', pi_hi), ('lo', pi_lo)):
        lines.append('constexpr float two_over_pi_%s = %s;  // 0x%08X'
                     % (name, float_literal(value), hex_of(value)))
    lines.append('')
    lines.append('// Payne-Hanek: 2/pi = sum(two_over_pi_i * 2^(-32*(i+1))), %d limbs'
                 % PAYNE_HANEK_WORDS)
    lines.append('// Scalars, not an array: nvcc does not allow a host constexpr array in device')
    lines.append('// code, and the product in trig.h adds one limb per line instead.')
    lines.append('constexpr int payne_hanek_words = %d;' % PAYNE_HANEK_WORDS)
    for index, word in enumerate(meta['constants']['words']):
        lines.append('constexpr std::uint32_t two_over_pi_%d = 0x%08Xu;' % (index, word))
    lines.append('')
    lines.append('// sin(r) = r + r*z*S(z) and cos(r) = 1 + z*C(z), z = r^2')
    for index, value in enumerate(meta['sin']):
        lines.append('constexpr float sin_%d = %s;  // 0x%08X'
                     % (index, float_literal(value), hex_of(value)))
    lines.append('')
    for index, value in enumerate(meta['cos']):
        lines.append('constexpr float cos_%d = %s;  // 0x%08X'
                     % (index, float_literal(value), hex_of(value)))
    lines.append('')
    lines.append('}  // namespace trig_coeffs')
    lines.append('')


# --------------------------------------------------------------------------- #
# atan2, asin, acos
#
# atan is the core of atan2 and is not shipped alone. The ratio t = min/max is
# in [0, 1], and the polynomial is only evaluated on |u| <= tan(pi/8) = 0.4142:
# above that threshold atan(t) = pi/4 + atan((t-1)/(t+1)), so the fitted interval
# is z = u^2 in [0, 0.1764] and the coefficients stay small. Fitting atan(x)/x
# over the whole [0, 1] costs a degree and, worse, a sum of ten rendering errors
# on the last point; the reduction is what keeps the bound at 2 ULP.
#
# asin is split at 0.5 for the same reason the derivative demands: below it the
# polynomial sees |x| <= 0.5; above it s = sqrt((1-|x|)/2) brings the argument
# back to [0, 0.5] and the answer is pi/2 - 2*asin(s). acos is the same reduction
# with the complement of the angle, never `pi/2 - asin` near 1, where that
# subtraction cancels.
#
# The constants pi/2, pi and pi/4 are carried as hi + lo pairs: the angle near an
# axis is the constant minus a small correction, and one float32 of pi would put
# its own half ULP into every one of those results. The low word is the float32
# residual of the 40-digit value.
# --------------------------------------------------------------------------- #

INVERSE_TRIG_ATAN_DEGREE = 6
INVERSE_TRIG_ASIN_DEGREE = 5
# |u| <= tan(pi/8) = 0.41421356 in the reduced branch; the margin covers the
# rounding of u = (t-1)/(t+1) at the boundary.
INVERSE_TRIG_ATAN_R_MAX = 0.42
INVERSE_TRIG_ASIN_R_MAX = 0.5


def atan_saturation_bits():
    """Smallest float32 x whose correctly rounded atan(x) is float32(pi/2)."""
    target = gr.float_to_bits(float(F32(float(mpmath.pi / 2))))

    def rounds_to_half_pi(bits):
        value = mpmath.atan(mpmath.mpf(gr.bits_to_float(bits)))
        return gr.round_to_f32_bits(value) == target

    return gr._bisect_bits(0x4C000000, 0x4D000000, rounds_to_half_pi)  # 2^25 .. 2^27


def atan_tail(z):
    """P(z) = atan(sqrt(z))/sqrt(z) with P(0) = 1."""
    if z == 0:
        return mpmath.mpf(1)
    x = mpmath.sqrt(z)
    return mpmath.atan(x) / x


def asin_tail(z):
    """S(z) = (asin(sqrt(z))/sqrt(z) - 1)/z with S(0) = 1/6."""
    if z == 0:
        return mpmath.mpf(1) / 6
    x = mpmath.sqrt(z)
    return (mpmath.asin(x) / x - 1) / z


def split_constant(value):
    """value = hi + lo as two float32 words, hi correctly rounded."""
    hi = F32(float(value))
    lo = F32(float(value - mpmath.mpf(float(hi))))
    return hi, lo


def inverse_trig_constants():
    pi = mpmath.pi
    two_hi, two_lo = split_constant(pi / 2)
    pi_hi, pi_lo = split_constant(pi)
    four_hi, four_lo = split_constant(pi / 4)
    split = F32(float(mpmath.tan(pi / 8)))
    return {
        'pi_over_two': (two_hi, two_lo),
        'pi': (pi_hi, pi_lo),
        'pi_over_four': (four_hi, four_lo),
        'pi_over_four_float': F32(pi / 4),
        'three_pi_over_four': F32(3 * pi / 4),
        'atan_split': split,
        'atan_split_bits': gr.float_to_bits(float(split)),
    }


def atan_poly_pipeline(x, coefficients):
    """The polynomial pair of detail::atan_poly, x in [-0.42, 0.42]."""
    x = np.asarray(x, dtype=np.float32)
    z = fma(x, x, F32(0.0))
    return fma(x, horner(coefficients, z), F32(0.0))


def atan_pipeline(x, coefficients, constants):
    """detail::atan_unit: atan on [0, 1], reduced above tan(pi/8)."""
    x = np.asarray(x, dtype=np.float32)
    out = np.empty_like(x)
    split = constants['atan_split']
    lower = x <= split
    out[lower] = atan_poly_pipeline(x[lower], coefficients)
    upper = ~lower
    u = F32((x[upper] - F32(1.0)) / (x[upper] + F32(1.0)))
    hi, lo = constants['pi_over_four']
    value = atan_poly_pipeline(u, coefficients)
    total = F32(hi + value)
    residual = F32(F32(hi - total) + value)     # exact two-sum residual
    out[upper] = F32(total + F32(residual + lo))
    return out


def asin_small_pipeline(x, coefficients):
    """asin(x) for x in [0, 0.5]: x + (x*z)*S(z)."""
    x = np.asarray(x, dtype=np.float32)
    z = fma(x, x, F32(0.0))
    return fma(F32(x * z), horner(coefficients, z), x)


def asin_pipeline(x, coefficients, constants):
    """asin on [0, 1], split at 0.5."""
    x = np.asarray(x, dtype=np.float32)
    out = np.empty_like(x)
    lower = x <= F32(0.5)
    out[lower] = asin_small_pipeline(x[lower], coefficients)
    upper = ~lower
    t = F32((F32(1.0) - x[upper]) * F32(0.5))     # exact: Sterbenz, then a power of two
    s = np.sqrt(t).astype(np.float32)
    value = F32(F32(asin_small_pipeline(s, coefficients)) * F32(2.0))
    hi, lo = constants['pi_over_two']
    difference = F32(hi - value)
    residual = F32(F32(hi - difference) - value)  # exact two-sum residual
    out[upper] = F32(difference + F32(residual + lo))
    return out


def acos_pipeline(x, coefficients, constants):
    """acos on [-1, 1], the same reduction with the complement of the angle."""
    x = np.asarray(x, dtype=np.float32)
    out = np.empty_like(x)
    ax = np.abs(x)
    negative = x < F32(0.0)
    small = ax <= F32(0.5)
    hi, lo = constants['pi_over_two']

    value = asin_small_pipeline(ax[small], coefficients)
    total = np.where(negative[small], F32(hi + value), F32(hi - value))
    residual = np.where(negative[small], F32(F32(hi - total) + value),
                        F32(F32(hi - total) - value))
    out[small] = F32(total + F32(residual + lo))

    big = ~small
    t = F32((F32(1.0) - ax[big]) * F32(0.5))
    s = np.sqrt(t).astype(np.float32)
    twice = F32(F32(asin_small_pipeline(s, coefficients)) * F32(2.0))
    pi_hi, pi_lo = constants['pi']
    difference = F32(pi_hi - twice)
    residual = F32(F32(pi_hi - difference) - twice)
    complement = F32(difference + F32(residual + pi_lo))
    out[big] = np.where(negative[big], complement, twice)
    return out


def atan2_pipeline(y, x, coefficients, constants):
    """ulpgrad::atan2 on finite, non-zero arguments: the four quadrants."""
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    ay = np.abs(y).astype(np.float32)
    ax = np.abs(x).astype(np.float32)
    lower = ay <= ax
    ratio = np.empty(ay.shape, dtype=np.float32)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        ratio[lower] = (ay[lower].astype(np.float64) /
                        ax[lower].astype(np.float64)).astype(np.float32)
        ratio[~lower] = (ax[~lower].astype(np.float64) /
                         ay[~lower].astype(np.float64)).astype(np.float32)
    angle = atan_pipeline(ratio, coefficients, constants)
    positive_x = x >= 0.0
    result = np.empty(ay.shape, dtype=np.float32)

    pi_hi, pi_lo = constants['pi']
    two_hi, two_lo = constants['pi_over_two']
    for i in range(ay.size):
        if lower[i]:
            if positive_x[i]:
                result[i] = angle[i]
            else:
                difference = F32(pi_hi - angle[i])
                residual = F32(F32(pi_hi - difference) - angle[i])
                result[i] = F32(difference + F32(residual + pi_lo))
        else:
            hi, lo = (two_hi, two_lo)
            if positive_x[i]:
                difference = F32(hi - angle[i])
                residual = F32(F32(hi - difference) - angle[i])
                result[i] = F32(difference + F32(residual + lo))
            else:
                total = F32(hi + angle[i])
                residual = F32(F32(hi - total) + angle[i])
                result[i] = F32(total + F32(residual + lo))
    result = np.where(y < 0.0, -result, result)
    return result


def reference_atan(value):
    return mpmath.atan(mpmath.mpf(value))


def reference_asin(value):
    return mpmath.asin(mpmath.mpf(value))


def reference_acos(value):
    return mpmath.acos(mpmath.mpf(value))


def inverse_trig_model_grid(count=4001):
    """Every bucket of the domains, the branch edges and the two ends."""
    grid = np.linspace(-1.0, 1.0, count).astype(np.float32)
    near_one = (1.0 - np.exp(np.linspace(np.log(2.0 ** -28), np.log(0.5), 2000))).astype(np.float32)
    return grid, near_one


def atan2_model_grid(seed=0x8A8, count=1500):
    """Finite pairs across the exponent range, both signs, all four quadrants."""
    rng = np.random.default_rng(seed)
    signs_y = rng.choice([-1.0, 1.0], count)
    signs_x = rng.choice([-1.0, 1.0], count)
    ys = signs_y * np.exp(rng.uniform(np.log(1e-38), np.log(1e38), count))
    xs = signs_x * np.exp(rng.uniform(np.log(1e-38), np.log(1e38), count))
    return ys.astype(np.float32), xs.astype(np.float32)


def fit_inverse_trig(verbose=True):
    """Fit the two polynomials and model the three assembled pipelines."""
    atan_fit = remez_fit(atan_tail, INVERSE_TRIG_ATAN_DEGREE, mpmath.mpf(0),
                         mpmath.mpf(INVERSE_TRIG_ATAN_R_MAX) ** 2, 'atan')
    asin_fit = remez_fit(asin_tail, INVERSE_TRIG_ASIN_DEGREE, mpmath.mpf(0),
                         mpmath.mpf(INVERSE_TRIG_ASIN_R_MAX) ** 2, 'asin')
    atan_coefficients = atan_fit['coefficients']
    asin_coefficients = asin_fit['coefficients']
    constants = inverse_trig_constants()

    grid, near_one = inverse_trig_model_grid()
    positive = np.linspace(0.0, 1.0, 4001).astype(np.float32)
    atan_reference = reference_bits(positive, reference_atan)
    atan_peak, at_atan, total, exact_atan = score(
        atan_pipeline(positive, atan_coefficients, constants), atan_reference)

    asin_reference = reference_bits(positive, reference_asin)
    asin_peak, at_asin, total_asin, exact_asin = score(
        asin_pipeline(positive, asin_coefficients, constants), asin_reference)
    asin_near_reference = reference_bits(near_one, reference_asin)
    near_peak, _, _, _ = score(
        asin_pipeline(near_one, asin_coefficients, constants), asin_near_reference)

    acos_reference = reference_bits(grid, reference_acos)
    acos_peak, at_acos, total_acos, exact_acos = score(
        acos_pipeline(grid, asin_coefficients, constants), acos_reference)
    acos_near_reference = reference_bits(near_one, reference_acos)
    near_acos_peak, _, _, _ = score(
        acos_pipeline(near_one, asin_coefficients, constants), acos_near_reference)

    ys, xs = atan2_model_grid()
    atan2_peak, at_atan2, total_atan2, exact_atan2 = score(
        atan2_pipeline(ys, xs, atan_coefficients, constants),
        reference_bits_pairs(ys, xs))

    if verbose:
        hi2, lo2 = constants['pi_over_two']
        hip, lop = constants['pi']
        hi4, lo4 = constants['pi_over_four']
        print('inverse trig: pi/2 = %r + %r, pi = %r + %r, pi/4 = %r + %r, split %r (0x%08X)'
              % (float(hi2), float(lo2), float(hip), float(lop), float(hi4), float(lo4),
                 float(constants['atan_split']), constants['atan_split_bits']))
        print('atan: model on %d points of [0, 1]: max %d ULP (%d at max), %.2f %% exact'
              % (total, atan_peak, at_atan, 100.0 * exact_atan / total))
        print('asin: model on %d points of [0, 1]: max %d ULP (%d at max), %.2f %% exact; '
              'near 1: %d ULP'
              % (total_asin, asin_peak, at_asin, 100.0 * exact_asin / total_asin, near_peak))
        print('acos: model on %d points of [-1, 1]: max %d ULP (%d at max), %.2f %% exact; '
              'near 1: %d ULP'
              % (total_acos, acos_peak, at_acos, 100.0 * exact_acos / total_acos,
                 near_acos_peak))
        print('atan2: model on %d pairs: max %d ULP (%d at max), %.2f %% exact'
              % (total_atan2, atan2_peak, at_atan2, 100.0 * exact_atan2 / total_atan2))

    constants['atan_saturation_bits'] = atan_saturation_bits()
    if verbose:
        print('atan: saturation 0x%08X (%r)'
              % (constants['atan_saturation_bits'],
                 gr.bits_to_float(constants['atan_saturation_bits'])))

    return {
        'atan': atan_coefficients,
        'asin': asin_coefficients,
        'atan_fit': atan_fit,
        'asin_fit': asin_fit,
        'constants': constants,
        'model_atan': (atan_peak, at_atan, total, 100.0 * exact_atan / total),
        'model_asin': (asin_peak, at_asin, total_asin, 100.0 * exact_asin / total_asin),
        'model_acos': (acos_peak, at_acos, total_acos, 100.0 * exact_acos / total_acos),
        'model_atan2': (atan2_peak, at_atan2, total_atan2, 100.0 * exact_atan2 / total_atan2),
        'model_asin_near_one': near_peak,
        'model_acos_near_one': near_acos_peak,
    }


def reference_bits_pairs(ys, xs):
    """Correctly rounded atan2 for finite pairs, as bit patterns."""
    out = np.empty(len(ys), dtype=np.uint32)
    for i, (y, x) in enumerate(zip(ys, xs)):
        value = mpmath.atan2(mpmath.mpf(float(y)), mpmath.mpf(float(x)))
        out[i] = F32_QNAN if mpmath.isnan(value) else gr.round_to_f32_bits(value)
    return out


def emit_inverse_trig(lines, meta):
    atan_peak, at_atan, atan_total, atan_exact = meta['model_atan']
    asin_peak, at_asin, asin_total, asin_exact = meta['model_asin']
    acos_peak, at_acos, acos_total, acos_exact = meta['model_acos']
    atan2_peak, at_atan2, atan2_total, atan2_exact = meta['model_atan2']
    hi2, lo2 = meta['constants']['pi_over_two']
    hip, lop = meta['constants']['pi']
    hi4, lo4 = meta['constants']['pi_over_four']
    lines.append('/// atan, atan2, asin and acos: the first two-argument golden file, and the')
    lines.append('/// only header where the constant is part of the answer. `atan` runs on')
    lines.append('/// [0, 1] after the reciprocal fold; `atan2` calls the same core on')
    lines.append('/// the ratio min(|y|, |x|) / max(|y|, |x|), in [0, 1], and above')
    lines.append('/// tan(pi/8) the identity')
    lines.append('/// atan(t) = pi/4 + atan((t-1)/(t+1)) brings the argument back below it,')
    lines.append('/// so the polynomial is fitted on |u| <= %g rather than on the whole' %
                 INVERSE_TRIG_ATAN_R_MAX)
    lines.append('/// unit interval. That reduction is what keeps the sum of coefficient')
    lines.append('/// renderings off the last point; fitting [0, 1] directly costs a degree')
    lines.append('/// and measures 3 ULP in the model.')
    lines.append('///')
    lines.append('/// `asin` is split at 0.5, where the derivative still behaves: above it')
    lines.append('/// s = sqrt((1-|x|)/2) brings the polynomial back to [0, 0.5] and the')
    lines.append('/// answer is pi/2 - 2*asin(s). Near 1 the derivative is unbounded, and')
    lines.append('/// this is the form that keeps the *relative* error bounded: the sqrt is')
    lines.append('/// correctly rounded, and the factor of two is exact. `acos` uses the')
    lines.append('/// same s with the complement of the angle, never `pi/2 - asin` near 1,')
    lines.append('/// where that subtraction would cancel.')
    lines.append('///')
    lines.append('/// The constants are hi + lo pairs of floats: an angle near an axis is')
    lines.append('/// the constant minus a correction, and one float32 of pi would put its')
    lines.append('/// own half ULP into every such result. The low word is the float32')
    lines.append('/// residual of the 40-digit value.')
    lines.append('///')
    lines.append('/// Modelled over the assembled pipelines: atan %d ULP on %d points of' %
                 (atan_peak, atan_total))
    lines.append('/// [0, 1] (%.2f %% exactly rounded), asin %d ULP (%.2f %% exactly' %
                 (atan_exact, asin_peak, asin_exact))
    lines.append('/// rounded, %d ULP near 1), acos %d ULP (%.2f %% exactly rounded,'
                 % (meta['model_asin_near_one'], acos_peak, acos_exact))
    lines.append('/// %d ULP near 1), atan2 %d ULP on %d pairs (%.2f %% exactly rounded).'
                 % (meta['model_acos_near_one'], atan2_peak, atan2_total, atan2_exact))
    lines.append('/// The declared bounds are the golden measurement, not these models.')
    lines.append('namespace inverse_trig_coeffs {')
    lines.append('')
    lines.append('// pi/2 = hi + lo, pi = hi + lo, pi/4 = hi + lo')
    lines.append('constexpr float pi_over_two_hi = %s;  // 0x%08X'
                 % (float_literal(hi2), hex_of(hi2)))
    lines.append('constexpr float pi_over_two_lo = %s;  // 0x%08X'
                 % (float_literal(lo2), hex_of(lo2)))
    lines.append('constexpr float pi_hi = %s;  // 0x%08X'
                 % (float_literal(hip), hex_of(hip)))
    lines.append('constexpr float pi_lo = %s;  // 0x%08X'
                 % (float_literal(lop), hex_of(lop)))
    lines.append('constexpr float pi_over_four_hi = %s;  // 0x%08X'
                 % (float_literal(hi4), hex_of(hi4)))
    lines.append('constexpr float pi_over_four_lo = %s;  // 0x%08X'
                 % (float_literal(lo4), hex_of(lo4)))
    lines.append('')
    lines.append('// The same constants rounded once, where only the final value is used.')
    lines.append('constexpr float pi = %s;  // 0x%08X'
                 % (float_literal(F32(float(mpmath.pi))), hex_of(F32(float(mpmath.pi)))))
    lines.append('constexpr float pi_over_four = %s;  // 0x%08X'
                 % (float_literal(meta['constants']['pi_over_four_float']),
                    hex_of(meta['constants']['pi_over_four_float'])))
    lines.append('constexpr float three_pi_over_four = %s;  // 0x%08X'
                 % (float_literal(meta['constants']['three_pi_over_four']),
                    hex_of(meta['constants']['three_pi_over_four'])))
    lines.append('')
    lines.append('// atan(t) = pi/4 + atan((t-1)/(t+1)) above tan(pi/8)')
    lines.append('constexpr float atan_split = %s;  // 0x%08X, tan(pi/8)'
                 % (float_literal(meta['constants']['atan_split']),
                    meta['constants']['atan_split_bits']))
    lines.append('constexpr std::uint32_t atan_split_bits = 0x%08Xu;'
                 % meta['constants']['atan_split_bits'])
    lines.append('// atan(x) rounds to pi/2 from here: the complement guard')
    lines.append('constexpr std::uint32_t atan_saturation_bits = 0x%08Xu;'
                 % meta['constants']['atan_saturation_bits'])
    lines.append('')
    lines.append('// atan(x) = x * P(x^2) on |x| <= %g, degree %d'
                 % (INVERSE_TRIG_ATAN_R_MAX, INVERSE_TRIG_ATAN_DEGREE))
    for index, value in enumerate(meta['atan']):
        lines.append('constexpr float atan_%d = %s;  // 0x%08X'
                     % (index, float_literal(value), hex_of(value)))
    lines.append('')
    lines.append('// asin(x) = x + x*z*S(z) on |x| <= %g, degree %d'
                 % (INVERSE_TRIG_ASIN_R_MAX, INVERSE_TRIG_ASIN_DEGREE))
    for index, value in enumerate(meta['asin']):
        lines.append('constexpr float asin_%d = %s;  // 0x%08X'
                     % (index, float_literal(value), hex_of(value)))
    lines.append('')
    lines.append('}  // namespace inverse_trig_coeffs')
    lines.append('')


# --------------------------------------------------------------------------- #
# cbrt
#
# One polynomial on [1, 8), in the centred variable t = y - 4.5, gives the
# initial estimate for a single Newton step in residual form:
#   q2 = q*q, residual = y - q2*q (one fma), correction = residual/(3*q2),
#   root = q + correction.
# The exponent is split mod 3 on the bits before this, so y is always in [1, 8)
# and the final 2^k scaling is an exact exponent-field move.
# --------------------------------------------------------------------------- #

CBRT_DEGREE = 10
CBRT_CENTER = 4.5
CBRT_LO = -3.5
CBRT_HI = 3.5


def cbrt_target(t):
    """cbrt(t + 4.5): the initial estimate the Newton step refines."""
    return mpmath.cbrt(mpmath.mpf(t) + mpmath.mpf('4.5'))


def cbrt_pipeline(y, coefficients, center):
    """One Newton residual step in float32, as include/ulpgrad/roots.h computes it."""
    y = np.asarray(y, dtype=np.float32)
    t = F32(y - F32(center))
    q = horner(coefficients, t)
    q2 = fma(q, q, F32(0.0))
    residual = fma(-q2, q, y)
    correction = F32(residual / F32(F32(3.0) * q2))
    return F32(q + correction)


def fit_cbrt(verbose=True):
    fit = remez_fit(cbrt_target, CBRT_DEGREE, mpmath.mpf(CBRT_LO), mpmath.mpf(CBRT_HI),
                    'cbrt')
    coefficients = fit['coefficients']
    center = F32(CBRT_CENTER)
    grid = np.linspace(1.0, 8.0, 8001).astype(np.float32)
    reference = reference_bits(grid, mpmath.cbrt)
    peak, at_peak, total, exact = score(
        cbrt_pipeline(grid, coefficients, center), reference)
    if verbose:
        print('cbrt: degree %d centred at %g: model on %d points: max %d ULP (%d at max), '
              '%.2f %% exactly rounded'
              % (CBRT_DEGREE, CBRT_CENTER, total, peak, at_peak, 100.0 * exact / total))
    return {
        'tail': coefficients,
        'fit': fit,
        'center': center,
        'model': (peak, at_peak, total, 100.0 * exact / total),
    }


def emit_cbrt(lines, meta):
    peak, at_peak, total, exact_percent = meta['model']
    lines.append('/// cbrt: exponent mod 3 on the bits, one polynomial on [1, 8) in the')
    lines.append('/// centred variable t = y - 4.5, then one Newton step in residual form')
    lines.append('/// (`residual = y - q2*q` as one fma), the final 2^k scaling an exact')
    lines.append('/// exponent-field move. The polynomial is a Remez fit on a relative-error')
    lines.append('/// metric, degree %d, %d iteration(s), %s, residual %.2e; modelled %d ULP'
                 % (CBRT_DEGREE, meta['fit']['iterations'],
                    'converged' if meta['fit']['converged'] else 'no convergence',
                    meta['fit']['residual'], peak))
    lines.append('/// on %d points of [1, 8) (%.2f %% exactly rounded). The declared bound is'
                 % (total, exact_percent))
    lines.append('/// the golden measurement, not this model.')
    lines.append('namespace cbrt_coeffs {')
    lines.append('')
    lines.append('constexpr float center = %s;  // 0x%08X, 4.5'
                 % (float_literal(meta['center']), hex_of(meta['center'])))
    lines.append('')
    lines.append('// cbrt(y) = P(y - center) on y in [1, 8), degree %d' % CBRT_DEGREE)
    for index, value in enumerate(meta['tail']):
        lines.append('constexpr float c%d = %s;  // 0x%08X'
                     % (index, float_literal(value), hex_of(value)))
    lines.append('')
    lines.append('}  // namespace cbrt_coeffs')
    lines.append('')


# --------------------------------------------------------------------------- #
# block emission
# --------------------------------------------------------------------------- #

# Only the coefficient namespaces (``*_coeffs``): the enclosing
# ``namespace ulpgrad`` / ``namespace detail`` also sit at column zero and would
# otherwise swallow the whole file.
BLOCK_RE = re.compile(
    r'((?:^///[^\n]*\n)*^namespace (\w+_coeffs) \{\n.*?^\}  // namespace \2\n)',
    re.M | re.S,
)

PROVENANCE_HEADER = """// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// Minimax coefficients for the library polynomials. **Generated file.**
///
/// Regenerate with `python experiments/m3_fit/generate_coefficients.py` for the
/// `exp` and `exp2` blocks and with
/// `python experiments/m4_transcendental/generate_coefficients.py` for the rest.
/// Every number below is a float32 rendered from a 40-digit fit, and the bit
/// pattern next to it is what the library actually computes with.
///
/// The `exp` and `exp2` blocks are re-emitted verbatim by both scripts rather
/// than refitted: their measured bounds belong to those exact bit patterns.
///
/// Change a coefficient and the declared ULP bound stops applying: rerun
/// `tools/measure_bounds.cpp` before touching the table it feeds."""


def read_block(path, name):
    """Return the exact source text of a generated block, doc comment included."""
    with open(path, 'r', encoding='ascii') as handle:
        text = handle.read()
    for match in BLOCK_RE.finditer(text):
        if match.group(2) == name:
            return match.group(1)
    raise RuntimeError('%s has no block named %s' % (path, name))


def emit_rsqrt(lines, meta):
    low, high = meta['window']
    lines.append('/// rsqrt: the bit-trick estimate `magic - (bits >> 1)` followed by three')
    lines.append('/// Newton steps in the `y + y*t` form, `t = 0.5 - M*y^2/2`. That form is not')
    lines.append('/// cosmetic: the textbook `y * (1.5 - M*y^2/2)` rounds a quantity that is')
    lines.append('/// already near 1, which costs a whole ULP on the last iteration, while `t` is')
    lines.append('/// near zero when the iterate is accurate, so the rounding costs nothing.')
    lines.append('///')
    lines.append('/// Provenance: `magic` minimises the maximum ULP distance of the whole')
    lines.append('/// three-step pipeline over `M` in `[1, 4)`, searched exhaustively over')
    lines.append('/// `[0x%08X, 0x%08X)` on a 8000-point mantissa grid, then verified on the'
                 % (low, high))
    lines.append('/// complete interval: %d points, max %d ULP, %.2f %% exactly rounded.'
                 % (meta['sweep_points'], meta['sweep_max_ulp'], meta['sweep_exact_pct']))
    lines.append('/// The final `2^-k` scaling is an exact exponent-field move, so the sweep')
    lines.append('/// covers every normal and every subnormal input.')
    lines.append('namespace rsqrt_coeffs {')
    lines.append('')
    lines.append('constexpr std::uint32_t magic = 0x%08Xu;' % meta['magic'])
    lines.append('constexpr int newton_steps = %d;' % meta['steps'])
    lines.append('')
    lines.append('}  // namespace rsqrt_coeffs')
    lines.append('')


def emit_log(lines, meta):
    peak, at_peak, total, exact_percent = meta['model']
    peak2, at_peak2, total2, exact_percent2 = meta['model2']
    peak10, at_peak10, total10, exact_percent10 = meta['model10']
    peak3, at_peak3, total3, exact_percent3 = meta['model1p']
    lines.append('/// log, log2, log1p share one reduction: x = m * 2^e with m in')
    lines.append('/// [sqrt(1/2), sqrt(2)), so `m - 1` is exact by Sterbenz and')
    lines.append('/// s = (m - 1)/(m + 1) lands in [-0.17157, 0.17157]. Then')
    lines.append('/// log(m) = 2 atanh(s) = 2s + 2s*z*R(z) with z = s^2, and the series is')
    lines.append('/// evaluated with its leading 2s kept out of the polynomial: the correction is')
    lines.append('/// O(s^3), so the roundings it pays for are invisible next to 2s.')
    lines.append('///')
    lines.append('/// R is fitted by `experiments/m4_transcendental/generate_coefficients.py`:')
    lines.append('/// Remez exchange on a relative-error metric, %d iteration(s), %s, relative'
                 % (meta['log_fit']['iterations'],
                    'converged' if meta['log_fit']['converged'] else 'no convergence'))
    lines.append('/// residual %.2e at 40 decimal digits, degree %d in z (the series through'
                 % (meta['log_fit']['residual'], LOG_DEGREE))
    lines.append('/// s^9). Modelled over the assembled pipeline on %d points: max %d ULP'
                 % (total, peak))
    lines.append('/// (%.2f %% exactly rounded). The declared bound is the golden measurement,'
                 % exact_percent)
    lines.append('/// not this model.')
    lines.append('///')
    lines.append('/// The denominator of `s` is the one quantity that is silently wrong:')
    lines.append('/// `h = 2 + t` rounds, and `s` is an exact numerator over a rounded')
    lines.append('/// denominator, which the series cannot see because the series is a')
    lines.append('/// function of `s`. Its residual `d_lo = (2 - h) + t` is exact and costs one')
    lines.append('/// two-sum, and `log(m)` pays `-t*d_lo/(2m)` for it. `inv_two_m` is')
    lines.append('/// `1/(2 + 2t)` over the whole reduction interval, degree %d, relative'
                 % INV_TWO_M_DEGREE)
    lines.append('/// residual %.2e: the correction it scales is under 4e-8, so its own'
                 % meta['inv_two_m_fit']['residual'])
    lines.append('/// rounding lands two orders of magnitude below one ULP of the result.')
    lines.append('namespace log_coeffs {')
    lines.append('')
    for index, value in enumerate(meta['tail']):
        lines.append('constexpr float r%d = %s;  // 0x%08X'
                     % (index, float_literal(value), hex_of(value)))
    lines.append('')
    for index, value in enumerate(meta['inv_two_m']):
        lines.append('constexpr float inv_two_m_%d = %s;  // 0x%08X'
                     % (index, float_literal(value), hex_of(value)))
    lines.append('')
    lines.append('constexpr float ln2_hi = %s;  // 0x%08X, 12 significand bits'
                 % (float_literal(meta['ln2_hi']), hex_of(meta['ln2_hi'])))
    lines.append('constexpr float ln2_lo = %s;  // 0x%08X'
                 % (float_literal(meta['ln2_lo']), hex_of(meta['ln2_lo'])))
    lines.append('constexpr float series_max = %s;  // 0x%08X, sqrt(2) - 1'
                 % (float_literal(meta['series_max']), hex_of(meta['series_max'])))
    lines.append('')
    lines.append('}  // namespace log_coeffs')
    lines.append('')
    lines.append('/// log2: the same series with log2(e) instead of 1 in front of the leading')
    lines.append('/// term, fitted separately rather than obtained by scaling a float. R2 is a')
    lines.append('/// Remez fit on the same interval, relative residual %.2e, and the pipeline'
                 % meta['log2_fit']['residual'])
    lines.append('/// models %d ULP on %d points (%.2f %% exactly rounded).'
                 % (peak2, total2, exact_percent2))
    lines.append('namespace log2_coeffs {')
    lines.append('')
    for index, value in enumerate(meta['tail2']):
        lines.append('constexpr float r%d = %s;  // 0x%08X'
                     % (index, float_literal(value), hex_of(value)))
    lines.append('')
    lines.append('constexpr float log2_e = %s;  // 0x%08X'
                 % (float_literal(meta['log2_e']), hex_of(meta['log2_e'])))
    lines.append('')
    lines.append('}  // namespace log2_coeffs')
    lines.append('')
    lines.append('/// log10: the same series with log10(e) instead of 1 in front of the')
    lines.append('/// leading term, fitted separately. The leading product keeps its residual')
    lines.append('/// through log10(e) hi+lo; the exponent term uses log10(2) split with 12')
    lines.append('/// significand bits so e*log10_2_hi is exact for every |e| <= 149. R10 is')
    lines.append('/// a Remez fit on the same interval, relative residual %.2e, and the'
                 % meta['log10_fit']['residual'])
    lines.append('/// pipeline models %d ULP on %d points (%.2f %% exactly rounded).'
                 % (peak10, total10, exact_percent10))
    lines.append('namespace log10_coeffs {')
    lines.append('')
    for index, value in enumerate(meta['tail10']):
        lines.append('constexpr float r%d = %s;  // 0x%08X'
                     % (index, float_literal(value), hex_of(value)))
    lines.append('')
    log10_e_hi, log10_e_lo = meta['log10_e']
    log10_2_hi, log10_2_lo = meta['log10_2']
    lines.append('constexpr float log10_e_hi = %s;  // 0x%08X'
                 % (float_literal(log10_e_hi), hex_of(log10_e_hi)))
    lines.append('constexpr float log10_e_lo = %s;  // 0x%08X'
                 % (float_literal(log10_e_lo), hex_of(log10_e_lo)))
    lines.append('constexpr float log10_2_hi = %s;  // 0x%08X, 12 significand bits'
                 % (float_literal(log10_2_hi), hex_of(log10_2_hi)))
    lines.append('constexpr float log10_2_lo = %s;  // 0x%08X'
                 % (float_literal(log10_2_lo), hex_of(log10_2_lo)))
    lines.append('')
    lines.append('}  // namespace log10_coeffs')
    lines.append('')
    lines.append('/// log1p: the same coefficients as log, which is why the header shares them')
    lines.append('/// instead of fitting a second series. The short branch covers')
    lines.append('/// |x| <= series_max, where s = x/(2+x) keeps |s| inside the fitted interval;')
    lines.append('/// modelled %d ULP on %d points (%.2f %% exactly rounded).'
                 % (peak3, total3, exact_percent3))
    lines.append('')


def emit_tanh(lines, meta):
    peak, at_peak, total, exact_percent = meta['model']
    lines.append('/// tanh: two branches, both with generated constants.')
    lines.append('///')
    lines.append('/// Below poly_max the function is an odd polynomial,')
    lines.append('/// tanh(x) = x + x^3*R(x^2): the leading x is exact and the correction is at')
    lines.append('/// most 12 % of the result, so the roundings R pays for are invisible. R is a')
    lines.append('/// Remez fit on y = x^2 in [0, poly_max^2], %d iteration(s), %s, relative'
                 % (meta['fit']['iterations'],
                    'converged' if meta['fit']['converged'] else 'no convergence'))
    lines.append('/// residual %.2e at 40 decimal digits, degree %d.'
                 % (meta['fit']['residual'], TANH_DEGREE))
    lines.append('///')
    lines.append('/// Above it, tanh(x) = (u-1)/(u+1) with u = 2^(x*two_log2_e); the argument is')
    lines.append('/// a single product, because folding `2` into the constant of `log2(e) is one')
    lines.append('/// rounding instead of two. `saturation` is the smallest float32 whose')
    lines.append('/// correctly rounded tanh is 1.0, found by bisection over the bit patterns;')
    lines.append('/// past it the answer is a sign, not an approximation.')
    lines.append('///')
    lines.append('/// Modelled over the assembled pipeline on %d points: max %d ULP (%.2f %%'
                 % (total, peak, exact_percent))
    lines.append('/// exactly rounded). The declared bound is the golden measurement.')
    lines.append('namespace tanh_coeffs {')
    lines.append('')
    for index, value in enumerate(meta['tail']):
        lines.append('constexpr float r%d = %s;  // 0x%08X'
                     % (index, float_literal(value), hex_of(value)))
    lines.append('')
    lines.append('constexpr float two_log2_e = %s;  // 0x%08X, 2*log2(e)'
                 % (float_literal(meta['two_log2_e']), hex_of(meta['two_log2_e'])))
    lines.append('constexpr float poly_max = %s;  // 0x%08X'
                 % (float_literal(meta['poly_max']), hex_of(meta['poly_max'])))
    lines.append('constexpr float saturation = %s;  // 0x%08X'
                 % (float_literal(gr.bits_to_float(meta['saturation'])), meta['saturation']))
    lines.append('')
    lines.append('}  // namespace tanh_coeffs')
    lines.append('')


def fit_gelu(verbose=True):
    """A and B as exact hi+lo float pairs, derived from the formula at 40 digits."""
    a = 2 * mpmath.sqrt(2 / mpmath.pi)
    b = mpmath.mpf('0.044715')
    a_hi = F32(float(a))
    b_hi = F32(float(b))
    a_lo = F32(float(a - mpmath.mpf(float(a_hi))))
    b_lo = F32(float(b - mpmath.mpf(float(b_hi))))
    meta = {
        'a_hi': a_hi,
        'a_lo': a_lo,
        'b_hi': b_hi,
        'b_lo': b_lo,
        'residual_a': float(a - mpmath.mpf(float(a_hi)) - mpmath.mpf(float(a_lo))),
        'residual_b': float(b - mpmath.mpf(float(b_hi)) - mpmath.mpf(float(b_lo))),
    }
    if verbose:
        print('gelu: A = %s -> %r + %r, B = %s -> %r + %r, residuals %.1e / %.1e'
              % (mpmath.nstr(a, 18), float(a_hi), float(a_lo), mpmath.nstr(b, 18),
                 float(b_hi), float(b_lo), meta['residual_a'], meta['residual_b']))
    return meta


def emit_gelu(lines, meta):
    lines.append('/// gelu_tanh: the two constants of the tanh approximation,')
    lines.append('/// t = 2*sqrt(2/pi)*x*(1 + 0.044715*x^2), as exact hi+lo pairs.')
    lines.append('///')
    lines.append('/// Nothing is fitted here. The golden reference is the formula with the')
    lines.append('/// exact constants, and one float32 each would leave an absolute error of')
    lines.append('/// |t|*2^-24 in the argument. The negative tail turns that into the same')
    lines.append('/// relative error of the result (dg/g = (1-sigma)*dt, and 1-sigma is 1),')
    lines.append('/// which measures over a hundred ULP at |t| ~ 88. The pair keeps t to')
    lines.append('/// 2^-40 relative; the hi+lo residual of A is %.0e and of B is %.0e.'
                 % (meta['residual_a'], meta['residual_b']))
    lines.append('///')
    lines.append('/// Both are the correctly rounded high word plus the float32 residual of')
    lines.append('/// the 40-digit value, so a reader can check them against the formula.')
    lines.append('namespace gelu_coeffs {')
    lines.append('')
    lines.append('constexpr float a_hi = %s;  // 0x%08X, 2*sqrt(2/pi)'
                 % (float_literal(meta['a_hi']), hex_of(meta['a_hi'])))
    lines.append('constexpr float a_lo = %s;  // 0x%08X, A - a_hi'
                 % (float_literal(meta['a_lo']), hex_of(meta['a_lo'])))
    lines.append('constexpr float b_hi = %s;  // 0x%08X, 0.044715'
                 % (float_literal(meta['b_hi']), hex_of(meta['b_hi'])))
    lines.append('constexpr float b_lo = %s;  // 0x%08X, B - b_hi'
                 % (float_literal(meta['b_lo']), hex_of(meta['b_lo'])))
    lines.append('')
    lines.append('}  // namespace gelu_coeffs')
    lines.append('')


def emit(path, blocks):
    """Re-emit the file: preserved blocks first, generated ones after them."""
    lines = PROVENANCE_HEADER.split('\n')
    lines.append('')
    lines.append('namespace ulpgrad {')
    lines.append('namespace detail {')
    lines.append('')
    body = []
    for text in blocks:
        body.append(text.rstrip('\n'))
    lines.append('\n\n'.join(body))
    lines.append('')
    lines.append('}  // namespace detail')
    lines.append('}  // namespace ulpgrad')
    lines.append('')
    text = '\n'.join(lines)
    text = text.replace('#pragma once\n\n', '#pragma once\n\n#include <cstdint>\n\n', 1)
    with open(path, 'w', encoding='ascii', newline='\n') as handle:
        handle.write(text)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=OUT_PATH)
    parser.add_argument('--sections', default='rsqrt,log,tanh,gelu,erf,trig,inverse_trig,cbrt',
                        help='comma-separated subset of rsqrt, log, tanh, gelu, erf, trig, '
                             'inverse_trig, cbrt')
    args = parser.parse_args(argv)

    mpmath.mp.dps = MP_DPS
    wanted = [name.strip() for name in args.sections.split(',') if name.strip()]

    preserved = [read_block(args.out, 'exp_coeffs'), read_block(args.out, 'exp2_coeffs')]
    generated = []

    if 'rsqrt' in wanted:
        meta = fit_rsqrt()
        block = []
        emit_rsqrt(block, meta)
        generated.append('\n'.join(block))

    if 'log' in wanted:
        meta = fit_log()
        block = []
        emit_log(block, meta)
        generated.append('\n'.join(block))

    if 'tanh' in wanted:
        meta = fit_tanh()
        block = []
        emit_tanh(block, meta)
        generated.append('\n'.join(block))

    if 'gelu' in wanted:
        meta = fit_gelu()
        block = []
        emit_gelu(block, meta)
        generated.append('\n'.join(block))

    if 'erf' in wanted:
        meta = fit_erf()
        block = []
        emit_erf(block, meta)
        generated.append('\n'.join(block))

    if 'trig' in wanted:
        meta = fit_trig()
        block = []
        emit_trig(block, meta)
        generated.append('\n'.join(block))

    if 'inverse_trig' in wanted:
        meta = fit_inverse_trig()
        block = []
        emit_inverse_trig(block, meta)
        generated.append('\n'.join(block))

    if 'cbrt' in wanted:
        meta = fit_cbrt()
        block = []
        emit_cbrt(block, meta)
        generated.append('\n'.join(block))

    emit(args.out, preserved + generated)
    print('wrote %s' % os.path.relpath(args.out, REPO))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
