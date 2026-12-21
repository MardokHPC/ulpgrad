#!/usr/bin/env python3
"""Coefficients and thresholds for the fp64 line, and a design-time ULP check.

Writes ``include/ulpgrad/fp64/detail/coefficients64.h``: every constant the headers
of ``ulpgrad::fp64`` compute with, generated from an mpmath fit at ``--dps`` digits
and printed next to the binary64 pattern it lands on. The same script emulates the
headers operation by operation in exact arithmetic rounded to binary64, so the
design (degree, reduction, correction) is checked before a C++ compiler sees it;
the *declared* bound is still the one the C++ measurement writes, never this
estimate.

The fits:

  exp    S(r) = expm1(r)/r on [-ln2/2, ln2/2], degree 12. ``exp(r) = 1 + r*S(r)``
         as one fma, so the leading term never picks up a rounding of its own.
  log    R(z) = (atanh(s)/s - 1)/z on [0, smax^2], degree 9, with s the atanh
         argument of the reduction. ``ln(m) = 2s + 2s*z*R(z)``.
  log2   R2(z) = (log2(m)/(2s) - log2(e))/z on the same interval, degree 9.
  log10  R10(z) = (log10(m)/(2s) - log10(e))/z on the same interval, degree 9.
  cbrt   cbrt(y) on [1, 8) in the centred variable t = y - 4.5, degree 26.

Plus the split constants: ``ln2`` (33-bit hi), ``log2(e)``, ``log10(e)`` and
``log10(2)`` (42-bit hi, so e*hi is exact), all with an exact lo, and the rsqrt
bit-trick magic and Newton step count.

Thresholds are bisected, not remembered: the smallest argument whose rounded
``exp`` overflows and the largest whose rounded ``exp`` underflows to zero are
searched for on the bit patterns, where ``exp`` is monotone.

Run from the repository root::

    python experiments/m10_fp64/generate_coefficients64.py
    python experiments/m10_fp64/generate_coefficients64.py --simulate
"""

import argparse
import os
import struct
import sys
import time

import mpmath

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, 'experiments', 'm0_exp'))

import gen_reference as gr  # noqa: E402  (path has to be set first)

HEADER_PATH = os.path.join(REPO, 'include', 'ulpgrad', 'fp64', 'detail', 'coefficients64.h')

DEFAULT_DPS = 60
EXP_DEGREE = 12
LOG_DEGREE = 9
CBRT_DEGREE = 26
RSQRT_MAGIC = 0x5FE6EB50C7B537A9
RSQRT_STEPS = 4


# --------------------------------------------------------------------------- #
# binary64 arithmetic on exact values, used by the emulator
# --------------------------------------------------------------------------- #


def to_double(value):
    """Round an exact mpf to the nearest binary64, returning the exact value.

    Goes through the committed rounding routine rather than ``float()``: the
    emulator is only worth reading if the rounding it applies is the reviewed one.
    """
    return mpmath.mpf(gr.bits_to_float64(gr.round_to_f64_bits(value)))


def add(a, b):
    return to_double(a + b)


def sub(a, b):
    return to_double(a - b)


def mul(a, b):
    return to_double(a * b)


def div(a, b):
    return to_double(a / b)


def fma(a, b, c):
    return to_double(a * b + c)


def neg(a):
    return to_double(-a)


def rint(value):
    """Nearest integer, ties to even, as an exact mpf."""
    return mpmath.mpf(mpmath.nint(value))


def bits_of(value):
    return gr.float64_to_bits(gr.bits_to_float64(gr.round_to_f64_bits(value)))


def hex_of(value):
    return '0x%016X' % bits_of(value)


def value_and_hex(value):
    """The shortest decimal that round-trips, and the bit pattern it lands on."""
    exact = mpmath.mpf(gr.bits_to_float64(gr.round_to_f64_bits(value)))
    text = repr(float(exact))
    if text == 'inf':
        text = 'infinity'
    return text, '0x%016X' % gr.float64_to_bits(float(exact))


def render(value):
    text, pattern = value_and_hex(value)
    return '%s  // %s' % (text, pattern)


def declaration(prefix, value):
    text, pattern = value_and_hex(value)
    return '%s = %s;  // %s' % (prefix, text, pattern)


# --------------------------------------------------------------------------- #
# the constants
# --------------------------------------------------------------------------- #


def split_ln2():
    """ln2 as a 33-bit hi and an exact lo: k*hi is exact for every |k| <= 1024.

    The mantissa of ``hi`` keeps 53 - 20 = 33 bits, so an 11-bit ``k`` times it
    fits in 53 bits with room to spare, and the reduction ``x - k*hi`` is exact by
    Sterbenz for the arguments that reach it.
    """
    mpmath.mp.dps = 80
    ln2 = mpmath.log(2)
    hi_bits = gr.round_to_f64_bits(ln2) & ~((1 << 20) - 1)
    hi = mpmath.mpf(gr.bits_to_float64(hi_bits))
    return hi, ln2 - hi


def fit_exp_s(dps):
    """S(r) = expm1(r)/r on [-ln2/2, ln2/2], degree EXP_DEGREE."""
    half = mpmath.log(2) / 2

    def f(r):
        if r == 0:
            return mpmath.mpf(1)
        return mpmath.expm1(r) / r

    with mpmath.workdps(dps):
        coefficients = mpmath.chebyfit(f, (-half, half), EXP_DEGREE + 1)
    return [mpmath.mpf(c) for c in coefficients]  # highest power first


def fit_log_r(dps):
    """R(z) = (atanh(s)/s - 1)/z, z = s^2, s in the reduction's range."""
    t_max = mpmath.sqrt(2) - 1
    s_max = t_max / (2 + t_max)
    z_max = s_max * s_max

    def f(z):
        if z == 0:
            return mpmath.mpf(1) / 3
        s = mpmath.sqrt(z)
        return (mpmath.atanh(s) / s - 1) / z

    with mpmath.workdps(dps):
        coefficients = mpmath.chebyfit(f, (mpmath.mpf(0), z_max), LOG_DEGREE + 1)
    return [mpmath.mpf(c) for c in coefficients]


def fit_log2_r(dps):
    """R2(z) = (log2(m)/(2s) - log2(e))/z, the log2 tail after its leading term."""
    t_max = mpmath.sqrt(2) - 1
    s_max = t_max / (2 + t_max)
    z_max = s_max * s_max
    log2_e = 1 / mpmath.log(2)

    def f(z):
        if z == 0:
            return log2_e / 3
        s = mpmath.sqrt(z)
        value = mpmath.log((1 + s) / (1 - s)) / (2 * s) / mpmath.log(2)
        return (value - log2_e) / z

    with mpmath.workdps(dps):
        coefficients = mpmath.chebyfit(f, (mpmath.mpf(0), z_max), LOG_DEGREE + 1)
    return [mpmath.mpf(c) for c in coefficients]


def fit_log10_r(dps):
    """R10(z) = (log10(m)/(2s) - log10(e))/z, the log10 tail after its leading term."""
    t_max = mpmath.sqrt(2) - 1
    s_max = t_max / (2 + t_max)
    z_max = s_max * s_max
    log10_e = 1 / mpmath.log(10)

    def f(z):
        if z == 0:
            return log10_e / 3
        s = mpmath.sqrt(z)
        value = mpmath.log((1 + s) / (1 - s)) / (2 * s) / mpmath.log(10)
        return (value - log10_e) / z

    with mpmath.workdps(dps):
        coefficients = mpmath.chebyfit(f, (mpmath.mpf(0), z_max), LOG_DEGREE + 1)
    return [mpmath.mpf(c) for c in coefficients]


def fit_cbrt(dps):
    """cbrt(y) on y in [1, 8) in the centred variable t = y - 4.5, degree CBRT_DEGREE."""
    center = mpmath.mpf('4.5')

    def f(t):
        return mpmath.cbrt(t + center)

    with mpmath.workdps(dps):
        coefficients = mpmath.chebyfit(f, (mpmath.mpf('-3.5'), mpmath.mpf('3.5')),
                                       CBRT_DEGREE + 1)
    return [mpmath.mpf(c) for c in coefficients]


def split_constant(value, keep_bits=53):
    """Split a constant into a hi with `keep_bits` significand bits and a double lo."""
    bits = gr.round_to_f64_bits(value)
    clear = 53 - keep_bits
    if clear > 0:
        bits &= ~((1 << clear) - 1)
    hi = mpmath.mpf(gr.bits_to_float64(bits))
    return to_double(hi), to_double(value - hi)


def exp_overflow_bits():
    """Smallest pattern whose correctly rounded exp is +inf (exp is monotone)."""
    def overflows(bits):
        value = mpmath.exp(mpmath.mpf(gr.bits_to_float64(bits)))
        return gr.round_to_f64_bits(value) == gr.F64_INF

    return gr._bisect_bits(0x40862E42FEFA39EF, 0x4086300000000000, overflows)  # 709.78.. 710


def exp_underflow_bits():
    """Largest pattern whose correctly rounded exp is +0."""
    def vanishes(bits):
        value = mpmath.exp(mpmath.mpf(gr.bits_to_float64(bits)))
        return gr.round_to_f64_bits(value) == 0

    # Negative arguments: the raw pattern grows as the value falls, so the
    # predicate is monotone in the bits and the first match is the largest one.
    return gr._bisect_bits(0xC0874910D52D3052, 0xC087500000000000, vanishes)  # -745.133 .. -746


def sqrt2_fraction():
    """floor((sqrt2 - 1) * 2**52): the reduction keeps m in [sqrt(1/2), sqrt(2))."""
    mpmath.mp.dps = 60
    return int(mpmath.floor((mpmath.sqrt(2) - 1) * mpmath.mpf(2) ** 52))


# --------------------------------------------------------------------------- #
# the emulator: the headers' algorithm, one operation at a time
# --------------------------------------------------------------------------- #


class Constants:
    def __init__(self, dps):
        mpmath.mp.dps = dps
        # Ascending powers, c0 = the constant term: the order the headers name the
        # constants in, and the order the float32 table already uses.
        self.exp_s = [to_double(c) for c in reversed(fit_exp_s(dps))]
        self.log_r = [to_double(c) for c in reversed(fit_log_r(dps))]
        self.log2_r = [to_double(c) for c in reversed(fit_log2_r(dps))]
        self.log10_r = [to_double(c) for c in reversed(fit_log10_r(dps))]
        self.cbrt_s = [to_double(c) for c in reversed(fit_cbrt(dps))]
        self.ln2_hi, self.ln2_lo = split_ln2()
        self.ln2_hi = to_double(self.ln2_hi)
        self.ln2_lo = to_double(self.ln2_lo)
        self.inv_ln2 = to_double(1 / mpmath.log(2))
        self.log2_e_hi, self.log2_e_lo = split_constant(1 / mpmath.log(2))
        self.log10_e_hi, self.log10_e_lo = split_constant(1 / mpmath.log(10))
        self.log10_2_hi, self.log10_2_lo = split_constant(
            mpmath.log(2) / mpmath.log(10), 42)
        self.cbrt_center = to_double(mpmath.mpf('4.5'))
        self.rsqrt_magic = RSQRT_MAGIC
        self.rsqrt_steps = RSQRT_STEPS
        self.overflow = mpmath.mpf(gr.bits_to_float64(exp_overflow_bits()))
        self.underflow = mpmath.mpf(gr.bits_to_float64(exp_underflow_bits()))
        self.sqrt2_fraction = sqrt2_fraction()


def horner(coefficients, x):
    """Sum coefficients[i] * x^i for i ascending, the way the headers evaluate it."""
    value = coefficients[-1]
    for c in reversed(coefficients[:-1]):
        value = fma(value, x, c)
    return value


def scale_by_pow2(value, k):
    """y * 2^k with one rounding: exact for a normal result, rounded below it."""
    return to_double(value * mpmath.mpf(2) ** k)


def emulated_exp(c, x):
    x = to_double(x)
    k = rint(mul(x, c.inv_ln2))
    r = fma(neg(k), c.ln2_hi, x)
    r = fma(neg(k), c.ln2_lo, r)
    p = horner(c.exp_s, r)
    y = fma(r, p, mpmath.mpf(1))
    return scale_by_pow2(y, int(k))


def log_reduction(c, bits):
    """m * 2^exponent in [sqrt(1/2), sqrt(2)), as the log headers compute it."""
    fraction = bits & 0x000FFFFFFFFFFFFF
    if (bits >> 52) == 0:  # subnormal: renormalise on the bits
        width = fraction.bit_length()
        fraction = (bits << (53 - width)) & 0x000FFFFFFFFFFFFF
        exponent = width - 1075
    else:
        exponent = (bits >> 52) - 1023
    if fraction > c.sqrt2_fraction:
        exponent += 1
        mantissa = gr.bits_to_float64((1022 << 52) | fraction)
    else:
        mantissa = gr.bits_to_float64((1023 << 52) | fraction)
    return exponent, mpmath.mpf(mantissa)


def log_tail(coefficients, mantissa):
    """2s, series and correction of the atanh evaluation, as the log headers compute them."""
    t = sub(mantissa, mpmath.mpf(1))
    h = add(mpmath.mpf(2), t)
    d = add(sub(mpmath.mpf(2), h), t)
    s = div(t, h)
    residual = fma(s, h, neg(t))
    z = fma(s, s, mpmath.mpf(0))
    p = horner(coefficients, z)
    two_s = add(s, s)
    series = fma(mul(two_s, z), p, mpmath.mpf(0))
    correction = neg(div(mul(mpmath.mpf(2), add(residual, div(fma(t, d, mpmath.mpf(0)), h))), h))
    return two_s, series, correction


def emulated_log(c, x):
    x = to_double(x)
    exponent, mantissa = log_reduction(c, bits_of(x))
    two_s, series, correction = log_tail(c.log_r, mantissa)
    log_m = add(two_s, add(series, correction))
    shift = mul(mpmath.mpf(exponent), c.ln2_lo)
    small = add(log_m, shift)
    return fma(mpmath.mpf(exponent), c.ln2_hi, small)


def emulated_log2(c, x):
    x = to_double(x)
    exponent, mantissa = log_reduction(c, bits_of(x))
    two_s, series, correction = log_tail(c.log2_r, mantissa)
    leading = fma(two_s, c.log2_e_hi, mpmath.mpf(0))
    leading_residual = add(fma(two_s, c.log2_e_hi, neg(leading)),
                           fma(two_s, c.log2_e_lo, mpmath.mpf(0)))
    correction_scaled = fma(correction, c.log2_e_hi, mpmath.mpf(0))
    log_m = add(leading, add(leading_residual, add(series, correction_scaled)))
    return add(mpmath.mpf(exponent), log_m)


def emulated_log10(c, x):
    x = to_double(x)
    exponent, mantissa = log_reduction(c, bits_of(x))
    two_s, series, correction = log_tail(c.log10_r, mantissa)
    leading = fma(two_s, c.log10_e_hi, mpmath.mpf(0))
    leading_residual = add(fma(two_s, c.log10_e_hi, neg(leading)),
                           fma(two_s, c.log10_e_lo, mpmath.mpf(0)))
    correction_scaled = fma(correction, c.log10_e_hi, mpmath.mpf(0))
    log_m = add(leading, add(leading_residual, add(series, correction_scaled)))
    shift = fma(mpmath.mpf(exponent), c.log10_2_lo, mpmath.mpf(0))
    return fma(mpmath.mpf(exponent), c.log10_2_hi, add(log_m, shift))


def emulated_sqrt(c, x):
    x = to_double(x)
    magnitude = bits_of(x) & 0x7FFFFFFFFFFFFFFF
    fraction = magnitude & 0x000FFFFFFFFFFFFF
    if magnitude < 0x0010000000000000:
        shift = 53 - fraction.bit_length()
        fraction = (magnitude << shift) & 0x000FFFFFFFFFFFFF
        exponent = -1022 - shift
    else:
        exponent = (magnitude >> 52) - 1023
    odd = exponent & 1
    half = (exponent - odd) // 2
    mantissa = mpmath.mpf(gr.bits_to_float64(((1023 + odd) << 52) | fraction))
    return scale_by_pow2(to_double(mpmath.sqrt(mantissa)), half)


def emulated_rsqrt(c, x):
    x = to_double(x)
    magnitude = bits_of(x) & 0x7FFFFFFFFFFFFFFF
    fraction = magnitude & 0x000FFFFFFFFFFFFF
    if magnitude < 0x0010000000000000:
        width = fraction.bit_length()
        fraction = (magnitude << (53 - width)) & 0x000FFFFFFFFFFFFF
        exponent = width - 1075
    else:
        exponent = (magnitude >> 52) - 1023
    odd = exponent & 1
    half_exponent = (exponent - odd) // 2
    m_bits = ((1023 + odd) << 52) | fraction
    m = mpmath.mpf(gr.bits_to_float64(m_bits))
    half = mul(mpmath.mpf('0.5'), m)
    y = mpmath.mpf(gr.bits_to_float64(c.rsqrt_magic - (m_bits >> 1)))
    for _ in range(c.rsqrt_steps):
        square = fma(y, y, mpmath.mpf(0))
        correction = fma(neg(half), square, mpmath.mpf('0.5'))
        y = fma(y, correction, y)
    return scale_by_pow2(y, -half_exponent)


def emulated_cbrt(c, x):
    x = to_double(x)
    bits = bits_of(x)
    sign = bits & 0x8000000000000000
    magnitude = bits & 0x7FFFFFFFFFFFFFFF
    fraction = magnitude & 0x000FFFFFFFFFFFFF
    if magnitude < 0x0010000000000000:
        width = fraction.bit_length()
        fraction = (magnitude << (53 - width)) & 0x000FFFFFFFFFFFFF
        exponent = width - 1075
    else:
        exponent = (magnitude >> 52) - 1023
    k = int(exponent / 3)  # C++ integer division truncates toward zero
    r = exponent - 3 * k
    if r < 0:
        r += 3
        k -= 1
    m_bits = ((1023 + r) << 52) | fraction
    y = mpmath.mpf(gr.bits_to_float64(m_bits))
    t = sub(y, c.cbrt_center)
    q = horner(c.cbrt_s, t)
    square = fma(q, q, mpmath.mpf(0))
    residual = fma(neg(square), q, y)
    root = add(q, div(residual, mul(mpmath.mpf(3), square)))
    out = bits_of(scale_by_pow2(root, k))
    return mpmath.mpf(gr.bits_to_float64(out | sign))


def monotone_key(bits):
    magnitude = bits & 0x7FFFFFFFFFFFFFFF
    if bits & 0x8000000000000000:
        return 0x7FF0000000000000 - magnitude
    return 0x7FF0000000000000 + bits


def ulp_distance(a, b):
    return abs(monotone_key(bits_of(a)) - monotone_key(bits_of(b)))


def reference_exp(x):
    return mpmath.exp(x)


def reference_log(x):
    return mpmath.log(x)


def reference_log2(x):
    return mpmath.log(x) / mpmath.log(2)


def reference_log10(x):
    return mpmath.log(x) / mpmath.log(10)


def reference_sqrt(x):
    return mpmath.sqrt(x)


def reference_rsqrt(x):
    return 1 / mpmath.sqrt(x)


def reference_cbrt(x):
    return mpmath.cbrt(x) if x >= 0 else -mpmath.cbrt(-x)


EXPERIMENTS = {
    'exp': (emulated_exp, reference_exp),
    'log': (emulated_log, reference_log),
    'log2': (emulated_log2, reference_log2),
    'log10': (emulated_log10, reference_log10),
    'sqrt': (emulated_sqrt, reference_sqrt),
    'rsqrt': (emulated_rsqrt, reference_rsqrt),
    'cbrt': (emulated_cbrt, reference_cbrt),
}


def simulate(c, samples, label):
    emulator, reference = EXPERIMENTS[label]
    worst = 0
    worst_at = None
    start = time.perf_counter()
    points = 0
    for x in samples:
        exact_argument = to_double(x)
        bits = bits_of(exact_argument)
        # The emulator covers the finite branch only: NaN, infinities and the
        # arguments outside the domain are early returns in the header, and the
        # C++ suites own them.
        if gr.is_nan_bits64(bits) or gr.is_inf_bits64(bits) or bits == 0:
            continue
        negative = (bits & 0x8000000000000000) != 0
        if negative and label in ('log', 'log2', 'log10', 'sqrt', 'rsqrt'):
            continue
        got = emulator(c, exact_argument)
        expected = to_double(reference(exact_argument))
        distance = ulp_distance(got, expected)
        points += 1
        if distance > worst:
            worst = distance
            worst_at = x
    elapsed = time.perf_counter() - start
    worst_text = hex_of(worst_at) if worst_at is not None else '-'
    print('  %-5s %6d points  max %2d ulp  worst %s  (%.1f s)'
          % (label, points, worst, worst_text, elapsed))
    return worst


def design_samples(name, count):
    """A quick stratified sample: the emulator is a design check, not the measurement."""
    mpmath.mp.dps = 60
    samples = []
    if name == 'exp':
        for i in range(count):
            # log-uniform over the whole finite range, both signs
            exponent = -745.0 + (710.0 + 745.0) * (i / (count - 1))
            samples.append(mpmath.mpf(exponent))
        # around the reduction boundaries and the two thresholds
        for k in range(-1070, 1030, 7):
            samples.append(k * mpmath.log(2))
            samples.append((k + mpmath.mpf('0.5')) * mpmath.log(2))
        for edge in (c_overflow(), c_underflow()):
            samples.append(edge)
            samples.append(mpmath.mpf(gr.bits_to_float64(bits_of(edge) ^ 1)))
            samples.append(mpmath.mpf(gr.bits_to_float64(bits_of(edge) ^ 2)))
        return samples
    for i in range(count):
        # log-uniform from the smallest subnormal to the largest finite
        exponent = -1074 + (1024 + 1074) * (i / (count - 1))
        samples.append(mpmath.mpf(2) ** mpmath.mpf(exponent))
    samples += [mpmath.mpf(1), mpmath.mpf('0.9999999999999999'),
                mpmath.mpf('1.0000000000000002'), mpmath.mpf(2), mpmath.mpf('0.5')]
    for k in range(-1074, 1023, 3):
        samples.append(mpmath.mpf(2) ** k)
        samples.append(mpmath.mpf(2) ** k * (mpmath.sqrt(2) - 1))
        samples.append(mpmath.mpf(2) ** k * (1 - mpmath.mpf(2) ** -52))
    if name == 'cbrt':
        samples += [-value for value in samples]
    return samples


def c_overflow():
    return mpmath.mpf(gr.bits_to_float64(exp_overflow_bits()))


def c_underflow():
    return mpmath.mpf(gr.bits_to_float64(exp_underflow_bits()))


# --------------------------------------------------------------------------- #
# the header
# --------------------------------------------------------------------------- #


def emit(c, path):
    lines = []
    lines.append('// SPDX-License-Identifier: MIT')
    lines.append('#pragma once')
    lines.append('')
    lines.append('#include <cstdint>')
    lines.append('')
    lines.append('// Coefficients and thresholds of the fp64 line. **Generated file.**')
    lines.append('// Regenerate with `python experiments/m10_fp64/generate_coefficients64.py`;')
    lines.append('// the number next to each constant is the binary64 pattern the library')
    lines.append('// computes with, and the polynomial is a chebyfit of the exact function,')
    lines.append('// never a hand-typed truncation of a series.')
    lines.append('//')
    lines.append('// Change a constant and the declared ULP bound stops applying: rerun')
    lines.append('// `tools/measure_bounds_fp64.cpp` before touching the table it feeds.')
    lines.append('')
    lines.append('namespace ulpgrad {')
    lines.append('namespace fp64 {')
    lines.append('namespace detail {')
    lines.append('')
    lines.append('namespace exp_coeffs {')
    lines.append('')
    for index, coefficient in enumerate(c.exp_s):
        lines.append(declaration('constexpr double c%d' % index, coefficient))
    lines.append('')
    lines.append(declaration('constexpr double inv_ln2', c.inv_ln2))
    lines.append(declaration('constexpr double ln2_hi', c.ln2_hi))
    lines.append(declaration('constexpr double ln2_lo', c.ln2_lo))
    lines.append(declaration('constexpr double overflow_threshold', c.overflow))
    lines.append(declaration('constexpr double underflow_threshold', c.underflow))
    lines.append('')
    lines.append('}  // namespace exp_coeffs')
    lines.append('')
    lines.append('namespace log_coeffs {')
    lines.append('')
    for index, coefficient in enumerate(c.log_r):
        lines.append(declaration('constexpr double r%d' % index, coefficient))
    lines.append('')
    lines.append(declaration('constexpr double ln2_hi', c.ln2_hi))
    lines.append(declaration('constexpr double ln2_lo', c.ln2_lo))
    lines.append('')
    lines.append('// Fraction field above which the reduction halves the mantissa:')
    lines.append('// m > sqrt(2) iff fraction > this, and the reduction keeps |t| <= sqrt(2)-1.')
    lines.append('constexpr std::uint64_t sqrt2_fraction = %dull;  // 0x%013X'
                 % (c.sqrt2_fraction, c.sqrt2_fraction))
    lines.append('')
    lines.append('}  // namespace log_coeffs')
    lines.append('')
    lines.append('namespace rsqrt_coeffs {')
    lines.append('')
    lines.append('constexpr std::uint64_t magic = 0x%016Xull;' % RSQRT_MAGIC)
    lines.append('constexpr int newton_steps = %d;' % RSQRT_STEPS)
    lines.append('')
    lines.append('}  // namespace rsqrt_coeffs')
    lines.append('')
    lines.append('namespace cbrt_coeffs {')
    lines.append('')
    lines.append(declaration('constexpr double center', c.cbrt_center))
    for index, coefficient in enumerate(c.cbrt_s):
        lines.append(declaration('constexpr double c%d' % index, coefficient))
    lines.append('')
    lines.append('}  // namespace cbrt_coeffs')
    lines.append('')
    lines.append('namespace log2_coeffs {')
    lines.append('')
    for index, coefficient in enumerate(c.log2_r):
        lines.append(declaration('constexpr double r%d' % index, coefficient))
    lines.append('')
    lines.append(declaration('constexpr double log2_e_hi', c.log2_e_hi))
    lines.append(declaration('constexpr double log2_e_lo', c.log2_e_lo))
    lines.append('')
    lines.append('}  // namespace log2_coeffs')
    lines.append('')
    lines.append('namespace log10_coeffs {')
    lines.append('')
    for index, coefficient in enumerate(c.log10_r):
        lines.append(declaration('constexpr double r%d' % index, coefficient))
    lines.append('')
    lines.append(declaration('constexpr double log10_e_hi', c.log10_e_hi))
    lines.append(declaration('constexpr double log10_e_lo', c.log10_e_lo))
    lines.append(declaration('constexpr double log10_2_hi', c.log10_2_hi))
    lines.append(declaration('constexpr double log10_2_lo', c.log10_2_lo))
    lines.append('')
    lines.append('}  // namespace log10_coeffs')
    lines.append('')
    lines.append('}  // namespace detail')
    lines.append('}  // namespace fp64')
    lines.append('}  // namespace ulpgrad')
    lines.append('')
    text = '\n'.join(lines)
    with open(path, 'w', encoding='ascii', newline='\n') as handle:
        handle.write(text)
    print('wrote %s (%d bytes)' % (os.path.relpath(path, REPO), len(text)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dps', type=int, default=DEFAULT_DPS)
    parser.add_argument('--out', default=HEADER_PATH)
    parser.add_argument('--simulate', action='store_true',
                        help='run the emulator on a design sample instead of writing the header')
    parser.add_argument('--points', type=int, default=400)
    args = parser.parse_args(argv)

    mpmath.mp.dps = args.dps
    print('self-test of the binary64 rounding routine')
    gr.selftest64(verbose=False)
    print('  ok')
    c = Constants(args.dps)
    print('exp coefficients: %d, log coefficients: %d' % (len(c.exp_s), len(c.log_r)))
    print('overflow  %s' % render(c.overflow))
    print('underflow %s' % render(c.underflow))
    print('sqrt2 fraction %d' % c.sqrt2_fraction)
    print('log2 %d, log10 %d, cbrt %d coefficients; rsqrt magic 0x%016X, %d steps'
          % (len(c.log2_r), len(c.log10_r), len(c.cbrt_s), c.rsqrt_magic, c.rsqrt_steps))

    if args.simulate:
        print('design simulation (exact arithmetic rounded to binary64):')
        worst = {}
        for name in ('exp', 'log', 'log2', 'log10', 'sqrt', 'rsqrt', 'cbrt'):
            worst[name] = simulate(c, design_samples(name, args.points), name)
        print('design bound: %s (not the declared bound)'
              % ', '.join('%s %d ulp' % (name, value) for name, value in worst.items()))
        return 0

    emit(c, args.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
