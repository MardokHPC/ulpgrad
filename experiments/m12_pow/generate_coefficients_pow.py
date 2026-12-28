#!/usr/bin/env python3
"""Coefficients for the binary64 log and exp fits of the complex analytic core.

Writes ``include/ulpgrad/detail/pow_coefficients.h``; scalar ``pow`` uses the
float32 double-float constants of ``generate_coefficients_pow32.py``. The
complex analytic helpers compute ``exp(w log z)`` in binary64, where the error
of ``log`` is not multiplied by a large exponent: the plus/minus 0, 1, NaN and
infinity rules are handled before any arithmetic, on the float32 patterns.

The two polynomials are fitted with ``mpmath.chebyfit`` at ``--dps`` digits and
rendered to binary64, next to the pattern each coefficient lands on:

  exp   S(r) = expm1(r)/r on [-ln2/2, ln2/2], degree 9.  ``exp(r) = 1 + r*S(r)``
        as one fma.
  log   R(z) = (atanh(s)/s - 1)/z on [0, smax^2], degree 6, with
        ``s = t/(2+t)`` and ``t`` the reduced mantissa minus one.

``--simulate`` runs a binary64 emulator of the header on a design sample and
reports the ULP distance of the final float32 rounding; the declared bound is
still the one ``tools/measure_bounds.cpp`` writes.

Run from the repository root::

    python experiments/m12_pow/generate_coefficients_pow.py
    python experiments/m12_pow/generate_coefficients_pow.py --simulate
"""

import argparse
import math
import os
import struct
import sys

import mpmath
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, 'experiments', 'm0_exp'))

import gen_reference as gr  # noqa: E402  (path has to be set first)

HEADER_PATH = os.path.join(REPO, 'include', 'ulpgrad', 'detail', 'pow_coefficients.h')

DEFAULT_DPS = 60
EXP_DEGREE = 9
LOG_DEGREE = 6


def to_double(value):
    """Round an exact mpf to the nearest binary64, returning the exact value."""
    return mpmath.mpf(gr.bits_to_float64(gr.round_to_f64_bits(value)))


def add(a, b):
    return to_double(a + b)


def sub(a, b):
    return to_double(a - b)


def mul(a, b):
    return to_double(a * b)


def fma(a, b, c):
    return to_double(a * b + c)


def rint(value):
    return mpmath.mpf(mpmath.nint(value))


def split_ln2():
    """ln2 as a 33-bit hi and an exact lo: k*hi is exact for |k| <= 1024."""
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


class Constants:
    def __init__(self, dps):
        mpmath.mp.dps = dps
        # Ascending powers, c0 = the constant term.
        self.exp_s = [to_double(c) for c in reversed(fit_exp_s(dps))]
        self.log_r = [to_double(c) for c in reversed(fit_log_r(dps))]
        self.ln2_hi, self.ln2_lo = split_ln2()
        self.ln2_hi = to_double(self.ln2_hi)
        self.ln2_lo = to_double(self.ln2_lo)
        self.inv_ln2 = to_double(1 / mpmath.log(2))


def value_and_hex(value):
    exact = mpmath.mpf(gr.bits_to_float64(gr.round_to_f64_bits(value)))
    text = repr(float(exact))
    if text == 'inf':
        text = 'infinity'
    return text, '0x%016X' % gr.float64_to_bits(float(exact))


def declaration(prefix, value):
    text, pattern = value_and_hex(value)
    return '%s = %s;  // %s' % (prefix, text, pattern)


def emit(c, path):
    lines = []
    lines.append('// SPDX-License-Identifier: MIT')
    lines.append('#pragma once')
    lines.append('')
    lines.append('// Coefficients of the complex analytic binary64 log and exp fits. **Generated file.**')
    lines.append('// Regenerate with `python experiments/m12_pow/generate_coefficients_pow.py`;')
    lines.append('// the pattern next to each constant is the binary64 word the header computes')
    lines.append('// with, and the fits are chebyfit of the exact functions, never hand truncations.')
    lines.append('')
    lines.append('namespace ulpgrad {')
    lines.append('namespace detail {')
    lines.append('namespace pow_coeffs {')
    lines.append('')
    for index, coefficient in enumerate(c.exp_s):
        lines.append(declaration('constexpr double c%d' % index, coefficient))
    lines.append('')
    for index, coefficient in enumerate(c.log_r):
        lines.append(declaration('constexpr double r%d' % index, coefficient))
    lines.append('')
    lines.append(declaration('constexpr double ln2_hi', c.ln2_hi))
    lines.append(declaration('constexpr double ln2_lo', c.ln2_lo))
    lines.append(declaration('constexpr double inv_ln2', c.inv_ln2))
    lines.append('')
    lines.append('}  // namespace pow_coeffs')
    lines.append('}  // namespace detail')
    lines.append('}  // namespace ulpgrad')
    lines.append('')
    text = '\n'.join(lines)
    with open(path, 'w', encoding='ascii', newline='\n') as handle:
        handle.write(text)
    print('wrote %s (%d bytes)' % (os.path.relpath(path, REPO), len(text)))


# --------------------------------------------------------------------------- #
# binary64 emulator of the header, for the design check
# --------------------------------------------------------------------------- #


def horner(coefficients, x):
    value = coefficients[-1]
    for c in reversed(coefficients[:-1]):
        value = fma(value, x, c)
    return value


def reduce_float32(bits):
    """Mimic ``reduce_for_log``: returns (exact mantissa as mpf, integer exponent)."""
    fraction = bits & 0x007FFFFF
    if bits < 0x00800000:
        width = fraction.bit_length()
        fraction = (bits << (24 - width)) & 0x007FFFFF
        exponent = width - 150
    else:
        exponent = (bits >> 23) - 127
    high = fraction > 0x3504F3
    mbits = ((126 if high else 127) << 23) | fraction
    m = mpmath.mpf(gr.bits_to_float(mbits))
    return m, exponent + (1 if high else 0)


def emulated_pow(c, x_bits, y_bits):
    m, exponent = reduce_float32(x_bits)
    t = sub(m, mpmath.mpf(1))
    h = add(mpmath.mpf(2), t)
    d = add(sub(mpmath.mpf(2), h), t)
    s = to_double(t / h)
    residual = fma(s, h, -t)
    z = mul(s, s)
    p = horner(c.log_r, z)
    two_s = add(s, s)
    series = fma(mul(two_s, z), p, mpmath.mpf(0))
    correction = to_double(-2 * (residual + to_double(fma(t, d, mpmath.mpf(0)) / h)) / h)
    log_m = add(two_s, add(series, correction))
    e = mpmath.mpf(exponent)
    shift = fma(e, c.ln2_lo, mpmath.mpf(0))
    small = add(log_m, shift)
    log_abs_x = fma(e, c.ln2_hi, small)

    y_value = mpmath.mpf(gr.bits_to_float(y_bits))
    z_value = fma(y_value, log_abs_x, mpmath.mpf(0))

    if z_value > 90:
        return 0x7F800000
    if z_value < -104:
        return 0
    k = rint(mul(z_value, c.inv_ln2))
    r = fma(-k, c.ln2_hi, z_value)
    r = fma(-k, c.ln2_lo, r)
    q = horner(c.exp_s, r)
    y = fma(r, q, mpmath.mpf(1))
    scaled = to_double(y * mpmath.mpf(2) ** int(k))
    bits = gr.round_to_f32_bits(scaled)
    if (x_bits >> 31) and is_odd_integer(y_bits):
        bits |= 0x80000000
    return bits


def is_integer(y_bits):
    value = gr.bits_to_float(y_bits & 0x7FFFFFFF)
    if not math.isfinite(value) or value == 0:
        return False
    return value >= 1.0 and value == math.floor(value)


def is_odd_integer(y_bits):
    return is_integer(y_bits) and (int(gr.bits_to_float(y_bits & 0x7FFFFFFF)) & 1) == 1


def ulp_keys(bits):
    bits = int(bits)
    magnitude = bits & 0x7FFFFFFF
    return -(bits & 0x7FFFFFFF) if (bits & 0x80000000) else bits


def ulp_distance(a, b):
    return abs(ulp_keys(a) - ulp_keys(b))


def simulate(c, count=300):
    rng = np.random.default_rng(0x5EED0012)
    worst = 0
    worst_pair = None
    points = 0
    for _ in range(count):
        x = np.exp(rng.uniform(np.log(1e-30), np.log(1e30)))
        if rng.random() < 0.3:
            x = 1.0 + rng.uniform(-1e-3, 1e-3)
        xb = int(np.float32(x).view(np.uint32))
        if xb == 0x3F800000:
            continue
        logx = mpmath.log(mpmath.mpf(gr.bits_to_float(xb)))
        z = rng.uniform(-100.0, 88.0)
        y = np.float32(float(z / logx))
        yb = int(y.view(np.uint32))
        exact = mpmath.power(mpmath.mpf(gr.bits_to_float(xb)), mpmath.mpf(gr.bits_to_float(yb)))
        expected = gr.round_to_f32_bits(exact)
        got = emulated_pow(c, xb, yb)
        distance = ulp_distance(got, expected)
        points += 1
        if distance > worst:
            worst = distance
            worst_pair = (xb, yb, got, expected)
    print('design simulation: %d points, max %d ulp, worst %s' %
          (points, worst, 'None' if worst_pair is None else
           '0x%08X 0x%08X got 0x%08X ref 0x%08X' % worst_pair))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dps', type=int, default=DEFAULT_DPS)
    parser.add_argument('--out', default=HEADER_PATH)
    parser.add_argument('--simulate', action='store_true')
    parser.add_argument('--points', type=int, default=300)
    args = parser.parse_args(argv)

    mpmath.mp.dps = args.dps
    print('self-test of the float32 rounding routine')
    gr.selftest(verbose=False)
    print('  ok')
    c = Constants(args.dps)
    print('exp coefficients: %d, log coefficients: %d' % (len(c.exp_s), len(c.log_r)))
    if args.simulate:
        simulate(c, args.points)
        return 0
    emit(c, args.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
