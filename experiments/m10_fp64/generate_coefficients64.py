#!/usr/bin/env python3
"""Coefficients and thresholds for the fp64 line, and a design-time ULP check.

Writes ``include/ulpgrad/fp64/detail/coefficients64.h``: every constant the two
headers of ``ulpgrad::fp64`` compute with, generated from an mpmath fit at
``--dps`` digits and printed next to the binary64 pattern it lands on. The same
script emulates the headers operation by operation in exact arithmetic rounded
to binary64, so the design (degree, reduction, correction) is checked before a
C++ compiler sees it; the *declared* bound is still the one the C++ measurement
writes, never this estimate.

The two polynomials:

  exp   S(r) = expm1(r)/r on [-ln2/2, ln2/2], degree 12. ``exp(r) = 1 + r*S(r)``
        as one fma, so the leading term never picks up a rounding of its own.
  log   R(z) = (atanh(s)/s - 1)/z on [0, smax^2], degree 9, with s the atanh
        argument of the reduction. ``ln(m) = 2s + 2s*z*R(z)``.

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
        self.ln2_hi, self.ln2_lo = split_ln2()
        self.ln2_hi = to_double(self.ln2_hi)
        self.ln2_lo = to_double(self.ln2_lo)
        self.inv_ln2 = to_double(1 / mpmath.log(2))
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


def emulated_log(c, x):
    x = to_double(x)
    bits = bits_of(x)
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
    t = sub(mpmath.mpf(mantissa), mpmath.mpf(1))
    h = add(mpmath.mpf(2), t)
    d = add(sub(mpmath.mpf(2), h), t)
    s = div(t, h)
    residual = fma(s, h, neg(t))
    z = mul(s, s)
    r = horner(c.log_r, z)
    two_s = add(s, s)
    series = fma(mul(two_s, z), r, mpmath.mpf(0))
    correction = div(mul(mpmath.mpf(2), add(residual, div(fma(t, d, mpmath.mpf(0)), h))), h)
    correction = -correction
    log_m = add(two_s, add(series, correction))
    shift = mul(mpmath.mpf(exponent), c.ln2_lo)
    small = add(log_m, shift)
    return fma(mpmath.mpf(exponent), c.ln2_hi, small)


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


def simulate(c, samples, label, reference):
    worst = 0
    worst_at = None
    start = time.perf_counter()
    points = 0
    for x in samples:
        exact_argument = to_double(x)
        bits = bits_of(exact_argument)
        # The emulator covers the finite branch only: NaN, infinities and the
        # arguments outside the range are early returns in the header, and the
        # C++ suites own them.
        if gr.is_nan_bits64(bits) or gr.is_inf_bits64(bits):
            continue
        if reference is reference_log and bits == 0:
            continue
        got = emulated_exp(c, exact_argument) if reference is reference_exp else emulated_log(c, exact_argument)
        expected = to_double(reference(exact_argument))
        distance = ulp_distance(got, expected)
        points += 1
        if distance > worst:
            worst = distance
            worst_at = x
    elapsed = time.perf_counter() - start
    print('  %-4s %6d points  max %2d ulp  worst %s  (%.1f s)'
          % (label, points, worst, hex_of(worst_at), elapsed))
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
    else:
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

    if args.simulate:
        print('design simulation (exact arithmetic rounded to binary64):')
        worst_exp = simulate(c, design_samples('exp', args.points), 'exp', reference_exp)
        worst_log = simulate(c, design_samples('log', args.points), 'log', reference_log)
        print('design bound: exp %d ulp, log %d ulp (not the declared bound)'
              % (worst_exp, worst_log))
        return 0

    emit(c, args.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
