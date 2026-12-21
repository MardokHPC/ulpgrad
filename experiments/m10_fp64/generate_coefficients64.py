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
  sin    S(z) = (sin(r)/r - 1)/z on |r| <= 0.883, degree 10.
  cos    C(z) = (cos(r) - 1)/z on |r| <= 0.883, degree 10.
  atan   P(z) = atan(sqrt(z))/sqrt(z) on |x| <= 0.42, degree 16.
  asin   S(z) = (asin(sqrt(z))/sqrt(z) - 1)/z on |x| <= 0.5, degree 16.
  erf    P(z) = erf(x)/x on [0, 1) in z = x^2, degree 16; F(x) = e^{x^2} erfc(x) on
         [1, 2) in t = x - 1.5 (degree 16) and [2, 4) in t = x - 3 (degree 20);
         x*e^{x^2}*erfc(x) = c0 + u*Q(u), u = 1/x^2, x in [4, 6.5], degree 12.
  pow    ln(m) = 2s * (1 + z*c1 + ... + z^14*c14), z = s^2, c_k = 1/(2k+1) as hi + lo.

Plus the split constants: ``ln2`` (33-bit hi), ``log2(e)``, ``log10(e)`` and
``log10(2)`` (42-bit hi, so e*hi is exact), all with an exact lo, the rsqrt
bit-trick magic and Newton step count, pi/2 in four binary64 words and 2/pi in
two words plus its 38 Payne-Hanek limbs, the pi, pi/2 and pi/4 hi+lo pairs of
the inverse trig core, the tan(pi/8) switch and the bisected atan saturation
pattern, plus the hyperbolic overflow and tanh saturation edges, the 20 and
2^-27 switches, the erf saturation edge, and the pow log-series coefficients as
hi + lo pairs.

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
TRIG_SIN_DEGREE = 10
TRIG_COS_DEGREE = 10
TRIG_R_MAX = '0.883'
PAYNE_HANEK_WORDS = 38
INVERSE_TRIG_ATAN_DEGREE = 16
INVERSE_TRIG_ASIN_DEGREE = 16
INVERSE_TRIG_ATAN_R_MAX = '0.42'
INVERSE_TRIG_ASIN_R_MAX = '0.5'
# pi/2's four words, 2/pi's limbs and the inverse-trig splits need more than the
# fit's 60 digits: the last word of pi/2 sits near 2^-212.
SPLIT_DPS = 450
HYPERBOLIC_LARGE = '20'
LOG1P_SERIES_LIMIT = '0.4'
ERF_P_DEGREE = 16
ERF_M_DEGREE = 16
ERF_N_DEGREE = 20
ERF_T_DEGREE = 12
ERF_TAIL_X_MAX = '6.5'
POW_LOG_SERIES_TERMS = 14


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


def fit_trig_sin(dps):
    """S(z) = (sin(r)/r - 1)/z with r = sqrt(z), on |r| <= TRIG_R_MAX, degree 10."""
    zmax = mpmath.mpf(TRIG_R_MAX) ** 2

    def f(z):
        if z == 0:
            return mpmath.mpf(-1) / 6
        r = mpmath.sqrt(z)
        return (mpmath.sin(r) / r - 1) / z

    with mpmath.workdps(dps):
        coefficients = mpmath.chebyfit(f, (mpmath.mpf(0), zmax), TRIG_SIN_DEGREE + 1)
    return [mpmath.mpf(c) for c in coefficients]


def fit_trig_cos(dps):
    """C(z) = (cos(r) - 1)/z with r = sqrt(z), on |r| <= TRIG_R_MAX, degree 10."""
    zmax = mpmath.mpf(TRIG_R_MAX) ** 2

    def f(z):
        if z == 0:
            return mpmath.mpf(-1) / 2
        r = mpmath.sqrt(z)
        return (mpmath.cos(r) - 1) / z

    with mpmath.workdps(dps):
        coefficients = mpmath.chebyfit(f, (mpmath.mpf(0), zmax), TRIG_COS_DEGREE + 1)
    return [mpmath.mpf(c) for c in coefficients]


def fit_atan_tail(dps):
    """P(z) = atan(sqrt(z))/sqrt(z) on |x| <= 0.42, degree 16."""
    zmax = mpmath.mpf(INVERSE_TRIG_ATAN_R_MAX) ** 2

    def f(z):
        if z == 0:
            return mpmath.mpf(1)
        x = mpmath.sqrt(z)
        return mpmath.atan(x) / x

    with mpmath.workdps(dps):
        coefficients = mpmath.chebyfit(f, (mpmath.mpf(0), zmax), INVERSE_TRIG_ATAN_DEGREE + 1)
    return [mpmath.mpf(c) for c in coefficients]


def fit_asin_tail(dps):
    """S(z) = (asin(sqrt(z))/sqrt(z) - 1)/z on |x| <= 0.5, degree 16."""
    zmax = mpmath.mpf(INVERSE_TRIG_ASIN_R_MAX) ** 2

    def f(z):
        if z == 0:
            return mpmath.mpf(1) / 6
        x = mpmath.sqrt(z)
        return (mpmath.asin(x) / x - 1) / z

    with mpmath.workdps(dps):
        coefficients = mpmath.chebyfit(f, (mpmath.mpf(0), zmax), INVERSE_TRIG_ASIN_DEGREE + 1)
    return [mpmath.mpf(c) for c in coefficients]


def fit_erf_p(dps):
    """P(z) = erf(x)/x with z = x^2, on [0, 1], degree ERF_P_DEGREE."""
    def f(z):
        if z == 0:
            return 2 / mpmath.sqrt(mpmath.pi)
        x = mpmath.sqrt(z)
        return mpmath.erf(x) / x

    with mpmath.workdps(dps):
        coefficients = mpmath.chebyfit(f, (mpmath.mpf(0), mpmath.mpf(1)), ERF_P_DEGREE + 1)
    return [mpmath.mpf(c) for c in coefficients]


def fit_erf_factor(dps, center, half, degree):
    """F(x) = e^{x^2} erfc(x) on [center - half, center + half], in t = x - center."""
    def f(t):
        x = t + center
        return mpmath.exp(x * x) * mpmath.erfc(x)

    with mpmath.workdps(dps):
        coefficients = mpmath.chebyfit(f, (-half, half), degree + 1)
    return [mpmath.mpf(c) for c in coefficients]


def fit_erf_tail(dps):
    """Q(u) = (x e^{x^2} erfc(x) - c0)/u, u = 1/x^2, x in [4, ERF_TAIL_X_MAX], degree 12."""
    c0 = 1 / mpmath.sqrt(mpmath.pi)
    xmax = mpmath.mpf(ERF_TAIL_X_MAX)
    u_lo = mpmath.mpf(1) / (xmax * xmax)
    u_hi = mpmath.mpf(1) / 16

    def f(u):
        x = 1 / mpmath.sqrt(u)
        return (x * mpmath.exp(x * x) * mpmath.erfc(x) - c0) / u

    with mpmath.workdps(dps):
        coefficients = mpmath.chebyfit(f, (u_lo, u_hi), ERF_T_DEGREE + 1)
    return [mpmath.mpf(c) for c in coefficients]


def erf_saturation_bits():
    """Smallest binary64 x whose correctly rounded erf(x) is 1.0."""
    with mpmath.workdps(90):
        target = gr.round_to_f64_bits(mpmath.mpf(1))

        def saturates(bits):
            x = gr.bits_to_float64(bits)
            return gr.round_to_f64_bits(mpmath.erf(mpmath.mpf(x))) == target

        return gr._bisect_bits(0x4016000000000000, 0x401A000000000000, saturates)


def split_words(function, count):
    """successive binary64 residuals of function(): w0 + w1 + ... plus a tail below."""
    with mpmath.workdps(SPLIT_DPS):
        residual = mpmath.mpf(function())
        words = []
        for _ in range(count):
            word = to_double(residual)
            words.append(word)
            residual = residual - word
    return words


def payne_hanek_words(count):
    """The first `count` 32-bit limbs of 2/pi: floor(2/pi * 2^(32*count))."""
    with mpmath.workdps(SPLIT_DPS):
        value = 2 / mpmath.pi
        whole = int(mpmath.floor(value * mpmath.mpf(2) ** (32 * count)))
    return [(whole >> (32 * (count - 1 - i))) & 0xFFFFFFFF for i in range(count)]


def atan_saturation_bits():
    """Smallest binary64 x whose correctly rounded atan(x) is binary64(pi/2)."""
    with mpmath.workdps(90):
        target = gr.round_to_f64_bits(mpmath.pi / 2)

        def rounds_to_half_pi(bits):
            x = gr.bits_to_float64(bits)
            return gr.round_to_f64_bits(mpmath.atan(mpmath.mpf(x))) == target

        return gr._bisect_bits((1023 + 52) << 52, (1023 + 60) << 52, rounds_to_half_pi)


def hyperbolic_overflow_bits(function):
    """Smallest binary64 x whose correctly rounded function(x) is +inf."""
    with mpmath.workdps(90):
        def overflows(bits):
            x = gr.bits_to_float64(bits)
            return gr.round_to_f64_bits(function(mpmath.mpf(x))) == gr.F64_INF

        return gr._bisect_bits((1023 + 9) << 52, (1023 + 10) << 52, overflows)


def tanh_saturation_bits():
    """Smallest binary64 x whose correctly rounded tanh(x) is 1.0."""
    with mpmath.workdps(90):
        target = gr.round_to_f64_bits(mpmath.mpf(1))

        def saturates(bits):
            x = gr.bits_to_float64(bits)
            return gr.round_to_f64_bits(mpmath.tanh(mpmath.mpf(x))) == target

        return gr._bisect_bits((1023 + 4) << 52, (1023 + 5) << 52, saturates)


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
        self.pi_over_two = split_words(lambda: mpmath.pi / 2, 4)
        self.two_over_pi_hi, self.two_over_pi_lo = split_words(lambda: 2 / mpmath.pi, 2)
        self.two_over_pi_words = payne_hanek_words(PAYNE_HANEK_WORDS)
        self.sin_tail = [to_double(c) for c in reversed(fit_trig_sin(dps))]
        self.cos_tail = [to_double(c) for c in reversed(fit_trig_cos(dps))]
        self.atan_tail = [to_double(c) for c in reversed(fit_atan_tail(dps))]
        self.asin_tail = [to_double(c) for c in reversed(fit_asin_tail(dps))]
        self.pi_hi, self.pi_lo = split_words(lambda: mpmath.pi, 2)
        self.pi_over_four_hi, self.pi_over_four_lo = split_words(lambda: mpmath.pi / 4, 2)
        self.pi_single = to_double(mpmath.pi)
        self.pi_over_four_single = to_double(mpmath.pi / 4)
        self.three_pi_over_four = to_double(3 * mpmath.pi / 4)
        self.atan_split = to_double(mpmath.tan(mpmath.pi / 8))
        self.atan_split_bits = bits_of(self.atan_split)
        self.atan_saturation_bits = atan_saturation_bits()
        self.small_threshold_bits = (1023 - 27) << 52
        self.cody_waite_limit_bits = (1023 + 27) << 52
        self.sinh_overflow_bits = hyperbolic_overflow_bits(mpmath.sinh)
        self.cosh_overflow_bits = hyperbolic_overflow_bits(mpmath.cosh)
        self.tanh_saturation_bits = tanh_saturation_bits()
        self.hyperbolic_large = to_double(mpmath.mpf(HYPERBOLIC_LARGE))
        self.inverse_hyperbolic_large_bits = (1023 + 27) << 52
        self.log1p_series_limit = to_double(mpmath.mpf(LOG1P_SERIES_LIMIT))
        self.erf_p = [to_double(c) for c in reversed(fit_erf_p(dps))]
        self.erf_m = [to_double(c) for c in reversed(
            fit_erf_factor(dps, mpmath.mpf('1.5'), mpmath.mpf('0.5'), ERF_M_DEGREE))]
        self.erf_n = [to_double(c) for c in reversed(
            fit_erf_factor(dps, mpmath.mpf('3'), mpmath.mpf('1'), ERF_N_DEGREE))]
        self.erf_t = [to_double(c) for c in reversed(fit_erf_tail(dps))]
        self.erf_tail_c0 = to_double(1 / mpmath.sqrt(mpmath.pi))
        self.erf_saturation_bits = erf_saturation_bits()
        self.pow_log_c = []
        with mpmath.workdps(80):
            for k in range(1, POW_LOG_SERIES_TERMS + 1):
                exact = mpmath.mpf(1) / mpmath.mpf(2 * k + 1)
                hi = to_double(exact)
                self.pow_log_c.append((hi, to_double(exact - hi)))
        self.pow_k_underflow = to_double(mpmath.mpf(-1076))
        self.pow_k_overflow = to_double(mpmath.mpf(1025))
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


# --------------------------------------------------------------------------- #
# the trig and inverse trig emulators
# --------------------------------------------------------------------------- #


def emulated_two_sum(a, b):
    """Knuth two-sum with every intermediate rounded to binary64, as the header. """
    s = add(a, b)
    virtual_b = sub(s, a)
    error = add(sub(a, sub(s, virtual_b)), sub(b, virtual_b))
    return s, error


def emulated_subtract_dd(pair, term):
    first = emulated_two_sum(pair[0], neg(term))
    return emulated_two_sum(first[0], add(first[1], pair[1]))


def _leading_zeros64(value):
    count = 0
    for shift in (32, 16, 8, 4, 2, 1):
        if (value & (((1 << shift) - 1) << (64 - shift))) == 0:
            count += shift
            value = (value << shift) & 0xFFFFFFFFFFFFFFFF
    return count


def emulated_trig_cw(c, x):
    """Cody-Waite reduction, |x| < 2^27: quadrant and the two-word r."""
    q_high = mul(x, c.two_over_pi_hi)
    q_low = fma(x, c.two_over_pi_hi, neg(q_high))
    q_tail = fma(x, c.two_over_pi_lo, q_low)
    q_whole = rint(q_high)
    q_fraction = sub(q_high, q_whole)
    q = add(q_whole, rint(add(q_fraction, q_tail)))
    words = c.pi_over_two
    products = []
    for word in words:
        top = fma(q, word, mpmath.mpf(0))
        products.append((top, fma(q, word, neg(top))))
    r = emulated_two_sum(x, neg(products[0][0]))
    r = emulated_subtract_dd(r, products[0][1])
    for index in (1, 2, 3):
        r = emulated_subtract_dd(r, products[index][0])
        r = emulated_subtract_dd(r, products[index][1])
    return int(q) & 3, r[0], r[1]


def emulated_payne_hanek(c, x):
    """Payne-Hanek reduction, |x| >= 2^27: 192-bit window normalized to two doubles."""
    bits = bits_of(x)
    magnitude = bits & 0x7FFFFFFFFFFFFFFF
    significand = (magnitude & 0x000FFFFFFFFFFFFF) | 0x0010000000000000
    exponent = (magnitude >> 52) - 1075
    words = c.two_over_pi_words
    count = len(words)
    product = [0] * (count + 2)
    carry = 0
    for index in range(count - 1, -1, -1):
        low = significand & 0xFFFFFFFF
        high = significand >> 32
        word = words[index]
        total = ((low * word) & 0xFFFFFFFF) + (carry & 0xFFFFFFFF)
        product[index + 2] = total & 0xFFFFFFFF
        carry = ((low * word) >> 32) + (total >> 32) + (carry >> 32) + high * word
    product[1] = carry & 0xFFFFFFFF
    product[0] = carry >> 32
    point = 32 * count - exponent

    def bit_at(position):
        return (product[(count + 1) - position // 32] >> (position % 32)) & 1

    def window(position):
        index = (count + 1) - position // 32
        offset = position % 32
        value = ((product[index] >> offset) | (product[index - 1] << (32 - offset))) \
            & 0xFFFFFFFFFFFFFFFF
        if offset != 0:
            value |= (product[index - 2] << (64 - offset)) & 0xFFFFFFFFFFFFFFFF
        return value

    quadrant = bit_at(point) | (bit_at(point + 1) << 1)
    top = window(point - 64)
    middle = window(point - 128)
    bottom = window(point - 192)
    negative_fraction = False
    if (top >> 63) != 0:
        bottom = (0 - bottom) & 0xFFFFFFFFFFFFFFFF
        if bottom == 0:
            middle = (0 - middle) & 0xFFFFFFFFFFFFFFFF
            top = ((0 - top) if middle == 0 else (~top)) & 0xFFFFFFFFFFFFFFFF
        else:
            middle = (~middle) & 0xFFFFFFFFFFFFFFFF
            top = (~top) & 0xFFFFFFFFFFFFFFFF
        quadrant = (quadrant + 1) & 3
        negative_fraction = True

    if top != 0:
        length = 128 + (64 - _leading_zeros64(top))
    elif middle != 0:
        length = 64 + (64 - _leading_zeros64(middle))
    elif bottom != 0:
        length = 64 - _leading_zeros64(bottom)
    else:
        length = 0
    fraction_hi = mpmath.mpf(0)
    fraction_lo = mpmath.mpf(0)
    if length != 0:
        hi_shift = (length - 53) if length > 53 else 0
        lo_shift = (length - 106) if length > 106 else 0
        lo_bits = 53 if length > 106 else ((length - 53) if length > 53 else 0)

        def bits53(start):
            if start < 64:
                low, high = bottom, middle
            elif start < 128:
                low, high = middle, top
            else:
                low, high = top, 0
            offset = start & 63
            value = low if offset == 0 else ((low >> offset) | (high << (64 - offset)))
            return value & 0x001FFFFFFFFFFFFF

        hi_int = bits53(hi_shift)
        lo_int = 0 if lo_bits == 0 else (bits53(lo_shift) & ((1 << lo_bits) - 1))
        fraction_hi = scale_by_pow2(mpmath.mpf(hi_int), hi_shift - 192)
        fraction_lo = (scale_by_pow2(mpmath.mpf(lo_int), lo_shift - 192)
                       if lo_int != 0 else mpmath.mpf(0))

    words = c.pi_over_two
    high = fma(fraction_hi, words[0], mpmath.mpf(0))
    error = fma(fraction_hi, words[0], neg(high))
    error = fma(fraction_hi, words[1], error)
    error = fma(fraction_lo, words[0], error)
    r = emulated_two_sum(high, error)
    sum_value, sum_error = r
    if negative_fraction:
        sum_value = neg(sum_value)
        sum_error = neg(sum_error)
    if (bits & 0x8000000000000000) != 0:
        quadrant = (4 - quadrant) & 3
        sum_value = neg(sum_value)
        sum_error = neg(sum_error)
    return quadrant, sum_value, sum_error


def emulated_sin_cos_of(c, quadrant, rh, rl):
    z = fma(rh, rh, mpmath.mpf(0))
    ps = horner(c.sin_tail, z)
    pc = horner(c.cos_tail, z)
    sin_hi = fma(fma(rh, z, mpmath.mpf(0)), ps, rh)
    cos_hi = fma(pc, z, mpmath.mpf(1))
    sin_value = fma(rl, cos_hi, sin_hi)
    cos_value = fma(neg(rl), sin_hi, cos_hi)
    swapped = (quadrant & 1) != 0
    s = cos_value if swapped else sin_value
    cosine = neg(sin_value) if swapped else cos_value
    if quadrant >= 2:
        s = neg(s)
        cosine = neg(cosine)
    return s, cosine


def emulated_sin_cos(c, x):
    x = to_double(x)
    bits = bits_of(x)
    magnitude = bits & 0x7FFFFFFFFFFFFFFF
    if magnitude < c.small_threshold_bits:
        return x, mpmath.mpf(1)
    if magnitude < c.cody_waite_limit_bits:
        quadrant, rh, rl = emulated_trig_cw(c, x)
    else:
        quadrant, rh, rl = emulated_payne_hanek(c, x)
    return emulated_sin_cos_of(c, quadrant, rh, rl)


def emulated_sin(c, x):
    return emulated_sin_cos(c, x)[0]


def emulated_cos(c, x):
    return emulated_sin_cos(c, x)[1]


def emulated_tan(c, x):
    x = to_double(x)
    magnitude = bits_of(x) & 0x7FFFFFFFFFFFFFFF
    if magnitude < c.small_threshold_bits:
        return x
    if magnitude < c.cody_waite_limit_bits:
        quadrant, rh, rl = emulated_trig_cw(c, x)
    else:
        quadrant, rh, rl = emulated_payne_hanek(c, x)
    sine, cosine = emulated_sin_cos_of(c, quadrant, rh, rl)
    s_bits = bits_of(sine)
    c_bits = bits_of(cosine)
    sign = (s_bits ^ c_bits) & 0x8000000000000000
    numerator = mpmath.mpf(gr.bits_to_float64(s_bits & 0x7FFFFFFFFFFFFFFF))
    denominator = mpmath.mpf(gr.bits_to_float64(c_bits & 0x7FFFFFFFFFFFFFFF))
    quotient = div(numerator, denominator)
    return mpmath.mpf(gr.bits_to_float64(bits_of(quotient) | sign))


def emulated_atan_poly(c, x):
    z = fma(x, x, mpmath.mpf(0))
    p = horner(c.atan_tail, z)
    return fma(x, p, mpmath.mpf(0))


def emulated_add_comp(hi, lo, value):
    s, e = emulated_two_sum(hi, value)
    return add(s, add(e, lo))


def emulated_sub_comp(hi, lo, value):
    s, e = emulated_two_sum(hi, neg(value))
    return add(s, add(e, lo))


def emulated_atan_unit(c, t):
    magnitude = bits_of(t) & 0x7FFFFFFFFFFFFFFF
    if magnitude < c.small_threshold_bits:
        return t
    if magnitude <= c.atan_split_bits:
        return emulated_atan_poly(c, t)
    u = div(sub(t, mpmath.mpf(1)), add(t, mpmath.mpf(1)))
    return emulated_add_comp(c.pi_over_four_hi, c.pi_over_four_lo,
                             emulated_atan_poly(c, u))


def emulated_asin_small(c, t):
    magnitude = bits_of(t) & 0x7FFFFFFFFFFFFFFF
    if magnitude < c.small_threshold_bits:
        return t
    z = fma(t, t, mpmath.mpf(0))
    p = horner(c.asin_tail, z)
    product = fma(t, z, mpmath.mpf(0))
    return fma(product, p, t)


def emulated_asin_unit(c, x):
    magnitude = bits_of(x) & 0x7FFFFFFFFFFFFFFF
    ax = mpmath.mpf(gr.bits_to_float64(magnitude))
    if magnitude <= 0x3FE0000000000000:
        return emulated_asin_small(c, ax)
    t = mul(sub(mpmath.mpf(1), ax), mpmath.mpf('0.5'))
    a = emulated_asin_small(c, to_double(mpmath.sqrt(to_double(t))))
    return emulated_sub_comp(c.pi_over_two[0], c.pi_over_two[1], add(a, a))


def emulated_atan(c, x):
    x = to_double(x)
    bits = bits_of(x)
    magnitude = bits & 0x7FFFFFFFFFFFFFFF
    ax = mpmath.mpf(gr.bits_to_float64(magnitude))
    negative = (bits & 0x8000000000000000) != 0
    if magnitude < c.small_threshold_bits:
        return x
    if magnitude >= c.atan_saturation_bits:
        angle = c.pi_over_two[0]
    elif magnitude <= 0x3FF0000000000000:
        angle = emulated_atan_unit(c, ax)
    else:
        reciprocal = div(mpmath.mpf(1), ax)
        angle = emulated_sub_comp(c.pi_over_two[0], c.pi_over_two[1],
                                  emulated_atan_unit(c, reciprocal))
    return neg(angle) if negative else angle


def emulated_asin(c, x):
    x = to_double(x)
    bits = bits_of(x)
    magnitude = bits & 0x7FFFFFFFFFFFFFFF
    value = emulated_asin_unit(c, mpmath.mpf(gr.bits_to_float64(magnitude)))
    return neg(value) if (bits & 0x8000000000000000) != 0 else value


def emulated_acos(c, x):
    x = to_double(x)
    bits = bits_of(x)
    magnitude = bits & 0x7FFFFFFFFFFFFFFF
    ax = mpmath.mpf(gr.bits_to_float64(magnitude))
    negative = (bits & 0x8000000000000000) != 0
    if magnitude <= 0x3FE0000000000000:
        a = emulated_asin_small(c, ax)
        return (emulated_add_comp(c.pi_over_two[0], c.pi_over_two[1], a) if negative
                else emulated_sub_comp(c.pi_over_two[0], c.pi_over_two[1], a))
    t = mul(sub(mpmath.mpf(1), ax), mpmath.mpf('0.5'))
    a = emulated_asin_small(c, to_double(mpmath.sqrt(to_double(t))))
    twice = add(a, a)
    return (emulated_sub_comp(c.pi_hi, c.pi_lo, twice) if negative else twice)


def emulated_atan2(c, y, x):
    y = to_double(y)
    x = to_double(x)
    y_bits = bits_of(y)
    x_bits = bits_of(x)
    y_magnitude = y_bits & 0x7FFFFFFFFFFFFFFF
    x_magnitude = x_bits & 0x7FFFFFFFFFFFFFFF
    y_negative = (y_bits & 0x8000000000000000) != 0
    x_negative = (x_bits & 0x8000000000000000) != 0
    y_is_smaller = y_magnitude <= x_magnitude
    a = mpmath.mpf(gr.bits_to_float64(y_magnitude if y_is_smaller else x_magnitude))
    b = mpmath.mpf(gr.bits_to_float64(x_magnitude if y_is_smaller else y_magnitude))
    angle = emulated_atan_unit(c, div(a, b))
    if y_is_smaller:
        result = emulated_sub_comp(c.pi_hi, c.pi_lo, angle) if x_negative else angle
    else:
        result = (emulated_add_comp(c.pi_over_two[0], c.pi_over_two[1], angle)
                  if x_negative else
                  emulated_sub_comp(c.pi_over_two[0], c.pi_over_two[1], angle))
    return neg(result) if y_negative else result


# --------------------------------------------------------------------------- #
# the hyperbolic and inverse hyperbolic emulators
# --------------------------------------------------------------------------- #


def emulated_expm1(c, x):
    """e^x - 1 for the non-negative arguments the headers hand it."""
    k = rint(mul(x, c.inv_ln2))
    r = fma(neg(k), c.ln2_hi, x)
    r = fma(neg(k), c.ln2_lo, r)
    p = horner(c.exp_s, r)
    shift = int(k)
    leading = sub(scale_by_pow2(mpmath.mpf(1), shift), mpmath.mpf(1))
    return fma(r, scale_by_pow2(p, shift), leading)


def emulated_half_exp(c, x):
    """0.5 * e^x: the factor is folded into the power of two."""
    k = rint(mul(x, c.inv_ln2))
    r = fma(neg(k), c.ln2_hi, x)
    r = fma(neg(k), c.ln2_lo, r)
    p = horner(c.exp_s, r)
    y = fma(r, p, mpmath.mpf(1))
    return scale_by_pow2(y, int(k) - 1)


def emulated_log1p(c, z):
    """ln(1 + z) for the positive arguments the inverse hyperbolic core produces."""
    if z < c.log1p_series_limit:
        h = add(mpmath.mpf(2), z)
        d = add(sub(mpmath.mpf(2), h), z)
        s = div(z, h)
        residual = fma(s, h, neg(z))
        square = fma(s, s, mpmath.mpf(0))
        p = horner(c.log_r, square)
        two_s = add(s, s)
        series = fma(mul(two_s, square), p, mpmath.mpf(0))
        correction = neg(div(mul(mpmath.mpf(2),
                                 add(residual, div(fma(z, d, mpmath.mpf(0)), h))), h))
        return add(two_s, add(series, correction))
    s = add(z, mpmath.mpf(1))
    virtual = sub(s, z)
    error = add(sub(z, sub(s, virtual)), sub(mpmath.mpf(1), virtual))
    return add(emulated_log(c, s), div(error, s))


def emulated_log_plus_ln2(c, value):
    s = add(value, c.ln2_hi)
    residual = add(sub(value, s), c.ln2_hi)
    return add(s, add(residual, c.ln2_lo))


def emulated_sinh(c, x):
    x = to_double(x)
    bits = bits_of(x)
    magnitude = bits & 0x7FFFFFFFFFFFFFFF
    if magnitude < c.small_threshold_bits:
        return x
    negative = (bits & 0x8000000000000000) != 0
    a = mpmath.mpf(gr.bits_to_float64(magnitude))
    if magnitude >= c.sinh_overflow_bits:
        result = mpmath.inf
    elif a >= c.hyperbolic_large:
        result = emulated_half_exp(c, a)
    else:
        t = emulated_expm1(c, a)
        u = div(t, add(mpmath.mpf(1), t))
        result = mul(mpmath.mpf('0.5'), add(t, u))
    return neg(result) if negative else result


def emulated_cosh(c, x):
    x = to_double(x)
    bits = bits_of(x)
    magnitude = bits & 0x7FFFFFFFFFFFFFFF
    if magnitude < c.small_threshold_bits:
        return mpmath.mpf(1)
    a = mpmath.mpf(gr.bits_to_float64(magnitude))
    if magnitude >= c.cosh_overflow_bits:
        return mpmath.inf
    if a >= c.hyperbolic_large:
        return emulated_half_exp(c, a)
    t = emulated_expm1(c, a)
    u = div(t, add(mpmath.mpf(1), t))
    return fma(mul(mpmath.mpf('0.5'), t), u, mpmath.mpf(1))


def emulated_tanh(c, x):
    x = to_double(x)
    bits = bits_of(x)
    magnitude = bits & 0x7FFFFFFFFFFFFFFF
    if magnitude < c.small_threshold_bits:
        return x
    negative = (bits & 0x8000000000000000) != 0
    if magnitude >= c.tanh_saturation_bits:
        result = mpmath.mpf(1)
    else:
        a = mpmath.mpf(gr.bits_to_float64(magnitude))
        u = emulated_expm1(c, add(a, a))
        result = div(u, add(u, mpmath.mpf(2)))
    return neg(result) if negative else result


def emulated_asinh(c, x):
    x = to_double(x)
    bits = bits_of(x)
    magnitude = bits & 0x7FFFFFFFFFFFFFFF
    if magnitude < c.small_threshold_bits:
        return x
    negative = (bits & 0x8000000000000000) != 0
    a = mpmath.mpf(gr.bits_to_float64(magnitude))
    if magnitude >= c.cody_waite_limit_bits:
        result = emulated_log_plus_ln2(c, emulated_log(c, a))
    else:
        square = fma(a, a, mpmath.mpf(0))
        root = to_double(mpmath.sqrt(to_double(fma(a, a, mpmath.mpf(1)))))
        argument = add(a, div(square, add(mpmath.mpf(1), root)))
        result = emulated_log1p(c, argument)
    return neg(result) if negative else result


def emulated_acosh(c, x):
    x = to_double(x)
    bits = bits_of(x)
    magnitude = bits & 0x7FFFFFFFFFFFFFFF
    if magnitude >= c.cody_waite_limit_bits:
        return emulated_log_plus_ln2(c, emulated_log(c, x))
    t = sub(x, mpmath.mpf(1))
    root = to_double(mpmath.sqrt(to_double(fma(t, add(x, mpmath.mpf(1)), mpmath.mpf(0)))))
    return emulated_log1p(c, add(t, root))


def emulated_atanh(c, x):
    x = to_double(x)
    bits = bits_of(x)
    magnitude = bits & 0x7FFFFFFFFFFFFFFF
    if magnitude < c.small_threshold_bits:
        return x
    negative = (bits & 0x8000000000000000) != 0
    a = mpmath.mpf(gr.bits_to_float64(magnitude))
    numerator = add(a, a)
    denominator = sub(mpmath.mpf(1), a)
    ratio = div(numerator, denominator)
    half = mul(mpmath.mpf('0.5'), emulated_log1p(c, ratio))
    return neg(half) if negative else half


def is_integer64(bits):
    """True when the finite binary64 pattern encodes an integer with |y| >= 1."""
    magnitude = bits & 0x7FFFFFFFFFFFFFFF
    if magnitude < 0x3FF0000000000000 or magnitude >= 0x7FF0000000000000:
        return False
    exponent = (magnitude >> 52) - 1023
    if exponent >= 52:
        return True
    shift = 52 - exponent
    return (magnitude & ((1 << shift) - 1)) == 0


def is_odd_integer64(bits):
    """True when the pattern is an odd integer: the sign of a negative base result."""
    if not is_integer64(bits):
        return False
    magnitude = bits & 0x7FFFFFFFFFFFFFFF
    exponent = (magnitude >> 52) - 1023
    if exponent > 52:
        return False
    fraction = magnitude & 0x000FFFFFFFFFFFFF
    if exponent == 52:
        return (fraction & 1) != 0
    shift = 52 - exponent
    return (((0x0010000000000000 | fraction) >> shift) & 1) != 0


def emulated_erf(c, x):
    """erf: x*P(x^2) below 1, 1 - e^{-x^2}*F above, the saturation pattern returns 1."""
    x = to_double(x)
    bits = bits_of(x)
    magnitude_bits = bits & 0x7FFFFFFFFFFFFFFF
    magnitude = mpmath.mpf(gr.bits_to_float64(magnitude_bits))
    if magnitude_bits >= c.erf_saturation_bits:
        value = mpmath.mpf(1)
    elif magnitude_bits < 0x3FF0000000000000:
        square = fma(magnitude, magnitude, mpmath.mpf(0))
        p = horner(c.erf_p, square)
        value = mul(magnitude, p)
    else:
        square = fma(magnitude, magnitude, mpmath.mpf(0))
        square_lo = fma(magnitude, magnitude, neg(square))
        if magnitude < mpmath.mpf(2):
            t = sub(magnitude, mpmath.mpf('1.5'))
            factor = horner(c.erf_m, t)
        elif magnitude < mpmath.mpf(4):
            t = sub(magnitude, mpmath.mpf(3))
            factor = horner(c.erf_n, t)
        else:
            u = div(mpmath.mpf(1), square)
            q = horner(c.erf_t, u)
            numerator = fma(q, u, c.erf_tail_c0)
            factor = div(numerator, magnitude)
        factor = fma(neg(square_lo), factor, factor)
        tail = mul(emulated_exp(c, neg(square)), factor)
        value = sub(mpmath.mpf(1), tail)
    return neg(value) if (bits & 0x8000000000000000) else value


def emulated_dd_add(first, second):
    """Dd add with every intermediate rounded to binary64, as the pow header."""
    total = emulated_two_sum(first[0], second[0])
    low = add(add(total[1], first[1]), second[1])
    out = emulated_two_sum(total[0], low)
    return out[0], out[1]


def emulated_dd_mul(first, second):
    """Dd multiply with every intermediate rounded to binary64, as the pow header."""
    hi = mul(first[0], second[0])
    cross = add(fma(first[0], second[1], mpmath.mpf(0)),
                fma(first[1], second[0], mpmath.mpf(0)))
    error = add(fma(first[0], second[0], neg(hi)), cross)
    out = emulated_two_sum(hi, error)
    return out[0], out[1]


def emulated_log_pair(c, bits):
    """ln(x) as (hi, lo) for a positive finite pattern, the pow header's log."""
    exponent, mantissa = log_reduction(c, bits)
    t = sub(mantissa, mpmath.mpf(1))
    h = add(mpmath.mpf(2), t)
    d = add(sub(mpmath.mpf(2), h), t)
    s0 = div(t, h)
    residual = fma(s0, h, neg(t))
    s1 = neg(div(add(residual, div(fma(t, d, mpmath.mpf(0)), h)), h))
    s = (s0, s1)
    z = emulated_dd_mul(s, s)
    p = c.pow_log_c[-1]
    for k in range(len(c.pow_log_c) - 2, -1, -1):
        p = emulated_dd_mul(p, z)
        p = emulated_dd_add(p, c.pow_log_c[k])
    p = emulated_dd_mul(p, z)
    p = emulated_dd_add(p, (mpmath.mpf(1), mpmath.mpf(0)))
    two_s = (mul(mpmath.mpf(2), s0), mul(mpmath.mpf(2), s1))
    log_m = emulated_dd_mul(two_s, p)
    e = mpmath.mpf(exponent)
    ln2_term = (mul(e, c.ln2_hi), fma(e, c.ln2_lo, mpmath.mpf(0)))
    return emulated_dd_add(log_m, ln2_term)


def emulated_exp_from_pair(c, z_hi, z_lo):
    """e^(z_hi + z_lo): k*ln2_hi exact, the ln2_lo tail folded in, one fma for r_lo."""
    k = rint(mul(z_hi, c.inv_ln2))
    r1 = fma(neg(k), c.ln2_hi, z_hi)
    tail = fma(neg(k), c.ln2_lo, z_lo)
    reduced = emulated_two_sum(r1, tail)
    r_hi = reduced[0]
    r_lo = reduced[1]
    p = horner(c.exp_s, r_hi)
    exp_r = fma(r_hi, p, mpmath.mpf(1))
    scaled = fma(exp_r, r_lo, exp_r)
    return scale_by_pow2(scaled, int(k))


def emulated_pow(c, x, y):
    """x^y away from the special table: dd log, dd product, dd-argument exp."""
    x = to_double(x)
    y = to_double(y)
    x_bits = bits_of(x)
    y_bits = bits_of(y)
    negative = False
    if (x_bits & 0x8000000000000000) != 0:
        if not is_integer64(y_bits):
            return mpmath.nan
        negative = is_odd_integer64(y_bits)
        x_bits &= 0x7FFFFFFFFFFFFFFF
    log_abs_x = emulated_log_pair(c, x_bits)
    z_hi = mul(y, log_abs_x[0])
    scaled_z = mul(z_hi, c.inv_ln2)
    if scaled_z >= c.pow_k_overflow:
        return mpmath.ninf if negative else mpmath.inf
    if scaled_z <= c.pow_k_underflow:
        return mpmath.mpf(0)  # mpmath has no signed zero; the unit suite owns -0
    z_error = fma(y, log_abs_x[0], neg(z_hi))
    z_lo = add(z_error, fma(y, log_abs_x[1], mpmath.mpf(0)))
    magnitude = emulated_exp_from_pair(c, z_hi, z_lo)
    return neg(magnitude) if negative else magnitude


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


def reference_sin(x):
    return mpmath.sin(x)


def reference_cos(x):
    return mpmath.cos(x)


def reference_tan(x):
    return mpmath.tan(x)


def reference_atan(x):
    return mpmath.atan(x)


def reference_asin(x):
    return mpmath.asin(x)


def reference_acos(x):
    return mpmath.acos(x)


def reference_atan2(y, x):
    return mpmath.atan2(y, x)


def reference_sinh(x):
    return mpmath.sinh(x)


def reference_cosh(x):
    return mpmath.cosh(x)


def reference_tanh(x):
    if abs(x) >= 40:
        return mpmath.mpf(1) if x > 0 else mpmath.mpf(-1)
    return mpmath.tanh(x)


def reference_asinh(x):
    return mpmath.asinh(x)


def reference_acosh(x):
    return mpmath.acosh(x)


def reference_atanh(x):
    return mpmath.atanh(x)


def reference_erf(x):
    if abs(x) >= 6.5:
        return mpmath.mpf(1) if x > 0 else mpmath.mpf(-1)
    return mpmath.erf(x)


def reference_pow(x, y):
    """x^y away from the special-case table: finite non-zero x and y, x != 1."""
    if x < 0:
        if not float(y).is_integer():
            return mpmath.nan
        negative = (int(y) & 1) == 1
        x = -x
    else:
        negative = False
    z = mpmath.mpf(y) * mpmath.log(mpmath.mpf(x))
    if z > 710:
        return -mpmath.inf if negative else mpmath.inf
    if z < -746:
        return mpmath.mpf(0)  # the -0 sign of an odd negative base is not visible here
    value = mpmath.exp(z)
    return -value if negative else value


EXPERIMENTS = {
    'exp': (emulated_exp, reference_exp),
    'log': (emulated_log, reference_log),
    'log2': (emulated_log2, reference_log2),
    'log10': (emulated_log10, reference_log10),
    'sqrt': (emulated_sqrt, reference_sqrt),
    'rsqrt': (emulated_rsqrt, reference_rsqrt),
    'cbrt': (emulated_cbrt, reference_cbrt),
    'sin': (emulated_sin, reference_sin),
    'cos': (emulated_cos, reference_cos),
    'tan': (emulated_tan, reference_tan),
    'atan': (emulated_atan, reference_atan),
    'asin': (emulated_asin, reference_asin),
    'acos': (emulated_acos, reference_acos),
    'sinh': (emulated_sinh, reference_sinh),
    'cosh': (emulated_cosh, reference_cosh),
    'tanh': (emulated_tanh, reference_tanh),
    'asinh': (emulated_asinh, reference_asinh),
    'acosh': (emulated_acosh, reference_acosh),
    'atanh': (emulated_atanh, reference_atanh),
    'erf': (emulated_erf, reference_erf),
}

PAIR_EXPERIMENTS = {
    'atan2': (emulated_atan2, reference_atan2),
    'pow': (emulated_pow, reference_pow),
}

# The trig reference needs pi past 2^1000; the inverse trig angle near an axis
# needs more than the fit's 60 digits.
SIMULATION_DPS = {'sin': 420, 'cos': 420, 'tan': 420,
                  'atan': 90, 'asin': 90, 'acos': 90, 'atan2': 120,
                  'erf': 90, 'pow': 100}


def simulate(c, samples, label):
    emulator, reference = EXPERIMENTS[label]
    saved_dps = mpmath.mp.dps
    mpmath.mp.dps = max(saved_dps, SIMULATION_DPS.get(label, 0))
    worst = 0
    worst_at = None
    start = time.perf_counter()
    points = 0
    try:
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
            if label in ('asin', 'acos') and (bits & 0x7FFFFFFFFFFFFFFF) > 0x3FF0000000000000:
                continue
            if label == 'acosh':
                acosh_magnitude = bits & 0x7FFFFFFFFFFFFFFF
                if acosh_magnitude < 0x3FF0000000000000 or (bits & 0x8000000000000000) != 0:
                    continue
            if label == 'atanh' and (bits & 0x7FFFFFFFFFFFFFFF) >= 0x3FF0000000000000:
                continue
            got = emulator(c, exact_argument)
            expected = to_double(reference(exact_argument))
            distance = ulp_distance(got, expected)
            points += 1
            if distance > worst:
                worst = distance
                worst_at = x
    finally:
        mpmath.mp.dps = saved_dps
    elapsed = time.perf_counter() - start
    worst_text = hex_of(worst_at) if worst_at is not None else '-'
    print('  %-5s %6d points  max %2d ulp  worst %s  (%.1f s)'
          % (label, points, worst, worst_text, elapsed))
    return worst


def simulate_pairs(c, samples, label):
    emulator, reference = PAIR_EXPERIMENTS[label]
    saved_dps = mpmath.mp.dps
    mpmath.mp.dps = max(saved_dps, SIMULATION_DPS.get(label, 0))
    worst = 0
    worst_at = None
    start = time.perf_counter()
    points = 0
    try:
        for first, second in samples:
            y = to_double(first)
            x = to_double(second)
            y_bits = bits_of(y)
            x_bits = bits_of(x)
            # Finite non-zero pairs only: the zero, infinity and NaN boundaries are
            # early returns in the header and the C++ suites own them.
            if (gr.is_nan_bits64(y_bits) or gr.is_inf_bits64(y_bits) or
                    gr.is_nan_bits64(x_bits) or gr.is_inf_bits64(x_bits) or
                    (y_bits & 0x7FFFFFFFFFFFFFFF) == 0 or
                    (x_bits & 0x7FFFFFFFFFFFFFFF) == 0):
                continue
            got = emulator(c, y, x)
            expected = to_double(reference(y, x))
            distance = ulp_distance(got, expected)
            points += 1
            if distance > worst:
                worst = distance
                worst_at = (first, second)
    finally:
        mpmath.mp.dps = saved_dps
    elapsed = time.perf_counter() - start
    worst_text = ('%s %s' % (hex_of(worst_at[0]), hex_of(worst_at[1]))
                  if worst_at is not None else '-')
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
    if name in ('sin', 'cos', 'tan', 'atan'):
        for i in range(count):
            exponent = -300.0 + 600.0 * (i / (count - 1))
            magnitude = mpmath.mpf(2) ** mpmath.mpf(exponent) * mpmath.mpf('1.3')
            samples.append(-magnitude if i % 2 else magnitude)
        if name in ('sin', 'cos', 'tan'):
            for edge in (mpmath.mpf(2) ** 27, mpmath.mpf(2) ** -27):
                samples += [edge, -edge]
        else:
            samples += [mpmath.mpf(1), mpmath.mpf(-1),
                        mpmath.mpf('0.41421356237309503'), mpmath.mpf('0.41421356237309514')]
        return samples
    if name in ('asin', 'acos'):
        for i in range(count):
            u = mpmath.mpf(i + 1) / mpmath.mpf(count + 1)
            samples.append(2 * u - 1)
        for k in range(1, 53, 3):
            samples.append(1 - mpmath.mpf(2) ** -k)
            samples.append(-(1 - mpmath.mpf(2) ** -k))
        samples += [mpmath.mpf('0.5'), mpmath.mpf('-0.5'), mpmath.mpf(1), mpmath.mpf(-1)]
        return samples
    if name in ('sinh', 'cosh'):
        for i in range(count):
            exponent = -30.0 + 39.0 * (i / (count - 1))
            magnitude = mpmath.mpf(2) ** mpmath.mpf(exponent) * mpmath.mpf('1.1')
            samples.append(-magnitude if i % 2 else magnitude)
        samples += [mpmath.mpf(20), mpmath.mpf(-20), mpmath.mpf('19.999999'),
                    mpmath.mpf('20.000001'), mpmath.mpf(700), mpmath.mpf(-700),
                    mpmath.mpf(2) ** -27]
        return samples
    if name == 'tanh':
        for i in range(count):
            exponent = -40.0 + 60.0 * (i / (count - 1))
            magnitude = mpmath.mpf(2) ** mpmath.mpf(exponent) * mpmath.mpf('1.7')
            samples.append(-magnitude if i % 2 else magnitude)
        samples += [mpmath.mpf(19), mpmath.mpf('19.061547465398498'), mpmath.mpf(1),
                    mpmath.mpf(2) ** -27]
        return samples
    if name == 'asinh':
        for i in range(count):
            exponent = -100.0 + 200.0 * (i / (count - 1))
            magnitude = mpmath.mpf(2) ** mpmath.mpf(exponent) * mpmath.mpf('1.3')
            samples.append(-magnitude if i % 2 else magnitude)
        samples += [mpmath.mpf(2) ** 27, mpmath.mpf(2) ** 27 * (1 - mpmath.mpf(2) ** -52),
                    mpmath.mpf(1), mpmath.mpf(2) ** -27]
        return samples
    if name == 'acosh':
        for i in range(count):
            exponent = -50.0 + 110.0 * (i / (count - 1))
            samples.append(1 + mpmath.mpf(2) ** mpmath.mpf(exponent))
        samples += [mpmath.mpf(1), mpmath.mpf(2), mpmath.mpf(1) + mpmath.mpf(2) ** -52,
                    mpmath.mpf(2) ** 27]
        return samples
    if name == 'atanh':
        for i in range(count):
            u = mpmath.mpf(i + 1) / mpmath.mpf(count + 1)
            samples.append(2 * u - 1)
        for k in range(1, 53, 5):
            samples.append(1 - mpmath.mpf(2) ** -k)
            samples.append(-(1 - mpmath.mpf(2) ** -k))
        return samples
    if name == 'erf':
        for i in range(count):
            samples.append(mpmath.mpf(-4) + mpmath.mpf(8) * mpmath.mpf(i) / mpmath.mpf(count - 1))
        for i in range(count // 2):
            samples.append(mpmath.mpf(2) ** (mpmath.mpf(-50) + mpmath.mpf(47)
                                              * mpmath.mpf(i) / mpmath.mpf(count // 2 - 1)))
        for value in ('0.9999999999999999', '1.0000000000000002', '1.5', '2', '4',
                      '5.9', '5.95', '6'):
            samples.append(mpmath.mpf(value))
            samples.append(-mpmath.mpf(value))
        return samples
    if name == 'pow':
        pairs = []
        for i in range(count):
            ex = mpmath.mpf(-40) + mpmath.mpf(80) * mpmath.mpf((i * 7) % count) / mpmath.mpf(count - 1)
            x = mpmath.mpf(2) ** ex * mpmath.mpf('1.3')
            z = mpmath.mpf(-745) + mpmath.mpf(1455) * mpmath.mpf((i * 13) % count) / mpmath.mpf(count - 1)
            pairs.append((x, z / mpmath.log(x)))
        for i in range(count // 2 + 1):
            k = 1 + (i * 3) % 52
            x = 1 + mpmath.mpf(2) ** (-k)
            z = mpmath.mpf(-700) + mpmath.mpf(1400) * mpmath.mpf(i) / mpmath.mpf(count // 2 + 1)
            pairs.append((x, z / mpmath.log(x)))
        for i in range(count // 4 + 1):
            x = mpmath.mpf(2) ** mpmath.mpf(-1000 + i * 50)
            pairs.append((x, mpmath.mpf('0.7')))
            pairs.append((-x, mpmath.mpf(3)))
            pairs.append((-x, mpmath.mpf(-2)))
        return pairs
    if name == 'atan2':
        pairs = []
        for i in range(count):
            ey = -200.0 + 400.0 * ((i * 37) % count) / (count - 1)
            ex = -200.0 + 400.0 * ((i * 53) % count) / (count - 1)
            y = mpmath.mpf(2) ** mpmath.mpf(ey) * (-1 if i % 3 == 0 else 1)
            x = mpmath.mpf(2) ** mpmath.mpf(ex) * (-1 if i % 5 == 0 else 1)
            pairs.append((y, x))
        pairs += [(mpmath.mpf(1), mpmath.mpf(1)), (mpmath.mpf(-1), mpmath.mpf(1)),
                  (mpmath.mpf(1), mpmath.mpf(-1)), (mpmath.mpf(-1), mpmath.mpf(-1))]
        return pairs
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
    lines.append('namespace trig_coeffs {')
    lines.append('')
    lines.append('// pi/2 = pi_over_two_0 + ... + pi_over_two_3, successive binary64 residuals')
    for index, value in enumerate(c.pi_over_two):
        lines.append(declaration('constexpr double pi_over_two_%d' % index, value))
    lines.append('')
    lines.append('// 2/pi = two_over_pi_hi + two_over_pi_lo: enough to round the quotient')
    lines.append(declaration('constexpr double two_over_pi_hi', c.two_over_pi_hi))
    lines.append(declaration('constexpr double two_over_pi_lo', c.two_over_pi_lo))
    lines.append('')
    lines.append('// Payne-Hanek: 2/pi = sum(two_over_pi_i * 2^(-32*(i+1))), %d limbs'
                 % PAYNE_HANEK_WORDS)
    lines.append('// Scalars, not an array: nvcc does not allow a host constexpr array in device')
    lines.append('// code, and the product in trig.h adds one limb per line instead.')
    lines.append('constexpr int payne_hanek_words = %d;' % PAYNE_HANEK_WORDS)
    for index, word in enumerate(c.two_over_pi_words):
        lines.append('constexpr std::uint32_t two_over_pi_%d = 0x%08Xu;' % (index, word))
    lines.append('')
    lines.append('// sin(r) = r + r*z*S(z) and cos(r) = 1 + z*C(z), z = r^2, degree %d and %d'
                 % (TRIG_SIN_DEGREE, TRIG_COS_DEGREE))
    for index, coefficient in enumerate(c.sin_tail):
        lines.append(declaration('constexpr double sin_%d' % index, coefficient))
    lines.append('')
    for index, coefficient in enumerate(c.cos_tail):
        lines.append(declaration('constexpr double cos_%d' % index, coefficient))
    lines.append('')
    lines.append('// |x| < 2^-27: sin(x) rounds to x and cos(x) to 1; |x| < 2^27: Cody-Waite')
    lines.append('constexpr std::uint64_t small_threshold_bits = 0x%016Xull;'
                 % c.small_threshold_bits)
    lines.append('constexpr std::uint64_t cody_waite_limit_bits = 0x%016Xull;'
                 % c.cody_waite_limit_bits)
    lines.append('')
    lines.append('}  // namespace trig_coeffs')
    lines.append('')
    lines.append('namespace inverse_trig_coeffs {')
    lines.append('')
    lines.append('// pi/2 = hi + lo, pi = hi + lo, pi/4 = hi + lo')
    lines.append(declaration('constexpr double pi_over_two_hi', c.pi_over_two[0]))
    lines.append(declaration('constexpr double pi_over_two_lo', c.pi_over_two[1]))
    lines.append(declaration('constexpr double pi_hi', c.pi_hi))
    lines.append(declaration('constexpr double pi_lo', c.pi_lo))
    lines.append(declaration('constexpr double pi_over_four_hi', c.pi_over_four_hi))
    lines.append(declaration('constexpr double pi_over_four_lo', c.pi_over_four_lo))
    lines.append('')
    lines.append('// The boundaries that are returned as one value, rounded once')
    lines.append(declaration('constexpr double pi', c.pi_single))
    lines.append(declaration('constexpr double pi_over_four', c.pi_over_four_single))
    lines.append(declaration('constexpr double three_pi_over_four', c.three_pi_over_four))
    lines.append('')
    lines.append('// atan(t) = pi/4 + atan((t-1)/(t+1)) above tan(pi/8)')
    lines.append(declaration('constexpr double atan_split', c.atan_split))
    lines.append('constexpr std::uint64_t atan_split_bits = 0x%016Xull;' % c.atan_split_bits)
    lines.append('// atan(x) rounds to pi/2 from here: the complement guard')
    lines.append('constexpr std::uint64_t atan_saturation_bits = 0x%016Xull;'
                 % c.atan_saturation_bits)
    lines.append('// |x| < 2^-27: atan(x) and asin(x) round to x')
    lines.append('constexpr std::uint64_t small_threshold_bits = 0x%016Xull;'
                 % c.small_threshold_bits)
    lines.append('')
    lines.append('// atan(x) = x * P(x^2) on |x| <= %s, degree %d'
                 % (INVERSE_TRIG_ATAN_R_MAX, INVERSE_TRIG_ATAN_DEGREE))
    for index, coefficient in enumerate(c.atan_tail):
        lines.append(declaration('constexpr double atan_%d' % index, coefficient))
    lines.append('')
    lines.append('// asin(x) = x + x*z*S(z) on |x| <= %s, degree %d'
                 % (INVERSE_TRIG_ASIN_R_MAX, INVERSE_TRIG_ASIN_DEGREE))
    for index, coefficient in enumerate(c.asin_tail):
        lines.append(declaration('constexpr double asin_%d' % index, coefficient))
    lines.append('')
    lines.append('}  // namespace inverse_trig_coeffs')
    lines.append('')
    lines.append('namespace hyperbolic_coeffs {')
    lines.append('')
    lines.append('// |x| < 2^-27: sinh(x) = x, cosh(x) = 1 and tanh(x) = x exactly')
    lines.append('constexpr std::uint64_t small_threshold_bits = 0x%016Xull;'
                 % c.small_threshold_bits)
    lines.append('// |x| >= 20: sinh and cosh take half exp(|x|), the e^-|x| tail below half an ULP')
    lines.append(declaration('constexpr double large_threshold', c.hyperbolic_large))
    lines.append('// Smallest |x| whose correctly rounded sinh / cosh is +inf, and tanh is 1')
    lines.append('constexpr std::uint64_t sinh_overflow_bits = 0x%016Xull;'
                 % c.sinh_overflow_bits)
    lines.append('constexpr std::uint64_t cosh_overflow_bits = 0x%016Xull;'
                 % c.cosh_overflow_bits)
    lines.append('constexpr std::uint64_t tanh_saturation_bits = 0x%016Xull;'
                 % c.tanh_saturation_bits)
    lines.append('')
    lines.append('}  // namespace hyperbolic_coeffs')
    lines.append('')
    lines.append('namespace inverse_hyperbolic_coeffs {')
    lines.append('')
    lines.append('// |x| < 2^-27: asinh and atanh round to x')
    lines.append('constexpr std::uint64_t small_threshold_bits = 0x%016Xull;'
                 % c.small_threshold_bits)
    lines.append('// |x| >= 2^27: asinh and acosh take the ln(2|x|) path')
    lines.append('constexpr std::uint64_t large_threshold_bits = 0x%016Xull;'
                 % c.inverse_hyperbolic_large_bits)
    lines.append('// |z| < 0.4: log1p runs the atanh series directly on z')
    lines.append(declaration('constexpr double log1p_series_limit', c.log1p_series_limit))
    lines.append('')
    lines.append('}  // namespace inverse_hyperbolic_coeffs')
    lines.append('')
    lines.append('namespace pow_coeffs {')
    lines.append('')
    lines.append('// ln(m) = 2s * (1 + z*c1 + ... + z^%d*c%d), z = s^2, c_k = 1/(2k+1) as hi + lo'
                 % (POW_LOG_SERIES_TERMS, POW_LOG_SERIES_TERMS))
    for index, (hi, lo) in enumerate(c.pow_log_c, start=1):
        lines.append(declaration('constexpr double log_c%d_hi' % index, hi))
        lines.append(declaration('constexpr double log_c%d_lo' % index, lo))
    lines.append('')
    lines.append('// z * log2(e) guards: below k_underflow_limit the result rounds to zero,')
    lines.append('// at or above k_overflow_limit it overflows')
    lines.append(declaration('constexpr double k_underflow_limit', c.pow_k_underflow))
    lines.append(declaration('constexpr double k_overflow_limit', c.pow_k_overflow))
    lines.append('')
    lines.append('}  // namespace pow_coeffs')
    lines.append('')
    lines.append('namespace erf_coeffs {')
    lines.append('')
    lines.append('// erf(x) = x*P(x^2) on [0, 1), degree %d' % ERF_P_DEGREE)
    for index, coefficient in enumerate(c.erf_p):
        lines.append(declaration('constexpr double p%d' % index, coefficient))
    lines.append('')
    lines.append('// e^{x^2} erfc(x) on [1, 2) in t = x - 1.5, degree %d' % ERF_M_DEGREE)
    for index, coefficient in enumerate(c.erf_m):
        lines.append(declaration('constexpr double m%d' % index, coefficient))
    lines.append('')
    lines.append('// e^{x^2} erfc(x) on [2, 4) in t = x - 3, degree %d' % ERF_N_DEGREE)
    for index, coefficient in enumerate(c.erf_n):
        lines.append(declaration('constexpr double n%d' % index, coefficient))
    lines.append('')
    lines.append('// x*e^{x^2}*erfc(x) = c0 + u*Q(u), u = 1/x^2, on [4, %s], degree %d'
                 % (ERF_TAIL_X_MAX, ERF_T_DEGREE))
    lines.append(declaration('constexpr double tail_c0', c.erf_tail_c0))
    for index, coefficient in enumerate(c.erf_t):
        lines.append(declaration('constexpr double t%d' % index, coefficient))
    lines.append('')
    lines.append('// Smallest |x| whose correctly rounded erf(x) is 1.0')
    lines.append('constexpr std::uint64_t saturation_bits = 0x%016Xull;'
                 % c.erf_saturation_bits)
    lines.append('')
    lines.append('}  // namespace erf_coeffs')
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
    print('sin %d, cos %d, atan %d, asin %d coefficients; 2/pi limbs %d; atan saturation 0x%016X'
          % (len(c.sin_tail), len(c.cos_tail), len(c.atan_tail), len(c.asin_tail),
             len(c.two_over_pi_words), c.atan_saturation_bits))
    print('sinh overflow 0x%016X, cosh overflow 0x%016X, tanh saturation 0x%016X'
          % (c.sinh_overflow_bits, c.cosh_overflow_bits, c.tanh_saturation_bits))
    print('erf p %d, m %d, n %d, t %d coefficients; saturation 0x%016X; pow log terms %d'
          % (len(c.erf_p), len(c.erf_m), len(c.erf_n), len(c.erf_t),
             c.erf_saturation_bits, len(c.pow_log_c)))

    if args.simulate:
        print('design simulation (exact arithmetic rounded to binary64):')
        worst = {}
        for name in ('exp', 'log', 'log2', 'log10', 'sqrt', 'rsqrt', 'cbrt',
                     'sin', 'cos', 'tan', 'atan', 'asin', 'acos',
                     'sinh', 'cosh', 'tanh', 'asinh', 'acosh', 'atanh', 'erf'):
            worst[name] = simulate(c, design_samples(name, args.points), name)
        worst['atan2'] = simulate_pairs(c, design_samples('atan2', args.points), 'atan2')
        worst['pow'] = simulate_pairs(c, design_samples('pow', args.points), 'pow')
        print('design bound: %s (not the declared bound)'
              % ', '.join('%s %d ulp' % (name, value) for name, value in worst.items()))
        return 0

    emit(c, args.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
