#!/usr/bin/env python3
"""Float32 double-float coefficients for pow's log and exp core.

Writes ``include/ulpgrad/detail/pow32_coefficients.h``. ``pow`` evaluates
``ln|x|`` and ``exp(y ln|x|)`` in hi + lo binary32 pairs: the log series keeps
``1/3`` and ``1/5`` as hi + lo pairs and the tail of the series in float32, and
the exp tail keeps ``1/6`` and ``1/24`` as hi + lo pairs, with the remaining
terms rounded once to binary32. ``ln2`` is split into a hi + lo pair and
``1/ln2`` is a single float32 constant.

Every constant is derived here from mpmath at ``--dps`` digits and rendered next
to the binary32 pattern it lands on. Run from the repository root::

    python experiments/m12_pow/generate_coefficients_pow32.py
"""

import argparse
import os
import struct
import sys

import mpmath

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, 'experiments', 'm0_exp'))

import gen_reference as gr  # noqa: E402  (path has to be set first)

HEADER_PATH = os.path.join(REPO, 'include', 'ulpgrad', 'detail', 'pow32_coefficients.h')
DEFAULT_DPS = 80


def to_f32(value):
    """Round an exact mpf to binary32 (direct RNE), returning (float, bits, exact mpf)."""
    bits = gr.round_to_f32_bits(value)
    rounded = struct.unpack('<f', struct.pack('<I', bits))[0]
    return rounded, bits, mpmath.mpf(rounded)


def declaration(name, rendered, bits):
    return 'constexpr float %s = %sf;  // 0x%08X' % (name, repr(float(rendered)), bits)


def build_constants():
    mpmath.mp.dps = DEFAULT_DPS
    ln2 = mpmath.log(2)
    constants = []
    hi, hi_bits, hi_exact = to_f32(ln2)
    constants.append(('ln2_hi', hi, hi_bits))
    lo, lo_bits, _ = to_f32(ln2 - hi_exact)
    constants.append(('ln2_lo', lo, lo_bits))
    inv, inv_bits, _ = to_f32(1 / ln2)
    constants.append(('inv_ln2', inv, inv_bits))
    for index in range(1, 7):
        value = mpmath.mpf(1) / (2 * index + 1)
        hi, hi_bits, hi_exact = to_f32(value)
        if index <= 2:
            constants.append(('log_c%d_hi' % index, hi, hi_bits))
            lo, lo_bits, _ = to_f32(value - hi_exact)
            constants.append(('log_c%d_lo' % index, lo, lo_bits))
        else:
            constants.append(('log_c%d' % index, hi, hi_bits))
    factorial = mpmath.factorial(3)
    for index in range(0, 8):
        if index > 0:
            factorial = mpmath.factorial(index + 3)
        value = mpmath.mpf(1) / factorial
        hi, hi_bits, hi_exact = to_f32(value)
        if index <= 1:
            constants.append(('exp_t%d_hi' % index, hi, hi_bits))
            lo, lo_bits, _ = to_f32(value - hi_exact)
            constants.append(('exp_t%d_lo' % index, lo, lo_bits))
        else:
            constants.append(('exp_t%d' % index, hi, hi_bits))
    return constants


def emit(constants, path):
    lines = []
    lines.append('// SPDX-License-Identifier: MIT')
    lines.append('#pragma once')
    lines.append('')
    lines.append("// Coefficients of pow's internal float32 double-float log and exp core. **Generated file.**")
    lines.append('// Regenerate with `python experiments/m12_pow/generate_coefficients_pow32.py`;')
    lines.append('// the pattern next to each constant is the binary32 word the header computes with.')
    lines.append('')
    lines.append('namespace ulpgrad {')
    lines.append('namespace detail {')
    lines.append('namespace pow32_coeffs {')
    lines.append('')
    for entry in constants:
        lines.append(declaration(entry[0], entry[1], entry[2]))
    lines.append('')
    lines.append('}  // namespace pow32_coeffs')
    lines.append('}  // namespace detail')
    lines.append('}  // namespace ulpgrad')
    lines.append('')
    text = '\n'.join(lines)
    with open(path, 'w', encoding='ascii', newline='\n') as handle:
        handle.write(text)
    print('wrote %s (%d bytes)' % (os.path.relpath(path, REPO), len(text)))


def main(argv=None):
    global DEFAULT_DPS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dps', type=int, default=DEFAULT_DPS)
    parser.add_argument('--out', default=HEADER_PATH)
    args = parser.parse_args(argv)
    DEFAULT_DPS = args.dps
    constants = build_constants()
    gr.selftest(verbose=False)
    emit(constants, args.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
