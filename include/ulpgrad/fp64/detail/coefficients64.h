// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

// Coefficients and thresholds of the fp64 line. **Generated file.**
// Regenerate with `python experiments/m10_fp64/generate_coefficients64.py`;
// the number next to each constant is the binary64 pattern the library
// computes with, and the polynomial is a chebyfit of the exact function,
// never a hand-typed truncation of a series.
//
// Change a constant and the declared ULP bound stops applying: rerun
// `tools/measure_bounds_fp64.cpp` before touching the table it feeds.

namespace ulpgrad {
namespace fp64 {
namespace detail {

namespace exp_coeffs {

constexpr double c0 = 1.0;  // 0x3FF0000000000000
constexpr double c1 = 0.5;  // 0x3FE0000000000000
constexpr double c2 = 0.16666666666666666;  // 0x3FC5555555555555
constexpr double c3 = 0.04166666666666669;  // 0x3FA5555555555559
constexpr double c4 = 0.008333333333333335;  // 0x3F81111111111112
constexpr double c5 = 0.001388888888887189;  // 0x3F56C16C16C14D77
constexpr double c6 = 0.00019841269841258509;  // 0x3F2A01A01A018FC5
constexpr double c7 = 2.4801587350110797e-05;  // 0x3EFA01A01ADC27E2
constexpr double c8 = 2.7557319256329253e-06;  // 0x3EC71DE3A5CB4EB0
constexpr double c9 = 2.7557251904174915e-07;  // 0x3E927E4CC1847A65
constexpr double c10 = 2.50520635125698e-08;  // 0x3E5AE6423F99AC4E
constexpr double c11 = 2.09215799649503e-09;  // 0x3E21F8B43F2637AD
constexpr double c12 = 1.6088922302280749e-10;  // 0x3DE61CC94A2A3B0D

constexpr double inv_ln2 = 1.4426950408889634;  // 0x3FF71547652B82FE
constexpr double ln2_hi = 0.6931471804855391;  // 0x3FE62E42FEF00000
constexpr double ln2_lo = 7.440617110012397e-11;  // 0x3DD473DE6AF278ED
constexpr double overflow_threshold = 709.7827128933841;  // 0x40862E42FEFA39F0
constexpr double underflow_threshold = -745.1332191019412;  // 0xC0874910D52D3052

}  // namespace exp_coeffs

namespace log_coeffs {

constexpr double r0 = 0.3333333333333333;  // 0x3FD5555555555555
constexpr double r1 = 0.2;  // 0x3FC999999999999A
constexpr double r2 = 0.14285714285714252;  // 0x3FC2492492492486
constexpr double r3 = 0.11111111111126466;  // 0x3FBC71C71C71F255
constexpr double r4 = 0.09090909087525426;  // 0x3FB745D17437E31A
constexpr double r5 = 0.0769230812011329;  // 0x3FB3B13B261100C9
constexpr double r6 = 0.06666633790947689;  // 0x3FB1110B8D10B6BB
constexpr double r7 = 0.05883912386147684;  // 0x3FAE2029616BB132
constexpr double r8 = 0.05218690687820432;  // 0x3FAAB83E04A47F78
constexpr double r9 = 0.054547789848928815;  // 0x3FABEDB01AF0C1FE

constexpr double ln2_hi = 0.6931471804855391;  // 0x3FE62E42FEF00000
constexpr double ln2_lo = 7.440617110012397e-11;  // 0x3DD473DE6AF278ED

// Fraction field above which the reduction halves the mantissa:
// m > sqrt(2) iff fraction > this, and the reduction keeps |t| <= sqrt(2)-1.
constexpr std::uint64_t sqrt2_fraction = 1865452045155276ull;  // 0x6A09E667F3BCC

}  // namespace log_coeffs

}  // namespace detail
}  // namespace fp64
}  // namespace ulpgrad
