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

namespace rsqrt_coeffs {

constexpr std::uint64_t magic = 0x5FE6EB50C7B537A9ull;
constexpr int newton_steps = 4;

}  // namespace rsqrt_coeffs

namespace cbrt_coeffs {

constexpr double center = 4.5;  // 0x4012000000000000
constexpr double c0 = 1.6509636244473134;  // 0x3FFA6A58D55E307C
constexpr double c1 = 0.12229360190627228;  // 0x3FBF4EA22CB28E3A
constexpr double c2 = -0.009058785339826446;  // 0xBF828D69963553D9
constexpr double c3 = 0.0011183676178322319;  // 0x3F5252C615FBD1E0
constexpr double c4 = -0.00016568402871199376;  // 0xBF25B76EF836127C
constexpr double c5 = 2.7003125419252182e-05;  // 0x3EFC5098A627FB9F
constexpr double c6 = -4.6673219593934814e-06;  // 0xBED3937FB0F4920A
constexpr double c7 = 8.358466767498232e-07;  // 0x3EAC0BDE47BE6140
constexpr double c8 = -1.546771031313063e-07;  // 0xBE84C2AA30032FE3
constexpr double c9 = 3.218827201617887e-08;  // 0x3E6147EC23B72CC1
constexpr double c10 = -6.2608912794812645e-09;  // 0xBE3AE3EC3A21E92C
constexpr double c11 = -1.7372380139982585e-10;  // 0xBDE7E05CE4FDE7B1
constexpr double c12 = 5.6605600567923706e-11;  // 0x3DCF1E87B16855BE
constexpr double c13 = 4.324085421736466e-10;  // 0x3DFDB702F30C35AB
constexpr double c14 = -9.232896789592696e-11;  // 0xBDD96112D2576B12
constexpr double c15 = -7.777761074245781e-11;  // 0xBDD5611CE001F759
constexpr double c16 = 1.6734240564961704e-11;  // 0x3DB266451CF840B4
constexpr double c17 = 1.1149002869342507e-11;  // 0x3DA88454A537337C
constexpr double c18 = -2.3949384613379754e-12;  // 0xBD8510EC06F2DCE3
constexpr double c19 = -1.0343948966171706e-12;  // 0xBD7232801EDD61A4
constexpr double c20 = 2.222495020160312e-13;  // 0x3D4F4761D793D63C
constexpr double c21 = 6.30223200739856e-14;  // 0x3D31BD3C9BFD7563
constexpr double c22 = -1.3535642344117547e-14;  // 0xBD0E7AC43DD6FB77
constexpr double c23 = -2.239098677235677e-15;  // 0xBCE42B02917267D1
constexpr double c24 = 4.808030478433185e-16;  // 0x3CC152A01957F606
constexpr double c25 = 3.676739960131715e-17;  // 0x3C8531E91595C06C
constexpr double c26 = -7.889137669576976e-18;  // 0xBC6230ECC724D4C7

}  // namespace cbrt_coeffs

namespace log2_coeffs {

constexpr double r0 = 0.4808983469629878;  // 0x3FDEC709DC3A03FD
constexpr double r1 = 0.28853900817779266;  // 0x3FD2776C50EF9BFE
constexpr double r2 = 0.2060992915555657;  // 0x3FCA61762A7ADEC7
constexpr double r3 = 0.16029944898788415;  // 0x3FC484B13D7C21D7
constexpr double r4 = 0.13115409457745342;  // 0x3FC0C9A849792BF0
constexpr double r5 = 0.1109765477787735;  // 0x3FBC68F583553346
constexpr double r6 = 0.09617919509623021;  // 0x3FB89F33217E710A
constexpr double r7 = 0.08488691220520411;  // 0x3FB5BB260FC79F54
constexpr double r8 = 0.07528979175251951;  // 0x3FB34631194CBA92
constexpr double r9 = 0.07869582590650294;  // 0x3FB42568DE99A2C1

constexpr double log2_e_hi = 1.4426950408889634;  // 0x3FF71547652B82FE
constexpr double log2_e_lo = 2.0355273740931033e-17;  // 0x3C7777D0FFDA0D24

}  // namespace log2_coeffs

namespace log10_coeffs {

constexpr double r0 = 0.14476482730108395;  // 0x3FC287A7636F435F
constexpr double r1 = 0.08685889638065036;  // 0x3FB63C62775250D8
constexpr double r2 = 0.062042068843321536;  // 0x3FAFC3FA615105B1
constexpr double r3 = 0.048254942433761334;  // 0x3FA8B4DF2F3F2A09
constexpr double r4 = 0.03948131652196418;  // 0x3FA436E526879BD0
constexpr double r5 = 0.033407269696647784;  // 0x3FA11AC1F5976D14
constexpr double r6 = 0.028952822682783385;  // 0x3F9DA5CF0A32A0D3
constexpr double r7 = 0.025553506813061348;  // 0x3F9A2AB2D03DA821
constexpr double r8 = 0.022664485684802994;  // 0x3F97355BE33003AD
constexpr double r9 = 0.023689804131407997;  // 0x3F984223D7F8E046

constexpr double log10_e_hi = 0.4342944819032518;  // 0x3FDBCB7B1526E50E
constexpr double log10_e_lo = 1.098319650216765e-17;  // 0x3C695355BAAAFAD3
constexpr double log10_2_hi = 0.30102999566395283;  // 0x3FD34413509F7800
constexpr double log10_2_lo = 2.8363394551044964e-14;  // 0x3D1FEF311F12B358

}  // namespace log10_coeffs

}  // namespace detail
}  // namespace fp64
}  // namespace ulpgrad
