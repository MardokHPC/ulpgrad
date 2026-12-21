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

namespace trig_coeffs {

// pi/2 = pi_over_two_0 + ... + pi_over_two_3, successive binary64 residuals
constexpr double pi_over_two_0 = 1.5707963267948966;  // 0x3FF921FB54442D18
constexpr double pi_over_two_1 = 6.123233995736766e-17;  // 0x3C91A62633145C07
constexpr double pi_over_two_2 = -1.4973849048591698e-33;  // 0xB91F1976B7ED8FBC
constexpr double pi_over_two_3 = 5.562271104316826e-50;  // 0x35B4CF98E804177D

// 2/pi = two_over_pi_hi + two_over_pi_lo: enough to round the quotient
constexpr double two_over_pi_hi = 0.6366197723675814;  // 0x3FE45F306DC9C883
constexpr double two_over_pi_lo = -3.935735335036497e-17;  // 0xBC86B01EC5417056

// Payne-Hanek: 2/pi = sum(two_over_pi_i * 2^(-32*(i+1))), 38 limbs
// Scalars, not an array: nvcc does not allow a host constexpr array in device
// code, and the product in trig.h adds one limb per line instead.
constexpr int payne_hanek_words = 38;
constexpr std::uint32_t two_over_pi_0 = 0xA2F9836Eu;
constexpr std::uint32_t two_over_pi_1 = 0x4E441529u;
constexpr std::uint32_t two_over_pi_2 = 0xFC2757D1u;
constexpr std::uint32_t two_over_pi_3 = 0xF534DDC0u;
constexpr std::uint32_t two_over_pi_4 = 0xDB629599u;
constexpr std::uint32_t two_over_pi_5 = 0x3C439041u;
constexpr std::uint32_t two_over_pi_6 = 0xFE5163ABu;
constexpr std::uint32_t two_over_pi_7 = 0xDEBBC561u;
constexpr std::uint32_t two_over_pi_8 = 0xB7246E3Au;
constexpr std::uint32_t two_over_pi_9 = 0x424DD2E0u;
constexpr std::uint32_t two_over_pi_10 = 0x06492EEAu;
constexpr std::uint32_t two_over_pi_11 = 0x09D1921Cu;
constexpr std::uint32_t two_over_pi_12 = 0xFE1DEB1Cu;
constexpr std::uint32_t two_over_pi_13 = 0xB129A73Eu;
constexpr std::uint32_t two_over_pi_14 = 0xE88235F5u;
constexpr std::uint32_t two_over_pi_15 = 0x2EBB4484u;
constexpr std::uint32_t two_over_pi_16 = 0xE99C7026u;
constexpr std::uint32_t two_over_pi_17 = 0xB45F7E41u;
constexpr std::uint32_t two_over_pi_18 = 0x3991D639u;
constexpr std::uint32_t two_over_pi_19 = 0x835339F4u;
constexpr std::uint32_t two_over_pi_20 = 0x9C845F8Bu;
constexpr std::uint32_t two_over_pi_21 = 0xBDF9283Bu;
constexpr std::uint32_t two_over_pi_22 = 0x1FF897FFu;
constexpr std::uint32_t two_over_pi_23 = 0xDE05980Fu;
constexpr std::uint32_t two_over_pi_24 = 0xEF2F118Bu;
constexpr std::uint32_t two_over_pi_25 = 0x5A0A6D1Fu;
constexpr std::uint32_t two_over_pi_26 = 0x6D367ECFu;
constexpr std::uint32_t two_over_pi_27 = 0x27CB09B7u;
constexpr std::uint32_t two_over_pi_28 = 0x4F463F66u;
constexpr std::uint32_t two_over_pi_29 = 0x9E5FEA2Du;
constexpr std::uint32_t two_over_pi_30 = 0x7527BAC7u;
constexpr std::uint32_t two_over_pi_31 = 0xEBE5F17Bu;
constexpr std::uint32_t two_over_pi_32 = 0x3D0739F7u;
constexpr std::uint32_t two_over_pi_33 = 0x8A5292EAu;
constexpr std::uint32_t two_over_pi_34 = 0x6BFB5FB1u;
constexpr std::uint32_t two_over_pi_35 = 0x1F8D5D08u;
constexpr std::uint32_t two_over_pi_36 = 0x56033046u;
constexpr std::uint32_t two_over_pi_37 = 0xFC7B6BABu;

// sin(r) = r + r*z*S(z) and cos(r) = 1 + z*C(z), z = r^2, degree 10 and 10
constexpr double sin_0 = -0.16666666666666666;  // 0xBFC5555555555555
constexpr double sin_1 = 0.008333333333333333;  // 0x3F81111111111111
constexpr double sin_2 = -0.0001984126984126984;  // 0xBF2A01A01A01A01A
constexpr double sin_3 = 2.7557319223985893e-06;  // 0x3EC71DE3A556C734
constexpr double sin_4 = -2.505210838544172e-08;  // 0xBE5AE64567F544E4
constexpr double sin_5 = 1.605904383682161e-10;  // 0x3DE6124613A86D08
constexpr double sin_6 = -7.647163731818372e-13;  // 0xBD6AE7F3E733B289
constexpr double sin_7 = 2.811457253999361e-15;  // 0x3CE952C770234917
constexpr double sin_8 = -8.220634713681484e-18;  // 0xBC62F49B31E33EB4
constexpr double sin_9 = 1.9572431476463945e-20;  // 0x3BD71B67897442FB
constexpr double sin_10 = -3.840619522301213e-23;  // 0xBB473712236A5C50

constexpr double cos_0 = -0.5;  // 0xBFE0000000000000
constexpr double cos_1 = 0.041666666666666664;  // 0x3FA5555555555555
constexpr double cos_2 = -0.001388888888888889;  // 0xBF56C16C16C16C17
constexpr double cos_3 = 2.48015873015873e-05;  // 0x3EFA01A01A01A01A
constexpr double cos_4 = -2.755731922398589e-07;  // 0xBE927E4FB7789F5C
constexpr double cos_5 = 2.0876756987868088e-09;  // 0x3E21EED8EFF8D895
constexpr double cos_6 = -1.1470745597726115e-11;  // 0xBDA93974A8C073E3
constexpr double cos_7 = 4.779477331522367e-14;  // 0x3D2AE7F3E71ECDEB
constexpr double cos_8 = -1.5619205636781468e-16;  // 0xBCA68278438604B7
constexpr double cos_9 = 4.110190273626056e-19;  // 0x3C1E53EE0EE15B86
constexpr double cos_10 = -8.827933876823654e-22;  // 0xBB90ACED47F179DB

// |x| < 2^-27: sin(x) rounds to x and cos(x) to 1; |x| < 2^27: Cody-Waite
constexpr std::uint64_t small_threshold_bits = 0x3E40000000000000ull;
constexpr std::uint64_t cody_waite_limit_bits = 0x41A0000000000000ull;

}  // namespace trig_coeffs

namespace inverse_trig_coeffs {

// pi/2 = hi + lo, pi = hi + lo, pi/4 = hi + lo
constexpr double pi_over_two_hi = 1.5707963267948966;  // 0x3FF921FB54442D18
constexpr double pi_over_two_lo = 6.123233995736766e-17;  // 0x3C91A62633145C07
constexpr double pi_hi = 3.141592653589793;  // 0x400921FB54442D18
constexpr double pi_lo = 1.2246467991473532e-16;  // 0x3CA1A62633145C07
constexpr double pi_over_four_hi = 0.7853981633974483;  // 0x3FE921FB54442D18
constexpr double pi_over_four_lo = 3.061616997868383e-17;  // 0x3C81A62633145C07

// The boundaries that are returned as one value, rounded once
constexpr double pi = 3.141592653589793;  // 0x400921FB54442D18
constexpr double pi_over_four = 0.7853981633974483;  // 0x3FE921FB54442D18
constexpr double three_pi_over_four = 2.356194490192345;  // 0x4002D97C7F3321D2

// atan(t) = pi/4 + atan((t-1)/(t+1)) above tan(pi/8)
constexpr double atan_split = 0.41421356237309503;  // 0x3FDA827999FCEF32
constexpr std::uint64_t atan_split_bits = 0x3FDA827999FCEF32ull;
// atan(x) rounds to pi/2 from here: the complement guard
constexpr std::uint64_t atan_saturation_bits = 0x43349FF16B9C1E3Full;
// |x| < 2^-27: atan(x) and asin(x) round to x
constexpr std::uint64_t small_threshold_bits = 0x3E40000000000000ull;

// atan(x) = x * P(x^2) on |x| <= 0.42, degree 16
constexpr double atan_0 = 1.0;  // 0x3FF0000000000000
constexpr double atan_1 = -0.3333333333333333;  // 0xBFD5555555555555
constexpr double atan_2 = 0.2;  // 0x3FC999999999999A
constexpr double atan_3 = -0.1428571428571428;  // 0xBFC2492492492490
constexpr double atan_4 = 0.11111111111110515;  // 0x3FBC71C71C71C56F
constexpr double atan_5 = -0.09090909090867846;  // 0xBFB745D1745CA32E
constexpr double atan_6 = 0.07692307690423802;  // 0x3FB3B13B139C8466
constexpr double atan_7 = -0.06666666606733021;  // 0xBFB111110E7E16DA
constexpr double atan_8 = 0.0588235156591383;  // 0x3FAE1E1DA7FBC5B9
constexpr double atan_9 = -0.052631346101918074;  // 0xBFAAF27EEC811FBB
constexpr double atan_10 = 0.047616098969271485;  // 0x3FA8612327AC17F7
constexpr double atan_11 = -0.04345016447457811;  // 0xBFA63F1996D92818
constexpr double atan_12 = 0.03979879454463948;  // 0x3FA46081F1FA9929
constexpr double atan_13 = -0.03596354143724789;  // 0xBFA269D034A48420
constexpr double atan_14 = 0.03028944964019323;  // 0x3F9F04328E794FE9
constexpr double atan_15 = -0.02059229760938474;  // 0xBF951625B32091DE
constexpr double atan_16 = 0.008014961413064537;  // 0x3F806A25E92EB92D

// asin(x) = x + x*z*S(z) on |x| <= 0.5, degree 16
constexpr double asin_0 = 0.16666666666666666;  // 0x3FC5555555555555
constexpr double asin_1 = 0.075;  // 0x3FB3333333333333
constexpr double asin_2 = 0.04464285714285733;  // 0x3FA6DB6DB6DB6DD2
constexpr double asin_3 = 0.030381944444416026;  // 0x3F9F1C71C71C51C8
constexpr double asin_4 = 0.02237215909317005;  // 0x3F96E8BA2E959486
constexpr double asin_5 = 0.017352764314166404;  // 0x3F91C4EC4CE5EDF7
constexpr double asin_6 = 0.013964847201078209;  // 0x3F8C999A102D9ADE
constexpr double asin_7 = 0.011551725096369309;  // 0x3F87A86E4C02A39D
constexpr double asin_8 = 0.00976280315377276;  // 0x3F83FE85421A1741
constexpr double asin_9 = 0.008376574313807946;  // 0x3F8127BCC5D7B15E
constexpr double asin_10 = 0.007429967115634831;  // 0x3F7E6EE29C5A2410
constexpr double asin_11 = 0.005703985285885832;  // 0x3F775D0FE427EA3A
constexpr double asin_12 = 0.009199712622417993;  // 0x3F82D74C86C45EA9
constexpr double asin_13 = -0.006444026904111232;  // 0xBF7A650D4CEC58CC
constexpr double asin_14 = 0.031498365755136454;  // 0x3FA0208DC5976D84
constexpr double asin_15 = -0.03514900475817646;  // 0xBFA1FF0CE3D8BCE9
constexpr double asin_16 = 0.03368099542280555;  // 0x3FA13EA2ABACE3CF

}  // namespace inverse_trig_coeffs

namespace hyperbolic_coeffs {

// |x| < 2^-27: sinh(x) = x, cosh(x) = 1 and tanh(x) = x exactly
constexpr std::uint64_t small_threshold_bits = 0x3E40000000000000ull;
// |x| >= 20: sinh and cosh take half exp(|x|), the e^-|x| tail below half an ULP
constexpr double large_threshold = 20.0;  // 0x4034000000000000
// Smallest |x| whose correctly rounded sinh / cosh is +inf, and tanh is 1
constexpr std::uint64_t sinh_overflow_bits = 0x408633CE8FB9F87Eull;
constexpr std::uint64_t cosh_overflow_bits = 0x408633CE8FB9F87Eull;
constexpr std::uint64_t tanh_saturation_bits = 0x40330FC1931F09CAull;

}  // namespace hyperbolic_coeffs

namespace inverse_hyperbolic_coeffs {

// |x| < 2^-27: asinh and atanh round to x
constexpr std::uint64_t small_threshold_bits = 0x3E40000000000000ull;
// |x| >= 2^27: asinh and acosh take the ln(2|x|) path
constexpr std::uint64_t large_threshold_bits = 0x41A0000000000000ull;
// |z| < 0.4: log1p runs the atanh series directly on z
constexpr double log1p_series_limit = 0.4;  // 0x3FD999999999999A

}  // namespace inverse_hyperbolic_coeffs

}  // namespace detail
}  // namespace fp64
}  // namespace ulpgrad
