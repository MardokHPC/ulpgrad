// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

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
/// `tools/measure_bounds.cpp` before touching the table it feeds.

namespace ulpgrad {
namespace detail {

namespace exp_coeffs {

constexpr float c0 = 1.0f;  // 0x3F800000
constexpr float c1 = 0.5f;  // 0x3F000000
constexpr float c2 = 0.166666657f;  // 0x3E2AAAAA
constexpr float c3 = 0.0416663513f;  // 0x3D2AAA56
constexpr float c4 = 0.00833340269f;  // 0x3C0888D3
constexpr float c5 = 0.00139410049f;  // 0x3AB6BA40
constexpr float c6 = 0.000198412512f;  // 0x39500CF4
constexpr float inv_ln2 = 1.44269502f;  // 0x3FB8AA3B
constexpr float ln2_hi = 0.693115234f;  // 0x3F317000
constexpr float ln2_lo = 3.19461833e-05f;  // 0x3805FDF4
constexpr float overflow_threshold = 88.7228394f;  // 0x42B17218
constexpr float underflow_threshold = -103.972084f;  // 0xC2CFF1B5

}  // namespace exp_coeffs

namespace exp2_coeffs {

constexpr float c0 = 0.693147182f;  // 0x3F317218
constexpr float c1 = 0.240226507f;  // 0x3E75FDF0
constexpr float c2 = 0.0555041023f;  // 0x3D635845
constexpr float c3 = 0.00961805787f;  // 0x3C1D950F
constexpr float c4 = 0.00133336696f;  // 0x3AAEC45F
constexpr float c5 = 0.000154613299f;  // 0x39221FB1
constexpr float c6 = 1.525272e-05f;  // 0x377FE5EF
constexpr float overflow_threshold = 128.0f;  // 0x43000000
constexpr float underflow_threshold = -150.0f;  // 0xC3160000

}  // namespace exp2_coeffs

/// rsqrt: the bit-trick estimate `magic - (bits >> 1)` followed by three
/// Newton steps in the `y + y*t` form, `t = 0.5 - M*y^2/2`. That form is not
/// cosmetic: the textbook `y * (1.5 - M*y^2/2)` rounds a quantity that is
/// already near 1, which costs a whole ULP on the last iteration, while `t` is
/// near zero when the iterate is accurate, so the rounding costs nothing.
///
/// Provenance: `magic` minimises the maximum ULP distance of the whole
/// three-step pipeline over `M` in `[1, 4)`, searched exhaustively over
/// `[0x5F370000, 0x5F380000)` on a 8000-point mantissa grid, then verified on the
/// complete interval: 16777216 points, max 1 ULP, 87.01 % exactly rounded.
/// The final `2^-k` scaling is an exact exponent-field move, so the sweep
/// covers every normal and every subnormal input.
namespace rsqrt_coeffs {

constexpr std::uint32_t magic = 0x5F37B9AAu;
constexpr int newton_steps = 3;

}  // namespace rsqrt_coeffs

/// log, log2, log1p share one reduction: x = m * 2^e with m in
/// [sqrt(1/2), sqrt(2)), so `m - 1` is exact by Sterbenz and
/// s = (m - 1)/(m + 1) lands in [-0.17157, 0.17157]. Then
/// log(m) = 2 atanh(s) = 2s + 2s*z*R(z) with z = s^2, and the series is
/// evaluated with its leading 2s kept out of the polynomial: the correction is
/// O(s^3), so the roundings it pays for are invisible next to 2s.
///
/// R is fitted by `experiments/m4_transcendental/generate_coefficients.py`:
/// Remez exchange on a relative-error metric, 3 iteration(s), converged, relative
/// residual 1.07e-11 at 40 decimal digits, degree 4 in z (the series through
/// s^9). Modelled over the assembled pipeline on 1455 points: max 1 ULP
/// (97.04 % exactly rounded). The declared bound is the golden measurement,
/// not this model.
///
/// The denominator of `s` is the one quantity that is silently wrong:
/// `h = 2 + t` rounds, and `s` is an exact numerator over a rounded
/// denominator, which the series cannot see because the series is a
/// function of `s`. Its residual `d_lo = (2 - h) + t` is exact and costs one
/// two-sum, and `log(m)` pays `-t*d_lo/(2m)` for it. `inv_two_m` is
/// `1/(2 + 2t)` over the whole reduction interval, degree 2, relative
/// residual 1.01e-02: the correction it scales is under 4e-8, so its own
/// rounding lands two orders of magnitude below one ULP of the result.
namespace log_coeffs {

constexpr float r0 = 0.333333343f;  // 0x3EAAAAAB
constexpr float r1 = 0.199999988f;  // 0x3E4CCCCC
constexpr float r2 = 0.142858773f;  // 0x3E124992
constexpr float r3 = 0.110956863f;  // 0x3DE33D5A
constexpr float r4 = 0.0968157202f;  // 0x3DC64752

constexpr float inv_two_m_0 = 0.502497554f;  // 0x3F00A3AE
constexpr float inv_two_m_1 = -0.540306389f;  // 0xBF0A5185
constexpr float inv_two_m_2 = 0.457119524f;  // 0x3EEA0B92

constexpr float ln2_hi = 0.693115234f;  // 0x3F317000, 12 significand bits
constexpr float ln2_lo = 3.19461833e-05f;  // 0x3805FDF4
constexpr float series_max = 0.414213568f;  // 0x3ED413CD, sqrt(2) - 1

}  // namespace log_coeffs

/// log2: the same series with log2(e) instead of 1 in front of the leading
/// term, fitted separately rather than obtained by scaling a float. R2 is a
/// Remez fit on the same interval, relative residual 1.81e-11, and the pipeline
/// models 1 ULP on 1455 points (96.77 % exactly rounded).
namespace log2_coeffs {

constexpr float r0 = 0.48089835f;  // 0x3EF6384F
constexpr float r1 = 0.288538992f;  // 0x3E93BB62
constexpr float r2 = 0.206101641f;  // 0x3E530C4F
constexpr float r3 = 0.160076931f;  // 0x3E23EB35
constexpr float r4 = 0.1396752f;  // 0x3E0F0704

constexpr float log2_e = 1.44269502f;  // 0x3FB8AA3B

}  // namespace log2_coeffs

/// log10: the same series with log10(e) instead of 1 in front of the
/// leading term, fitted separately. The leading product keeps its residual
/// through log10(e) hi+lo; the exponent term uses log10(2) split with 12
/// significand bits so e*log10_2_hi is exact for every |e| <= 149. R10 is
/// a Remez fit on the same interval, relative residual 3.01e-10, and the
/// pipeline models 1 ULP on 1455 points (97.11 % exactly rounded).
namespace log10_coeffs {

constexpr float r0 = 0.144764826f;  // 0x3E143D3B
constexpr float r1 = 0.086858891f;  // 0x3DB1E313
constexpr float r2 = 0.0620427765f;  // 0x3D7E2091
constexpr float r3 = 0.048188027f;  // 0x3D4560CF
constexpr float r4 = 0.0420453697f;  // 0x3D2C37C4

constexpr float log10_e_hi = 0.434294492f;  // 0x3EDE5BD9
constexpr float log10_e_lo = -1.010305e-08f;  // 0xB22D91AF
constexpr float log10_2_hi = 0.301025391f;  // 0x3E9A2000, 12 significand bits
constexpr float log10_2_lo = 4.60503907e-06f;  // 0x369A84FC

}  // namespace log10_coeffs

/// log1p: the same coefficients as log, which is why the header shares them
/// instead of fitting a second series. The short branch covers
/// |x| <= series_max, where s = x/(2+x) keeps |s| inside the fitted interval;
/// modelled 1 ULP on 1221 points (96.64 % exactly rounded).

/// tanh: two branches, both with generated constants.
///
/// Below poly_max the function is an odd polynomial,
/// tanh(x) = x + x^3*R(x^2): the leading x is exact and the correction is at
/// most 12 % of the result, so the roundings R pays for are invisible. R is a
/// Remez fit on y = x^2 in [0, poly_max^2], 3 iteration(s), converged, relative
/// residual 1.61e-08 at 40 decimal digits, degree 4.
///
/// Above it, tanh(x) = (u-1)/(u+1) with u = 2^(x*two_log2_e); the argument is
/// a single product, because folding `2` into the constant of `log2(e) is one
/// rounding instead of two. `saturation` is the smallest float32 whose
/// correctly rounded tanh is 1.0, found by bisection over the bit patterns;
/// past it the answer is a sign, not an approximation.
///
/// Modelled over the assembled pipeline on 2214 points: max 2 ULP (76.20 %
/// exactly rounded). The declared bound is the golden measurement.
namespace tanh_coeffs {

constexpr float r0 = -0.333333313f;  // 0xBEAAAAAA
constexpr float r1 = 0.133332253f;  // 0x3E088840
constexpr float r2 = -0.0539334789f;  // 0xBD5CE95A
constexpr float r3 = 0.0214707386f;  // 0x3CAFE367
constexpr float r4 = -0.00694305124f;  // 0xBBE38289

constexpr float two_log2_e = 2.88539004f;  // 0x4038AA3B, 2*log2(e)
constexpr float poly_max = 0.5f;  // 0x3F000000
constexpr float saturation = 9.01091385f;  // 0x41102CB4

}  // namespace tanh_coeffs

/// gelu_tanh: the two constants of the tanh approximation,
/// t = 2*sqrt(2/pi)*x*(1 + 0.044715*x^2), as exact hi+lo pairs.
///
/// Nothing is fitted here. The golden reference is the formula with the
/// exact constants, and one float32 each would leave an absolute error of
/// |t|*2^-24 in the argument. The negative tail turns that into the same
/// relative error of the result (dg/g = (1-sigma)*dt, and 1-sigma is 1),
/// which measures over a hundred ULP at |t| ~ 88. The pair keeps t to
/// 2^-40 relative; the hi+lo residual of A is 1e-16 and of B is 5e-17.
///
/// Both are the correctly rounded high word plus the float32 residual of
/// the 40-digit value, so a reader can check them against the formula.
namespace gelu_coeffs {

constexpr float a_hi = 1.59576917f;  // 0x3FCC422A, 2*sqrt(2/pi)
constexpr float a_lo = -4.53406805e-08f;  // 0xB342BC9B, A - a_hi
constexpr float b_hi = 0.0447149985f;  // 0x3D372713, 0.044715
constexpr float b_lo = 1.54614443e-09f;  // 0x30D4801F, B - b_hi

}  // namespace gelu_coeffs

/// erf and erfc. Two functions, two declared bounds, and the one design
/// decision that makes the second one possible: `erfc = 1 - erf` is not
/// used for erfc. At x = 2 the complement cancels eight bits, so 1 ULP of
/// erf lands as more than a hundred ULP of erfc, and the ratio grows with
/// x; erfc gets its own fits instead, and erf borrows erfc above 1, where
/// the complement is safe because the absolute error of erfc is at most its
/// value there (0.157) on a result of 0.843.
///
/// erfc(x) = direct polynomials on [0, 1), e^{-x^2} * F(x) above it:
///   [0, 1/2)   a direct polynomial in x, degree 8
///   [1/2, 1)   a direct polynomial in t = x - 3/4, degree 8
///   [1, 2)     e^{x^2} erfc(x) in t = x - 3/2, degree 9
///   [2, 4)     e^{x^2} erfc(x) in t = x - 3, degree 12
///   [4, zero_threshold)  x e^{x^2} erfc(x) = c0 + u*Q(u) with u = 1/x^2,
///              degree 5, divided by x; c0 is the pinned asymptote 1/sqrt(pi)
/// The two small ranges carry no exponential because erfc is at least
/// 0.157 there, and one monomial fit over the whole [0, 1) measured 6 ULP:
/// erfc falls to 0.157 at the right end and the partial sums cancel. The
/// split at 1/2, with the upper half in a centred variable, brings it to 2.
///
/// The tail is the part that decides whether the bound holds: it amplifies
/// x^2 the way `gelu_tanh` amplified `t` (d(e^{-x^2})/e = -d(x^2), and one
/// float32 x^2 at x = 10 has ULP 7.6e-6, i.e. 64 ULP of the result, in the
/// subnormal range). x^2 is carried as hi+lo and the low part is folded
/// into the factor, so the exponential sees an exact argument and the
/// subnormal grid is rounded once. `erf = 1 - erfc` above 1 is the mirror of
/// the same argument: there the absolute error of erfc weighs at most its
/// own value.
///
/// Each range is a Remez exchange on a relative-error metric at 40 decimal
/// digits, rendered to float32 and then refined by a Ziv coordinate descent
/// over +-2 ULP per coefficient: the objective is the maximum ULP distance
/// of the whole assembled pipeline, not of the polynomial. The tail fits
/// the residual after its constant, because a free 1/sqrt(pi) costs its
/// own rendering error on every point of the range; the descent absorbs
/// the rest in the neighbouring coefficients.
///
/// Saturation is the smallest float32 whose correctly rounded erf is 1.0,
/// found by bisection over the bit patterns (erf(x) rounds to 1 from the
/// point where erfc(x) <= 2^-25, the half ULP of 1); above it the answer is
/// a sign. `zero_threshold` is the smallest float32 whose correctly rounded
/// erfc is +0, and `subnormal_onset` the smallest whose erfc is subnormal:
/// the golden sample walks that window, because that is where the bound
/// breaks in silence.
///
/// Modelled over the assembled pipelines: erf 2 ULP on 7824 points (78.82 %
/// exactly rounded), erfc 3 ULP on 10430 points (82.68 % exactly rounded).
/// The declared bounds are the golden measurement, not these models.
namespace erf_coeffs {

// erf(x) = x * P(x^2), degree 6
constexpr float p0 = 1.12837911f;  // 0x3F906EBA
constexpr float p1 = -0.37612617f;  // 0xBEC0939C
constexpr float p2 = 0.112835832f;  // 0x3DE71679
constexpr float p3 = -0.0268538073f;  // 0xBCDBFC84
constexpr float p4 = 0.00518832775f;  // 0x3BAA02D9
constexpr float p5 = -0.000801019371f;  // 0xBA51FB80
constexpr float p6 = 7.85386146e-05f;  // 0x38A4B519

// erfc on [0, 1/2), direct in x, degree 8
constexpr float s0 = 1.0f;  // 0x3F800000
constexpr float s1 = -1.12837911f;  // 0xBF906EBA
constexpr float s2 = -8.56445013e-07f;  // 0xB565E674
constexpr float s3 = 0.376143634f;  // 0x3EC095E6
constexpr float s4 = -0.000180372997f;  // 0xB93D2282
constexpr float s5 = -0.111775167f;  // 0xBDE4EA61
constexpr float s6 = -0.003749653f;  // 0xBB75BCBD
constexpr float s7 = 0.0347987488f;  // 0x3D0E8922
constexpr float s8 = -0.00949725974f;  // 0xBC1B9A65

// erfc on [1/2, 1), direct in t = x - 3/4
constexpr float h0 = 0.288844377f;  // 0x3E93E369
constexpr float h1 = -0.642931104f;  // 0xBF249722
constexpr float h2 = 0.482198089f;  // 0x3EF6E2AB
constexpr float h3 = -0.0267883744f;  // 0xBCDB734B
constexpr float h4 = -0.150685698f;  // 0xBE1A4D5A
constexpr float h5 = 0.05321794f;  // 0x3D59FB0E
constexpr float h6 = 0.0268409438f;  // 0x3CDBE18A
constexpr float h7 = -0.0178932399f;  // 0xBC9294D8
constexpr float h8 = -0.00206397544f;  // 0xBB0743C3

// erfc on [1, 2): e^{x^2} erfc(x) in t = x - 3/2
constexpr float m0 = 0.321585417f;  // 0x3EA4A6D8
constexpr float m1 = -0.163622916f;  // 0xBE278CC4
constexpr float m2 = 0.0761510283f;  // 0x3D9BF512
constexpr float m3 = -0.0329309069f;  // 0xBD06E28F
constexpr float m4 = 0.0133776329f;  // 0x3C5B2DDC
constexpr float m5 = -0.00514598005f;  // 0xBBA89F9C
constexpr float m6 = 0.00188286905f;  // 0x3AF6CA9A
constexpr float m7 = -0.000661286933f;  // 0xBA2D5A37
constexpr float m8 = 0.000238106906f;  // 0x3979AC56
constexpr float m9 = -7.65395889e-05f;  // 0xB8A083E1

// erfc on [2, 4): e^{x^2} erfc(x) in t = x - 3
constexpr float n0 = 0.179001153f;  // 0x3E374C14
constexpr float n1 = -0.0543722622f;  // 0xBD5EB573
constexpr float n2 = 0.0158843696f;  // 0x3C821FF0
constexpr float n3 = -0.00447943108f;  // 0xBB92C831
constexpr float n4 = 0.001223039f;  // 0x3AA04E61
constexpr float n5 = -0.000324122841f;  // 0xB9A9EF08
constexpr float n6 = 8.35538667e-05f;  // 0x38AF39A4
constexpr float n7 = -2.09986792e-05f;  // 0xB7B02652
constexpr float n8 = 5.14784642e-06f;  // 0x36ACBBAA
constexpr float n9 = -1.21818323e-06f;  // 0xB5A38075
constexpr float n10 = 2.86500637e-07f;  // 0x3499D059
constexpr float n11 = -7.82825964e-08f;  // 0xB3A81C50
constexpr float n12 = 1.73633925e-08f;  // 0x32952681

// erfc on [4, zero_threshold): u*Q(u) + tail_c0, u = 1/x^2
constexpr float t0 = -0.282102227f;  // 0xBE906FB4
constexpr float t1 = 0.423859f;  // 0x3ED9040C
constexpr float t2 = -1.09077835f;  // 0xBF8B9EA0
constexpr float t3 = 4.45063782f;  // 0x408E6BA0
constexpr float t4 = -23.7588749f;  // 0xC1BE122D
constexpr float t5 = 83.2344589f;  // 0x42A6780B

constexpr float tail_c0 = 0.564189613f;  // 0x3F106EBB, float32(1/sqrt(pi)) pinned

constexpr float saturation = 3.9192059f;  // 0x407AD445, erf rounds to 1 from here
constexpr float zero_threshold = 10.0541954f;  // 0x4120DDFC, erfc rounds to +0 from here
constexpr float subnormal_onset = 9.19454956f;  // 0x41131CE0, erfc is subnormal here

}  // namespace erf_coeffs

/// sin, cos and sincos: the first functions whose reduction has a period,
/// not a power of two, and the first two-output entry of the measurement.
///
/// The reduction is two-staged and the boundary is measured, not assumed:
/// below |x| = 2^24 the quotient q = round(x*2/pi) is an exact integer in
/// float32, so a compensated Cody-Waite carries r = x - q*pi/2 to about
/// 2^-48 through the cancellation; at and above it q no longer fits and the
/// Payne-Hanek stage multiplies the 24-bit significand by 7 limbs of
/// 2/pi. `docs/error-tables.md` records how the bound behaves on each side.
///
/// The stage-1 constants are not fitted: pi/2 = p0 + p1 + p2 with the three
/// float32 roundings above, and 2/pi = hi + lo, both rendered here. The
/// quotient is rounded from hi + lo instead of one product, because one
/// float32 product at |q| = 2^23 is off by a whole unit and the rounding
/// would decide the quadrant from noise.
///
/// The polynomials are Remez fits on a relative-error metric at 40 decimal
/// digits in z = r^2, degrees 4 and 4, over |r| <= 0.883: wider than pi/4
/// because a quotient at a half-integer can round to either neighbour and
/// the far side lands there. Modelled on 4001 reduced arguments: sin 1 ULP
/// (97.15 % exactly rounded), cos 1 ULP (94.65 % exactly rounded).
/// The declared bounds are the golden measurement, not this model.
namespace trig_coeffs {

// pi/2 = p0 + p1 + p2, three float32 roundings of the same value
constexpr float pi_over_two_0 = 1.57079637f;  // 0x3FC90FDB
constexpr float pi_over_two_1 = -4.37113883e-08f;  // 0xB33BBD2E
constexpr float pi_over_two_2 = -1.71512451e-15f;  // 0xA6F72CED

// 2/pi = hi + lo: the quotient of the reduction, to 48 bits
constexpr float two_over_pi_hi = 0.636619747f;  // 0x3F22F983
constexpr float two_over_pi_lo = 2.5682553e-08f;  // 0x32DC9C88

// Payne-Hanek: 2/pi = sum(two_over_pi_i * 2^(-32*(i+1))), 7 limbs
// Scalars, not an array: nvcc does not allow a host constexpr array in device
// code, and the product in trig.h adds one limb per line instead.
constexpr int payne_hanek_words = 7;
constexpr std::uint32_t two_over_pi_0 = 0xA2F9836Eu;
constexpr std::uint32_t two_over_pi_1 = 0x4E441529u;
constexpr std::uint32_t two_over_pi_2 = 0xFC2757D1u;
constexpr std::uint32_t two_over_pi_3 = 0xF534DDC0u;
constexpr std::uint32_t two_over_pi_4 = 0xDB629599u;
constexpr std::uint32_t two_over_pi_5 = 0x3C439041u;
constexpr std::uint32_t two_over_pi_6 = 0xFE5163ABu;

// sin(r) = r + r*z*S(z) and cos(r) = 1 + z*C(z), z = r^2
constexpr float sin_0 = -0.166666672f;  // 0xBE2AAAAB
constexpr float sin_1 = 0.00833333377f;  // 0x3C088889
constexpr float sin_2 = -0.000198412643f;  // 0xB9500CFD
constexpr float sin_3 = 2.75551929e-06f;  // 0x3638EB76
constexpr float sin_4 = -2.47404159e-08f;  // 0xB2D484C0

constexpr float cos_0 = -0.5f;  // 0xBF000000
constexpr float cos_1 = 0.0416666679f;  // 0x3D2AAAAB
constexpr float cos_2 = -0.00138888811f;  // 0xBAB60B5A
constexpr float cos_3 = 2.47988173e-05f;  // 0x37D0070E
constexpr float cos_4 = -2.71519781e-07f;  // 0xB491C565

}  // namespace trig_coeffs

/// atan, atan2, asin and acos: the first two-argument golden file, and the
/// only header where the constant is part of the answer. `atan` runs on
/// [0, 1] after the reciprocal fold; `atan2` calls the same core on
/// the ratio min(|y|, |x|) / max(|y|, |x|), in [0, 1], and above
/// tan(pi/8) the identity
/// atan(t) = pi/4 + atan((t-1)/(t+1)) brings the argument back below it,
/// so the polynomial is fitted on |u| <= 0.42 rather than on the whole
/// unit interval. That reduction is what keeps the sum of coefficient
/// renderings off the last point; fitting [0, 1] directly costs a degree
/// and measures 3 ULP in the model.
///
/// `asin` is split at 0.5, where the derivative still behaves: above it
/// s = sqrt((1-|x|)/2) brings the polynomial back to [0, 0.5] and the
/// answer is pi/2 - 2*asin(s). Near 1 the derivative is unbounded, and
/// this is the form that keeps the *relative* error bounded: the sqrt is
/// correctly rounded, and the factor of two is exact. `acos` uses the
/// same s with the complement of the angle, never `pi/2 - asin` near 1,
/// where that subtraction would cancel.
///
/// The constants are hi + lo pairs of floats: an angle near an axis is
/// the constant minus a correction, and one float32 of pi would put its
/// own half ULP into every such result. The low word is the float32
/// residual of the 40-digit value.
///
/// Modelled over the assembled pipelines: atan 2 ULP on 4001 points of
/// [0, 1] (82.33 % exactly rounded), asin 2 ULP (86.13 % exactly
/// rounded, 2 ULP near 1), acos 1 ULP (90.23 % exactly rounded,
/// 1 ULP near 1), atan2 1 ULP on 1500 pairs (98.20 % exactly rounded).
/// The declared bounds are the golden measurement, not these models.
namespace inverse_trig_coeffs {

// pi/2 = hi + lo, pi = hi + lo, pi/4 = hi + lo
constexpr float pi_over_two_hi = 1.57079637f;  // 0x3FC90FDB
constexpr float pi_over_two_lo = -4.37113883e-08f;  // 0xB33BBD2E
constexpr float pi_hi = 3.14159274f;  // 0x40490FDB
constexpr float pi_lo = -8.74227766e-08f;  // 0xB3BBBD2E
constexpr float pi_over_four_hi = 0.785398185f;  // 0x3F490FDB
constexpr float pi_over_four_lo = -2.18556941e-08f;  // 0xB2BBBD2E

// The same constants rounded once, where only the final value is used.
constexpr float pi = 3.14159274f;  // 0x40490FDB
constexpr float pi_over_four = 0.785398185f;  // 0x3F490FDB
constexpr float three_pi_over_four = 2.3561945f;  // 0x4016CBE4

// atan(t) = pi/4 + atan((t-1)/(t+1)) above tan(pi/8)
constexpr float atan_split = 0.414213568f;  // 0x3ED413CD, tan(pi/8)
constexpr std::uint32_t atan_split_bits = 0x3ED413CDu;
// atan(x) rounds to pi/2 from here: the complement guard
constexpr std::uint32_t atan_saturation_bits = 0x4C700518u;

// atan(x) = x * P(x^2) on |x| <= 0.42, degree 6
constexpr float atan_0 = 1.0f;  // 0x3F800000
constexpr float atan_1 = -0.333333313f;  // 0xBEAAAAAA
constexpr float atan_2 = 0.199998707f;  // 0x3E4CCC76
constexpr float atan_3 = -0.142812327f;  // 0xBE123D65
constexpr float atan_4 = 0.110360272f;  // 0x3DE20491
constexpr float atan_5 = -0.0843077451f;  // 0xBDACA98A
constexpr float atan_6 = 0.0465362556f;  // 0x3D3E9CCD

// asin(x) = x + x*z*S(z) on |x| <= 0.5, degree 5
constexpr float asin_0 = 0.166666657f;  // 0x3E2AAAAA
constexpr float asin_1 = 0.0750009865f;  // 0x3D999A1E
constexpr float asin_2 = 0.0445981063f;  // 0x3D36AC81
constexpr float asin_3 = 0.0311153214f;  // 0x3CFEE58F
constexpr float asin_4 = 0.0170816518f;  // 0x3C8BEED2
constexpr float asin_5 = 0.0337997191f;  // 0x3D0A7193

}  // namespace inverse_trig_coeffs

/// cbrt: exponent mod 3 on the bits, one polynomial on [1, 8) in the
/// centred variable t = y - 4.5, then one Newton step in residual form
/// (`residual = y - q2*q` as one fma), the final 2^k scaling an exact
/// exponent-field move. The polynomial is a Remez fit on a relative-error
/// metric, degree 10, 5 iteration(s), converged, residual 7.98e-06; modelled 1 ULP
/// on 8001 points of [1, 8) (90.89 % exactly rounded). The declared bound is
/// the golden measurement, not this model.
namespace cbrt_coeffs {

constexpr float center = 4.5f;  // 0x40900000, 4.5

// cbrt(y) = P(y - center) on y in [1, 8), degree 10
constexpr float c0 = 1.65097535f;  // 0x3FD35329
constexpr float c1 = 0.122312523f;  // 0x3DFA7EFD
constexpr float c2 = -0.00911121909f;  // 0xBC154739
constexpr float c3 = 0.00108808849f;  // 0x3A8E9E31
constexpr float c4 = -0.000127519306f;  // 0xB905B6B4
constexpr float c5 = 3.99548117e-05f;  // 0x38279527
constexpr float c6 = -1.46614402e-05f;  // 0xB775FA68
constexpr float c7 = -1.2715966e-06f;  // 0xB5AAABBA
constexpr float c8 = 9.6307997e-07f;  // 0x3581432D
constexpr float c9 = 1.57820764e-07f;  // 0x34297571
constexpr float c10 = -5.42561267e-08f;  // 0xB369073E

}  // namespace cbrt_coeffs

}  // namespace detail
}  // namespace ulpgrad
