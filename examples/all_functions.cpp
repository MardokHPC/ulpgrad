// examples/all_functions.cpp: every public function in one file, built by CI on every host job.
#include <cstdio>

#include <ulpgrad/complex.h>
#include <ulpgrad/erf.h>
#include <ulpgrad/exp.h>
#include <ulpgrad/fma.h>
#include <ulpgrad/fp64/erf.h>
#include <ulpgrad/fp64/exp.h>
#include <ulpgrad/fp64/fma.h>
#include <ulpgrad/fp64/hyperbolic.h>
#include <ulpgrad/fp64/inverse_hyperbolic.h>
#include <ulpgrad/fp64/inverse_trig.h>
#include <ulpgrad/fp64/log.h>
#include <ulpgrad/fp64/minmax.h>
#include <ulpgrad/fp64/pow.h>
#include <ulpgrad/fp64/predicates.h>
#include <ulpgrad/fp64/remainder.h>
#include <ulpgrad/fp64/roots.h>
#include <ulpgrad/fp64/rounding.h>
#include <ulpgrad/fp64/rsqrt.h>
#include <ulpgrad/fp64/sign.h>
#include <ulpgrad/fp64/trig.h>
#include <ulpgrad/gelu.h>
#include <ulpgrad/hyperbolic.h>
#include <ulpgrad/hypot.h>
#include <ulpgrad/inverse_hyperbolic.h>
#include <ulpgrad/inverse_trig.h>
#include <ulpgrad/log.h>
#include <ulpgrad/minmax.h>
#include <ulpgrad/pow.h>
#include <ulpgrad/predicates.h>
#include <ulpgrad/remainder.h>
#include <ulpgrad/roots.h>
#include <ulpgrad/rounding.h>
#include <ulpgrad/rsqrt.h>
#include <ulpgrad/sigmoid.h>
#include <ulpgrad/sign.h>
#include <ulpgrad/silu.h>
#include <ulpgrad/tanh.h>
#include <ulpgrad/trig.h>

float all_of_them(float x, float y) {
    // float32: forty-seven functions, every header compiles for host and device
    float ex   = ulpgrad::exp(x);        // 1 ULP flat, and the same bound under -ftz=true
    float ex2  = ulpgrad::exp2(x);       // the binary one: the reduction is exact, so less work
    float exm1 = ulpgrad::expm1(x);      // e^x - 1 without cancellation: 1e-30 comes back exact
    float rsq  = ulpgrad::rsqrt(x);      // no division, no SFU: three Newton steps, even exponent
    float sqr  = ulpgrad::sqrt(x);       // correctly rounded, the exponent split on the bits
    float cb   = ulpgrad::cbrt(x);       // exponent mod 3, one fitted polynomial and one Newton step
    float ln   = ulpgrad::log(x);        // one reduction, one atanh series
    float lg2  = ulpgrad::log2(x);       // the same series, scaled by log2(e)
    float lg10 = ulpgrad::log10(x);      // the same series, scaled by log10(e) with hi+lo
    float ln1p = ulpgrad::log1p(x);      // the one to use for log(1 + x): 1e-30 comes back exact
    float th   = ulpgrad::tanh(x);       // polynomial below 0.5, one exp2 and one division above it
    float sh   = ulpgrad::sinh(x);       // expm1 near zero, half exp(|x|) in the tail
    float ch   = ulpgrad::cosh(x);       // even, one rounding: 1 + (expm1(x) + expm1(-x))/2
    float sg   = ulpgrad::sigmoid(x);    // 1/(1+e^-x): two branches, so the tail never overflows
    float sw   = ulpgrad::silu(x);       // x*sigmoid(x), tail scaled once, subnormal stays tight
    float ge   = ulpgrad::gelu_tanh(x);  // the tanh approximation: hi+lo argument, 4 ULP worst
    float ef   = ulpgrad::erf(x);        // odd, and +-0 in gives +-0 out
    float ec   = ulpgrad::erfc(x);       // its own fits: `1 - erf` would cancel eight bits at x = 2
    float sn   = ulpgrad::sin(x);        // 1 ULP: the reduction is what buys it, not the polynomial
    float cs   = ulpgrad::cos(x);        // the same reduction, the other polynomial
    float sn2 = 0.0f, cs2 = 0.0f;        // declared first: sincos writes them
    ulpgrad::sincos(x, &sn2, &cs2);      // one reduction, both answers, same bits as sin and cos
    float tn   = ulpgrad::tan(x);        // the same reduction, then sin over cos on the bits
    float at2  = ulpgrad::atan2(y, x);   // the angle of (x, y), quadrant decided on the bits
    float atn  = ulpgrad::atan(x);       // odd; above one the reciprocal goes through divide_scaled
    float ash  = ulpgrad::asinh(x);      // log1p(a + a^2/(1+sqrt(1+a^2))) below 2^32
    float ach  = ulpgrad::acosh(1.0f + x);  // domain x >= 1; log1p near 1, ln(2x) above 2^32
    float ath  = ulpgrad::atanh(x);      // domain |x| < 1; 0.5 log1p(2x/(1-x)), odd
    float as   = ulpgrad::asin(x);       // half-angle reduction above 0.5
    float ac   = ulpgrad::acos(x);       // the same, and never pi/2 - asin near 1
    float hy   = ulpgrad::hypot(x, y);   // larger magnitude factored out: x^2 + y^2 never formed
    float pw   = ulpgrad::pow(x, y);     // exp(y*ln x) in binary64 inside: 1 ULP on the sample
    float fm   = ulpgrad::fmod(x, y);    // exact integer remainder on the bits, sign of x
    float rm   = ulpgrad::remainder(x, y);  // nearest-even quotient, exact, |r| <= |y|/2
    float fm2  = ulpgrad::fma(x, y, y);  // x*y + y once: ULPGRAD_FMA fast path, exact fallback
    float ab   = ulpgrad::abs(x);        // bit-level sign clear, payload preserved
    float csg  = ulpgrad::copysign(x, y);  // magnitude of x, sign of y
    bool  inan = ulpgrad::isnan(x);      // bit-level classification predicates
    bool  iinf = ulpgrad::isinf(x);
    bool  ifin = ulpgrad::isfinite(x);
    float cl   = ulpgrad::ceil(x);       // bit-level exact integer rounding, no FPU mode
    float fl   = ulpgrad::floor(x);
    float tc   = ulpgrad::trunc(x);
    float rn   = ulpgrad::round(x);      // halfway away from zero
    long  lr   = ulpgrad::lround(x);     // exact in range, LONG_MIN outside/NaN/inf
    long long llr = ulpgrad::llround(x); // exact in range, LLONG_MIN outside/NaN/inf
    float mn   = ulpgrad::min(x, y);     // fmin semantics: one NaN selects the other operand
    float mx   = ulpgrad::max(x, y);     // fmax semantics: min(+-0) = -0, max(+-0) = +0

    // complex float32: twenty-six functions and seven operators, componentwise on the bits
    ulpgrad::complex z{x, y};
    ulpgrad::complex w{y, x};
    float cz_abs = ulpgrad::abs(z);      // hypot(re, im): an infinity wins over a NaN
    float cz_arg = ulpgrad::arg(z);      // atan2(im, re), NaN payload per argument order
    float cz_norm = ulpgrad::norm(z);    // re*re + im*im with the IEEE multiply and add
    ulpgrad::complex cz_conj = ulpgrad::conj(z);    // imaginary sign flipped on the bits
    ulpgrad::complex cz_proj = ulpgrad::proj(z);    // infinite -> (+inf, copysign(+0, im))
    ulpgrad::complex cz_polar = ulpgrad::polar(x, y);  // rho * (cos theta, sin theta)
    ulpgrad::complex cz_add = z + w;     // exact componentwise IEEE add
    ulpgrad::complex cz_sub = z - w;     // exact componentwise subtract
    ulpgrad::complex cz_neg = -z;        // sign flip on the bits
    ulpgrad::complex cz_mul = z * w;     // paired NaN rule, Smith-free formula
    ulpgrad::complex cz_div = z / w;     // Smith on the bits with power-of-two prescaling
    bool cz_eq = z == w;                 // bit-level IEEE equality without NaN
    bool cz_ne = z != w;                 // negation of ==
    // complex analytic functions: principal branches, bit-pinned specials, binary64 helpers inside
    ulpgrad::complex cz_exp = ulpgrad::exp(z);        // e^re * (cos im, sin im)
    ulpgrad::complex cz_log = ulpgrad::log(z);        // log|z|, atan2(im, re)
    ulpgrad::complex cz_log2 = ulpgrad::log2(z);      // scaled in hi + lo
    ulpgrad::complex cz_log10 = ulpgrad::log10(z);    // scaled in hi + lo
    ulpgrad::complex cz_sqrt = ulpgrad::sqrt(z);      // exponent split on the bits
    ulpgrad::complex cz_rsqrt = ulpgrad::rsqrt(z);    // (1, 0) / sqrt(z), (+inf, +0) at zero
    ulpgrad::complex cz_pow = ulpgrad::pow(z, w);     // P1-P8: squaring for integer w, exp(w log z) else
    ulpgrad::complex cz_sin = ulpgrad::sin(z);        // sin re cosh im, cos re sinh im
    ulpgrad::complex cz_cos = ulpgrad::cos(z);        // cos re cosh im, -sin re sinh im
    ulpgrad::complex cz_sc_sin{0.0f, 0.0f};
    ulpgrad::complex cz_sc_cos{0.0f, 0.0f};
    ulpgrad::sincos(z, &cz_sc_sin, &cz_sc_cos);       // same bits as sin and cos
    ulpgrad::complex cz_tan = ulpgrad::tan(z);        // cancellation-free fraction
    ulpgrad::complex cz_asin = ulpgrad::asin(z);      // |1+z|/|1-z| core in binary64
    ulpgrad::complex cz_acos = ulpgrad::acos(z);      // same core, principal branch
    ulpgrad::complex cz_atan = ulpgrad::atan(z);      // stable scalar real/imag formulas
    ulpgrad::complex cz_sinh = ulpgrad::sinh(z);      // sinh re cos im, cosh re sin im
    ulpgrad::complex cz_cosh = ulpgrad::cosh(z);      // cosh re cos im, sinh re sin im
    ulpgrad::complex cz_tanh = ulpgrad::tanh(z);      // cancellation-free fraction
    ulpgrad::complex cz_asinh = ulpgrad::asinh(z);    // -i asin(i z) through the stable core
    ulpgrad::complex cz_acosh = ulpgrad::acosh(z);    // i acos(z), pi shift on the left cut
    ulpgrad::complex cz_atanh = ulpgrad::atanh(z);    // log1p ratio and two atan2

    // float64, opt-in: thirty-nine functions, their own table
    double dex = ulpgrad::fp64::exp(0.5);  // the float32 method one word size up
    double dlg = ulpgrad::fp64::log(1.0);  // +0
    double dab = ulpgrad::fp64::abs(-0.5);  // bit-level sign clear, payload preserved
    double dcs = ulpgrad::fp64::copysign(0.5, -1.0);  // magnitude of the first, sign of the second
    bool   dinan = ulpgrad::fp64::isnan(0.5);  // bit-level classification on the 64-bit pattern
    bool   diinf = ulpgrad::fp64::isinf(0.5);
    bool   difin = ulpgrad::fp64::isfinite(0.5);
    double dcl = ulpgrad::fp64::ceil(0.5);  // exact integer rounding on the bits, no FPU mode
    double dfl = ulpgrad::fp64::floor(0.5);
    double dtc = ulpgrad::fp64::trunc(0.5);
    double drn = ulpgrad::fp64::round(0.5);  // halfway away from zero
    long   dlr = ulpgrad::fp64::lround(0.5);  // exact in range, LONG_MIN outside/NaN/inf
    long long dllr = ulpgrad::fp64::llround(0.5);  // exact in range, LLONG_MIN outside/NaN/inf
    double dmn = ulpgrad::fp64::min(0.5, -0.75);  // fmin semantics on the bits
    double dmx = ulpgrad::fp64::max(0.5, -0.75);  // fmax semantics on the bits
    double dfm = ulpgrad::fp64::fma(1.0, 2.0, 3.0);  // one rounding on the exact 106-bit product
    double dfd = ulpgrad::fp64::fmod(7.0, 3.0);  // exact remainder, sign of the first argument
    double drm = ulpgrad::fp64::remainder(7.0, 3.0);  // nearest-even quotient on the bits
    double dsq = ulpgrad::fp64::sqrt(9.0);  // the hardware step, exponent split on the bits
    double drs = ulpgrad::fp64::rsqrt(4.0);  // bit-trick guess and four Newton steps
    double dcb = ulpgrad::fp64::cbrt(8.0);  // exponent mod 3, one fit and one Newton step
    double dlg2 = ulpgrad::fp64::log2(8.0);  // the log series scaled by log2(e) with hi+lo
    double dlg10 = ulpgrad::fp64::log10(100.0);  // the same series scaled by log10(e)
    double dsn = ulpgrad::fp64::sin(0.5);  // Cody-Waite below 2^27, Payne-Hanek above
    double dco = ulpgrad::fp64::cos(0.5);  // the same reduction and polynomial pair
    double dsn2 = 0.0;
    double dco2 = 0.0;
    ulpgrad::fp64::sincos(0.5, &dsn2, &dco2);  // one reduction, both results
    double dtn = ulpgrad::fp64::tan(0.5);  // stacked sin over cos, sign on the bits
    double dat = ulpgrad::fp64::atan(0.5);  // pi/4 + atan((t-1)/(t+1)) above tan(pi/8)
    double da2 = ulpgrad::fp64::atan2(0.5, -0.75);  // the angle of (x, y), boundaries on bits
    double das = ulpgrad::fp64::asin(0.5);  // polynomial at 0.5, half-angle above it
    double dac = ulpgrad::fp64::acos(0.5);  // the complement, never pi/2 - asin near 1
    double dsh = ulpgrad::fp64::sinh(0.5);  // expm1 identity below 20, half exp above
    double dch = ulpgrad::fp64::cosh(0.5);  // 1 + t*u/2, so cosh never cancels
    double dth = ulpgrad::fp64::tanh(0.5);  // expm1(2x)/(expm1(2x) + 2), +-1 when saturated
    double dnh = ulpgrad::fp64::asinh(0.5);  // log1p(a + a^2/(1 + sqrt(1 + a^2)))
    double dcc = ulpgrad::fp64::acosh(2.0);  // log1p(t + sqrt(t(x + 1))), t = x - 1
    double dta = ulpgrad::fp64::atanh(0.5);  // 0.5 log1p(2a/(1 - a)), +-inf at +-1
    double def = ulpgrad::fp64::erf(0.5);  // x*P(x^2) below 1, 1 - e^{-x^2}F above
    double dpw = ulpgrad::fp64::pow(0.5, -0.75);  // exp(y*ln|x|): double-double log, full table

    // one sum so that no result is an unused local under /W4 /WX or -Werror
    return ex + ex2 + exm1 + rsq + sqr + cb + ln + lg2 + lg10 + ln1p + th + sh + ch + sg + sw +
           ge + ef + ec + sn + cs + sn2 + cs2 + tn + at2 + atn + ash + ach + ath + as + ac + hy +
           pw + fm + rm + fm2 + ab + csg + static_cast<float>(inan) + static_cast<float>(iinf) +
           static_cast<float>(ifin) + cl + fl + tc + rn + static_cast<float>(lr) +
           static_cast<float>(llr) + mn + mx + cz_abs + cz_arg + cz_norm + cz_conj.re + cz_conj.im +
           cz_proj.re + cz_proj.im + cz_polar.re + cz_polar.im + cz_add.re + cz_add.im +
           cz_sub.re + cz_sub.im + cz_neg.re + cz_neg.im + cz_mul.re + cz_mul.im + cz_div.re +
           cz_div.im + static_cast<float>(cz_eq) + static_cast<float>(cz_ne) +
           cz_exp.re + cz_exp.im + cz_log.re + cz_log.im + cz_log2.re + cz_log2.im +
           cz_log10.re + cz_log10.im + cz_sqrt.re + cz_sqrt.im + cz_rsqrt.re + cz_rsqrt.im +
           cz_pow.re + cz_pow.im + cz_sin.re + cz_sin.im + cz_cos.re + cz_cos.im +
           cz_sc_sin.re + cz_sc_sin.im + cz_sc_cos.re + cz_sc_cos.im + cz_tan.re + cz_tan.im +
           cz_asin.re + cz_asin.im + cz_acos.re + cz_acos.im + cz_atan.re + cz_atan.im +
           cz_sinh.re + cz_sinh.im + cz_cosh.re + cz_cosh.im + cz_tanh.re + cz_tanh.im +
           cz_asinh.re + cz_asinh.im + cz_acosh.re + cz_acosh.im + cz_atanh.re + cz_atanh.im +
           static_cast<float>(dex) + static_cast<float>(dlg) +
           static_cast<float>(dab) + static_cast<float>(dcs) + static_cast<float>(dinan) +
           static_cast<float>(diinf) + static_cast<float>(difin) + static_cast<float>(dcl) +
           static_cast<float>(dfl) + static_cast<float>(dtc) + static_cast<float>(drn) +
           static_cast<float>(dlr) + static_cast<float>(dllr) + static_cast<float>(dmn) +
           static_cast<float>(dmx) + static_cast<float>(dfm) + static_cast<float>(dfd) +
           static_cast<float>(drm) + static_cast<float>(dsq) + static_cast<float>(drs) +
           static_cast<float>(dcb) + static_cast<float>(dlg2) + static_cast<float>(dlg10) +
           static_cast<float>(dsn) + static_cast<float>(dco) + static_cast<float>(dsn2) +
           static_cast<float>(dco2) + static_cast<float>(dtn) + static_cast<float>(dat) +
           static_cast<float>(da2) + static_cast<float>(das) + static_cast<float>(dac) +
           static_cast<float>(dsh) + static_cast<float>(dch) + static_cast<float>(dth) +
           static_cast<float>(dnh) + static_cast<float>(dcc) + static_cast<float>(dta) +
           static_cast<float>(def) + static_cast<float>(dpw);
}

int main() {
    std::printf("sum of the 151 results at (0.5, -0.75): %.9g\n",
                static_cast<double>(all_of_them(0.5f, -0.75f)));
    return 0;
}
