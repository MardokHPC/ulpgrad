// examples/all_functions.cpp: every public function in one file, built by CI on every host job.
#include <cstdio>

#include <ulpgrad/erf.h>
#include <ulpgrad/exp.h>
#include <ulpgrad/fma.h>
#include <ulpgrad/fp64/exp.h>
#include <ulpgrad/fp64/log.h>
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

    // float64, opt-in: two functions, their own table
    double dex = ulpgrad::fp64::exp(0.5);  // the float32 method one word size up
    double dlg = ulpgrad::fp64::log(1.0);  // +0

    // one sum so that no result is an unused local under /W4 /WX or -Werror
    return ex + ex2 + exm1 + rsq + sqr + cb + ln + lg2 + lg10 + ln1p + th + sh + ch + sg + sw +
           ge + ef + ec + sn + cs + sn2 + cs2 + tn + at2 + atn + ash + ach + ath + as + ac + hy +
           pw + fm + rm + fm2 + ab + csg + static_cast<float>(inan) + static_cast<float>(iinf) +
           static_cast<float>(ifin) + cl + fl + tc + rn + static_cast<float>(lr) +
           static_cast<float>(llr) + mn + mx + static_cast<float>(dex) + static_cast<float>(dlg);
}

int main() {
    std::printf("sum of the fifty results at (0.5, -0.75): %.9g\n",
                static_cast<double>(all_of_them(0.5f, -0.75f)));
    return 0;
}
