// tests/oneapi/sycl_smoke.cpp: compiled with icpx -fsycl by the oneAPI CI job.
// Every public header in one kernel; host and device must agree bit for bit.
#pragma clang fp reassociate(off) contract(off)  // icpx's fast model breaks the host reference
#include <sycl/sycl.hpp>

#include <ulpgrad/complex.h>
#include <ulpgrad/config.h>
#include <ulpgrad/erf.h>
#include <ulpgrad/exp.h>
#include <ulpgrad/fma.h>
#include <ulpgrad/fp64/complex.h>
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
#include <ulpgrad/fp64/tables64.h>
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
#include <ulpgrad/tables.h>
#include <ulpgrad/tanh.h>
#include <ulpgrad/trig.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>

#if defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
#endif

namespace {

constexpr std::size_t kPoints = 5;
constexpr std::size_t kStride = 512;

// kinds: host only, 0 = float32, 1 = binary64, 2 = integer or flag; device passes nullptr.
template <typename Output>
struct Sink {
    Output out;
    std::size_t base;
    std::size_t index;
    std::uint8_t* kinds;

    void mark(std::uint8_t kind) noexcept {
        if (kinds != nullptr) {
            kinds[base + index] = kind;
        }
    }
    void f32(float value) noexcept {
        mark(0);
        out[base + index++] =
            static_cast<std::uint64_t>(ulpgrad::detail::float_to_bit_pattern(value));
    }
    void f64(double value) noexcept {
        mark(1);
        out[base + index++] = ulpgrad::fp64::detail::double_to_bit_pattern(value);
    }
    void u64(std::uint64_t value) noexcept {
        mark(2);
        out[base + index++] = value;
    }
    void flag(bool value) noexcept {
        mark(2);
        out[base + index++] = value ? 1u : 0u;
    }
    void cf32(ulpgrad::complex value) noexcept {
        f32(value.re);
        f32(value.im);
    }
    void cf64(ulpgrad::fp64::complex value) noexcept {
        f64(value.re);
        f64(value.im);
    }
};

// icpx lowers a direct call named sqrt to fpbuiltin sqrt: a negative input returns -NaN.
bool same_result(std::uint64_t got, std::uint64_t expected, std::uint8_t kind) noexcept {
    if (got == expected) {
        return true;
    }
    if (kind == 0) {
        const std::uint32_t g = static_cast<std::uint32_t>(got);
        const std::uint32_t e = static_cast<std::uint32_t>(expected);
        return (g & 0x7F800000u) == 0x7F800000u && (g & 0x007FFFFFu) != 0u &&
               (e & 0x7F800000u) == 0x7F800000u && (e & 0x007FFFFFu) != 0u;
    }
    if (kind == 1) {
        const std::uint64_t g = got & 0x7FFFFFFFFFFFFFFFull;
        const std::uint64_t e = expected & 0x7FFFFFFFFFFFFFFFull;
        return g > 0x7FF0000000000000ull && e > 0x7FF0000000000000ull;
    }
    return false;
}

template <typename SinkT>
inline void compute_f32(float x, SinkT& s) {
    s.f32(ulpgrad::exp(x));
    s.f32(ulpgrad::expm1(x));
    s.f32(ulpgrad::exp2(x));
    s.f32(ulpgrad::log(x));
    s.f32(ulpgrad::log2(x));
    s.f32(ulpgrad::log10(x));
    s.f32(ulpgrad::log1p(x));
    s.f32(ulpgrad::sqrt(x));
    s.f32(ulpgrad::cbrt(x));
    s.f32(ulpgrad::rsqrt(x));
    s.f32(ulpgrad::pow(x, 2.0f));
    s.f32(ulpgrad::sin(x));
    s.f32(ulpgrad::cos(x));
    s.f32(ulpgrad::tan(x));
    {
        float sine = 0.0f;
        float cosine = 0.0f;
        ulpgrad::sincos(x, &sine, &cosine);
        s.f32(sine);
        s.f32(cosine);
    }
    s.f32(ulpgrad::asin(x));
    s.f32(ulpgrad::acos(x));
    s.f32(ulpgrad::atan(x));
    s.f32(ulpgrad::atan2(x, 0.5f));
    s.f32(ulpgrad::sinh(x));
    s.f32(ulpgrad::cosh(x));
    s.f32(ulpgrad::tanh(x));
    s.f32(ulpgrad::asinh(x));
    s.f32(ulpgrad::acosh(x));
    s.f32(ulpgrad::atanh(x));
    s.f32(ulpgrad::erf(x));
    s.f32(ulpgrad::erfc(x));
    s.f32(ulpgrad::sigmoid(x));
    s.f32(ulpgrad::silu(x));
    s.f32(ulpgrad::gelu_tanh(x));
    s.f32(ulpgrad::fma(x, 2.0f, 0.5f));
    s.f32(ulpgrad::fmod(x, 0.75f));
    s.f32(ulpgrad::remainder(x, 0.75f));
    s.f32(ulpgrad::hypot(x, 0.5f));
    s.f32(ulpgrad::ceil(x));
    s.f32(ulpgrad::floor(x));
    s.f32(ulpgrad::trunc(x));
    s.f32(ulpgrad::round(x));
    s.u64(static_cast<std::uint64_t>(ulpgrad::lround(x)));
    s.u64(static_cast<std::uint64_t>(ulpgrad::llround(x)));
    s.f32(ulpgrad::min(x, 0.5f));
    s.f32(ulpgrad::max(x, 0.5f));
    s.flag(ulpgrad::isnan(x));
    s.flag(ulpgrad::isinf(x));
    s.flag(ulpgrad::isfinite(x));
    s.f32(ulpgrad::abs(x));
    s.f32(ulpgrad::copysign(x, -1.0f));
}

template <typename SinkT>
inline void compute_cf32(ulpgrad::complex z, ulpgrad::complex w, SinkT& s) {
    s.cf32(z + w);
    s.cf32(z - w);
    s.cf32(-z);
    s.cf32(z * w);
    s.cf32(z / w);
    s.flag(z == w);
    s.flag(z != w);
    s.f32(ulpgrad::abs(z));
    s.f32(ulpgrad::arg(z));
    s.cf32(ulpgrad::conj(z));
    s.f32(ulpgrad::norm(z));
    s.cf32(ulpgrad::proj(z));
    s.cf32(ulpgrad::polar(z.re, z.im));
    s.cf32(ulpgrad::exp(z));
    s.cf32(ulpgrad::log(z));
    s.cf32(ulpgrad::log2(z));
    s.cf32(ulpgrad::log10(z));
    s.cf32(ulpgrad::sqrt(z));
    s.cf32(ulpgrad::rsqrt(z));
    s.cf32(ulpgrad::pow(z, w));
    s.cf32(ulpgrad::sin(z));
    s.cf32(ulpgrad::cos(z));
    {
        ulpgrad::complex sine{0.0f, 0.0f};
        ulpgrad::complex cosine{0.0f, 0.0f};
        ulpgrad::sincos(z, &sine, &cosine);
        s.cf32(sine);
        s.cf32(cosine);
    }
    s.cf32(ulpgrad::tan(z));
    s.cf32(ulpgrad::asin(z));
    s.cf32(ulpgrad::acos(z));
    s.cf32(ulpgrad::atan(z));
    s.cf32(ulpgrad::sinh(z));
    s.cf32(ulpgrad::cosh(z));
    s.cf32(ulpgrad::tanh(z));
    s.cf32(ulpgrad::asinh(z));
    s.cf32(ulpgrad::acosh(z));
    s.cf32(ulpgrad::atanh(z));
}

template <typename SinkT>
inline void compute_f64(double x, SinkT& s) {
    s.f64(ulpgrad::fp64::exp(x));
    s.f64(ulpgrad::fp64::log(x));
    s.f64(ulpgrad::fp64::log2(x));
    s.f64(ulpgrad::fp64::log10(x));
    s.f64(ulpgrad::fp64::sqrt(x));
    s.f64(ulpgrad::fp64::cbrt(x));
    s.f64(ulpgrad::fp64::rsqrt(x));
    s.f64(ulpgrad::fp64::pow(x, 2.0));
    s.f64(ulpgrad::fp64::sin(x));
    s.f64(ulpgrad::fp64::cos(x));
    s.f64(ulpgrad::fp64::tan(x));
    {
        double sine = 0.0;
        double cosine = 0.0;
        ulpgrad::fp64::sincos(x, &sine, &cosine);
        s.f64(sine);
        s.f64(cosine);
    }
    s.f64(ulpgrad::fp64::asin(x));
    s.f64(ulpgrad::fp64::acos(x));
    s.f64(ulpgrad::fp64::atan(x));
    s.f64(ulpgrad::fp64::atan2(x, 0.5));
    s.f64(ulpgrad::fp64::sinh(x));
    s.f64(ulpgrad::fp64::cosh(x));
    s.f64(ulpgrad::fp64::tanh(x));
    s.f64(ulpgrad::fp64::asinh(x));
    s.f64(ulpgrad::fp64::acosh(x));
    s.f64(ulpgrad::fp64::atanh(x));
    s.f64(ulpgrad::fp64::erf(x));
    s.f64(ulpgrad::fp64::fma(x, 2.0, 0.5));
    s.f64(ulpgrad::fp64::fmod(x, 0.75));
    s.f64(ulpgrad::fp64::remainder(x, 0.75));
    s.f64(ulpgrad::fp64::ceil(x));
    s.f64(ulpgrad::fp64::floor(x));
    s.f64(ulpgrad::fp64::trunc(x));
    s.f64(ulpgrad::fp64::round(x));
    s.u64(static_cast<std::uint64_t>(ulpgrad::fp64::lround(x)));
    s.u64(static_cast<std::uint64_t>(ulpgrad::fp64::llround(x)));
    s.f64(ulpgrad::fp64::min(x, 0.5));
    s.f64(ulpgrad::fp64::max(x, 0.5));
    s.flag(ulpgrad::fp64::isnan(x));
    s.flag(ulpgrad::fp64::isinf(x));
    s.flag(ulpgrad::fp64::isfinite(x));
    s.f64(ulpgrad::fp64::abs(x));
    s.f64(ulpgrad::fp64::copysign(x, -1.0));
}

template <typename SinkT>
inline void compute_cf64(ulpgrad::fp64::complex z, ulpgrad::fp64::complex w, SinkT& s) {
    s.cf64(z + w);
    s.cf64(z - w);
    s.cf64(-z);
    s.cf64(z * w);
    s.cf64(z / w);
    s.flag(z == w);
    s.flag(z != w);
    s.f64(ulpgrad::fp64::abs(z));
    s.f64(ulpgrad::fp64::arg(z));
    s.cf64(ulpgrad::fp64::conj(z));
    s.f64(ulpgrad::fp64::norm(z));
    s.cf64(ulpgrad::fp64::proj(z));
    s.cf64(ulpgrad::fp64::polar(z.re, z.im));
    s.cf64(ulpgrad::fp64::exp(z));
    s.cf64(ulpgrad::fp64::log(z));
    s.cf64(ulpgrad::fp64::log2(z));
    s.cf64(ulpgrad::fp64::log10(z));
    s.cf64(ulpgrad::fp64::sqrt(z));
    s.cf64(ulpgrad::fp64::rsqrt(z));
    s.cf64(ulpgrad::fp64::pow(z, w));
    s.cf64(ulpgrad::fp64::sin(z));
    s.cf64(ulpgrad::fp64::cos(z));
    {
        ulpgrad::fp64::complex sine{0.0, 0.0};
        ulpgrad::fp64::complex cosine{0.0, 0.0};
        ulpgrad::fp64::sincos(z, &sine, &cosine);
        s.cf64(sine);
        s.cf64(cosine);
    }
    s.cf64(ulpgrad::fp64::tan(z));
    s.cf64(ulpgrad::fp64::asin(z));
    s.cf64(ulpgrad::fp64::acos(z));
    s.cf64(ulpgrad::fp64::atan(z));
    s.cf64(ulpgrad::fp64::sinh(z));
    s.cf64(ulpgrad::fp64::cosh(z));
    s.cf64(ulpgrad::fp64::tanh(z));
    s.cf64(ulpgrad::fp64::asinh(z));
    s.cf64(ulpgrad::fp64::acosh(z));
    s.cf64(ulpgrad::fp64::atanh(z));
}

template <typename SinkT>
inline void compute_point(float xf, double xd, SinkT& s) {
    compute_f32(xf, s);
    compute_cf32(ulpgrad::complex{xf, 0.25f}, ulpgrad::complex{0.75f, -0.5f}, s);
    compute_f64(xd, s);
    compute_cf64(ulpgrad::fp64::complex{xd, 0.25}, ulpgrad::fp64::complex{0.75, -0.5}, s);
    s.u64(static_cast<std::uint64_t>(ulpgrad::exp_max_ulp + ulpgrad::fp64::exp_max_ulp));
}

}  // namespace

int main() {
    float input_f32[kPoints] = {0.5f, 2.0f, -3.5f, 1.0e-30f, 0x1p-149f};
    double input_f64[kPoints] = {0.5, 2.0, -3.5, 1.0e-300, 0x1p-1074};
    std::uint64_t output[kPoints * kStride] = {};
    {
        sycl::queue queue{sycl::cpu_selector_v};
        sycl::buffer<float, 1> input_float(input_f32, sycl::range<1>(kPoints));
        sycl::buffer<double, 1> input_double(input_f64, sycl::range<1>(kPoints));
        sycl::buffer<std::uint64_t, 1> output_buffer(
            output, sycl::range<1>(kPoints * kStride));
        queue.submit([&](sycl::handler& handler) {
            sycl::accessor in_f(input_float, handler, sycl::read_only);
            sycl::accessor in_d(input_double, handler, sycl::read_only);
            sycl::accessor out(output_buffer, handler, sycl::write_only);
            handler.parallel_for(sycl::range<1>(kPoints), [=](sycl::id<1> index) {
                Sink<decltype(out)> sink{out, static_cast<std::size_t>(index[0]) * kStride, 0,
                                         nullptr};
                compute_point(in_f[index], in_d[index], sink);
            });
        });
    }
#if defined(__x86_64__) || defined(__i386__)
    _mm_setcsr(0x1F80u);  // the icpx fast model leaves FTZ/DAZ set in MXCSR
#endif
    int mismatches = 0;
    std::size_t checks = 0;
    for (std::size_t i = 0; i < kPoints; ++i) {
        std::uint64_t expected[kStride] = {};
        std::uint8_t kinds[kStride] = {};
        Sink<std::uint64_t*> host_sink{expected, 0, 0, kinds};
        compute_point(input_f32[i], input_f64[i], host_sink);
        checks = host_sink.index;
        for (std::size_t s = 0; s < checks; ++s) {
            if (!same_result(output[i * kStride + s], expected[s], kinds[s])) {
                ++mismatches;
                std::printf("mismatch point=%zu check=%zu got=0x%016llx expected=0x%016llx\n",
                            i, s, static_cast<unsigned long long>(output[i * kStride + s]),
                            static_cast<unsigned long long>(expected[s]));
            }
        }
    }
    std::printf("sycl smoke: %zu points x %zu checks, %d mismatches\n", kPoints, checks,
                mismatches);
    return mismatches == 0 ? 0 : 1;
}
