// tests/oneapi/sycl_broad.cpp: compile-only; all public headers through one device function.
#include <sycl/sycl.hpp>

#include <ulpgrad/complex.h>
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

int main() {
    float in_f32[1] = {0.5f};
    double in_f64[1] = {0.5};
    std::uint64_t out[32] = {};
    {
        sycl::queue queue{sycl::cpu_selector_v};
        sycl::buffer<float, 1> input_f32(in_f32, sycl::range<1>(1));
        sycl::buffer<double, 1> input_f64(in_f64, sycl::range<1>(1));
        sycl::buffer<std::uint64_t, 1> output(out, sycl::range<1>(32));
        queue.submit([&](sycl::handler& handler) {
            sycl::accessor f(input_f32, handler, sycl::read_only);
            sycl::accessor d(input_f64, handler, sycl::read_only);
            sycl::accessor o(output, handler, sycl::write_only);
            handler.parallel_for(sycl::range<1>(1), [=](sycl::id<1> index) {
                const float x = f[index];
                const double y = d[index];
                const ulpgrad::complex z{x, 0.25f};
                const ulpgrad::fp64::complex w{y, 0.25};
                o[0] = ulpgrad::detail::float_to_bit_pattern(
                    ulpgrad::exp(x) + ulpgrad::log(x) + ulpgrad::sqrt(x) + ulpgrad::rsqrt(x) +
                    ulpgrad::pow(x, 2.0f) + ulpgrad::sin(x) + ulpgrad::asin(x) +
                    ulpgrad::sinh(x) + ulpgrad::tanh(x) + ulpgrad::asinh(x) + ulpgrad::erf(x) +
                    ulpgrad::sigmoid(x) + ulpgrad::silu(x) + ulpgrad::gelu_tanh(x) +
                    ulpgrad::fma(x, 2.0f, 0.5f) + ulpgrad::fmod(x, 0.75f) +
                    ulpgrad::hypot(x, 0.5f) + ulpgrad::ceil(x) + ulpgrad::min(x, 0.5f) +
                    ulpgrad::abs(x) + ulpgrad::abs(z) + ulpgrad::exp(z).re +
                    ulpgrad::pow(z, z).im);
                o[1] = static_cast<std::uint64_t>(ulpgrad::isnan(x));
                o[2] = ulpgrad::fp64::detail::double_to_bit_pattern(
                    ulpgrad::fp64::exp(y) + ulpgrad::fp64::log(y) + ulpgrad::fp64::sqrt(y) +
                    ulpgrad::fp64::rsqrt(y) + ulpgrad::fp64::pow(y, 2.0) +
                    ulpgrad::fp64::sin(y) + ulpgrad::fp64::asin(y) + ulpgrad::fp64::sinh(y) +
                    ulpgrad::fp64::asinh(y) + ulpgrad::fp64::erf(y) +
                    ulpgrad::fp64::fma(y, 2.0, 0.5) + ulpgrad::fp64::fmod(y, 0.75) +
                    ulpgrad::fp64::ceil(y) + ulpgrad::fp64::min(y, 0.5) +
                    ulpgrad::fp64::abs(y) + ulpgrad::fp64::abs(w) +
                    ulpgrad::fp64::exp(w).re + ulpgrad::fp64::pow(w, w).im);
                o[3] = static_cast<std::uint64_t>(ulpgrad::fp64::isnan(y));
                o[4] = static_cast<std::uint64_t>(ulpgrad::exp_max_ulp +
                                                  ulpgrad::fp64::exp_max_ulp);
            });
        });
    }
    return out[4] == 0u ? 0 : 1;
}
