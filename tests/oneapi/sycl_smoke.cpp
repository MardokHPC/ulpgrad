// tests/oneapi/sycl_smoke.cpp: compiled with icpx -fsycl by the oneAPI CI job.
#include <sycl/sycl.hpp>

#include <ulpgrad/detail/bits.h>
#include <ulpgrad/exp.h>
#include <ulpgrad/log.h>
#include <ulpgrad/pow.h>
#include <ulpgrad/tanh.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace {

constexpr std::size_t kPoints = 5;
constexpr std::size_t kFunctions = 4;

}  // namespace

int main() {
    float input[kPoints] = {0.5f, 2.0f, -3.5f, 1.0e-30f, 0x1p-149f};
    std::uint32_t output[kPoints * kFunctions] = {};
    {
        sycl::queue queue{sycl::cpu_selector_v};
        sycl::buffer<float, 1> input_buffer(input, sycl::range<1>(kPoints));
        sycl::buffer<std::uint32_t, 1> output_buffer(output,
                                                     sycl::range<1>(kPoints * kFunctions));
        queue.submit([&](sycl::handler& handler) {
            sycl::accessor in(input_buffer, handler, sycl::read_only);
            sycl::accessor out(output_buffer, handler, sycl::write_only);
            handler.parallel_for(sycl::range<1>(kPoints), [=](sycl::id<1> index) {
                const float x = in[index];
                const std::size_t base = index * kFunctions;
                out[base + 0] = ulpgrad::detail::float_to_bit_pattern(ulpgrad::exp(x));
                out[base + 1] = ulpgrad::detail::float_to_bit_pattern(ulpgrad::log(x));
                out[base + 2] = ulpgrad::detail::float_to_bit_pattern(ulpgrad::pow(x, 2.0f));
                out[base + 3] = ulpgrad::detail::float_to_bit_pattern(ulpgrad::tanh(x));
            });
        });
    }
    int mismatches = 0;
    for (std::size_t i = 0; i < kPoints; ++i) {
        const float x = input[i];
        const std::uint32_t expected[kFunctions] = {
            ulpgrad::detail::float_to_bit_pattern(ulpgrad::exp(x)),
            ulpgrad::detail::float_to_bit_pattern(ulpgrad::log(x)),
            ulpgrad::detail::float_to_bit_pattern(ulpgrad::pow(x, 2.0f)),
            ulpgrad::detail::float_to_bit_pattern(ulpgrad::tanh(x)),
        };
        for (std::size_t f = 0; f < kFunctions; ++f) {
            if (output[i * kFunctions + f] != expected[f]) {
                ++mismatches;
                std::printf("mismatch point=%zu function=%zu got=0x%08x expected=0x%08x\n", i, f,
                            output[i * kFunctions + f], expected[f]);
            }
        }
    }
    std::printf("sycl smoke: %zu points x %zu functions, %d mismatches\n", kPoints, kFunctions,
                mismatches);
    return mismatches == 0 ? 0 : 1;
}
