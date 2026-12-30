// A copyable kernel: one call per element, and the max ULP printed against the
// bound the header declares.
//
// GELU rather than softmax because softmax needs no function of this library: it
// is exp2((x - max) * log2 e) with the max subtraction and the one multiply left
// to the caller (`docs/functions.md`, "Softmax"), so the example would teach a
// reduction. `gelu_tanh` is one call per element, and its 4 ULP is the hardest
// bound in the library to hold: in the negative tail an absolute error of the
// argument is a relative error of the result.
//
// Build and run from the repository root:
//   nvcc -arch=sm_75 -std=c++17 -O2 -I include examples/cuda/gelu.cu -o gelu.exe
//   gelu.exe
// -arch is your card (sm_80, sm_86, sm_89, ...). nvcc's default is -ftz=false, and
// since 0.5.0 every bound here also holds under -ftz=true (`docs/ftz.md`).

#include <ulpgrad/gelu.h>
#include <ulpgrad/tables.h>

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int kCount = 1 << 20;    // one million elements: 4 MB in, 4 MB out
constexpr int kBlock = 256;
constexpr float kDomain = 16.0f;   // the sample is uniform on [-16, 16)

// 24 bits from an LCG: the sample is the same on every compiler and standard
// library, which is the only property asked of it.
std::uint32_t next_word(std::uint32_t* state) {
    *state = *state * 1664525u + 1013904223u;
    return *state >> 8;
}

__global__ void gelu_kernel(const float* in, float* out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = ulpgrad::gelu_tanh(in[i]);
    }
}

// The same formula in double, written as x*sigmoid(2z) like the header: `1 + tanh(z)`
// cancels in the negative tail. A double carries 29 bits more than the result, so this
// is the correctly rounded float32 except on a rounding tie.
double reference(float x) {
    const double xd = static_cast<double>(x);
    const double t = 1.5957691216057308 * (xd + 0.044715 * xd * xd * xd);  // 2*sqrt(2/pi)
    return xd / (1.0 + std::exp(-t));
}

std::uint32_t bits_of(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

// The metric the library's own tests use: distance on the float32 total order,
// not on raw bit patterns, so -0.0 and +0.0 are neighbours.
std::int64_t ordering_key(std::uint32_t bits) {
    return (bits & 0x80000000u) != 0u ? -static_cast<std::int64_t>(bits & 0x7FFFFFFFu)
                                      : static_cast<std::int64_t>(bits);
}

unsigned ulp_distance(float a, float b) {
    const std::int64_t difference = ordering_key(bits_of(a)) - ordering_key(bits_of(b));
    return static_cast<unsigned>(difference < 0 ? -difference : difference);
}

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

}  // namespace

int main() {
    int device = 0;
    check(cudaGetDevice(&device), "cudaGetDevice");
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");

    std::vector<float> input(kCount);
    std::vector<float> output(kCount);
    std::uint32_t state = 0x5EED0003u;
    for (int i = 0; i < kCount; ++i) {
        const float unit = static_cast<float>(next_word(&state)) * 0x1p-24f;  // [0, 1)
        input[i] = (2.0f * unit - 1.0f) * kDomain;
    }

    const std::size_t bytes = static_cast<std::size_t>(kCount) * sizeof(float);
    float* device_in = nullptr;
    float* device_out = nullptr;
    check(cudaMalloc(&device_in, bytes), "cudaMalloc(input)");
    check(cudaMalloc(&device_out, bytes), "cudaMalloc(output)");
    check(cudaMemcpy(device_in, input.data(), bytes, cudaMemcpyHostToDevice), "cudaMemcpy(to device)");

    const int blocks = (kCount + kBlock - 1) / kBlock;
    gelu_kernel<<<blocks, kBlock>>>(device_in, device_out, kCount);
    check(cudaGetLastError(), "gelu_kernel");
    check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    check(cudaMemcpy(output.data(), device_out, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy(to host)");

    unsigned max_ulp = 0;
    int worst = 0;
    std::size_t exactly_rounded = 0;
    for (int i = 0; i < kCount; ++i) {
        const float expected = static_cast<float>(reference(input[i]));
        const unsigned distance = ulp_distance(output[i], expected);
        exactly_rounded += distance == 0 ? 1u : 0u;
        if (distance > max_ulp) {
            max_ulp = distance;
            worst = i;
        }
    }

    const unsigned declared = static_cast<unsigned>(ulpgrad::gelu_tanh_max_ulp);
    std::printf("ulpgrad::gelu_tanh on %d points, uniform on [-%g, %g)\n", kCount,
                static_cast<double>(kDomain), static_cast<double>(kDomain));
    std::printf("  device            %s, compute %d.%d\n", properties.name, properties.major,
                properties.minor);
    std::printf("  declared bound    %u ULP (ulpgrad::gelu_tanh_max_ulp, generated)\n", declared);
    std::printf("  max ULP observed  %u at x = %.9g  ulpgrad 0x%08X  reference 0x%08X\n", max_ulp,
                static_cast<double>(input[worst]), bits_of(output[worst]),
                bits_of(static_cast<float>(reference(input[worst]))));
    std::printf("  exactly rounded   %.2f %%\n",
                100.0 * static_cast<double>(exactly_rounded) / static_cast<double>(kCount));
    std::printf("  result            %s (%u %s %u)\n", max_ulp <= declared ? "PASS" : "FAIL",
                max_ulp, max_ulp <= declared ? "<=" : ">", declared);

    check(cudaFree(device_out), "cudaFree(output)");
    check(cudaFree(device_in), "cudaFree(input)");
    return max_ulp <= declared ? EXIT_SUCCESS : EXIT_FAILURE;
}
