// The shipped float32 functions on the device, measured against the golden reference.
//
// The driver -- one golden file per function, host against device bit for bit, the
// device against the mpmath reference, the declared bound read from the generated
// table -- is tests/device/harness.h, shared with harness_selfcheck.cu. The eighty
// slots and the device body are tests/device/float32_slots.h, shared with the
// HIP/SYCL device check under tests/contrib. This file is what belongs to CUDA:
// the kernel launch and the device query.
//
// The body is written out one assignment per slot and output, never a
// combination: `exp(x) + 3.0f * exp2(x)` is a product-plus-add, and nvcc contracts
// it into an fma while the host compiler does not. That single line of test code
// once reported a parity failure that belonged to the harness, not to the library.
//
// Slot layout: argument `a` of point `i` is `x[a * n + i]`, result `o` of slot `s`
// is `y[(s * kMaxOutputs + o) * n + i]`. The kernel is told the file's arity, so
// the two-argument `atan2` line only runs on the atan2 file: the other files
// upload one column, and reading the second one anyway would read past it.
//
// Exit codes: 0 pass, 1 failure, 77 skipped because there is no device.
//
// Build and run: tests\device\run.bat (Windows) or bash tests/device/run.sh.
//
//   nvcc -arch=sm_75 -std=c++17 -O2 -I include -I tools -o exp_smoke exp_smoke.cu
//   ./exp_smoke ../../data/reference

#include "float32_slots.h"
#include "harness_cuda.h"

#include <cstdint>
#include <cstdio>

namespace {

__global__ void apply(const float* x, float* y, std::uint64_t* raw, int n, int arity) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        ulpgrad_harness::apply_float32(x, y, raw, n, i, arity);
    }
}

void launch(const float* x, float* y, std::uint64_t* raw, int n, int arity) {
    apply<<<(n + 255) / 256, 256>>>(x, y, raw, n, arity);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr,
                     "usage: %s <reference-dir>\n"
                     "  <reference-dir> is the directory holding the golden CSVs,\n"
                     "  for example data/reference or ..\\..\\data\\reference\n",
                     argv[0]);
        return 1;
    }
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::printf("[ SKIPPED ] no CUDA device available\n");
        return 77;
    }
    // Who ran this: a report from a backend this project does not own has to name its device.
    cudaDeviceProp properties{};
    int driver = 0;
    int runtime = 0;
    if (cudaGetDeviceProperties(&properties, 0) == cudaSuccess) {
        cudaDriverGetVersion(&driver);
        cudaRuntimeGetVersion(&runtime);
        std::printf("device: %s, sm_%d%d, CUDA driver %d.%d, runtime %d.%d\n", properties.name,
                    properties.major, properties.minor, driver / 1000, (driver % 1000) / 10,
                    runtime / 1000, (runtime % 1000) / 10);
    }
    return ulpgrad_harness::check(argv[1], ulpgrad_harness::kFloat32Slots,
                                  ulpgrad_harness::kFloat32SlotCount, launch,
                                  ulpgrad_harness::cuda_backend());
}
