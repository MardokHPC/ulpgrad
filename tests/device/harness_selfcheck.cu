// The multi-argument, multi-output paths of the device harness, on functions that
// are exact in float32: `y0 = x0 + x1` and `y1 = x0 * x1` for pair.csv, and
// `y = x0 + x1 + x2` for the three-argument triple.csv.
//
// This is not a library function and no bound is declared for it. It exists
// because the first shipped functions took one argument and wrote one result, so the
// stride arithmetic that `atan2` (two arguments) and `sincos` (two results) use
// would otherwise be untested until the day it is needed. A wrong stride reads
// the neighbouring point and shows up as a large ULP distance against the
// committed patterns in tests/data/pair.csv -- the mutation control for the
// layout, not for the library.
//
// It goes through tests/device/harness.h unchanged: the same driver, the same
// golden-file reader and the same report as the shipped functions.
//
// Exit codes: 0 pass, 1 failure, 77 skipped because there is no device.
//
// Build and run: tests\device\run.bat (Windows) or bash tests/device/run.sh.

#include "harness.h"

#include <cstdio>

namespace {

constexpr int kSlotOutputs = ulpgrad_harness::kMaxOutputs;

constexpr ulpgrad_harness::Slot kSlots[] = {
    {"pair", 2, 2,
     [](const float* in, float* out) {
         out[0] = in[0] + in[1];
         out[1] = in[0] * in[1];
     },
     {0, 0}},
    {"triple", 3, 1, [](const float* in, float* out) { out[0] = in[0] + in[1] + in[2]; }, {0}},
};

constexpr int kSlotCount = static_cast<int>(sizeof kSlots / sizeof kSlots[0]);

__global__ void apply_fixture(const float* x, float* y, int n, int arity) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (arity == 2) {
            const float a = x[0 * n + i];
            const float b = x[1 * n + i];
            y[(0 * kSlotOutputs + 0) * n + i] = a + b;
            y[(0 * kSlotOutputs + 1) * n + i] = a * b;
        } else {
            y[(1 * kSlotOutputs + 0) * n + i] =
                x[0 * n + i] + x[1 * n + i] + x[2 * n + i];
        }
    }
}

void launch(const float* x, float* y, int n, int arity) {
    apply_fixture<<<(n + 255) / 256, 256>>>(x, y, n, arity);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr,
                     "usage: %s <fixture-dir>\n"
                     "  <fixture-dir> holds pair.csv and triple.csv, for example ..\\..\\tests\\data\n",
                     argv[0]);
        return 1;
    }
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::printf("[ SKIPPED ] no CUDA device available\n");
        return 77;
    }
    return ulpgrad_harness::check(argv[1], kSlots, kSlotCount, launch);
}
