// The two-argument, two-output path of the device harness, on a function that is
// exact in float32: `y0 = x0 + x1` and `y1 = x0 * x1`.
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
};

constexpr int kSlotCount = static_cast<int>(sizeof kSlots / sizeof kSlots[0]);

__global__ void apply_pair(const float* x, float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float a = x[0 * n + i];
        const float b = x[1 * n + i];
        y[(0 * kSlotOutputs + 0) * n + i] = a + b;
        y[(0 * kSlotOutputs + 1) * n + i] = a * b;
    }
}

void launch(const float* x, float* y, int n, int arity) {
    (void)arity;  // the fixture is always two-argument
    apply_pair<<<(n + 255) / 256, 256>>>(x, y, n);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr,
                     "usage: %s <fixture-dir>\n"
                     "  <fixture-dir> holds pair.csv, for example ..\\..\\tests\\data\n",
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
