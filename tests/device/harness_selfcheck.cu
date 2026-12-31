// The multi-argument, multi-output and typed paths of the device harness, on
// functions that are exact: `y0 = x0 + x1` and `y1 = x0 * x1` for pair.csv,
// `y = x0 + x1 + x2` for the three-argument triple.csv, the four-argument and
// four-output quad.csv (a + c, b + d, a - c, b - d), and the raw bool/int64
// service fixture typed.csv.
//
// This is not a library function and no bound is declared for it. It exists
// because the first shipped functions took one argument and wrote one result, so
// the stride arithmetic that `atan2` (two arguments), `sincos` (two results) and
// the typed service functions use would otherwise be untested until needed. A
// wrong stride reads the neighbouring point and shows up as a large ULP distance
// against the committed patterns in tests/data -- the mutation control for the
// layout, not for the library. A damaged device launch flips one raw bool result
// and `run` must record exactly one exact mismatch while leaving the int64 output
// clean: the mutation control for the typed comparison.
//
// It goes through tests/device/harness.h unchanged: the same driver, the same
// golden-file reader and the same report as the shipped functions.
//
// Exit codes: 0 pass, 1 failure, 77 skipped because there is no device.
//
// Build and run: tests\device\run.bat (Windows) or bash tests/device/run.sh.

#include "harness.h"
#include "harness_cuda.h"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

constexpr int kSlotOutputs = ulpgrad_harness::kMaxOutputs;
using ulpgrad_reference::OutputType;

ULPGRAD_HD inline std::uint64_t typed_bool(float x) {
    return (ulpgrad::detail::float_to_bit_pattern(x) & 0x80000000u) != 0u ? 1u : 0u;
}

ULPGRAD_HD inline std::uint64_t typed_int64(float x) {
    const std::uint32_t bits = ulpgrad::detail::float_to_bit_pattern(x);
    const std::uint64_t sign = (bits & 0x80000000u) != 0u ? 0xFFFFFFFF00000000ull : 0ull;
    return sign | bits;
}

void evaluate_typed(const float* in, std::uint64_t* out) {
    out[0] = typed_bool(in[0]);
    out[1] = typed_int64(in[0]);
}

constexpr ulpgrad_harness::Slot kSlots[] = {
    {"pair", 2, 2,
     [](const float* in, float* out) {
         out[0] = in[0] + in[1];
         out[1] = in[0] * in[1];
     },
     {0, 0}},
    {"triple", 3, 1, [](const float* in, float* out) { out[0] = in[0] + in[1] + in[2]; }, {0}},
    {"typed", 1, 2, nullptr, {0, 0}, evaluate_typed,
     {OutputType::kBool, OutputType::kInt64}},
    {"quad", 4, 4,
     [](const float* in, float* out) {
         out[0] = in[0] + in[2];
         out[1] = in[1] + in[3];
         out[2] = in[0] - in[2];
         out[3] = in[1] - in[3];
     },
     {0, 0, 0, 0}},
};

constexpr int kSlotCount = static_cast<int>(sizeof kSlots / sizeof kSlots[0]);

__global__ void apply_fixture(const float* x, float* y, std::uint64_t* raw, int n, int arity,
                              int damage) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    if (arity == 2) {
        const float a = x[0 * n + i];
        const float b = x[1 * n + i];
        y[(0 * kSlotOutputs + 0) * n + i] = a + b;
        y[(0 * kSlotOutputs + 1) * n + i] = a * b;
    } else if (arity == 3) {
        y[(1 * kSlotOutputs + 0) * n + i] = x[0 * n + i] + x[1 * n + i] + x[2 * n + i];
    } else if (arity == 4) {
        const float a = x[0 * n + i];
        const float b = x[1 * n + i];
        const float c = x[2 * n + i];
        const float d = x[3 * n + i];
        y[(3 * kSlotOutputs + 0) * n + i] = a + c;
        y[(3 * kSlotOutputs + 1) * n + i] = b + d;
        y[(3 * kSlotOutputs + 2) * n + i] = a - c;
        y[(3 * kSlotOutputs + 3) * n + i] = b - d;
    } else {
        std::uint64_t b = typed_bool(x[i]);
        if (damage != 0 && i == 0) {
            b ^= 1u;
        }
        raw[(2 * kSlotOutputs + 0) * n + i] = b;
        raw[(2 * kSlotOutputs + 1) * n + i] = typed_int64(x[i]);
    }
}

void launch(const float* x, float* y, std::uint64_t* raw, int n, int arity) {
    apply_fixture<<<(n + 255) / 256, 256>>>(x, y, raw, n, arity, 0);
}

void launch_damaged(const float* x, float* y, std::uint64_t* raw, int n, int arity) {
    apply_fixture<<<(n + 255) / 256, 256>>>(x, y, raw, n, arity, 1);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr,
                     "usage: %s <fixture-dir>\n"
                     "  <fixture-dir> holds pair.csv, triple.csv, typed.csv and quad.csv, for example ..\\..\\tests\\data\n",
                     argv[0]);
        return 1;
    }
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::printf("[ SKIPPED ] no CUDA device available\n");
        return 77;
    }
    const int rc = ulpgrad_harness::check(argv[1], kSlots, kSlotCount, launch,
                                          ulpgrad_harness::cuda_backend());
    if (rc != 0) {
        return rc;
    }
    std::vector<ulpgrad_harness::SlotTally> tallies;
    if (!ulpgrad_harness::run(argv[1], kSlots, kSlotCount, launch_damaged,
                              ulpgrad_harness::cuda_backend(), &tallies)) {
        std::printf("mutation control: FAIL: damaged run could not prepare\n");
        return 1;
    }
    const ulpgrad_harness::SlotTally& typed = tallies[2];
    const int failed_slots = ulpgrad_harness::report(kSlots, kSlotCount, tallies);
    const bool detected = typed.parity_mismatches == 1 && typed.output[0].exact_mismatches == 1 &&
                          typed.output[1].exact_mismatches == 0 && failed_slots >= 1;
    std::printf("\nmutation control: %s\n",
                detected ? "exact mismatch detected" : "FAIL: exact mismatch not recorded");
    return detected ? 0 : 1;
}
