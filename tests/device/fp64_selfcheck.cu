// The typed-output path of the fp64 device harness, on a fixture whose results
// are exact: `y0 = sign bit of x` as a bool and `y1 = the raw 64-bit pattern` as
// an int64, over tests/data/typed64.csv.
//
// This is not a library function and no bound is declared for it. It exists
// because the shipped fp64 functions that produce raw results are predicates and
// rounding, and the comparison of raw bool/int64 columns over the device boundary
// would otherwise be untested until one of them is changed. A damaged device
// launch flips one raw bool result and `run` must record exactly one exact
// mismatch while leaving the int64 output clean: the mutation control for the
// typed comparison.
//
// It goes through tests/device/harness64.h unchanged: the same driver, the same
// golden-file reader and the same report as the shipped fp64 functions.
//
// Exit codes: 0 pass, 1 failure, 77 skipped because there is no device.
//
// Build and run: tests\device\run.bat (Windows) or bash tests/device/run.sh.

#include "harness64.h"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

constexpr int kSlotOutputs = ulpgrad_harness64::kMaxOutputs;
using ulpgrad_reference::OutputType;

ULPGRAD_HD inline std::uint64_t typed_bool(double x) {
    return (ulpgrad::fp64::detail::double_to_bit_pattern(x) & 0x8000000000000000ull) != 0ull
               ? 1u
               : 0u;
}

ULPGRAD_HD inline std::uint64_t typed_int64(double x) {
    return ulpgrad::fp64::detail::double_to_bit_pattern(x);
}

void evaluate_typed(const double* in, std::uint64_t* out) {
    out[0] = typed_bool(in[0]);
    out[1] = typed_int64(in[0]);
}

constexpr ulpgrad_harness64::Slot kSlots[] = {
    {"typed64", 1, 2, nullptr, {0, 0}, evaluate_typed, {OutputType::kBool, OutputType::kInt64}},
};

constexpr int kSlotCount = static_cast<int>(sizeof kSlots / sizeof kSlots[0]);

__global__ void apply_fixture(const double* x, double* y, std::uint64_t* raw, int n, int arity,
                              int damage) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    (void)y;
    (void)arity;
    std::uint64_t b = typed_bool(x[i]);
    if (damage != 0 && i == 0) {
        b ^= 1u;
    }
    raw[(0 * kSlotOutputs + 0) * n + i] = b;
    raw[(0 * kSlotOutputs + 1) * n + i] = typed_int64(x[i]);
}

void launch(const double* x, double* y, std::uint64_t* raw, int n, int arity) {
    apply_fixture<<<(n + 255) / 256, 256>>>(x, y, raw, n, arity, 0);
}

void launch_damaged(const double* x, double* y, std::uint64_t* raw, int n, int arity) {
    apply_fixture<<<(n + 255) / 256, 256>>>(x, y, raw, n, arity, 1);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr,
                     "usage: %s <fixture-dir>\n"
                     "  <fixture-dir> holds typed64.csv, for example ..\\..\\tests\\data\n",
                     argv[0]);
        return 1;
    }
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::printf("[ SKIPPED ] no CUDA device available\n");
        return 77;
    }
    const int rc = ulpgrad_harness64::check(argv[1], kSlots, kSlotCount, launch);
    if (rc != 0) {
        return rc;
    }
    std::vector<ulpgrad_harness64::SlotTally> tallies;
    if (!ulpgrad_harness64::run(argv[1], kSlots, kSlotCount, launch_damaged, &tallies)) {
        std::printf("mutation control: FAIL: damaged run could not prepare\n");
        return 1;
    }
    const ulpgrad_harness64::SlotTally& typed = tallies[0];
    const int failed_slots = ulpgrad_harness64::report(kSlots, kSlotCount, tallies);
    const bool detected = typed.parity_mismatches == 1 && typed.output[0].exact_mismatches == 1 &&
                          typed.output[1].exact_mismatches == 0 && failed_slots >= 1;
    std::printf("\nmutation control: %s\n",
                detected ? "exact mismatch detected" : "FAIL: exact mismatch not recorded");
    return detected ? 0 : 1;
}
