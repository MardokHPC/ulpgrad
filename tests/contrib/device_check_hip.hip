// The HIP driver for the float32 device check: the same eighty golden slots and
// the same comparison as tests/device/exp_smoke.cu, on an AMD GPU.
//
// Build (from the repository root):
//   hipcc --offload-arch=gfxNNNN -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror \
//     -ffp-contract=off -I include -I tools -I tests/device \
//     -o build/contrib/device_check_hip tests/contrib/device_check_hip.hip
// Run:
//   build/contrib/device_check_hip data/reference [--json <path>]
//
// tests/contrib/run.sh --hip does both and fills in the architecture.
// Exit codes: 0 pass, 1 failure, 77 no HIP device.

#include "../device/float32_slots.h"
#include "device_check.h"

#include <hip/hip_runtime.h>
#include <hip/hip_version.h>

#include <cstdint>
#include <cstdio>
#include <string>

namespace {

__global__ void apply_kernel(const float* x, float* y, std::uint64_t* raw, int n, int arity) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        ulpgrad_harness::apply_float32(x, y, raw, n, i, arity);
    }
}

void launch(const float* x, float* y, std::uint64_t* raw, int n, int arity) {
    apply_kernel<<<(n + 255) / 256, 256>>>(x, y, raw, n, arity);
}

void* hip_allocate(std::size_t bytes) {
    void* pointer = nullptr;
    return hipMalloc(&pointer, bytes) == hipSuccess ? pointer : nullptr;
}

void hip_deallocate(void* pointer) {
    (void)hipFree(pointer);
}

bool hip_copy_to_device(void* device, const void* host, std::size_t bytes) {
    return hipMemcpy(device, host, bytes, hipMemcpyHostToDevice) == hipSuccess;
}

bool hip_copy_to_host(void* host, const void* device, std::size_t bytes) {
    return hipMemcpy(host, device, bytes, hipMemcpyDeviceToHost) == hipSuccess;
}

bool hip_synchronize() {
    return hipDeviceSynchronize() == hipSuccess;
}

const char* hip_last_error() {
    return hipGetErrorString(hipGetLastError());
}

ulpgrad_harness::DeviceBackend hip_backend() {
    return ulpgrad_harness::DeviceBackend{hip_allocate, hip_deallocate, hip_copy_to_device,
                                          hip_copy_to_host, hip_synchronize, hip_last_error};
}

std::string hip_version_string(int version) {
    if (version <= 0) {
        return "unknown";
    }
    const int major = version / 10000000;
    const int minor = (version / 100000) % 100;
    const int patch = version % 100000;
    char buffer[64];
    std::snprintf(buffer, sizeof buffer, "%d.%d.%d", major, minor, patch);
    return buffer;
}

std::string read_file(const char* path) {
    std::FILE* stream = std::fopen(path, "rb");
    if (stream == nullptr) {
        return std::string();
    }
    char buffer[128] = {};
    const std::size_t count = std::fread(buffer, 1, sizeof buffer - 1, stream);
    std::fclose(stream);
    std::string text(buffer, count);
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) {
        text.pop_back();
    }
    return text;
}

void print_usage(const char* program) {
    std::fprintf(stderr,
                 "usage: %s <reference-dir> [--json <path>]\n"
                 "  <reference-dir> is the golden directory, for example data/reference\n",
                 program);
}

}  // namespace

int main(int argc, char** argv) {
    ulpgrad_contrib::Options options;
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }
    options.reference = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--json") {
            if (i + 1 >= argc) {
                print_usage(argv[0]);
                return 1;
            }
            options.json_path = argv[++i];
        } else if (argument == "-h" || argument == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "error: unknown option '%s'\n", argument.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
        std::printf("[ SKIPPED ] no HIP device available\n");
        return 77;
    }
    if (hipSetDevice(0) != hipSuccess) {
        std::fprintf(stderr, "error: hipSetDevice(0) failed: %s\n",
                     hipGetErrorString(hipGetLastError()));
        return 1;
    }
    hipDeviceProp_t properties{};
    if (hipGetDeviceProperties(&properties, 0) != hipSuccess) {
        std::fprintf(stderr, "error: hipGetDeviceProperties failed: %s\n",
                     hipGetErrorString(hipGetLastError()));
        return 1;
    }

    ulpgrad_contrib::Environment environment;
    environment.backend = "HIP";
    environment.api = "HIP " + std::to_string(HIP_VERSION_MAJOR) + "." +
                      std::to_string(HIP_VERSION_MINOR) + "." +
                      std::to_string(HIP_VERSION_PATCH);
    environment.gpu = std::string(properties.name) + " (" + properties.gcnArchName + ")";
    int driver = 0;
    int runtime = 0;
    if (hipDriverGetVersion(&driver) != hipSuccess) {
        driver = 0;
    }
    if (hipRuntimeGetVersion(&runtime) != hipSuccess) {
        runtime = 0;
    }
    environment.driver = "ROCm/HIP driver " + hip_version_string(driver) + ", runtime " +
                         hip_version_string(runtime);
    const std::string kernel_driver = read_file("/sys/module/amdgpu/version");
    if (!kernel_driver.empty()) {
        environment.driver += ", amdgpu " + kernel_driver;
    }
    environment.compiler = std::string("hipcc, ") + __VERSION__;

    return ulpgrad_contrib::run_and_report(options, environment,
                                           ulpgrad_harness::kFloat32Slots,
                                           ulpgrad_harness::kFloat32SlotCount, launch,
                                           hip_backend());
}
