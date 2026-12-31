// The SYCL driver for the float32 device check: the same eighty golden slots and
// the same comparison as tests/device/exp_smoke.cu, on an Intel GPU through a
// SYCL queue and parallel_for.
//
// Build (from the repository root; -fno-fast-math is required, icpx's default
// fast model applies in device code too and its sqrt/division fpbuiltin rewrite
// is kept away from the declared bounds):
//   icpx -fsycl -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror -fno-fast-math \
//     -ffp-contract=off -I include -I tools -I tests/device \
//     -o build/contrib/device_check_sycl tests/contrib/device_check_sycl.cpp
// Run:
//   build/contrib/device_check_sycl data/reference [--json <path>] [--device cpu]
//
// The default device is the GPU. --device cpu is the explicit diagnostic escape
// (the SYCL CPU runtime is a real SYCL device); there is no silent fallback.
// Exit codes: 0 pass, 1 failure, 77 no SYCL device of the requested kind.

#include "../device/float32_slots.h"
#include "device_check.h"

#include <sycl/sycl.hpp>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

sycl::queue* g_queue = nullptr;
std::string g_error;

void* sycl_allocate(std::size_t bytes) {
    try {
        return sycl::malloc_device(bytes, *g_queue);
    } catch (const sycl::exception& error) {
        g_error = error.what();
        return nullptr;
    }
}

void sycl_deallocate(void* pointer) {
    try {
        sycl::free(pointer, *g_queue);
    } catch (const sycl::exception& error) {
        g_error = error.what();
    }
}

bool sycl_copy_to_device(void* device, const void* host, std::size_t bytes) {
    try {
        g_queue->memcpy(device, host, bytes).wait();
        return true;
    } catch (const sycl::exception& error) {
        g_error = error.what();
        return false;
    }
}

bool sycl_copy_to_host(void* host, const void* device, std::size_t bytes) {
    try {
        g_queue->memcpy(host, device, bytes).wait();
        return true;
    } catch (const sycl::exception& error) {
        g_error = error.what();
        return false;
    }
}

bool sycl_synchronize() {
    try {
        g_queue->wait_and_throw();
        return true;
    } catch (const sycl::exception& error) {
        g_error = error.what();
        return false;
    }
}

const char* sycl_last_error() {
    return g_error.c_str();
}

ulpgrad_harness::DeviceBackend sycl_backend() {
    return ulpgrad_harness::DeviceBackend{sycl_allocate, sycl_deallocate,
                                          sycl_copy_to_device, sycl_copy_to_host,
                                          sycl_synchronize, sycl_last_error};
}

void launch(const float* x, float* y, std::uint64_t* raw, int n, int arity) {
    g_queue->parallel_for(sycl::range<1>(static_cast<std::size_t>(n)), [=](sycl::id<1> index) {
        ulpgrad_harness::apply_float32(x, y, raw, n, static_cast<int>(index[0]), arity);
    });
}

void print_usage(const char* program) {
    std::fprintf(stderr,
                 "usage: %s <reference-dir> [--json <path>] [--device gpu|cpu]\n"
                 "  <reference-dir> is the golden directory, for example data/reference\n"
                 "  --device defaults to gpu; cpu selects the SYCL CPU device explicitly\n",
                 program);
}

template <typename Info>
std::string device_info(const sycl::device& device, const std::string& fallback) {
    try {
        return device.get_info<Info>();
    } catch (const sycl::exception&) {
        return fallback;
    }
}

}  // namespace

int main(int argc, char** argv) {
    ulpgrad_contrib::Options options;
    bool want_cpu = false;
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
        } else if (argument == "--device") {
            if (i + 1 >= argc) {
                print_usage(argv[0]);
                return 1;
            }
            const std::string value = argv[++i];
            if (value == "gpu") {
                want_cpu = false;
            } else if (value == "cpu") {
                want_cpu = true;
            } else {
                std::fprintf(stderr, "error: --device expects gpu or cpu, not '%s'\n",
                             value.c_str());
                print_usage(argv[0]);
                return 1;
            }
        } else if (argument == "-h" || argument == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "error: unknown option '%s'\n", argument.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    std::unique_ptr<sycl::queue> queue;
    try {
        for (const sycl::device& device : sycl::device::get_devices()) {
            if (want_cpu ? device.is_cpu() : device.is_gpu()) {
                queue = std::make_unique<sycl::queue>(device);
                break;
            }
        }
    } catch (const sycl::exception& error) {
        std::fprintf(stderr, "error: SYCL device enumeration failed: %s\n", error.what());
        return 1;
    }
    if (!queue) {
        std::printf("[ SKIPPED ] no SYCL %s device available\n", want_cpu ? "CPU" : "GPU");
        return 77;
    }
    g_queue = queue.get();

    const sycl::device device = queue->get_device();
    std::string platform_name = "unknown platform";
    std::string platform_version;
    try {
        const sycl::platform platform = device.get_platform();
        platform_name = platform.get_info<sycl::info::platform::name>();
        platform_version = platform.get_info<sycl::info::platform::version>();
    } catch (const sycl::exception&) {
    }
    const std::string gpu_name = device_info<sycl::info::device::name>(device, "unknown device");
    const std::string vendor = device_info<sycl::info::device::vendor>(device, "unknown vendor");
    const std::string driver_version =
        device_info<sycl::info::device::driver_version>(device, "unknown");

    ulpgrad_contrib::Environment environment;
    environment.backend = "SYCL";
    environment.api = "SYCL 2020, " + platform_name +
                      (platform_version.empty() ? "" : " " + platform_version);
    environment.gpu = gpu_name + " (" + vendor + ")";
    environment.driver = driver_version;
    environment.compiler = __VERSION__;

    return ulpgrad_contrib::run_and_report(options, environment,
                                           ulpgrad_harness::kFloat32Slots,
                                           ulpgrad_harness::kFloat32SlotCount, launch,
                                           sycl_backend());
}
