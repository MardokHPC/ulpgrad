// The CUDA runtime behind tests/device/harness.h: allocation, copies and
// synchronisation. The comparison logic stays in harness.h.
#pragma once

#include "harness.h"

#include <cuda_runtime.h>

namespace ulpgrad_harness {

inline void* cuda_allocate(std::size_t bytes) {
    void* pointer = nullptr;
    return cudaMalloc(&pointer, bytes) == cudaSuccess ? pointer : nullptr;
}

inline void cuda_deallocate(void* pointer) {
    cudaFree(pointer);
}

inline bool cuda_copy_to_device(void* device, const void* host, std::size_t bytes) {
    return cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
}

inline bool cuda_copy_to_host(void* host, const void* device, std::size_t bytes) {
    return cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
}

inline bool cuda_synchronize() {
    return cudaDeviceSynchronize() == cudaSuccess;
}

inline const char* cuda_last_error() {
    return cudaGetErrorString(cudaGetLastError());
}

inline DeviceBackend cuda_backend() {
    return DeviceBackend{cuda_allocate, cuda_deallocate, cuda_copy_to_device,
                         cuda_copy_to_host, cuda_synchronize, cuda_last_error};
}

}  // namespace ulpgrad_harness
