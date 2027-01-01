cmake_minimum_required(VERSION 3.25)

# Standalone project: configure this directory directly, or let the repository
# root add it with -DULPGRAD_BUILD_ALPAKA=ON. The core stays C++17 and
# cmake_minimum_required 3.18; this directory is the C++20/CUDA part.
project(ulpgrad_alpaka_example LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# The GPU architecture: "native" builds for the card in the machine. Override
# with -DCMAKE_CUDA_ARCHITECTURES=75 to get a portable binary instead.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

option(ULPGRAD_ALPAKA_EXAMPLE_WITH_CUDA "Build and run the example on the CUDA backend too" ON)

# ulpgrad itself: the parent target when the repository root added this
# directory, the source tree otherwise.
if(NOT TARGET ulpgrad::ulpgrad)
    if(NOT DEFINED ULPGRAD_INCLUDE_DIR)
        set(ULPGRAD_INCLUDE_DIR "${CMAKE_CURRENT_LIST_DIR}/../../include")
    endif()
    add_library(ulpgrad_alpaka_headers INTERFACE)
    target_include_directories(ulpgrad_alpaka_headers INTERFACE "${ULPGRAD_INCLUDE_DIR}")
    target_compile_features(ulpgrad_alpaka_headers INTERFACE cxx_std_17)
    add_library(ulpgrad::ulpgrad ALIAS ulpgrad_alpaka_headers)
endif()

# ---------------------------------------------------------------------------
# alpaka 3, pinned to one commit of the dev_v3.x branch.

set(_alpaka_sha f008697fe6c9efc0e7ecad546cf25c93754e8fa9)

set(alpaka_TESTS OFF CACHE BOOL "" FORCE)
set(alpaka_DOCS OFF CACHE BOOL "" FORCE)
set(alpaka_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(alpaka_EXAMPLES OFF CACHE BOOL "" FORCE)
set(alpaka_HEADERCHECKS OFF CACHE BOOL "" FORCE)
set(alpaka_CLANG_TIDY OFF CACHE BOOL "" FORCE)
# cpuOmpBlocks and cpuTbbBlocks are opt-in: with an MSVC host compiler alpaka
# hands -fopenmp to nvcc and cl.exe rejects it, so Windows stays CpuSerial-only.
option(ULPGRAD_ALPAKA_EXAMPLE_WITH_OMP "Build alpaka's cpuOmpBlocks executor" OFF)
option(ULPGRAD_ALPAKA_EXAMPLE_WITH_TBB "Build alpaka's cpuTbbBlocks executor" OFF)
option(ULPGRAD_ALPAKA_EXAMPLE_WITH_ONEAPI "Build the example on the oneAPI SYCL backend (needs icpx)" OFF)
option(ULPGRAD_ALPAKA_EXAMPLE_WITH_HIP "Build the example on the HIP backend (needs ROCm)" OFF)
set(alpaka_DEP_OMP ${ULPGRAD_ALPAKA_EXAMPLE_WITH_OMP} CACHE BOOL "" FORCE)
set(alpaka_DEP_TBB ${ULPGRAD_ALPAKA_EXAMPLE_WITH_TBB} CACHE BOOL "" FORCE)
set(alpaka_DEP_HIP ${ULPGRAD_ALPAKA_EXAMPLE_WITH_HIP} CACHE BOOL "" FORCE)
set(alpaka_DEP_ONEAPI ${ULPGRAD_ALPAKA_EXAMPLE_WITH_ONEAPI} CACHE BOOL "" FORCE)
if(ULPGRAD_ALPAKA_EXAMPLE_WITH_ONEAPI)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        message(FATAL_ERROR "ULPGRAD_ALPAKA_EXAMPLE_WITH_ONEAPI needs the SYCL compiler: "
            "configure with -DCMAKE_CXX_COMPILER=icpx")
    endif()
    # alpaka links one GPU API into alpaka::alpaka, so the SYCL backend turns CUDA off.
    if(ULPGRAD_ALPAKA_EXAMPLE_WITH_CUDA)
        message(STATUS "ulpgrad alpaka example: oneAPI backend selected, CUDA backend off")
        set(ULPGRAD_ALPAKA_EXAMPLE_WITH_CUDA OFF)
    endif()
endif()
if(ULPGRAD_ALPAKA_EXAMPLE_WITH_HIP)
    if(ULPGRAD_ALPAKA_EXAMPLE_WITH_ONEAPI)
        message(FATAL_ERROR "ULPGRAD_ALPAKA_EXAMPLE_WITH_HIP and ULPGRAD_ALPAKA_EXAMPLE_WITH_ONEAPI "
            "cannot both be ON: alpaka links one GPU API per target")
    endif()
    if(NOT CMAKE_HIP_COMPILER)
        find_program(_ulpgrad_hip_hipcc hipcc HINTS ENV ROCM_PATH ENV HIP_PATH PATHS /opt/rocm/bin PATH_SUFFIXES bin)
        find_program(_ulpgrad_hip_clang NAMES amdclang++ clang++
            HINTS ENV ROCM_PATH ENV HIP_PATH ENV HIP_CLANG_PATH
            PATHS /opt/rocm/llvm/bin PATH_SUFFIXES bin)
        if(NOT _ulpgrad_hip_hipcc AND NOT _ulpgrad_hip_clang)
            message(FATAL_ERROR "ULPGRAD_ALPAKA_EXAMPLE_WITH_HIP needs the HIP compiler: "
                "neither hipcc nor a HIP-capable clang++ was found; configure with "
                "-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ (or another HIP clang++), "
                "and add -DCMAKE_PREFIX_PATH=/opt/rocm when ROCm is not in a default prefix")
        endif()
    endif()
    # alpaka links one GPU API into alpaka::alpaka, so the HIP backend turns CUDA off.
    if(ULPGRAD_ALPAKA_EXAMPLE_WITH_CUDA)
        message(STATUS "ulpgrad alpaka example: HIP backend selected, CUDA backend off")
        set(ULPGRAD_ALPAKA_EXAMPLE_WITH_CUDA OFF)
    endif()
endif()
if(ULPGRAD_ALPAKA_EXAMPLE_WITH_CUDA)
    set(alpaka_DEP_CUDA ON CACHE BOOL "" FORCE)
else()
    set(alpaka_DEP_CUDA OFF CACHE BOOL "" FORCE)
endif()

include(FetchContent)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
set(_alpaka_declare_args
    URL https://github.com/alpaka-group/alpaka/archive/${_alpaka_sha}.zip
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
# Keep alpaka's headers out of this project's install tree: they are a build
# dependency of the example, not something ulpgrad ships. EXCLUDE_FROM_ALL on
# FetchContent needs CMake 3.28, and below it a `cmake --install` would carry
# alpaka's MPL-2.0 headers with no notice: refuse instead of shipping them.
if(CMAKE_VERSION VERSION_LESS 3.28)
    message(FATAL_ERROR "the alpaka example needs CMake 3.28 or newer: below it FetchContent "
        "cannot exclude alpaka from the install rules")
endif()
list(APPEND _alpaka_declare_args EXCLUDE_FROM_ALL)
FetchContent_Declare(alpaka ${_alpaka_declare_args})
FetchContent_MakeAvailable(alpaka)

# ---------------------------------------------------------------------------
# The example.

add_executable(ulpgrad_alpaka_example src/main.cpp)
target_link_libraries(ulpgrad_alpaka_example PRIVATE alpaka::alpaka ulpgrad::ulpgrad)

# Turns the sources into CUDA-language translation units when alpaka::cuda is
# linked, and defines the finalize guard the headers check for.
alpaka_finalize(ulpgrad_alpaka_example)

# Host-only parity target: all forty-seven functions under every enabled CPU executor.
add_executable(ulpgrad_alpaka_all_functions src/all_functions.cpp)
target_link_libraries(ulpgrad_alpaka_all_functions PRIVATE alpaka::alpaka ulpgrad::ulpgrad)
# alpaka refuses a target that linked it without this call, even a host-only one.
alpaka_finalize(ulpgrad_alpaka_all_functions)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(ulpgrad_alpaka_all_functions PRIVATE -ffp-contract=off)
endif()

# Extras: the SIMD adapters and the mixed float/double and complex Pow forms.
add_executable(ulpgrad_alpaka_extras src/extras.cpp)
target_link_libraries(ulpgrad_alpaka_extras PRIVATE alpaka::alpaka ulpgrad::ulpgrad)
alpaka_finalize(ulpgrad_alpaka_extras)

# Switch: includes ulpgrad/alpaka/use.h and checks normal alpaka::math::* calls.
add_executable(ulpgrad_alpaka_switch src/switch.cpp)
target_link_libraries(ulpgrad_alpaka_switch PRIVATE alpaka::alpaka ulpgrad::ulpgrad)
alpaka_finalize(ulpgrad_alpaka_switch)

message(STATUS "ulpgrad alpaka example: alpaka ${_alpaka_sha}")
message(STATUS "ulpgrad alpaka example: CUDA backend ${ULPGRAD_ALPAKA_EXAMPLE_WITH_CUDA}")
message(STATUS "ulpgrad alpaka example: oneAPI backend ${ULPGRAD_ALPAKA_EXAMPLE_WITH_ONEAPI}")
message(STATUS "ulpgrad alpaka example: HIP backend ${ULPGRAD_ALPAKA_EXAMPLE_WITH_HIP}")
