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
set(alpaka_DEP_OMP ${ULPGRAD_ALPAKA_EXAMPLE_WITH_OMP} CACHE BOOL "" FORCE)
set(alpaka_DEP_TBB ${ULPGRAD_ALPAKA_EXAMPLE_WITH_TBB} CACHE BOOL "" FORCE)
set(alpaka_DEP_HIP OFF CACHE BOOL "" FORCE)
set(alpaka_DEP_ONEAPI OFF CACHE BOOL "" FORCE)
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

# Host-only parity target: all twenty-one functions under every enabled CPU executor.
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
