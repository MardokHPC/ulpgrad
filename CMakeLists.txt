cmake_minimum_required(VERSION 3.18)

# The version has one owner: the VERSION file, which ships and is read here.
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" ULPGRAD_VERSION LIMIT_COUNT 1)

project(ulpgrad
    LANGUAGES CXX
    VERSION ${ULPGRAD_VERSION}
    DESCRIPTION "Header-only float32 math functions with a measured, CI-verified ULP bound"
    HOMEPAGE_URL "https://github.com/MardokHPC/ulpgrad"
)

option(ULPGRAD_BUILD_TESTS "Build the host-only GoogleTest suites" OFF)
option(ULPGRAD_BUILD_BENCH "Build the GPU benchmark (reserved: requires CUDA)" OFF)
# Opt-in C++20 target: the alpaka math implementation and its example. It needs
# CMake 3.28+, C++20 and, for the GPU half, CUDA 12.4+; the core below needs none
# of that and stays C++17 with cmake_minimum_required 3.18.
option(ULPGRAD_BUILD_ALPAKA "Build the opt-in C++20 alpaka adapter and its example" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# One generator expression per flag. A multi-word genex such as
# `$<...:-Wall -Wextra>` is not split by CMake: it reaches the compiler as a single
# argument, which both cl.exe and g++ reject. Keep one flag per line.
function(ulpgrad_apply_warnings target)
    target_compile_options(${target} PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/W4>
        $<$<CXX_COMPILER_ID:MSVC>:/WX>
        $<$<OR:$<CXX_COMPILER_ID:GNU>,$<CXX_COMPILER_ID:Clang>,$<CXX_COMPILER_ID:IntelLLVM>>:-Wall>
        $<$<OR:$<CXX_COMPILER_ID:GNU>,$<CXX_COMPILER_ID:Clang>,$<CXX_COMPILER_ID:IntelLLVM>>:-Wextra>
        $<$<OR:$<CXX_COMPILER_ID:GNU>,$<CXX_COMPILER_ID:Clang>,$<CXX_COMPILER_ID:IntelLLVM>>:-Wpedantic>
        $<$<OR:$<CXX_COMPILER_ID:GNU>,$<CXX_COMPILER_ID:Clang>,$<CXX_COMPILER_ID:IntelLLVM>>:-Werror>
    )
endfunction()

# Header-only INTERFACE target: the same name whether consumed through
# add_subdirectory/FetchContent or through find_package().
add_library(ulpgrad INTERFACE)
add_library(ulpgrad::ulpgrad ALIAS ulpgrad)

target_include_directories(ulpgrad INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_features(ulpgrad INTERFACE cxx_std_17)

# Measurement tool: reads data/reference/*.csv, exercises the library, and
# rewrites data/error-bounds.json. Not installed and not a test: it is the input
# of the generated table, so CI has to keep it compiling, but the artifacts it
# produces are committed and the tests verify them.
# EXCLUDE_FROM_ALL: a consumer that pulls this project in with add_subdirectory()
# does not build it, and the maintainer asks for it by name:
#   cmake --build build --target ulpgrad_measure_bounds
add_executable(ulpgrad_measure_bounds EXCLUDE_FROM_ALL tools/measure_bounds.cpp)
target_link_libraries(ulpgrad_measure_bounds PRIVATE ulpgrad::ulpgrad)
set_target_properties(ulpgrad_measure_bounds PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
ulpgrad_apply_warnings(ulpgrad_measure_bounds)
# The tool writes one file and reads one environment variable. The MSVC "safe"
# replacements for fopen/getenv are not portable and exist in no other toolchain,
# so the deprecation warning is silenced here rather than in the source, which
# keeps the single source compilable everywhere with the same code path.
target_compile_definitions(ulpgrad_measure_bounds PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:_CRT_SECURE_NO_WARNINGS>
)

# The fp64 line has its own measurement tool because it has its own table and its
# own golden files: the same JSON schema, one word size further, so gen_table.py
# reads both without a second parser. Excluded from the default build like the
# float32 tool, and built by name with the same `--target`.
add_executable(ulpgrad_measure_fp64 EXCLUDE_FROM_ALL tools/measure_bounds_fp64.cpp)
target_link_libraries(ulpgrad_measure_fp64 PRIVATE ulpgrad::ulpgrad)
set_target_properties(ulpgrad_measure_fp64 PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
ulpgrad_apply_warnings(ulpgrad_measure_fp64)
target_compile_definitions(ulpgrad_measure_fp64 PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:_CRT_SECURE_NO_WARNINGS>
)

# Warnings are not attached to `ulpgrad`: it is INTERFACE, nothing is compiled
# with it, and an INTERFACE target cannot take PRIVATE options. Consumers keep
# their own policy; every target this project compiles goes through the helper.

# Install + export, three blocks. The headers land in include/ulpgrad/, the
# target file carries the include dir and the C++17 requirement.
install(DIRECTORY include/ulpgrad
    DESTINATION include
    FILES_MATCHING PATTERN "*.h"
)

install(TARGETS ulpgrad
    EXPORT ulpgrad-targets
)

install(EXPORT ulpgrad-targets
    FILE ulpgrad-targets.cmake
    NAMESPACE ulpgrad::
    DESTINATION lib/cmake/ulpgrad
)

# The licence ships with the headers: an installed copy without it is an MIT claim nobody can read.
include(GNUInstallDirs)
install(FILES LICENSE
    DESTINATION ${CMAKE_INSTALL_DOCDIR}
)

if(ULPGRAD_BUILD_TESTS)
    enable_testing()

    # GoogleTest 1.15.2 by tag, so a build in 2027 fetches the same code. The
    # timestamp policy keeps the archive's own timestamps: without CMP0135 NEW
    # the extracted files are stamped "now" and every configure looks dirty.
    if(POLICY CMP0135)
        cmake_policy(SET CMP0135 NEW)
    endif()
    include(FetchContent)
    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.zip
    )
    # Keep GoogleTest on the parent project's CRT and out of our install tree.
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    # GoogleTest is not ours and is not warning-clean at /W4 -Werror. An include
    # directory marked SYSTEM makes the compiler stop reporting warnings from it,
    # which is the only way to keep -Werror on. FetchContent creates `gtest` as a
    # plain include dir, so the wrapper moves that directory onto the SYSTEM list
    # and drops it from the ordinary one: two entries for the same path would let
    # the non-system `-I` win the search order and the warnings would come back.
    add_library(ulpgrad_gtest INTERFACE)
    target_link_libraries(ulpgrad_gtest INTERFACE gtest)
    target_include_directories(ulpgrad_gtest SYSTEM INTERFACE
        ${googletest_SOURCE_DIR}/googletest/include
    )
    set_target_properties(gtest PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "")

    function(ulpgrad_add_test name source)
        add_executable(${name} ${source} ${PROJECT_SOURCE_DIR}/tests/test_main.cpp)
        target_link_libraries(${name} PRIVATE ulpgrad::ulpgrad ulpgrad_gtest)
        # tools/ is on the include path for every suite: the golden-file reader
        # (tools/reference_csv.h) and the measurement core live there, next to the
        # tool that writes the numbers, and a second copy of either is what this
        # include path exists to prevent.
        target_include_directories(${name} PRIVATE ${PROJECT_SOURCE_DIR}/tools)
        # The golden reference files live next to the source, not next to the
        # build tree: a test that reads them must fail when they are missing,
        # and a path baked in at configure time keeps the binary independent of
        # the working directory ctest happens to use.
        target_compile_definitions(${name} PRIVATE
            ULPGRAD_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/data"
            ULPGRAD_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
        )
        set_target_properties(${name} PROPERTIES
            CXX_STANDARD 17
            CXX_STANDARD_REQUIRED ON
            CXX_EXTENSIONS OFF
        )
        ulpgrad_apply_warnings(${name})
        add_test(NAME ${name} COMMAND ${name})
        # Exit code 77 means "the harness measured nothing": ctest reports it as
        # SKIPPED, never as a silent pass. No suite in M1 can reach 77; the hook
        # is in place so the device suites of M7 do not have to change this file.
        set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
    endfunction()

    ulpgrad_add_test(test_config tests/test_config.cpp)
    ulpgrad_add_test(test_bits tests/test_bits.cpp)
    ulpgrad_add_test(test_exp tests/test_exp.cpp)
    ulpgrad_add_test(test_erf tests/test_erf.cpp)
    ulpgrad_add_test(test_log tests/test_log.cpp)
    ulpgrad_add_test(test_rsqrt tests/test_rsqrt.cpp)
    ulpgrad_add_test(test_roots tests/test_roots.cpp)
    ulpgrad_add_test(test_hyperbolic tests/test_hyperbolic.cpp)
    ulpgrad_add_test(test_inverse_hyperbolic tests/test_inverse_hyperbolic.cpp)
    ulpgrad_add_test(test_tanh tests/test_tanh.cpp)
    ulpgrad_add_test(test_trig tests/test_trig.cpp)
    ulpgrad_add_test(test_inverse_trig tests/test_inverse_trig.cpp)
    ulpgrad_add_test(test_hypot tests/test_hypot.cpp)
    ulpgrad_add_test(test_pow tests/test_pow.cpp)
    ulpgrad_add_test(test_remainder tests/test_remainder.cpp)
    ulpgrad_add_test(test_sign tests/test_sign.cpp)
    ulpgrad_add_test(test_predicates tests/test_predicates.cpp)
    ulpgrad_add_test(test_rounding tests/test_rounding.cpp)
    ulpgrad_add_test(test_minmax tests/test_minmax.cpp)
    ulpgrad_add_test(test_fma tests/test_fma.cpp)
    ulpgrad_add_test(test_gelu tests/test_gelu.cpp)
    ulpgrad_add_test(test_sigmoid_silu tests/test_sigmoid_silu.cpp)
    ulpgrad_add_test(test_complex tests/test_complex.cpp)
    ulpgrad_add_test(test_special_cases tests/test_special_cases.cpp)
    ulpgrad_add_test(test_table_freshness tests/test_table_freshness.cpp)
    # The golden format reader and the measurement core are shared with the device
    # suites through the include path above; this suite is where the two-argument,
    # two-output path they only reach in M7 is actually exercised.
    ulpgrad_add_test(test_reference_csv tests/test_reference_csv.cpp)

    # The fp64 line: opt-in headers, schema-4 golden files with typed outputs and a
    # table of their own. The bit suite is here because the keys are the claim that
    # changes at 64 bits -- an int64 distance would wrap from -inf to +inf.
    ulpgrad_add_test(test_fp64_bits tests/test_fp64_bits.cpp)
    ulpgrad_add_test(test_fp64_exp tests/test_fp64_exp.cpp)
    ulpgrad_add_test(test_fp64_log tests/test_fp64_log.cpp)
    ulpgrad_add_test(test_fp64_sign tests/test_fp64_sign.cpp)
    ulpgrad_add_test(test_fp64_predicates tests/test_fp64_predicates.cpp)
    ulpgrad_add_test(test_fp64_rounding tests/test_fp64_rounding.cpp)
    ulpgrad_add_test(test_fp64_minmax tests/test_fp64_minmax.cpp)
    ulpgrad_add_test(test_fp64_special_cases tests/test_fp64_special_cases.cpp)
    ulpgrad_add_test(test_fp64_fma tests/test_fp64_fma.cpp)
    ulpgrad_add_test(test_fp64_remainder tests/test_fp64_remainder.cpp)
    ulpgrad_add_test(test_fp64_roots tests/test_fp64_roots.cpp)
    ulpgrad_add_test(test_fp64_log_scaled tests/test_fp64_log_scaled.cpp)
    ulpgrad_add_test(test_fp64_trig tests/test_fp64_trig.cpp)
    ulpgrad_add_test(test_fp64_inverse_trig tests/test_fp64_inverse_trig.cpp)
    ulpgrad_add_test(test_fp64_hyperbolic tests/test_fp64_hyperbolic.cpp)
    ulpgrad_add_test(test_fp64_erf tests/test_fp64_erf.cpp)
    ulpgrad_add_test(test_fp64_pow tests/test_fp64_pow.cpp)
    ulpgrad_add_test(test_fp64_complex tests/test_fp64_complex.cpp)
    ulpgrad_add_test(test_fp64_table_freshness tests/test_fp64_table_freshness.cpp)

    # Release hygiene: the version in VERSION, in what project() reads, in the
    # README's GIT_TAG and in the newest CHANGELOG heading. Optional on purpose:
    # without an interpreter the test is not registered at all, so a missing
    # Python never looks like a pass. 77 is the suite's "could not run it".
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME test_release_versions
            COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tools/check_release.py
                    ${PROJECT_VERSION}
        )
        set_tests_properties(test_release_versions PROPERTIES SKIP_RETURN_CODE 77)
        # The multi-output branch of the table generator is dead code until
        # `sincos` exists, so it is exercised here: a two-output measurement in a
        # temporary directory must produce one constant per result and never one
        # bound for both.
        add_test(NAME test_gen_table_selfcheck
            COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tools/gen_table.py --self-test
        )
        set_tests_properties(test_gen_table_selfcheck PROPERTIES SKIP_RETURN_CODE 77)
    else()
        message(STATUS "No Python interpreter found: test_release_versions is not registered")
    endif()
endif()

# The README block and the full call sheet, built: a code block that does not compile is prose.
option(ULPGRAD_BUILD_EXAMPLES "Build examples/minimal.cpp and examples/all_functions.cpp" OFF)

if(ULPGRAD_BUILD_EXAMPLES)
    add_executable(ulpgrad_example_minimal examples/minimal.cpp)
    target_link_libraries(ulpgrad_example_minimal PRIVATE ulpgrad::ulpgrad)
    set_target_properties(ulpgrad_example_minimal PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    ulpgrad_apply_warnings(ulpgrad_example_minimal)

    add_executable(ulpgrad_example_all_functions examples/all_functions.cpp)
    target_link_libraries(ulpgrad_example_all_functions PRIVATE ulpgrad::ulpgrad)
    set_target_properties(ulpgrad_example_all_functions PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    ulpgrad_apply_warnings(ulpgrad_example_all_functions)

    # Registered only beside the suites, so the default configure keeps the examples out of ctest.
    if(ULPGRAD_BUILD_TESTS)
        add_test(NAME example_minimal COMMAND ulpgrad_example_minimal)
    endif()
endif()

# The alpaka target: a separate CMake project in examples/alpaka, so its C++20
# and CUDA requirements never reach the core. It fetches alpaka at a pinned
# commit; the adapter header itself is header-only and installs with the rest.
if(ULPGRAD_BUILD_ALPAKA)
    if(CMAKE_VERSION VERSION_LESS 3.28)
        message(FATAL_ERROR "ULPGRAD_BUILD_ALPAKA needs CMake 3.28 or newer: below it FetchContent "
            "cannot keep alpaka's MPL-2.0 headers out of the install tree")
    endif()
    add_subdirectory(examples/alpaka)
endif()

# Package config and version file. VERSION comes from project(): one source, so
# the installed package can never disagree with the build tree.
include(CMakePackageConfigHelpers)

configure_package_config_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/ulpgrad-config.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/ulpgrad-config.cmake
    INSTALL_DESTINATION lib/cmake/ulpgrad
)

write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/ulpgrad-config-version.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/ulpgrad-config.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/ulpgrad-config-version.cmake
    DESTINATION lib/cmake/ulpgrad
)
