// The identity of the machine a measurement ran on. Shared by the two
// measurement tools (tools/measure_bounds.cpp for float32, tools/measure_bounds_fp64.cpp
// for float64) so the `machine` block of the JSON is written by one piece of code:
// a run that cannot say which compiler and which CPU produced it is not
// reproducible, and two copies of that block diverge on the first new toolchain.

#pragma once

#include <cstdlib>
#include <fstream>
#include <string>

namespace ulpgrad_report {

// The identity every measurement carries into data/error-bounds*.json. The MSVC
// form is the one the committed canonical measurement already contains, so a
// re-run on the same toolset reproduces it byte for byte.
inline std::string compiler_description() {
#if defined(_MSC_VER)
    return "MSVC " + std::to_string(_MSC_FULL_VER % 100000);
#elif defined(__clang__)
    return "Clang " + std::to_string(__clang_major__ * 100 + __clang_minor__);
#elif defined(__GNUC__)
    return "GCC " + std::to_string(__GNUC__) + "." + std::to_string(__GNUC_MINOR__) + "." +
           std::to_string(__GNUC_PATCHLEVEL__);
#else
    return "unknown";
#endif
}

#if !defined(_WIN32)
// /proc/cpuinfo, "model name". A measurement without the CPU it ran on cannot be
// reproduced or explained, and PROCESSOR_IDENTIFIER exists only on Windows.
inline std::string cpu_model_name() {
    std::ifstream stream("/proc/cpuinfo");
    std::string line;
    while (std::getline(stream, line)) {
        const std::size_t at = line.find("model name");
        if (at == std::string::npos) {
            continue;
        }
        const std::size_t colon = line.find(':', at);
        if (colon == std::string::npos) {
            continue;
        }
        std::size_t begin = colon + 1;
        while (begin < line.size() && (line[begin] == ' ' || line[begin] == '\t')) {
            ++begin;
        }
        std::size_t end = line.size();
        while (end > begin && (line[end - 1] == '\r' || line[end - 1] == ' ' ||
                               line[end - 1] == '\t')) {
            --end;
        }
        return line.substr(begin, end - begin);
    }
    return "unknown";
}
#endif

inline std::string cpu_name() {
#if defined(_WIN32)
    const char* cpu = std::getenv("PROCESSOR_IDENTIFIER");
    return (cpu != nullptr) ? cpu : "unknown";
#else
    return cpu_model_name();
#endif
}

inline const char* os_name() {
#if defined(_WIN32)
    return "Windows";
#elif defined(__linux__)
    return "Linux";
#elif defined(__APPLE__)
    return "macOS";
#else
    return "unknown";
#endif
}

inline const char* architecture() {
#if defined(_M_X64) || defined(__x86_64__)
    return "x64";
#elif defined(_M_ARM64) || defined(__aarch64__)
    return "arm64";
#elif defined(__i386__) || defined(_M_IX86)
    return "x86";
#else
    return "unknown";
#endif
}

}  // namespace ulpgrad_report
