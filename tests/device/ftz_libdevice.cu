// What libdevice and the `__` intrinsics lose under -ftz=true, on the golden sample.
//
// The library's own headers are measured by exp_smoke.cu and ftz_check.cu. This
// translation unit asks the neighbouring question: how far off is the code a
// consumer usually calls instead — `expf`, `logf`, `tanhf` and the rest of
// libdevice, plus the `__` intrinsics — once the hardware flushes subnormals.
//
// The same file is compiled twice, `-ftz=false` and `-ftz=true`, into two
// binaries; nothing but the flag can differ. Each binary measures every point of
// the committed golden file of its function against the correctly rounded value,
// and writes the raw result bits to a dump so a second step can count the points
// that differ between the two builds. The flag in effect is read from a kernel,
// not trusted from the command line: a report that says `-ftz=true` must show it.
//
// The reader is tools/reference_csv.h and the distance is
// ulpgrad::detail::ulp_distance, the same pair tests/device/harness.h uses; the
// column layout is exp_smoke.cu's, with one result per row. Host parity is not part
// of this measurement: libdevice exists only for the device, so there is no host
// build of the same call to compare the device against.
//
// Usage: ftz_libdevice <reference-dir> [dump-path]
//   The dump is binary: "FTZL", version, row count, then per row the point count
//   and one uint32 bit pattern per point, in table order. tools/ftz_report.py
//   joins the two dumps and writes data/ftz-comparison.json and its .md.
//
// Exit codes: 0 measured, 1 the sample could not be read or run, 77 no device.

#include "harness.h"
#include "measurement.h"  // the bucket split is the same one error-bounds.json uses

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using ulpgrad::detail::bit_pattern_to_float;
using ulpgrad::detail::float_to_bit_pattern;
using ulpgrad::detail::ulp_distance;
using ulpgrad_harness::is_nan_bits;
using ulpgrad_reference::File;

constexpr int kMaxArity = ulpgrad_harness::kMaxArity;

// The promise the CUDA 12.6 Programming Guide, appendix Mathematical Functions,
// makes for one implementation: a ULP figure for the full range, or an
// absolute-error figure on an interval instead of one.
struct Promise {
    int max_ulp;        // full-range maximum ULP, 0 when the appendix gives none
    float absolute;     // absolute-error figure on [lo, hi], 0 when there is none
    float lo;
    float hi;
    bool exp_formula;   // __expf: 2 + floor(abs(1.173 x)), the one documented formula
};

// One function on one implementation. `slot` is the column the kernel writes and
// must equal the row's index: the kernel's assignments and this table are the same
// order, and the check in main is what makes a mismatch say so.
struct Row {
    const char* function;        // the golden file's stem
    const char* implementation;  // the call being measured
    int slot;
    int arity;
    Promise promise;
    const char* documented;      // the appendix's figure, or what it says instead
};

// The candidate list, grouped by golden file: the intrinsic where one exists, then
// the libdevice function alone for the rest. `__tanf` is absent on purpose: the
// library ships no `tan`, so there is no golden file whose reference is a tangent,
// and measuring it against `tanh`'s would answer about a different function.
constexpr Row kRows[] = {
    {"exp", "expf", 0, 1, {2, 0.0f, 0.0f, 0.0f, false}, "2 (full range)"},
    {"exp", "__expf", 1, 1, {0, 0.0f, 0.0f, 0.0f, true}, "2 + floor(abs(1.173 x))"},
    {"log", "logf", 2, 1, {1, 0.0f, 0.0f, 0.0f, false}, "1 (full range)"},
    {"log", "__logf", 3, 1,
     {3, 3.58878791e-07f, 0.5f, 2.0f, false},
     "2^-21.41 absolute on [0.5, 2], 3 ULP otherwise"},
    {"log2", "log2f", 4, 1, {1, 0.0f, 0.0f, 0.0f, false}, "1 (full range)"},
    {"log2", "__log2f", 5, 1,
     {2, 2.38418579e-07f, 0.5f, 2.0f, false},
     "2^-22 absolute on [0.5, 2], 2 ULP otherwise"},
    {"sin", "sinf", 6, 1, {2, 0.0f, 0.0f, 0.0f, false}, "2 (full range)"},
    {"sin", "__sinf", 7, 1,
     {0, 3.58878791e-07f, -3.14159274f, 3.14159274f, false},
     "2^-21.41 absolute on [-pi, pi], larger otherwise"},
    {"cos", "cosf", 8, 1, {2, 0.0f, 0.0f, 0.0f, false}, "2 (full range)"},
    {"cos", "__cosf", 9, 1,
     {0, 4.17998181e-07f, -3.14159274f, 3.14159274f, false},
     "2^-21.19 absolute on [-pi, pi], larger otherwise"},
    {"tanh", "tanhf", 10, 1, {2, 0.0f, 0.0f, 0.0f, false}, "2 (full range)"},
    {"expm1", "expm1f", 11, 1, {1, 0.0f, 0.0f, 0.0f, false}, "1 (full range)"},
    {"log1p", "log1pf", 12, 1, {1, 0.0f, 0.0f, 0.0f, false}, "1 (full range)"},
    {"rsqrt", "rsqrtf", 13, 1, {2, 0.0f, 0.0f, 0.0f, false}, "2 (full range)"},
    {"erf", "erff", 14, 1, {2, 0.0f, 0.0f, 0.0f, false}, "2 (full range)"},
    {"erfc", "erfcf", 15, 1, {4, 0.0f, 0.0f, 0.0f, false}, "4 (full range)"},
    {"asin", "asinf", 16, 1, {2, 0.0f, 0.0f, 0.0f, false}, "2 (full range)"},
    {"atan2", "atan2f", 17, 2, {3, 0.0f, 0.0f, 0.0f, false}, "3 (full range)"},
    {"hypot", "hypotf", 18, 2, {3, 0.0f, 0.0f, 0.0f, false}, "3 (full range)"},
};

constexpr int kRowCount = static_cast<int>(sizeof kRows / sizeof kRows[0]);

// One assignment per row, in the table's order: the column index is the row index.
// The kernel is told the file's arity so the two-argument rows never read a column
// that was not uploaded. No `-use_fast_math` anywhere: `expf` is libdevice.
__global__ void apply(const float* x, float* y, int n, int arity) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    if (arity == 1) {
        y[0 * n + i] = expf(x[i]);
        y[1 * n + i] = __expf(x[i]);
        y[2 * n + i] = logf(x[i]);
        y[3 * n + i] = __logf(x[i]);
        y[4 * n + i] = log2f(x[i]);
        y[5 * n + i] = __log2f(x[i]);
        y[6 * n + i] = sinf(x[i]);
        y[7 * n + i] = __sinf(x[i]);
        y[8 * n + i] = cosf(x[i]);
        y[9 * n + i] = __cosf(x[i]);
        y[10 * n + i] = tanhf(x[i]);
        y[11 * n + i] = expm1f(x[i]);
        y[12 * n + i] = log1pf(x[i]);
        y[13 * n + i] = rsqrtf(x[i]);
        y[14 * n + i] = erff(x[i]);
        y[15 * n + i] = erfcf(x[i]);
        y[16 * n + i] = asinf(x[i]);
    } else {
        y[17 * n + i] = atan2f(x[i], x[1 * n + i]);
        y[18 * n + i] = hypotf(x[i], x[1 * n + i]);
    }
}

// What the build does to a subnormal operand, read from the hardware: twice the
// smallest subnormal is still representable, so only a flushed build answers zero.
__global__ void probe(const float* in, float* out) {
    out[0] = in[0] * 2.0f;
#ifdef __CUDA_ARCH__
    out[1] = static_cast<float>(__CUDA_ARCH__);  // device pass only: the arch the code was built for
#else
    out[1] = 0.0f;  // the host pass parses this body and has no arch
#endif
}

enum class Verdict { kWithin, kOver, kNoPromise };

// One point against the appendix's promise. `difference` is |got - reference| and
// is only asked for where the appendix states an absolute error.
Verdict judge(const Promise& promise, const float* arguments, unsigned distance, float difference) {
    if (promise.exp_formula) {
        const float magnitude = std::fabs(arguments[0]);
        if (!(magnitude < 1.0e9f)) {  // no finite formula to apply: the same infinity only
            return distance == 0u ? Verdict::kWithin : Verdict::kOver;
        }
        const unsigned bound = 2u + static_cast<unsigned>(1.173f * magnitude);
        return distance <= bound ? Verdict::kWithin : Verdict::kOver;
    }
    if (promise.absolute > 0.0f) {
        const float x = arguments[0];
        if (x >= promise.lo && x <= promise.hi) {
            return difference <= promise.absolute ? Verdict::kWithin : Verdict::kOver;
        }
        if (promise.max_ulp == 0) {
            return Verdict::kNoPromise;
        }
        return distance <= static_cast<unsigned>(promise.max_ulp) ? Verdict::kWithin
                                                                  : Verdict::kOver;
    }
    if (promise.max_ulp == 0) {
        return Verdict::kNoPromise;
    }
    return distance <= static_cast<unsigned>(promise.max_ulp) ? Verdict::kWithin : Verdict::kOver;
}

struct BucketTally {
    long long points = 0;
    unsigned max_ulp = 0;
};

struct Tally {
    long long points = 0;
    long long bit_points = 0;
    long long bit_mismatches = 0;
    long long over = 0;
    long long undocumented = 0;
    unsigned max_ulp = 0;
    std::uint32_t worst_inputs[kMaxArity] = {};
    std::uint32_t worst_got = 0;
    std::uint32_t worst_reference = 0;
    BucketTally buckets[ulpgrad_measure::kBucketCount] = {};
};

void tally_point(const Row& row, const File& file, int point, const float* arguments,
                 std::uint32_t got_bits, Tally* tally) {
    const std::uint32_t reference_bits = file.output(static_cast<std::size_t>(point), 0);
    ++tally->points;
    bool argument_is_nan = false;
    for (int a = 0; a < row.arity; ++a) {
        argument_is_nan = argument_is_nan || is_nan_bits(float_to_bit_pattern(arguments[a]));
    }
    if (argument_is_nan || is_nan_bits(reference_bits)) {
        ++tally->bit_points;
        if (got_bits != reference_bits) {
            ++tally->bit_mismatches;
        }
        return;
    }
    const float got = bit_pattern_to_float(got_bits);
    const float reference = bit_pattern_to_float(reference_bits);
    const unsigned distance = ulp_distance(got, reference);
    std::uint32_t magnitude = 0;
    for (int a = 0; a < row.arity; ++a) {
        const std::uint32_t absolute = float_to_bit_pattern(arguments[a]) & 0x7FFFFFFFu;
        magnitude = absolute > magnitude ? absolute : magnitude;
    }
    BucketTally& bucket = tally->buckets[ulpgrad_measure::bucket_of(magnitude)];
    ++bucket.points;
    if (distance > bucket.max_ulp) {
        bucket.max_ulp = distance;
    }
    if (distance > tally->max_ulp) {
        tally->max_ulp = distance;
        tally->worst_got = got_bits;
        tally->worst_reference = reference_bits;
        for (int a = 0; a < row.arity; ++a) {
            tally->worst_inputs[a] = float_to_bit_pattern(arguments[a]);
        }
    }
    switch (judge(row.promise, arguments, distance, std::fabs(got - reference))) {
        case Verdict::kOver:
            ++tally->over;
            break;
        case Verdict::kNoPromise:
            ++tally->undocumented;
            break;
        case Verdict::kWithin:
            break;
    }
}

bool write_dump(const std::string& path, const std::vector<std::vector<std::uint32_t>>& columns) {
    std::FILE* stream = std::fopen(path.c_str(), "wb");
    if (stream == nullptr) {
        std::fprintf(stderr, "error: cannot write %s\n", path.c_str());
        return false;
    }
    const std::uint32_t magic = 0x46545A4Cu;  // "FTZL"
    const std::uint32_t version = 1;
    const std::uint32_t count = static_cast<std::uint32_t>(columns.size());
    const std::uint32_t reserved = 0;
    bool ok = std::fwrite(&magic, sizeof magic, 1, stream) == 1 &&
              std::fwrite(&version, sizeof version, 1, stream) == 1 &&
              std::fwrite(&count, sizeof count, 1, stream) == 1 &&
              std::fwrite(&reserved, sizeof reserved, 1, stream) == 1;
    for (const std::vector<std::uint32_t>& column : columns) {
        const std::uint32_t points = static_cast<std::uint32_t>(column.size());
        ok = ok && std::fwrite(&points, sizeof points, 1, stream) == 1 &&
             std::fwrite(column.data(), sizeof(std::uint32_t), column.size(), stream) ==
                 column.size();
    }
    std::fclose(stream);
    if (!ok) {
        std::fprintf(stderr, "error: short write to %s\n", path.c_str());
    }
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) {
        std::fprintf(stderr,
                     "usage: %s <reference-dir> [dump-path]\n"
                     "  <reference-dir> holds the golden CSVs, for example data/reference\n",
                     argv[0]);
        return 1;
    }
    const std::string reference_directory = argv[1];
    const std::string dump_path = argc == 3 ? argv[2] : std::string();

    for (int r = 0; r < kRowCount; ++r) {
        if (kRows[r].slot != r) {
            std::fprintf(stderr, "error: row %d says slot %d, the kernel writes the table's order\n",
                         r, kRows[r].slot);
            return 1;
        }
    }

    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::printf("[ SKIPPED ] no CUDA device available\n");
        return 77;
    }
    cudaDeviceProp properties{};
    int driver = 0;
    int runtime = 0;
    if (cudaGetDeviceProperties(&properties, 0) == cudaSuccess) {
        cudaDriverGetVersion(&driver);
        cudaRuntimeGetVersion(&runtime);
        std::printf("device: %s, sm_%d%d, CUDA driver %d.%d, runtime %d.%d\n", properties.name,
                    properties.major, properties.minor, driver / 1000, (driver % 1000) / 10,
                    runtime / 1000, (runtime % 1000) / 10);
    }
    std::printf("compiler: nvcc %d.%d.%d, host MSVC %d\n", __CUDACC_VER_MAJOR__,
                __CUDACC_VER_MINOR__, __CUDACC_VER_BUILD__, _MSC_VER);

    // The flag this binary was built with, measured: the smallest subnormal halved.
    float* device_probe = nullptr;
    float* device_probe_result = nullptr;
    float probe_result[2] = {};
    const float half_subnormal = bit_pattern_to_float(0x00000001u);
    bool ftz_flushed = false;
    int compiled_arch = 0;
    if (cudaMalloc(&device_probe, sizeof(float)) != cudaSuccess ||
        cudaMalloc(&device_probe_result, 2 * sizeof(float)) != cudaSuccess) {
        std::fprintf(stderr, "error: cudaMalloc failed\n");
        return 1;
    }
    cudaMemcpy(device_probe, &half_subnormal, sizeof(float), cudaMemcpyHostToDevice);
    probe<<<1, 1>>>(device_probe, device_probe_result);
    cudaDeviceSynchronize();
    cudaMemcpy(probe_result, device_probe_result, 2 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(device_probe);
    cudaFree(device_probe_result);
    ftz_flushed = float_to_bit_pattern(probe_result[0]) == 0u;
    compiled_arch = static_cast<int>(probe_result[1]);
    std::printf("build: device code __CUDA_ARCH__ %d, subnormal operand %s\n", compiled_arch,
                ftz_flushed ? "flushed" : "kept");

    // One golden file per distinct function, read by the only reader of the format.
    std::vector<File> files;
    std::vector<int> file_of_row(kRowCount, -1);
    long long golden_points = 0;
    for (int r = 0; r < kRowCount; ++r) {
        if (r > 0 && std::strcmp(kRows[r].function, kRows[r - 1].function) == 0) {
            file_of_row[r] = file_of_row[r - 1];
            continue;
        }
        const std::string path = reference_directory + "/" + kRows[r].function + ".csv";
        File file;
        std::string error;
        if (!ulpgrad_reference::read(path, &file, &error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
        if (file.function != kRows[r].function) {
            std::fprintf(stderr, "error: %s names %s, the row says %s\n", path.c_str(),
                         file.function.c_str(), kRows[r].function);
            return 1;
        }
        if (file.arity != kRows[r].arity || file.outputs != 1) {
            std::fprintf(stderr, "error: %s declares arity %d and %d outputs, the row says %d and 1\n",
                         path.c_str(), file.arity, file.outputs, kRows[r].arity);
            return 1;
        }
        file_of_row[r] = static_cast<int>(files.size());
        golden_points += static_cast<long long>(file.rows());
        files.push_back(file);
    }
    std::printf("reference: %s, %d golden files, %lld points\n", reference_directory.c_str(),
                static_cast<int>(files.size()), golden_points);
    std::printf("rows: %d measurements, one per function and implementation\n", kRowCount);

    std::vector<Tally> tallies(kRowCount);
    std::vector<std::vector<std::uint32_t>> dumped(kRowCount);

    for (std::size_t f = 0; f < files.size(); ++f) {
        const File& file = files[f];
        const int n = static_cast<int>(file.rows());
        const int arity = file.arity;
        std::vector<float> inputs(static_cast<std::size_t>(arity) * n);
        for (int point = 0; point < n; ++point) {
            for (int a = 0; a < arity; ++a) {
                inputs[static_cast<std::size_t>(a) * n + point] =
                    bit_pattern_to_float(file.input(static_cast<std::size_t>(point), a));
            }
        }

        float* device_x = nullptr;
        float* device_y = nullptr;
        const std::size_t input_bytes = inputs.size() * sizeof(float);
        const std::size_t output_count = static_cast<std::size_t>(kRowCount) * n;
        if (cudaMalloc(&device_x, input_bytes) != cudaSuccess ||
            cudaMalloc(&device_y, output_count * sizeof(float)) != cudaSuccess) {
            std::fprintf(stderr, "error: cudaMalloc failed\n");
            return 1;
        }
        if (cudaMemcpy(device_x, inputs.data(), input_bytes, cudaMemcpyHostToDevice) !=
            cudaSuccess) {
            std::fprintf(stderr, "error: cudaMemcpy to device failed\n");
            return 1;
        }
        apply<<<(n + 255) / 256, 256>>>(device_x, device_y, n, arity);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "error: kernel failed: %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        std::vector<float> results(output_count);
        if (cudaMemcpy(results.data(), device_y, output_count * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "error: cudaMemcpy to host failed\n");
            return 1;
        }
        cudaFree(device_x);
        cudaFree(device_y);

        for (int r = 0; r < kRowCount; ++r) {
            if (file_of_row[r] != static_cast<int>(f)) {
                continue;
            }
            std::vector<std::uint32_t>& column = dumped[static_cast<std::size_t>(r)];
            column.resize(static_cast<std::size_t>(n));
            for (int point = 0; point < n; ++point) {
                float arguments[kMaxArity] = {};
                for (int a = 0; a < arity; ++a) {
                    arguments[a] = inputs[static_cast<std::size_t>(a) * n + point];
                }
                const std::uint32_t got_bits = float_to_bit_pattern(
                    results[static_cast<std::size_t>(r) * n + point]);
                column[static_cast<std::size_t>(point)] = got_bits;
                tally_point(kRows[r], file, point, arguments, got_bits,
                            &tallies[static_cast<std::size_t>(r)]);
            }
        }
    }

    for (int r = 0; r < kRowCount; ++r) {
        const Tally& tally = tallies[static_cast<std::size_t>(r)];
        std::printf(
            "RESULT function=%s implementation=%s points=%lld max_ulp=%u over=%lld"
            " undocumented=%lld bit=%lld bit_mismatch=%lld worst_got=0x%08X"
            " worst_reference=0x%08X worst_inputs=",
            kRows[r].function, kRows[r].implementation, tally.points, tally.max_ulp, tally.over,
            tally.undocumented, tally.bit_points, tally.bit_mismatches, tally.worst_got,
            tally.worst_reference);
        for (int a = 0; a < kRows[r].arity; ++a) {
            std::printf("%s0x%08X", a == 0 ? "" : ",", tally.worst_inputs[a]);
        }
        std::printf("\n");
        for (int b = 0; b < ulpgrad_measure::kBucketCount; ++b) {
            const BucketTally& bucket = tally.buckets[b];
            std::printf("BUCKET function=%s implementation=%s range=%s max_ulp=%u points=%lld\n",
                        kRows[r].function, kRows[r].implementation,
                        ulpgrad_measure::kBucketRange[b], bucket.max_ulp, bucket.points);
        }
    }
    for (int r = 0; r < kRowCount; ++r) {
        std::printf("DOC function=%s implementation=%s bound=%d text=%s\n", kRows[r].function,
                    kRows[r].implementation, kRows[r].promise.max_ulp, kRows[r].documented);
    }

    if (!dump_path.empty() && !write_dump(dump_path, dumped)) {
        return 1;
    }
    return 0;
}
