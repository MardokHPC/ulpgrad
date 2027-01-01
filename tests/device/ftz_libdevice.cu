// What libdevice and the `__` intrinsics lose under -ftz=true, on the golden sample.
//
// The library's own headers are measured by exp_smoke.cu and ftz_check.cu. This
// translation unit asks the neighbouring question: how far off is the code a
// consumer usually calls instead — `expf`, `logf`, `tanhf` and the rest of
// libdevice, plus the `__` intrinsics — once the hardware flushes subnormals.
//
// The same file is compiled twice, `-ftz=false` and `-ftz=true`, into two
// binaries; nothing but the flag can differ. Each binary measures every point of
// the committed golden file of its function against the correctly rounded value
// (or, for the bool and int64 service outputs, against the exact golden value),
// and writes the raw result bits to a dump so a second step can count the points
// that differ between the two builds. The flag in effect is read from a kernel,
// not trusted from the command line: a report that says `-ftz=true` must show it.
//
// Every one of the forty-seven float32 scalar golden files is measured where a
// comparison exists: libdevice's own function, the `__` intrinsic where the
// appendix names one. `sigmoid`, `silu` and `gelu_tanh` have no counterpart in
// libdevice (the library's own functions are the only implementation), so this
// run has no row for them; tools/ftz_report.py records that gap explicitly.
// The complex layer has no libdevice counterpart either and stays out.
//
// The reader is tools/reference_csv.h and the distance is
// ulpgrad::detail::ulp_distance, the same pair tests/device/harness.h uses. Host
// parity is not part of this measurement: libdevice exists only for the device,
// so there is no host build of the same call to compare the device against.
//
// Usage: ftz_libdevice <reference-dir> [dump-path]
//   The dump is binary, version 2: "FTZL", version, row count, reserved, then per
//   row the point count, the kind (0 binary32, 1 bool, 2 int64) and one
//   little-endian uint64 per point, in table order. tools/ftz_report.py joins
//   the two dumps and writes data/ftz-comparison.json and its .md.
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
// absolute-error figure on an interval instead of one. `max_ulp` is -1 when the
// appendix gives no ULP figure at all, 0 when the figure is exact.
struct Promise {
    int max_ulp;
    float absolute;     // absolute-error figure on [lo, hi], 0 when there is none
    float lo;
    float hi;
    bool exp_formula;   // __expf: 2 + floor(abs(1.173 x)), the one documented formula
};

enum class Kind { kBinary32, kBool, kInt64 };

const char* kind_name(Kind kind) {
    switch (kind) {
        case Kind::kBool:
            return "bool";
        case Kind::kInt64:
            return "int64";
        case Kind::kBinary32:
        default:
            return "binary32";
    }
}

// One implementation on one output of one golden file. `slot` is the column the
// kernel writes and must equal the row's index: the kernel's assignments and
// this table are the same order, and the check in main is what makes a mismatch
// say so. Rows are grouped by arity (unary, binary, ternary) so the kernel has
// one branch per arity; within a group they follow the golden file name.
struct Row {
    const char* function;        // the golden file's stem
    const char* implementation;  // the call being measured
    int slot;
    int output;                  // which result column of the file this row reads
    int outputs;                 // how many results the file declares
    Kind kind;
    int arity;
    Promise promise;
    const char* documented;      // the appendix's figure, or what it says instead
};

constexpr const char* kNoFigure = "no ULP figure in the appendix";

constexpr Row kRows[] = {
    // Unary, binary32 output.
    {"abs", "fabsf", 0, 0, 1, Kind::kBinary32, 1, {-1, 0.0f, 0.0f, 0.0f, false}, kNoFigure},
    {"acos", "acosf", 1, 0, 1, Kind::kBinary32, 1, {2, 0.0f, 0.0f, 0.0f, false}, "2 (full range)"},
    {"acosh", "acoshf", 2, 0, 1, Kind::kBinary32, 1, {4, 0.0f, 0.0f, 0.0f, false}, "4 (full range)"},
    {"asin", "asinf", 3, 0, 1, Kind::kBinary32, 1, {2, 0.0f, 0.0f, 0.0f, false}, "2 (full range)"},
    {"asinh", "asinhf", 4, 0, 1, Kind::kBinary32, 1, {3, 0.0f, 0.0f, 0.0f, false}, "3 (full range)"},
    {"atan", "atanf", 5, 0, 1, Kind::kBinary32, 1, {2, 0.0f, 0.0f, 0.0f, false}, "2 (full range)"},
    {"atanh", "atanhf", 6, 0, 1, Kind::kBinary32, 1, {3, 0.0f, 0.0f, 0.0f, false}, "3 (full range)"},
    {"cbrt", "cbrtf", 7, 0, 1, Kind::kBinary32, 1, {1, 0.0f, 0.0f, 0.0f, false}, "1 (full range)"},
    {"ceil", "ceilf", 8, 0, 1, Kind::kBinary32, 1, {0, 0.0f, 0.0f, 0.0f, false}, "0 (full range)"},
    {"cos", "cosf", 9, 0, 1, Kind::kBinary32, 1, {2, 0.0f, 0.0f, 0.0f, false}, "2 (full range)"},
    {"cos", "__cosf", 10, 0, 1, Kind::kBinary32, 1,
     {-1, 4.17998181e-07f, -3.14159274f, 3.14159274f, false},
     "2^-21.19 absolute on [-pi, pi], larger otherwise"},
    {"cosh", "coshf", 11, 0, 1, Kind::kBinary32, 1, {2, 0.0f, 0.0f, 0.0f, false}, "2 (full range)"},
    {"erf", "erff", 12, 0, 1, Kind::kBinary32, 1, {2, 0.0f, 0.0f, 0.0f, false}, "2 (full range)"},
    {"erfc", "erfcf", 13, 0, 1, Kind::kBinary32, 1, {4, 0.0f, 0.0f, 0.0f, false}, "4 (full range)"},
    {"exp", "expf", 14, 0, 1, Kind::kBinary32, 1, {2, 0.0f, 0.0f, 0.0f, false}, "2 (full range)"},
    {"exp", "__expf", 15, 0, 1, Kind::kBinary32, 1, {-1, 0.0f, 0.0f, 0.0f, true},
     "2 + floor(abs(1.173 x))"},
    {"exp2", "exp2f", 16, 0, 1, Kind::kBinary32, 1, {2, 0.0f, 0.0f, 0.0f, false}, "2 (full range)"},
    {"expm1", "expm1f", 17, 0, 1, Kind::kBinary32, 1, {1, 0.0f, 0.0f, 0.0f, false}, "1 (full range)"},
    {"floor", "floorf", 18, 0, 1, Kind::kBinary32, 1, {0, 0.0f, 0.0f, 0.0f, false}, "0 (full range)"},
    {"isfinite", "__finitef", 19, 0, 1, Kind::kBool, 1, {-1, 0.0f, 0.0f, 0.0f, false},
     "no ULP figure; compared exact"},
    {"isinf", "__isinff", 20, 0, 1, Kind::kBool, 1, {-1, 0.0f, 0.0f, 0.0f, false},
     "no ULP figure; compared exact"},
    {"isnan", "__isnanf", 21, 0, 1, Kind::kBool, 1, {-1, 0.0f, 0.0f, 0.0f, false},
     "no ULP figure; compared exact"},
    {"llround", "llroundf", 22, 0, 1, Kind::kInt64, 1, {0, 0.0f, 0.0f, 0.0f, false},
     "0 (full range)"},
    {"log", "logf", 23, 0, 1, Kind::kBinary32, 1, {1, 0.0f, 0.0f, 0.0f, false}, "1 (full range)"},
    {"log", "__logf", 24, 0, 1, Kind::kBinary32, 1,
     {3, 3.58878791e-07f, 0.5f, 2.0f, false},
     "2^-21.41 absolute on [0.5, 2], 3 ULP otherwise"},
    {"log10", "log10f", 25, 0, 1, Kind::kBinary32, 1, {2, 0.0f, 0.0f, 0.0f, false}, "2 (full range)"},
    {"log10", "__log10f", 26, 0, 1, Kind::kBinary32, 1,
     {3, 5.96046448e-08f, 0.5f, 2.0f, false},
     "2^-24 absolute on [0.5, 2], 3 ULP otherwise"},
    {"log1p", "log1pf", 27, 0, 1, Kind::kBinary32, 1, {1, 0.0f, 0.0f, 0.0f, false}, "1 (full range)"},
    {"log2", "log2f", 28, 0, 1, Kind::kBinary32, 1, {1, 0.0f, 0.0f, 0.0f, false}, "1 (full range)"},
    {"log2", "__log2f", 29, 0, 1, Kind::kBinary32, 1,
     {2, 2.38418579e-07f, 0.5f, 2.0f, false},
     "2^-22 absolute on [0.5, 2], 2 ULP otherwise"},
    {"lround", "lroundf", 30, 0, 1, Kind::kInt64, 1, {0, 0.0f, 0.0f, 0.0f, false},
     "0 (full range)"},
    {"round", "roundf", 31, 0, 1, Kind::kBinary32, 1, {0, 0.0f, 0.0f, 0.0f, false}, "0 (full range)"},
    {"rsqrt", "rsqrtf", 32, 0, 1, Kind::kBinary32, 1, {2, 0.0f, 0.0f, 0.0f, false}, "2 (full range)"},
    {"sin", "sinf", 33, 0, 1, Kind::kBinary32, 1, {2, 0.0f, 0.0f, 0.0f, false}, "2 (full range)"},
    {"sin", "__sinf", 34, 0, 1, Kind::kBinary32, 1,
     {-1, 3.58878791e-07f, -3.14159274f, 3.14159274f, false},
     "2^-21.41 absolute on [-pi, pi], larger otherwise"},
    {"sincos", "sincosf", 35, 0, 2, Kind::kBinary32, 1, {2, 0.0f, 0.0f, 0.0f, false},
     "2 (full range)"},
    {"sincos", "sincosf", 36, 1, 2, Kind::kBinary32, 1, {2, 0.0f, 0.0f, 0.0f, false},
     "2 (full range)"},
    {"sincos", "__sincosf", 37, 0, 2, Kind::kBinary32, 1,
     {-1, 3.58878791e-07f, -3.14159274f, 3.14159274f, false},
     "same as __sinf: 2^-21.41 absolute on [-pi, pi]"},
    {"sincos", "__sincosf", 38, 1, 2, Kind::kBinary32, 1,
     {-1, 4.17998181e-07f, -3.14159274f, 3.14159274f, false},
     "same as __cosf: 2^-21.19 absolute on [-pi, pi]"},
    {"sinh", "sinhf", 39, 0, 1, Kind::kBinary32, 1, {3, 0.0f, 0.0f, 0.0f, false}, "3 (full range)"},
    {"sqrt", "sqrtf", 40, 0, 1, Kind::kBinary32, 1, {0, 0.0f, 0.0f, 0.0f, false},
     "0 (-prec-sqrt=true default; 1 on sm_5.2+ otherwise)"},
    {"tan", "tanf", 41, 0, 1, Kind::kBinary32, 1, {4, 0.0f, 0.0f, 0.0f, false}, "4 (full range)"},
    {"tan", "__tanf", 42, 0, 1, Kind::kBinary32, 1, {-1, 0.0f, 0.0f, 0.0f, false},
     "derived from __sinf(x) * (1/__cosf(x)), no figure"},
    {"tanh", "tanhf", 43, 0, 1, Kind::kBinary32, 1, {2, 0.0f, 0.0f, 0.0f, false}, "2 (full range)"},
    {"trunc", "truncf", 44, 0, 1, Kind::kBinary32, 1, {0, 0.0f, 0.0f, 0.0f, false}, "0 (full range)"},
    // Binary.
    {"atan2", "atan2f", 45, 0, 1, Kind::kBinary32, 2, {3, 0.0f, 0.0f, 0.0f, false}, "3 (full range)"},
    {"copysign", "copysignf", 46, 0, 1, Kind::kBinary32, 2, {-1, 0.0f, 0.0f, 0.0f, false},
     kNoFigure},
    {"fmod", "fmodf", 47, 0, 1, Kind::kBinary32, 2, {0, 0.0f, 0.0f, 0.0f, false}, "0 (full range)"},
    {"hypot", "hypotf", 48, 0, 1, Kind::kBinary32, 2, {3, 0.0f, 0.0f, 0.0f, false}, "3 (full range)"},
    {"max", "fmaxf", 49, 0, 1, Kind::kBinary32, 2, {-1, 0.0f, 0.0f, 0.0f, false}, kNoFigure},
    {"min", "fminf", 50, 0, 1, Kind::kBinary32, 2, {-1, 0.0f, 0.0f, 0.0f, false}, kNoFigure},
    {"pow", "powf", 51, 0, 1, Kind::kBinary32, 2, {4, 0.0f, 0.0f, 0.0f, false}, "4 (full range)"},
    {"pow", "__powf", 52, 0, 1, Kind::kBinary32, 2, {-1, 0.0f, 0.0f, 0.0f, false},
     "derived from exp2f(y * __log2f(x)), no figure"},
    {"remainder", "remainderf", 53, 0, 1, Kind::kBinary32, 2, {0, 0.0f, 0.0f, 0.0f, false},
     "0 (full range)"},
    // Ternary.
    {"fma", "fmaf", 54, 0, 1, Kind::kBinary32, 3, {0, 0.0f, 0.0f, 0.0f, false}, "0 (full range)"},
};

constexpr int kRowCount = static_cast<int>(sizeof kRows / sizeof kRows[0]);
constexpr int kUnaryFirst = 0;
constexpr int kUnaryLast = 44;
constexpr int kBinaryFirst = 45;
constexpr int kBinaryLast = 53;
constexpr int kTernaryFirst = 54;
constexpr int kTernaryLast = 54;

// One assignment per row, in the table's order: the column index is the row index.
// The kernel is told the file's arity so the two- and three-argument rows never
// read a column that was not uploaded. No `-use_fast_math` anywhere: `expf` is
// libdevice. Bool and int64 results go to `raw` as 0/1 and two's complement.
__global__ void apply(const float* x, float* y, unsigned long long* raw, int n, int arity) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    if (arity == 1) {
        const float a = x[i];
        float s = 0.0f;
        float c = 0.0f;
        y[0 * n + i] = fabsf(a);
        y[1 * n + i] = acosf(a);
        y[2 * n + i] = acoshf(a);
        y[3 * n + i] = asinf(a);
        y[4 * n + i] = asinhf(a);
        y[5 * n + i] = atanf(a);
        y[6 * n + i] = atanhf(a);
        y[7 * n + i] = cbrtf(a);
        y[8 * n + i] = ceilf(a);
        y[9 * n + i] = cosf(a);
        y[10 * n + i] = __cosf(a);
        y[11 * n + i] = coshf(a);
        y[12 * n + i] = erff(a);
        y[13 * n + i] = erfcf(a);
        y[14 * n + i] = expf(a);
        y[15 * n + i] = __expf(a);
        y[16 * n + i] = exp2f(a);
        y[17 * n + i] = expm1f(a);
        y[18 * n + i] = floorf(a);
        raw[19 * n + i] = __finitef(a) ? 1ULL : 0ULL;
        raw[20 * n + i] = __isinff(a) ? 1ULL : 0ULL;
        raw[21 * n + i] = __isnanf(a) ? 1ULL : 0ULL;
        raw[22 * n + i] = static_cast<unsigned long long>(static_cast<long long>(llroundf(a)));
        y[23 * n + i] = logf(a);
        y[24 * n + i] = __logf(a);
        y[25 * n + i] = log10f(a);
        y[26 * n + i] = __log10f(a);
        y[27 * n + i] = log1pf(a);
        y[28 * n + i] = log2f(a);
        y[29 * n + i] = __log2f(a);
        raw[30 * n + i] = static_cast<unsigned long long>(static_cast<long long>(lroundf(a)));
        y[31 * n + i] = roundf(a);
        y[32 * n + i] = rsqrtf(a);
        y[33 * n + i] = sinf(a);
        y[34 * n + i] = __sinf(a);
        sincosf(a, &s, &c);
        y[35 * n + i] = s;
        y[36 * n + i] = c;
        __sincosf(a, &s, &c);
        y[37 * n + i] = s;
        y[38 * n + i] = c;
        y[39 * n + i] = sinhf(a);
        y[40 * n + i] = sqrtf(a);
        y[41 * n + i] = tanf(a);
        y[42 * n + i] = __tanf(a);
        y[43 * n + i] = tanhf(a);
        y[44 * n + i] = truncf(a);
    } else if (arity == 2) {
        const float a = x[i];
        const float b = x[1 * n + i];
        y[45 * n + i] = atan2f(a, b);
        y[46 * n + i] = copysignf(a, b);
        y[47 * n + i] = fmodf(a, b);
        y[48 * n + i] = hypotf(a, b);
        y[49 * n + i] = fmaxf(a, b);
        y[50 * n + i] = fminf(a, b);
        y[51 * n + i] = powf(a, b);
        y[52 * n + i] = __powf(a, b);
        y[53 * n + i] = remainderf(a, b);
    } else if (arity == 3) {
        y[54 * n + i] = fmaf(x[i], x[1 * n + i], x[2 * n + i]);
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
        if (promise.max_ulp < 0) {
            return Verdict::kNoPromise;
        }
        return distance <= static_cast<unsigned>(promise.max_ulp) ? Verdict::kWithin
                                                                  : Verdict::kOver;
    }
    if (promise.max_ulp < 0) {
        return Verdict::kNoPromise;
    }
    return distance <= static_cast<unsigned>(promise.max_ulp) ? Verdict::kWithin : Verdict::kOver;
}

struct BucketTally {
    long long points = 0;
    unsigned max_ulp = 0;
    long long mismatches = 0;
};

struct Tally {
    long long points = 0;
    long long bit_points = 0;
    long long bit_mismatches = 0;
    long long over = 0;
    long long undocumented = 0;
    long long mismatches = 0;
    unsigned max_ulp = 0;
    std::uint32_t worst_inputs[kMaxArity] = {};
    std::uint64_t worst_got = 0;
    std::uint64_t worst_reference = 0;
    BucketTally buckets[ulpgrad_measure::kBucketCount] = {};
};

std::uint32_t magnitude_of(const Row& row, const float* arguments) {
    std::uint32_t magnitude = 0;
    for (int a = 0; a < row.arity; ++a) {
        const std::uint32_t absolute = float_to_bit_pattern(arguments[a]) & 0x7FFFFFFFu;
        magnitude = absolute > magnitude ? absolute : magnitude;
    }
    return magnitude;
}

void tally_binary(const Row& row, const File& file, int point, const float* arguments,
                  std::uint32_t got_bits, Tally* tally) {
    const std::uint32_t reference_bits = file.output_bits(static_cast<std::size_t>(point), row.output);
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
    BucketTally& bucket = tally->buckets[ulpgrad_measure::bucket_of(magnitude_of(row, arguments))];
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

void tally_typed(const Row& row, const File& file, int point, const float* arguments,
                 std::uint64_t got, Tally* tally) {
    const std::uint64_t expected = file.output_raw(static_cast<std::size_t>(point), row.output);
    ++tally->points;
    BucketTally& bucket = tally->buckets[ulpgrad_measure::bucket_of(magnitude_of(row, arguments))];
    ++bucket.points;
    if (got == expected) {
        return;
    }
    ++tally->mismatches;
    ++tally->over;
    ++bucket.mismatches;
    if (tally->mismatches == 1) {
        tally->worst_got = got;
        tally->worst_reference = expected;
        for (int a = 0; a < row.arity; ++a) {
            tally->worst_inputs[a] = float_to_bit_pattern(arguments[a]);
        }
    }
}

bool write_dump(const std::string& path, const std::vector<std::vector<std::uint64_t>>& columns) {
    std::FILE* stream = std::fopen(path.c_str(), "wb");
    if (stream == nullptr) {
        std::fprintf(stderr, "error: cannot write %s\n", path.c_str());
        return false;
    }
    const std::uint32_t magic = 0x46545A4Cu;  // "FTZL"
    const std::uint32_t version = 2;
    const std::uint32_t count = static_cast<std::uint32_t>(columns.size());
    const std::uint32_t reserved = 0;
    bool ok = std::fwrite(&magic, sizeof magic, 1, stream) == 1 &&
              std::fwrite(&version, sizeof version, 1, stream) == 1 &&
              std::fwrite(&count, sizeof count, 1, stream) == 1 &&
              std::fwrite(&reserved, sizeof reserved, 1, stream) == 1;
    for (int r = 0; r < kRowCount; ++r) {
        const std::uint32_t kind = kRows[r].kind == Kind::kBool      ? 1u
                                   : kRows[r].kind == Kind::kInt64   ? 2u
                                                                     : 0u;
        const std::uint32_t points = static_cast<std::uint32_t>(columns[static_cast<std::size_t>(r)].size());
        ok = ok && std::fwrite(&points, sizeof points, 1, stream) == 1 &&
             std::fwrite(&kind, sizeof kind, 1, stream) == 1 &&
             std::fwrite(columns[static_cast<std::size_t>(r)].data(), sizeof(std::uint64_t),
                         columns[static_cast<std::size_t>(r)].size(), stream) ==
                 columns[static_cast<std::size_t>(r)].size();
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
        if ((r >= kUnaryFirst && r <= kUnaryLast && kRows[r].arity != 1) ||
            (r >= kBinaryFirst && r <= kBinaryLast && kRows[r].arity != 2) ||
            (r >= kTernaryFirst && r <= kTernaryLast && kRows[r].arity != 3)) {
            std::fprintf(stderr, "error: row %d (%s) sits in the wrong arity block\n", r,
                         kRows[r].implementation);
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
#if defined(_MSC_VER)
    std::printf("compiler: nvcc %d.%d.%d, host MSVC %d\n", __CUDACC_VER_MAJOR__,
                __CUDACC_VER_MINOR__, __CUDACC_VER_BUILD__, _MSC_VER);
#else
    std::printf("compiler: nvcc %d.%d.%d, host GCC %d.%d.%d\n", __CUDACC_VER_MAJOR__,
                __CUDACC_VER_MINOR__, __CUDACC_VER_BUILD__, __GNUC__, __GNUC_MINOR__,
                __GNUC_PATCHLEVEL__);
#endif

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
        if (file.arity != kRows[r].arity || file.outputs != kRows[r].outputs) {
            std::fprintf(stderr,
                         "error: %s declares arity %d and %d outputs, the row says %d and %d\n",
                         path.c_str(), file.arity, file.outputs, kRows[r].arity, kRows[r].outputs);
            return 1;
        }
        file_of_row[r] = static_cast<int>(files.size());
        golden_points += static_cast<long long>(file.rows());
        files.push_back(file);
    }
    for (int r = 0; r < kRowCount; ++r) {
        const File& file = files[static_cast<std::size_t>(file_of_row[r])];
        const ulpgrad_reference::OutputType declared = file.output_type(kRows[r].output);
        const bool agrees =
            (kRows[r].kind == Kind::kBinary32 && declared == ulpgrad_reference::OutputType::kBinary32) ||
            (kRows[r].kind == Kind::kBool && declared == ulpgrad_reference::OutputType::kBool) ||
            (kRows[r].kind == Kind::kInt64 && declared == ulpgrad_reference::OutputType::kInt64);
        if (!agrees) {
            std::fprintf(stderr, "error: %s output %d type disagrees with the row table\n",
                         kRows[r].function, kRows[r].output);
            return 1;
        }
    }
    std::printf("reference: %s, %d golden files, %lld points\n", reference_directory.c_str(),
                static_cast<int>(files.size()), golden_points);
    std::printf("rows: %d measurements, one per implementation and output\n", kRowCount);

    std::vector<Tally> tallies(kRowCount);
    std::vector<std::vector<std::uint64_t>> dumped(kRowCount);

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
        unsigned long long* device_raw = nullptr;
        const std::size_t input_bytes = inputs.size() * sizeof(float);
        const std::size_t output_count = static_cast<std::size_t>(kRowCount) * n;
        if (cudaMalloc(&device_x, input_bytes) != cudaSuccess ||
            cudaMalloc(&device_y, output_count * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&device_raw, output_count * sizeof(unsigned long long)) != cudaSuccess) {
            std::fprintf(stderr, "error: cudaMalloc failed\n");
            return 1;
        }
        if (cudaMemcpy(device_x, inputs.data(), input_bytes, cudaMemcpyHostToDevice) !=
            cudaSuccess) {
            std::fprintf(stderr, "error: cudaMemcpy to device failed\n");
            return 1;
        }
        apply<<<(n + 255) / 256, 256>>>(device_x, device_y, device_raw, n, arity);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "error: kernel failed: %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        std::vector<float> results(output_count);
        std::vector<unsigned long long> raw_results(output_count);
        if (cudaMemcpy(results.data(), device_y, output_count * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(raw_results.data(), device_raw, output_count * sizeof(unsigned long long),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "error: cudaMemcpy to host failed\n");
            return 1;
        }
        cudaFree(device_x);
        cudaFree(device_y);
        cudaFree(device_raw);

        for (int r = 0; r < kRowCount; ++r) {
            if (file_of_row[r] != static_cast<int>(f)) {
                continue;
            }
            const Row& row = kRows[r];
            std::vector<std::uint64_t>& column = dumped[static_cast<std::size_t>(r)];
            column.resize(static_cast<std::size_t>(n));
            for (int point = 0; point < n; ++point) {
                float arguments[kMaxArity] = {};
                for (int a = 0; a < arity; ++a) {
                    arguments[a] = inputs[static_cast<std::size_t>(a) * n + point];
                }
                const std::size_t index = static_cast<std::size_t>(r) * n + point;
                if (row.kind == Kind::kBinary32) {
                    const std::uint32_t got_bits = float_to_bit_pattern(results[index]);
                    column[static_cast<std::size_t>(point)] = got_bits;
                    tally_binary(row, file, point, arguments, got_bits,
                                 &tallies[static_cast<std::size_t>(r)]);
                } else {
                    const std::uint64_t got = raw_results[index];
                    column[static_cast<std::size_t>(point)] = got;
                    tally_typed(row, file, point, arguments, got,
                                &tallies[static_cast<std::size_t>(r)]);
                }
            }
        }
    }

    for (int r = 0; r < kRowCount; ++r) {
        const Row& row = kRows[r];
        const Tally& tally = tallies[static_cast<std::size_t>(r)];
        if (row.kind == Kind::kBinary32) {
            std::printf(
                "RESULT function=%s implementation=%s output=%d outputs=%d output_type=binary32"
                " arity=%d points=%lld max_ulp=%u over=%lld undocumented=%lld bit=%lld"
                " bit_mismatch=%lld worst_got=0x%08llX worst_reference=0x%08llX worst_inputs=",
                row.function, row.implementation, row.output, row.outputs, row.arity, tally.points,
                tally.max_ulp, tally.over, tally.undocumented, tally.bit_points,
                tally.bit_mismatches,
                static_cast<unsigned long long>(tally.worst_got & 0xFFFFFFFFu),
                static_cast<unsigned long long>(tally.worst_reference & 0xFFFFFFFFu));
        } else {
            std::printf(
                "RESULT function=%s implementation=%s output=%d outputs=%d output_type=%s"
                " arity=%d points=%lld mismatches=%lld over=%lld undocumented=%lld bit=%lld"
                " bit_mismatch=%lld worst_got=0x%016llX worst_reference=0x%016llX worst_inputs=",
                row.function, row.implementation, row.output, row.outputs, kind_name(row.kind),
                row.arity, tally.points, tally.mismatches, tally.over, tally.undocumented,
                tally.bit_points, tally.bit_mismatches,
                static_cast<unsigned long long>(tally.worst_got),
                static_cast<unsigned long long>(tally.worst_reference));
        }
        for (int a = 0; a < row.arity; ++a) {
            std::printf("%s0x%08X", a == 0 ? "" : ",", tally.worst_inputs[a]);
        }
        std::printf("\n");
        for (int b = 0; b < ulpgrad_measure::kBucketCount; ++b) {
            const BucketTally& bucket = tally.buckets[b];
            if (row.kind == Kind::kBinary32) {
                std::printf("BUCKET function=%s implementation=%s output=%d range=%s max_ulp=%u points=%lld\n",
                            row.function, row.implementation, row.output,
                            ulpgrad_measure::kBucketRange[b], bucket.max_ulp, bucket.points);
            } else {
                std::printf("BUCKET function=%s implementation=%s output=%d range=%s mismatches=%lld points=%lld\n",
                            row.function, row.implementation, row.output,
                            ulpgrad_measure::kBucketRange[b], bucket.mismatches, bucket.points);
            }
        }
    }
    for (int r = 0; r < kRowCount; ++r) {
        const Row& row = kRows[r];
        std::printf("DOC function=%s implementation=%s output=%d bound=%d text=%s\n", row.function,
                    row.implementation, row.output, row.promise.max_ulp, row.documented);
    }

    if (!dump_path.empty() && !write_dump(dump_path, dumped)) {
        return 1;
    }
    return 0;
}
