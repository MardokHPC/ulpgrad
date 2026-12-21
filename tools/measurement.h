// The measurement itself: one golden file in, the ULP statistics of every output
// out. Split from tools/measure_bounds.cpp so the harness that ships can be
// tested by the suite that owns it: an arity-2, two-output path that only a new
// function would call is a path nobody has run.
//
// The buckets are powers of two of the argument's magnitude, the same split
// experiments/m0_gpu used, because that is the split that shows whether the error
// grows with the argument -- the property the library claims. A point with two
// arguments is bucketed by the larger of them: it is the one that can carry the
// error, and for one argument it is exactly |x|, so the 13 committed functions
// measure to the same bucket table as before.
//
// A bucket with no points is reported with max_ulp 0 and points 0 rather than
// omitted: a hole in the sample is a number too.
//
// A NaN pattern has no position on the ULP order, so a point whose argument is a
// NaN, or whose reference result is one, is compared bit for bit instead. That
// covers the payload an argument carries and the NaN a domain contract returns
// for a real argument, such as `log(-1)`. Outputs declared `bool` or `int64` are
// compared raw on every point instead: a mismatch count is the exact metric and
// there is no NaN rounding shortcut.

#pragma once

#include "reference_csv.h"

#include "ulpgrad/detail/bits.h"

#include <cstdint>

namespace ulpgrad_measure {

using ulpgrad::detail::bit_pattern_to_float;
using ulpgrad::detail::float_to_bit_pattern;
using ulpgrad::detail::ulp_distance;

constexpr int kBucketCount = 8;
constexpr int kMaxArity = ulpgrad_reference::kMaxArity;
constexpr int kMaxOutputs = ulpgrad_reference::kMaxOutputs;

// The |x| buckets, in the order the JSON and the generated table print them.
// Matches the split in docs/error-tables.md and in include/ulpgrad/tables.h.
constexpr const char* kBucketRange[kBucketCount] = {
    "[0, 1)", "[1, 2)", "[2, 4)", "[4, 8)", "[8, 16)", "[16, 32)", "[32, 64)", "[64, inf)",
};

// The bucket of a magnitude, from its bit pattern (sign bit already cleared).
inline int bucket_of(std::uint32_t magnitude) {
    const std::uint32_t field = magnitude >> 23;
    if (field == 0xFFu) {
        return kBucketCount - 1;  // infinity: the last bucket is open-ended
    }
    const int exponent = static_cast<int>(field) - 127;
    if (exponent < 0) {
        return 0;  // subnormal magnitudes and [2^-126, 1) share the first bucket
    }
    const int index = exponent + 1;
    return index < kBucketCount ? index : kBucketCount - 1;
}

inline bool is_nan_bits(std::uint32_t bits) {
    return (bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u;
}

struct Bucket {
    unsigned max_ulp = 0;
    long long points = 0;
    long long exact = 0;
    long long mismatches = 0;
    std::uint32_t worst_inputs[kMaxArity] = {};
};

// The statistics of one output of one function.
struct OutputResult {
    long long measured = 0;       // binary32 points that carry a ULP distance
    long long nan_results = 0;    // a NaN result for an argument that is not a NaN
    long long nan_mismatches = 0; // either end was a NaN and the bits differ
    long long mismatches = 0;     // exact outputs: raw mismatches over the sample
    unsigned max_ulp = 0;
    long long exact = 0;
    std::uint32_t worst_inputs[kMaxArity] = {};
    Bucket buckets[kBucketCount];
};

// The statistics of one function: the sample, and one entry per output.
struct Result {
    int arity = 0;
    int outputs = 0;
    long long points = 0;       // records in the golden file
    long long nan_arguments = 0;  // points carrying a NaN argument, any position
    OutputResult output[kMaxOutputs];
};

// `evaluate` takes `arity` arguments and writes `outputs` results. Called once per
// record; a function whose arity or output count disagrees with the file must be
// rejected by the caller before it gets here. `evaluate_exact` is the raw-result
// evaluator for `bool`/`int64` outputs and may be null when the file has none.
// Returns false when a required evaluator is missing.
inline bool measure(const ulpgrad_reference::File& file,
                    void (*evaluate)(const float*, float*),
                    void (*evaluate_exact)(const float*, std::uint64_t*), Result* out) {
    *out = Result();
    out->arity = file.arity;
    out->outputs = file.outputs;
    out->points = static_cast<long long>(file.rows());

    bool need_binary32 = false;
    bool need_exact = false;
    for (int o = 0; o < file.outputs; ++o) {
        if (file.output_type(o) == ulpgrad_reference::OutputType::kBinary32) {
            need_binary32 = true;
        } else {
            need_exact = true;
        }
    }
    if ((need_binary32 && evaluate == nullptr) || (need_exact && evaluate_exact == nullptr)) {
        return false;
    }

    for (std::size_t row = 0; row < file.rows(); ++row) {
        float arguments[kMaxArity] = {};
        float results[kMaxOutputs] = {};
        std::uint64_t exact_results[kMaxOutputs] = {};
        bool argument_is_nan = false;
        std::uint32_t magnitude = 0;
        for (int a = 0; a < file.arity; ++a) {
            const std::uint32_t bits = file.input(row, a);
            arguments[a] = bit_pattern_to_float(bits);
            argument_is_nan = argument_is_nan || is_nan_bits(bits);
            const std::uint32_t absolute = bits & 0x7FFFFFFFu;
            magnitude = absolute > magnitude ? absolute : magnitude;
        }
        if (argument_is_nan) {
            ++out->nan_arguments;
        }
        if (need_binary32) {
            evaluate(arguments, results);
        }
        if (need_exact) {
            evaluate_exact(arguments, exact_results);
        }
        const int bucket = bucket_of(magnitude);

        for (int o = 0; o < file.outputs; ++o) {
            OutputResult& stats = out->output[o];
            if (file.output_type(o) != ulpgrad_reference::OutputType::kBinary32) {
                const std::uint64_t expected_raw = file.output_raw(row, o);
                const std::uint64_t got_raw = exact_results[o];
                Bucket& range = stats.buckets[bucket];
                ++range.points;
                if (got_raw != expected_raw) {
                    ++stats.mismatches;
                    ++range.mismatches;
                    for (int a = 0; a < file.arity; ++a) {
                        stats.worst_inputs[a] = file.input(row, a);
                    }
                }
                continue;
            }
            const std::uint32_t expected_bits = file.output(row, o);
            const std::uint32_t got_bits = float_to_bit_pattern(results[o]);
            if (argument_is_nan || is_nan_bits(expected_bits) || is_nan_bits(got_bits)) {
                if (!argument_is_nan) {
                    ++stats.nan_results;
                }
                if (got_bits != expected_bits) {
                    ++stats.nan_mismatches;
                }
                continue;
            }

            const unsigned distance = ulp_distance(bit_pattern_to_float(got_bits),
                                                   bit_pattern_to_float(expected_bits));
            ++stats.measured;
            if (distance == 0u) {
                ++stats.exact;
            }
            if (distance > stats.max_ulp) {
                stats.max_ulp = distance;
                for (int a = 0; a < file.arity; ++a) {
                    stats.worst_inputs[a] = file.input(row, a);
                }
            }

            Bucket& range = stats.buckets[bucket];
            ++range.points;
            if (distance == 0u) {
                ++range.exact;
            }
            if (distance > range.max_ulp) {
                range.max_ulp = distance;
                for (int a = 0; a < file.arity; ++a) {
                    range.worst_inputs[a] = file.input(row, a);
                }
            }
        }
    }
    return true;
}

inline bool measure(const ulpgrad_reference::File& file,
                    void (*evaluate)(const float*, float*), Result* out) {
    return measure(file, evaluate, nullptr, out);
}

}  // namespace ulpgrad_measure
