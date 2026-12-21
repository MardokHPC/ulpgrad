// The measurement of the fp64 line: one schema-4 golden file in, the ULP
// statistics of every output out, with the distance taken on 64-bit keys.
//
// Split from tools/measure_bounds_fp64.cpp for the same reason
// tools/measurement.h is split from tools/measure_bounds.cpp: the harness that
// ships is the one the suite exercises.
//
// What is *not* copied from the float32 core is the width of a distance: there it
// is `unsigned`, here `std::uint64_t`, because a wrong branch of a double function
// can land 2^60 patterns away and a narrower type would report a small number for
// a large error. The bucket layout is the float32 one, read from
// tools/measurement.h so the two tables are comparable row by row and there is
// one owner of the label list. Outputs declared `bool` or `int64` are compared raw
// on every point, as in the float32 measurement.

#pragma once

#include "measurement.h"  // the bucket layout, shared with the float32 measurement
#include "reference_csv.h"

#include "ulpgrad/fp64/detail/fp64_bits.h"

#include <cstdint>

namespace ulpgrad_measure64 {

using ulpgrad::fp64::detail::bit_pattern_to_double;
using ulpgrad::fp64::detail::double_to_bit_pattern;
using ulpgrad::fp64::detail::is_nan_bits;
using ulpgrad::fp64::detail::ulp_distance64;

constexpr int kBucketCount = ulpgrad_measure::kBucketCount;
constexpr const char* const* kBucketRange = ulpgrad_measure::kBucketRange;
constexpr int kMaxArity = ulpgrad_reference::kMaxArity;
constexpr int kMaxOutputs = ulpgrad_reference::kMaxOutputs;

// The bucket of a magnitude, from its bit pattern (sign bit already cleared).
inline int bucket_of(std::uint64_t magnitude) {
    const std::uint64_t field = magnitude >> 52;
    if (field == 0x7FFull) {
        return kBucketCount - 1;  // infinity: the last bucket is open-ended
    }
    const int exponent = static_cast<int>(field) - 1023;
    if (exponent < 0) {
        return 0;  // subnormal magnitudes and [2^-1022, 1) share the first bucket
    }
    const int index = exponent + 1;
    return index < kBucketCount ? index : kBucketCount - 1;
}

struct Bucket {
    std::uint64_t max_ulp = 0;
    long long points = 0;
    long long exact = 0;
    long long mismatches = 0;
    std::uint64_t worst_inputs[kMaxArity] = {};
};

// The statistics of one output of one function.
struct OutputResult {
    long long measured = 0;       // binary64 points that carry a ULP distance
    long long nan_results = 0;    // a NaN result for an argument that is not a NaN
    long long nan_mismatches = 0; // either end was a NaN and the bits differ
    long long mismatches = 0;     // exact outputs: raw mismatches over the sample
    std::uint64_t max_ulp = 0;
    long long exact = 0;
    std::uint64_t worst_inputs[kMaxArity] = {};
    Bucket buckets[kBucketCount];
};

// The statistics of one function: the sample, and one entry per output.
struct Result {
    int arity = 0;
    int outputs = 0;
    long long points = 0;
    long long nan_arguments = 0;
    OutputResult output[kMaxOutputs];
};

// `evaluate` takes `arity` doubles and writes `outputs` results; `evaluate_exact`
// is the raw-result evaluator for `bool`/`int64` outputs and may be null when the
// file has none. Called once per record; a function whose arity or output count
// disagrees with the file must be rejected by the caller before it gets here.
// Returns false when a required evaluator is missing.
inline bool measure(const ulpgrad_reference::File64& file,
                    void (*evaluate)(const double*, double*),
                    void (*evaluate_exact)(const double*, std::uint64_t*), Result* out) {
    *out = Result();
    out->arity = file.arity;
    out->outputs = file.outputs;
    out->points = static_cast<long long>(file.rows());

    bool need_binary64 = false;
    bool need_exact = false;
    for (int o = 0; o < file.outputs; ++o) {
        if (file.output_type(o) == ulpgrad_reference::OutputType::kBinary64) {
            need_binary64 = true;
        } else {
            need_exact = true;
        }
    }
    if ((need_binary64 && evaluate == nullptr) || (need_exact && evaluate_exact == nullptr)) {
        return false;
    }

    for (std::size_t row = 0; row < file.rows(); ++row) {
        double arguments[kMaxArity] = {};
        double results[kMaxOutputs] = {};
        std::uint64_t exact_results[kMaxOutputs] = {};
        bool argument_is_nan = false;
        std::uint64_t magnitude = 0;
        for (int a = 0; a < file.arity; ++a) {
            const std::uint64_t bits = file.input(row, a);
            arguments[a] = bit_pattern_to_double(bits);
            argument_is_nan = argument_is_nan || is_nan_bits(bits);
            const std::uint64_t absolute = bits & 0x7FFFFFFFFFFFFFFFull;
            magnitude = absolute > magnitude ? absolute : magnitude;
        }
        if (argument_is_nan) {
            ++out->nan_arguments;
        }
        if (need_binary64) {
            evaluate(arguments, results);
        }
        if (need_exact) {
            evaluate_exact(arguments, exact_results);
        }
        const int bucket = bucket_of(magnitude);

        for (int o = 0; o < file.outputs; ++o) {
            OutputResult& stats = out->output[o];
            if (file.output_type(o) != ulpgrad_reference::OutputType::kBinary64) {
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
            const std::uint64_t expected_bits = file.output(row, o);
            const std::uint64_t got_bits = double_to_bit_pattern(results[o]);
            if (argument_is_nan || is_nan_bits(expected_bits) || is_nan_bits(got_bits)) {
                if (!argument_is_nan) {
                    ++stats.nan_results;
                }
                if (got_bits != expected_bits) {
                    ++stats.nan_mismatches;
                }
                continue;
            }

            const std::uint64_t distance =
                ulp_distance64(bit_pattern_to_double(got_bits), bit_pattern_to_double(expected_bits));
            ++stats.measured;
            if (distance == 0ull) {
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
            if (distance == 0ull) {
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

inline bool measure(const ulpgrad_reference::File64& file,
                    void (*evaluate)(const double*, double*), Result* out) {
    return measure(file, evaluate, nullptr, out);
}

}  // namespace ulpgrad_measure64
