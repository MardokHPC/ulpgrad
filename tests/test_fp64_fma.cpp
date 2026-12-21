#include <ulpgrad/fp64/detail/fp64_bits.h>
#include <ulpgrad/fp64/fma.h>
#include <ulpgrad/fp64/tables64.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "measurement64.h"

namespace {

using ulpgrad::fp64::detail::bit_pattern_to_double;
using ulpgrad::fp64::detail::double_to_bit_pattern;
using ulpgrad::fp64::detail::ulp_distance64;
using ulpgrad_measure64::bucket_of;
using ulpgrad_measure64::is_nan_bits;

constexpr int kBucketCount = ulpgrad::fp64::fma_error_bounds_count;

struct Record {
    std::uint64_t inputs[ulpgrad_reference::kMaxArity];
    std::uint64_t expected;
};

struct Stats {
    std::uint64_t max_ulp = 0;
    std::uint64_t worst_inputs[ulpgrad_reference::kMaxArity] = {};
    long long measured = 0;
    long long exact = 0;
    long long nan_inputs = 0;
    long long nan_results = 0;
    long long nan_mismatches = 0;
    std::uint64_t bucket_max[kBucketCount] = {};
    long long bucket_points[kBucketCount] = {};
};

std::vector<Record> read_golden(const std::string& path, std::string* error) {
    ulpgrad_reference::File64 file;
    std::vector<Record> points;
    if (!ulpgrad_reference::read64(path, &file, error)) {
        return points;
    }
    if (file.arity != 3 || file.outputs != 1) {
        *error = path + " declares arity " + std::to_string(file.arity) + " and " +
                 std::to_string(file.outputs) + " outputs, fma is 3 and 1";
        return points;
    }
    if (file.output_type(0) != ulpgrad_reference::OutputType::kBinary64) {
        *error = path + " does not declare a binary64 result";
        return points;
    }
    points.reserve(file.rows());
    for (std::size_t row = 0; row < file.rows(); ++row) {
        Record record{};
        record.inputs[0] = file.input(row, 0);
        record.inputs[1] = file.input(row, 1);
        record.inputs[2] = file.input(row, 2);
        record.expected = file.output(row, 0);
        points.push_back(record);
    }
    return points;
}

Stats measure(const std::vector<Record>& points) {
    Stats stats;
    for (const Record& point : points) {
        const double x = bit_pattern_to_double(point.inputs[0]);
        const double y = bit_pattern_to_double(point.inputs[1]);
        const double z = bit_pattern_to_double(point.inputs[2]);
        const bool argument_is_nan = is_nan_bits(point.inputs[0]) ||
                                     is_nan_bits(point.inputs[1]) ||
                                     is_nan_bits(point.inputs[2]);
        const double result = ulpgrad::fp64::fma(x, y, z);
        if (argument_is_nan || is_nan_bits(point.expected)) {
            if (argument_is_nan) {
                ++stats.nan_inputs;
            } else {
                ++stats.nan_results;
            }
            if (double_to_bit_pattern(result) != point.expected) {
                ++stats.nan_mismatches;
            }
            continue;
        }
        const std::uint64_t distance =
            ulp_distance64(result, bit_pattern_to_double(point.expected));
        ++stats.measured;
        if (distance == 0ull) {
            ++stats.exact;
        }
        if (distance > stats.max_ulp) {
            stats.max_ulp = distance;
            stats.worst_inputs[0] = point.inputs[0];
            stats.worst_inputs[1] = point.inputs[1];
            stats.worst_inputs[2] = point.inputs[2];
        }
        const std::uint64_t x_magnitude = point.inputs[0] & 0x7FFFFFFFFFFFFFFFull;
        const std::uint64_t y_magnitude = point.inputs[1] & 0x7FFFFFFFFFFFFFFFull;
        const std::uint64_t z_magnitude = point.inputs[2] & 0x7FFFFFFFFFFFFFFFull;
        std::uint64_t magnitude = x_magnitude > y_magnitude ? x_magnitude : y_magnitude;
        magnitude = magnitude > z_magnitude ? magnitude : z_magnitude;
        const int bucket = bucket_of(magnitude);
        ++stats.bucket_points[bucket];
        if (distance > stats.bucket_max[bucket]) {
            stats.bucket_max[bucket] = distance;
        }
    }
    return stats;
}

constexpr std::uint64_t kPosZero = 0x0000000000000000ull;
constexpr std::uint64_t kNegZero = 0x8000000000000000ull;
constexpr std::uint64_t kPosOne = 0x3FF0000000000000ull;
constexpr std::uint64_t kNegOne = 0xBFF0000000000000ull;
constexpr std::uint64_t kPosInf = 0x7FF0000000000000ull;
constexpr std::uint64_t kNegInf = 0xFFF0000000000000ull;
constexpr std::uint64_t kQuietNan = 0x7FF8000000000000ull;
constexpr std::uint64_t kMinSubnormal = 0x0000000000000001ull;
constexpr std::uint64_t kMinNormal = 0x0010000000000000ull;
constexpr std::uint64_t kMaxFinite = 0x7FEFFFFFFFFFFFFFull;

double from_bits(std::uint64_t bits) { return bit_pattern_to_double(bits); }

std::uint64_t bits_of(double value) { return double_to_bit_pattern(value); }

void expect_bits(double actual, std::uint64_t expected) {
    EXPECT_EQ(bits_of(actual), expected)
        << "got 0x" << std::hex << bits_of(actual) << ", expected 0x" << expected << std::dec;
}

std::uint64_t next_random(std::uint64_t* state) {
    *state = *state * 6364136223846793005ull + 1442695040888963407ull;
    return *state;
}

TEST(Fp64Fma, GoldenReferenceExactAndBuckets) {
    std::string error;
    const std::vector<Record> points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference64/fma.csv", &error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_FALSE(points.empty());

    const Stats stats = measure(points);
    SCOPED_TRACE("fp64 fma, golden points " + std::to_string(points.size()));
    EXPECT_EQ(points.size(), 12468u);
    EXPECT_EQ(stats.nan_inputs, 737);
    EXPECT_EQ(stats.nan_results, 112);
    EXPECT_EQ(stats.nan_mismatches, 0);
    EXPECT_EQ(stats.measured + stats.nan_inputs + stats.nan_results,
              static_cast<long long>(points.size()));
    EXPECT_EQ(stats.exact, stats.measured) << "fma is correctly rounded";
    EXPECT_LE(stats.max_ulp, static_cast<std::uint64_t>(ulpgrad::fp64::fma_max_ulp))
        << "worst input 0x" << std::hex << stats.worst_inputs[0] << " 0x"
        << stats.worst_inputs[1] << " 0x" << stats.worst_inputs[2];
    EXPECT_GT(stats.measured, 10000);
    for (int bucket = 0; bucket < kBucketCount; ++bucket) {
        EXPECT_EQ(stats.bucket_points[bucket], ulpgrad::fp64::fma_error_bounds[bucket].points)
            << "bucket " << ulpgrad::fp64::fma_error_bounds[bucket].range;
        EXPECT_GT(ulpgrad::fp64::fma_error_bounds[bucket].points, 0);
        EXPECT_EQ(stats.bucket_max[bucket], 0ull)
            << "bucket " << ulpgrad::fp64::fma_error_bounds[bucket].range;
        EXPECT_LE(stats.bucket_max[bucket],
                  static_cast<std::uint64_t>(ulpgrad::fp64::fma_error_bounds[bucket].max_ulp));
    }
}

TEST(Fp64Fma, AgreesWithStdFmaOnRandomFiniteTriples) {
    std::uint64_t state = 0x51F15EEDCAFEF00Dull;
    for (int i = 0; i < 20000; ++i) {
        const std::uint64_t xb = next_random(&state);
        const std::uint64_t yb = next_random(&state);
        const std::uint64_t zb = next_random(&state);
        if ((xb & 0x7FF0000000000000ull) == 0x7FF0000000000000ull ||
            (yb & 0x7FF0000000000000ull) == 0x7FF0000000000000ull ||
            (zb & 0x7FF0000000000000ull) == 0x7FF0000000000000ull) {
            continue;
        }
        const double x = from_bits(xb);
        const double y = from_bits(yb);
        const double z = from_bits(zb);
        const double expected = std::fma(x, y, z);
        EXPECT_EQ(bits_of(ulpgrad::fp64::fma(x, y, z)), bits_of(expected))
            << "x=0x" << std::hex << xb << " y=0x" << yb << " z=0x" << zb << std::dec;
    }
}

TEST(Fp64Fma, SpecialTableInvalidProductsPayloadsAndInfinities) {
    expect_bits(ulpgrad::fp64::fma(from_bits(kPosZero), from_bits(kPosInf),
                                   from_bits(kQuietNan)),
                kQuietNan);
    expect_bits(ulpgrad::fp64::fma(from_bits(kNegInf), from_bits(kNegZero),
                                   from_bits(0xFFF123456789ABCDull)),
                kQuietNan);
    expect_bits(ulpgrad::fp64::fma(from_bits(kPosOne), from_bits(kNegInf), from_bits(kPosInf)),
                kQuietNan);
    expect_bits(ulpgrad::fp64::fma(from_bits(kPosInf), from_bits(kPosOne), from_bits(kNegInf)),
                kQuietNan);
    expect_bits(ulpgrad::fp64::fma(from_bits(kPosInf), from_bits(kPosOne), from_bits(kPosOne)),
                kPosInf);
    expect_bits(ulpgrad::fp64::fma(from_bits(kNegOne), from_bits(kNegInf), from_bits(kPosInf)),
                kPosInf);
    expect_bits(ulpgrad::fp64::fma(from_bits(kNegOne), from_bits(kPosInf), from_bits(kNegInf)),
                kNegInf);
    expect_bits(ulpgrad::fp64::fma(from_bits(kPosOne), from_bits(kPosOne), from_bits(kNegInf)),
                kNegInf);
    expect_bits(ulpgrad::fp64::fma(from_bits(kPosZero), from_bits(kPosZero), from_bits(kNegInf)),
                kNegInf);
    expect_bits(ulpgrad::fp64::fma(from_bits(0x7FF8000000000001ull), from_bits(kMinSubnormal),
                                   from_bits(kPosInf)),
                0x7FF8000000000001ull);
    expect_bits(ulpgrad::fp64::fma(from_bits(kPosOne), from_bits(0x7FF0000000000001ull),
                                   from_bits(kPosOne)),
                0x7FF0000000000001ull);
    expect_bits(ulpgrad::fp64::fma(from_bits(kPosOne), from_bits(kPosOne),
                                   from_bits(0xFFF123456789ABCDull)),
                0xFFF123456789ABCDull);
    expect_bits(ulpgrad::fp64::fma(from_bits(0x7FF8000000000001ull),
                                   from_bits(0x7FF0000000000001ull),
                                   from_bits(0xFFF123456789ABCDull)),
                0x7FF8000000000001ull);
}

TEST(Fp64Fma, SignedZerosAndExactCancellation) {
    expect_bits(ulpgrad::fp64::fma(from_bits(kPosZero), from_bits(kPosOne),
                                   from_bits(kPosZero)),
                kPosZero);
    expect_bits(ulpgrad::fp64::fma(from_bits(kNegZero), from_bits(kPosOne),
                                   from_bits(kNegZero)),
                kNegZero);
    expect_bits(ulpgrad::fp64::fma(from_bits(kNegZero), from_bits(kPosOne),
                                   from_bits(kPosZero)),
                kPosZero);
    expect_bits(ulpgrad::fp64::fma(from_bits(kPosZero), from_bits(kNegOne),
                                   from_bits(kNegZero)),
                kNegZero);
    expect_bits(ulpgrad::fp64::fma(from_bits(kPosOne), from_bits(kPosOne), from_bits(kNegOne)),
                kPosZero);
    expect_bits(ulpgrad::fp64::fma(from_bits(kNegOne), from_bits(kPosOne), from_bits(kPosOne)),
                kPosZero);
    expect_bits(ulpgrad::fp64::fma(from_bits(kNegZero), from_bits(kPosOne), from_bits(kPosOne)),
                kPosOne);
    expect_bits(ulpgrad::fp64::fma(from_bits(kPosZero), from_bits(kNegOne), from_bits(kMaxFinite)),
                kMaxFinite);
}

TEST(Fp64Fma, TiesSubnormalResultsAndExactFallbacks) {
    expect_bits(ulpgrad::fp64::fma(1.0, 1.0, from_bits(0x3CA0000000000000ull)), kPosOne);
    expect_bits(ulpgrad::fp64::fma(1.0, 1.0, 0x1.8p-52), 0x3FF0000000000002ull);
    expect_bits(ulpgrad::fp64::fma(1.0, 1.0, from_bits(0x3C90000000000000ull)), kPosOne);
    expect_bits(ulpgrad::fp64::fma(from_bits(kMinNormal), from_bits(0x3FF0000000000001ull),
                                   from_bits(kMinNormal | kNegZero)),
                kMinSubnormal);
    expect_bits(ulpgrad::fp64::fma(from_bits(kMaxFinite), 2.0,
                                   from_bits(kMaxFinite | kNegZero)),
                kMaxFinite);
    expect_bits(ulpgrad::fp64::fma(from_bits(kMaxFinite), 2.0, 0.0), kPosInf);
    expect_bits(ulpgrad::fp64::fma(from_bits(kMaxFinite | kNegZero), 2.0, 0.0), kNegInf);
    expect_bits(ulpgrad::fp64::fma(from_bits(kMinSubnormal), 0.5, 0.0), kPosZero);
    expect_bits(ulpgrad::fp64::fma(from_bits(kMinSubnormal), 0.5, from_bits(kMinSubnormal)),
                0x0000000000000002ull);
    expect_bits(ulpgrad::fp64::fma(from_bits(kMinSubnormal), from_bits(kMinSubnormal), 0.0),
                kPosZero);
    expect_bits(ulpgrad::fp64::fma(from_bits(kMinSubnormal),
                                   from_bits(kMinSubnormal | kNegZero), 0.0),
                kNegZero);
    expect_bits(ulpgrad::fp64::fma(3.0, 4.0, -12.0), kPosZero);
}

}  // namespace
