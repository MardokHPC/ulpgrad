#include <ulpgrad/fp64/detail/fp64_bits.h>
#include <ulpgrad/fp64/remainder.h>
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

constexpr int kBucketCount = ulpgrad::fp64::fmod_error_bounds_count;
static_assert(ulpgrad::fp64::remainder_error_bounds_count == kBucketCount,
              "fmod and remainder must be bucketed the same way");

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

std::vector<Record> read_golden(const std::string& path, const char* name, std::string* error) {
    ulpgrad_reference::File64 file;
    std::vector<Record> points;
    if (!ulpgrad_reference::read64(path, &file, error)) {
        return points;
    }
    if (file.arity != 2 || file.outputs != 1) {
        *error = path + " declares arity " + std::to_string(file.arity) + " and " +
                 std::to_string(file.outputs) + " outputs, " + name + " is 2 and 1";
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
        record.expected = file.output(row, 0);
        points.push_back(record);
    }
    return points;
}

Stats measure(const std::vector<Record>& points, double (*apply)(double, double)) {
    Stats stats;
    for (const Record& point : points) {
        const double x = bit_pattern_to_double(point.inputs[0]);
        const double y = bit_pattern_to_double(point.inputs[1]);
        const bool argument_is_nan = is_nan_bits(point.inputs[0]) || is_nan_bits(point.inputs[1]);
        const double result = apply(x, y);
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
        }
        const std::uint64_t x_magnitude = point.inputs[0] & 0x7FFFFFFFFFFFFFFFull;
        const std::uint64_t y_magnitude = point.inputs[1] & 0x7FFFFFFFFFFFFFFFull;
        const std::uint64_t magnitude =
            x_magnitude > y_magnitude ? x_magnitude : y_magnitude;
        const int bucket = bucket_of(magnitude);
        ++stats.bucket_points[bucket];
        if (distance > stats.bucket_max[bucket]) {
            stats.bucket_max[bucket] = distance;
        }
    }
    return stats;
}

void check_golden(const char* name, double (*apply)(double, double),
                  const ulpgrad::fp64::ErrorBound* bounds, int declared_max_ulp,
                  long long expected_nan_inputs, long long expected_nan_results) {
    std::string error;
    const std::vector<Record> points =
        read_golden(std::string(ULPGRAD_TEST_DATA_DIR) + "/reference64/" + name + ".csv", name,
                    &error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_FALSE(points.empty());

    const Stats stats = measure(points, apply);
    SCOPED_TRACE(std::string(name) + ", golden points " + std::to_string(points.size()));
    EXPECT_EQ(points.size(), 15444u);
    EXPECT_EQ(stats.nan_inputs, expected_nan_inputs)
        << "the NaN arguments of the sample moved: a payload row is a contract";
    EXPECT_EQ(stats.nan_results, expected_nan_results);
    EXPECT_EQ(stats.nan_mismatches, 0) << "a NaN must come back with its own payload";
    EXPECT_EQ(stats.measured + stats.nan_inputs + stats.nan_results,
              static_cast<long long>(points.size()));
    EXPECT_EQ(stats.exact, stats.measured) << "fmod and remainder are exact";
    EXPECT_LE(stats.max_ulp, static_cast<std::uint64_t>(declared_max_ulp))
        << "worst input 0x" << std::hex << stats.worst_inputs[0] << " 0x"
        << stats.worst_inputs[1] << std::dec << ", measured " << stats.max_ulp
        << " ULP against a declared " << declared_max_ulp;
    EXPECT_GT(stats.measured, 10000);
    for (int bucket = 0; bucket < kBucketCount; ++bucket) {
        EXPECT_EQ(stats.bucket_points[bucket], bounds[bucket].points)
            << "bucket " << bounds[bucket].range
            << ": the test and tools/measure_bounds_fp64.cpp disagree on which points land here";
        EXPECT_GT(bounds[bucket].points, 0) << "bucket " << bounds[bucket].range
                                            << " measured nothing";
        EXPECT_EQ(stats.bucket_max[bucket], 0ull) << "bucket " << bounds[bucket].range;
        EXPECT_LE(stats.bucket_max[bucket], static_cast<std::uint64_t>(bounds[bucket].max_ulp))
            << "bucket " << bounds[bucket].range << " measured " << stats.bucket_max[bucket]
            << " ULP against a declared " << bounds[bucket].max_ulp;
    }
}

constexpr std::uint64_t kPosZero = 0x0000000000000000ull;
constexpr std::uint64_t kNegZero = 0x8000000000000000ull;
constexpr std::uint64_t kPosInf = 0x7FF0000000000000ull;
constexpr std::uint64_t kNegInf = 0xFFF0000000000000ull;
constexpr std::uint64_t kPosOne = 0x3FF0000000000000ull;
constexpr std::uint64_t kNegOne = 0xBFF0000000000000ull;
constexpr std::uint64_t kTwo = 0x4000000000000000ull;
constexpr std::uint64_t kNegTwo = 0xC000000000000000ull;
constexpr std::uint64_t kThree = 0x4008000000000000ull;
constexpr std::uint64_t kFive = 0x4014000000000000ull;
constexpr std::uint64_t kQuietNan = 0x7FF8000000000000ull;
constexpr std::uint64_t kMinSubnormal = 0x0000000000000001ull;
constexpr std::uint64_t kNegMinSubnormal = 0x8000000000000001ull;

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

TEST(Fp64Fmod, GoldenReferenceExactAndBuckets) {
    check_golden("fmod", &ulpgrad::fp64::fmod, ulpgrad::fp64::fmod_error_bounds,
                 ulpgrad::fp64::fmod_max_ulp, 51, 24);
}

TEST(Fp64Remainder, GoldenReferenceExactAndBuckets) {
    check_golden("remainder", &ulpgrad::fp64::remainder, ulpgrad::fp64::remainder_error_bounds,
                 ulpgrad::fp64::remainder_max_ulp, 51, 24);
}

TEST(Fp64Fmod, AgreesWithStdFmodOnRandomFinitePairs) {
    std::uint64_t state = 0x13579BDFCAFEF00Dull;
    constexpr std::uint64_t kMinField = 123ull << 52;  // exponent -900 keeps the remainder normal
    for (int i = 0; i < 20000; ++i) {
        const std::uint64_t xb = next_random(&state);
        const std::uint64_t yb = next_random(&state);
        const std::uint64_t xe = xb & 0x7FF0000000000000ull;
        const std::uint64_t ye = yb & 0x7FF0000000000000ull;
        if (xe < kMinField || ye < kMinField || xe == 0x7FF0000000000000ull ||
            ye == 0x7FF0000000000000ull) {
            continue;
        }
        const double x = from_bits(xb);
        const double y = from_bits(yb);
        const double expected = std::fmod(x, y);
        EXPECT_EQ(bits_of(ulpgrad::fp64::fmod(x, y)), bits_of(expected))
            << "x=0x" << std::hex << xb << " y=0x" << yb << std::dec;
    }
}

TEST(Fp64Remainder, AgreesWithStdRemainderOnRandomFinitePairs) {
    std::uint64_t state = 0x2468ACE1CAFEF00Dull;
    constexpr std::uint64_t kMinField = 123ull << 52;  // exponent -900 keeps the remainder normal
    for (int i = 0; i < 20000; ++i) {
        const std::uint64_t xb = next_random(&state);
        const std::uint64_t yb = next_random(&state);
        const std::uint64_t xe = xb & 0x7FF0000000000000ull;
        const std::uint64_t ye = yb & 0x7FF0000000000000ull;
        if (xe < kMinField || ye < kMinField || xe == 0x7FF0000000000000ull ||
            ye == 0x7FF0000000000000ull) {
            continue;
        }
        const double x = from_bits(xb);
        const double y = from_bits(yb);
        const double expected = std::remainder(x, y);
        EXPECT_EQ(bits_of(ulpgrad::fp64::remainder(x, y)), bits_of(expected))
            << "x=0x" << std::hex << xb << " y=0x" << yb << std::dec;
    }
}

TEST(Fp64Fmod, SpecialTableZerosInfinitiesAndPayloads) {
    expect_bits(ulpgrad::fp64::fmod(from_bits(kPosZero), 2.0), kPosZero);
    expect_bits(ulpgrad::fp64::fmod(from_bits(kNegZero), 2.0), kNegZero);
    expect_bits(ulpgrad::fp64::fmod(from_bits(kNegZero), -2.0), kNegZero);
    expect_bits(ulpgrad::fp64::fmod(3.0, from_bits(kPosZero)), kQuietNan);
    expect_bits(ulpgrad::fp64::fmod(3.0, from_bits(kNegZero)), kQuietNan);
    expect_bits(ulpgrad::fp64::fmod(from_bits(kPosInf), 2.0), kQuietNan);
    expect_bits(ulpgrad::fp64::fmod(from_bits(kNegInf), 2.0), kQuietNan);
    expect_bits(ulpgrad::fp64::fmod(from_bits(kPosInf), from_bits(kPosInf)), kQuietNan);
    expect_bits(ulpgrad::fp64::fmod(3.0, from_bits(kPosInf)), kThree);
    expect_bits(ulpgrad::fp64::fmod(from_bits(kNegOne), from_bits(kNegInf)), kNegOne);
    expect_bits(ulpgrad::fp64::fmod(from_bits(0x7FF8000000000001ull), 2.0),
                0x7FF8000000000001ull);
    expect_bits(ulpgrad::fp64::fmod(2.0, from_bits(0xFFF123456789ABCDull)),
                0xFFF123456789ABCDull);
    expect_bits(ulpgrad::fp64::fmod(from_bits(0x7FF8000000000001ull), from_bits(kPosZero)),
                0x7FF8000000000001ull);
    expect_bits(ulpgrad::fp64::fmod(from_bits(kPosInf), from_bits(0xFFF123456789ABCDull)),
                0xFFF123456789ABCDull);
}

TEST(Fp64Fmod, SignAndSubnormalResults) {
    expect_bits(ulpgrad::fp64::fmod(6.0, 2.0), kPosZero);
    expect_bits(ulpgrad::fp64::fmod(-6.0, 2.0), kNegZero);
    expect_bits(ulpgrad::fp64::fmod(-6.0, -2.0), kNegZero);
    expect_bits(ulpgrad::fp64::fmod(3.0, -2.0), kPosOne);
    expect_bits(ulpgrad::fp64::fmod(-3.0, 2.0), kNegOne);
    expect_bits(ulpgrad::fp64::fmod(1.0, from_bits(0x0000000000000003ull)), kMinSubnormal);
    expect_bits(ulpgrad::fp64::fmod(from_bits(0x8000000000000003ull), 1.0),
                0x8000000000000003ull);
    expect_bits(ulpgrad::fp64::fmod(from_bits(kMinSubnormal),
                                    from_bits(0x0000000000000003ull)),
                kMinSubnormal);
}

TEST(Fp64Remainder, SpecialTableZerosInfinitiesAndPayloads) {
    expect_bits(ulpgrad::fp64::remainder(from_bits(kPosZero), 2.0), kPosZero);
    expect_bits(ulpgrad::fp64::remainder(from_bits(kNegZero), 2.0), kNegZero);
    expect_bits(ulpgrad::fp64::remainder(3.0, from_bits(kPosZero)), kQuietNan);
    expect_bits(ulpgrad::fp64::remainder(3.0, from_bits(kNegZero)), kQuietNan);
    expect_bits(ulpgrad::fp64::remainder(from_bits(kPosInf), 2.0), kQuietNan);
    expect_bits(ulpgrad::fp64::remainder(from_bits(kNegInf), 2.0), kQuietNan);
    expect_bits(ulpgrad::fp64::remainder(from_bits(kPosInf), from_bits(kPosInf)), kQuietNan);
    expect_bits(ulpgrad::fp64::remainder(3.0, from_bits(kPosInf)), kThree);
    expect_bits(ulpgrad::fp64::remainder(from_bits(kNegOne), from_bits(kNegInf)), kNegOne);
    expect_bits(ulpgrad::fp64::remainder(from_bits(0x7FF8000000000001ull), 2.0),
                0x7FF8000000000001ull);
    expect_bits(ulpgrad::fp64::remainder(2.0, from_bits(0xFFF123456789ABCDull)),
                0xFFF123456789ABCDull);
    expect_bits(ulpgrad::fp64::remainder(from_bits(0x7FF8000000000001ull), from_bits(kPosZero)),
                0x7FF8000000000001ull);
    expect_bits(ulpgrad::fp64::remainder(from_bits(kPosInf),
                                         from_bits(0xFFF123456789ABCDull)),
                0xFFF123456789ABCDull);
}

TEST(Fp64Remainder, TiesToEvenSignsAndSubnormalResults) {
    expect_bits(ulpgrad::fp64::remainder(from_bits(kThree), from_bits(kTwo)), kNegOne);
    expect_bits(ulpgrad::fp64::remainder(from_bits(kFive), from_bits(kTwo)), kPosOne);
    expect_bits(ulpgrad::fp64::remainder(from_bits(kFive), from_bits(kNegTwo)), kPosOne);
    expect_bits(ulpgrad::fp64::remainder(from_bits(kThree), from_bits(kNegTwo)), kNegOne);
    expect_bits(ulpgrad::fp64::remainder(1.0, 2.0), kPosOne);
    expect_bits(ulpgrad::fp64::remainder(-1.0, 2.0), kNegOne);
    expect_bits(ulpgrad::fp64::remainder(-4.0, 2.0), kNegZero);
    expect_bits(ulpgrad::fp64::remainder(4.0, -2.0), kPosZero);
    expect_bits(ulpgrad::fp64::remainder(1.0, from_bits(0x0000000000000003ull)),
                kMinSubnormal);
    expect_bits(ulpgrad::fp64::remainder(-1.0, from_bits(0x0000000000000003ull)),
                kNegMinSubnormal);
}

}  // namespace
