// FTZ check: the same table under -ftz=false and -ftz=true, in one process, on
// the golden sample and on every float32 subnormal argument.
//
// The two device variants are the same headers compiled twice, in ftz_off.cu and
// ftz_on.cu; nothing but the flag can differ. The consumer this answers for is
// host GCC with `-O3 -march=native -ffp-contract=off` and device nvcc with
// `-ftz=true`, so a bit that differs between the two variants is the FTZ damage,
// and its direction says which side of an operation the flag hit:
//
//   in_sub   the argument x is subnormal (an operand the hardware flushes)
//   out_sub  the correctly rounded result is subnormal (a result it flushes)
//   other    neither end is subnormal: an intermediate was
//
// A point can be both in_sub and out_sub (erf of a tiny argument), so the two
// columns are counts, not a partition. The 33 one-argument arithmetic functions
// run on the union of the golden inputs, exactly as exp_smoke.cu does; the five
// typed outputs (three predicates and lround/llround) run on their own files;
// atan2, hypot, pow, fmod, remainder, copysign, min and max run on their own
// two-argument blocks below, because the union sample carries one argument. The bound is checked only against the file that
// belongs to the function, once per output, because `sincos` is a claim about two
// numbers and one combined row would hide half of it. Then every subnormal argument
// is tried, both signs, because the golden sample holds hundreds, not all 16.7
// million.
//
// Exit code 0 only when the two variants agree on every point and every function
// and output stays inside its declared bound under -ftz=true; 1 otherwise; 77
// with no GPU.
//
// Build and run: run.bat --ftz (Windows) or bash tests/device/run.sh --ftz (Linux/WSL).

#include <ulpgrad/complex.h>
#include <ulpgrad/detail/bits.h>
#include <ulpgrad/erf.h>
#include <ulpgrad/exp.h>
#include <ulpgrad/fma.h>
#include <ulpgrad/gelu.h>
#include <ulpgrad/hyperbolic.h>
#include <ulpgrad/hypot.h>
#include <ulpgrad/inverse_hyperbolic.h>
#include <ulpgrad/inverse_trig.h>
#include <ulpgrad/log.h>
#include <ulpgrad/minmax.h>
#include <ulpgrad/pow.h>
#include <ulpgrad/predicates.h>
#include <ulpgrad/remainder.h>
#include <ulpgrad/roots.h>
#include <ulpgrad/rounding.h>
#include <ulpgrad/rsqrt.h>
#include <ulpgrad/sigmoid.h>
#include <ulpgrad/sign.h>
#include <ulpgrad/silu.h>
#include <ulpgrad/tables.h>
#include <ulpgrad/tanh.h>
#include <ulpgrad/trig.h>

#include "reference_csv.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

void run_ftz_off(const float* x, float* y, int n);
void run_ftz_on(const float* x, float* y, int n);
void run_ftz_off_atan2(const float* y_in, const float* x_in, float* out, int n);
void run_ftz_on_atan2(const float* y_in, const float* x_in, float* out, int n);
void run_ftz_off_hypot(const float* y_in, const float* x_in, float* out, int n);
void run_ftz_on_hypot(const float* y_in, const float* x_in, float* out, int n);
void run_ftz_off_pow(const float* base_in, const float* exponent_in, float* out, int n);
void run_ftz_on_pow(const float* base_in, const float* exponent_in, float* out, int n);
void run_ftz_off_fmod(const float* x_in, const float* y_in, float* out, int n);
void run_ftz_on_fmod(const float* x_in, const float* y_in, float* out, int n);
void run_ftz_off_remainder(const float* x_in, const float* y_in, float* out, int n);
void run_ftz_on_remainder(const float* x_in, const float* y_in, float* out, int n);
void run_ftz_off_fma(const float* x_in, const float* y_in, const float* z_in, float* out, int n);
void run_ftz_on_fma(const float* x_in, const float* y_in, const float* z_in, float* out, int n);
void run_ftz_off_copysign(const float* mag_in, const float* sgn_in, float* out, int n);
void run_ftz_on_copysign(const float* mag_in, const float* sgn_in, float* out, int n);
void run_ftz_off_min(const float* x_in, const float* y_in, float* out, int n);
void run_ftz_on_min(const float* x_in, const float* y_in, float* out, int n);
void run_ftz_off_max(const float* x_in, const float* y_in, float* out, int n);
void run_ftz_on_max(const float* x_in, const float* y_in, float* out, int n);
void run_ftz_off_typed(const float* x, std::uint64_t* out, int n);
void run_ftz_on_typed(const float* x, std::uint64_t* out, int n);
void run_ftz_off_complex_unary(const float* re_in, const float* im_in, float* out, int n);
void run_ftz_on_complex_unary(const float* re_in, const float* im_in, float* out, int n);
void run_ftz_off_complex_analytic(const float* re_in, const float* im_in, float* out, int n);
void run_ftz_on_complex_analytic(const float* re_in, const float* im_in, float* out, int n);
void run_ftz_off_complex_binary(const float* ar_in, const float* ai_in, const float* br_in,
                                const float* bi_in, float* out, std::uint64_t* raw, int n);
void run_ftz_on_complex_binary(const float* ar_in, const float* ai_in, const float* br_in,
                               const float* bi_in, float* out, std::uint64_t* raw, int n);

namespace {

using ulpgrad::detail::bit_pattern_to_float;
using ulpgrad::detail::float_to_bit_pattern;
using ulpgrad::detail::ulp_distance;

constexpr int kFunctionCount = 33;
constexpr int kSlotOutputs = 2;  // the layout of ftz_kernel.h

struct Function {
    const char* name;
    int outputs;
    void (*evaluate)(float x, float* out);
    int bounds[kSlotOutputs];
};

// The order of tests/device/exp_smoke.cu and of ftz_kernel.h. The bound is read
// from the generated table, never copied here.
constexpr Function kFunctions[kFunctionCount] = {
    {"erf", 1, [](float x, float* out) { out[0] = ulpgrad::erf(x); }, {ulpgrad::erf_max_ulp, 0}},
    {"erfc", 1, [](float x, float* out) { out[0] = ulpgrad::erfc(x); }, {ulpgrad::erfc_max_ulp, 0}},
    {"exp", 1, [](float x, float* out) { out[0] = ulpgrad::exp(x); }, {ulpgrad::exp_max_ulp, 0}},
    {"exp2", 1, [](float x, float* out) { out[0] = ulpgrad::exp2(x); }, {ulpgrad::exp2_max_ulp, 0}},
    {"expm1", 1, [](float x, float* out) { out[0] = ulpgrad::expm1(x); },
     {ulpgrad::expm1_max_ulp, 0}},
    {"gelu_tanh", 1, [](float x, float* out) { out[0] = ulpgrad::gelu_tanh(x); },
     {ulpgrad::gelu_tanh_max_ulp, 0}},
    {"log", 1, [](float x, float* out) { out[0] = ulpgrad::log(x); }, {ulpgrad::log_max_ulp, 0}},
    {"log2", 1, [](float x, float* out) { out[0] = ulpgrad::log2(x); }, {ulpgrad::log2_max_ulp, 0}},
    {"log1p", 1, [](float x, float* out) { out[0] = ulpgrad::log1p(x); },
     {ulpgrad::log1p_max_ulp, 0}},
    {"rsqrt", 1, [](float x, float* out) { out[0] = ulpgrad::rsqrt(x); },
     {ulpgrad::rsqrt_max_ulp, 0}},
    {"sigmoid", 1, [](float x, float* out) { out[0] = ulpgrad::sigmoid(x); },
     {ulpgrad::sigmoid_max_ulp, 0}},
    {"silu", 1, [](float x, float* out) { out[0] = ulpgrad::silu(x); }, {ulpgrad::silu_max_ulp, 0}},
    {"tanh", 1, [](float x, float* out) { out[0] = ulpgrad::tanh(x); }, {ulpgrad::tanh_max_ulp, 0}},
    {"cos", 1, [](float x, float* out) { out[0] = ulpgrad::cos(x); }, {ulpgrad::cos_max_ulp, 0}},
    {"sin", 1, [](float x, float* out) { out[0] = ulpgrad::sin(x); }, {ulpgrad::sin_max_ulp, 0}},
    {"sincos", 2, [](float x, float* out) { ulpgrad::sincos(x, &out[0], &out[1]); },
     {ulpgrad::sincos_out0_max_ulp, ulpgrad::sincos_out1_max_ulp}},
    {"acos", 1, [](float x, float* out) { out[0] = ulpgrad::acos(x); },
     {ulpgrad::acos_max_ulp, 0}},
    {"asin", 1, [](float x, float* out) { out[0] = ulpgrad::asin(x); },
     {ulpgrad::asin_max_ulp, 0}},
    {"atan", 1, [](float x, float* out) { out[0] = ulpgrad::atan(x); },
     {ulpgrad::atan_max_ulp, 0}},
    {"log10", 1, [](float x, float* out) { out[0] = ulpgrad::log10(x); },
     {ulpgrad::log10_max_ulp, 0}},
    {"sqrt", 1, [](float x, float* out) { out[0] = ulpgrad::sqrt(x); },
     {ulpgrad::sqrt_max_ulp, 0}},
    {"tan", 1, [](float x, float* out) { out[0] = ulpgrad::tan(x); },
     {ulpgrad::tan_max_ulp, 0}},
    {"acosh", 1, [](float x, float* out) { out[0] = ulpgrad::acosh(x); },
     {ulpgrad::acosh_max_ulp, 0}},
    {"asinh", 1, [](float x, float* out) { out[0] = ulpgrad::asinh(x); },
     {ulpgrad::asinh_max_ulp, 0}},
    {"atanh", 1, [](float x, float* out) { out[0] = ulpgrad::atanh(x); },
     {ulpgrad::atanh_max_ulp, 0}},
    {"cosh", 1, [](float x, float* out) { out[0] = ulpgrad::cosh(x); },
     {ulpgrad::cosh_max_ulp, 0}},
    {"sinh", 1, [](float x, float* out) { out[0] = ulpgrad::sinh(x); },
     {ulpgrad::sinh_max_ulp, 0}},
    {"cbrt", 1, [](float x, float* out) { out[0] = ulpgrad::cbrt(x); },
     {ulpgrad::cbrt_max_ulp, 0}},
    {"abs", 1, [](float x, float* out) { out[0] = ulpgrad::abs(x); },
     {ulpgrad::abs_max_ulp, 0}},
    {"ceil", 1, [](float x, float* out) { out[0] = ulpgrad::ceil(x); },
     {ulpgrad::ceil_max_ulp, 0}},
    {"floor", 1, [](float x, float* out) { out[0] = ulpgrad::floor(x); },
     {ulpgrad::floor_max_ulp, 0}},
    {"trunc", 1, [](float x, float* out) { out[0] = ulpgrad::trunc(x); },
     {ulpgrad::trunc_max_ulp, 0}},
    {"round", 1, [](float x, float* out) { out[0] = ulpgrad::round(x); },
     {ulpgrad::round_max_ulp, 0}},
};

bool is_nan_bits(std::uint32_t bits) {
    return (bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u;
}

bool is_subnormal_bits(std::uint32_t bits) {
    const std::uint32_t magnitude = bits & 0x7FFFFFFFu;
    return magnitude != 0u && magnitude < 0x00800000u;
}

struct Stats {
    long long points = 0;
    long long mismatches = 0;
    long long in_sub = 0;
    long long out_sub = 0;
    long long other = 0;
    unsigned max_delta = 0;
    std::uint32_t worst_input = 0;
    std::uint32_t worst_off = 0;
    std::uint32_t worst_on = 0;
};

void account(Stats* stats, std::uint32_t in_bits, std::uint32_t off_bits,
             std::uint32_t on_bits) {
    ++stats->points;
    if (off_bits == on_bits) {
        return;
    }
    ++stats->mismatches;
    const bool in_subnormal = is_subnormal_bits(in_bits);
    const bool result_subnormal = is_subnormal_bits(off_bits);
    if (in_subnormal) {
        ++stats->in_sub;
    }
    if (result_subnormal) {
        ++stats->out_sub;
    }
    if (!in_subnormal && !result_subnormal) {
        ++stats->other;
    }
    if (!is_nan_bits(off_bits) && !is_nan_bits(on_bits)) {
        const unsigned delta = ulp_distance(bit_pattern_to_float(off_bits),
                                            bit_pattern_to_float(on_bits));
        if (delta > stats->max_delta) {
            stats->max_delta = delta;
            stats->worst_input = in_bits;
            stats->worst_off = off_bits;
            stats->worst_on = on_bits;
        }
    }
}

struct DeviceBuffers {
    float* x = nullptr;
    float* off = nullptr;
    float* on = nullptr;
    int capacity = 0;

    bool reserve(int n) {
        if (n <= capacity) {
            return true;
        }
        release();
        const std::size_t columns = static_cast<std::size_t>(kFunctionCount) * kSlotOutputs;
        if (cudaMalloc(&x, static_cast<std::size_t>(n) * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&off, columns * n * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&on, columns * n * sizeof(float)) != cudaSuccess) {
            return false;
        }
        capacity = n;
        return true;
    }

    void release() {
        cudaFree(x);
        cudaFree(off);
        cudaFree(on);
        x = nullptr;
        off = nullptr;
        on = nullptr;
        capacity = 0;
    }
};

bool run_both(DeviceBuffers* buffers, const std::vector<std::uint32_t>& inputs,
              std::vector<float>* off, std::vector<float>* on) {
    const int n = static_cast<int>(inputs.size());
    if (!buffers->reserve(n)) {
        std::fprintf(stderr, "cudaMalloc failed\n");
        return false;
    }
    std::vector<float> floats(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        floats[i] = bit_pattern_to_float(inputs[i]);
    }
    const std::size_t bytes = floats.size() * sizeof(float);
    if (cudaMemcpy(buffers->x, floats.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fprintf(stderr, "cudaMemcpy to device failed\n");
        return false;
    }
    run_ftz_off(buffers->x, buffers->off, n);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "kernel (ftz off) failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return false;
    }
    run_ftz_on(buffers->x, buffers->on, n);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "kernel (ftz on) failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return false;
    }
    const std::size_t columns = static_cast<std::size_t>(kFunctionCount) * kSlotOutputs;
    off->resize(columns * inputs.size());
    on->resize(columns * inputs.size());
    if (cudaMemcpy(off->data(), buffers->off, columns * bytes, cudaMemcpyDeviceToHost) !=
            cudaSuccess ||
        cudaMemcpy(on->data(), buffers->on, columns * bytes, cudaMemcpyDeviceToHost) !=
            cudaSuccess) {
        std::fprintf(stderr, "cudaMemcpy to host failed\n");
        return false;
    }
    return true;
}

// Index of one output of one function in the flat device buffer.
std::size_t column(int function, int output, int n, int row) {
    return (static_cast<std::size_t>(function) * kSlotOutputs + output) * n + row;
}

std::string label_of(const Function& function, int output) {
    std::string label = function.name;
    if (function.outputs > 1) {
        label += "[" + std::to_string(output) + "]";
    }
    return label;
}

// atan2 and hypot take two arguments, so each runs on its own pair of columns:
// one upload with both, one launch per -ftz variant, one output column.
bool run_pair_both(const std::vector<std::uint32_t>& ys, const std::vector<std::uint32_t>& xs,
                   void (*run_off)(const float*, const float*, float*, int),
                   void (*run_on)(const float*, const float*, float*, int),
                   std::vector<float>* off, std::vector<float>* on) {
    const int n = static_cast<int>(ys.size());
    std::vector<float> floats_y(ys.size());
    std::vector<float> floats_x(xs.size());
    for (std::size_t i = 0; i < ys.size(); ++i) {
        floats_y[i] = bit_pattern_to_float(ys[i]);
        floats_x[i] = bit_pattern_to_float(xs[i]);
    }
    const std::size_t bytes = floats_y.size() * sizeof(float);
    float* device_y = nullptr;
    float* device_x = nullptr;
    float* device_off = nullptr;
    float* device_on = nullptr;
    if (cudaMalloc(&device_y, bytes) != cudaSuccess || cudaMalloc(&device_x, bytes) != cudaSuccess ||
        cudaMalloc(&device_off, bytes) != cudaSuccess || cudaMalloc(&device_on, bytes) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc failed (pair)\n");
        cudaFree(device_y);
        cudaFree(device_x);
        cudaFree(device_off);
        cudaFree(device_on);
        return false;
    }
    if (cudaMemcpy(device_y, floats_y.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(device_x, floats_x.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fprintf(stderr, "cudaMemcpy to device failed (pair)\n");
        cudaFree(device_y);
        cudaFree(device_x);
        cudaFree(device_off);
        cudaFree(device_on);
        return false;
    }
    run_off(device_y, device_x, device_off, n);
    const cudaError_t off_error = cudaDeviceSynchronize();
    run_on(device_y, device_x, device_on, n);
    const cudaError_t on_error = cudaDeviceSynchronize();
    if (off_error != cudaSuccess || on_error != cudaSuccess) {
        std::fprintf(stderr, "kernel failed (pair): %s\n",
                     cudaGetErrorString(off_error != cudaSuccess ? off_error : on_error));
        cudaFree(device_y);
        cudaFree(device_x);
        cudaFree(device_off);
        cudaFree(device_on);
        return false;
    }
    off->resize(ys.size());
    on->resize(ys.size());
    if (cudaMemcpy(off->data(), device_off, bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(on->data(), device_on, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "cudaMemcpy to host failed (pair)\n");
        cudaFree(device_y);
        cudaFree(device_x);
        cudaFree(device_off);
        cudaFree(device_on);
        return false;
    }
    cudaFree(device_y);
    cudaFree(device_x);
    cudaFree(device_off);
    cudaFree(device_on);
    return true;
}

// The typed unary half: the predicates return bool and lround/llround return
// int64, so their kernel writes raw columns and the comparison is exact equality.
constexpr int kTypedOutputs = 5;

bool run_typed_both(const std::vector<std::uint32_t>& inputs, std::vector<std::uint64_t>* off,
                    std::vector<std::uint64_t>* on) {
    const int n = static_cast<int>(inputs.size());
    std::vector<float> floats(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        floats[i] = bit_pattern_to_float(inputs[i]);
    }
    const std::size_t in_bytes = floats.size() * sizeof(float);
    const std::size_t out_count = inputs.size() * kTypedOutputs;
    const std::size_t out_bytes = out_count * sizeof(std::uint64_t);
    float* device_x = nullptr;
    std::uint64_t* device_off = nullptr;
    std::uint64_t* device_on = nullptr;
    if (cudaMalloc(&device_x, in_bytes) != cudaSuccess ||
        cudaMalloc(&device_off, out_bytes) != cudaSuccess ||
        cudaMalloc(&device_on, out_bytes) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc failed (typed)\n");
        cudaFree(device_x);
        cudaFree(device_off);
        cudaFree(device_on);
        return false;
    }
    if (cudaMemcpy(device_x, floats.data(), in_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fprintf(stderr, "cudaMemcpy to device failed (typed)\n");
        cudaFree(device_x);
        cudaFree(device_off);
        cudaFree(device_on);
        return false;
    }
    run_ftz_off_typed(device_x, device_off, n);
    const cudaError_t off_error = cudaDeviceSynchronize();
    run_ftz_on_typed(device_x, device_on, n);
    const cudaError_t on_error = cudaDeviceSynchronize();
    if (off_error != cudaSuccess || on_error != cudaSuccess) {
        std::fprintf(stderr, "kernel failed (typed): %s\n",
                     cudaGetErrorString(off_error != cudaSuccess ? off_error : on_error));
        cudaFree(device_x);
        cudaFree(device_off);
        cudaFree(device_on);
        return false;
    }
    off->resize(out_count);
    on->resize(out_count);
    if (cudaMemcpy(off->data(), device_off, out_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(on->data(), device_on, out_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "cudaMemcpy to host failed (typed)\n");
        cudaFree(device_x);
        cudaFree(device_off);
        cudaFree(device_on);
        return false;
    }
    cudaFree(device_x);
    cudaFree(device_off);
    cudaFree(device_on);
    return true;
}

constexpr int kTypedFunctionCount = 5;

std::uint64_t typed_isnan(float x) { return ulpgrad::isnan(x) ? 1u : 0u; }
std::uint64_t typed_isinf(float x) { return ulpgrad::isinf(x) ? 1u : 0u; }
std::uint64_t typed_isfinite(float x) { return ulpgrad::isfinite(x) ? 1u : 0u; }
std::uint64_t typed_lround(float x) {
    return static_cast<std::uint64_t>(static_cast<std::int64_t>(ulpgrad::lround(x)));
}
std::uint64_t typed_llround(float x) {
    return static_cast<std::uint64_t>(static_cast<std::int64_t>(ulpgrad::llround(x)));
}

struct TypedFunction {
    const char* name;
    ulpgrad_reference::OutputType output_type;
    std::uint64_t (*evaluate)(float);
};

constexpr TypedFunction kTypedFunctions[kTypedFunctionCount] = {
    {"isnan", ulpgrad_reference::OutputType::kBool, &typed_isnan},
    {"isinf", ulpgrad_reference::OutputType::kBool, &typed_isinf},
    {"isfinite", ulpgrad_reference::OutputType::kBool, &typed_isfinite},
    {"lround", ulpgrad_reference::OutputType::kInt64, &typed_lround},
    {"llround", ulpgrad_reference::OutputType::kInt64, &typed_llround},
};

struct TypedStats {
    long long points = 0;
    long long mismatches = 0;
    long long host_mismatches = 0;
    long long bound_failures = 0;
};

bool check_typed(const std::string& directory, int slot, const TypedFunction& function,
                 TypedStats* stats) {
    ulpgrad_reference::File file;
    std::string error;
    const std::string path = directory + "/" + function.name + ".csv";
    if (!ulpgrad_reference::read(path, &file, &error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return false;
    }
    if (file.arity != 1 || file.outputs != 1 ||
        file.output_type(0) != function.output_type) {
        std::fprintf(stderr, "error: %s is not a one-argument %s file\n", path.c_str(),
                     function.name);
        return false;
    }
    std::vector<std::uint32_t> inputs(file.rows());
    for (std::size_t row = 0; row < file.rows(); ++row) {
        inputs[row] = file.input(row, 0);
    }
    std::vector<std::uint64_t> off;
    std::vector<std::uint64_t> on;
    if (!run_typed_both(inputs, &off, &on)) {
        return false;
    }
    const std::size_t n = inputs.size();
    for (std::size_t row = 0; row < n; ++row) {
        const std::uint64_t off_bits = off[static_cast<std::size_t>(slot) * n + row];
        const std::uint64_t on_bits = on[static_cast<std::size_t>(slot) * n + row];
        ++stats->points;
        if (off_bits != on_bits) {
            ++stats->mismatches;
        }
        const std::uint64_t host_bits =
            function.evaluate(bit_pattern_to_float(inputs[row]));
        if (host_bits != on_bits) {
            ++stats->host_mismatches;
        }
        const std::uint64_t expected = file.output_raw(row, 0);
        if (on_bits != expected) {
            ++stats->bound_failures;
        }
    }
    return true;
}

// One two-argument function under the two flags: what to call, what it promises,
// and the pair of kernels that compute it.
struct PairFunction {
    const char* name;
    int bound;
    float (*evaluate)(float, float);
    void (*run_off)(const float*, const float*, float*, int);
    void (*run_on)(const float*, const float*, float*, int);
};

struct PairStats {
    long long points = 0;
    long long mismatches = 0;
    long long host_mismatches = 0;
    unsigned max_delta = 0;
    std::uint32_t worst_y = 0;
    std::uint32_t worst_x = 0;
    std::uint32_t worst_off = 0;
    std::uint32_t worst_on = 0;
};

void account_atan2(PairStats* stats, std::uint32_t y_bits, std::uint32_t x_bits,
                   std::uint32_t off_bits, std::uint32_t on_bits) {
    ++stats->points;
    if (off_bits == on_bits) {
        return;
    }
    ++stats->mismatches;
    if (!is_nan_bits(off_bits) && !is_nan_bits(on_bits)) {
        const unsigned delta = ulp_distance(bit_pattern_to_float(off_bits),
                                            bit_pattern_to_float(on_bits));
        if (delta > stats->max_delta) {
            stats->max_delta = delta;
            stats->worst_y = y_bits;
            stats->worst_x = x_bits;
            stats->worst_off = off_bits;
            stats->worst_on = on_bits;
        }
    }
}

// The two-argument half of the check. The golden pairs are the whole file; the
// sweep is every float32 subnormal argument paired with a handful of companions
// in both positions, because a subnormal operand of the division and a subnormal
// quotient are the two directions -ftz=true can hit.
bool check_pair(const std::string& directory, const PairFunction& pair) {
    ulpgrad_reference::File file;
    std::string error;
    const std::string path = directory + "/" + pair.name + ".csv";
    if (!ulpgrad_reference::read(path, &file, &error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return false;
    }
    if (file.arity != 2 || file.outputs != 1) {
        std::fprintf(stderr, "error: %s declares arity %d and %d outputs, %s is 2 and 1\n",
                     path.c_str(), file.arity, file.outputs, pair.name);
        return false;
    }

    const int n = static_cast<int>(file.rows());
    std::vector<std::uint32_t> ys(file.rows());
    std::vector<std::uint32_t> xs(file.rows());
    for (std::size_t row = 0; row < file.rows(); ++row) {
        ys[row] = file.input(row, 0);
        xs[row] = file.input(row, 1);
    }
    std::vector<float> off;
    std::vector<float> on;
    if (!run_pair_both(ys, xs, pair.run_off, pair.run_on, &off, &on)) {
        return false;
    }

    PairStats golden;
    long long bound_failures = 0;
    unsigned bound_ulp = 0;
    std::uint32_t bound_worst_y = 0;
    std::uint32_t bound_worst_x = 0;
    for (int row = 0; row < n; ++row) {
        const std::uint32_t off_bits = float_to_bit_pattern(off[static_cast<std::size_t>(row)]);
        const std::uint32_t on_bits = float_to_bit_pattern(on[static_cast<std::size_t>(row)]);
        account_atan2(&golden, ys[row], xs[row], off_bits, on_bits);
        const float host = pair.evaluate(bit_pattern_to_float(ys[row]),
                                         bit_pattern_to_float(xs[row]));
        if (float_to_bit_pattern(host) != on_bits) {
            ++golden.host_mismatches;
        }
        const std::uint32_t expected = file.output(static_cast<std::size_t>(row), 0);
        const bool argument_is_nan = is_nan_bits(ys[row]) || is_nan_bits(xs[row]);
        if (argument_is_nan || is_nan_bits(expected)) {
            if (on_bits != expected) {
                ++bound_failures;
            }
            continue;
        }
        const unsigned distance = ulp_distance(bit_pattern_to_float(on_bits),
                                               bit_pattern_to_float(expected));
        if (distance > bound_ulp) {
            bound_ulp = distance;
            bound_worst_y = ys[row];
            bound_worst_x = xs[row];
        }
        if (distance > static_cast<unsigned>(pair.bound)) {
            ++bound_failures;
        }
    }

    std::printf("\n== %s: golden pairs (%d points) and the subnormal companion sweep\n",
                pair.name, n);
    std::printf("%-10s %9s %9s %9s %6s %8s %8s  worst y=0x%08X x=0x%08X\n", "function",
                "points", "off!=on", "host!=on", "bound", "max_ulp", "fails", bound_worst_y,
                bound_worst_x);
    std::printf("%-10s %9lld %9lld %9lld %6s %8u %8lld  y=0x%08X x=0x%08X\n", pair.name,
                golden.points, golden.mismatches, golden.host_mismatches,
                bound_failures == 0 ? "ok" : "FAIL", bound_ulp, bound_failures, bound_worst_y,
                bound_worst_x);
    if (golden.mismatches != 0) {
        std::printf("    example y=0x%08X x=0x%08X off=0x%08X on=0x%08X delta=%u\n",
                    golden.worst_y, golden.worst_x, golden.worst_off, golden.worst_on,
                    golden.max_delta);
    }

    // Every float32 subnormal, both signs, then the same patterns in the other
    // position: a subnormal y/x quotient, a subnormal x/y quotient, and a
    // subnormal argument to the branch comparison, which is on the bits.
    const std::uint32_t companions[] = {0x3F800000u, 0xBF800000u, 0x7F7FFFFFu,
                                        0xFF7FFFFFu, 0x00000001u, 0x80000001u};
    constexpr int kChunk = 1 << 21;
    const std::size_t kPositive = 0x007FFFFFu;
    const std::size_t kSubnormalCount = 2 * kPositive + 2;
    PairStats sweep;
    std::size_t index = 0;
    int chunks = 0;
    std::vector<std::uint32_t> chunk;
    std::vector<std::uint32_t> partner;
    chunk.reserve(kChunk);
    partner.reserve(kChunk);
    while (index < kSubnormalCount) {
        chunk.clear();
        while (index < kSubnormalCount && static_cast<int>(chunk.size()) < kChunk) {
            const std::size_t k = index++;
            if (k < kPositive) {
                chunk.push_back(static_cast<std::uint32_t>(k + 1));
            } else if (k < 2 * kPositive) {
                chunk.push_back(0x80000000u | static_cast<std::uint32_t>(k - kPositive + 1));
            } else if (k == 2 * kPositive) {
                chunk.push_back(0x00000000u);
            } else {
                chunk.push_back(0x80000000u);
            }
        }
        const int count = static_cast<int>(chunk.size());
        partner.assign(static_cast<std::size_t>(count), 0u);
        for (const std::uint32_t companion : companions) {
            for (std::uint32_t& value : partner) {
                value = companion;
            }
            if (!run_pair_both(chunk, partner, pair.run_off, pair.run_on, &off, &on)) {
                return false;
            }
            for (int i = 0; i < count; ++i) {
                account_atan2(&sweep, chunk[static_cast<std::size_t>(i)],
                              partner[static_cast<std::size_t>(i)],
                              float_to_bit_pattern(off[static_cast<std::size_t>(i)]),
                              float_to_bit_pattern(on[static_cast<std::size_t>(i)]));
            }
            if (!run_pair_both(partner, chunk, pair.run_off, pair.run_on, &off, &on)) {
                return false;
            }
            for (int i = 0; i < count; ++i) {
                account_atan2(&sweep, partner[static_cast<std::size_t>(i)],
                              chunk[static_cast<std::size_t>(i)],
                              float_to_bit_pattern(off[static_cast<std::size_t>(i)]),
                              float_to_bit_pattern(on[static_cast<std::size_t>(i)]));
            }
        }
        ++chunks;
    }
    std::printf("%-10s %9lld %9lld %9s %9s %8u  worst y=0x%08X x=0x%08X\n", "sweep",
                sweep.points, sweep.mismatches, "", "", sweep.max_delta, sweep.worst_y,
                sweep.worst_x);
    if (sweep.mismatches != 0) {
        std::printf("    example y=0x%08X x=0x%08X off=0x%08X on=0x%08X delta=%u\n",
                    sweep.worst_y, sweep.worst_x, sweep.worst_off, sweep.worst_on,
                    sweep.max_delta);
    }
    const bool ok = golden.mismatches == 0 && golden.host_mismatches == 0 &&
                    sweep.mismatches == 0 && bound_failures == 0;
    std::printf("%s: %s golden %lld mismatches, sweep %lld mismatches, %lld bound failures\n",
                ok ? "PASS" : "FAIL", pair.name, golden.mismatches, sweep.mismatches,
                bound_failures);
    return ok;
}

// The ternary fma check: golden triples, then every subnormal pattern in each
// of the three positions against a reduced set of fixed companion pairs.
using TripleRun = void (*)(const float*, const float*, const float*, float*, int);

bool run_triple_both(const std::vector<std::uint32_t>& xs, const std::vector<std::uint32_t>& ys,
                     const std::vector<std::uint32_t>& zs, TripleRun run_off, TripleRun run_on,
                     std::vector<float>* off, std::vector<float>* on) {
    const int n = static_cast<int>(xs.size());
    std::vector<float> floats_x(xs.size());
    std::vector<float> floats_y(ys.size());
    std::vector<float> floats_z(zs.size());
    for (std::size_t i = 0; i < xs.size(); ++i) {
        floats_x[i] = bit_pattern_to_float(xs[i]);
        floats_y[i] = bit_pattern_to_float(ys[i]);
        floats_z[i] = bit_pattern_to_float(zs[i]);
    }
    const std::size_t bytes = floats_x.size() * sizeof(float);
    float* device_x = nullptr;
    float* device_y = nullptr;
    float* device_z = nullptr;
    float* device_off = nullptr;
    float* device_on = nullptr;
    if (cudaMalloc(&device_x, bytes) != cudaSuccess || cudaMalloc(&device_y, bytes) != cudaSuccess ||
        cudaMalloc(&device_z, bytes) != cudaSuccess ||
        cudaMalloc(&device_off, bytes) != cudaSuccess ||
        cudaMalloc(&device_on, bytes) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc failed (fma)\n");
        cudaFree(device_x);
        cudaFree(device_y);
        cudaFree(device_z);
        cudaFree(device_off);
        cudaFree(device_on);
        return false;
    }
    if (cudaMemcpy(device_x, floats_x.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(device_y, floats_y.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(device_z, floats_z.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fprintf(stderr, "cudaMemcpy to device failed (fma)\n");
        cudaFree(device_x);
        cudaFree(device_y);
        cudaFree(device_z);
        cudaFree(device_off);
        cudaFree(device_on);
        return false;
    }
    run_off(device_x, device_y, device_z, device_off, n);
    const cudaError_t off_error = cudaDeviceSynchronize();
    run_on(device_x, device_y, device_z, device_on, n);
    const cudaError_t on_error = cudaDeviceSynchronize();
    if (off_error != cudaSuccess || on_error != cudaSuccess) {
        std::fprintf(stderr, "kernel failed (fma): %s\n",
                     cudaGetErrorString(off_error != cudaSuccess ? off_error : on_error));
        cudaFree(device_x);
        cudaFree(device_y);
        cudaFree(device_z);
        cudaFree(device_off);
        cudaFree(device_on);
        return false;
    }
    off->resize(xs.size());
    on->resize(xs.size());
    if (cudaMemcpy(off->data(), device_off, bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(on->data(), device_on, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "cudaMemcpy to host failed (fma)\n");
        cudaFree(device_x);
        cudaFree(device_y);
        cudaFree(device_z);
        cudaFree(device_off);
        cudaFree(device_on);
        return false;
    }
    cudaFree(device_x);
    cudaFree(device_y);
    cudaFree(device_z);
    cudaFree(device_off);
    cudaFree(device_on);
    return true;
}

struct TripleStats {
    long long points = 0;
    long long mismatches = 0;
    long long host_mismatches = 0;
    unsigned max_delta = 0;
    std::uint32_t worst_x = 0;
    std::uint32_t worst_y = 0;
    std::uint32_t worst_z = 0;
    std::uint32_t worst_off = 0;
    std::uint32_t worst_on = 0;
};

void account_triple(TripleStats* stats, std::uint32_t x_bits, std::uint32_t y_bits,
                    std::uint32_t z_bits, std::uint32_t off_bits, std::uint32_t on_bits) {
    ++stats->points;
    if (off_bits == on_bits) {
        return;
    }
    ++stats->mismatches;
    if (!is_nan_bits(off_bits) && !is_nan_bits(on_bits)) {
        const unsigned delta = ulp_distance(bit_pattern_to_float(off_bits),
                                            bit_pattern_to_float(on_bits));
        if (delta > stats->max_delta) {
            stats->max_delta = delta;
            stats->worst_x = x_bits;
            stats->worst_y = y_bits;
            stats->worst_z = z_bits;
            stats->worst_off = off_bits;
            stats->worst_on = on_bits;
        }
    }
}

bool check_fma(const std::string& directory, const char* name, int bound,
               float (*evaluate)(float, float, float), TripleRun run_off, TripleRun run_on) {
    ulpgrad_reference::File file;
    std::string error;
    const std::string path = directory + "/" + name + ".csv";
    if (!ulpgrad_reference::read(path, &file, &error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return false;
    }
    if (file.arity != 3 || file.outputs != 1) {
        std::fprintf(stderr, "error: %s declares arity %d and %d outputs, %s is 3 and 1\n",
                     path.c_str(), file.arity, file.outputs, name);
        return false;
    }
    const int n = static_cast<int>(file.rows());
    std::vector<std::uint32_t> xs(file.rows());
    std::vector<std::uint32_t> ys(file.rows());
    std::vector<std::uint32_t> zs(file.rows());
    for (std::size_t row = 0; row < file.rows(); ++row) {
        xs[row] = file.input(row, 0);
        ys[row] = file.input(row, 1);
        zs[row] = file.input(row, 2);
    }
    std::vector<float> off;
    std::vector<float> on;
    if (!run_triple_both(xs, ys, zs, run_off, run_on, &off, &on)) {
        return false;
    }
    TripleStats golden;
    long long bound_failures = 0;
    unsigned bound_ulp = 0;
    std::uint32_t bound_worst_x = 0;
    std::uint32_t bound_worst_y = 0;
    std::uint32_t bound_worst_z = 0;
    for (int row = 0; row < n; ++row) {
        const std::uint32_t off_bits = float_to_bit_pattern(off[static_cast<std::size_t>(row)]);
        const std::uint32_t on_bits = float_to_bit_pattern(on[static_cast<std::size_t>(row)]);
        account_triple(&golden, xs[static_cast<std::size_t>(row)],
                       ys[static_cast<std::size_t>(row)], zs[static_cast<std::size_t>(row)],
                       off_bits, on_bits);
        const float host = evaluate(bit_pattern_to_float(xs[static_cast<std::size_t>(row)]),
                                    bit_pattern_to_float(ys[static_cast<std::size_t>(row)]),
                                    bit_pattern_to_float(zs[static_cast<std::size_t>(row)]));
        if (float_to_bit_pattern(host) != on_bits) {
            ++golden.host_mismatches;
        }
        const std::uint32_t expected = file.output(static_cast<std::size_t>(row), 0);
        const bool argument_is_nan = is_nan_bits(xs[static_cast<std::size_t>(row)]) ||
                                     is_nan_bits(ys[static_cast<std::size_t>(row)]) ||
                                     is_nan_bits(zs[static_cast<std::size_t>(row)]);
        if (argument_is_nan || is_nan_bits(expected)) {
            if (on_bits != expected) {
                ++bound_failures;
            }
            continue;
        }
        const unsigned distance = ulp_distance(bit_pattern_to_float(on_bits),
                                               bit_pattern_to_float(expected));
        if (distance > bound_ulp) {
            bound_ulp = distance;
            bound_worst_x = xs[static_cast<std::size_t>(row)];
            bound_worst_y = ys[static_cast<std::size_t>(row)];
            bound_worst_z = zs[static_cast<std::size_t>(row)];
        }
        if (distance > static_cast<unsigned>(bound)) {
            ++bound_failures;
        }
    }

    std::printf("\n== %s: golden triples (%d points) and the reduced ternary subnormal grid\n",
                name, n);
    std::printf("%-10s %9s %9s %9s %6s %8s %8s  worst x=0x%08X y=0x%08X z=0x%08X\n", "function",
                "points", "off!=on", "host!=on", "bound", "max_ulp", "fails", bound_worst_x,
                bound_worst_y, bound_worst_z);
    std::printf("%-10s %9lld %9lld %9lld %6s %8u %8lld  x=0x%08X y=0x%08X z=0x%08X\n", name,
                golden.points, golden.mismatches, golden.host_mismatches,
                bound_failures == 0 ? "ok" : "FAIL", bound_ulp, bound_failures, bound_worst_x,
                bound_worst_y, bound_worst_z);
    if (golden.mismatches != 0) {
        std::printf("    example x=0x%08X y=0x%08X z=0x%08X off=0x%08X on=0x%08X delta=%u\n",
                    golden.worst_x, golden.worst_y, golden.worst_z, golden.worst_off,
                    golden.worst_on, golden.max_delta);
    }

    struct CompanionPair {
        std::uint32_t first;
        std::uint32_t second;
    };
    const CompanionPair companions[] = {
        {0x00000000u, 0x00000000u},  // 0, 0
        {0x3F800000u, 0x00000000u},  // +1, 0
        {0xBF800000u, 0x00000000u},  // -1, 0
        {0x3F800000u, 0x3F800000u},  // +1, +1
        {0xBF800000u, 0x3F800000u},  // -1, +1
        {0x00000001u, 0x3F800000u},  // +min subnormal, +1
        {0x80000001u, 0x3F800000u},  // -min subnormal, +1
        {0x7F7FFFFFu, 0x7F7FFFFFu},  // +max finite, +max finite
        {0xFF7FFFFFu, 0xFF7FFFFFu},  // -max finite, -max finite
        {0x7F800000u, 0x3F800000u},  // +inf, +1
        {0xFF800000u, 0xBF800000u},  // -inf, -1
        {0x7FC00001u, 0x3F800000u},  // NaN payload, +1
        {0x3FC00000u, 0xC0000000u},  // sample: 1.5, -2.0
        {0x00800000u, 0x3F000000u},  // sample: min normal, 0.5
    };
    constexpr int kCompanionCount = static_cast<int>(sizeof companions / sizeof companions[0]);
    constexpr int kChunk = 1 << 21;
    const std::size_t kPositive = 0x007FFFFFu;
    const std::size_t kSubnormalCount = 2 * kPositive + 2;
    TripleStats sweep;
    std::vector<std::uint32_t> moving;
    std::vector<std::uint32_t> xs_chunk;
    std::vector<std::uint32_t> ys_chunk;
    std::vector<std::uint32_t> zs_chunk;
    moving.reserve(kChunk);
    xs_chunk.reserve(kChunk);
    ys_chunk.reserve(kChunk);
    zs_chunk.reserve(kChunk);
    std::size_t index = 0;
    int chunks = 0;
    while (index < kSubnormalCount) {
        moving.clear();
        while (index < kSubnormalCount &&
               static_cast<int>(moving.size()) < kChunk) {
            const std::size_t k = index++;
            std::uint32_t bits = 0u;
            if (k < kPositive) {
                bits = static_cast<std::uint32_t>(k + 1);
            } else if (k < 2 * kPositive) {
                bits = 0x80000000u | static_cast<std::uint32_t>(k - kPositive + 1);
            } else if (k == 2 * kPositive) {
                bits = 0x00000000u;
            } else {
                bits = 0x80000000u;
            }
            moving.push_back(bits);
        }
        const int count = static_cast<int>(moving.size());
        xs_chunk.resize(static_cast<std::size_t>(count));
        ys_chunk.resize(static_cast<std::size_t>(count));
        zs_chunk.resize(static_cast<std::size_t>(count));
        for (int position = 0; position < 3; ++position) {
            for (int c = 0; c < kCompanionCount; ++c) {
                const std::uint32_t first = companions[c].first;
                const std::uint32_t second = companions[c].second;
                for (int i = 0; i < count; ++i) {
                    const std::uint32_t value = moving[static_cast<std::size_t>(i)];
                    if (position == 0) {
                        xs_chunk[static_cast<std::size_t>(i)] = value;
                        ys_chunk[static_cast<std::size_t>(i)] = first;
                        zs_chunk[static_cast<std::size_t>(i)] = second;
                    } else if (position == 1) {
                        xs_chunk[static_cast<std::size_t>(i)] = first;
                        ys_chunk[static_cast<std::size_t>(i)] = value;
                        zs_chunk[static_cast<std::size_t>(i)] = second;
                    } else {
                        xs_chunk[static_cast<std::size_t>(i)] = first;
                        ys_chunk[static_cast<std::size_t>(i)] = second;
                        zs_chunk[static_cast<std::size_t>(i)] = value;
                    }
                }
                if (!run_triple_both(xs_chunk, ys_chunk, zs_chunk, run_off, run_on, &off, &on)) {
                    return false;
                }
                for (int i = 0; i < count; ++i) {
                    account_triple(&sweep, xs_chunk[static_cast<std::size_t>(i)],
                                   ys_chunk[static_cast<std::size_t>(i)],
                                   zs_chunk[static_cast<std::size_t>(i)],
                                   float_to_bit_pattern(off[static_cast<std::size_t>(i)]),
                                   float_to_bit_pattern(on[static_cast<std::size_t>(i)]));
                }
            }
        }
        ++chunks;
    }
    std::printf("%-10s %9lld %9lld %9s %9s %8u  x=0x%08X y=0x%08X z=0x%08X\n", "grid",
                sweep.points, sweep.mismatches, "", "", sweep.max_delta, sweep.worst_x,
                sweep.worst_y, sweep.worst_z);
    if (sweep.mismatches != 0) {
        std::printf("    example x=0x%08X y=0x%08X z=0x%08X off=0x%08X on=0x%08X delta=%u\n",
                    sweep.worst_x, sweep.worst_y, sweep.worst_z, sweep.worst_off,
                    sweep.worst_on, sweep.max_delta);
    }
    const bool ok = golden.mismatches == 0 && golden.host_mismatches == 0 &&
                    sweep.mismatches == 0 && bound_failures == 0;
    std::printf("%s: %s golden %lld mismatches, grid %lld mismatches, %lld bound failures\n",
                ok ? "PASS" : "FAIL", name, golden.mismatches, sweep.mismatches, bound_failures);
    (void)chunks;
    return ok;
}

// --------------------------------------------------------------------------- //
// complex: the unary/binary blocks, golden files and subnormal placements
// --------------------------------------------------------------------------- //

constexpr int kComplexUnaryColumns = 11;
constexpr int kComplexAnalyticColumns = 40;
constexpr int kComplexBinaryColumns = 10;
constexpr int kComplexHostColumns = kComplexAnalyticColumns;

struct ComplexFileSpec {
    const char* name;
    int arity;
    int outputs;
    int column[4];  // kernel output column per result (raw column for bool results)
    int bounds[4];  // declared bound per result
    int exact;      // 1 when the result is bool
    int analytic;   // 1 when the file runs on the C2-C4 unary analytic kernel
};

constexpr ComplexFileSpec kComplexFiles[] = {
    {"complex_abs", 2, 1, {0, 0}, {ulpgrad::complex_abs_max_ulp, 0}, 0, 0},
    {"complex_arg", 2, 1, {1, 0}, {ulpgrad::complex_arg_max_ulp, 0}, 0, 0},
    {"complex_conj", 2, 2, {2, 3},
     {ulpgrad::complex_conj_re_max_ulp, ulpgrad::complex_conj_im_max_ulp}, 0, 0},
    {"complex_norm", 2, 1, {4, 0}, {ulpgrad::complex_norm_max_ulp, 0}, 0, 0},
    {"complex_proj", 2, 2, {5, 6},
     {ulpgrad::complex_proj_re_max_ulp, ulpgrad::complex_proj_im_max_ulp}, 0, 0},
    {"complex_polar", 2, 2, {7, 8},
     {ulpgrad::complex_polar_re_max_ulp, ulpgrad::complex_polar_im_max_ulp}, 0, 0},
    {"complex_add", 4, 2, {0, 1},
     {ulpgrad::complex_add_re_max_ulp, ulpgrad::complex_add_im_max_ulp}, 0, 0},
    {"complex_sub", 4, 2, {2, 3},
     {ulpgrad::complex_sub_re_max_ulp, ulpgrad::complex_sub_im_max_ulp}, 0, 0},
    {"complex_neg", 2, 2, {9, 10},
     {ulpgrad::complex_neg_re_max_ulp, ulpgrad::complex_neg_im_max_ulp}, 0, 0},
    {"complex_mul", 4, 2, {4, 5},
     {ulpgrad::complex_mul_re_max_ulp, ulpgrad::complex_mul_im_max_ulp}, 0, 0},
    {"complex_div", 4, 2, {6, 7},
     {ulpgrad::complex_div_re_max_ulp, ulpgrad::complex_div_im_max_ulp}, 0, 0},
    {"complex_eq", 4, 1, {0, 0}, {ulpgrad::complex_eq_max_mismatches, 0}, 1, 0},
    {"complex_ne", 4, 1, {1, 0}, {ulpgrad::complex_ne_max_mismatches, 0}, 1, 0},
    {"complex_exp", 2, 2, {0, 1},
     {ulpgrad::complex_exp_re_max_ulp, ulpgrad::complex_exp_im_max_ulp}, 0, 1},
    {"complex_log", 2, 2, {2, 3},
     {ulpgrad::complex_log_re_max_ulp, ulpgrad::complex_log_im_max_ulp}, 0, 1},
    {"complex_log2", 2, 2, {4, 5},
     {ulpgrad::complex_log2_re_max_ulp, ulpgrad::complex_log2_im_max_ulp}, 0, 1},
    {"complex_log10", 2, 2, {6, 7},
     {ulpgrad::complex_log10_re_max_ulp, ulpgrad::complex_log10_im_max_ulp}, 0, 1},
    {"complex_sqrt", 2, 2, {8, 9},
     {ulpgrad::complex_sqrt_re_max_ulp, ulpgrad::complex_sqrt_im_max_ulp}, 0, 1},
    {"complex_rsqrt", 2, 2, {10, 11},
     {ulpgrad::complex_rsqrt_re_max_ulp, ulpgrad::complex_rsqrt_im_max_ulp}, 0, 1},
    {"complex_pow", 4, 2, {8, 9},
     {ulpgrad::complex_pow_re_max_ulp, ulpgrad::complex_pow_im_max_ulp}, 0, 0},
    {"complex_sin", 2, 2, {12, 13},
     {ulpgrad::complex_sin_re_max_ulp, ulpgrad::complex_sin_im_max_ulp}, 0, 1},
    {"complex_cos", 2, 2, {14, 15},
     {ulpgrad::complex_cos_re_max_ulp, ulpgrad::complex_cos_im_max_ulp}, 0, 1},
    {"complex_sincos", 2, 4, {16, 17, 18, 19},
     {ulpgrad::complex_sincos_sin_re_max_ulp, ulpgrad::complex_sincos_sin_im_max_ulp,
      ulpgrad::complex_sincos_cos_re_max_ulp, ulpgrad::complex_sincos_cos_im_max_ulp}, 0, 1},
    {"complex_tan", 2, 2, {20, 21},
     {ulpgrad::complex_tan_re_max_ulp, ulpgrad::complex_tan_im_max_ulp}, 0, 1},
    {"complex_asin", 2, 2, {22, 23},
     {ulpgrad::complex_asin_re_max_ulp, ulpgrad::complex_asin_im_max_ulp}, 0, 1},
    {"complex_acos", 2, 2, {24, 25},
     {ulpgrad::complex_acos_re_max_ulp, ulpgrad::complex_acos_im_max_ulp}, 0, 1},
    {"complex_atan", 2, 2, {26, 27},
     {ulpgrad::complex_atan_re_max_ulp, ulpgrad::complex_atan_im_max_ulp}, 0, 1},
    {"complex_sinh", 2, 2, {28, 29},
     {ulpgrad::complex_sinh_re_max_ulp, ulpgrad::complex_sinh_im_max_ulp}, 0, 1},
    {"complex_cosh", 2, 2, {30, 31},
     {ulpgrad::complex_cosh_re_max_ulp, ulpgrad::complex_cosh_im_max_ulp}, 0, 1},
    {"complex_tanh", 2, 2, {32, 33},
     {ulpgrad::complex_tanh_re_max_ulp, ulpgrad::complex_tanh_im_max_ulp}, 0, 1},
    {"complex_asinh", 2, 2, {34, 35},
     {ulpgrad::complex_asinh_re_max_ulp, ulpgrad::complex_asinh_im_max_ulp}, 0, 1},
    {"complex_acosh", 2, 2, {36, 37},
     {ulpgrad::complex_acosh_re_max_ulp, ulpgrad::complex_acosh_im_max_ulp}, 0, 1},
    {"complex_atanh", 2, 2, {38, 39},
     {ulpgrad::complex_atanh_re_max_ulp, ulpgrad::complex_atanh_im_max_ulp}, 0, 1},
};
constexpr int kComplexFileCount = static_cast<int>(sizeof kComplexFiles / sizeof kComplexFiles[0]);

void host_complex_unary_point(float re, float im, float* out) {
    const ulpgrad::complex z{re, im};
    out[0] = ulpgrad::abs(z);
    out[1] = ulpgrad::arg(z);
    const ulpgrad::complex cj = ulpgrad::conj(z);
    out[2] = cj.re;
    out[3] = cj.im;
    out[4] = ulpgrad::norm(z);
    const ulpgrad::complex pj = ulpgrad::proj(z);
    out[5] = pj.re;
    out[6] = pj.im;
    const ulpgrad::complex pw = ulpgrad::polar(re, im);
    out[7] = pw.re;
    out[8] = pw.im;
    const ulpgrad::complex ng = -z;
    out[9] = ng.re;
    out[10] = ng.im;
}

void host_complex_binary_point(float ar, float ai, float br, float bi, float* out,
                               std::uint64_t* raw) {
    const ulpgrad::complex a{ar, ai};
    const ulpgrad::complex b{br, bi};
    const ulpgrad::complex sum = a + b;
    out[0] = sum.re;
    out[1] = sum.im;
    const ulpgrad::complex diff = a - b;
    out[2] = diff.re;
    out[3] = diff.im;
    const ulpgrad::complex prod = a * b;
    out[4] = prod.re;
    out[5] = prod.im;
    const ulpgrad::complex quot = a / b;
    out[6] = quot.re;
    out[7] = quot.im;
    const ulpgrad::complex cpow = ulpgrad::pow(a, b);
    out[8] = cpow.re;
    out[9] = cpow.im;
    raw[0] = (a == b) ? 1u : 0u;
    raw[1] = (a != b) ? 1u : 0u;
}

void host_complex_analytic_point(float re, float im, float* out) {
    const ulpgrad::complex z{re, im};
    const ulpgrad::complex ce = ulpgrad::exp(z);
    out[0] = ce.re;
    out[1] = ce.im;
    const ulpgrad::complex cl = ulpgrad::log(z);
    out[2] = cl.re;
    out[3] = cl.im;
    const ulpgrad::complex cl2 = ulpgrad::log2(z);
    out[4] = cl2.re;
    out[5] = cl2.im;
    const ulpgrad::complex cl10 = ulpgrad::log10(z);
    out[6] = cl10.re;
    out[7] = cl10.im;
    const ulpgrad::complex csq = ulpgrad::sqrt(z);
    out[8] = csq.re;
    out[9] = csq.im;
    const ulpgrad::complex crs = ulpgrad::rsqrt(z);
    out[10] = crs.re;
    out[11] = crs.im;
    const ulpgrad::complex csn = ulpgrad::sin(z);
    out[12] = csn.re;
    out[13] = csn.im;
    const ulpgrad::complex ccs = ulpgrad::cos(z);
    out[14] = ccs.re;
    out[15] = ccs.im;
    ulpgrad::complex scs{0.0f, 0.0f};
    ulpgrad::complex scc{0.0f, 0.0f};
    ulpgrad::sincos(z, &scs, &scc);
    out[16] = scs.re;
    out[17] = scs.im;
    out[18] = scc.re;
    out[19] = scc.im;
    const ulpgrad::complex ctn = ulpgrad::tan(z);
    out[20] = ctn.re;
    out[21] = ctn.im;
    const ulpgrad::complex cas = ulpgrad::asin(z);
    out[22] = cas.re;
    out[23] = cas.im;
    const ulpgrad::complex cac = ulpgrad::acos(z);
    out[24] = cac.re;
    out[25] = cac.im;
    const ulpgrad::complex cat = ulpgrad::atan(z);
    out[26] = cat.re;
    out[27] = cat.im;
    const ulpgrad::complex csh = ulpgrad::sinh(z);
    out[28] = csh.re;
    out[29] = csh.im;
    const ulpgrad::complex cch = ulpgrad::cosh(z);
    out[30] = cch.re;
    out[31] = cch.im;
    const ulpgrad::complex cth = ulpgrad::tanh(z);
    out[32] = cth.re;
    out[33] = cth.im;
    const ulpgrad::complex cash = ulpgrad::asinh(z);
    out[34] = cash.re;
    out[35] = cash.im;
    const ulpgrad::complex cach = ulpgrad::acosh(z);
    out[36] = cach.re;
    out[37] = cach.im;
    const ulpgrad::complex cath = ulpgrad::atanh(z);
    out[38] = cath.re;
    out[39] = cath.im;
}

bool run_complex_unary_both(const std::vector<std::uint32_t>& re_bits,
                            const std::vector<std::uint32_t>& im_bits, std::vector<float>* off,
                            std::vector<float>* on) {
    const int n = static_cast<int>(re_bits.size());
    const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(float);
    const std::size_t out_bytes = bytes * kComplexUnaryColumns;
    std::vector<float> re(n);
    std::vector<float> im(n);
    for (int i = 0; i < n; ++i) {
        re[static_cast<std::size_t>(i)] = bit_pattern_to_float(re_bits[static_cast<std::size_t>(i)]);
        im[static_cast<std::size_t>(i)] = bit_pattern_to_float(im_bits[static_cast<std::size_t>(i)]);
    }
    float* device_re = nullptr;
    float* device_im = nullptr;
    float* device_off = nullptr;
    float* device_on = nullptr;
    if (cudaMalloc(&device_re, bytes) != cudaSuccess || cudaMalloc(&device_im, bytes) != cudaSuccess ||
        cudaMalloc(&device_off, out_bytes) != cudaSuccess ||
        cudaMalloc(&device_on, out_bytes) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc failed (complex unary)\n");
        cudaFree(device_re);
        cudaFree(device_im);
        cudaFree(device_off);
        cudaFree(device_on);
        return false;
    }
    bool ok = cudaMemcpy(device_re, re.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(device_im, im.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok) {
        run_ftz_off_complex_unary(device_re, device_im, device_off, n);
        const cudaError_t off_error = cudaDeviceSynchronize();
        run_ftz_on_complex_unary(device_re, device_im, device_on, n);
        const cudaError_t on_error = cudaDeviceSynchronize();
        if (off_error != cudaSuccess || on_error != cudaSuccess) {
            std::fprintf(stderr, "kernel failed (complex unary): %s\n",
                         cudaGetErrorString(off_error != cudaSuccess ? off_error : on_error));
            ok = false;
        }
    }
    if (ok) {
        off->resize(static_cast<std::size_t>(n) * kComplexUnaryColumns);
        on->resize(static_cast<std::size_t>(n) * kComplexUnaryColumns);
        ok = cudaMemcpy(off->data(), device_off, out_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(on->data(), device_on, out_bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    cudaFree(device_re);
    cudaFree(device_im);
    cudaFree(device_off);
    cudaFree(device_on);
    return ok;
}

bool run_complex_analytic_both(const std::vector<std::uint32_t>& re_bits,
                               const std::vector<std::uint32_t>& im_bits, std::vector<float>* off,
                               std::vector<float>* on) {
    const int n = static_cast<int>(re_bits.size());
    const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(float);
    const std::size_t out_bytes = bytes * kComplexAnalyticColumns;
    std::vector<float> re(n);
    std::vector<float> im(n);
    for (int i = 0; i < n; ++i) {
        re[static_cast<std::size_t>(i)] = bit_pattern_to_float(re_bits[static_cast<std::size_t>(i)]);
        im[static_cast<std::size_t>(i)] = bit_pattern_to_float(im_bits[static_cast<std::size_t>(i)]);
    }
    float* device_re = nullptr;
    float* device_im = nullptr;
    float* device_off = nullptr;
    float* device_on = nullptr;
    if (cudaMalloc(&device_re, bytes) != cudaSuccess || cudaMalloc(&device_im, bytes) != cudaSuccess ||
        cudaMalloc(&device_off, out_bytes) != cudaSuccess ||
        cudaMalloc(&device_on, out_bytes) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc failed (complex analytic)\n");
        cudaFree(device_re);
        cudaFree(device_im);
        cudaFree(device_off);
        cudaFree(device_on);
        return false;
    }
    bool ok = cudaMemcpy(device_re, re.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(device_im, im.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok) {
        run_ftz_off_complex_analytic(device_re, device_im, device_off, n);
        const cudaError_t off_error = cudaDeviceSynchronize();
        run_ftz_on_complex_analytic(device_re, device_im, device_on, n);
        const cudaError_t on_error = cudaDeviceSynchronize();
        if (off_error != cudaSuccess || on_error != cudaSuccess) {
            std::fprintf(stderr, "kernel failed (complex analytic): %s\n",
                         cudaGetErrorString(off_error != cudaSuccess ? off_error : on_error));
            ok = false;
        }
    }
    if (ok) {
        off->resize(static_cast<std::size_t>(n) * kComplexAnalyticColumns);
        on->resize(static_cast<std::size_t>(n) * kComplexAnalyticColumns);
        ok = cudaMemcpy(off->data(), device_off, out_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(on->data(), device_on, out_bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    cudaFree(device_re);
    cudaFree(device_im);
    cudaFree(device_off);
    cudaFree(device_on);
    return ok;
}

bool run_complex_binary_both(const std::vector<std::uint32_t>& ar_bits,
                             const std::vector<std::uint32_t>& ai_bits,
                             const std::vector<std::uint32_t>& br_bits,
                             const std::vector<std::uint32_t>& bi_bits, std::vector<float>* off,
                             std::vector<float>* on, std::vector<std::uint64_t>* raw_off,
                             std::vector<std::uint64_t>* raw_on) {
    const int n = static_cast<int>(ar_bits.size());
    const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(float);
    const std::size_t out_bytes = bytes * kComplexBinaryColumns;
    const std::size_t raw_bytes = static_cast<std::size_t>(n) * 2u * sizeof(std::uint64_t);
    std::vector<float> ar(n);
    std::vector<float> ai(n);
    std::vector<float> br(n);
    std::vector<float> bi(n);
    for (int i = 0; i < n; ++i) {
        const std::size_t at = static_cast<std::size_t>(i);
        ar[at] = bit_pattern_to_float(ar_bits[at]);
        ai[at] = bit_pattern_to_float(ai_bits[at]);
        br[at] = bit_pattern_to_float(br_bits[at]);
        bi[at] = bit_pattern_to_float(bi_bits[at]);
    }
    float* device_ar = nullptr;
    float* device_ai = nullptr;
    float* device_br = nullptr;
    float* device_bi = nullptr;
    float* device_off = nullptr;
    float* device_on = nullptr;
    std::uint64_t* device_raw_off = nullptr;
    std::uint64_t* device_raw_on = nullptr;
    const bool allocated =
        cudaMalloc(&device_ar, bytes) == cudaSuccess && cudaMalloc(&device_ai, bytes) == cudaSuccess &&
        cudaMalloc(&device_br, bytes) == cudaSuccess && cudaMalloc(&device_bi, bytes) == cudaSuccess &&
        cudaMalloc(&device_off, out_bytes) == cudaSuccess &&
        cudaMalloc(&device_on, out_bytes) == cudaSuccess &&
        cudaMalloc(&device_raw_off, raw_bytes) == cudaSuccess &&
        cudaMalloc(&device_raw_on, raw_bytes) == cudaSuccess;
    if (!allocated) {
        std::fprintf(stderr, "cudaMalloc failed (complex binary)\n");
        cudaFree(device_ar);
        cudaFree(device_ai);
        cudaFree(device_br);
        cudaFree(device_bi);
        cudaFree(device_off);
        cudaFree(device_on);
        cudaFree(device_raw_off);
        cudaFree(device_raw_on);
        return false;
    }
    bool ok = cudaMemcpy(device_ar, ar.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(device_ai, ai.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(device_br, br.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(device_bi, bi.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok) {
        run_ftz_off_complex_binary(device_ar, device_ai, device_br, device_bi, device_off,
                                   device_raw_off, n);
        const cudaError_t off_error = cudaDeviceSynchronize();
        run_ftz_on_complex_binary(device_ar, device_ai, device_br, device_bi, device_on,
                                  device_raw_on, n);
        const cudaError_t on_error = cudaDeviceSynchronize();
        if (off_error != cudaSuccess || on_error != cudaSuccess) {
            std::fprintf(stderr, "kernel failed (complex binary): %s\n",
                         cudaGetErrorString(off_error != cudaSuccess ? off_error : on_error));
            ok = false;
        }
    }
    if (ok) {
        off->resize(static_cast<std::size_t>(n) * kComplexBinaryColumns);
        on->resize(static_cast<std::size_t>(n) * kComplexBinaryColumns);
        raw_off->resize(static_cast<std::size_t>(n) * 2u);
        raw_on->resize(static_cast<std::size_t>(n) * 2u);
        ok = cudaMemcpy(off->data(), device_off, out_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(on->data(), device_on, out_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(raw_off->data(), device_raw_off, raw_bytes, cudaMemcpyDeviceToHost) ==
                 cudaSuccess &&
             cudaMemcpy(raw_on->data(), device_raw_on, raw_bytes, cudaMemcpyDeviceToHost) ==
                 cudaSuccess;
    }
    cudaFree(device_ar);
    cudaFree(device_ai);
    cudaFree(device_br);
    cudaFree(device_bi);
    cudaFree(device_off);
    cudaFree(device_on);
    cudaFree(device_raw_off);
    cudaFree(device_raw_on);
    return ok;
}

struct ComplexCheckStats {
    long long points = 0;
    long long off_mismatch = 0;
    long long host_mismatch = 0;
    long long bound_failures = 0;
    unsigned max_ulp = 0;
};

bool check_complex_file(const std::string& directory, const ComplexFileSpec& spec,
                        ComplexCheckStats* stats) {
    ulpgrad_reference::File file;
    std::string error;
    const std::string path = directory + "/" + spec.name + ".csv";
    if (!ulpgrad_reference::read(path, &file, &error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return false;
    }
    if (file.function != spec.name || file.arity != spec.arity || file.outputs != spec.outputs) {
        std::fprintf(stderr, "error: %s names %s with arity %d and %d outputs, expected %s %d %d\n",
                     path.c_str(), file.function.c_str(), file.arity, file.outputs, spec.name,
                     spec.arity, spec.outputs);
        return false;
    }
    for (int o = 0; o < spec.outputs; ++o) {
        const ulpgrad_reference::OutputType wanted =
            spec.exact != 0 ? ulpgrad_reference::OutputType::kBool
                            : ulpgrad_reference::OutputType::kBinary32;
        if (file.output_type(o) != wanted) {
            std::fprintf(stderr, "error: %s output %d has the wrong type\n", path.c_str(), o);
            return false;
        }
    }
    const int n = static_cast<int>(file.rows());
    std::vector<std::uint32_t> cols[4];
    for (int a = 0; a < spec.arity; ++a) {
        cols[a].resize(static_cast<std::size_t>(n));
        for (int row = 0; row < n; ++row) {
            cols[a][static_cast<std::size_t>(row)] =
                file.input(static_cast<std::size_t>(row), a);
        }
    }
    std::vector<float> off;
    std::vector<float> on;
    std::vector<std::uint64_t> raw_off;
    std::vector<std::uint64_t> raw_on;
    if (spec.arity == 2) {
        if (spec.analytic != 0) {
            if (!run_complex_analytic_both(cols[0], cols[1], &off, &on)) {
                return false;
            }
        } else if (!run_complex_unary_both(cols[0], cols[1], &off, &on)) {
            return false;
        }
    } else if (!run_complex_binary_both(cols[0], cols[1], cols[2], cols[3], &off, &on, &raw_off,
                                        &raw_on)) {
        return false;
    }
    for (int row = 0; row < n; ++row) {
        const std::size_t at = static_cast<std::size_t>(row);
        float host_float[kComplexHostColumns] = {};
        std::uint64_t host_raw[2] = {};
        bool argument_is_nan = false;
        for (int a = 0; a < spec.arity; ++a) {
            argument_is_nan = argument_is_nan || is_nan_bits(cols[a][at]);
        }
        if (spec.arity == 2) {
            if (spec.analytic != 0) {
                host_complex_analytic_point(bit_pattern_to_float(cols[0][at]),
                                            bit_pattern_to_float(cols[1][at]), host_float);
            } else {
                host_complex_unary_point(bit_pattern_to_float(cols[0][at]),
                                         bit_pattern_to_float(cols[1][at]), host_float);
            }
        } else {
            host_complex_binary_point(bit_pattern_to_float(cols[0][at]),
                                      bit_pattern_to_float(cols[1][at]),
                                      bit_pattern_to_float(cols[2][at]),
                                      bit_pattern_to_float(cols[3][at]), host_float, host_raw);
        }
        for (int o = 0; o < spec.outputs; ++o) {
            ++stats->points;
            if (spec.exact != 0) {
                const int col = spec.column[0];
                const std::uint64_t got_off = raw_off[static_cast<std::size_t>(col) * n + at];
                const std::uint64_t got_on = raw_on[static_cast<std::size_t>(col) * n + at];
                const std::uint64_t expected = file.output_raw(at, o);
                if (got_off != got_on) {
                    ++stats->off_mismatch;
                }
                if (host_raw[col] != got_on) {
                    ++stats->host_mismatch;
                }
                if (got_on != expected) {
                    ++stats->bound_failures;
                }
                continue;
            }
            const int col = spec.column[o];
            const std::uint32_t bits_off =
                float_to_bit_pattern(off[static_cast<std::size_t>(col) * n + at]);
            const std::uint32_t bits_on =
                float_to_bit_pattern(on[static_cast<std::size_t>(col) * n + at]);
            const std::uint32_t bits_host = float_to_bit_pattern(host_float[col]);
            const std::uint32_t expected = file.output(at, o);
            if (bits_off != bits_on) {
                ++stats->off_mismatch;
            }
            if (bits_host != bits_on) {
                ++stats->host_mismatch;
            }
            if (argument_is_nan || is_nan_bits(expected) || is_nan_bits(bits_on)) {
                if (bits_on != expected) {
                    ++stats->bound_failures;
                }
                continue;
            }
            const unsigned distance = ulp_distance(bit_pattern_to_float(bits_on),
                                                   bit_pattern_to_float(expected));
            if (distance > stats->max_ulp) {
                stats->max_ulp = distance;
            }
            if (distance > static_cast<unsigned>(spec.bounds[o])) {
                ++stats->bound_failures;
            }
        }
    }
    return true;
}

bool check_complex(const std::string& directory, long long* golden_points,
                   long long* golden_failures, long long* sweep_points,
                   long long* sweep_mismatches) {
    *golden_points = 0;
    *golden_failures = 0;
    *sweep_points = 0;
    *sweep_mismatches = 0;
    bool ok = true;
    std::printf("\n== complex: golden files (%d)\n", kComplexFileCount);
    std::printf("%-14s %9s %9s %9s %8s %7s  %s\n", "function", "points", "off!=on", "host!=on",
                "bound", "max_ulp", "result");
    for (int f = 0; f < kComplexFileCount; ++f) {
        ComplexCheckStats stats;
        if (!check_complex_file(directory, kComplexFiles[f], &stats)) {
            return false;
        }
        const bool row_ok = stats.off_mismatch == 0 && stats.host_mismatch == 0 &&
                            stats.bound_failures == 0;
        ok = ok && row_ok;
        *golden_points += stats.points;
        *golden_failures += stats.off_mismatch + stats.host_mismatch + stats.bound_failures;
        std::printf("%-14s %9lld %9lld %9lld %8lld %7u  %s\n", kComplexFiles[f].name, stats.points,
                    stats.off_mismatch, stats.host_mismatch, stats.bound_failures, stats.max_ulp,
                    row_ok ? "ok" : "FAIL");
    }

    const std::size_t kPositive = 0x007FFFFFu;
    const std::size_t kSubnormalCount = 2 * kPositive + 2;
    constexpr int kChunk = 1 << 21;
    std::vector<std::uint32_t> chunk;
    chunk.reserve(kChunk);
    std::vector<std::uint32_t> ones;
    std::vector<std::uint32_t> twos;
    std::vector<std::uint32_t> halfs;
    std::vector<float> off;
    std::vector<float> on;
    std::vector<std::uint64_t> raw_off;
    std::vector<std::uint64_t> raw_on;
    std::size_t index = 0;
    int chunks = 0;
    while (index < kSubnormalCount) {
        chunk.clear();
        while (index < kSubnormalCount && static_cast<int>(chunk.size()) < kChunk) {
            const std::size_t k = index++;
            if (k < kPositive) {
                chunk.push_back(static_cast<std::uint32_t>(k + 1));
            } else if (k < 2 * kPositive) {
                chunk.push_back(0x80000000u | static_cast<std::uint32_t>(k - kPositive + 1));
            } else if (k == 2 * kPositive) {
                chunk.push_back(0x00000000u);
            } else {
                chunk.push_back(0x80000000u);
            }
        }
        const int count = static_cast<int>(chunk.size());
        ones.assign(static_cast<std::size_t>(count), 0x3F800000u);
        twos.assign(static_cast<std::size_t>(count), 0x40000000u);
        halfs.assign(static_cast<std::size_t>(count), 0x3F000000u);
        for (int placement = 0; placement < 2; ++placement) {
            const std::vector<std::uint32_t>& re_in = placement == 0 ? chunk : ones;
            const std::vector<std::uint32_t>& im_in = placement == 0 ? ones : chunk;
            if (!run_complex_unary_both(re_in, im_in, &off, &on)) {
                return false;
            }
            *sweep_points += count;
            for (std::size_t i = 0; i < off.size(); ++i) {
                if (float_to_bit_pattern(off[i]) != float_to_bit_pattern(on[i])) {
                    ++(*sweep_mismatches);
                }
            }
        }
        for (int placement = 0; placement < 4; ++placement) {
            const std::vector<std::uint32_t>& ar = placement == 0 ? chunk : ones;
            const std::vector<std::uint32_t>& ai = placement == 1 ? chunk : ones;
            const std::vector<std::uint32_t>& br =
                placement == 2 ? chunk : (placement == 3 ? halfs : twos);
            const std::vector<std::uint32_t>& bi = placement == 3 ? chunk : halfs;
            if (!run_complex_binary_both(ar, ai, br, bi, &off, &on, &raw_off, &raw_on)) {
                return false;
            }
            *sweep_points += count;
            for (std::size_t i = 0; i < off.size(); ++i) {
                if (float_to_bit_pattern(off[i]) != float_to_bit_pattern(on[i])) {
                    ++(*sweep_mismatches);
                }
            }
            for (std::size_t i = 0; i < raw_off.size(); ++i) {
                if (raw_off[i] != raw_on[i]) {
                    ++(*sweep_mismatches);
                }
            }
        }
        ++chunks;
    }
    // The C2-C4 unary block has forty output columns; a smaller chunk keeps the
    // buffers inside the memory of a small device.
    constexpr int kAnalyticChunk = 1 << 18;
    std::size_t analytic_index = 0;
    int analytic_chunks = 0;
    while (analytic_index < kSubnormalCount) {
        chunk.clear();
        while (analytic_index < kSubnormalCount &&
               static_cast<int>(chunk.size()) < kAnalyticChunk) {
            const std::size_t k = analytic_index++;
            if (k < kPositive) {
                chunk.push_back(static_cast<std::uint32_t>(k + 1));
            } else if (k < 2 * kPositive) {
                chunk.push_back(0x80000000u | static_cast<std::uint32_t>(k - kPositive + 1));
            } else if (k == 2 * kPositive) {
                chunk.push_back(0x00000000u);
            } else {
                chunk.push_back(0x80000000u);
            }
        }
        const int count = static_cast<int>(chunk.size());
        ones.assign(static_cast<std::size_t>(count), 0x3F800000u);
        for (int placement = 0; placement < 2; ++placement) {
            const std::vector<std::uint32_t>& re_in = placement == 0 ? chunk : ones;
            const std::vector<std::uint32_t>& im_in = placement == 0 ? ones : chunk;
            if (!run_complex_analytic_both(re_in, im_in, &off, &on)) {
                return false;
            }
            *sweep_points += count;
            for (std::size_t i = 0; i < off.size(); ++i) {
                if (float_to_bit_pattern(off[i]) != float_to_bit_pattern(on[i])) {
                    ++(*sweep_mismatches);
                }
            }
        }
        ++analytic_chunks;
    }
    std::printf("%-14s %9lld %9lld %9s %9s %7s  %s\n", "complex sweep", *sweep_points,
                *sweep_mismatches, "", "", "", *sweep_mismatches == 0 && ok ? "ok" : "FAIL");
    std::printf("complex: %d golden files (%lld points), subnormal placements %d + %d chunks\n",
                kComplexFileCount, *golden_points, chunks, analytic_chunks);
    return ok && *sweep_mismatches == 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <reference-dir>\n", argv[0]);
        return 1;
    }
    const std::string directory = argv[1];

    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::printf("[ SKIPPED ] no CUDA device available\n");
        return 77;
    }

    // One reference file per function, and the union of their inputs as the
    // sample every function runs on, as in the device check.
    std::vector<ulpgrad_reference::File> files(kFunctionCount);
    std::vector<int> offset(kFunctionCount, 0);
    std::vector<int> count(kFunctionCount, 0);
    std::vector<std::uint32_t> union_inputs;
    for (int f = 0; f < kFunctionCount; ++f) {
        const std::string path = directory + "/" + kFunctions[f].name + ".csv";
        std::string error;
        if (!ulpgrad_reference::read(path, &files[f], &error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
        // This check compares two compilations on one argument at a time: the
        // sweep is every subnormal argument, and a second argument would need a
        // grid. The output count is free: `sincos` is two columns.
        if (files[f].arity != 1) {
            std::fprintf(stderr,
                         "error: %s declares arity %d, this check compares one argument\n",
                         path.c_str(), files[f].arity);
            return 1;
        }
        if (files[f].outputs != kFunctions[f].outputs) {
            std::fprintf(stderr, "error: %s declares %d outputs, the table says %d\n",
                         path.c_str(), files[f].outputs, kFunctions[f].outputs);
            return 1;
        }
        offset[f] = static_cast<int>(union_inputs.size());
        count[f] = static_cast<int>(files[f].rows());
        for (std::size_t row = 0; row < files[f].rows(); ++row) {
            union_inputs.push_back(files[f].input(row, 0));
        }
    }
    const int union_size = static_cast<int>(union_inputs.size());
    std::printf("reference: %s, %d points in %d golden files\n", directory.c_str(), union_size,
                kFunctionCount);

    DeviceBuffers buffers;
    std::vector<float> off;
    std::vector<float> on;
    if (!run_both(&buffers, union_inputs, &off, &on)) {
        return 1;
    }

    // Host half: the same TU family, compiled by GCC with the consumer flags.
    std::vector<Stats> golden(kFunctionCount * kSlotOutputs);
    std::vector<Stats> host_parity(kFunctionCount * kSlotOutputs);
    for (int f = 0; f < kFunctionCount; ++f) {
        for (int i = 0; i < union_size; ++i) {
            const std::uint32_t in_bits = union_inputs[i];
            float host_results[kSlotOutputs] = {};
            kFunctions[f].evaluate(bit_pattern_to_float(in_bits), host_results);
            for (int o = 0; o < kFunctions[f].outputs; ++o) {
                const std::size_t at = column(f, o, union_size, i);
                const std::uint32_t host_bits = float_to_bit_pattern(host_results[o]);
                const std::uint32_t off_bits = float_to_bit_pattern(off[at]);
                const std::uint32_t on_bits = float_to_bit_pattern(on[at]);
                Stats& stats = golden[static_cast<std::size_t>(f) * kSlotOutputs + o];
                account(&stats, in_bits, off_bits, on_bits);
                Stats& parity = host_parity[static_cast<std::size_t>(f) * kSlotOutputs + o];
                ++parity.points;
                if (host_bits != on_bits) {
                    ++parity.mismatches;
                }
            }
        }
    }

    // Bound per function and output under -ftz=true, against its own golden file.
    std::vector<unsigned> bound_ulp(kFunctionCount * kSlotOutputs, 0);
    std::vector<long long> bound_failures(kFunctionCount * kSlotOutputs, 0);
    std::vector<std::uint32_t> bound_worst(kFunctionCount * kSlotOutputs, 0);
    for (int f = 0; f < kFunctionCount; ++f) {
        for (int o = 0; o < kFunctions[f].outputs; ++o) {
            const std::size_t slot = static_cast<std::size_t>(f) * kSlotOutputs + o;
            for (int i = 0; i < count[f]; ++i) {
                const std::uint32_t in_bits = union_inputs[offset[f] + i];
                const std::uint32_t expected = files[f].output(static_cast<std::size_t>(i), o);
                const std::uint32_t got = float_to_bit_pattern(
                    on[column(f, o, union_size, offset[f] + i)]);
                if (is_nan_bits(in_bits) || is_nan_bits(expected)) {
                    if (got != expected) {
                        ++bound_failures[slot];
                    }
                    continue;
                }
                const unsigned distance =
                    ulp_distance(bit_pattern_to_float(got), bit_pattern_to_float(expected));
                if (distance > bound_ulp[slot]) {
                    bound_ulp[slot] = distance;
                    bound_worst[slot] = in_bits;
                }
                if (distance > static_cast<unsigned>(kFunctions[f].bounds[o])) {
                    ++bound_failures[slot];
                }
            }
        }
    }

    std::printf("\n== golden sample, union of the %d files: %d points per function\n",
                kFunctionCount, union_size);
    std::printf("%-10s %7s %9s %9s %8s %8s %8s %6s %8s %8s  %-10s %-10s\n", "function", "points",
                "off!=on", "in_sub", "out_sub", "other", "host!=on", "bound", "max_ulp",
                "fails", "max_delta", "worst_x");

    int total_mismatch = 0;
    int total_bound_failures = 0;
    int total_host_mismatch = 0;
    for (int f = 0; f < kFunctionCount; ++f) {
        for (int o = 0; o < kFunctions[f].outputs; ++o) {
            const std::size_t slot = static_cast<std::size_t>(f) * kSlotOutputs + o;
            const Stats& s = golden[slot];
            total_mismatch += static_cast<int>(s.mismatches);
            total_bound_failures += static_cast<int>(bound_failures[slot]);
            total_host_mismatch += static_cast<int>(host_parity[slot].mismatches);
            const bool bound_ok = bound_failures[slot] == 0;
            std::printf("%-10s %7lld %9lld %9lld %8lld %8lld %8lld %6s %8u %8lld  %-10u 0x%08X%s\n",
                        label_of(kFunctions[f], o).c_str(), s.points, s.mismatches, s.in_sub,
                        s.out_sub, s.other, host_parity[slot].mismatches, bound_ok ? "ok" : "FAIL",
                        bound_ulp[slot], bound_failures[slot], s.max_delta, s.worst_input,
                        bound_ok ? "" : "  (bound check failed)");
            int printed = 0;
            for (int i = 0; i < union_size && printed < 5; ++i) {
                const std::uint32_t in_bits = union_inputs[i];
                const std::uint32_t off_bits =
                    float_to_bit_pattern(off[column(f, o, union_size, i)]);
                const std::uint32_t on_bits =
                    float_to_bit_pattern(on[column(f, o, union_size, i)]);
                if (off_bits == on_bits || is_subnormal_bits(in_bits)) {
                    continue;
                }
                std::printf("    example %-8s x=0x%08X off=0x%08X on=0x%08X  out_sub=%d\n",
                            label_of(kFunctions[f], o).c_str(), in_bits, off_bits, on_bits,
                            is_subnormal_bits(off_bits) ? 1 : 0);
                ++printed;
            }
        }
    }
    std::printf("golden: %d mismatching points between -ftz=false and -ftz=true\n",
                total_mismatch);

    // The sweep: every float32 subnormal argument, both signs, plus the zeros.
    constexpr int kChunk = 1 << 21;
    const std::size_t kPositive = 0x007FFFFFu;  // +2^-149 .. largest subnormal
    const std::size_t kSubnormalCount = 2 * kPositive + 2;
    std::printf("\n== subnormal sweep: %zu arguments (every subnormal, both signs, +-0)\n",
                kSubnormalCount);

    std::vector<Stats> sweep(kFunctionCount * kSlotOutputs);
    TypedStats typed_sweep[kTypedFunctionCount];
    std::vector<std::uint32_t> chunk_inputs;
    chunk_inputs.reserve(kChunk);
    std::uint64_t typed_sweep_mismatch = 0;
    std::size_t index = 0;
    int chunks = 0;
    while (index < kSubnormalCount) {
        chunk_inputs.clear();
        while (index < kSubnormalCount && static_cast<int>(chunk_inputs.size()) < kChunk) {
            const std::size_t k = index++;
            std::uint32_t bits = 0;
            if (k < kPositive) {
                bits = static_cast<std::uint32_t>(k + 1);
            } else if (k < 2 * kPositive) {
                bits = 0x80000000u | static_cast<std::uint32_t>(k - kPositive + 1);
            } else if (k == 2 * kPositive) {
                bits = 0x00000000u;
            } else {
                bits = 0x80000000u;
            }
            chunk_inputs.push_back(bits);
        }
        std::vector<float> chunk_off;
        std::vector<float> chunk_on;
        if (!run_both(&buffers, chunk_inputs, &chunk_off, &chunk_on)) {
            return 1;
        }
        const int n = static_cast<int>(chunk_inputs.size());
        for (int f = 0; f < kFunctionCount; ++f) {
            for (int o = 0; o < kFunctions[f].outputs; ++o) {
                Stats& stats = sweep[static_cast<std::size_t>(f) * kSlotOutputs + o];
                for (int i = 0; i < n; ++i) {
                    account(&stats, chunk_inputs[i],
                            float_to_bit_pattern(chunk_off[column(f, o, n, i)]),
                            float_to_bit_pattern(chunk_on[column(f, o, n, i)]));
                }
            }
        }
        std::vector<std::uint64_t> typed_off;
        std::vector<std::uint64_t> typed_on;
        if (!run_typed_both(chunk_inputs, &typed_off, &typed_on)) {
            return 1;
        }
        for (int p = 0; p < kTypedFunctionCount; ++p) {
            TypedStats& stats = typed_sweep[p];
            for (int i = 0; i < n; ++i) {
                const std::size_t at = static_cast<std::size_t>(p) * n + i;
                ++stats.points;
                if (typed_off[at] != typed_on[at]) {
                    ++stats.mismatches;
                    ++typed_sweep_mismatch;
                }
            }
        }
        ++chunks;
    }

    std::printf("%-10s %9s %9s %9s %8s %8s %8s  %-10s %-10s %-10s\n", "function", "points",
                "off!=on", "in_sub", "out_sub", "other", "max_delta", "worst_x", "worst_off",
                "worst_on");
    int sweep_mismatch = 0;
    for (int f = 0; f < kFunctionCount; ++f) {
        for (int o = 0; o < kFunctions[f].outputs; ++o) {
            const Stats& s = sweep[static_cast<std::size_t>(f) * kSlotOutputs + o];
            sweep_mismatch += static_cast<int>(s.mismatches);
            std::printf("%-10s %9lld %9lld %9lld %8lld %8lld %8u  0x%08X 0x%08X 0x%08X\n",
                        label_of(kFunctions[f], o).c_str(), s.points, s.mismatches, s.in_sub,
                        s.out_sub, s.other, s.max_delta, s.worst_input, s.worst_off, s.worst_on);
        }
    }
    std::printf("sweep: %d mismatching points between -ftz=false and -ftz=true, %d chunks\n",
                sweep_mismatch, chunks);
    std::printf("\ntyped unary sweep: %llu mismatching points across %d typed outputs\n",
                static_cast<unsigned long long>(typed_sweep_mismatch), kTypedFunctionCount);
    for (int p = 0; p < kTypedFunctionCount; ++p) {
        std::printf("%-10s %9lld %9lld\n", kTypedFunctions[p].name, typed_sweep[p].points,
                    typed_sweep[p].mismatches);
    }

    const bool atan2_ok = check_pair(directory, {"atan2", ulpgrad::atan2_max_ulp, &ulpgrad::atan2,
                                                 &run_ftz_off_atan2, &run_ftz_on_atan2});
    const bool hypot_ok = check_pair(directory, {"hypot", ulpgrad::hypot_max_ulp, &ulpgrad::hypot,
                                                 &run_ftz_off_hypot, &run_ftz_on_hypot});
    const bool pow_ok = check_pair(directory, {"pow", ulpgrad::pow_max_ulp, &ulpgrad::pow,
                                               &run_ftz_off_pow, &run_ftz_on_pow});
    const bool fmod_ok = check_pair(directory, {"fmod", ulpgrad::fmod_max_ulp, &ulpgrad::fmod,
                                                &run_ftz_off_fmod, &run_ftz_on_fmod});
    const bool remainder_ok = check_pair(
        directory, {"remainder", ulpgrad::remainder_max_ulp, &ulpgrad::remainder,
                    &run_ftz_off_remainder, &run_ftz_on_remainder});
    const bool copysign_ok = check_pair(
        directory, {"copysign", ulpgrad::copysign_max_ulp, &ulpgrad::copysign,
                    &run_ftz_off_copysign, &run_ftz_on_copysign});
    const bool min_ok = check_pair(
        directory, {"min", ulpgrad::min_max_ulp, &ulpgrad::min,
                    &run_ftz_off_min, &run_ftz_on_min});
    const bool max_ok = check_pair(
        directory, {"max", ulpgrad::max_max_ulp, &ulpgrad::max,
                    &run_ftz_off_max, &run_ftz_on_max});
    const bool fma_ok = check_fma(directory, "fma", ulpgrad::fma_max_ulp, &ulpgrad::fma,
                                  &run_ftz_off_fma, &run_ftz_on_fma);
    long long complex_golden_points = 0;
    long long complex_golden_failures = 0;
    long long complex_sweep_points = 0;
    long long complex_sweep_mismatches = 0;
    const bool complex_ok = check_complex(directory, &complex_golden_points,
                                          &complex_golden_failures, &complex_sweep_points,
                                          &complex_sweep_mismatches);

    TypedStats typed_golden[kTypedFunctionCount];
    bool typed_ok = true;
    for (int p = 0; p < kTypedFunctionCount; ++p) {
        if (!check_typed(directory, p, kTypedFunctions[p], &typed_golden[p])) {
            return 1;
        }
        typed_ok = typed_ok && typed_golden[p].mismatches == 0 &&
                   typed_golden[p].host_mismatches == 0 && typed_golden[p].bound_failures == 0;
    }
    std::printf("\n== typed unary: golden files (isnan, isinf, isfinite, lround, llround)\n");
    long long typed_golden_mismatches = 0;
    long long typed_golden_host = 0;
    long long typed_golden_bound = 0;
    for (int p = 0; p < kTypedFunctionCount; ++p) {
        const TypedStats& stats = typed_golden[p];
        typed_golden_mismatches += stats.mismatches;
        typed_golden_host += stats.host_mismatches;
        typed_golden_bound += stats.bound_failures;
        const bool row_ok = stats.mismatches == 0 && stats.host_mismatches == 0 &&
                            stats.bound_failures == 0;
        std::printf("%-10s %9lld %9lld %9lld %9lld  %s\n", kTypedFunctions[p].name, stats.points,
                    stats.mismatches, stats.host_mismatches, stats.bound_failures,
                    row_ok ? "ok" : "FAIL");
    }

    std::printf("\nTotals: %d golden + %d sweep mismatching points, %d host mismatches, "
                "%d points outside the bound, atan2 %s, hypot %s, pow %s, fmod %s, remainder %s, "
                "fma %s, copysign %s, min %s, max %s, typed %s (golden %lld, sweep %llu), "
                "complex %s (golden %lld pts/%lld failures, sweep %lld inputs/%lld)\n",
                total_mismatch, sweep_mismatch, total_host_mismatch, total_bound_failures,
                atan2_ok ? "ok" : "FAIL", hypot_ok ? "ok" : "FAIL", pow_ok ? "ok" : "FAIL",
                fmod_ok ? "ok" : "FAIL", remainder_ok ? "ok" : "FAIL", fma_ok ? "ok" : "FAIL",
                copysign_ok ? "ok" : "FAIL", min_ok ? "ok" : "FAIL", max_ok ? "ok" : "FAIL",
                typed_ok ? "ok" : "FAIL", typed_golden_mismatches,
                static_cast<unsigned long long>(typed_sweep_mismatch),
                complex_ok ? "ok" : "FAIL", complex_golden_points, complex_golden_failures,
                complex_sweep_points, complex_sweep_mismatches);
    const bool pass = total_mismatch == 0 && sweep_mismatch == 0 && total_host_mismatch == 0 &&
                      total_bound_failures == 0 && atan2_ok && hypot_ok && pow_ok && fmod_ok &&
                      remainder_ok && fma_ok && copysign_ok && min_ok && max_ok && typed_ok &&
                      typed_golden_host == 0 && typed_golden_bound == 0 &&
                      typed_sweep_mismatch == 0 && complex_ok && complex_sweep_mismatches == 0;
    std::printf("%s: -ftz=true and -ftz=false agree and every bound holds\n",
                pass ? "PASS" : "FAIL");
    buffers.release();
    return pass ? 0 : 1;
}
