# alpaka example

A kernel that calls `ulpgrad::exp` and `ulpgrad::log` under alpaka 3, next to `alpaka::math`'s own
answers, and prints the bit pattern of both. It also exercises the adapter in
`include/ulpgrad/alpaka/math_impl.h` inside the kernel — the adapter defines all 39 `float` functor
specializations (`Exp`, `Log`, `Log2`, `Rsqrt`, `Sqrt`, `Cbrt`, `Tanh`, `Sinh`, `Cosh`, `Asinh`,
`Acosh`, `Atanh`, `Erf`, `Sin`, `Cos`, `SinCos`, `Tan`, `Atan`, `Atan2`, `Asin`, `Acos`, `Log10`,
`Pow`, `Fmod`, `Remainder`, `Fma`, `Abs`, `Copysign`, `Isnan`, `Isinf`, `Isfinite`, `Ceil`, `Floor`,
`Trunc`, `Round`, `Lround`, `Llround`, `Min`, `Max`), and the kernel
wires all 39 of them against the direct call through 39 functor counters plus two ADL probes on a
class-typed argument — 41 of the 126 wiring counters.

`include/ulpgrad/alpaka/math_impl_fp64.h` is the opt-in double half, a separate header so
`math_impl.h` stays the float one: the same 39 functors specialized for `double`, each dispatching
to `ulpgrad::fp64::*`, plus the 20 mixed float/double forms (`Atan2`, `Pow`, `Fmod`, `Remainder`,
`Copysign`, `Min`, `Max` in both orders and the six mixed `Fma` triples) promoted to double. A second
kernel in the same example wires all 39 double specializations against the direct call through 39
more counters.

`include/ulpgrad/alpaka/math_impl_complex.h` is the opt-in complex half: the 23 functors
`alpaka::math::Complex` lists (`Abs`, `Acos`, `Acosh`, `Arg`, `Asin`, `Asinh`, `Atan`, `Atanh`,
`Conj`, `Cos`, `Cosh`, `Exp`, `Log`, `Log2`, `Log10`, `Pow`, `Rsqrt`, `Sin`, `Sinh`, `SinCos`,
`Sqrt`, `Tan`, `Tanh`) specialized for `ulpgrad::complex` on the same `MathImpl` tag, each
dispatching to `ulpgrad::*`; `Arg` and `Conj` are included, `Pow` claims `(complex, complex)`,
`(complex, float)` and `(float, complex)`, and `alpaka::math::Complex` is not used or specialized.
A third kernel in the same example wires all 23 of them against the direct calls through 23 more
counters.

`include/ulpgrad/alpaka/math_impl_fp64_complex.h` is the opt-in fp64 complex half: the same 23
functors specialized for `ulpgrad::fp64::complex` on the same `MathImpl` tag, each dispatching to
`ulpgrad::fp64::*`, plus the double and cross-precision mixed `Pow` forms promoted to double;
`Abs` and `Arg` return `double`, `SinCos` writes both outputs, and `alpaka::math::Complex` is not
used or specialized. A fourth kernel in the same example wires all 23 of them against the direct
calls through 23 more counters.

The run of `ulpgrad_alpaka_example` prints 126 wiring checks (41 float, 39 fp64, 23 complex, 23
fp64 complex), 8/8 each on the CPU and CUDA backends: its 124 specializations (39 float, 39
double, 23 complex, 23 fp64 complex) wired one by one plus the 2 ADL probes. `ulpgrad_alpaka_extras`
prints 88 more counters (58 SIMD, 20 mixed real, 10 mixed complex `Pow`) for the SIMD and
mixed-type headers, 8/8 each, so the 212 specializations are wired one by one across the two
targets: `math_impl_simd.h` and `math_impl_fp64_simd.h` add the 29 unary functors of
`alpaka/simd/math.hpp` for `alpaka::Simd<float, W, S>` and `alpaka::Simd<double, W, S>`, checked
lane by lane with the default and `EmuSimd` storage. `ulpgrad_alpaka_switch` is a separate
translation unit (its own executable) that includes `ulpgrad/alpaka/use.h` before any alpaka
header and checks representative calls of all six argument categories through normal
`alpaka::math::*` functions (8 groups, 114 checks per point, 8 points, 912/912); a program that
includes `use.h` must include it in every translation unit, because mixing translation units with
and without the switch violates the ODR on the `alpaka::math::*` instantiations.
`ulpgrad_alpaka_all_functions` compares all forty-seven float32 scalar functions (forty-eight
outputs) bit for bit across every enabled CPU executor; the complex layer is not part of that
target.

```bat
run.bat cpu     rem host-only build, no CUDA language
run.bat cuda    rem the same binaries compiled with the CUDA backend, then run on the GPU
```

Both scripts build into `build-cpu` and `build-cuda` and install nothing. alpaka is fetched at the
commit pinned in `CMakeLists.txt`; the first configure downloads a 2.4 MB archive.

Two more options are off by default, turn the CUDA backend off when enabled and cannot both be
`ON`: `-DULPGRAD_ALPAKA_EXAMPLE_WITH_ONEAPI=ON` needs `-DCMAKE_CXX_COMPILER=icpx` (oneAPI 2026.0.0,
measured compile-only: the four objects compile in 146 s with `-j4`, `-fno-fast-math` and
`-Werror`, and the device link through `opencl-aot` did not finish in 420 s) and
`-DULPGRAD_ALPAKA_EXAMPLE_WITH_HIP=ON` needs ROCm (`-DCMAKE_PREFIX_PATH=/opt/rocm
-DCMAKE_HIP_ARCHITECTURES=gfx906 -DGPU_TARGETS=gfx906`; ROCm 6.4.2, four targets compile and link
in 154 s sequential, 107 s with `-Werror`). Neither ran on a device: no AMD or Intel GPU here, no
bound claimed on them. The icpx limits and the numbers are in
[`docs/portability.md`](../../docs/portability.md#hip-and-sycl-compile-only) and
[`docs/alpaka.md`](../../docs/alpaka.md#oneapi-and-hip-compile-only).

On Windows both fail inside alpaka, which has no Windows support at that commit. The configuration was
measured on WSL2 Ubuntu, where it builds and runs; the commands, the versions and the output are in
[`docs/alpaka.md`](../../docs/alpaka.md), together with the mechanism, what the example proves and what
it does not.
