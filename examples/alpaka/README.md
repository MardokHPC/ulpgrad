# alpaka example

A kernel that calls `ulpgrad::exp` and `ulpgrad::log` under alpaka 3, next to `alpaka::math`'s own
answers, and prints the bit pattern of both. It also exercises the adapter in
`include/ulpgrad/alpaka/math_impl.h` inside the kernel — the adapter defines all 39 `float` functor
specializations (`Exp`, `Log`, `Log2`, `Rsqrt`, `Sqrt`, `Cbrt`, `Tanh`, `Sinh`, `Cosh`, `Asinh`,
`Acosh`, `Atanh`, `Erf`, `Sin`, `Cos`, `SinCos`, `Tan`, `Atan`, `Atan2`, `Asin`, `Acos`, `Log10`,
`Pow`, `Fmod`, `Remainder`, `Fma`, `Abs`, `Copysign`, `Isnan`, `Isinf`, `Isfinite`, `Ceil`, `Floor`,
`Trunc`, `Round`, `Lround`, `Llround`, `Min`, `Max`), and the kernel
wires 35 of them against the direct call through 37 wiring counters — including two ADL probes on a
class-typed argument.

`include/ulpgrad/alpaka/math_impl_fp64.h` is the opt-in double half, a separate header so
`math_impl.h` stays the float one: the same 39 functors specialized for `double`, each dispatching
to `ulpgrad::fp64::*`. A second kernel in the same example wires all 39 of them against the direct
call through 39 more counters, so the run prints 76 wiring checks (37 float, 39 fp64).

```bat
run.bat cpu     rem host-only build, no CUDA language
run.bat cuda    rem the same binary compiled with the CUDA backend, then run on the GPU
```

Both scripts build into `build-cpu` and `build-cuda` and install nothing. alpaka is fetched at the
commit pinned in `CMakeLists.txt`; the first configure downloads a 2.4 MB archive.

On Windows both fail inside alpaka, which has no Windows support at that commit. The configuration was
measured on WSL2 Ubuntu, where it builds and runs; the commands, the versions and the output are in
[`docs/alpaka.md`](../../docs/alpaka.md), together with the mechanism, what the example proves and what
it does not.
