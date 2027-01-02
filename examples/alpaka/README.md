# alpaka example

A kernel that calls `ulpgrad::exp` and `ulpgrad::log` under alpaka 3, next to `alpaka::math`'s own
answers, and prints the bit pattern of both. It also exercises the adapter headers under
`include/ulpgrad/alpaka/` inside the kernels: the four targets wire all 212 specialisations
against the direct calls (126 counters in `ulpgrad_alpaka_example`, 88 in
`ulpgrad_alpaka_extras`), `ulpgrad_alpaka_switch` routes representative calls through
`ulpgrad/alpaka/use.h` (8 groups, 114 checks per point, 8 points, 912/912) and
`ulpgrad_alpaka_all_functions` compares all forty-seven float32 scalar functions (forty-eight
outputs) bit for bit across every enabled CPU executor. The headers, the functor tables, the pin
and the measured output are in [`docs/alpaka.md`](../../docs/alpaka.md).

```bat
run.bat cpu     rem host-only build, no CUDA language
run.bat cuda    rem the same binaries compiled with the CUDA backend, then run on the GPU
```

Both scripts build into `build-cpu` and `build-cuda` and install nothing. alpaka is fetched at the
commit pinned in `CMakeLists.txt`; the first configure downloads the archive.

Two more options are off by default, turn the CUDA backend off when enabled and cannot both be
`ON`: `-DULPGRAD_ALPAKA_EXAMPLE_WITH_ONEAPI=ON` needs `-DCMAKE_CXX_COMPILER=icpx` and
`-DULPGRAD_ALPAKA_EXAMPLE_WITH_HIP=ON` needs ROCm; neither ran on a device (no AMD or Intel GPU),
so no bound is claimed on them. The limits and the measured numbers are in
[`docs/portability.md`](../../docs/portability.md#hip-and-sycl-compile-only) and
[`docs/alpaka.md`](../../docs/alpaka.md#oneapi-and-hip-compile-only).

On Windows both fail inside alpaka, which has no Windows support at that commit. The configuration
was measured on WSL2 Ubuntu, where it builds and runs; the commands, the versions and the output
are in [`docs/alpaka.md`](../../docs/alpaka.md), together with the mechanism, what the example
proves and what it does not.
