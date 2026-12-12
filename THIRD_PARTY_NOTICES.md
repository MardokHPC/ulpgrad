# Third-party notices

ulpgrad is MIT (see [LICENSE](LICENSE)). The components below are used to build, test or
generate what the repository ships. None of them is a dependency of the library at link
time, and none is copied into `include/ulpgrad/`.

## GoogleTest 1.15.2

- Licence: BSD-3-Clause, Copyright Google Inc.
- Used by: the host test suites, fetched by `FetchContent` from the upstream 1.15.2 tag.
- Not redistributed: test-only, `INSTALL_GTEST` is off and the install tree does not hold it.

## alpaka f008697

- Licence: MPL-2.0, Copyright the alpaka-group.
- Used by: the opt-in example in `examples/alpaka/`, fetched by `FetchContent` at that commit.
- Not redistributed: `EXCLUDE_FROM_ALL` keeps it out of the install tree, and no file under `include/ulpgrad/` holds alpaka code.

## oneTBB

- Licence: Apache-2.0, Copyright Intel Corporation.
- Used by: the optional `cpuTbbBlocks` executor of the alpaka example, off by default.
- Not redistributed: linked from the consumer's own installation, never copied into this tree.

## OpenMP runtime

- Licence: the OpenMP runtime of the host compiler toolchain (libgomp, or the MSVC one).
- Used by: the optional `cpuOmpBlocks` executor of the alpaka example, off by default.
- Not redistributed: it is a compiler runtime, provided by the consumer's toolchain.

## CUDA toolkit

- Licence: the NVIDIA CUDA Toolkit EULA.
- Used by: the device tests and the benchmark, compiled by `nvcc` against the consumer's toolkit.
- Not redistributed: no CUDA header, library or binary is in this repository.

## mpmath and numpy

- Licence: BSD-3-Clause, Copyright the mpmath and NumPy developers.
- Used by: the scripts in `experiments/` that write the golden reference and the coefficients.
- Not redistributed: they run on the maintainer's machine, and no shipped file contains either library.
