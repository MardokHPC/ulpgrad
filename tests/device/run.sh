#!/bin/bash
# Device-side checks on Linux and WSL: the counterpart of run.bat.
#
#   tests/device/run.sh [--ftz] [reference-dir]
#
#   (no flag)  exp_smoke: host against device, bit for bit, on every point of
#              the committed golden files, plus the declared bound on the device;
#              then harness_selfcheck: the same driver on a two-argument,
#              two-output function, a three-argument function and a typed
#              bool/int64 fixture with its mutation control; then the fp64 line
#              (fifty-two scalar/C1 binary64 functions) and its typed fixture with its
#              own mutation control, plus the twenty complex analytic binary64
#              functions in fp64_complex_smoke (72 fp64 slots across two TUs).
#   --ftz      ftz_check: the same headers compiled -ftz=false and -ftz=true in
#              one process, compared bit for bit on the golden sample and on
#              every float32 subnormal argument, with the bound checked under
#              -ftz=true.
#
# The host half is compiled with the flags the consumer uses, because that is
# the pair the parity claim is about:
#   -O3 -march=native -ffp-contract=off
#
# Exit code 0 pass, 1 failure, 77 no device (the caller treats it as skipped).
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
out="$repo/build/device"
mkdir -p "$out"

mode="plain"
if [[ "${1:-}" == "--ftz" ]]; then
    mode="ftz"
    shift
fi
reference="${1:-$repo/data/reference}"

# tools/ is on the include path because the golden-file reader lives there and is
# the same header the host tools use.
nvcc_base=(-arch=sm_75 -std=c++17 -O2 "-I${repo}/include" "-I${repo}/tools")
host_flags="-O3 -march=native -ffp-contract=off"

if [[ "$mode" == "plain" ]]; then
    nvcc "${nvcc_base[@]}" --compiler-options "$host_flags" -o "$out/exp_smoke" \
        "$here/exp_smoke.cu"
    rc=0
    "$out/exp_smoke" "$reference" || rc=$?
    if [[ "$rc" -ne 77 ]]; then
        nvcc "${nvcc_base[@]}" --compiler-options "$host_flags" \
            -o "$out/harness_selfcheck" "$here/harness_selfcheck.cu"
        "$out/harness_selfcheck" "$repo/tests/data" || rc=$?
    fi
    if [[ "$rc" -eq 0 || "$rc" -eq 77 ]]; then
        # The fp64 line is its own translation unit; data/reference64 is committed
        # next to the float32 files and is what the device is measured against.
        nvcc "${nvcc_base[@]}" --compiler-options "$host_flags" -o "$out/fp64_smoke" \
            "$here/fp64_smoke.cu"
        "$out/fp64_smoke" "$repo/data/reference64" || rc=$?
    fi
    if [[ "$rc" -eq 0 ]]; then
        nvcc "${nvcc_base[@]}" --compiler-options "$host_flags" -o "$out/fp64_selfcheck" \
            "$here/fp64_selfcheck.cu"
        "$out/fp64_selfcheck" "$repo/tests/data" || rc=$?
    fi
    if [[ "$rc" -eq 0 || "$rc" -eq 77 ]]; then
        # The twenty complex analytic binary64 functions have their own TU: the
        # fifty-two scalar/C1 slots in fp64_smoke keep the harness typed on float.
        nvcc "${nvcc_base[@]}" --compiler-options "$host_flags" \
            -o "$out/fp64_complex_smoke" "$here/fp64_complex_smoke.cu"
        "$out/fp64_complex_smoke" "$repo/data/reference64" || rc=$?
    fi
else
    # Two device translation units, one flag apart, plus the host main.
    nvcc "${nvcc_base[@]}" -ftz=false --compiler-options "$host_flags" -c \
        "$here/ftz_off.cu" -o "$out/ftz_off.o"
    nvcc "${nvcc_base[@]}" -ftz=true --compiler-options "$host_flags" -c \
        "$here/ftz_on.cu" -o "$out/ftz_on.o"
    nvcc "${nvcc_base[@]}" --compiler-options "$host_flags" -c \
        "$here/ftz_check.cu" -o "$out/ftz_check.o"
    nvcc -arch=sm_75 "$out/ftz_off.o" "$out/ftz_on.o" "$out/ftz_check.o" -o "$out/ftz_check"
    rc=0
    "$out/ftz_check" "$reference" || rc=$?
fi

if [[ "$rc" -eq 77 ]]; then
    echo "[ SKIPPED ] no CUDA device: compile check only"
    exit 0
fi
exit "$rc"
