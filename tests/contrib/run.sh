#!/bin/bash
# The contributor device check: run the committed float32 golden files on an AMD
# GPU (HIP) or an Intel GPU (SYCL), host against device bit for bit, and print a
# compact report ready to paste into a GitHub issue.
#
#   tests/contrib/run.sh --hip  [--docker] [--arch gfxNNNN] [--json path] [--build-only]
#   tests/contrib/run.sh --sycl [--docker] [--device cpu] [--json path] [--build-only]
#   tests/contrib/run.sh                  (no backend flag: detect hipcc or icpx)
#
#   --hip          AMD GPU through hipcc (ROCm)
#   --sycl         Intel GPU through icpx (oneAPI DPC++/C++)
#   --docker       build and run inside the known image (rocm/dev-ubuntu-24.04:6.4.2
#                  or intel/oneapi:2026.0.0-devel-ubuntu24.04); the compilers are in
#                  the images, so nothing is installed. GPU device nodes are passed
#                  through when they exist on the host.
#   --arch gfxNNN  HIP target architecture; default: amdgpu-arch or rocminfo
#   --device cpu   SYCL diagnostic run on the SYCL CPU device instead of the GPU
#   --json path    write the machine-readable result (relative to the repo root)
#   --build-only   compile and stop: no device needed
#
# Exit codes: 0 pass, 1 failure (or usage / compile error), 77 no device of the
# requested kind. Nothing is published: the last block is for the user to paste.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"

usage() {
    cat <<'EOF'
usage: tests/contrib/run.sh --hip|--sycl [options]

  --hip           AMD GPU through hipcc (ROCm)
  --sycl          Intel GPU through icpx (oneAPI DPC++/C++)
  --docker        build and run inside the known container image
  --arch gfxNNN   HIP target architecture (default: detect with amdgpu-arch/rocminfo)
  --device gpu|cpu  SYCL device to run on (default gpu; cpu is a diagnostic)
  --json path     write the JSON result (relative to the repository root)
  --build-only    compile and stop, no device needed
  -h, --help      show this help and exit

With no backend flag the script picks hipcc when present, icpx otherwise.
Exit codes: 0 pass, 1 failure or usage error, 77 no device.
EOF
}

backend=""
docker_mode=0
arch=""
sycl_device="gpu"
json=""
build_only=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --hip)
            if [[ -n "$backend" && "$backend" != "hip" ]]; then
                echo "error: --hip and --sycl are exclusive" >&2
                exit 1
            fi
            backend="hip"
            shift
            ;;
        --sycl)
            if [[ -n "$backend" && "$backend" != "sycl" ]]; then
                echo "error: --hip and --sycl are exclusive" >&2
                exit 1
            fi
            backend="sycl"
            shift
            ;;
        --docker)
            docker_mode=1
            shift
            ;;
        --arch)
            if [[ $# -lt 2 ]]; then
                echo "error: --arch needs a gfx value" >&2
                exit 1
            fi
            arch="$2"
            shift 2
            ;;
        --device)
            if [[ $# -lt 2 ]]; then
                echo "error: --device needs gpu or cpu" >&2
                exit 1
            fi
            sycl_device="$2"
            shift 2
            ;;
        --json)
            if [[ $# -lt 2 ]]; then
                echo "error: --json needs a path" >&2
                exit 1
            fi
            json="$2"
            shift 2
            ;;
        --build-only)
            build_only=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown option '$1'" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [[ -z "$backend" ]]; then
    if [[ "$docker_mode" -eq 1 ]]; then
        echo "error: --docker needs --hip or --sycl" >&2
        exit 1
    fi
    if command -v hipcc >/dev/null 2>&1 || [[ -x /opt/rocm/bin/hipcc ]]; then
        backend="hip"
    elif command -v icpx >/dev/null 2>&1; then
        backend="sycl"
    else
        echo "error: neither hipcc nor icpx found; pass --hip or --sycl (add --docker to use the container)" >&2
        exit 1
    fi
    echo "autodetected backend: $backend"
fi

if [[ "$backend" == "sycl" && -n "$arch" ]]; then
    echo "error: --arch is for --hip only" >&2
    exit 1
fi
if [[ "$backend" == "hip" && "$sycl_device" != "gpu" ]]; then
    echo "error: --device is for --sycl only" >&2
    exit 1
fi
if [[ "$sycl_device" != "gpu" && "$sycl_device" != "cpu" ]]; then
    echo "error: --device expects gpu or cpu, not '$sycl_device'" >&2
    exit 1
fi

if [[ -n "$json" && "$json" != /* ]]; then
    json="$repo/$json"
fi

# Inside the known image the same script runs without --docker. cmake and ninja
# are not needed: the check compiles one translation unit directly with hipcc or
# icpx, both already in the image.
if [[ "$docker_mode" -eq 1 ]]; then
    container_repo="/work/ulpgrad"
    if [[ -n "$json" && "$json" != "$repo/"* ]]; then
        echo "error: with --docker, --json must live inside the repository ($repo)" >&2
        exit 1
    fi
    nested=("--$backend")
    if [[ "$backend" == "hip" && -n "$arch" ]]; then
        nested+=(--arch "$arch")
    fi
    if [[ "$backend" == "sycl" ]]; then
        nested+=(--device "$sycl_device")
    fi
    if [[ "$build_only" -eq 1 ]]; then
        nested+=(--build-only)
    fi
    if [[ -n "$json" ]]; then
        nested+=(--json "$container_repo/${json#"$repo"/}")
    fi
    docker_args=(run --rm -v "$repo:$container_repo" -w "$container_repo")
    if [[ -e /dev/kfd ]]; then
        docker_args+=(--device=/dev/kfd)
    fi
    if [[ -e /dev/dri ]]; then
        docker_args+=(--device=/dev/dri)
    fi
    for group in video render; do
        if getent group "$group" >/dev/null 2>&1; then
            docker_args+=(--group-add "$(getent group "$group" | cut -d: -f3)")
        fi
    done
    if [[ "$backend" == "hip" ]]; then
        image="rocm/dev-ubuntu-24.04:6.4.2"
        docker_args+=(--security-opt seccomp=unconfined)
    else
        image="intel/oneapi:2026.0.0-devel-ubuntu24.04"
    fi
    exec docker "${docker_args[@]}" "$image" bash "$container_repo/tests/contrib/run.sh" "${nested[@]}"
fi

out_dir="$repo/build/contrib"
mkdir -p "$out_dir"

if [[ "$backend" == "hip" ]]; then
    if [[ -z "$arch" ]]; then
        if command -v amdgpu-arch >/dev/null 2>&1; then
            arch="$(amdgpu-arch 2>/dev/null | head -1 || true)"
        fi
        if [[ -z "$arch" ]] && command -v rocminfo >/dev/null 2>&1; then
            arch="$(rocminfo 2>/dev/null | sed -n 's/.*Name: *\(gfx[a-z0-9]*\).*/\1/p' | head -1 || true)"
        fi
        if [[ -z "$arch" ]]; then
            echo "error: could not detect the AMD GPU architecture; pass --arch gfxNNNN (for example --arch gfx906)" >&2
            exit 1
        fi
    fi
    compiler="$(command -v hipcc || true)"
    if [[ -z "$compiler" && -x /opt/rocm/bin/hipcc ]]; then
        compiler="/opt/rocm/bin/hipcc"
    fi
    if [[ -z "$compiler" ]]; then
        echo "error: hipcc not found; source /opt/rocm/bin or use --docker" >&2
        exit 1
    fi
    target="$arch"
    toolchain="$("$compiler" --version 2>&1 | sed -n '1,2p' | tr '\n' ' ' || true)"
    compile=("$compiler" "--offload-arch=$arch" -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror
             -ffp-contract=off -I "$repo/include" -I "$repo/tools" -I "$repo/tests/device"
             -o "$out_dir/device_check_hip" "$repo/tests/contrib/device_check_hip.hip")
    binary="$out_dir/device_check_hip"
    devices=""
    if command -v rocminfo >/dev/null 2>&1; then
        devices="$(rocminfo 2>/dev/null | sed -n 's/^ *Marketing Name: *//p' | head -1 || true)"
    fi
else
    compiler="$(command -v icpx || true)"
    if [[ -z "$compiler" ]]; then
        echo "error: icpx not found; source the oneAPI setvars.sh or use --docker" >&2
        exit 1
    fi
    target="sycl:$sycl_device"
    toolchain="$("$compiler" --version 2>&1 | sed -n '1p' || true)"
    compile=("$compiler" -fsycl -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror -fno-fast-math
             -ffp-contract=off -I "$repo/include" -I "$repo/tools" -I "$repo/tests/device"
             -o "$out_dir/device_check_sycl" "$repo/tests/contrib/device_check_sycl.cpp")
    binary="$out_dir/device_check_sycl"
    devices=""
    if command -v sycl-ls >/dev/null 2>&1; then
        devices="$(sycl-ls 2>/dev/null | head -3 | tr '\n' '; ' | sed 's/; $//' || true)"
    fi
fi

echo "== environment =="
echo "backend: $backend"
echo "target: $target"
echo "os: $(uname -srm)"
echo "toolchain: $toolchain"
if [[ -n "$devices" ]]; then
    echo "devices: $devices"
fi
echo "compile: ${compile[*]}"

start="$(date +%s)"
if ! "${compile[@]}"; then
    echo "error: compilation failed" >&2
    exit 1
fi
build_seconds=$(( $(date +%s) - start ))
echo "compiled $binary in ${build_seconds} s"
if [[ "$build_only" -eq 1 ]]; then
    echo "build-only: not run"
    exit 0
fi

args=("$repo/data/reference")
if [[ "$backend" == "sycl" ]]; then
    args+=(--device "$sycl_device")
fi
if [[ -n "$json" ]]; then
    args+=(--json "$json")
fi
log="$(mktemp)"
trap 'rm -f "$log"' EXIT

echo "== device check =="
echo "run: $binary ${args[*]}"
start="$(date +%s)"
set +e
"$binary" "${args[@]}" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
set -e
run_seconds=$(( $(date +%s) - start ))
echo "exit code: $rc (build ${build_seconds} s, run ${run_seconds} s)"

echo
echo "=== issue report: copy this block into a new issue ==="
echo "<!-- ulpgrad device check report -->"
echo "### ulpgrad device check ($backend, $target)"
echo
echo "- backend: $backend"
echo "- target: $target"
echo "- OS: $(uname -srm)"
echo "- toolchain: $toolchain"
if [[ -n "$devices" ]]; then
    echo "- devices: $devices"
fi
echo "- build: ${build_seconds} s, run: ${run_seconds} s, exit code: $rc"
echo
echo '```text'
cat "$log"
echo '```'
echo "=== end of issue report ==="
exit "$rc"
