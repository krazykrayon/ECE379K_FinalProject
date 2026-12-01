#!/usr/bin/env bash
# Dependency-free build for Linux/WSL; CMake remains an alternative.
set -euo pipefail
use_cuda=0
run_tests=0
for option in "$@"; do
    case "$option" in
        --cuda) use_cuda=1 ;;
        --test) run_tests=1 ;;
        *) echo "Usage: $0 [--cuda] [--test]" >&2; exit 1 ;;
    esac
done
root="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$root"
build="${STITCH_BUILD_DIR:-build-linux}"
if (( use_cuda )); then build="${STITCH_BUILD_DIR:-build-linux-cuda}"; fi
mkdir -p "$build"
cxx="${CXX:-g++}"
nvcc="${NVCC:-nvcc}"
common=(-std=c++20 -O3 -Wall -Wextra -Wpedantic -pthread -Iinclude)
if [[ "${STITCH_MARCH_NATIVE:-1}" == "1" ]]; then
    common+=(-march=native)
fi
objects=()
for name in blend_cpu alignment io features homography warp panorama; do
    "$cxx" "${common[@]}" -c "src/$name.cpp" -o "$build/$name.o"
    objects+=("$build/$name.o")
done
definitions=()
if (( use_cuda )); then
    "$nvcc" -std=c++17 -O3 -lineinfo -arch="${STITCH_CUDA_ARCH:-sm_89}" -Iinclude -c src/blend_cuda.cu -o "$build/blend_cuda.o"
    definitions+=(-DSTITCH_HAS_CUDA=1)
fi
"$cxx" "${common[@]}" ${definitions[@]+"${definitions[@]}"} -c src/main.cpp -o "$build/main.o"
if (( use_cuda )); then
    "$nvcc" -arch="${STITCH_CUDA_ARCH:-sm_89}" -Xcompiler -pthread "${objects[@]}" "$build/blend_cuda.o" "$build/main.o" -o "$build/stitcher"
else
    "$cxx" -pthread "${objects[@]}" "$build/main.o" -o "$build/stitcher"
fi
"$cxx" "${common[@]}" cpu_features/demo_features.cpp "${objects[@]}" -o "$build/feature_demo"
"$cxx" "${common[@]}" cpu_features/testbench_features.cpp "${objects[@]}" -o "$build/testbench_features"
"$cxx" "${common[@]}" cpu_features/benchmark_suite.cpp "${objects[@]}" -o "$build/benchmark_cpu_suite"
if (( run_tests )); then
    cli_options=()
    for name in blend alignment io features homography warp panorama; do
        "$cxx" "${common[@]}" "tests/test_$name.cpp" "${objects[@]}" -o "$build/test_$name"
        "$build/test_$name"
    done
    if (( use_cuda )); then
        "$cxx" "${common[@]}" -c tests/test_cuda.cpp -o "$build/test_cuda.o"
        "$nvcc" -arch="${STITCH_CUDA_ARCH:-sm_89}" -Xcompiler -pthread "${objects[@]}" "$build/blend_cuda.o" "$build/test_cuda.o" -o "$build/test_cuda"
        # A skip is visible but is not treated as evidence of GPU validation.
        status=0
        "$build/test_cuda" || status=$?
        if (( status != 0 && status != 77 )); then exit "$status"; fi
        if (( status == 0 )); then cli_options+=(--cuda); fi
    fi
    "$build/testbench_features" "$root/data/external/opencv-boat"
    python3 tests/test_cli.py "$build/stitcher" ${cli_options[@]+"${cli_options[@]}"}
fi
