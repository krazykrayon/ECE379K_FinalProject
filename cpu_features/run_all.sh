#!/bin/bash
# Build and run Dowon Lee's Multicore CPU Feature Detection/Matching Testbench,
# Real-Image Visual Demo (boat1..3.jpg -> PNG/JPG), and Orchestrated Benchmarking Suite.
set -euo pipefail

root="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$root"

build="${STITCH_BUILD_DIR:-build-linux}"
out_dir="${1:-out/cpu_features}"

echo ">>> [1/4] Building CPU library, feature_demo, testbench_features, and benchmark_cpu_suite..."
/bin/bash scripts/build-linux.sh

echo ""
echo ">>> [2/4] Running CPU Feature Detection & Matching Testbench..."
"$build/testbench_features" "$root/data/external/opencv-boat"

echo ""
echo ">>> [3/4] Running Real-Photo Feature Detection & Matching Visual Demo -> $out_dir ..."
"$build/feature_demo" \
    "$root/data/external/opencv-boat/boat1.jpg" \
    "$root/data/external/opencv-boat/boat2.jpg" \
    "$root/data/external/opencv-boat/boat3.jpg" \
    --out "$out_dir"

echo ""
echo ">>> [4/4] Running Orchestrated Multicore CPU & Blending Benchmarking Suite -> $out_dir ..."
"$build/benchmark_cpu_suite" \
    --boat-dir "$root/data/external/opencv-boat" \
    --out "$out_dir" \
    --iterations 5

echo ""
echo "All validation checks, PNG/JPG visual outputs, and CSV/JSON benchmark tables are in: $out_dir"
