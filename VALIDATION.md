# Cleanup branch validation

## Alignment integration and GPU warp update

The records below describe the earlier cleanup revision. Full-pipeline timings
from that revision used CPU warping and must not be presented as measurements of
the new GPU-warp path. The blend-only benchmark still measures blending alone.

This update integrates `alignment_and_transformation` at `e28ff40`: its four-pair
elimination solver is used after point normalization in RANSAC minimal fits.
Homogeneous DLT remains for noisy refits and a zero-h33 fallback. The branch's
point demo is preserved as a separate CTest target. CUDA warping now produces
bilinear samples, coverage and edge weights, checked against the CPU reference.
`make compare` records all three complete-pipeline modes on identical inputs.

Executed update checks: WSL release CUDA build passed all nine tests; the
CUDA-disabled CPU build passed all eight tests. The retained teammate demo,
held-out point predictions, noisy/outlier fitting, zero-h33 fallback, CPU/GPU
warp parity and the complete pipeline are covered. Compute Sanitizer memcheck
and initcheck reported zero errors on the warp suite; racecheck reported zero
hazards. Raw logs are `validation/warp-{memcheck,initcheck,racecheck}.txt`.
Earlier Windows and ThreadSanitizer results below apply to the earlier revision.


### Current full-pipeline boat comparison

Measured source revision: `d59a44e`, same laptop/WSL toolchain as below. Command:
`make compare LEVELS=6 RUNS=3`. Inputs are the three original OpenCV boat photos,
3888x2592 each; every mode produced an 8392x4173 panorama with identical feature
counts and image-to-anchor matrices across all twelve calls. Each mode used one
warmup followed by three measured process launches. CPU worker settings were 1,
8 and 8 respectively. Phase/process medians are independent.

| Mode | Pipeline median (ms) | Process median (ms) | Pipeline speedup vs CPU1 |
|---|---:|---:|---:|
| cpu1 | 17848.172 | 21642.240 | 1.00x |
| cpu_threads | 10548.305 | 14278.553 | 1.69x |
| cuda | 7354.853 | 11034.694 | 2.43x |

Pipeline time excludes file I/O; process time includes startup, decoding, encoding
and teardown. These are exploratory laptop measurements, with OS scheduling,
fixed mode order and no controlled thermal state. They are not cluster results.
CPU modes recorded zero GPU-warp event time; every CUDA run recorded a positive
warp kernel time. Float-level CPU/GPU correctness is checked by the warp and
pipeline regression suites, separately from these quantized PNG outputs.

Raw medians: `validation/pipeline-summary.csv`; all per-run phase reports:
`validation/pipeline-runs.json`; commands, machine/build details and source/input
hashes: `validation/pipeline-environment.json`. Local output PNGs are in
`results/pipeline/20261130T235119161190Z/` (`cpu1.png`, `cpu_threads.png`, `cuda.png`).
The CUDA warp currently downloads its outputs for CPU mask/support preparation,
then blending uploads its inputs again. Eliminating this round trip and reusing
buffers remains an optimization; the reported times include these costs.

## Six-image tower benchmark

See [validation/tower-six/README.md](validation/tower-six/README.md) for the
current six-image tower stage comparison, complete-backend timings and raw records.

## Earlier cleanup measurements

Development check on November 30, 2026. Machine: Intel Core Ultra 9 185H, 22 logical
CPUs exposed by WSL, NVIDIA RTX 4050 Laptop GPU (6141 MiB), driver 566.26. WSL
kernel 6.6.114.1, C++ GCC 15.2, CUDA 12.4.131 with GCC 13.4 host compilation.
CMake release flags and the complete machine/source records are in
`validation/environment.json`.

## Executed correctness checks

- WSL release CUDA build: eight CTest entries passed. These cover features,
  normalized DLT/RANSAC, inverse warping, pyramid/reference parity, native
  multi-image stitching, Dowon's retained extended testbench, CPU CLI and CUDA CLI.
- Windows MinGW release CPU build: all seven CTest entries passed, including
  native image decoding/export and Dowon's expanded testbench.
- Fresh local clone of revision `63289c7`: the documented `make cuda`, `make data`
  and `make test` commands completed successfully; all eight tests passed. CMake
  was supplied on PATH as a build prerequisite. This checks repository contents
  and the documented commands on the development machine, not a second machine.
- ThreadSanitizer CPU build: all seven CTest entries passed, including the
  1/2/4/8/16/32/64/128/256-worker feature test and normal CLI paths. The test suite
  completed in about 59 seconds under instrumentation; this is not a performance
  result.
- Compute Sanitizer memcheck/initcheck/racecheck on `test_pyramid`: zero errors,
  zero race hazards. Memcheck on `test_pipeline`: zero errors.
- Real photos: boat1/2/3, each 3888x2592, produced an 8392x4173 PNG using the clean
  CPU registration and CUDA blend. The one integration smoke run reported
  7268 ms pipeline and 3755 ms image I/O. This is one smoke test, not a statistical
  full-pipeline speedup measurement.
- Native pyramid export and `make gaussian_test` produced and opened the
  white-background eight-level overview from boat1. The last Laplacian level is
  the coarse base by the shared contract.

Tests use analytical reflected filter values, signed residual reconstruction,
constant and endpoint masks, direct single-level blending, odd/tiny shapes,
serial/parallel equality, CPU/GPU agreement and known coordinate transforms.
CPU/GPU tolerance is 2e-5 for normalized input samples; observed benchmark error
was under 3.6e-7. This allows small fused-arithmetic differences. Results in the
historical branch used a different expansion/border contract and are not copied
into this validation record.

## Fresh blend measurements

`python3 tools/benchmark.py ./build-cuda/stitcher --backend cuda --threads 8 --runs 7`

Six levels, fixed seed 379, two aligned random RGB images with an exposure
mismatch, and a horizontal mask ramp. Seven timed calls follow one warmup per
backend. Wall time includes validation, host packing, allocation, kernel work,
transfers and release of temporary buffers. Input construction, file I/O and
reference comparison are excluded. CPU threads use OS scheduling with no pinning.

| Canvas | CPU 1 thread | CPU 8 threads | CUDA | CPU1/CUDA |
|---|---:|---:|---:|---:|
| 640x360 | 30.654 ms | 30.189 ms | 8.213 ms | 3.73x |
| 1920x1080 | 293.045 ms | 150.653 ms | 45.174 ms | 6.49x |
| 3840x2160 | 1223.671 ms | 615.521 ms | 309.246 ms | 3.96x |

Raw CSV is `validation/blend.csv`. Metadata includes exact commands, CMake cache,
compiler/GPU versions and hashes of the measured source. The Git hash in that
record is the base commit; `working_tree` and `source_sha256` identify the code
measured during branch development.

The clearest remaining 4K cost is host layout conversion/allocation: the median
pack/unpack field was 180.890 ms. GPU event medians were 24.444 ms upload,
3.916 ms Gaussian, 4.474 ms Laplacian, 2.736 ms band mixing, 2.232 ms reconstruction,
and 10.888 ms download. Each median is independent. Host wait overlaps device
work and must not be added again. The clean explicit stages intentionally make
these costs visible; this branch has not optimized buffer reuse or host packing.

These blend-only measurements are exploratory on one laptop. They do not establish
the proposal's full stitching speedup, cluster behavior or broad image quality.
The CPU and GPU baselines now share the teammate Gaussian expansion, so comparison
uses the same mathematical work.

## Nsight pilot

Command:

`ncu --set basic --launch-count 1 ./build-cuda/stitcher benchmark --size 640x360 --runs 1 --backend cuda`

Counters were available. The first horizontal Gaussian reduction reported
21.18 microseconds, 72.26% SM throughput, 68.55% DRAM throughput and 83.73% achieved
occupancy. Nsight characterized that launch as compute/memory balanced. It used
26 registers per thread and zero explicit shared-memory bytes. This is an
8-pass profiler sample of one small-input launch, not a bottleneck classification
for every level or the entire pipeline. The instrumented wall times printed in
that log are not the benchmark table above. Full output is in
`validation/nsight-compute.txt`.

The final report still needs the team's selected hardware/input sweeps, phase
plots, a measured optimization before/after experiment, and an independently
reproduced submitted revision. The repository supplies the interfaces, tests and
measurement commands for those tasks. No final report, cluster result, team-role
claim or submission tag is fabricated by this cleanup.

## Partial thread sweep

The user stopped the wider sweep early for teammate review.
[Raw partial results](validation/thread-sweep/README.md) include actual sample
counts; they do not establish an optimum thread count.

## CPU optimization before/after

See [validation/cpu-optimization/README.md](validation/cpu-optimization/README.md)
for the teammate-inspired CPU optimizations, numerical scope, 11 CUDA / 10 CPU /
10 ThreadSanitizer test results, and same-machine before/after measurements.

## GPU overhead and support scans

See [validation/gpu-overhead/README.md](validation/gpu-overhead/README.md) for
GPU-side layout conversion, deterministic parallel support scans, same-version
baselines, before/after measurements and correctness/sanitizer records.

## Current aggregate stages and thread sweep

[validation/stage-aggregates/README.md](validation/stage-aggregates/README.md)
records per-run aggregate medians and the completed focused 1/8/12/16/22-worker
sweep on the current GPU-layout-optimized code, including complete operation
timings and raw samples.

## Warp-only visual demo

[validation/warp-demo/README.md](validation/warp-demo/README.md) records the UT
and boat warp-only runs, CPU/GPU sample/coverage checks, source hashes and
CPU/CUDA CLI regression results. No blending is performed by this demo.
