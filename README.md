# Image stitcher

C++20 CPU registration with CPU/CUDA warping and multiband blending, with one image contract and
one command-line program. JPEG, PNG and PPM input use the vendored stb codecs.

## Build and run

Linux/WSL needs CMake 3.20+, a C++20 compiler and, for CUDA, nvcc with a supported
host compiler. Python 3 runs the data/benchmark helpers and CLI tests. Image
loading, pyramid export and stitching have no Python dependency.

```sh
make cpu
make test BACKEND=cpu
make cuda
make test
make data
./build-cuda/stitcher stitch out/boat.png data/boat1.jpg data/boat2.jpg data/boat3.jpg --backend cuda --threads 8 --report out/boat.json
make gaussian_test IMAGE=data/boat1.jpg
```

`make gaussian_test` saves a white-background overview and opens it when a desktop
viewer is available. `BACKEND=cpu` selects the CPU build. `LEVELS=8` and `THREADS=8`
can be overridden. Output images are overwritten on repeat runs; input/output
aliases and symbolic-link output files are rejected.

Equivalent CMake commands:

```sh
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DSTITCH_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build-cuda --parallel 4
ctest --test-dir build-cuda --output-on-failure
```

Architecture 89 is for the development RTX 4050; use 80 for an A100. Use the target GPU's architecture
when building elsewhere. Omit `STITCH_CUDA` for CPU-only builds. Windows CPU builds
also work with CMake/MinGW or a C++20 MSVC toolchain. The CUDA development path is
WSL. From PowerShell in this checkout, prefix Linux commands with `wsl`.

## One-command sample demos

From WSL/Bash in this checkout:

```sh
make boat
make ut
```

Each command runs only the full stitching demo and opens its final image.
Outputs are `out/demo-boat/stitched.png` / `out/demo-ut/stitched.png`, with a
`stitch.json` timing/registration report alongside each. Boat uses all three
original JPEGs. UT uses 0298 (anchor), 0297, 0299, 0300, 0302 and 0305 from the
existing upright preview inputs. Repeated runs overwrite generated outputs.

Defaults: CUDA, twelve CPU workers and six blend levels. `BACKEND=cpu`,
`THREADS=12`, `STITCH_LEVELS=6` and `FEATURES=1800` can be overridden. Existing
builds/data are required. These commands do not run Gaussian-only or warp-only
demos; use `make gaussian_test` and `make warp_test SAMPLE=ut` / `SAMPLE=boat`
for those. Speedup tests remain separate (`make compare`). From PowerShell,
use `wsl make boat` / `wsl make ut`.

## Three comparison modes

Use the same executable, images, feature settings and pyramid depth for all modes:

| Mode | Options | Work placement |
|---|---|---|
| Serial baseline | `--backend cpu --threads 1` | CPU only, one application worker |
| Multithread baseline | `--backend cpu --threads 8` | CPU only, parallel feature/warp/blend helpers |
| Accelerated | `--backend cuda --threads 8` | CPU registration; GPU warp, masks, support and blend |

Homography/RANSAC remains serial in all modes. No GPU work is called by the CPU
modes, even when using the CUDA-enabled executable. A separate `make cpu` build
also works without CUDA installed.

```sh
# Compare the complete pipeline on the boat images: one warmup, three runs per mode.
make compare
# CPU-only comparison, after make cpu:
make compare BACKEND=cpu
# Compare only blending with synthetic aligned images:
./build-cuda/stitcher benchmark --backend all --threads 8 --runs 7 --size 1920x1080
```

`make compare` runs **CUDA first, multithread CPU second, CPU1 last**. The
default comparison worker count is twelve (`THREADS` overrides it). Each mode
keeps one warmup and the configured timed calls. CPU-only comparison runs the
multithread case before CPU1. Speedups use the CPU1 row by name, irrespective of
execution order. Console/CSV distinguish pipeline speedup from complete-process
speedup. The fixed order favors neither equal temperatures nor randomized
sampling; record it when reporting results. `make thread_sweep` still shuffles.

Read-only AC/battery status and pre-mode GPU clock/power snapshots are saved in
metadata when available. Snapshots are not under-load telemetry; unsupported
queries are recorded as errors and do not stop the comparison. The script changes
no power settings and cannot guarantee full GPU performance on battery.

`make compare` saves a timestamped `results/pipeline/` folder containing one PNG
per mode, every run's phase report, a median summary CSV, input/source hashes,
build/machine information and exact commands. `RUNS=7`, `THREADS=8`, `LEVELS=6`
`FEATURES=1800` and `IMAGES="data/boat1.jpg data/boat2.jpg"` may be overridden. Each CLI call
decodes/encodes its images; process time includes this, while pipeline time does
not. The blend benchmark does not measure registration or warping.

## Small public interface

```cpp
StitchOptions options;
options.threads = 8;
options.backend = Backend::cuda;
auto result = stitch_images(images, options);
auto levels = decompose_cuda(image, 8);
```

The names above are in namespace `stitch`. Public types live under
`include/stitch/`. Host images are row-major interleaved floats. The CPU reference
and CUDA backend share the same pyramid equations, dimensions and borders.

| Read this file | What it does |
|---|---|
| `src/cpu_pipeline.cpp` | The CPU helper pipeline, overlap graph and composition |
| `src/features.cpp` | Dowon's multiscale Harris detector and RootSIFT-style matcher |
| `src/homography.cpp` | Teammate four-point solver, normalization, DLT refits and RANSAC |
| `src/warp.cpp` | Bounded inverse projective warp and coverage/edge weights |
| `src/cpu_blend.cpp` | Serial/multithreaded numerical reference for all blend stages |
| `src/validation.cpp` | Threaded host validation used by the CUDA blend path |
| `gpu/resident.cu` | Reusable workspace and full GPU warp/mask/blend sequence |
| `gpu/support.cu` | Mask preparation, exact support fill and final clearing |
| `gpu/pipeline.cu` | Standalone blend and pyramid APIs |
| `gpu/warp.cu` | Inverse homography, bilinear samples, coverage and edge weights |
| `gpu/layout.cu` | Interleaved/planar channel conversion on the GPU |
| `gpu/gaussian.cu` | Horizontal and vertical five-tap reduction kernels |
| `gpu/laplacian.cu` | Tyler's Laplacian equation with Gaussian expansion |
| `gpu/blend.cu` | Per-level weighting and coarse-to-fine reconstruction kernels |
| `gpu/internal.cuh` | Device views, contiguous allocations, expansion and CUDA ownership |
| `src/image_io.cpp` | stb input/output and the native white-background overview |
| `src/main.cpp` | Three CLI commands and report/CSV output |

## CPU and GPU flow

The CPU pipeline calls named helpers in this order:

1. `detect_all_features`
2. `match_image_pairs`
3. `estimate_pair_homographies`
4. `connect_overlap_graph`
5. `warp_and_blend`

Images may be unordered but must form one connected overlap graph. Image zero is
the anchor. The graph chooses a maximum spanning tree using inlier support. Each
new layer is inverse-warped on the selected CPU/CUDA backend and combined with the accumulated image using
an edge-distance mask. Invalid support is extended before filtering and cleared
from the final image.

The default CUDA path uses `gpu/resident.cu`: upload each original image once,
then keep warping, mask preparation, support extension, pyramids and the running
composite on the GPU. Download only the final RGB image and a status word.
Feature detection, matching, RANSAC and canvas calculation remain on the CPU.
`gpu/support.cu` matches the CPU Manhattan nearest-support fill, including ties.

Use `--gpu-resident 0` to retain the previous staged path, which downloads warp
outputs for CPU preparation and uploads the prepared blend inputs again. The
standalone warp, blend and pyramid APIs retain their host-returning behavior.

One stream orders GPU work without transfer/compute overlap. The resident path
reuses device buffers across all layers within a panorama. Explicit copies use
pageable host vectors. RAII releases resources, and a completion guard drains
queued copies on exception paths. See [GPU memory schedule](GPU_MEMORY.md).

CPU workers use persistent, cache-line-aligned dispatch slots in
`include/stitch/thread_pool.hpp`. Each calling host thread owns its pool. Static
contiguous chunks avoid a shared atomic work queue; only active workers wake.
Memory-bound image passes use a 128K-float work grain, leaving small pyramid
levels serial. Nested calls execute inline. A completion latch orders dependent
stages, and worker exceptions return to the caller after all workers finish.
CPU workers read immutable inputs and write disjoint rows/features. Independent
callers have separate pools. Each GPU sample has one writer; stream ordering
makes producer/consumer stages safe. No shared-memory kernels are used.

The matcher searches backward only for unique targets that passed the forward
ratio test. Descriptor distance uses eight independent double accumulators to
expose SIMD without fast-math. Grouping sums can change their last rounding bits;
reference tests compare selected matches and distance tolerance. Feature outputs
and matching remain deterministic across worker counts. Grayscale/extrema are
fused; integral prefixes retain top-to-bottom order within independent column
stripes. Finite-value checks, blend masks and support scans use the same pool.
Support boundary scans and final coverage clearing are parallel. Boundary rows
are concatenated in row-major order; the Manhattan BFS itself remains serial
to preserve its exact tie behavior. Its queue reserves the known final capacity
to avoid repeated growth/copies; serial calls avoid per-row temporary queues.

`-DSTITCH_NATIVE=ON` optionally enables CPU tuning for the build machine
(`-march=native` with GCC/Clang, AVX2 with MSVC). The default is OFF for portability.
Published before/after measurements must state this option; CPU changes described
here were tested with the default portable release flags.

## One pyramid contract

This branch adopts the Laplacian teammate's conventions throughout:

- Host RGB is interleaved; device RGB uses three planar float arrays.
- Reduction uses separable `[1,4,6,4,1]/16`, reflect-101 borders, even source
  coordinates, and ceiling division of each dimension.
- Expansion samples coarse neighbors with weights `[1/8,6/8,1/8]` at even fine
  coordinates and `[1/2,1/2]` at odd coordinates, again reflecting coarse indices.
- `L[k] = G[k] - expand(G[k+1])`; the last Laplacian level is the Gaussian base.
- Mask one selects A and zero selects B. Mask levels are Gaussian reductions.
- Reconstruction uses the same expansion as Laplacian subtraction.
- Processing stops at 1x1. Float computation preserves signed details and
  overshoot. PNG output clamps to [0,1]; PFM output preserves signed float values.

The earlier demo used clamped borders and bilinear expansion. Its pixel values
and old timing results are historical and are not reused as evidence for this
branch.

## Tests and measurements

```sh
ctest --test-dir build-cuda --output-on-failure
compute-sanitizer --tool memcheck --error-exitcode 1 ./build-cuda/test_pyramid
compute-sanitizer --tool racecheck --error-exitcode 1 ./build-cuda/test_pipeline
cmake -S . -B build-tsan -DSTITCH_TSAN=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build-tsan --parallel 4
ctest --test-dir build-tsan --output-on-failure
```

Tests cover analytical reflected filter values, constant/mask invariants,
reconstruction, odd/tiny/single-axis shapes, signed bands, CPU/GPU parity,
thread-count determinism, outlier-resistant homographies, disconnected inputs,
canvas limits, file export and the normal CLI. Dowon's expanded testbench also
checks up to 256 worker threads and the optional boat photos. Hosted CI defines
CPU tests on Linux and Windows. It does not claim to run CUDA.

A reproducible blend sweep:

```sh
python3 tools/benchmark.py ./build-cuda/stitcher --backend cuda --threads 8 --runs 7
```

Each size compares an optimized serial CPU, multithread CPU and CUDA, with one
warmup and identical deterministic synthetic inputs. CSV reports median wall time,
maximum observed error, and per-stage medians. JSON saves source hashes, Git
state, CMake flags, hardware/compiler versions and exact commands. Validation,
packing, allocation and transfers are included in blend wall time. Scene
generation, file I/O and reference comparison are excluded. The standalone blend benchmark CUDA CSV thread count is 1 for its host
validation/launch work. The full panorama passes its configured worker count to
CUDA host validation. GPU event times and host wait
measure overlapping intervals and must not be summed together.

For a full-pipeline measurement use `stitch --report result.json`. Its pipeline
wall time excludes image I/O, which has its own field. Repeated CLI process wall
time includes startup, decoding, PNG encoding and teardown. Registration stays on CPU for both backends; warping follows `--backend`.
For CPU and staged CUDA, `warp` is selected-backend wall time. For resident
CUDA, it is the sum of upload and warp/layout device event intervals. Resident
mask/support and pyramid intervals are also device event measurements;
allocation remains a host wall interval. Reports identify this via
`gpu_resident` and `downstream_timing`. Resident warp downloads and blend uploads
are zero; the final clear/layout/download is charged to blend `download`.
Use complete pipeline/process wall times for before/after comparisons; see
[timing scopes](GPU_MEMORY.md). Do not add host wait to device event intervals.

Nsight commands, when counters are available:

```sh
ncu --set basic --launch-count 1 ./build-cuda/stitcher benchmark --size 1024x512 --runs 1 --backend cuda
nsys profile -o out/stitch ./build-cuda/stitcher stitch out/boat.png data/boat1.jpg data/boat2.jpg --backend cuda
```

Counter availability and actual runs must be recorded with the final report.
See `VALIDATION.md` for checks executed on this branch.

## Data, sources and scope

`make data` downloads OpenCV's boat1/2/3 JPEGs and records source URLs and SHA-256
hashes. External photos, generated levels, builds and measurements are ignored by
Git. The codecs come from the teammate Laplacian branch's stb headers with their
original license text retained. New generated PNGs are visualizations; signed PFM
files contain the quantitative pyramid results.

Source provenance:

- Dowon's feature implementation/timing API and extended testbench come from
  `origin/Dowon_CPU` at `29d82bf` and are refactored into named helpers.
- Tyler's planar pyramid layout, reflected boundaries, expansion taps and
  Laplacian equations come from `origin/laplacian` at `1f47be5`. Reduction is
  expressed as two separable passes. Ownership/error handling is consolidated.
- The four-pair Gauss-Jordan homography solver comes from
  `alignment_and_transformation` at `e28ff40`, `alignment_checkpoint/main.cpp`.
  It is integrated into normalized minimal fitting/RANSAC in `src/homography.cpp`.
  Homogeneous DLT remains for noisy consensus refits and cases where fixing h33
  to one cannot express the transform. `tests/alignment_checkpoint.cpp` preserves
  the branch's standalone three-case demo. Additional tests use held-out points,
  large coordinates, outliers, degenerate geometry and the zero-h33 case.
- That branch has point transformation, not a new image-warp implementation.
  CPU inverse warping comes from the shared implementation. `gpu/warp.cu` adapts
  its validated inverse mapping, bilinear sampling and support semantics to CUDA.
  Integration, CUDA warping, the reference blend, CLI and tests use Codex assistance. Changes preserve source attribution rather than assigning new team
  authorship claims.
- The persistent pool, static dispatch, fused reductions and pruned matching
  implement the CPU teammate's supplied performance diagnosis. The fetched
  `Dowon_CPU` head was still `29d82bf`; these are local adaptations of that
  diagnosis, rather than a merge of an unpublished optimization commit.
- Prior art includes Harris and Stephens (1988), Lowe (2004), Arandjelovic and
  Zisserman (2012), normalized DLT/RANSAC, Brown and Lowe (2007), and Burt and
  Adelson (1983). Existing proposal references remain in `proposal-source/ref.bib`.

The geometry is planar, with spanning-tree initialization. Bundle adjustment,
parallax correction, camera projection, exposure compensation and optimized seams
are outside this implementation. The default canvas limit is 40 megapixels;
large host/device allocations can still fail. Device memory is released on
failure. Native Windows CUDA, cluster measurements and broad real-image quality
remain to be established on the team's target environments.

## Thread sweep

`make thread_sweep` measures CPU and CUDA pipelines across CPU worker counts in
shuffled rounds. Override `IMAGES`, `LEVELS`, `FEATURES`, `RUNS` and
`SWEEP_THREADS` as needed. The [partial tower sweep](validation/thread-sweep/README.md)
was stopped early for teammate optimization review; sample counts are explicit.

## CPU optimization evidence

The persistent pool, pruned matcher and parallel reductions are documented with
[before/after measurements](validation/cpu-optimization/README.md), raw phase
records and sanitizer logs. The original TACC measurements are separate evidence.

## CUDA layout and timing scope

The standalone blend API performs channel conversion in `gpu/layout.cu`, using one
reusable device staging allocation within each call. It does no CPU planar
packing/unpacking; `pack_ms` is zero. Standalone pyramid export still uses its
original host conversion path. Upload/download event intervals include their
corresponding device channel conversions. `allocation_ms` includes the output
Image allocation and temporary device resources; pipeline/blend totals include
validation, transfers and release. Layout conversion copies float values without
arithmetic. The public optional `host_threads` parameter controls CUDA host
validation only, not GPU block size.

Measured results and validation for this change are in
[the GPU overhead comparison](validation/gpu-overhead/README.md).

## Warp-only demo

From PowerShell in this checkout:

```powershell
wsl make warp_test SAMPLE=ut
wsl make warp_test SAMPLE=boat
```

The target uses twelve CPU workers, 1800 features, CUDA warping, and a longest
input side of at most 1600 pixels. `BACKEND=cpu` selects the CPU build;
`MAX_SIDE=8192` avoids resizing the existing boat JPEGs. The UT preset uses the
six already upright 1200x1600 images in `data/tower/preview/`. Boats use the three
existing OpenCV JPEGs (`make data`). Native loading does not interpret camera EXIF
orientation; use the prepared UT inputs. `IMAGES="a.jpg b.jpg"` with the default
sample selects custom inputs; `WARP_OUT=out/custom-warp` selects another directory.

Outputs are under `out/warp-ut/` and `out/warp-boat/`:

- `overview.png`: INPUT, WARP and OVERLAY on a white background.
- `input_N.png`: the input after optional demo resizing.
- `warped_N.png`: the source mapped into the common canvas, black outside support.
- `coverage_N.png`: white where that source contributes valid samples.
- `overlay.png`: hard cuts; the last covered input wins each pixel. No averaging,
  feathering, Gaussian/Laplacian blending or support fill is performed.
- `warp.json`: source dimensions, canvas origin, homographies and CPU/GPU checks.

The first input is the anchor. `register_images()` runs only the CPU feature,
matching and homography helpers. `src/warp_demo.cpp` then calls the actual
CPU/CUDA warp implementation. CUDA runs compare interpolated samples, coverage
and edge weights against CPU before exporting. The demo's resizing/export work
is for visualization; it is not a performance benchmark.

Relevant code: `src/warp_demo.cpp`, `src/cpu_pipeline.cpp`, `src/warp.cpp`,
`gpu/warp.cu`, and `src/image_io.cpp`. `make warp_test` opens the overview through
the existing image-viewer helper. Export filenames are zero-based; overview
labels are one-based. Repeated runs overwrite generated outputs; the manifest
and overview describe the current run, even if older numbered exports remain.

GPU stitching now retains downstream images on the device. See [GPU memory schedule](GPU_MEMORY.md) for transfers, timing scopes and staged/resident comparisons.
