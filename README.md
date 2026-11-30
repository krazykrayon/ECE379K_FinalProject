# Image stitcher

C++20 CPU registration and CUDA multiband blending, with one image contract and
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

Architecture 89 is for the development RTX 4050. Use the target GPU's architecture
when building elsewhere. Omit `STITCH_CUDA` for CPU-only builds. Windows CPU builds
also work with CMake/MinGW or a C++20 MSVC toolchain. The CUDA development path is
WSL. From PowerShell in this checkout, prefix Linux commands with `wsl`.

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
| `src/homography.cpp` | Normalized DLT, deterministic RANSAC and matrix operations |
| `src/warp.cpp` | Bounded inverse projective warp and coverage/edge weights |
| `src/cpu_blend.cpp` | Serial/multithreaded numerical reference for all blend stages |
| `gpu/pipeline.cu` | Upload, Gaussian, Laplacian, band mix, reconstruct, download |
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
new layer is inverse-warped on CPU and combined with the accumulated image using
an edge-distance mask. Invalid support is extended before filtering and cleared
from the final image.

The calling CPU thread launches the CUDA stages on one stream, then waits for
completion before using the output. Explicit copies use pageable host vectors.
There is no transfer/compute overlap in this version. Device buffers and stream
lifetimes use RAII. A completion guard drains queued copies on exception paths.

CPU workers read immutable inputs and write separate rows/features. Dynamic
feature work uses a relaxed atomic work index; it hands each index to exactly one
worker. Worker joins complete a stage before dependent data are read. Warping and
the reference blender partition output rows. Each GPU sample has one writer;
stream ordering makes producer/consumer stages safe. No shared-memory kernels are
used.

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
generation, file I/O and reference comparison are excluded. The CUDA CSV thread
count is 1 for its serial host pack/launch work. GPU event times and host wait
measure overlapping intervals and must not be summed together.

For a full-pipeline measurement use `stitch --report result.json`. Its pipeline
wall time excludes image I/O, which has its own field. Repeated CLI process wall
time includes startup, decoding, PNG encoding and teardown. Registration/warping
stay on CPU for both backends.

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
- Homography and inverse warping come from the shared implementation, cleaned up
  here. Integration, the reference blend, CLI and tests were developed with Codex
  assistance. Changes preserve source attribution rather than assigning new team
  authorship claims.
- Prior art includes Harris and Stephens (1988), Lowe (2004), Arandjelovic and
  Zisserman (2012), normalized DLT/RANSAC, Brown and Lowe (2007), and Burt and
  Adelson (1983). Existing proposal references remain in `proposal-source/ref.bib`.

The geometry is planar, with spanning-tree initialization. Bundle adjustment,
parallax correction, camera projection, exposure compensation and optimized seams
are outside this implementation. The default canvas limit is 40 megapixels;
large host/device allocations can still fail. Device memory is released on
failure. Native Windows CUDA, cluster measurements and broad real-image quality
remain to be established on the team's target environments.
