# GPU-accelerated multiresolution image stitcher

ECE379K project implementation, alongside the original proposal in `proposal-source/`.
The core is dependency-free C++20: multithreaded feature detection/matching,
robust projective registration, multi-image canvas warping, Gaussian/Laplacian
blending, deterministic test scenes, and a CLI. An optional CUDA backend
accelerates blending through the same floating-point image contract.

CPU and CUDA implementations are tested locally. CUDA 12.4 in WSL passes CPU/GPU
parity through 4K and Compute Sanitizer memory, race and initialization checks.
The local 4K blending benchmark measured 3.34x CUDA speedup over one CPU thread,
including allocation and transfers. Native multi-image registration has also
stitched three real 10-megapixel photos into a 34.6-megapixel panorama; see
[native pipeline details](docs/NATIVE_PIPELINE.md).

## Build and test

The working CUDA build on this machine uses the existing WSL installation. From
PowerShell in this project directory:

```powershell
wsl bash scripts/build-linux.sh --cuda --test
wsl ./build-linux-cuda/stitcher benchmark --width 3840 --height 2160 --backend all --threads 8 --iterations 7
```

Directly in a Linux/WSL shell, use `bash scripts/build-linux.sh --cuda --test`.
This build requires `g++`, `nvcc`, and Python 3; CMake is optional. The default
CUDA architecture is `sm_89`; override with `STITCH_CUDA_ARCH=sm_XX` for another
GPU. Use `CXX`, `NVCC` and `STITCH_BUILD_DIR` to override compiler/output choices.
Omit `--cuda` for a CPU-only `build-linux/` build. When a GPU is usable, the
CUDA test run also exercises CUDA stitching, coverage and benchmark CLI paths.

On this Windows machine, MSYS2 `g++` is available; no CMake installation is needed
for the fallback build:

```powershell
./scripts/build.ps1 -Test
./build/stitcher.exe --help
```

For Linux, Windows with Visual Studio, or another C++20 toolchain using CMake:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

With a multi-configuration generator, executables are under `build/Release/`.
Python 3 enables the CLI integration test; the C++ tests have no Python dependency.
The checked-in CI configuration defines Linux and Windows CPU builds. Local
validation uses PowerShell/g++, Linux/WSL direct builds and a Windows MinGW CMake
build. Native MSVC/CUDA and hosted CI runs remain unverified.

For CUDA, install the CUDA Toolkit and use its supported host compiler. On Windows,
run from the Visual Studio developer terminal:

```sh
cmake -S . -B build-cuda -DSTITCH_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --config Release --parallel
ctest --test-dir build-cuda -C Release --output-on-failure
```

`89` is for the local RTX 4050; change it for other GPUs. See
[CUDA implementation and validation](docs/CUDA.md), including Compute Sanitizer.
CUDA is opt-in; asking a CPU-only executable for CUDA produces an error.

## Automatically register and stitch multiple photos

```powershell
wsl ./build-linux-cuda/stitcher panorama panorama.ppm a.ppm b.ppm c.ppm --backend cuda --threads 8 --diagnostics panorama.json
```

The `panorama` command detects multiscale Harris corners and oriented gradient
histogram descriptors, matches all pairs, rejects outliers using native normalized
DLT/RANSAC homographies, constructs a maximum spanning overlap tree, and inverse
warps/blends images into the first image's frame. Inputs may be unordered, but
their overlaps must form a connected graph. No OpenCV routines are used by this
C++ pipeline. Registration, descriptor matching and warping run on CPU; blending
uses the selected CPU/CUDA backend.

Diagnostics include features, pair matches/inliers, reprojection error, transforms,
composition order and stage timing. Defaults are 1200 features per image, a
1200-pixel registration image limit, and a 40-megapixel canvas limit. Run `--help`
for tuning flags. Disconnected or unsafe geometry fails explicitly.

To reproduce the real-photo example (download helper requires Pillow):

```powershell
python scripts/fetch_samples.py data/external/boat-example --count 3
wsl ./build-linux-cuda/stitcher panorama boat-panorama.ppm data/external/boat-example/boat1.ppm data/external/boat-example/boat2.ppm data/external/boat-example/boat3.ppm --backend cuda --threads 8 --diagnostics boat-report.json
```

These are planar homographies with sequential multiband composition. Bundle
adjustment, cylindrical/spherical camera projection, exposure compensation,
moving-object deghosting and seam optimization remain outside this implementation.
Large parallax or very wide rotations can still fail. Empty canvas regions are
black in PPM output.

## Generate and stitch a translation-only pair

```powershell
./build/stitcher.exe generate data/generated/example --width 640 --height 360 --dx 213 --dy -21 --seed 379
./build/stitcher.exe stitch data/generated/example/a.ppm data/generated/example/b.ppm output.ppm --threads 8
```

The generator writes exact overlapping scene crops plus `truth.json`. The stitcher
estimates integer translation by coarse-to-fine normalized correlation. To bypass
registration, supply `--dx 213 --dy -21`. B's pixel `(x,y)` belongs at
`(x+dx,y+dy)` in A's coordinate frame. `--max-shift` controls the automatic search
(default 256 pixels); it requires texture and at least 25% overlap. Repeated
patterns, rotation, perspective, motion, parallax and subpixel shifts are outside
this native baseline's supported model.

The stitcher prepares edge-extended canvases, blends with a Gaussian mask pyramid,
and clears uncovered corners. Outputs refuse to overwrite existing files. Inputs
are P6 binary PPM, 8-bit or 16-bit; output is 8-bit PPM. Float images are blended
without clipping or gamma conversion; file output clips to `[0,1]`.

For externally aligned image pairs and a single-channel P5 PGM mask:

```powershell
./build/stitcher.exe blend aligned/a.ppm aligned/b.ppm aligned/mask.pgm panorama.ppm --coverage aligned/coverage.pgm --levels 5 --threads 8
```

Mask one selects A; zero selects B. Add `--backend cuda` in a CUDA-enabled build.
This is also the integration boundary for independent CPU alignment work.

## Real photos and reference registration

[Dataset notes](docs/DATASETS.md) link public OpenCV stitching samples. No external
photographs are bundled. To convert a local photo or generate exact translated
crops of it, use the optional Pillow helper:

```sh
python scripts/prepare_photo.py photo.jpg data/photo-crops --width 640 --height 480 --dx 200 --dy 20
```

The optional OpenCV reference harness estimates a homography and exports aligned
inputs for the C++ blender:

```sh
python scripts/register_pair.py photo-a.jpg photo-b.jpg data/registered
./build/stitcher.exe blend data/registered/a.ppm data/registered/b.ppm data/registered/mask.pgm panorama.ppm --coverage data/registered/coverage.pgm
python tests/test_registration.py
```

This harness uses OpenCV SIFT/matching/RANSAC/warping as a **testing reference**,
separate from the project's native CPU registration implementation. It requires
Python packages `opencv-python` and `numpy`; the crop helper requires `Pillow`.
They are optional and excluded from C++ performance timing.
Configure CMake with `-DSTITCH_TEST_OPENCV=ON` to include its tests and the
registration-to-C++-blender integration check. For the same integration test
directly in PowerShell, set `$env:STITCH_TEST_EXECUTABLE='./build/stitcher.exe'`
before running `python tests/test_registration.py`.

## Benchmark

```powershell
./build/stitcher.exe benchmark --width 3840 --height 2160 --levels 5 --threads 8 --iterations 5
python scripts/benchmark.py build/stitcher.exe --threads 8 --iterations 5 --output results
```

Use `--backend all` for serial CPU, multithread CPU, and CUDA. Each case is warmed
up, repeated, and checked against the single-thread float reference. CSV records
median/p95 host wall time, speedup, max absolute error and RMSE. CUDA also records
median upload/compute/download event durations; CPU event columns are zero.
Wall times include validation, allocation, blending and CUDA transfers, and exclude
I/O, scene generation, alignment and output comparison. The sweep helper saves
CSV and machine/compiler/GPU metadata. Do not compare kernel-only time to the
single-thread baseline or claim the 3x GPU target from CPU results.

[Local validation and measurements](docs/VALIDATION.md) include the initial CPU
results. `results/`, generated images and build products are ignored by Git.

For full native panorama timing, including registration, warping, blending,
startup and file I/O, run in WSL/Linux:

```sh
python3 scripts/benchmark_panorama.py build-linux-cuda/stitcher a.ppm b.ppm c.ppm --cuda --iterations 3
```

This launches fresh processes and reports both stage timing and external process
wall time. Its timing scope differs from the warmed blending microbenchmark.

## Library and next work

- `include/stitch/image.hpp`: row-major interleaved float images; arbitrary positive
  channel count, RGB convention `[0,1]`.
- `include/stitch/blend.hpp`: Gaussian downsample, bilinear expansion, and
  `blend_pair(a,b,mask,levels,threads)`.
- `include/stitch/cuda_blend.hpp`: `blend_pair_cuda` and device timing diagnostics.
- `include/stitch/alignment.hpp`: synthetic crops, translation estimation, canvas
  preparation and coverage.
- `include/stitch/features.hpp`: native multiscale corners, descriptors and matching.
- `include/stitch/homography.hpp`: normalized DLT, deterministic RANSAC and geometry.
- `include/stitch/warp.hpp`: bounded multithreaded projective warping and support fill.
- `include/stitch/panorama.hpp`: overlap graph registration and multi-image composition.

Both backends use separable `[1,4,6,4,1]/16` Gaussian filters, clamped borders,
even-coordinate decimation, ceiling-sized levels and explicit-size bilinear
expansion at `(x/2,y/2)`. This expansion differs from OpenCV's `pyrUp`, so OpenCV
multiband output is not a bitwise oracle. `levels` includes the finest level and
stops at 1x1. CPU thread counts produce identical arithmetic results.

Next milestones: profile allocation/transfer/kernel costs, evaluate broader photo
sets and measured peak memory, verify native MSVC/CUDA builds, and consider global
registration refinement, camera projection and exposure/seam improvements.
