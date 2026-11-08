# Local validation

Test date: November 8, 2026 (America/Chicago). The original repository contained
the proposal and reference PDFs, with no implementation. Existing modifications
to proposal files were preserved. This document describes the new working tree;
the prior Git HEAD alone does not contain this implementation.

## Executed checks

- `./scripts/build.ps1 -Test`: optimized g++ builds; CPU pyramid/blending,
  alignment, Netpbm I/O and CLI integration tests passed.
- CPU properties: analytic filter taps/borders, constant preservation, weighted
  one-level result, mask endpoints, identity reconstruction, complementary masks,
  odd/tiny/one-dimensional images, 1/3/4 channels, excessive pyramid depths,
  actual multithread work and bit-identical serial/parallel output, malformed
  storage/nonfinite samples/invalid parameter rejection.
- Alignment: signed shifts, affine exposure change, deterministic thread results,
  12 wide-shift regression scenes, large search bounds, a 16384x1 thin image,
  coverage and support-aware canvas preparation. Additional exploratory random
  scenes informed nonperiodic multiscale test textures.
- I/O: P6 RGB and P5 masks, 8/16-bit normalization, comments, CRLF headers,
  whitespace raster bytes, quantized roundtrip, malformed/truncated files.
- CLI: generate -> estimate -> stitch matches known translation; standalone
  mask blending, coverage clearing, benchmark CSV, invalid options and output
  overwrite protection.
- Local demo: generated 640x360 views with `(dx,dy)=(213,-21)`; automatic alignment
  recovered exactly and produced an 853x381 panorama.
- Optional Pillow crop helper: 300x200 crops with `(dx,dy)=(101,-23)` recovered
  exactly through the native CLI.
- Optional OpenCV perspective reference: three unit tests passed, including
  export -> C++ mask blending -> coverage clearing. The synthetic perspective
  case recovered its known inverse homography with 0.0494 px maximum corner
  error and 1320 RANSAC inliers. This is external reference code, not evidence
  that the native translation estimator supports perspective geometry.

The subsequent CUDA run used the existing WSL installation. CUDA compilation,
CPU/GPU parity, CUDA CLI integration and Compute Sanitizer passed, as detailed
below. A later project-local CMake installation enabled the Windows MinGW build;
all nine CTest entries passed, including the optional OpenCV reference test.
Hosted CI and native Windows MSVC/CUDA remain to be verified.

## CPU performance

Windows 11, Intel64 Family 6 Model 170 Stepping 4, 22 logical CPUs reported by
Python; GCC 13.2.0 (MSYS2 UCRT64), `-std=c++20 -O3 -pthread`. GPU present:
NVIDIA RTX 4050 Laptop GPU, 6141 MiB, driver 566.26 (unused in these CPU runs).

Five-level RGB blending, five timed iterations after warmup, fixed procedural
inputs with an affine exposure mismatch and a horizontal weight ramp. Scene
generation, canvas preparation, I/O and correctness comparison are excluded.
Each row was checked against the serial float output; all max errors and RMSE
were zero. Times include CPU validation, allocations and blending.

| Canvas | 1 thread median | 8 threads median | CPU speedup |
| --- | ---: | ---: | ---: |
| 640x360 | 9.598 ms | 6.885 ms | 1.39x |
| 1920x1080 | 97.149 ms | 46.963 ms | 2.07x |
| 3840x2160 | 373.828 ms | 178.569 ms | 2.09x |

Raw measurements: [cpu-local.csv](benchmarks/cpu-local.csv). Full local run
metadata is in the ignored `results/final/20261108T062035506782Z.json`.
These are exploratory laptop timings, not a controlled study; CPU frequencies,
thermal state, core placement, compiler and OS affect results. Five samples are
insufficient for reliable tail-latency characterization (p95 is their maximum).
These initial Windows CPU measurements are separate from the WSL CPU/GPU
comparison below; do not mix their baselines.

The CPU implementation avoids worker creation for small pyramid levels, borrows
finest-level inputs, and fuses reconstruction. Relative to the initial unfused
implementation, these changes remove approximately 506 MiB of peak image
temporaries at 4K by storage accounting; no measured peak RSS claim is made.

## Remaining evidence

Run CMake/CTest on additional Linux/MSVC toolchains. Profile transfer, allocation
and kernel costs before optimizing the CUDA path further.
Evaluate photographs, perspective registration, exposure seams and measured peak
memory independently of the exact synthetic translation tests.

## WSL CUDA validation and performance

The existing WSL toolkit was accessible after running outside the default
Windows sandbox: CUDA 12.4.131, g++ 15.2.0, Python 3.14.4, WSL kernel
`6.6.114.1-microsoft-standard-WSL2`, same RTX 4050 and driver 566.26.
`bash scripts/build-linux.sh --cuda --test` compiled and passed CPU/CUDA tests.
The explicit GPU CLI integration test also passed.

With `STITCH_CUDA_TEST_4K=1`, Compute Sanitizer memcheck and initcheck each reported
zero errors; racecheck reported zero hazards, zero errors and zero warnings.
The CUDA test includes random normalized inputs/masks, 1/3/4 channels, mask
endpoints, constants, hard masks, odd/tiny/one-dimensional shapes, pyramid depths,
1080p and 4K reference comparisons and timing/validation checks.

Command:

```sh
python3 scripts/benchmark.py build-linux-cuda/stitcher --backend all --threads 8 --iterations 7 --output results/cuda-wsl
```

All three backends use the same optimized executable, input and five-level
configuration. Seven timed iterations follow a warmup for each backend. Median
host times include validation, allocation, blending and GPU transfers. They
exclude scene generation, alignment, file I/O and reference comparison.

| Canvas | CPU 1 thread | CPU 8 threads | CUDA | CUDA vs CPU 1 thread |
| --- | ---: | ---: | ---: | ---: |
| 640x360 | 8.739 ms | 6.077 ms | 5.795 ms | 1.51x |
| 1920x1080 | 84.664 ms | 36.610 ms | 29.845 ms | 2.84x |
| 3840x2160 | 423.793 ms | 217.436 ms | 126.959 ms | 3.34x |

The maximum CUDA absolute error was `2.98e-7`; 4K RMSE was `3.88e-8`. CPU
multithread results matched serial exactly. At 4K, CUDA event medians were
27.317 ms upload, 8.297 ms compute and 10.797 ms download. Their sum is smaller
than host wall time because the host measurement includes other work such as
validation, allocation and pageable-memory staging. Event medians are separately
computed and should not be treated as an exact decomposition of median wall time.

The 4K blending experiment exceeds the proposal's 3x single-thread speedup
threshold on this laptop. It does not establish a 3x full stitching pipeline
speedup or performance on real photo datasets. These remain exploratory timings,
with the same thermal/scheduling limitations as the earlier CPU run.

Raw measurements: [cuda-wsl.csv](benchmarks/cuda-wsl.csv).
Machine/compiler/GPU parameters and commands:
[cuda-wsl-environment.json](benchmarks/cuda-wsl-environment.json).

## Native perspective and multi-image implementation

The previously missing CPU feature detection/matching, projective estimation,
warping and multi-image composition now exist in native C++20. See
[architecture, tests and prior art](NATIVE_PIPELINE.md). The separate `stitch`
translation command remains available; the new `panorama` command uses the full
native registration path.

Executed checks include:

- Windows MinGW CMake release build: all nine CTest entries passed (blending,
  translation, I/O, features, homography, warp, panorama, CLI, OpenCV reference).
- WSL CUDA direct build: all CPU/CUDA tests and native panorama CLI checks passed.
- Compute Sanitizer memcheck on the native registration-to-CUDA panorama command:
  zero errors.
- AddressSanitizer and UndefinedBehaviorSanitizer: native three-image chain,
  perspective, deterministic threading, disconnected-input and composition tests
  passed without reports.
- Synthetic unordered three-image overlap chain: zero transform error after
  translation-vs-projective model selection; full perspective case: 0.179 px
  maximum tested-point error. Complete serial/parallel outputs matched exactly.
- Regressions cover invalid blend callback output and dangling diagnostics
  symlinks, in addition to storage/geometry/canvas limits and overwrite protection.

### Real-photo full-pipeline timing

Inputs: OpenCV boat1/2/3, each 3888x2592, downloaded from the upstream stitching
test set. URL, date, dimensions and SHA-256 records:
[native-photo-sources.json](benchmarks/native-photo-sources.json).
All runs produced an 8425x4110 canvas using native feature matching and projective
registration; OpenCV was not used in the executable. Pillow only converted input
JPEG files into PPM before measurement.

Three fresh CLI processes per case, no warmup excluded. The following are medians
from the WSL build on the same laptop. Process wall time includes startup/teardown,
registration, full-resolution CPU warping, blending and PPM input/output. CUDA
cases use eight CPU threads for registration/warping and CUDA for blending.

| Backend | CPU threads | Registration | Warp/composition | Full process wall |
| --- | ---: | ---: | ---: | ---: |
| CPU | 1 | 1.727 s | 16.159 s | 23.169 s |
| CPU | 8 | 0.899 s | 9.569 s | 15.154 s |
| CPU + CUDA | 8 | 0.920 s | 8.391 s | 13.566 s |

The full-process speedup is approximately **1.71x** versus one CPU thread and
**1.12x** versus eight CPU threads. These results do not meet a 3x *full-pipeline*
target. They coexist with the earlier 3.34x *blending-only* result because CPU
warping, support handling, registration and file I/O remain in the full pipeline.
Stage medians are independent statistics and need not add to median process wall.

These are exploratory measurements on one three-photo dataset, with only three
repetitions, no controlled clock/thermal state and input/output on the Windows
filesystem mounted in WSL. They are not a broad panorama-quality benchmark.
Perspective canvas distortion, exposure differences and moving water remain
visible limitations to evaluate beyond feature reprojection residuals.

Raw timing: [native-panorama.csv](benchmarks/native-panorama.csv).
Per-run transforms, match/inlier diagnostics and timing scope:
[native-panorama-runs.json](benchmarks/native-panorama-runs.json).
