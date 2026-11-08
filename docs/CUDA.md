# CUDA blending backend

`blend_pair_cuda` implements the same pyramid operations and mask convention as
the CPU reference. The CUDA backend accepts host-resident float images and a
one-channel mask, uploads them once, builds Gaussian pyramids, blends Laplacian
levels, reconstructs on the GPU, and downloads the final image. A mask of one
selects A; zero selects B. No image values are clamped during blending.

The horizontal and vertical Gaussian kernels use `[1,4,6,4,1]/16`, clamped image
boundaries and samples at even source coordinates. Pyramid dimensions use ceiling
division. Reconstruction uses bilinear sampling at `(x/2,y/2)` with clamped
coordinates and explicitly specified destination dimensions, including odd image
sizes. Levels stop at 1 by 1. Kernels support interleaved channel counts greater
than zero; the mask always has one channel.

The initial implementation favors direct comparison and correctness. Each call
owns its stream and allocations, uses a reusable Gaussian scratch buffer, and
reuses the A pyramid for reconstruction. Laplacian subtraction and mask blending
are fused. All CUDA calls and kernel launches are checked; asynchronous errors
surface during stream synchronization. Exceptions release allocated resources.
There are no global mutable buffers, device resets, or changes to the active
CUDA device.

## Building and checking

A CUDA Toolkit with `nvcc` and a compatible host C++ compiler is required. On
Windows, use the Visual Studio developer terminal with the toolkit on PATH;
the installed NVIDIA display driver alone does not provide `nvcc`. Configure
the repository with CUDA enabled using the root README's CMake instructions.
Set `CMAKE_CUDA_ARCHITECTURES` to the target GPU's compute capability when
building elsewhere. The local RTX 4050 uses architecture `89`.

`test_cuda` compares CPU and GPU output for random inputs, constant images,
zero/one masks, hard seams, odd dimensions, single rows/columns, levels beyond
1 by 1, one/three/four channel images, and a 1920 by 1080 frame. Set the environment
variable `STITCH_CUDA_TEST_4K=1` to additionally compare a 3840 by 2160 RGB frame;
this exceeds the launch grid's thread count and exercises repeated grid-stride
iterations. Maximum absolute allowed error is
`2e-5` for inputs in `[0,1]`; small differences from GPU fused arithmetic are
expected. It also checks input rejection and nonnegative timing fields. Without
a usable CUDA device the executable returns `77`, which CTest should mark skipped.
Run a CUDA-enabled CTest build and additionally run:

```text
compute-sanitizer --tool memcheck ./test_cuda
compute-sanitizer --tool racecheck ./test_cuda
```

The exact executable path may include `build/` and a configuration directory.
These checks have now passed locally under WSL, including the optional 4K case;
see the verification record below.

## Measuring performance

`CudaTimings` reports CUDA-event durations for upload, GPU computation and
download, plus host wall time from entry through validation, allocation,
execution and buffer release. Stream/event destruction occurs after the host
timestamp. Transfers currently use ordinary pageable host vectors; event transfer
times are diagnostic and do not capture all host staging costs. Use host wall
time when comparing to CPU end-to-end latency. Warm up the CUDA context and run
multiple repetitions; report median times, image dimensions, pyramid depth,
thread count, GPU/toolkit versions, and transfer-inclusive versus compute-only
results separately. Do not infer the proposal's 3x speedup goal from kernel-only
measurements.

Memory includes A/B Gaussian pyramids, a one-channel mask pyramid, blended
Laplacian levels, and one Gaussian scratch buffer. Full-frame padded inputs can
consume substantial memory at large panorama sizes. Device allocation failure
raises an exception; no silent CPU fallback occurs. Buffer pooling, pinned
transfers, alternate launch shapes and profiling are follow-up optimizations.

## Local verification status

Verified on November 8, 2026 using the existing WSL CUDA installation:

- RTX 4050 Laptop GPU, 6141 MiB, Windows driver 566.26.
- WSL kernel `6.6.114.1-microsoft-standard-WSL2`, CUDA compiler 12.4.131,
  Ubuntu g++ 15.2.0 for host C++.
- `bash scripts/build-linux.sh --cuda --test`: CUDA compilation, CPU tests,
  CPU/GPU parity and CLI tests passed.
- `STITCH_CUDA_TEST_4K=1 compute-sanitizer --tool memcheck --error-exitcode 1 ./build-linux-cuda/test_cuda`:
  passed, zero errors.
- Same command with `--tool racecheck`: zero hazards, errors or warnings.
- Same command with `--tool initcheck`: passed, zero errors.
- `python3 tests/test_cli.py build-linux-cuda/stitcher --cuda`: CUDA stitching,
  masked blending, coverage clearing and benchmark reporting passed.

Seven-iteration 4K blending medians: serial CPU 423.793 ms, eight-thread CPU
217.436 ms, CUDA 126.959 ms. CUDA achieved 3.34x speedup versus the serial CPU
in this experiment, including allocations and transfers. Maximum float output
error versus CPU was `2.98e-7`. GPU compute-event median was 8.297 ms; it is not
the end-to-end CUDA latency. See [validation](VALIDATION.md) and
[raw measurements](benchmarks/cuda-wsl.csv).

The native Windows CUDA 13.5 toolkit is installed, but a supported MSVC toolchain
was not found. Native Windows CUDA remains unverified; Windows MinGW CPU CMake
tests now pass. WSL is the tested CUDA execution path. No driver or global
environment changes were needed.

The new native `panorama` command also uses this backend for multi-image blending.
On three real 10-megapixel photos it produced a 34.6-megapixel canvas; full
pipeline CPU/CUDA measurements are in [validation](VALIDATION.md). That pipeline
includes CPU registration, warping/support handling and file I/O, so its speedup
is smaller than the blending microbenchmark.
