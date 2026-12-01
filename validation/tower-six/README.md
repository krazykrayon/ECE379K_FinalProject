# Six-image tower stage benchmark

Measured November 30, 2026 (America/Chicago), source revision `dba19a9`.
Intel Core Ultra 9 185H, RTX 4050 Laptop GPU (6 GB), WSL, CUDA 12.4.
All numbers below are milliseconds and ratios of independent medians from three
measured runs after one warmup per mode. CPU worker counts are 1 and 8; CUDA mode
uses 8 CPU workers for registration. No affinity or controlled thermal state.

Inputs: IMG_0298 (anchor), IMG_0297, IMG_0299, IMG_0300, IMG_0302, IMG_0305.
These are EXIF-oriented, Lanczos-resized 1200x1600 lossless PNG copies, not the
original 4032x3024 JPEG inputs. Output: 2483x3420. Six pyramid levels, 1800 features
per image. The exact command, input/source hashes, machine and build details are
in `environment.json`; `runs.json` contains all twelve phase/registration reports.
Every run produced identical feature counts and image-to-anchor matrices.

## Per-stage scope

CPU columns are measured stage wall times, including allocation/validation work
inside those stages. GPU values are CUDA-event device-phase times, excluding
host setup, host layout conversion, transfers and device allocation. Therefore
these are CPU-stage/GPU-device-phase ratios, not a pure arithmetic-only comparison.
CPU-only stages have no GPU implementation; the CUDA mode runs these on CPU.
Small timing differences in serial stages are run-to-run variation.

| Stage | CPU1 ms | CPU8 ms | GPU device ms | CPU8 vs CPU1 | GPU vs CPU1 | GPU vs CPU8 |
|---|---:|---:|---:|---:|---:|---:|
| Feature detection | 862.99 | 428.72 | CPU | 2.01x | N/A | N/A |
| Feature matching | 4216.18 | 730.67 | CPU | 5.77x | N/A | N/A |
| Homography + overlap graph (serial) | 2.99 | 3.32 | CPU | 0.90x | N/A | N/A |
| Warp | 1338.03 | 588.59 | 51.55 | 2.27x | 25.96x | 11.42x |
| Mask/support preparation (serial) | 648.03 | 667.62 | CPU | 0.97x | N/A | N/A |
| Gaussian pyramids | 1581.27 | 1014.83 | 22.67 | 1.56x | 69.76x | 44.77x |
| Laplacian bands | 2862.42 | 1064.96 | 25.76 | 2.69x | 111.13x | 41.35x |
| Band weighting | 468.27 | 321.07 | 16.31 | 1.46x | 28.71x | 19.68x |
| Reconstruction | 1486.43 | 545.58 | 13.91 | 2.72x | 106.88x | 39.23x |

Times accumulate across six image warps and five sequential blends. Gaussian
includes A, B and mask pyramids; Laplacian includes A and B detail bands and the
coarse base. Homography also includes overlap-graph connection. Mask/support
preparation includes serial support extension; end-of-pipeline cleanup and some
validation/bookkeeping are included only in pipeline total.

## Complete operation timings

These include the actual overhead of using each backend, providing the practical
comparison alongside device-phase speedups. Pipeline excludes file I/O; process
includes startup, image decoding, PNG encoding and teardown. Totals and phase
medians are independent and do not necessarily sum exactly.

| Operation | CPU1 ms | CPU8 ms | CUDA mode ms | CPU8 vs CPU1 | CUDA vs CPU1 | CUDA vs CPU8 |
|---|---:|---:|---:|---:|---:|---:|
| Pipeline, excluding file I/O | 13824.26 | 5672.95 | 4327.49 | 2.44x | 3.19x | 1.31x |
| Complete process | 15064.92 | 6803.79 | 5530.56 | 2.21x | 2.72x | 1.23x |
| Warp call, including transfers/setup | 1338.03 | 588.59 | 739.30 | 2.27x | 1.81x | 0.80x |
| Blend call, including transfers/setup | 6674.71 | 3218.42 | 1731.86 | 2.07x | 3.85x | 1.86x |

The CUDA path still returns warp results to the host for mask/support preparation
and uploads them again for blending. The practical timings include this round
trip, serial interleaved/planar conversions and temporary allocation/release.

## Reproduce in WSL from finalproject

```sh
make compare LEVELS=6 FEATURES=1800 RUNS=3 IMAGES="data/tower/preview/IMG_0298.png data/tower/preview/IMG_0297.png data/tower/preview/IMG_0299.png data/tower/preview/IMG_0300.png data/tower/preview/IMG_0302.png data/tower/preview/IMG_0305.png"
```

Benchmark PNGs and individual reports remain in
`results/pipeline/20261201T001732672283Z/`.
