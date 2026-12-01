# GPU memory schedule

Registration remains on the CPU: decode inputs, detect features, match, estimate
homographies and calculate the canvas. CUDA stitching now uses the resident path
by default. Standalone warp and pyramid demos retain their host-returning APIs.

For each panorama, `gpu/resident.cu` allocates one reusable workspace:

1. Upload the first original image, warp it and extend its support on the GPU.
2. Upload each remaining original image once. Warp, prepare the mask/support,
   build Gaussian and Laplacian pyramids, mix and reconstruct on the GPU.
3. Retain the composite, coverage and accumulated weights between images.
4. Clear unsupported pixels and download the final RGB panorama and a 4-byte
   error/status word. No intermediate image is downloaded.

`gpu/warp.cu` supplies the same inverse-warp kernel to both standalone and
resident paths. `gpu/support.cu` contains mask, support-extension and final
clearing kernels. Support extension uses exact separable Manhattan-distance
scans with row-major seed ties, matching the CPU breadth-first reference.
`gpu/gaussian.cu`, `gpu/laplacian.cu` and `gpu/blend.cu` are reused unchanged.

Buffers are reused within a panorama, then freed when that call finishes. One
stream orders the stages; this change does not overlap images across streams.
Only the composite and current incoming layer are retained, rather than all
warped layers. Masks, weights, images and pyramids use float storage; support
scratch uses two int32 arrays, eight bytes per canvas pixel in total.

## Testing and comparison

The existing `make compare` now uses the resident path for its CUDA row. For a
paired comparison against the previous CUDA path, with alternating run order:

```bash
make compare_residency THREADS=12 LEVELS=6 FEATURES=1800 RUNS=3 IMAGES="${UT_IMAGES[*]}"
```

Reports, output PNGs, source/input/binary hashes and a median summary go under
`results/residency/`. The summary distinguishes complete process time, stitching
pipeline time, and downstream time (pipeline minus feature/matching/homography
intervals). Registration still runs in each process for both modes.

For an individual run use `--gpu-resident 1` (default) or `--gpu-resident 0`
(previous staged implementation) with `stitcher stitch ... --backend cuda`.

Pipeline and process totals remain host wall times. Resident kernel, support and transfer stage
fields are CUDA event intervals (allocation remains host wall time), identified by `downstream_timing` in the JSON;
they should not be presented as directly equivalent to staged host wall stage
fields. `mask_preparation` includes support extension and now executes on the
GPU. `warp_kernel` includes conversion to planar layout. Warp downloads and
blend uploads are zero. The final clear, layout conversion and download are
charged to blend `download`. Workspace allocation is charged once to blend
`allocation`. `host_wait` overlaps device execution and must not be added again.

`ctest --test-dir build-cuda --output-on-failure` includes 54 exact GPU support
fill fixtures against CPU BFS (holes, ties, random masks, thin shapes, full and
empty support), plus full CPU/staged-CUDA/resident-CUDA image comparisons.

The benchmark subprocess calls support Python 3.6, including TACC's system
Python. For A100 builds pass `-DCMAKE_CUDA_ARCHITECTURES=80`; use a compiler
version supported by the loaded CUDA toolkit. Make recipes accept `PYTHON=...`.

## Local measured result, December 1, 2026

WSL, Intel Core Ultra 9 185H, RTX 4050 Laptop 6 GB, 12 CPU workers, six pyramid
levels. One warmup and three measured runs per mode, alternating measured order.
UT used the six prepared previews and 1800 features; boat used the three original
JPEGs and 1200 features. These speedups compare against the previous CUDA path,
not against CPU1 or CPU12. No TACC run was performed by this implementation task.

| Sample | Old GPU pipeline ms | Resident pipeline ms | Pipeline speedup | Process speedup |
|---|---:|---:|---:|---:|
| UT | 2429.48 | 1031.51 | 2.36x | 1.64x |
| Boat | 3817.40 | 1078.40 | 3.54x | 1.56x |

Downstream wall time (pipeline minus registration intervals) improved 4.51x for
UT and 4.70x for boat. Both final PNGs were pixel-identical between staged and
resident paths. Raw data is under `results/residency-ut/20261201T175956263901Z/`
and `results/residency-boat/20261201T180020579737Z/`, with pixel comparison evidence
in `results/residency-output-check.json`. Results are local ignored artifacts.
The final CUDA build passed all 13 CTest tests; CPU-only passed all 11.
