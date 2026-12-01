# GPU overhead and support preparation optimization

Final measured revision: `a9ac475` on local branch `final`. Baseline: `0d5faea`,
the prior CPU-optimized version. No push was performed.

## Changes

- CUDA blend uploads native interleaved inputs, converts channels with
  `gpu/layout.cu`, runs the unchanged planar pyramid kernels, converts the final
  image back on-device, and downloads directly into its output Image. One device
  staging buffer serves both inputs and final output, ordered on the same stream.
  This removes the old CPU planar packing/unpacking loops and host pack buffers.
- CUDA host validation uses the persistent CPU pool through `src/validation.cpp`.
  The panorama passes its CPU worker count to warp/blend validation; standalone
  callers retain a default of one. CPU and CUDA math/validation contracts agree.
- Mask merging was already parallel in the prior revision. Support boundary
  collection and final coverage clearing are now parallel too. Boundary rows are
  concatenated in original row-major order, preserving BFS ties. The BFS queue
  reserves its known final size once. Serial calls avoid per-row temporary queues.
- GPU host validation is kept in a separate translation unit; `src/cpu_blend.cpp`
  is byte-identical to the baseline source. An initial experiment put a wrapper
  there and observed a CPU1 timing regression. It was removed before accepting
  these final results; the initial summary and metadata are retained separately.

This does not introduce CUDA Graphs or claim a measured launch-latency reduction.
It adds three small layout launches per blend, targeting the much larger observed
CPU conversion/setup cost. Masks/support still pass through host memory, the BFS
traversal itself remains serial, and device pyramid buffers are allocated per
blend. Keeping all intermediates device-resident remains a larger next step.

## Validation

- All 11 CUDA release tests, 10 CPU-only tests and 10 ThreadSanitizer tests passed.
- New tests exercise genuinely parallel support collection with exact serial
  equality, invalid worker counts, and worker-thread validation errors.
- Compute Sanitizer memcheck/initcheck on the new layout path reported zero
  errors; racecheck reported zero hazards. Those raw logs are included. Layout
  kernels were unchanged by the subsequent host validation/queue refinement.
- All 24 benchmark calls produced identical feature counts and image-to-anchor
  matrices. CPU before/after PNGs bit-identical: **True**;
  CUDA before/after PNGs bit-identical: **True**.

## Measured results

Core Ultra 9 185H, RTX 4050 Laptop GPU, WSL; same portable release flags, no native
tuning or fast-math. Six upright 1200x1600 tower PNGs, 1800 features, six pyramid
levels, 2483x3420 output. Each case uses one warmup plus three measured runs in
shuffled rounds (seed 379). No explicit affinity or controlled thermal state.
No other builds/tests ran during timing. Pipeline excludes image I/O.

| Mode | Before pipeline (s) | After pipeline (s) | Speedup | Time reduction |
|---|---:|---:|---:|---:|
| cpu1 | 10.723 | 10.669 | 1.01x | 0.5% |
| cpu8 | 4.806 | 4.783 | 1.00x | 0.5% |
| cuda8 | 3.759 | 2.587 | 1.45x | 31.2% |

All-after comparison:

| Mode | Pipeline (s) | Speedup vs current CPU1 |
|---|---:|---:|
| cpu1 | 10.669 | 1.00x |
| cpu8 | 4.783 | 2.23x |
| cuda8 | 2.587 | 4.12x |

CUDA-mode phase medians, milliseconds:

| Phase | Before | After |
|---|---:|---:|
| Features | 399.45 | 396.01 |
| Matching | 293.04 | 314.18 |
| Warp wall | 749.15 | 740.54 |
| Mask/support | 473.19 | 397.62 |
| Blend wall | 1798.79 | 691.93 |
| Host layout conversion | 1119.68 | 0.00 |
| Allocation | 31.29 | 234.24 |
| Upload interval | 139.26 | 149.07 |
| Download interval | 58.79 | 64.06 |

Upload/download intervals now include device channel conversion. `pack_ms` is
zero because blend host conversion is removed; standalone pyramid export retains
its old host conversion path. Allocation now includes host output Image creation
plus temporary device/stream resources; the old host-buffer allocations had been
included in `pack_ms`. Total wall time includes all costs, so the improvement is
not a relabeling of work. Phase medians are independent and do not sum exactly.

One extra full RGB frame is allocated on-device as staging (about 97 MiB for this
canvas), trading VRAM for fewer CPU buffers/scans. Larger canvases can reach device
memory limits sooner. These are exploratory laptop results, not cluster claims.

## Evidence and reproduction

`summary.csv` contains per-stage medians and pipeline min/max; `samples.csv` has
every measured sample; `runs.json` contains all 24 reports. `environment.json`
records exact commands, ordering, hardware, caches and source/input/binary hashes.
The script used is `benchmark.py`: from finalproject it expects the baseline
executable/cache in `build/gpu-overhead-baseline/` and the new CUDA build in
`build-cuda/`. Rebuild `0d5faea` separately with matching release flags to recreate
that baseline. Tower source/preparation records are in `validation/tower-six/`.
Local PNGs and individual reports are under `results/gpu-overhead/20261201T011937924501Z/`.
