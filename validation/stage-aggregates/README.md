# Aggregate stage speedups and focused thread sweep

Current code: `fa6bdce` on local `final`, measured November 30, 2026 (America/Chicago).
Core Ultra 9 185H, 16 physical cores / 22 logical processors, RTX 4050 Laptop GPU,
WSL. The same CUDA-enabled release executable runs all CPU and CUDA cases. Portable
release flags, native tuning OFF. CPU modes perform no GPU work.

Six upright 1200x1600 tower PNGs: 0298 (anchor), 0297, 0299, 0300, 0302, 0305.
Six pyramid levels, 1800 features, 2483x3420 output. One warmup per case and three
measured samples, shuffled by round with seed 379. OS scheduling, no affinity or
controlled thermal state. All 40 registrations agreed exactly. Last-run PNGs
were identical across worker counts within CPU: True; CUDA: True.

Aggregates are formed by adding their component times **within each run**, then
taking the median. They are not sums of independently reported medians.

## Stage comparison using eight CPU workers

All times in milliseconds. CPU values are stage wall time. GPU values for warp
and pyramids are CUDA-event device-phase time, excluding host setup, allocation,
layout/transfer work and CPU validation. CPU stages include their internal
allocation/validation overhead, so these ratios are not pure arithmetic-only
comparisons. Feature detection/matching and homography have no GPU implementation.
The CUDA path runs those on the CPU with its requested worker count.

| Aggregate | CPU1 ms | CPU8 ms | GPU device ms | CPU8 vs CPU1 | GPU vs CPU1 | GPU vs CPU8 |
|---|---:|---:|---:|---:|---:|---:|
| Feature detection + matching | 2701.36 | 697.00 | CPU stage | 3.88x | N/A | N/A |
| Homography + overlap graph | 3.08 | 3.58 | CPU stage | Serial | N/A | N/A |
| Image warp | 1465.64 | 577.42 | 50.59 | 2.54x | 28.97x | 11.41x |
| Gaussian + Laplacian pyramids | 4272.78 | 1986.34 | 48.42 | 2.15x | 88.24x | 41.02x |

Gaussian/Laplacian includes A/B/mask Gaussian reductions and A/B Laplacian bands,
summed across five blends; weighting and reconstruction are excluded. Warp sums
six image warps. Homography timing also includes connecting the overlap graph and
remains serial. Small differences in homography timing are run-to-run variation.

## Thread sweep

CPU worker count is a limit: small passes use fewer workers. It does not change
CUDA block/grid dimensions. Pipeline times below exclude image I/O; the raw
records also include process/file I/O times.

| CPU worker limit | CPU pipeline (s) | CUDA pipeline (s) |
|---|---:|---:|
| 1 | 11.355 | 4.921 |
| 8 | 4.677 | 2.695 |
| 12 | 4.501 | 2.424 |
| 16 | 4.671 | 2.583 |
| 22 | 4.612 | 2.422 |

- CPU: lowest observed pipeline median at 12 workers, 4.501 s; 3.8% lower time than 8 workers. Its three-sample range was 4.394..4.702 s.
- CUDA: lowest observed pipeline median at 22 workers, 2.422 s; 10.1% lower time than 8 workers. Its three-sample range was 2.413..2.675 s.

These are observed medians, not a statistically established universal optimum.
There are only three samples per case; nearby counts can overlap in runtime.
No source default was changed. The single-thread control was repeated as part
of this sweep rather than borrowed from an earlier benchmark session.

## Stage comparison at the lowest observed pipeline medians

CPU uses 12 workers; CUDA host work uses 22 workers.

| Aggregate | CPU1 ms | CPU multithread ms | GPU device ms | CPU MT vs CPU1 | GPU vs CPU1 | GPU vs CPU MT |
|---|---:|---:|---:|---:|---:|---:|
| Feature detection + matching | 2701.36 | 623.37 | CPU stage | 4.33x | N/A | N/A |
| Homography + overlap graph | 3.08 | 3.44 | CPU stage | Serial | N/A | N/A |
| Image warp | 1465.64 | 566.16 | 47.07 | 2.59x | 31.14x | 12.03x |
| Gaussian + Laplacian pyramids | 4272.78 | 1977.83 | 46.46 | 2.16x | 91.97x | 42.57x |

## Complete operation timing, including backend overhead

The device-phase speedups above must not be presented as complete warp/blend
speedups. Full warp includes validation, allocation and transfers. Full blend
includes pyramids, weighting, reconstruction, validation, allocation, layout
conversion and transfers; it cannot be attributed solely to Gaussian/Laplacian.

| Worker configuration | CPU warp ms | CUDA warp wall ms | Warp speedup | CPU whole blend ms | CUDA whole blend ms | Blend speedup |
|---|---:|---:|---:|---:|---:|---:|
| CPU8 / CUDA host8 | 577.42 | 789.76 | 0.73x | 2945.97 | 703.54 | 4.19x |
| CPU8 / CUDA host22 | 577.42 | 734.50 | 0.79x | 2945.97 | 687.01 | 4.29x |
| CPU12 / CUDA host8 | 566.16 | 789.76 | 0.72x | 2891.31 | 703.54 | 4.11x |
| CPU12 / CUDA host22 | 566.16 | 734.50 | 0.77x | 2891.31 | 687.01 | 4.21x |

## Evidence and reproduction

`aggregates.csv` contains per-run-aggregate medians for every case;
`summary.csv` has original phase medians/min/max, `samples.csv` every measured
sample, `runs.json` all 40 reports. `environment.json` includes exact commands,
run ordering, hardware/build information and source/input/executable hashes.
`output-hashes.json` records last-run output PNG equality across thread counts.

```sh
make thread_sweep SWEEP_THREADS="1 8 12 16 22" LEVELS=6 FEATURES=1800 RUNS=3 IMAGES="data/tower/preview/IMG_0298.png data/tower/preview/IMG_0297.png data/tower/preview/IMG_0299.png data/tower/preview/IMG_0300.png data/tower/preview/IMG_0302.png data/tower/preview/IMG_0305.png"
```

Input provenance/preparation is under `validation/tower-six/`. Local PNGs and raw
reports are in `results/threads/20261201T035617492257Z/`. No code changes or new
correctness-test claims were needed for this benchmark-only task. Nothing pushed.

## Practical twelve-worker setting

Twelve workers gave the lowest CPU-only median; CUDA at twelve was essentially
tied with twenty-two, so twelve is a reasonable common setting rather than a
statistically proven optimum. The table below uses twelve CPU workers for both
CPU and CUDA modes, with the same device-time caveats as above.

| Aggregate | CPU1 ms | CPU12 ms | GPU device ms | CPU12 vs CPU1 | GPU vs CPU1 | GPU vs CPU12 |
|---|---:|---:|---:|---:|---:|---:|
| Feature detection + matching | 2701.36 | 623.37 | CPU stage | 4.33x | N/A | N/A |
| Homography + overlap graph | 3.08 | 3.44 | CPU stage | Serial | N/A | N/A |
| Image warp | 1465.64 | 566.16 | 50.36 | 2.59x | 29.10x | 11.24x |
| Gaussian + Laplacian pyramids | 4272.78 | 1977.83 | 47.20 | 2.16x | 90.52x | 41.90x |

At twelve workers, complete CUDA warp wall time was 697.42 ms versus CPU
566.16 ms; complete blending was 680.18 ms versus CPU 2891.31 ms. The latter
includes weighting/reconstruction as well as pyramids. Current same-sweep
pipeline medians were CPU1 11.355 s, CPU12 4.501 s and CUDA12 2.424 s.
