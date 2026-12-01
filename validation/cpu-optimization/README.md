# CPU optimization integration

Implemented on `final` at `4736095`, based on the CPU teammate's supplied diagnosis.
The fetched `Dowon_CPU` head was still `29d82bf`; the new optimization source was
not present there. This is a local implementation of the described design, not
a merge of an available optimized commit. Teammate EPYC/local measurements are
not reproduced or reused as evidence here.

## What applies and what changed

- Persistent per-calling-thread pool with cache-line-aligned worker dispatch slots.
  Static contiguous ranges remove the per-row shared atomic counter. Active-worker
  selection leaves small image passes serial (128K-float grain). Nested calls run
  inline; completion waits and exception propagation protect input lifetimes.
- Grayscale and min/max collection are fused. Independent 64-column integral
  stripes retain the original top-to-bottom summation order. Row maxima replace
  the full serial Harris-score maximum scan.
- Descriptor distances use eight independent **double** accumulators, preserving
  higher precision than the proposed float version. Grouping sums can change final
  rounding bits; this is not claimed bit-identical to the original distance loop.
  Matching is deterministic across worker counts. Backward search only visits
  unique forward ratio-passing targets; pruning preserves the nearest/tie rules.
- CPU pyramid validation, CPU warp validation, request checks, mask merging and
  support validation/counting use the pool. Canvas dimensions no longer rescan
  image samples after request validation. The Gaussian/Laplacian, homography,
  inverse-sampling and support-fill equations are unchanged.
- `STITCH_NATIVE` is optional and defaults OFF, rather than forcing `-march=native`
  into portable builds. This measurement uses OFF for both versions; no fast-math.

The integrated code already had CUDA warping and PNG output, so the diagnosis's
CPU-only warping/PPM observations describe an older pipeline. The old
`src/panorama.cpp` is now `src/cpu_pipeline.cpp`; its corresponding mask merge was
parallelized. The Manhattan BFS traversal itself remains serial, retaining its
deterministic tie behavior. GPU-resident masks/support, persistent device buffers,
pinned transfers and NUMA affinity are not implemented by this CPU patch.

## Executed validation

- CUDA release: all 11 CTest entries passed.
- CPU-only release: all 10 CTest entries passed.
- ThreadSanitizer: all 10 entries passed, including 1..256-thread feature tests.
- New pool tests cover nested dispatch, worker exceptions, recovery, small-pass
  serial execution and concurrent independent callers.
- The optimized matcher agrees with an independent exhaustive scalar reference
  on random, duplicate-target and equal-distance cases (distance tolerance 1e-12).
- All 24 real-photo benchmark calls produced identical feature counts and
  image-to-anchor matrices across versions and CPU/GPU modes.
- All before/after CPU output PNGs bit-identical: **True**.
  All before/after CUDA output PNGs bit-identical: **True**.

Raw CTest logs are included. These checks ran in WSL; no new TACC or Windows-native
test result is claimed for this revision. GPU math was unchanged and CPU/GPU
parity is covered by the warp, pyramid and full-pipeline tests.

## Before/after on this laptop

Core Ultra 9 185H and RTX 4050 Laptop GPU, WSL, GCC 15.2 CPU and CUDA 12.4. Same
release flags (`-O3 -DNDEBUG`, native tuning OFF) and six upright 1200x1600 tower
PNGs, 1800 features, six pyramid levels, 2483x3420 output. The baseline executable
was preserved before editing (source at `24bbf4c`); optimized executable is
`4736095`. Both hashes and CMake caches are recorded. Each of six cases received
one warmup and three timed runs in shuffled rounds, seed 379, no CPU affinity or
controlled thermal state. Medians below exclude image I/O.

| Mode | Before pipeline (s) | After pipeline (s) | Speedup | Time reduction |
|---|---:|---:|---:|---:|
| cpu1 | 13.808 | 10.909 | 1.27x | 21.0% |
| cpu8 | 5.588 | 4.895 | 1.14x | 12.4% |
| cuda8 | 4.467 | 3.637 | 1.23x | 18.6% |

CPU8 phase medians (ms):

| Phase | Before | After | Speedup |
|---|---:|---:|---:|
| Feature detection | 462.79 | 456.16 | 1.01x |
| Matching | 749.16 | 307.56 | 2.44x |
| Warp wall | 552.76 | 615.75 | 0.90x |
| Mask/support preparation | 621.23 | 485.91 | 1.28x |
| Blend wall | 3114.10 | 3002.45 | 1.04x |

Phase medians are independent and do not sum exactly. These are exploratory
same-machine measurements, not general speedup guarantees. Warmups and process
time are retained in the raw records; no other builds/tests ran during timing.

## Raw evidence and reproduction

`samples.csv`: every measured sample and phase; `summary.csv`: phase medians and
pipeline min/max; `runs.json`: all 24 reports, including warmups;
`environment.json`: exact commands/order, source/input/binary hashes and caches.
`benchmark.py` is the script actually used. It expects the preserved baseline
binary/cache under `build/optimization-baseline/` and the optimized CUDA build
under `build-cuda/`. To recreate the baseline, build revision `24bbf4c` separately
with the same release flags and copy its executable/cache to that baseline folder.
Prepared input provenance is in `validation/tower-six/`.
