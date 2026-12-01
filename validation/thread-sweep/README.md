# Partial thread sweep

Stopped early at the user's request so a teammate can review optimizations.
This is exploratory evidence, not a completed three-run benchmark.
The sweep process was interrupted; its finally block saved environment metadata.

Core Ultra 9 185H: 16 physical cores and 22 logical processors; all 22 available
to WSL. Tested CPU and CUDA modes with 1, 2, 4, 8, 12, 16, 22 and 32 CPU workers.
Same six upright 1200x1600 tower PNGs, six pyramid levels, 1800 features.
One warmup per case; measured cases were shuffled per round using seed 379.
No explicit affinity or thermal control. Changing CPU workers does not change
CUDA kernel launch configuration.

| Backend | CPU workers | Measured samples | Pipeline median (seconds) |
|---|---:|---:|---:|
| cpu | 1 | 2 | 14.001 |
| cpu | 2 | 2 | 9.302 |
| cpu | 4 | 1 | 6.851 |
| cpu | 8 | 2 | 5.798 |
| cpu | 12 | 2 | 5.432 |
| cpu | 16 | 1 | 5.483 |
| cpu | 22 | 2 | 5.917 |
| cpu | 32 | 1 | 5.638 |
| cuda | 1 | 1 | 8.423 |
| cuda | 2 | 2 | 6.224 |
| cuda | 4 | 1 | 4.891 |
| cuda | 8 | 1 | 4.521 |
| cuda | 12 | 1 | 4.452 |
| cuda | 16 | 1 | 4.343 |
| cuda | 22 | 2 | 4.338 |
| cuda | 32 | 1 | 4.603 |

Use the sample counts above: some cases have only one measured sample.
No optimum thread count or new default is established by this partial sweep.
`samples.csv` has all completed measured samples and per-stage timings;
`summary.csv` has per-case medians; `runs.json` preserves available reports,
including warmups. `environment.json` records the original three-round plan,
machine information, commands and source/input/executable hashes.
`completion.json` records the early-stop status and actual measured counts.

The helper is `tools/sweep_threads.py`; `make thread_sweep` runs it.
Override `IMAGES`, `LEVELS`, `FEATURES`, `RUNS` and `SWEEP_THREADS` as needed.
Prepared tower input provenance is in `validation/tower-six/`.
