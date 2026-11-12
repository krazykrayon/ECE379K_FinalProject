# Multicore CPU Feature Detection, Matching & Benchmarking Suite (`Dowon_CPU`)

**Owner:** Dowon (Aiden) Lee (`dl38997`)  
**Assigned Deliverables:**
1. *Builds and tests the multicore CPU feature detection and matching pipeline (Oct 22).*
2. *Orchestrates benchmarking suite (Nov 10).*

## Target Hardware (`lscpu` — TACC Lonestar6 Node)
- **CPU:** Dual-Socket AMD EPYC 7763 64-Core Processor (`x86_64`, `AuthenticAMD` Zen 3)
- **Topology:** 2 Sockets × 64 Cores/Socket × 2 Threads/Core = **128 physical cores / 256 logical CPUs (`0-255`)**
- **NUMA Nodes:** 2 (`node0`: CPUs `0-63,128-191`; `node1`: CPUs `64-127,192-255`)
- **Cache Hierarchy:** L1d `32 KB`, L1i `32 KB`, L2 `512 KB`, L3 `32 MB` per CCX (`256 MB` per socket), `AVX2` + `FMA`

## Directory Contents
- `cpu_features/demo_features.cpp` (`feature_demo`): Loads overlapping real photos (`data/external/opencv-boat/boat1..3.jpg`), executes multiscale Harris corner detection (6 $\sqrt{2}$-spaced scales) and 128-D RootSIFT-normalized gradient histogram extraction + mutual nearest-neighbor Lowe ratio matching, verifies bit-exact serial vs. multicore parity, and outputs annotated `.png` and `.jpg` visualizations (`boat1_keypoints.png`, `matches_boat1_boat2.png`, `features_overview.png`, etc.).
- `cpu_features/testbench_features.cpp` (`testbench_features`): Automated testbench covering unit invariants, synthetic translation/exposure and projective warps, bit-exact thread determinism across `{1, 2, 4, 8, 16, 32, 64, 128, 256}` threads, real-photo homography inlier validation on `opencv-boat`, and adversarial input rejection.
- `cpu_features/benchmark_suite.cpp` (`benchmark_cpu_suite`): Orchestrates strong-scaling multicore sweeps for both the real-photo CPU feature/matching pipeline (broken down into Grayscale/Norm, Harris Scale Pyramid, RootSIFT Descriptors, and Mutual kNN Matching) and multi-resolution pyramid blending (`640x360`, `1920x1080`, `3840x2160` 4K), writing CSV and JSON reports.
- `cpu_features/run_all.sh`: One-command build, validation, demo, and benchmark runner.

## Quick Start (Linux / TACC Lonestar6 / macOS)

```bash
# Run everything (build, testbench, visual PNG/JPG demo, and scaling benchmark suite):
bash cpu_features/run_all.sh

# Or run individual executables after building:
./build-linux/testbench_features data/external/opencv-boat
./build-linux/feature_demo data/external/opencv-boat/boat1.jpg data/external/opencv-boat/boat2.jpg data/external/opencv-boat/boat3.jpg --out out/cpu_features --threads 64
./build-linux/benchmark_cpu_suite --boat-dir data/external/opencv-boat --out out/cpu_features --epyc-256 --iterations 5
```
