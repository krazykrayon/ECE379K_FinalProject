# ECE379K Mid-Point Check-In & CPU Subsystem Validation Guide

**Team Member:** Dowon (Aiden) Lee (`dl38997`)  
**Branch:** `Dowon_CPU`  
**Assigned Deliverables ([Proposal.pdf](file:///Users/idowon/Desktop/UTAustin/Fall2026_UTAustin/ECE379K/Final_Project/ECE379K_FinalProject/Proposal.pdf)):**
1. *Builds and tests the multicore CPU feature detection and matching pipeline (Oct 22).*
2. *Orchestrates benchmarking suite (Nov 10).*

---

## Part 1: Answers to the 8 Mid-Point Check-In Questions

### 1) Your plan from now until the end of the project
- **Nov 11 – Nov 17 (Subsystem Unification & Interface Alignment):**
  - Unify the standalone GPU Laplacian/Gaussian pyramid kernels from the `laplacian` branch (`DevicePyramid` planar float32 layout with `reflect101` borders) with the CPU registration/warping pipeline and shared `stitch::Image` interface.
  - Connect the multicore CPU feature detection/matching (`src/features.cpp`) and perspective homography/warping modules (`src/homography.cpp`, `src/warp.cpp`) directly into the unified GPU blending backend.
- **Nov 18 – Nov 24 (256-Thread AMD EPYC 7763 + Multi-Resolution GPU Scaling Experiments):**
  - Run full strong-scaling sweeps (`1, 2, 4, 8, 16, 32, 64, 128, 256` threads) on the TACC Lonestar6 dual-socket **AMD EPYC 7763** (`2 × 64` physical cores, `256` hardware threads across 2 NUMA nodes) using [benchmark_suite.cpp](file:///Users/idowon/Desktop/UTAustin/Fall2026_UTAustin/ECE379K/Final_Project/ECE379K_FinalProject/cpu_features/benchmark_suite.cpp).
  - Profile NUMA locality (`numactl --cpunodebind=0 --membind=0` vs. dual-socket 128/256-thread execution) and PCIe host-to-device transfer overhead (`cudaHostAlloc` pinned memory vs. pageable memory) at 1080p, 4K (`3840×2160`), and 34.6 MP (`8425×4110`) panorama sizes.
- **Nov 25 – Dec 6 (Final Optimization, Live Demo & Final Report):**
  - Finalize end-to-end pipeline polish, compile all CSV/JSON benchmark artifacts into scaling plots, and prepare the final presentation and live demonstration.

---

### 2) Your risks: which ones actually came up, which didn’t, and how your mitigations worked out
| Risk from Proposal | Did it come up? | How our mitigation worked out |
| :--- | :--- | :--- |
| **Memory transfer overhead between CPU and GPU dominates runtime** | **Yes (Came up)** | At 4K (`3840×2160`), CUDA kernel compute takes only **8.30 ms**, whereas host-to-device upload (**27.32 ms**), device-to-host download (**10.80 ms**), and host staging account for the majority of the **126.96 ms** wall time. Even with transfer overhead included, 4K GPU blending achieved a **3.34× speedup** over 1 CPU thread. To further reduce transfer overhead in the full pipeline, we pre-allocate pyramid buffers in a single contiguous device block (`allocPyramid`) and keep intermediate pyramid levels resident on the GPU. |
| **TACC cluster queue delays or allocation issues** | **Partially (Manageable)** | We mitigated queue contention by developing and validating all CPU and GPU subsystems locally and on login/development environments first, reserving TACC runs specifically for controlled 256-thread EPYC 7763 and GPU scaling sweeps via automated batch scripts ([cpu_features/run_all.sh](file:///Users/idowon/Desktop/UTAustin/Fall2026_UTAustin/ECE379K/Final_Project/ECE379K_FinalProject/cpu_features/run_all.sh)). |
| **Lack of adequate testing images** | **No (Resolved early)** | We built a deterministic procedural image pair generator (`make_synthetic_pair`) with exact ground-truth shifts/homographies AND integrated the real 10.1 MP OpenCV stitching dataset (`data/external/opencv-boat/boat1..3.jpg`, `3888×2592` each). |
| **New Technical Risk Encountered: Thread-cap & synchronization overhead on 256-thread dual-socket EPYC** | **Yes (Resolved in `Dowon_CPU`)** | Our initial CPU feature detector capped worker threads at 32 and had serial prefix-sum and non-maximum suppression passes. In `Dowon_CPU`, we removed the 32-thread cap (supporting all **256 hardware threads**), parallelized the horizontal structure-tensor prefix sums and row-wise 3×3 non-maximum suppression, and preserved **bit-exact determinism** across `1..256` threads. |

---

### 3) Where you stand on finishing on time
- **On track / ahead of schedule on core subsystems:**
  - **Multicore CPU Feature Detection & Matching (Oct 22 milestone):** **100% complete and tested.** Implements 6-level $\sqrt{2}$ multiscale Harris corner detection with constant-time 5×5 integral structure tensors, $r=5$ spatial suppression, 36-bin Gaussian-smoothed orientation assignment with parabolic interpolation, 128-D RootSIFT-normalized gradient histograms, and parallel Lowe's ratio ($\tau = 0.75$) + mutual nearest-neighbor matching.
  - **Orchestrated Benchmarking Suite (Nov 10 milestone):** **100% complete and tested.** Both the C++ stage-instrumented suite ([benchmark_suite.cpp](file:///Users/idowon/Desktop/UTAustin/Fall2026_UTAustin/ECE379K/Final_Project/ECE379K_FinalProject/cpu_features/benchmark_suite.cpp)) and Python CLI harnesses ([benchmark.py](file:///Users/idowon/Desktop/UTAustin/Fall2026_UTAustin/ECE379K/Final_Project/ECE379K_FinalProject/scripts/benchmark.py), [benchmark_panorama.py](file:///Users/idowon/Desktop/UTAustin/Fall2026_UTAustin/ECE379K/Final_Project/ECE379K_FinalProject/scripts/benchmark_panorama.py)) are operational and outputting reproducible CSV/JSON artifacts.
  - **Remaining work:** Final branch merge between `laplacian` (`laplace/laplacian.cu`) and `Dowon_CPU`/`main`, plus collecting the final 256-thread TACC scaling plots.

---

### 4) Any hurdles you’re stuck on or worried you can’t get past
- **No blocking hurdles**, but two engineering challenges we are actively managing:
  1. **Amdahl's Law in Full End-to-End Panorama Stitching vs. Blending-Only:**
     - While 4K multi-resolution blending alone already achieves **3.34× speedup** on GPU over 1 CPU thread (exceeding our 3× proposal target for blending), full end-to-end 3-image panorama stitching (`8425×4110` = 34.6 MP output canvas) currently achieves **1.71× overall wall-clock speedup** because full-resolution CPU canvas warping, distance-weight mask generation, and disk I/O take significant time.
  2. **NUMA & Thread Creation Overhead at High Thread Counts (128–256 Threads):**
     - On the dual-socket AMD EPYC 7763 (2 NUMA domains, 64 cores/socket), coarse pyramid levels have small dimensions where spawning `std::jthread` workers across both sockets can incur cross-socket Infinity Fabric traffic. Bounding worker count by problem size (`std::min({count, threads, 256})`) and binding memory/threads with `numactl` keeps scaling efficient.

---

### 5) What you need from us (or anyone) to finish successfully
- **Clarification on the 3× Speedup Evaluation Scope:**
  - Confirmation on whether demonstrating the **>3× speedup** on the **4K multi-resolution blending stage** (including host-device PCIe transfers, currently measured at **3.34×**) alongside strong multicore CPU scaling curves (`1..256` threads) for the feature detection/matching stage satisfies the primary performance goal, or if canvas warping should also be offloaded to CUDA.
- **Standard TACC Lonestar6 GPU Node Allocation:**
  - Continued access to our course TACC allocation (5–10 node-hours is more than sufficient for our final scaling sweeps).

---

### 6) Some data or evidence showing the work you’ve done so far

#### A. Visual Demonstration on Real Photographs (`data/external/opencv-boat/boat1..3.jpg`, 3888×2592 each)
Generated directly by [demo_features.cpp](file:///Users/idowon/Desktop/UTAustin/Fall2026_UTAustin/ECE379K/Final_Project/ECE379K_FinalProject/cpu_features/demo_features.cpp):

````carousel
![Stacked overview of multiscale Harris+RootSIFT keypoints and pairwise feature matching across boat1, boat2, and boat3](/Users/idowon/.gemini/antigravity/brain/8c2c78cb-d8b7-491b-82b5-04ca718c87a4/features_overview.jpg)
<!-- slide -->
![Multiscale Harris corners and dominant orientations on boat1 (3888x2592), color-coded across 6 sqrt(2) pyramid levels L0..L5](/Users/idowon/.gemini/antigravity/brain/8c2c78cb-d8b7-491b-82b5-04ca718c87a4/boat1_keypoints.jpg)
<!-- slide -->
![Pairwise feature matching on boat1 <-> boat2: 460 mutual nearest-neighbor matches, 276 RANSAC geometric inliers (green), 1.74 px RMSE](/Users/idowon/.gemini/antigravity/brain/8c2c78cb-d8b7-491b-82b5-04ca718c87a4/matches_boat1_boat2.jpg)
<!-- slide -->
![Pairwise feature matching on boat2 <-> boat3: 581 mutual nearest-neighbor matches, 243 RANSAC geometric inliers (green), 1.71 px RMSE](/Users/idowon/.gemini/antigravity/brain/8c2c78cb-d8b7-491b-82b5-04ca718c87a4/matches_boat2_boat3.jpg)
````

#### B. Quantitative Feature Detection & Matching Results on `opencv-boat` (3× 10.08 MP Images)

| Image / Pair | Resolution | Detected Features (Scales $L_0 \dots L_5$) | Forward Ratio Matches ($\tau=0.75$) | Mutual NN Matches | RANSAC Inliers (%) | Inlier RMSE | Thread Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `boat1.jpg` | `3888×2592` | `1500` (`367/366/366/196/121/84`) | — | — | — | — | **Bit-Exact** |
| `boat2.jpg` | `3888×2592` | `1500` (`313/313/312/290/174/98`) | — | — | — | — | **Bit-Exact** |
| `boat3.jpg` | `3888×2592` | `1500` (`339/338/304/269/165/85`) | — | — | — | — | **Bit-Exact** |
| `boat1 <-> boat2` | `3888×2592` | `1500 × 1500` | `476` | `460` | `276` (`60.0%`) | `1.74 px` | **Bit-Exact** |
| `boat2 <-> boat3` | `3888×2592` | `1500 × 1500` | `593` | `581` | `243` (`41.8%`) | `1.71 px` | **Bit-Exact** |
| `boat1 <-> boat3` | `3888×2592` | `1500 × 1500` | `211` | `201` | `113` (`56.2%`) | `1.79 px` | **Bit-Exact** |

> [!NOTE]
> Notice in the `matches_boat1_boat2.jpg` and `matches_boat2_boat3.jpg` visualizations how the red outlier lines correspond almost exclusively to **drifting clouds and moving water/ice reflections** on the river, while all 276 (`boat1-boat2`) and 243 (`boat2-boat3`) green inlier correspondences lock onto the rigid architectural structures along the shoreline and ship masts with **~1.7 px reprojection RMSE**.

#### C. Multicore CPU Feature Pipeline Stage-Breakdown Scaling (3× `3888×2592` Photos = 30.23 MP Total)
Measured via [benchmark_suite.cpp](file:///Users/idowon/Desktop/UTAustin/Fall2026_UTAustin/ECE379K/Final_Project/ECE379K_FinalProject/cpu_features/benchmark_suite.cpp) ([feature_scaling_benchmark.csv](file:///Users/idowon/Desktop/UTAustin/Fall2026_UTAustin/ECE379K/Final_Project/ECE379K_FinalProject/data/generated/cpu-features/feature_scaling_benchmark.csv)):

| Threads | Grayscale + Norm (ms) | 6-Scale Harris Pyramid (ms) | 128-D RootSIFT Descriptors (ms) | Total Detection (ms) | 3-Pair Mutual Matching (ms) | Full Feature+Match Median (ms) | Speedup vs. 1T | Output Parity |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `1` | `85.85 ms` | `233.42 ms` | `107.97 ms` | `471.60 ms` | `959.30 ms` | `1432.30 ms` | `1.00×` | `EXACT` |
| `2` | `76.70 ms` | `142.49 ms` | `51.57 ms` | `308.55 ms` | `486.61 ms` | `804.71 ms` | `1.78×` | `EXACT` |
| `4` | `72.56 ms` | `117.68 ms` | `26.99 ms` | `296.04 ms` | `269.80 ms` | `563.16 ms` | `2.54×` | `EXACT` |
| `8` | `66.99 ms` | `101.02 ms` | `19.12 ms` | `225.94 ms` | `163.09 ms` | `388.28 ms` | **`3.69×`** | `EXACT` |

*(Note: The descriptor extraction stage achieves **5.65× speedup** at 8 threads (`107.97 ms -> 19.12 ms`), and the mutual nearest-neighbor descriptor matching stage achieves **5.88× speedup** (`959.30 ms -> 163.09 ms`). Running `--epyc-256` on TACC's 256-thread AMD EPYC 7763 will extend this table across `16, 32, 64, 128, 256` threads.)*

---

### 7) Prior art: where you pulled ideas or pieces of your solution from
- **Harris & Stephens (BMVC 1988), *"A Combined Corner and Edge Detector"*:**
  - Structure tensor formulation $M = \sum_{w} \begin{bmatrix} I_x^2 & I_x I_y \\ I_x I_y & I_y^2 \end{bmatrix}$ and corner response $R = \det(M) - k\,\text{tr}(M)^2$ ($k = 0.04$), accelerated in our code via parallel 2D integral images for $O(1)$ window sums.
- **David Lowe (IJCV 2004), *"Distinctive Image Features from Scale-Invariant Keypoints (SIFT)"*:**
  - 36-bin Gaussian-weighted local gradient orientation histogram with parabolic peak interpolation, rotated $4 \times 4 \times 8 = 128$-D trilinearly interpolated gradient orientation histograms, L2 clipping at $0.2$ for illumination saturation invariance, and Lowe's first-to-second nearest-neighbor distance ratio test ($\|d_1\|_2 / \|d_2\|_2 < 0.75$).
- **Arandjelović & Zisserman (CVPR 2012), *"Three things everyone should know to improve object retrieval (RootSIFT)"*:**
  - Element-wise square-root ($L_1$-normalized Hellinger kernel) mapping on the 128-D descriptor so Euclidean distance matches the Hellinger similarity.
- **Brown & Lowe (IJCV 2007), *"Automatic Panoramic Image Stitching using Invariant Features"* & Burt & Adelson (ACM TOG 1983), *"A Multiresolution Spline With Application to Image Mosaics"*:**
  - Overall feature-based projective registration architecture and multi-band Gaussian/Laplacian pyramid blending.
- **OpenCV (`opencv_extra/testdata/stitching`):**
  - Source of the real benchmark photos (`boat1.jpg`, `boat2.jpg`, `boat3.jpg`) and used strictly as an external ground-truth comparison harness ([scripts/register_pair.py](file:///Users/idowon/Desktop/UTAustin/Fall2026_UTAustin/ECE379K/Final_Project/ECE379K_FinalProject/scripts/register_pair.py)); all production C++20 feature detection, matching, homography, and blending code is written from scratch with zero OpenCV runtime dependency.

---

### 8) Any questions you have for us
1. **Live Check-In / Final Presentation Format:** For the final demonstration in December, would you prefer a live CLI run on TACC Lonestar6 generating the diagnostics + panorama in real time, or pre-recorded TACC benchmark sweeps paired with a local live run?
2. **NUMA vs. Multi-GPU Exploration:** Since our TACC nodes have dual-socket AMD EPYC 7763 CPUs (2 NUMA nodes, 256 threads), would you like our scaling section to include a comparison of single-socket (`64` cores) vs. dual-socket (`128` cores / `256` SMT threads) scaling efficiency alongside the CPU-vs-GPU speedup analysis?

---

## Part 2: Code Architecture & Step-by-Step Validation Guide (`Dowon_CPU` Branch)

### Files Added / Updated on `Dowon_CPU`
- **Core Library (`256-Thread EPYC Scaling + Stage Timing + Native PNG/JPG I/O`):**
  - [include/stitch/features.hpp](file:///Users/idowon/Desktop/UTAustin/Fall2026_UTAustin/ECE379K/Final_Project/ECE379K_FinalProject/include/stitch/features.hpp) & [src/features.cpp](file:///Users/idowon/Desktop/UTAustin/Fall2026_UTAustin/ECE379K/Final_Project/ECE379K_FinalProject/src/features.cpp):
    - Raised hardware thread limit from 32 to **256 threads** (`std::min({count, threads, 256})`) for the dual-socket AMD EPYC 7763.
    - Parallelized contrast normalization, horizontal structure-tensor prefix sums, and row-wise 3×3 non-maximum suppression while preserving **100% bit-exact determinism** across any thread count.
    - Added [`detect_features_timed`](file:///Users/idowon/Desktop/UTAustin/Fall2026_UTAustin/ECE379K/Final_Project/ECE379K_FinalProject/src/features.cpp#L201-L276) and [`match_features_timed`](file:///Users/idowon/Desktop/UTAustin/Fall2026_UTAustin/ECE379K/Final_Project/ECE379K_FinalProject/src/features.cpp#L282-L330) with [`FeatureDetectionTimings`](file:///Users/idowon/Desktop/UTAustin/Fall2026_UTAustin/ECE379K/Final_Project/ECE379K_FinalProject/include/stitch/features.hpp#L13-L21) and [`FeatureMatchTimings`](file:///Users/idowon/Desktop/UTAustin/Fall2026_UTAustin/ECE379K/Final_Project/ECE379K_FinalProject/include/stitch/features.hpp#L23-L30).
  - [include/stitch/io.hpp](file:///Users/idowon/Desktop/UTAustin/Fall2026_UTAustin/ECE379K/Final_Project/ECE379K_FinalProject/include/stitch/io.hpp) & [src/io.cpp](file:///Users/idowon/Desktop/UTAustin/Fall2026_UTAustin/ECE379K/Final_Project/ECE379K_FinalProject/src/io.cpp):
    - Added dependency-free [`write_png`](file:///Users/idowon/Desktop/UTAustin/Fall2026_UTAustin/ECE379K/Final_Project/ECE379K_FinalProject/src/io.cpp#L128-L194), [`read_image_auto`](file:///Users/idowon/Desktop/UTAustin/Fall2026_UTAustin/ECE379K/Final_Project/ECE379K_FinalProject/src/io.cpp#L196-L222), and [`write_image_auto`](file:///Users/idowon/Desktop/UTAustin/Fall2026_UTAustin/ECE379K/Final_Project/ECE379K_FinalProject/src/io.cpp#L224-L249) supporting `.ppm`, `.png`, and `.jpg`.
- **Dedicated CPU Feature & Benchmarking Module (`cpu_features/`, paralleling `laplace/` on the `laplacian` branch):**
  - [cpu_features/demo_features.cpp](file:///Users/idowon/Desktop/UTAustin/Fall2026_UTAustin/ECE379K/Final_Project/ECE379K_FinalProject/cpu_features/demo_features.cpp) (`feature_demo`): Runs multiscale Harris + RootSIFT feature detection and matching on `boat1.jpg`, `boat2.jpg`, `boat3.jpg`, verifies bit-exact serial vs. parallel parity, and writes annotated `.png` and `.jpg` visualizations.
  - [cpu_features/testbench_features.cpp](file:///Users/idowon/Desktop/UTAustin/Fall2026_UTAustin/ECE379K/Final_Project/ECE379K_FinalProject/cpu_features/testbench_features.cpp) (`testbench_features`): 6-suite automated testbench (unit invariants, synthetic translation/exposure, synthetic perspective homography, `{1, 2, 4, 8, 16, 32, 64, 128, 256}`-thread bit-exact determinism, real `opencv-boat` validation, and adversarial input rejection).
  - [cpu_features/benchmark_suite.cpp](file:///Users/idowon/Desktop/UTAustin/Fall2026_UTAustin/ECE379K/Final_Project/ECE379K_FinalProject/cpu_features/benchmark_suite.cpp) (`benchmark_cpu_suite`): Orchestrates strong-scaling multicore sweeps for both the real-photo CPU feature pipeline and multi-resolution blending (`640×360`, `1080p`, `4K`), exporting `.csv` and `.json` reports.
  - [cpu_features/run_all.sh](file:///Users/idowon/Desktop/UTAustin/Fall2026_UTAustin/ECE379K/Final_Project/ECE379K_FinalProject/cpu_features/run_all.sh): One-command build, test, demo, and benchmark script.

---

### Step-by-Step Validation Instructions

#### Option 1: One-Command Full Validation (Local macOS / Linux / TACC Lonestar6)
From the repository root on branch `Dowon_CPU`:
```bash
/bin/bash cpu_features/run_all.sh
```
This single script:
1. Compiles the C++20 library and all executables into `build-linux/`.
2. Runs all 6 test suites in `testbench_features` (including `{1..256}`-thread determinism and real `boat1..3.jpg` matching).
3. Runs `feature_demo` on `data/external/opencv-boat/boat1.jpg`, `boat2.jpg`, `boat3.jpg` and writes `.png` + `.jpg` visualizations to `out/cpu_features/`.
4. Runs `benchmark_cpu_suite` and saves `feature_scaling_benchmark.csv`, `blend_scaling_benchmark.csv`, and `benchmark_suite_summary.json` to `out/cpu_features/`.

#### Option 2: Running Specifically on the 256-Thread AMD EPYC 7763 (TACC Lonestar6)
On the TACC node (`AMD EPYC 7763`, 2 sockets, 128 physical cores, 256 threads):
```bash
# 1. Build with AVX2/FMA and native Zen 3 tuning:
CXX="g++" /bin/bash scripts/build-linux.sh --test

# 2. Run the Real-Photo Demo with 64 or 128 threads:
./build-linux/feature_demo \
    data/external/opencv-boat/boat1.jpg \
    data/external/opencv-boat/boat2.jpg \
    data/external/opencv-boat/boat3.jpg \
    --out out/cpu_features \
    --threads 64

# 3. Run the Full 1-to-256 Thread EPYC Scaling Sweep (1, 2, 4, 8, 16, 32, 64, 128, 256 threads):
./build-linux/benchmark_cpu_suite \
    --boat-dir data/external/opencv-boat \
    --out out/cpu_features \
    --epyc-256 \
    --iterations 5

# 4. (Optional) Pin to NUMA Node 0 (CPUs 0-63,128-191) to measure single-socket vs dual-socket scaling:
numactl --cpunodebind=0 --membind=0 ./build-linux/benchmark_cpu_suite \
    --boat-dir data/external/opencv-boat \
    --out out/cpu_features_numa0 \
    --threads-list 1,2,4,8,16,32,64,128 \
    --iterations 5
```

#### Option 3: CMake & CTest Validation
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
ctest --test-dir build --output-on-failure
```
All 9 CTest suites (`blend`, `alignment`, `io`, `features`, `homography`, `warp`, `panorama`, `cpu_features_testbench`, and `cli`) pass with `100% tests passed out of 9`.
