# Warp-only demo validation

Both presets were executed with the native CUDA warp and checked against the CPU
reference before export. Input images are limited to a longest side of 1600;
the UT inputs are the same six upright prepared tower views used in benchmarks.
Boats are the three existing OpenCV JPEGs, resized to 1600x1067 for this demo.

- UT: 2483x3420 canvas, zero CPU/GPU coverage mismatches.
- Boat: 3463x1707 canvas, zero CPU/GPU coverage mismatches.
- Both: maximum normalized RGB sample error 1.19209289551e-7; relative weight error zero.
- CUDA-enabled CTest: 11/11 passed; CPU-only CTest: 10/10 passed.
- CLI regression checks a known translated crop, exported masks/images, input
  alias protection, and the explicit warp-only/no-blending manifest.
- Registration-only API returns the same matrices as stitching and leaves
  downstream timings unused. No pyramid blending or support filling is invoked
  by the demo. Feature detection internally still uses its normal preprocessing.

The hard overlay copies the last covered image at each canvas pixel. It is not
averaged, feathered or multiband-blended; visible hard seams are intentional.
Black is outside source support. Every masked warp has a separate coverage PNG.
Source names, dimensions and homographies are in ut.json / boat.json. The source
revision, executable and input hashes are in environment.json.

Run from finalproject in PowerShell:

```powershell
wsl make warp_test SAMPLE=ut
wsl make warp_test SAMPLE=boat
```

Overviews open automatically and remain in out/warp-ut/overview.png and
out/warp-boat/overview.png, with per-image warps, masks and a hard overlay. The
CLI is `stitcher warp OUTPUT_DIR INPUT...`; these demos are correctness/visual
checks, not performance measurements. No new GPU kernel or threading primitive
was introduced, and no additional sanitizer run is claimed for this CLI change.
Nothing was pushed.
