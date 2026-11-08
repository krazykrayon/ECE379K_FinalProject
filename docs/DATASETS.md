# Test images and alignment scope

The default tests generate procedural RGB crops locally. They are deterministic
for a given size, translation, and seed, require no network or image library,
and provide exact integer translation ground truth. The scene combines smooth
colored patterns and spatially hashed texture. Include odd dimensions, positive
and negative shifts, exposure changes, constant inputs, and different thread
counts when comparing implementations. Synthetic results establish correctness
on this model; they do not establish real panorama quality.

`make_synthetic_pair(width, height, dx, dy, seed)` returns two equally sized
views. Pixel `(x,y)` in B belongs at `(x+dx,y+dy)` relative to A. The images are
float RGB values in `[0,1]`. This convention also applies to `prepare_canvas`.
`estimate_translation` uses multithreaded coarse-to-fine normalized correlation,
requires at least 25% overlap, and rejects textureless input. Correlation score
is not an estimate of confidence: repeated patterns can still produce an
incorrect match. This baseline remains available through the `stitch` command.
The separate native `panorama` command now implements feature-based perspective
registration and multi-image composition; see [native pipeline](NATIVE_PIPELINE.md).

## Public real-image source

OpenCV maintains stitching samples in
[opencv_extra/testdata/stitching](https://github.com/opencv/opencv_extra/tree/4.x/testdata/stitching).
The official [stitching tutorial](https://docs.opencv.org/4.x/d8/d19/tutorial_stitcher.html)
points to these samples for testing its panorama and scan models. Example
downloads:

- [boat1.jpg](https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/stitching/boat1.jpg)
- [boat2.jpg](https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/stitching/boat2.jpg)

These rotating-camera images need perspective registration before the blending
library can use them accurately. Use the native `panorama` command for this set.
For the translation-only estimator, first
make overlapping translated crops of one real image; use known offsets for
ground truth. Do not benchmark translation-only registration on perspective
images and present the result as successful perspective alignment.

`python scripts/fetch_samples.py data/external/opencv-example --count 3` downloads
boat1/2/3 and converts them to PPM using Pillow. It records URLs, dimensions,
download date and SHA-256 hashes in `sources.json`, refuses existing output
directories and limits each download to 32 MiB. External photos stay ignored by
Git. This set has now been tested by the native CPU registration/CUDA pipeline:
three 3888x2592 images produced an 8425x4110 panorama.

The dependency-free executable reads PPM rather than JPEG. Convert locally with
an installed image tool, for example `magick boat1.jpg boat1.ppm`, or use an
optional OpenCV/Pillow script outside timed code. Keep original download URLs,
capture dates, and any associated license/attribution information with dataset
records. Review the upstream repository's license and image-specific notices
before redistributing images. No external photos are bundled here.

For scalable blending experiments, generate 1920x1080, 3840x2160, and larger
aligned canvas pairs, report peak memory as well as timing, warm up each backend,
and compare one-thread CPU, multithread CPU, and CUDA with identical levels and
inputs. Separate alignment/file I/O from blending, and include host/device
transfers in end-to-end CUDA measurements.
