# Native registration and multi-image composition

The missing teammate CPU modules now have dependency-free C++20 implementations.
The executable does not call OpenCV for feature detection, matching, homography
estimation or warping. The optional Python OpenCV harness remains a separate
reference for testing.

## Design

1. Convert each registration image to grayscale and normalize its contrast.
   Large inputs are area-resized for registration; final warps use full-resolution
   source images. Feature coordinates map back through pixel-center coordinates.
2. Detect Harris corners over up to six scales separated by sqrt(2), enforce local
   spacing, assign dominant gradient orientation, and construct a 4x4x8 gradient
   histogram descriptor with RootSIFT-style normalization. This is a Harris-based
   detector with a SIFT-style descriptor, not a complete DoG/SIFT implementation.
3. Match descriptors by nearest/second-nearest distance ratio and mutual nearest
   agreement. Feature extraction, descriptor work and matching are multithreaded
   and deterministic across thread counts.
4. Estimate each pair's B-to-A homography using Hartley-normalized homogeneous DLT,
   a small Jacobi eigensolver, deterministic adaptive four-point RANSAC, and
   consensus refitting. A translation model is preferred when it preserves at
   least 95% of the homography consensus and fits within the documented noise
   tolerance. This avoids projective drift when motion is actually translational.
5. Admit edges only when minimum match/inlier/fraction and geometry checks pass.
   A maximum spanning tree, weighted primarily by inlier count, connects unordered
   inputs to image zero. A disconnected graph is an error rather than a silent
   partial panorama.
6. Bound transformed image corners, reject projective horizons/singularities and
   enforce a default 40-megapixel canvas limit. Inverse bilinear warping and source
   support/edge-distance weights are computed on CPU in parallel.
7. Compose in tree order. Available pixels fill both pyramid inputs in exclusive
   support; nearest-support extension prevents black padding entering pyramid
   bands. Accumulated edge weights determine blend masks. The selected CPU/CUDA
   multiband backend blends each added layer; final coverage clears empty corners.

The graph is a spanning-tree initialization, with no global bundle adjustment.
Sequential multi-image blending can depend on composition order. The fixed planar
model cannot correct parallax, moving objects, lens distortion or a 360-degree
camera sweep. Exposure compensation and optimized seams are not implemented.
The pixel cap bounds geometry but does not guarantee GPU allocation will succeed;
large full-frame pyramids still require substantial host/device memory.

## Evidence

- Feature test: 580 of 590 translated/exposure-changed matches and 515 of 525
  perspective matches agree with known geometry under the test tolerances.
- Robust homography test: 120 true correspondences recovered among 80 outliers,
  with 0.256-pixel reprojection RMSE under 0.2-pixel input noise.
- Native three-image test: unordered endpoints with no direct overlap are joined
  through a bridge image; recovered translations have zero transform error.
- Native full perspective pipeline: maximum tested-point transform error is
  0.179 pixels. Serial and multithreaded complete panorama outputs are identical
  in the deterministic chain test.
- CPU and CUDA CLI tests include automatic native registration, image output,
  diagnostics and disconnected-input rejection.
- Real photos: OpenCV boat1/2/3, each 3888x2592, produced an 8425x4110 panorama.
  The first measured native run found 193, 74 and 164 RANSAC inliers for pairs
  0-1, 0-2 and 1-2, respectively, with approximately 1.8-pixel inlier RMSE.
  These feature residuals do not establish whole-image alignment accuracy.

The local full-size preview is `data/generated/native-boat/preview.jpg`; photos
and generated media are ignored by Git. Source records and measured stage timings
are documented with the validation results.

## Prior art and implementation provenance

The C++ code was written for this repository with Codex assistance. The algorithms
build on established work:

- Harris and Stephens, [A Combined Corner and Edge Detector](https://www.bmva.org/bmvc/1988/avc-88-023.html), 1988: corner response.
- Lowe, [Distinctive Image Features from Scale-Invariant Keypoints](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf), 2004: oriented local gradient descriptors and ratio matching.
- Arandjelovic and Zisserman, [Three things everyone should know to improve object retrieval](https://www.robots.ox.ac.uk/~vgg/publications/2012/Arandjelovic12/arandjelovic12.pdf), 2012: RootSIFT normalization.
- Normalized DLT and RANSAC supply standard robust projective estimation; this
  implementation uses its own small matrix/eigensolver code.
- Brown and Lowe, [Automatic panoramic image stitching using invariant features](https://www.cs.ubc.ca/~lowe/papers/07brown.pdf), 2007: feature-based panorama architecture.
- Burt and Adelson's multiresolution spline work supplies the multiband blending
  approach already cited in the project bibliography.

No claim is made that this implementation reproduces every component of those
systems. OpenCV contributes the optional reference routines and external sample
photos, rather than the native production registration code.
