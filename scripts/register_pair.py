#!/usr/bin/env python3
"""Optional OpenCV registration baseline; exports inputs for the custom blender.

This harness deliberately uses OpenCV SIFT/matching/RANSAC/warping. It is not
the project's custom CPU registration implementation. Model: one planar
homography, without parallax correction or exposure compensation.

Reference: https://docs.opencv.org/4.x/d1/de0/tutorial_py_feature_homography.html
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np


def _validate_image(image: np.ndarray) -> None:
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or
            image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 2):
        raise ValueError("expected a nonempty uint8 BGR image with at least 2x2 pixels")


def estimate_homography(a: np.ndarray, b: np.ndarray, *, ratio: float = 0.75,
                        ransac_threshold: float = 3.0, max_features: int = 5000,
                        feature_dimension: int = 1600) -> tuple[np.ndarray, dict]:
    """Return H mapping B pixel coordinates into A, plus diagnostic statistics."""
    _validate_image(a)
    _validate_image(b)
    if not 0 < ratio < 1 or ransac_threshold <= 0 or not np.isfinite(ransac_threshold):
        raise ValueError("ratio must be in (0,1), RANSAC threshold positive and finite")
    if max_features < 8 or feature_dimension < 32:
        raise ValueError("need at least 8 features and feature_dimension >=32")
    cv2.setRNGSeed(0)
    detector = cv2.SIFT_create(nfeatures=max_features)

    def features(image):
        scale = min(1.0, feature_dimension / max(image.shape[:2]))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if scale < 1:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        points, descriptors = detector.detectAndCompute(gray, None)
        if descriptors is None or len(points) < 8:
            raise ValueError("insufficient texture for SIFT registration")
        # resize rounds image dimensions; use actual per-axis factors.
        factors = np.array([image.shape[1] / gray.shape[1], image.shape[0] / gray.shape[0]])
        native_points = (np.array([p.pt for p in points], np.float64) + 0.5) * factors - 0.5
        return native_points, descriptors

    pa, da = features(a)
    pb, db = features(b)
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(db, da, k=2)
    good = [pair[0] for pair in matches if len(pair) == 2 and
            pair[0].distance < ratio * pair[1].distance]
    if len(good) < 8:
        raise ValueError(f"insufficient ratio-test matches: {len(good)} (need 8)")
    src = np.array([pb[m.queryIdx] for m in good], np.float64)
    dst = np.array([pa[m.trainIdx] for m in good], np.float64)
    h, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_threshold,
                                       maxIters=5000, confidence=0.995)
    if h is None or inlier_mask is None:
        raise ValueError("RANSAC could not estimate a homography")
    inliers = inlier_mask.ravel().astype(bool)
    if inliers.sum() < 8 or inliers.mean() < 0.2:
        raise ValueError("too few reliable homography inliers")
    projected = cv2.perspectiveTransform(src[inliers, None, :], h)[:, 0, :]
    errors = np.linalg.norm(projected - dst[inliers], axis=1)
    return h, {"method": "OpenCV SIFT + ratio test + RANSAC homography baseline",
               "opencv_version": cv2.__version__, "keypoints_a": len(pa), "keypoints_b": len(pb),
               "ratio_matches": len(good), "inliers": int(inliers.sum()),
               "inlier_fraction": float(inliers.mean()),
               "median_inlier_reprojection_error_px": float(np.median(errors)),
               "ratio_threshold": ratio, "ransac_threshold_px": ransac_threshold}


def prepare_canvases(a: np.ndarray, b: np.ndarray, h_b_to_a: np.ndarray, *,
                     max_canvas_pixels: int = 80_000_000) -> tuple[dict, dict]:
    """Warp RGB inputs, feather A's weight, and preserve source support."""
    _validate_image(a)
    _validate_image(b)
    if max_canvas_pixels < 1:
        raise ValueError("max_canvas_pixels must be positive")
    h = np.asarray(h_b_to_a, dtype=np.float64)
    if h.shape != (3, 3) or not np.isfinite(h).all() or abs(h[2, 2]) < 1e-12:
        raise ValueError("invalid homography matrix")
    h = h / h[2, 2]
    if abs(np.linalg.det(h)) < 1e-12:
        raise ValueError("singular homography")

    def corners(image):
        height, width = image.shape[:2]
        return np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float64)

    ca, cb = corners(a), corners(b)
    homogeneous = np.column_stack((cb, np.ones(4))) @ h.T
    denominators = homogeneous[:, 2]
    # A pole crossing the source rectangle makes corner bounds insufficient.
    if np.min(denominators) <= 1e-8 and np.max(denominators) >= -1e-8:
        raise ValueError("homography horizon crosses or touches the source image")
    projected_b = homogeneous[:, :2] / denominators[:, None]
    all_corners = np.vstack((ca, projected_b))
    if not np.isfinite(all_corners).all() or np.max(np.abs(all_corners)) > 1e9:
        raise ValueError("homography projects outside supported coordinate range")
    lower = np.floor(all_corners.min(axis=0)).astype(np.int64)
    upper = np.ceil(all_corners.max(axis=0)).astype(np.int64)
    width, height = map(int, upper - lower)
    if width < 1 or height < 1 or width * height > max_canvas_pixels:
        raise ValueError(f"unsafe canvas {width}x{height}; limit is {max_canvas_pixels} pixels")
    # warpPerspective's CPU remap implementation supports dimensions <32767.
    if max(width, height, *a.shape[:2], *b.shape[:2]) >= 32767:
        raise ValueError("OpenCV warping requires image/canvas dimensions below 32767")
    offset = np.array([[1, 0, -lower[0]], [0, 1, -lower[1]], [0, 0, 1]], np.float64)

    def warp(image, matrix):
        warped = cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE)
        valid = cv2.warpPerspective(np.ones(image.shape[:2], np.uint8), matrix,
                                    (width, height), flags=cv2.INTER_NEAREST,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0) != 0
        # Pad before computing distances so full-canvas support has a boundary.
        distance = cv2.distanceTransform(np.pad(valid.astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
        return warped, valid, distance

    wa, va, da = warp(a, offset)
    wb, vb, db = warp(b, offset @ h)
    only_a, only_b = va & ~vb, vb & ~va
    wb[only_a] = wa[only_a]
    wa[only_b] = wb[only_b]
    weight = np.divide(da, da + db, out=np.zeros_like(da), where=(da + db) > 0)
    arrays = {"a": wa, "b": wb, "mask": np.rint(weight * 255).astype(np.uint8),
              "coverage": (va | vb).astype(np.uint8) * 255}
    metadata = {"homography_b_to_a": h.tolist(), "canvas_transform_a": offset.tolist(),
                "canvas_transform_b": (offset @ h).tolist(), "canvas_width": width,
                "canvas_height": height, "canvas_origin_in_a": lower.tolist(),
                "coverage_pixels": int((va | vb).sum()), "overlap_pixels": int((va & vb).sum()),
                "mask_convention": "255 selects A; 0 selects B",
                "extension": "BORDER_REPLICATE with available-source copying in exclusive support"}
    return arrays, metadata


def export_registration(arrays: dict, metadata: dict, output_dir: Path) -> None:
    output_dir = Path(output_dir)
    targets = [output_dir / name for name in ("a.ppm", "b.ppm", "mask.pgm", "coverage.pgm", "registration.json")]
    if any(path.exists() or path.is_symlink() for path in targets):
        raise ValueError("registration output already exists; choose a new output directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, image in arrays.items():
        color = image.ndim == 3
        suffix, magic = (".ppm", "P6") if color else (".pgm", "P5")
        samples = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if color else image
        header = f"{magic}\n{image.shape[1]} {image.shape[0]}\n255\n".encode("ascii")
        with (output_dir / (name + suffix)).open("xb") as stream:
            stream.write(header)
            stream.write(samples.tobytes())
    with (output_dir / "registration.json").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(metadata, indent=2) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image_a", type=Path)
    parser.add_argument("image_b", type=Path)
    parser.add_argument("output_dir", type=Path, help="new output directory; existing output files are protected")
    parser.add_argument("--max-canvas-mp", type=float, default=80,
                        help="canvas allocation limit in megapixels (default: 80)")
    parser.add_argument("--feature-dimension", type=int, default=1600)
    args = parser.parse_args()
    try:
        if not np.isfinite(args.max_canvas_mp) or args.max_canvas_mp <= 0:
            raise ValueError("--max-canvas-mp must be positive and finite")
        a = cv2.imread(str(args.image_a), cv2.IMREAD_COLOR)
        b = cv2.imread(str(args.image_b), cv2.IMREAD_COLOR)
        if a is None or b is None:
            raise ValueError("could not read both source images")
        h, stats = estimate_homography(a, b, feature_dimension=args.feature_dimension)
        arrays, metadata = prepare_canvases(a, b, h, max_canvas_pixels=int(args.max_canvas_mp * 1_000_000))
        metadata.update(stats)
        metadata.update({"source_a": str(args.image_a.resolve()), "source_b": str(args.image_b.resolve()),
                         "scope": "External OpenCV registration baseline; custom blending consumes exported files"})
        export_registration(arrays, metadata, args.output_dir)
        print(f"Exported {metadata['canvas_width']}x{metadata['canvas_height']} canvas; "
              f"{stats['inliers']} inliers; median error "
              f"{stats['median_inlier_reprojection_error_px']:.3f}px")
        return 0
    except (ValueError, OSError, cv2.error) as error:
        print(f"registration failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
