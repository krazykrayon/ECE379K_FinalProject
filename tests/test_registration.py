"""Optional OpenCV baseline tests; run `python tests/test_registration.py`."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import subprocess
import unittest

try:
    import cv2
    import numpy as np
except ImportError as error:
    raise SystemExit("Optional registration tests require numpy and opencv-python") from error

SPEC = importlib.util.spec_from_file_location("register_pair", Path(__file__).resolve().parents[1] / "scripts/register_pair.py")
registration = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(registration)


class RegistrationTests(unittest.TestCase):
    @staticmethod
    def scene():
        rng = np.random.default_rng(12345)
        image = np.full((480, 640, 3), 90, np.uint8)
        for _ in range(450):
            point = tuple(map(int, rng.integers([0, 0], [640, 480])))
            color = tuple(map(int, rng.integers(0, 256, 3)))
            cv2.circle(image, point, int(rng.integers(2, 13)), color, -1, cv2.LINE_AA)
        for _ in range(80):
            points = rng.integers([0, 0], [640, 480], (2, 2)).astype(int)
            cv2.line(image, tuple(points[0]), tuple(points[1]), (20, 210, 240), 1, cv2.LINE_AA)
        return image

    def test_known_perspective_and_export(self):
        a = self.scene()
        a_to_b = np.array([[0.97, 0.028, -42], [-0.019, 1.01, 12], [0.00007, -0.000045, 1]], float)
        b = cv2.warpPerspective(a, a_to_b, (640, 480))
        estimated, stats = registration.estimate_homography(a, b)
        points = np.array([[[80, 60]], [[550, 60]], [[550, 400]], [[80, 400]]], np.float64)
        actual = cv2.perspectiveTransform(points, np.linalg.inv(a_to_b))
        recovered = cv2.perspectiveTransform(points, estimated)
        self.assertLess(float(np.linalg.norm(actual - recovered, axis=2).max()), 2.0)
        self.assertGreater(stats["inliers"], 30)
        arrays, metadata = registration.prepare_canvases(a, b, estimated)
        self.assertGreater(metadata["overlap_pixels"], 150000)
        self.assertEqual(arrays["a"].shape, arrays["b"].shape)
        self.assertEqual(arrays["mask"].shape, arrays["a"].shape[:2])
        self.assertEqual(set(np.unique(arrays["coverage"])), {0, 255})
        artifacts = Path(__file__).resolve().parents[1] / "build" / "test-artifacts"
        artifacts.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=artifacts) as directory:
            registration.export_registration(arrays, metadata, Path(directory))
            for name in ("a.ppm", "b.ppm", "mask.pgm", "coverage.pgm"):
                saved = cv2.imread(str(Path(directory) / name), cv2.IMREAD_UNCHANGED)
                self.assertIsNotNone(saved)
            saved_metadata = json.loads((Path(directory) / "registration.json").read_text())
            self.assertEqual(saved_metadata["canvas_width"], arrays["a"].shape[1])
            executable = os.environ.get("STITCH_TEST_EXECUTABLE")
            if executable:
                result = subprocess.run([str(Path(executable).resolve()), "blend",
                    str(Path(directory) / "a.ppm"), str(Path(directory) / "b.ppm"),
                    str(Path(directory) / "mask.pgm"), str(Path(directory) / "panorama.ppm"),
                    "--coverage", str(Path(directory) / "coverage.pgm"), "--threads", "4"],
                    capture_output=True, text=True, timeout=120)
                self.assertEqual(result.returncode, 0, result.stderr)
                panorama = cv2.imread(str(Path(directory) / "panorama.ppm"))
                self.assertEqual(panorama.shape, arrays["a"].shape)
                self.assertTrue(np.all(panorama[arrays["coverage"] == 0] == 0))
            with self.assertRaises(ValueError):
                registration.export_registration(arrays, metadata, Path(directory))

    def test_support_extension(self):
        a = np.full((20, 30, 3), 80, np.uint8)
        b = np.full((20, 30, 3), 150, np.uint8)
        h = np.array([[1, 0, 12], [0, 1, 5], [0, 0, 1]], float)
        arrays, _ = registration.prepare_canvases(a, b, h)
        self.assertTrue(np.all(arrays["a"][0:5, 0:30] == 80))
        self.assertTrue(np.all(arrays["b"][0:5, 0:30] == 80))
        self.assertTrue(np.all(arrays["a"][20:25, 12:42] == 150))
        self.assertTrue(np.all(arrays["b"][20:25, 12:42] == 150))
        self.assertTrue(np.all(arrays["mask"][0:5, 0:30] == 255))
        self.assertTrue(np.all(arrays["mask"][20:25, 12:42] == 0))
        # Replicated source edges keep uncovered corners nonblack for pyramids.
        self.assertTrue(np.all(arrays["a"][arrays["coverage"] == 0] > 0))

    def test_reject_invalid_geometry_and_texture(self):
        a = np.full((32, 32, 3), 100, np.uint8)
        with self.assertRaises(ValueError):
            registration.estimate_homography(a, a)
        for h in (np.zeros((3, 3)), np.diag([100, 100, 1]),
                  np.array([[1, 0, 0], [0, 1, 0], [-0.1, 0, 1]], float)):
            with self.assertRaises(ValueError):
                registration.prepare_canvases(a, a, h, max_canvas_pixels=10000)


if __name__ == "__main__":
    unittest.main()
