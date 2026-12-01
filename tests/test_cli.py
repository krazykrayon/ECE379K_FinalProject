"""Exercise the public CLI with generated input files and no third-party Python packages."""
from pathlib import Path
import csv
import io
import json
import random
import struct
import subprocess
import sys
import tempfile


executable = str(Path(sys.argv[1]).resolve())
gpu = "--cuda" in sys.argv[2:]
backend = "cuda" if gpu else "cpu"


def run(*arguments, success=True):
    result = subprocess.run([executable, *map(str, arguments)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=120)
    if gpu and "CUDA backend" in result.stderr and "unavailable" in result.stderr:
        raise SystemExit(77)
    assert (result.returncode == 0) == success, (arguments, result.stdout, result.stderr)
    return result


def read_pfm(path):
    with path.open("rb") as stream:
        assert stream.readline().strip() == b"PF"
        width, height = map(int, stream.readline().split())
        order = "<" if float(stream.readline()) < 0 else ">"
        values = struct.unpack(order + "f" * (width * height * 3), stream.read())
    return width, height, values


scratch = Path(__file__).resolve().parents[1] / "build-test"
scratch.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(dir=scratch) as directory:
    root = Path(directory)
    source = root / "constant image.ppm"
    source.write_bytes(b"P6\n7 5\n255\n" + bytes([64, 128, 192]) * 35)
    run("pyramid", source, root / "pyramid", "--levels", 8, "--backend", backend)
    sizes = [(7, 5), (4, 3), (2, 2), (1, 1)]
    for level, size in enumerate(sizes):
        width, height, gaussian = read_pfm(root / "pyramid" / f"gaussian_{level}.pfm")
        assert (width, height) == size
        for index, sample in enumerate(gaussian):
            assert abs(sample - [64, 128, 192][index % 3] / 255) < 1e-6
        _, _, laplacian = read_pfm(root / "pyramid" / f"laplacian_{level}.pfm")
        if level < len(sizes) - 1:
            assert max(map(abs, laplacian)) < 1e-6
        else:
            assert max(abs(a-b) for a, b in zip(gaussian, laplacian)) < 1e-6
    overview = (root / "pyramid" / "overview.png").read_bytes()
    assert overview[:8] == b"\x89PNG\r\n\x1a\n"
    run("pyramid", root / "pyramid/gaussian_0.png", root / "pyramid", success=False)
    assert (root / "pyramid/gaussian_0.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    run("pyramid", source, root / "pyramid", "--levels", 2, "--backend", backend)
    assert len(list((root / "pyramid").glob("gaussian_*.pfm"))) == 2

    # Two exact translated crops let the CLI register and stitch without a dataset.
    width, height = 360, 220
    texture = bytearray([35] * (width * height * 3))
    rng = random.Random(379)
    for _ in range(1100):
        x, y, radius = rng.randrange(10, width-10), rng.randrange(10, height-10), rng.randrange(2, 7)
        color = bytes(rng.randrange(40, 250) for _ in range(3))
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if dx * dx + dy * dy <= radius * radius:
                    index = ((y + dy) * width + x + dx) * 3
                    texture[index:index+3] = color
    paths = []
    for offset in (0, 70):
        crop = b"".join(texture[(row*width+offset)*3:(row*width+offset+280)*3] for row in range(200))
        path = root / f"view-{offset}.ppm"
        path.write_bytes(b"P6\n280 200\n255\n" + crop)
        paths.append(path)
    report = root / "report.json"
    run("stitch", root / "result.png", *paths, "--backend", backend, "--threads", 2, "--report", report)
    result = json.loads(report.read_text())
    assert result["pairs"][0]["accepted"]
    assert abs(result["images"][1]["to_anchor"][2] - 70) < 2
    demo = root / "warp-demo"
    run("warp", demo, *paths, "--backend", backend, "--threads", 2)
    warp = json.loads((demo / "warp.json").read_text())
    assert warp["kind"] == "warp_only" and not warp["blending"]
    assert warp["overlay"] == "last_covered_image_wins"
    assert warp["cpu_reference_checked"] == gpu
    assert warp["coverage_mismatches"] == 0 and warp["max_image_error"] <= 2e-5
    assert abs(warp["images"][1]["to_anchor"][2] - 70) < 2
    for name in ["overview.png", "overlay.png", "input_0.png", "input_1.png",
                 "warped_0.png", "warped_1.png", "coverage_0.png", "coverage_1.png"]:
        assert (demo / name).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    data = (demo / "warped_1.png").read_bytes()
    assert struct.unpack(">II", data[16:24]) == (warp["width"], warp["height"])
    protected = (demo / "input_0.png").read_bytes()
    run("warp", demo, demo / "input_0.png", paths[1], success=False)
    assert (demo / "input_0.png").read_bytes() == protected
    run("warp", root / "bad-warp", *paths, "--max-side", 0, success=False)
    run("stitch", paths[0], *paths, success=False)
    dangling_report = root / "dangling-report.json"
    dangling_image = root / "dangling-image.png"
    try:
        dangling_report.symlink_to(dangling_image)
    except OSError:
        pass
    else:
        run("stitch", dangling_image, *paths, "--report", dangling_report, success=False)
        assert not dangling_image.exists()
    bench = run("benchmark", "--size", "65x33", "--runs", 2, "--threads", 2,
                "--backend", "all" if gpu else "cpu")
    rows = list(csv.DictReader(io.StringIO(bench.stdout)))
    assert len(rows) == (3 if gpu else 2)
    assert all(float(row["max_error"]) <= 2e-5 for row in rows)
    run("benchmark", "--size", "0x0", success=False)
    run("pyramid", source, root / "bad", "--levels", 0, success=False)

print("CLI image loading, pyramid export, native stitching and benchmark checks passed")
