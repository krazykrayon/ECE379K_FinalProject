"""End-to-end CLI regression tests; only Python's standard library required."""
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile

exe = str(Path(sys.argv[1]).resolve())
test_cuda = "--cuda" in sys.argv[2:]

def run(*args, ok=True):
    result = subprocess.run([exe, *map(str, args)], capture_output=True, text=True, timeout=120)
    assert (result.returncode == 0) == ok, (args, result.stdout, result.stderr)
    return result

scratch = Path(__file__).resolve().parents[1] / "build"
scratch.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(prefix="stitch_cli_", dir=scratch) as temp:
    root = Path(temp)
    data = root / "data"
    run("generate", data, "--width", 96, "--height", 64, "--dx", 23, "--dy", -7, "--seed", 5)
    truth = json.loads((data / "truth.json").read_text())
    assert (truth["dx"], truth["dy"]) == (23, -7)
    run("generate", data, ok=False)  # Existing files remain protected.
    explicit = root / "explicit.ppm"
    automatic = root / "auto.ppm"
    run("stitch", data / "a.ppm", data / "b.ppm", explicit, "--dx", 23, "--dy", -7, "--threads", 2)
    estimated = run("stitch", data / "a.ppm", data / "b.ppm", automatic, "--max-shift", 32, "--threads", 2)
    assert "dx=23 dy=-7" in estimated.stdout, estimated.stdout
    assert explicit.read_bytes() == automatic.read_bytes()
    if test_cuda:
        gpu = root / "gpu.ppm"
        run("stitch", data / "a.ppm", data / "b.ppm", gpu, "--max-shift", 32, "--backend", "cuda")
        cpu_bytes = automatic.read_bytes().split(b"\n", 3)
        gpu_bytes = gpu.read_bytes().split(b"\n", 3)
        assert cpu_bytes[:3] == gpu_bytes[:3]
        assert len(cpu_bytes[3]) == len(gpu_bytes[3])
        assert max(abs(a-b) for a, b in zip(cpu_bytes[3], gpu_bytes[3])) <= 1
    (root / "mask.pgm").write_bytes(b"P5\n96 64\n255\n" + bytes([255]) * (96 * 64))
    (root / "coverage.pgm").write_bytes(b"P5\n96 64\n255\n" + bytes([0]) * (96 * 64))
    selected = root / "selected.ppm"
    run("blend", data / "a.ppm", data / "b.ppm", root / "mask.pgm", selected, "--threads", 2)
    assert selected.read_bytes() == (data / "a.ppm").read_bytes()
    covered = root / "covered.ppm"
    run("blend", data / "a.ppm", data / "b.ppm", root / "mask.pgm", covered, "--coverage", root / "coverage.pgm")
    assert covered.read_bytes().endswith(bytes(96 * 64 * 3))
    if test_cuda:
        gpu_covered = root / "gpu-covered.ppm"
        run("blend", data / "a.ppm", data / "b.ppm", root / "mask.pgm", gpu_covered,
            "--coverage", root / "coverage.pgm", "--backend", "cuda")
        assert gpu_covered.read_bytes() == covered.read_bytes()
    run("stitch", data / "a.ppm", data / "b.ppm", explicit, "--dx", 23, ok=False)
    bench = run("benchmark", "--width", 65, "--height", 33, "--iterations", 2, "--threads", 2, "--csv", root / "bench.csv")
    rows = list(csv.DictReader(io.StringIO(bench.stdout)))
    assert len(rows) == 2 and {r["threads"] for r in rows} == {"1", "2"}
    assert all(float(r["max_abs_error"]) <= 2e-4 and float(r["median_ms"]) > 0 for r in rows)
    assert (root / "bench.csv").read_text() == bench.stdout
    native = root / "native"
    run("generate", native, "--width", 320, "--height", 240, "--dx", 71, "--dy", -9)
    native_output = root / "native.ppm"
    native_report = root / "native.json"
    run("panorama", native_output, native / "a.ppm", native / "b.ppm", "--features", 600,
        "--threads", 2, "--diagnostics", native_report)
    report = json.loads(native_report.read_text())
    assert len(report["images"]) == 2 and report["pairs"][0]["accepted"]
    h = report["images"][1]["to_anchor"]
    for x, y in [(30, 30), (280, 200)]:
        z = h[6] * x + h[7] * y + h[8]
        assert abs((h[0] * x + h[1] * y + h[2]) / z - x - 71) < 2
        assert abs((h[3] * x + h[4] * y + h[5]) / z - y + 9) < 2
    run("panorama", native_output, native / "a.ppm", native / "b.ppm", ok=False)
    dangling_output = root / "dangling-output.ppm"
    dangling_report = root / "dangling-report.json"
    try:
        dangling_report.symlink_to(dangling_output)
    except (OSError, NotImplementedError):
        pass  # Windows can require privileges to create symbolic links.
    else:
        run("panorama", dangling_output, native / "a.ppm", native / "b.ppm", "--diagnostics", dangling_report, ok=False)
        assert not dangling_output.exists()
    flat = root / "flat.ppm"
    flat.write_bytes(b"P6\n320 240\n255\n" + bytes([100]) * (320 * 240 * 3))
    run("panorama", root / "bad-native.ppm", native / "a.ppm", flat, ok=False)
    if test_cuda:
        native_gpu = root / "native-gpu.ppm"
        run("panorama", native_gpu, native / "a.ppm", native / "b.ppm", "--features", 600, "--threads", 2, "--backend", "cuda")
        a, b = native_output.read_bytes().split(b"\n", 3), native_gpu.read_bytes().split(b"\n", 3)
        assert a[:3] == b[:3] and len(a[3]) == len(b[3])
        assert max(abs(x-y) for x, y in zip(a[3], b[3])) <= 1
    if test_cuda:
        result = run("benchmark", "--width", 65, "--height", 33, "--iterations", 2, "--threads", 2, "--backend", "all")
        gpu_rows = list(csv.DictReader(io.StringIO(result.stdout)))
        assert len(gpu_rows) == 3 and gpu_rows[-1]["backend"] == "cuda"
        assert all(float(row["max_abs_error"]) <= 2e-4 for row in gpu_rows)
        assert float(gpu_rows[-1]["compute_median_ms"]) > 0
    for options in [("--width", "0"), ("--threads", "0"), ("--iterations", "-1"), ("--unknown", "2"), ("--backend", "garbage"), ("--levels",), ("--width", "12x")]:
        run("benchmark", *options, ok=False)
print("CLI integration tests passed")
