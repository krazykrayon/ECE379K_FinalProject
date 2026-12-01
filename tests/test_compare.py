"""Check execution order and CPU1 reference math using deterministic fake reports.

No performance result or GPU availability is inferred from this fixture.
"""
from pathlib import Path
import contextlib
import csv
import importlib.util
import io
import json
import math
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "tools"))
spec = importlib.util.spec_from_file_location("compare_pipeline", root / "tools/compare_pipeline.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

def check(cpu_only):
    scratch = root / "build-test"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as temporary:
        folder = Path(temporary)
        executable = folder / "fake-stitcher"
        executable.write_bytes(b"fixture only")
        (folder / "CMakeCache.txt").write_text("test fixture, not a build")
        inputs = [folder / "a.ppm", folder / "b.ppm"]
        for path in inputs: path.write_bytes(b"fixture")
        calls = []
        state = {"clock": 0.0, "ending": False, "duration": 0.0}
        def clock():
            value = state["clock"]
            if state["ending"]:
                value += state["duration"]
                state["clock"] = value + 1
            state["ending"] = not state["ending"]
            return value
        def run(command, **kwargs):
            backend = command[command.index("--backend") + 1]
            workers = int(command[command.index("--threads") + 1])
            label = "cuda" if backend == "cuda" else ("cpu1" if workers == 1 else "cpu_threads")
            calls.append(label)
            pipeline, process = {"cuda": (2, 3), "cpu_threads": (4, 6), "cpu1": (10, 12)}[label]
            state["duration"] = process / 1000
            report = {"width": 4, "height": 3, "timings_ms": {"pipeline": pipeline, "file_io": 1}}
            Path(command[command.index("--report") + 1]).write_text(json.dumps(report))
            return SimpleNamespace(returncode=0, stdout="fixture", stderr="")
        argv = ["compare_pipeline.py", str(executable), *map(str, inputs),
                "--threads", "12", "--runs", "1", "--output", str(folder / "output")]
        if cpu_only: argv.append("--cpu-only")
        with patch.object(sys, "argv", argv), patch.object(module, "capture", return_value={}), \
             patch.object(module.subprocess, "run", side_effect=run), \
             patch.object(module.time, "perf_counter", side_effect=clock), contextlib.redirect_stdout(io.StringIO()):
            module.main()
        order = (["cuda"] if not cpu_only else []) + ["cpu_threads", "cpu1"]
        assert calls == [label for label in order for _ in range(2)], calls
        output = next((folder / "output").iterdir())
        rows = list(csv.DictReader((output / "summary.csv").open()))
        assert [r["mode"] for r in rows] == order
        expected = {"cuda": (5, 4), "cpu_threads": (2.5, 2), "cpu1": (1, 1)}
        for row in rows:
            pipeline, process = expected[row["mode"]]
            assert math.isclose(float(row["pipeline_speedup_vs_cpu1"]), pipeline, rel_tol=1e-9)
            assert math.isclose(float(row["process_speedup_vs_cpu1"]), process, rel_tol=1e-9)
        metadata = json.loads((output / "environment.json").read_text())
        assert metadata["execution_order"] == order
        assert all(command["returncode"] == 0 for command in metadata["commands"])

check(False)
check(True)
print("Comparison ordering and CPU1-relative pipeline/process ratios passed")

# Reject accidental reintroduction of Python 3.7-only subprocess keywords.
import benchmark
def legacy_run(command, stdout, stderr, universal_newlines, timeout):
    assert stdout == subprocess.PIPE and stderr == subprocess.PIPE
    assert universal_newlines is True and timeout == 30
    return SimpleNamespace(returncode=0, stdout="ok", stderr="")
import subprocess
with patch.object(benchmark.subprocess, "run", side_effect=legacy_run):
    assert benchmark.capture(["fixture"])["stdout"] == "ok"
print("Python 3.6 subprocess keyword compatibility passed")
