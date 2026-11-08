"""Run reproducible blending sweeps and save per-run CSV plus machine metadata."""
import argparse
import csv
import datetime
import io
import json
import os
from pathlib import Path
import platform
import subprocess


def capture(command):
    try:
        run = subprocess.run(command, capture_output=True, text=True, timeout=20)
        return {"command": command, "returncode": run.returncode, "stdout": run.stdout, "stderr": run.stderr}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"command": command, "error": str(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--sizes", nargs="+", default=["640x360", "1920x1080", "3840x2160"])
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--levels", type=int, default=5)
    parser.add_argument("--backend", choices=["cpu", "cuda", "all"], default="cpu")
    args = parser.parse_args()
    sizes = []
    for size in args.sizes:
        try:
            width, height = map(int, size.lower().split("x"))
            if width < 2 or height < 2:
                raise ValueError()
        except ValueError:
            parser.error(f"Invalid size: {size}")
        sizes.append((width, height))
    args.output.mkdir(parents=True, exist_ok=True)
    name = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    metadata = {
        "timestamp_utc": name,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "executable": str(args.executable.resolve()),
        "parameters": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "git_revision": capture(["git", "rev-parse", "HEAD"]),
        "git_status": capture(["git", "status", "--short"]),
        "gpu": capture(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"]),
        "compiler": capture(["g++", "--version"]),
        "cuda_compiler": capture(["nvcc", "--version"]),
        "timing_scope": "blend call wall time including validation, allocation and transfers; warmup excluded; no I/O or alignment",
        "runs": [],
    }
    metadata_path = args.output / f"{name}.json"
    combined = []
    try:
        for width, height in sizes:
            command = [str(args.executable.resolve()), "benchmark", "--width", str(width), "--height", str(height),
                       "--threads", str(args.threads), "--iterations", str(args.iterations), "--levels", str(args.levels),
                       "--backend", args.backend]
            result = subprocess.run(command, capture_output=True, text=True, timeout=3600)
            metadata["runs"].append({"command": command, "returncode": result.returncode, "stderr": result.stderr})
            print(result.stdout, end="", flush=True)
            if result.returncode:
                raise RuntimeError(result.stderr.strip() or "Benchmark failed")
            combined.extend(csv.DictReader(io.StringIO(result.stdout)))
        output_path = args.output / f"{name}.csv"
        with output_path.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(combined[0]))
            writer.writeheader()
            writer.writerows(combined)
        print(f"Saved {output_path}")
    finally:
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
