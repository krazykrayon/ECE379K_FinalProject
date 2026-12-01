"""Save reproducible blend measurements and metadata for the final report."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess


def capture(command):
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=30)
        return {"command": command, "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"command": command, "error": str(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--levels", type=int, default=6)
    parser.add_argument("--sizes", nargs="+", default=["640x360", "1920x1080", "3840x2160"])
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.runs < 1 or args.threads < 1 or args.levels < 1:
        parser.error("Runs, threads and levels must be positive")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    metadata = {"time_utc": stamp, "platform": platform.platform(), "logical_cpus": os.cpu_count(),
        "cpu": capture(["lscpu"]), "gpu": capture(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"]),
        "compiler": capture(["c++", "--version"]), "cuda_compiler": capture(["nvcc", "--version"]),
        "git": capture(["git", "rev-parse", "HEAD"]), "working_tree": capture(["git", "status", "--short"]),
        "thread_placement": "OS scheduling; no explicit affinity", "runs": []}
    cache = args.executable.resolve().parent / "CMakeCache.txt"
    metadata["build_cache"] = cache.read_text() if cache.exists() else "unavailable"
    source_paths = sorted(Path("src").glob("*.cpp")) + sorted(Path("gpu").glob("*")) + sorted(Path("include/stitch").glob("*.hpp"))
    metadata["source_sha256"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths if path.is_file()}
    rows = []
    try:
        for size in args.sizes:
            command = [str(args.executable.resolve()), "benchmark", "--size", size, "--threads", str(args.threads),
                "--runs", str(args.runs), "--levels", str(args.levels), "--backend", "all" if args.backend == "cuda" else "cpu"]
            result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=600)
            metadata["runs"].append({"command": command, "returncode": result.returncode, "stderr": result.stderr})
            print(result.stdout, end="", flush=True)
            if result.returncode:
                raise RuntimeError(result.stderr)
            rows.extend(csv.DictReader(io.StringIO(result.stdout)))
        with (args.output / f"{stamp}.csv").open("x", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    finally:
        (args.output / f"{stamp}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(args.output / stamp)


if __name__ == "__main__":
    main()
