"""Measure full-pipeline scaling across CPU worker counts in shuffled rounds."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import time

from benchmark import capture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--threads", nargs="+", type=int)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--levels", type=int, default=6)
    parser.add_argument("--features", type=int, default=1800)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results/threads"))
    args = parser.parse_args()
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    counts = sorted(set(args.threads or [n for n in [1, 2, 4, 8, 12, 16, available,
        min(256, 2 ** available.bit_length())] if n <= max(32, available)]))
    if not counts or any(n < 1 or n > 256 for n in counts):
        parser.error("Worker counts must be between 1 and 256")
    if not 1 <= args.runs <= 100 or not 1 <= args.levels <= 32 or not 16 <= args.features <= 5000:
        parser.error("Use 1..100 runs, 1..32 levels and 16..5000 features")
    if not 2 <= len(args.images) <= 32:
        parser.error("Use 2 to 32 input images")
    executable = args.executable.resolve(strict=True)
    images = [p.resolve(strict=True) for p in args.images]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output / stamp
    output.mkdir(parents=True, exist_ok=False)
    metadata = {"time_utc": stamp, "available_cpus": available, "threads": counts,
        "measured_rounds": args.runs, "warmups_per_case": 1, "shuffle_seed": 379,
        "thread_placement": "OS scheduling; no explicit affinity or thermal control",
        "cpu": capture(["lscpu"]),
        "gpu": capture(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"]),
        "host_cpu": capture(["powershell.exe", "-NoProfile", "-Command",
            "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json -Compress"]),
        "git": capture(["git", "rev-parse", "HEAD"]),
        "working_tree": capture(["git", "status", "--short"]),
        "inputs": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in images},
        "executable_sha256": hashlib.sha256(executable.read_bytes()).hexdigest(),
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for pattern in ("src/*.cpp", "gpu/*", "include/stitch/*.hpp", "tools/sweep_threads.py")
            for p in sorted(Path('.').glob(pattern)) if p.is_file()},
        "build_cache": (executable.parent / "CMakeCache.txt").read_text(), "commands": []}
    cases = [(backend, n) for backend in (["cpu"] if args.cpu_only else ["cpu", "cuda"]) for n in counts]
    samples = {case: [] for case in cases}
    randomizer = random.Random(379)
    reference = None
    try:
        for round_index in range(args.runs + 1):
            order = cases.copy()
            randomizer.shuffle(order)
            for backend, threads in order:
                label = f"{backend}-{threads}"
                run = "warmup" if round_index == 0 else str(round_index)
                report_path = output / f"{label}-{run}.json"
                command = [str(executable), "stitch", str(output / f"{label}.png"),
                    *map(str, images), "--backend", backend, "--threads", str(threads),
                    "--levels", str(args.levels), "--features", str(args.features),
                    "--report", str(report_path)]
                start = time.perf_counter()
                result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=600)
                process_ms = (time.perf_counter() - start) * 1000
                metadata["commands"].append({"round": round_index, "command": command,
                    "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr})
                if result.returncode:
                    raise RuntimeError(result.stderr)
                report = json.loads(report_path.read_text())
                registration = (report["width"], report["height"], report["images"])
                if reference is None:
                    reference = registration
                if registration != reference:
                    raise RuntimeError(f"Registration changed for {label} round {round_index}")
                timing = report["timings_ms"]
                print(f"{run:>6} {backend:>4} threads={threads:2}: pipeline {timing['pipeline']:.1f} ms", flush=True)
                if round_index:
                    row = {"backend": backend, "threads": threads, "round": round_index,
                        "process_ms": process_ms, **{k + "_ms": v for k, v in timing.items()}}
                    samples[(backend, threads)].append(row)
                    fresh = not (output / "samples.csv").exists()
                    with (output / "samples.csv").open("a", newline="") as file:
                        writer = csv.DictWriter(file, fieldnames=list(row))
                        if fresh:
                            writer.writeheader()
                        writer.writerow(row)
        summary = []
        for (backend, threads), rows in samples.items():
            row = {"backend": backend, "threads": threads, "runs": len(rows)}
            for key in rows[0]:
                if key.endswith("_ms"):
                    row[key] = statistics.median(r[key] for r in rows)
            row["pipeline_min_ms"] = min(r["pipeline_ms"] for r in rows)
            row["pipeline_max_ms"] = max(r["pipeline_ms"] for r in rows)
            summary.append(row)
        for row in summary:
            baseline = next((r["pipeline_ms"] for r in summary if r["backend"] == row["backend"] and r["threads"] == 1), None)
            row["speedup_vs_same_backend_1_thread"] = baseline / row["pipeline_ms"] if baseline else ""
        with (output / "summary.csv").open("x", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        print("SUMMARY", output / "summary.csv", flush=True)
        for backend in (["cpu"] if args.cpu_only else ["cpu", "cuda"]):
            best = min((r for r in summary if r["backend"] == backend), key=lambda r: r["pipeline_ms"])
            print(f"BEST {backend}: {best['threads']} threads, {best['pipeline_ms']:.1f} ms", flush=True)
    finally:
        (output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
