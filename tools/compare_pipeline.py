"""Compare full stitching with CPU1, CPU threads, and CUDA warp/blend."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import shutil
import time

from benchmark import capture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--levels", type=int, default=6)
    parser.add_argument("--features", type=int, default=1200)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results/pipeline"))
    args = parser.parse_args()
    if not 2 <= len(args.images) <= 32 or not 2 <= args.threads <= 256:
        parser.error("Use 2 to 32 images and 2 to 256 CPU threads")
    if not 1 <= args.runs <= 1000 or not 1 <= args.levels <= 32:
        parser.error("Use 1 to 1000 runs and 1 to 32 levels")
    if not 16 <= args.features <= 5000:
        parser.error("Use 16 to 5000 features")
    executable = str(args.executable.resolve(strict=True))
    images = [path.resolve(strict=True) for path in args.images]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output / stamp
    output.mkdir(parents=True, exist_ok=False)
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        wsl_smi = Path("/usr/lib/wsl/lib/nvidia-smi")
        nvidia_smi = str(wsl_smi) if wsl_smi.exists() else "nvidia-smi"
    metadata = {
        "time_utc": stamp, "runs": args.runs, "warmups_per_mode": 1,
        "git": capture(["git", "rev-parse", "HEAD"]),
        "working_tree": capture(["git", "status", "--short"]),
        "cpu": capture(["lscpu"]),
        "gpu": capture([nvidia_smi, "--query-gpu=name,driver_version", "--format=csv"]),
        "inputs": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in images},
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for pattern in ("src/*.cpp", "gpu/*", "include/stitch/*.hpp")
            for p in sorted(Path('.').glob(pattern)) if p.is_file()},
        # Multi-config generators (Visual Studio) put the exe in Release/ below the cache.
        "build_cache": next((d / "CMakeCache.txt").read_text()
            for d in (args.executable.resolve().parent, args.executable.resolve().parent.parent)
            if (d / "CMakeCache.txt").exists()),
        "thread_placement": "OS scheduling; no explicit affinity", "commands": []}
    modes = [("cpu_threads", "cpu", args.threads), ("cpu1", "cpu", 1)]
    if not args.cpu_only:
        modes.insert(0, ("cuda", "cuda", args.threads))
    metadata["execution_order"] = [label for label, _, _ in modes]
    metadata["gpu_state_before_mode"] = {}
    metadata["power_state"] = capture(["powershell.exe", "-NoProfile", "-Command",
        "Add-Type -AssemblyName System.Windows.Forms; "
        "$taskPower=[System.Windows.Forms.SystemInformation]::PowerStatus; "
        "[pscustomobject]@{AC=$taskPower.PowerLineStatus.ToString(); "
        "BatteryPercent=[math]::Round(100*$taskPower.BatteryLifePercent)} | ConvertTo-Json -Compress"])

    rows = []
    try:
        for label, backend, threads in modes:
            # Read-only snapshots, outside timed calls. These do not force clocks
            # and do not represent telemetry during the measured workload.
            metadata["gpu_state_before_mode"][label] = capture([nvidia_smi,
                "--query-gpu=pstate,temperature.gpu,clocks.sm,clocks.mem,power.draw,power.limit",
                "--format=csv"])
            reports, process_times = [], []
            for index in range(args.runs + 1):
                run = "warmup" if index == 0 else str(index)
                report = output / f"{label}-{run}.json"
                command = [executable, "stitch", str(output / f"{label}.png"),
                    *map(str, images), "--backend", backend, "--threads", str(threads),
                    "--levels", str(args.levels), "--features", str(args.features), "--report", str(report)]
                start = time.perf_counter()
                result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=600)
                wall_ms = (time.perf_counter() - start) * 1000
                metadata["commands"].append({"command": command, "returncode": result.returncode,
                    "stdout": result.stdout, "stderr": result.stderr, "warmup": index == 0})
                if result.returncode:
                    raise RuntimeError(result.stderr)
                if index:
                    reports.append(json.loads(report.read_text()))
                    process_times.append(wall_ms)
            row = {"mode": label, "backend": backend, "threads": threads,
                "runs": args.runs, "width": reports[0]["width"], "height": reports[0]["height"],
                "process_ms": statistics.median(process_times)}
            for key in reports[0]["timings_ms"]:
                row[key + "_ms"] = statistics.median(r["timings_ms"][key] for r in reports)
            rows.append(row)
            print(f"{label}: pipeline {row['pipeline_ms']:.3f} ms, process {row['process_ms']:.3f} ms", flush=True)
        # CPU1 is intentionally last; never infer the reference from row position.
        baseline = next(row for row in rows if row["mode"] == "cpu1")
        for row in rows:
            row["pipeline_speedup_vs_cpu1"] = baseline["pipeline_ms"] / row["pipeline_ms"]
            row["process_speedup_vs_cpu1"] = baseline["process_ms"] / row["process_ms"]
            print(f"{row['mode']}: speedup vs CPU1 - pipeline "
                  f"{row['pipeline_speedup_vs_cpu1']:.2f}x; complete process "
                  f"{row['process_speedup_vs_cpu1']:.2f}x", flush=True)
        with (output / "summary.csv").open("x", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    finally:
        (output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(output / "summary.csv")


if __name__ == "__main__":
    main()
