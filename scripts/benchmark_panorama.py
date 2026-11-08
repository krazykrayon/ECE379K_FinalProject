"""Benchmark the complete native panorama CLI, including registration and I/O."""
import argparse
import csv
import datetime
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("results/panorama"))
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    if len(args.images) < 2 or args.iterations < 1 or args.threads < 1:
        parser.error("Need at least two images and positive iterations/threads")
    args.output.mkdir(parents=True, exist_ok=True)
    cases = [("cpu", 1)]
    if args.threads != 1:
        cases.append(("cpu", args.threads))
    if args.cuda:
        cases.append(("cuda", args.threads))
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    records, rows = [], []
    # All scratch outputs are unique and contained in this task-owned directory.
    with tempfile.TemporaryDirectory(prefix="panorama-bench-", dir=args.output) as scratch:
        scratch = Path(scratch)
        for backend, threads in cases:
            samples = []
            for iteration in range(args.iterations):
                output = scratch / f"{backend}-{threads}-{iteration}.ppm"
                report = output.with_suffix(".json")
                command = [str(args.executable.resolve()), "panorama", str(output),
                    *map(str, args.images), "--backend", backend, "--threads", str(threads), "--diagnostics", str(report)]
                start = time.perf_counter()
                result = subprocess.run(command, capture_output=True, text=True, timeout=600)
                wall_ms = (time.perf_counter()-start)*1000
                if result.returncode:
                    raise RuntimeError(result.stderr)
                data = json.loads(report.read_text())
                data.update(backend=backend, threads=threads, iteration=iteration, process_wall_ms=wall_ms)
                records.append(data)
                samples.append(data)
                print(f"{backend}/{threads} iteration {iteration+1}: {wall_ms:.1f}ms process wall; {result.stdout.strip()}", flush=True)
                output.unlink()
                report.unlink()
            row = {"backend": backend, "threads": threads, "iterations": args.iterations,
                   "width": samples[0]["width"], "height": samples[0]["height"]}
            for field in ("registration_ms", "composition_ms", "total_with_io_ms", "process_wall_ms"):
                row[f"median_{field}"] = statistics.median(s[field] for s in samples)
            rows.append(row)
    with (args.output / f"{stamp}.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / f"{stamp}.json").write_text(json.dumps({"timestamp_utc": stamp,
        "scope": "fresh CLI processes, includes startup, native registration, warping, blending and image I/O; no warmup excluded",
        "executable": str(args.executable.resolve()), "inputs": list(map(str, args.images)), "runs": records}, indent=2)+"\n")
    print(f"Saved {args.output / stamp}", flush=True)


if __name__ == "__main__":
    main()
