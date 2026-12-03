"""Plot pipeline speedup versus CPU worker count from a sweep_threads.py summary.csv."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, help="summary.csv, or the sweep folder containing it")
    parser.add_argument("--output", type=Path, help="PNG path (default: speedup.png beside the CSV)")
    parser.add_argument("--title", default="Pipeline speedup vs. CPU workers")
    args = parser.parse_args()
    summary = args.summary / "summary.csv" if args.summary.is_dir() else args.summary
    rows = list(csv.DictReader(summary.open()))
    output = args.output or summary.with_name("speedup.png")

    fig, (ax_speed, ax_time) = plt.subplots(1, 2, figsize=(11, 4.5))
    max_threads = 1
    for backend in sorted({r["backend"] for r in rows}):
        data = sorted((int(r["threads"]), float(r["pipeline_ms"]) / 1000) for r in rows if r["backend"] == backend)
        threads = [t for t, _ in data]
        seconds = [s for _, s in data]
        base = dict(data).get(1)
        if base is None:
            raise SystemExit(f"{backend}: no 1-thread row to use as the speedup baseline")
        max_threads = max(max_threads, *threads)
        ax_speed.plot(threads, [base / s for s in seconds], marker="o", label=backend.upper())
        ax_time.plot(threads, seconds, marker="o", label=backend.upper())
        for t, s in data:
            ax_speed.annotate(f"{base / s:.2f}x", (t, base / s), textcoords="offset points",
                              xytext=(0, 6), ha="center", fontsize=8)

    ax_speed.plot([1, max_threads], [1, max_threads], linestyle="--", color="gray", label="Ideal (linear)")
    ax_speed.set_ylim(0, None)
    for ax in (ax_speed, ax_time):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("CPU worker threads")
        ax.grid(True, alpha=0.3)
        ax.legend()
    ticks = sorted({int(r["threads"]) for r in rows})
    for ax in (ax_speed, ax_time):
        ax.set_xticks(ticks, [str(t) for t in ticks])
    ax_speed.set_ylabel("Speedup vs. 1 thread (pipeline median)")
    ax_time.set_ylabel("Pipeline median (s)")
    ax_speed.set_title(args.title)
    ax_time.set_title("Pipeline time")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    print("PLOT", output)


if __name__ == "__main__":
    main()
