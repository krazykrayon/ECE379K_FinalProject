"""Graph per-stage times, overall times and speedups from a compare_pipeline.py summary.csv.

Usage: python tools/plot_compare.py [results/pipeline/<stamp> | summary.csv]
With no argument, the newest folder under results/pipeline is used.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (label, summary column, where it runs in the CUDA mode)
STAGES = [
    ("Feature detection", "features_ms", "CPU"),
    ("Feature matching", "matching_ms", "CPU"),
    ("Homography", "homography_ms", "CPU"),
    ("Warp", "warp_ms", "GPU"),
    ("Mask prep", "mask_preparation_ms", "GPU"),
    ("Blend", "blend_total_ms", "GPU"),
]
MODES = [("cpu1", "CPU, 1 thread"), ("cpu_threads", "CPU, {t} threads"), ("cuda", "CPU, {t} threads + GPU")]
COLORS = {"cpu1": "#257de0", "cpu_threads": "#f47230", "cuda": "#00b894"}
TEXT, MUTED = "#191919", "#666666"
GAP = 0.04  # surface gap between adjacent bars, in bar-width units


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.yaxis.label.set_color(TEXT)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


def grouped(ax, groups, series, values, fmt, log=False):
    """series: [(key, label)]; values[key] -> list aligned with groups."""
    width = 0.8 / len(series)
    for i, (key, label) in enumerate(series):
        xs = [g + (i - (len(series) - 1) / 2) * width for g in range(len(groups))]
        bars = ax.bar(xs, values[key], width * (1 - GAP), label=label, color=COLORS[key])
        ax.bar_label(bars, [fmt(v) for v in values[key]], fontsize=7, color=TEXT, padding=2)
    ax.set_xticks(range(len(groups)), groups)
    if log:
        ax.set_yscale("log")
    style(ax)
    ax.legend(frameon=False, labelcolor=TEXT)


def ms(v):
    return f"{v / 1000:.2f} s" if v >= 1000 else f"{v:.1f}" if v >= 10 else f"{v:.2f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("summary", type=Path, nargs="?")
    args = parser.parse_args()
    path = args.summary or max(Path("results/pipeline").glob("*/summary.csv"), key=lambda p: p.parent.name)
    if path.is_dir():
        path = path / "summary.csv"
    out = path.parent
    rows = {r["mode"]: r for r in csv.DictReader(path.open())}
    threads = rows.get("cpu_threads", rows.get("cuda", {})).get("threads", "N")
    modes = [(k, label.format(t=threads)) for k, label in MODES if k in rows]
    num = lambda mode, col: float(rows[mode].get(col) or 0)
    title_suffix = f"  ({rows[modes[0][0]]['width']}x{rows[modes[0][0]]['height']} output, median of {rows[modes[0][0]]['runs']} run(s))"

    # Table of everything graphed, for the report.
    with (out / "stage_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "cuda_mode_device"] + [f"{k}_ms" for k, _ in modes]
                   + [f"{k}_speedup_vs_cpu1" for k, _ in modes if k != "cpu1"])
        for label, col, dev in STAGES + [("CUDA init (one-time, outside pipeline)", "cuda_init_ms", "GPU"),
                                    ("Pipeline (no file I/O)", "pipeline_ms", "-"), ("Complete process", "process_ms", "-")]:
            vals = [num(k, col) for k, _ in modes]
            w.writerow([label, dev] + [f"{v:.3f}" for v in vals]
                       + [f"{num('cpu1', col) / num(k, col):.3f}" if num(k, col) and num('cpu1', col) else "" for k, _ in modes if k != "cpu1"])

    # 1. Per-stage execution time (log scale: stages span ~1 ms to several s).
    groups = [f"{label}" for label, _, dev in STAGES]
    fig, ax = plt.subplots(figsize=(12, 5.5))
    grouped(ax, groups, modes, {k: [num(k, c) for _, c, _ in STAGES] for k, _ in modes}, ms, log=True)
    ax.set_ylabel("Median time (ms, log scale)")
    ax.set_title("Execution time per pipeline stage" + title_suffix, color=TEXT, loc="left")
    fig.tight_layout(); fig.savefig(out / "stage_times.png", dpi=150); plt.close(fig)

    # 2. Overall time.
    overall = [("Pipeline\n(excl. file I/O)", "pipeline_ms"), ("Complete process\n(incl. decode/encode, startup)", "process_ms")]
    fig, ax = plt.subplots(figsize=(8, 5))
    grouped(ax, [g for g, _ in overall], modes, {k: [num(k, c) for _, c in overall] for k, _ in modes}, ms)
    ax.set_ylabel("Median time (ms)")
    ax.set_title("Overall execution time", color=TEXT, loc="left")
    fig.tight_layout(); fig.savefig(out / "overall_times.png", dpi=150); plt.close(fig)

    # 3. Speedup vs CPU1, per stage and overall.
    fast = [(k, l) for k, l in modes if k != "cpu1"]
    cols = [(l, c) for l, c, _ in STAGES] + [("Pipeline", "pipeline_ms"), ("Process", "process_ms")]
    fig, ax = plt.subplots(figsize=(12, 5.5))
    grouped(ax, [l for l, _ in cols], fast,
            {k: [num("cpu1", c) / num(k, c) if num(k, c) else 0 for _, c in cols] for k, _ in fast},
            lambda v: f"{v:.2f}x", log=True)
    ax.axhline(1, color=MUTED, linestyle="--", linewidth=1)
    ax.text(-0.45, 1.05, "CPU1 = 1x", va="bottom", ha="left", fontsize=8, color=MUTED)
    ax.axvline(len(STAGES) - 0.5, color="#cccccc", linewidth=1)
    ax.set_ylabel("Speedup vs. CPU 1 thread (log scale)")
    ax.set_title("Speedup over single-threaded CPU" + title_suffix, color=TEXT, loc="left")
    fig.tight_layout(); fig.savefig(out / "speedups.png", dpi=150); plt.close(fig)

    # 4. Where GPU-mode warp+blend time goes: kernels vs transfers vs allocation.
    if "cuda" in rows:
        parts = [("Kernels", ["warp_kernel_ms", "gaussian_ms", "laplacian_ms", "mix_ms", "reconstruct_ms"], "#00b894"),
                 ("Transfers", ["warp_upload_ms", "warp_download_ms", "upload_ms", "download_ms"], "#257de0"),
                 ("Allocation/pack", ["allocation_ms", "pack_ms"], "#f2a600"),
                 ("Mask prep", ["mask_preparation_ms"], "#6a4ce2"),
                 ("CUDA init (one-time, not in pipeline)", ["cuda_init_ms"], "#cccccc")]
        fig, ax = plt.subplots(figsize=(11, 2.6))
        left = 0
        for label, keys, color in parts:
            v = sum(num("cuda", k) for k in keys)
            if not v and label.startswith("CUDA init"):
                continue
            ax.barh([0], [v], left=left, color=color, label=f"{label}: {ms(v)} ms", edgecolor="white", linewidth=2)
            left += v
        ax.set_yticks([]); style(ax); ax.grid(axis="x", color="#e5e5e5"); ax.grid(axis="y", visible=False)
        ax.set_xlabel("ms (GPU mode: warp + mask + blend, then one-time CUDA init)")
        ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5), labelcolor=TEXT)
        ax.set_title("GPU-mode downstream time breakdown", color=TEXT, loc="left")
        fig.tight_layout(); fig.savefig(out / "gpu_breakdown.png", dpi=150); plt.close(fig)

    print("Graphs and stage_summary.csv written to", out)


if __name__ == "__main__":
    main()
