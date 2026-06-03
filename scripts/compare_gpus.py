#!/usr/bin/env python3
"""Combine QueueStress analysis across multiple GPUs.

Usage:
  python3 scripts/compare_gpus.py results/gh200.csv results/a100.csv results/mi210.csv --outdir results/cross_gpu
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def configure_matplotlib_cache() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        user = os.environ.get("USER", "user")
        os.environ["MPLCONFIGDIR"] = str(Path(os.environ.get("TMPDIR", "/tmp")) / f"gqs_matplotlib_{user}")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)


configure_matplotlib_cache()

try:
    import pandas as pd
    import matplotlib.pyplot as plt
    import numpy as np
except Exception as exc:
    print(
        "compare_gpus.py requires pandas, numpy, and matplotlib. "
        "Use `scripts/compare_gpus.sh ...` or run with "
        "`stress/bin/python scripts/compare_gpus.py ...`.\n"
        f"Import error: {exc}",
        file=sys.stderr,
    )
    raise SystemExit(2)


ASPECT_LABELS = {
    "queue_mediated_memory": "Memory Traffic",
    "cas_metadata_pressure": "Atomic Metadata",
    "ticket_spin_pressure": "Spin Waiting",
    "boundary_full_empty_pressure": "Capacity Boundary",
    "gwfq_patience_pressure": "Slow-Path Patience",
    "queue_fed_sm_compute": "Compute Pipeline",
    "shared_lds_bank_probe": "Shared/LDS Banks",
    "fairness_sensitivity": "Scheduling Fairness",
}


def aspect_label(aspect: object) -> str:
    text = str(aspect)
    base = text.split("_alt", 1)[0]
    label = ASPECT_LABELS.get(base)
    if label is None:
        label = base.replace("_", " ").title()
    if "_alt" in text:
        label += " Alt"
    return label


def analyze(csv_path: Path, outdir: Path) -> Path:
    name = csv_path.stem.replace(".", "_")
    analysis_dir = outdir / "per_gpu" / name
    summary = analysis_dir / "selector_recommendations.csv"
    if not summary.exists():
        script = Path(__file__).with_name("analyze_results.py")
        subprocess.run([sys.executable, str(script), str(csv_path), "--outdir", str(analysis_dir)], check=True)
    return summary


def save(fig, outdir: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(outdir / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(outdir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+", help="raw QueueStress CSVs from different GPUs")
    ap.add_argument("--outdir", default="results/cross_gpu")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    frames = []
    for c in args.csv:
        cpath = Path(c)
        sel = pd.read_csv(analyze(cpath, outdir))
        sel["source_csv"] = str(cpath)
        frames.append(sel)
    if not frames:
        return 0
    df = pd.concat(frames, ignore_index=True)
    df = df[~df["aspect"].astype(str).str.contains("_alt")].copy()
    df["subsystem"] = df["aspect"].map(aspect_label)
    df.to_csv(outdir / "cross_gpu_selector.csv", index=False)

    # Plot which queue each GPU/aspect selected.
    df["gpu_label"] = df["gpu"].astype(str).str.replace("NVIDIA ", "", regex=False).str.replace("AMD ", "", regex=False)
    aspects = list(dict.fromkeys(df["aspect"].tolist()))
    gpus = list(dict.fromkeys(df["gpu_label"].tolist()))
    queue_names = sorted(df["queue"].dropna().unique().tolist())
    q_to_id = {q: i + 1 for i, q in enumerate(queue_names)}
    mat = np.zeros((len(aspects), len(gpus)))
    labels = [["" for _ in gpus] for _ in aspects]
    for i, a in enumerate(aspects):
        for j, g in enumerate(gpus):
            sub = df[(df["aspect"] == a) & (df["gpu_label"] == g)]
            if not sub.empty:
                q = str(sub.iloc[0]["queue"])
                mat[i, j] = q_to_id.get(q, 0)
                labels[i][j] = f"{q}/{sub.iloc[0]['workload']}"
    fig, ax = plt.subplots(figsize=(max(6, 1.8 * len(gpus)), max(5, 0.6 * len(aspects))))
    im = ax.imshow(mat, aspect="auto")
    ax.set_xticks(np.arange(len(gpus)))
    ax.set_xticklabels(gpus, rotation=20, ha="right")
    ax.set_yticks(np.arange(len(aspects)))
    ax.set_yticklabels([aspect_label(a) for a in aspects])
    ax.set_title("Selected Stressor Configuration by GPU")
    ax.set_xlabel("GPU")
    ax.set_ylabel("Target subsystem")
    for i in range(len(aspects)):
        for j in range(len(gpus)):
            ax.text(j, i, labels[i][j], ha="center", va="center", fontsize=7)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_ticks(list(q_to_id.values()))
    cbar.set_ticklabels(queue_names)
    save(fig, outdir, "cross_gpu_selector_heatmap")
    print(f"Wrote {outdir / 'cross_gpu_selector.csv'} and plots in {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
