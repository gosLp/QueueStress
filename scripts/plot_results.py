#!/usr/bin/env python3
"""Professional plotting for GPUQueueStress results.

Input can be either a raw GPUQueueStress CSV or an analysis directory containing
summary_by_config.csv and selector_recommendations.csv. Plots are saved as PNG
and PDF. No seaborn dependency is used.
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
except Exception as exc:  # pragma: no cover - cluster convenience message
    print(
        "plot_results.py requires pandas, numpy, and matplotlib. "
        "Use the project wrapper `scripts/replot_results.sh <csv-or-analysis-dir>` "
        "or run with the stress environment, e.g. "
        "`stress/bin/python scripts/plot_results.py <csv-or-analysis-dir>`.\n"
        f"Import error: {exc}",
        file=sys.stderr,
    )
    raise SystemExit(2)

VALID_QUEUES = {"bwd", "bq", "glfq", "gwfq", "sfq"}


def infer_analysis_dir(csv_path: Path) -> Path:
    if csv_path.parent.name == "csv":
        return csv_path.parent.parent / "analysis" / csv_path.stem
    return Path("results") / "analysis" / csv_path.stem


def infer_plots_dir(input_path: Path, analysis_dir: Path | None = None) -> Path:
    if input_path.is_dir():
        if input_path.parent.name == "analysis":
            return input_path.parent.parent / "plots" / input_path.name
        return input_path / "plots"
    if input_path.parent.name == "csv":
        return input_path.parent.parent / "plots" / input_path.stem
    if analysis_dir and analysis_dir.parent.name == "analysis":
        return analysis_dir.parent.parent / "plots" / analysis_dir.name
    return Path("results") / "plots" / input_path.stem


def ensure_analysis(csv_path: Path, analysis_dir: Path) -> tuple[Path, Path]:
    summary = analysis_dir / "summary_by_config.csv"
    selector = analysis_dir / "selector_recommendations.csv"
    if not summary.exists() or not selector.exists():
        script = Path(__file__).with_name("analyze_results.py")
        subprocess.run([sys.executable, str(script), str(csv_path), "--outdir", str(analysis_dir)], check=True)
    return summary, selector


def existing_analysis(analysis_dir: Path) -> tuple[Path, Path]:
    summary = analysis_dir / "summary_by_config.csv"
    selector = analysis_dir / "selector_recommendations.csv"
    if not summary.exists() or not selector.exists():
        raise SystemExit(
            f"Analysis directory must contain summary_by_config.csv and selector_recommendations.csv: {analysis_dir}"
        )
    return summary, selector


def save(fig, outdir: Path, name: str) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(outdir / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(outdir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def valid_summary(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df[df["queue"].isin(VALID_QUEUES)]
    numeric = [c for c in df.columns if c not in {"backend", "gpu", "queue", "workload", "shard_mode"}]
    for c in numeric:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def plot_memory_vs_stream(df: pd.DataFrame, outdir: Path) -> None:
    mem = df[(df["workload"] == "memory") & (df["payload_words"] > 0)].copy()
    mem = mem[mem["success_rate_median"] >= 0.5]
    if mem.empty:
        return
    mem = mem.sort_values("estimated_payload_gib_s_median", ascending=False).head(12)
    labels = [f"{q}\npayload={int(p)}" for q, p in zip(mem["queue"], mem["payload_words"])]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(len(mem))
    ax.bar(x, mem["estimated_payload_gib_s_median"])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0)
    ax.set_ylabel("Queue-mediated payload bandwidth (GiB/s)")
    ax.set_title("Queue-mediated memory traffic candidates")
    ax2 = ax.twinx()
    ax2.plot(x, mem["stream_norm"] * 100.0, marker="o", linewidth=1.5)
    ax2.set_ylabel("Percent of STREAM-style baseline")
    ax.grid(axis="y", linestyle=":", linewidth=0.6)
    save(fig, outdir, "memory_vs_stream")


def plot_signature_heatmap(df: pd.DataFrame, outdir: Path) -> None:
    base = df[df["workload"].isin(["mixed", "memory", "boundary", "compute", "bank"])]
    if base.empty:
        return
    # Keep the best representative row per queue/workload by successful Mops/s.
    idx = base.groupby(["queue", "workload"])["successful_mops_s_median"].idxmax()
    h = base.loc[idx].copy().sort_values(["queue", "workload"])
    metrics = [
        ("stream_norm", "Memory\n(norm)"),
        ("atomic_attempt_mops_s", "CAS marker\nMops/s"),
        ("spin_miters_s", "Spin\nMiters/s"),
        ("boundary_rate_median", "Boundary\nrate"),
        ("successful_mops_s_median", "Queue\nMops/s"),
        ("shared_mops_s_median", "Shared\nMops/s"),
        ("block_success_cv_median", "Fairness\nCV"),
    ]
    mat = []
    for col, _ in metrics:
        vals = h[col].fillna(0.0).to_numpy(dtype=float)
        vmax = np.nanmax(vals) if len(vals) else 0.0
        mat.append(vals / vmax if vmax > 0 else vals)
    data = np.vstack(mat).T
    fig, ax = plt.subplots(figsize=(9.5, max(4.5, 0.32 * len(h))))
    im = ax.imshow(data, aspect="auto")
    ax.set_yticks(np.arange(len(h)))
    ax.set_yticklabels([f"{q}/{w}" for q, w in zip(h["queue"], h["workload"])])
    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels([m[1] for m in metrics])
    ax.set_title("Normalized software stress signature heatmap")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("0–1 normalized within metric")
    save(fig, outdir, "stress_signature_heatmap")


def plot_selector(selector: pd.DataFrame, outdir: Path) -> None:
    if selector.empty:
        return
    s = selector[~selector["aspect"].astype(str).str.contains("_alt")].copy()
    if s.empty:
        return
    s["score"] = pd.to_numeric(s["score"], errors="coerce")
    s = s.sort_values("score", ascending=True)
    labels = [f"{a}\n{q}/{w}" for a, q, w in zip(s["aspect"], s["queue"], s["workload"])]
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    ax.barh(np.arange(len(s)), s["score"])
    ax.set_yticks(np.arange(len(s)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Selector score (software-side)")
    ax.set_title("Candidate queue/workload stressors selected from the sweep")
    ax.grid(axis="x", linestyle=":", linewidth=0.6)
    save(fig, outdir, "selector_candidates")


def plot_boundary_atomic_scatter(df: pd.DataFrame, outdir: Path) -> None:
    s = df[df["queue"].isin(VALID_QUEUES)].copy()
    if s.empty:
        return
    s = s[(s["attempted_mops_s_median"] > 0) & (s["queue"] != "stream")]
    if s.empty:
        return
    # Keep representative rows to avoid unreadable plots.
    s = s.sort_values("attempted_mops_s_median", ascending=False).head(40)
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    sizes = 20.0 + 100.0 * (s["attempted_mops_s_median"] / s["attempted_mops_s_median"].max())
    ax.scatter(s["boundary_rate_median"] * 100.0, s["cas_per_attempt_median"], s=sizes, alpha=0.75)
    for _, r in s.head(18).iterrows():
        ax.annotate(f"{r['queue']}/{r['workload']}",
                    (r["boundary_rate_median"] * 100.0, r["cas_per_attempt_median"]),
                    fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("Full/empty boundary returns (% of attempts)")
    ax.set_ylabel("CAS marker attempts per attempted queue op")
    ax.set_title("Boundary pressure vs. CAS/metadata marker pressure")
    ax.grid(linestyle=":", linewidth=0.6)
    save(fig, outdir, "boundary_vs_cas")


def plot_occupancy(df: pd.DataFrame, outdir: Path) -> None:
    occ = df[(df["workload"] == "pingpong") & (df["extra_shmem_bytes"] >= 0) & (df["queue"].isin(["bwd", "glfq", "gwfq"]))].copy()
    # Focus on occupancy sweep rows: multiple thread counts and/or extra shmem.
    if occ.empty or occ["threads_per_block"].nunique() < 2:
        return
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for (q, shmem), g in occ.groupby(["queue", "extra_shmem_bytes"]):
        g = g.sort_values("threads_per_block")
        if len(g) < 2:
            continue
        ax.plot(g["threads_per_block"], g["successful_mops_s_median"], marker="o", linewidth=1.2, label=f"{q}, shmem={int(shmem)//1024}KiB")
    ax.set_xlabel("Threads per block")
    ax.set_ylabel("Successful queue Mops/s")
    ax.set_title("Occupancy / scheduling sensitivity sweep")
    ax.grid(linestyle=":", linewidth=0.6)
    ax.legend(fontsize=7, ncols=2)
    save(fig, outdir, "occupancy_sensitivity")


def plot_sharding(df: pd.DataFrame, outdir: Path) -> None:
    sh = df[(df["workload"] == "mixed") & (df["shards"] > 0) & (df["queue"].isin(["bwd", "bq", "glfq", "gwfq"]))].copy()
    if sh.empty or sh["shards"].nunique() < 2:
        return
    # The block mode is easiest to interpret as per-block queue locality.
    if (sh["shard_mode"] == "block").any():
        sh = sh[sh["shard_mode"] == "block"]
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    for q, g in sh.groupby("queue"):
        g = g.sort_values("shards")
        ax.plot(g["shards"], g["successful_mops_s_median"], marker="o", linewidth=1.4, label=q)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Number of queue shards")
    ax.set_ylabel("Successful queue Mops/s")
    ax.set_title("Global contention vs. queue sharding")
    ax.grid(linestyle=":", linewidth=0.6)
    ax.legend()
    save(fig, outdir, "sharding_scaling")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="raw GPUQueueStress CSV or an analysis directory")
    ap.add_argument("--outdir", default=None, help="plot output directory; inferred from results/<gpu> layout by default")
    ap.add_argument("--analysis-dir", default=None, help="existing or generated analysis directory")
    args = ap.parse_args()

    input_path = Path(args.input)
    if input_path.is_dir():
        analysis_dir = input_path
        summary_path, selector_path = existing_analysis(analysis_dir)
        outdir = Path(args.outdir) if args.outdir else infer_plots_dir(input_path, analysis_dir)
    else:
        csv_path = input_path
        analysis_dir = Path(args.analysis_dir) if args.analysis_dir else infer_analysis_dir(csv_path)
        outdir = Path(args.outdir) if args.outdir else infer_plots_dir(csv_path, analysis_dir)
        summary_path, selector_path = ensure_analysis(csv_path, analysis_dir)

    df = valid_summary(pd.read_csv(summary_path))
    selector = pd.read_csv(selector_path) if selector_path.exists() else pd.DataFrame()

    plot_memory_vs_stream(df, outdir)
    plot_signature_heatmap(df, outdir)
    plot_selector(selector, outdir)
    plot_boundary_atomic_scatter(df, outdir)
    plot_occupancy(df, outdir)
    plot_sharding(df, outdir)

    print(f"Plots written to {outdir}")
    print(f"Analysis used:    {summary_path.parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
