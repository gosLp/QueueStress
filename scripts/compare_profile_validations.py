#!/usr/bin/env python3
"""Make compact cross-GPU plots from profile validation joins.

Input files are produced by:

  scripts/validate_profiles.py results/<gpu>/ncu ...
  scripts/validate_profiles.py results/<gpu>/rocprofv3 ...

The output is intended as a paper figure: one 2x2 panel relating software
selector signals to hardware counters across GPUs.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def configure_matplotlib_cache() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        user = os.environ.get("USER", "user")
        os.environ["MPLCONFIGDIR"] = str(Path(os.environ.get("TMPDIR", "/tmp")) / f"gqs_matplotlib_{user}")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)


configure_matplotlib_cache()

try:
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
except Exception as exc:
    print(
        "compare_profile_validations.py requires pandas, numpy, and matplotlib. "
        "Use `scripts/compare_profile_validations.sh ...` or run with "
        "`stress/bin/python scripts/compare_profile_validations.py ...`.\n"
        f"Import error: {exc}",
        file=sys.stderr,
    )
    raise SystemExit(2)


PANEL_SPECS = [
    {
        "aspect": "queue_mediated_memory",
        "x": "software_payload_gib_s",
        "y": "hardware_memory_signal_gpu_norm",
        "xlabel": "Payload GiB/s",
        "ylabel": "Counter signal (norm.)",
        "title": "Memory Traffic",
        "raw_y": "hardware_memory_signal",
        "source": "hardware_memory_signal_source",
    },
    {
        "aspect": "cas_metadata_pressure",
        "x": "software_cas_marker_mops_s",
        "y": "hardware_atomic_signal_gpu_norm",
        "xlabel": "Atomic marker Mops/s",
        "ylabel": "Counter signal (norm.)",
        "title": "Atomic Metadata",
        "raw_y": "hardware_atomic_signal",
        "source": "hardware_atomic_signal_source",
    },
    {
        "aspect": "queue_fed_sm_compute",
        "x": "software_successful_mops_s",
        "y": "hardware_compute_signal_gpu_norm",
        "xlabel": "Work Mops/s",
        "ylabel": "Counter signal (norm.)",
        "title": "Compute Pipeline",
        "raw_y": "hardware_compute_signal",
        "source": "hardware_compute_signal_source",
    },
    {
        "aspect": "shared_lds_bank_probe",
        "x": "software_shared_mops_s",
        "y": "hardware_bank_signal_gpu_norm",
        "xlabel": "LDS probe Mops/s",
        "ylabel": "Counter signal (norm.)",
        "title": "Shared/LDS Banks",
        "raw_y": "hardware_bank_signal",
        "source": "hardware_bank_signal_source",
    },
]


def first_existing(row: pd.Series, columns: list[str], default: float = 0.0) -> float:
    for col in columns:
        if col in row and pd.notna(row[col]):
            try:
                return float(row[col])
            except (TypeError, ValueError):
                continue
    return default


def first_existing_source(row: pd.Series, columns: list[str]) -> str:
    for col in columns:
        if col in row and pd.notna(row[col]):
            try:
                float(row[col])
            except (TypeError, ValueError):
                continue
            return col
    return ""


def fill_source(df: pd.DataFrame, source_col: str, candidates: list[str]) -> pd.Series:
    existing = df[source_col] if source_col in df.columns else pd.Series([""] * len(df), index=df.index)
    filled = []
    for idx, row in df.iterrows():
        current = existing.loc[idx]
        if pd.notna(current) and str(current).strip():
            filled.append(str(current))
        else:
            filled.append(first_existing_source(row, candidates))
    return pd.Series(filled, index=df.index)


def clean_gpu_label(value: object, fallback: str) -> str:
    text = str(value) if value is not None and str(value) != "nan" else fallback
    for prefix in ["NVIDIA ", "AMD "]:
        text = text.replace(prefix, "")
    return text.strip() or fallback


def infer_source_label(path: Path, df: pd.DataFrame) -> str:
    if "gpu" in df.columns and df["gpu"].notna().any():
        return clean_gpu_label(df["gpu"].dropna().iloc[0], path.parent.parent.name)
    return path.parent.parent.name if path.parent.name == "profile_validation" else path.stem


def load_inputs(paths: list[str], labels: list[str]) -> pd.DataFrame:
    frames = []
    for idx, item in enumerate(paths):
        path = Path(item)
        df = pd.read_csv(path).copy()
        label = labels[idx] if idx < len(labels) else infer_source_label(path, df)
        df = df.assign(profile_validation_csv=str(path), gpu_label=label)
        frames.append(df)
    if not frames:
        raise SystemExit("No profile validation CSVs provided.")
    df = pd.concat(frames, ignore_index=True)
    string_cols = {
        "backend", "gpu", "queue", "workload", "shard_mode", "aspect", "subsystem",
        "interpretation", "software_csv", "raw_csv", "kernel_name",
        "profile_validation_csv", "gpu_label", "profiler", "rocprofv3_dir",
        "hardware_memory_signal_source", "hardware_atomic_signal_source",
        "hardware_compute_signal_source", "hardware_bank_signal_source",
    }
    for col in df.columns:
        if col not in string_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return add_software_metrics(df)


def add_software_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["software_payload_gib_s"] = df.apply(
        lambda r: first_existing(r, ["sweep_estimated_payload_gib_s_median", "profile_estimated_payload_gib_s"]),
        axis=1,
    )
    attempted = df.apply(
        lambda r: first_existing(r, ["sweep_attempted_mops_s_median", "profile_attempted_mops_s"]),
        axis=1,
    )
    cas = df.apply(
        lambda r: first_existing(r, ["sweep_cas_per_attempt_median", "profile_cas_per_attempt"]),
        axis=1,
    )
    df["software_cas_marker_mops_s"] = attempted * cas
    df["software_successful_mops_s"] = df.apply(
        lambda r: first_existing(r, ["sweep_successful_mops_s_median", "profile_successful_mops_s"]),
        axis=1,
    )
    if "sweep_shared_mops_s_median" in df.columns:
        shared = df["sweep_shared_mops_s_median"]
    elif "profile_shared_mops_s" in df.columns:
        shared = df["profile_shared_mops_s"]
    else:
        shared = attempted * df.apply(
            lambda r: first_existing(r, ["sweep_shared_ops_per_attempt_median", "profile_shared_ops_per_attempt"]),
            axis=1,
        )
    df["software_shared_mops_s"] = pd.to_numeric(shared, errors="coerce").fillna(0.0)
    df["hardware_memory_signal"] = df.apply(
        lambda r: first_existing(r, [
            "hardware_memory_signal",
            "dram_gbyte_s",
            "amd_hbm_gbyte_s",
            "amd_hbm_bytes_per_attempt",
            "amd_tcp_tcc_read_write_per_attempt",
            "amd_tcc_read_write_per_attempt",
            "amd_vmem_inst_per_attempt",
            "amd_active_vmem_per_attempt",
        ], np.nan),
        axis=1,
    )
    df["hardware_memory_signal_source"] = fill_source(df, "hardware_memory_signal_source", [
        "dram_gbyte_s",
        "amd_hbm_gbyte_s",
        "amd_hbm_bytes_per_attempt",
        "amd_tcp_tcc_read_write_per_attempt",
        "amd_tcc_read_write_per_attempt",
        "amd_vmem_inst_per_attempt",
        "amd_active_vmem_per_attempt",
    ])
    df["hardware_atomic_signal"] = df.apply(
        lambda r: first_existing(r, [
            "hardware_atomic_signal",
            "l2_atom_cas_requests_per_attempt",
            "global_atom_cas_inst_per_attempt",
            "amd_tcp_tcc_atomic_per_attempt",
            "amd_tcc_atomic_per_attempt",
            "amd_tcc_ea_atomic_per_attempt",
            "amd_ta_atomic_wavefront_per_attempt",
            "amd_td_atomic_wavefront_per_attempt",
            "amd_flat_inst_per_attempt",
        ], np.nan),
        axis=1,
    )
    df["hardware_atomic_signal_source"] = fill_source(df, "hardware_atomic_signal_source", [
        "l2_atom_cas_requests_per_attempt",
        "global_atom_cas_inst_per_attempt",
        "amd_tcp_tcc_atomic_per_attempt",
        "amd_tcc_atomic_per_attempt",
        "amd_tcc_ea_atomic_per_attempt",
        "amd_ta_atomic_wavefront_per_attempt",
        "amd_td_atomic_wavefront_per_attempt",
        "amd_flat_inst_per_attempt",
    ])
    df["hardware_compute_signal"] = df.apply(
        lambda r: first_existing(r, [
            "hardware_compute_signal",
            "issue_active_pct",
            "sm_throughput_pct",
            "VALUUtilization",
            "VALUBusy",
            "amd_valu_inst_per_attempt",
            "amd_busy_cu_cycles_per_wave_cycle",
            "amd_cu_active_pct",
        ], np.nan),
        axis=1,
    )
    df["hardware_compute_signal_source"] = fill_source(df, "hardware_compute_signal_source", [
        "issue_active_pct",
        "sm_throughput_pct",
        "VALUUtilization",
        "VALUBusy",
        "amd_valu_inst_per_attempt",
        "amd_busy_cu_cycles_per_wave_cycle",
        "amd_cu_active_pct",
    ])
    df["hardware_bank_signal"] = df.apply(
        lambda r: first_existing(r, [
            "hardware_bank_signal",
            "shared_bank_conflicts_per_attempt",
            "LDSBankConflict",
            "LdsBankConflict",
            "amd_lds_bank_conflicts_per_attempt",
            "amd_lds_idx_active_per_attempt",
        ], np.nan),
        axis=1,
    )
    df["hardware_bank_signal_source"] = fill_source(df, "hardware_bank_signal_source", [
        "shared_bank_conflicts_per_attempt",
        "LDSBankConflict",
        "LdsBankConflict",
        "amd_lds_bank_conflicts_per_attempt",
        "amd_lds_idx_active_per_attempt",
    ])
    for col in ["hardware_memory_signal", "hardware_atomic_signal", "hardware_compute_signal", "hardware_bank_signal"]:
        norm_col = f"{col}_gpu_norm"
        df[norm_col] = np.nan
        for gpu, idx in df.groupby("gpu_label").groups.items():
            values = pd.to_numeric(df.loc[idx, col], errors="coerce")
            finite = values[np.isfinite(values)]
            vmax = finite.max() if not finite.empty else np.nan
            if pd.notna(vmax) and vmax > 0:
                df.loc[idx, norm_col] = values / vmax
    return df


def save(fig, outdir: Path, name: str) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(outdir / f"{name}.png", dpi=240, bbox_inches="tight")
    fig.savefig(outdir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


QUEUE_MARKERS = {
    "bwd": "o",
    "bq": "s",
    "glfq": "^",
    "gwfq": "D",
    "sfq": "P",
}


def marker_for_queue(queue: str) -> str:
    return QUEUE_MARKERS.get(queue, "o")


def plot_alignment(df: pd.DataFrame, outdir: Path) -> None:
    gpus = list(dict.fromkeys(df["gpu_label"].astype(str)))
    colors = dict(zip(gpus, plt.cm.tab10(np.linspace(0, 1, max(1, len(gpus))))))
    queues = [
        q for q in QUEUE_MARKERS
        if q in set(df["queue"].dropna().astype(str))
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.8))
    for ax, spec in zip(axes.ravel(), PANEL_SPECS):
        sub = df[df["aspect"].astype(str) == spec["aspect"]].copy()
        if sub.empty:
            ax.set_axis_off()
            ax.set_title(f"{spec['title']} (missing)")
            continue
        for _, row in sub.iterrows():
            x = row.get(spec["x"], np.nan)
            y = row.get(spec["y"], np.nan)
            if pd.isna(x) or pd.isna(y):
                continue
            gpu = str(row["gpu_label"])
            queue = str(row.get("queue", ""))
            ax.scatter(
                x,
                y,
                s=70,
                color=colors[gpu],
                marker=marker_for_queue(queue),
                edgecolor="#222",
                linewidth=0.6,
                label=gpu,
            )
        ax.set_title(spec["title"])
        ax.set_xlabel(spec["xlabel"])
        ax.set_ylabel(spec["ylabel"])
        ax.grid(linestyle=":", linewidth=0.7, alpha=0.7)
        ax.margins(x=0.14, y=0.16)

    # Color encodes GPU; marker shape encodes the queue selected for that aspect.
    gpu_handles = []
    gpu_labels = []
    for gpu in gpus:
        gpu_handles.append(plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=colors[gpu], markeredgecolor="#222", markersize=8))
        gpu_labels.append(gpu)
    queue_handles = [
        plt.Line2D([0], [0], marker=QUEUE_MARKERS[q], color="w", markerfacecolor="#9E9E9E", markeredgecolor="#222", markersize=8)
        for q in queues
    ]
    fig.legend(
        gpu_handles,
        gpu_labels,
        loc="upper center",
        ncol=min(4, max(1, len(gpus))),
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
        title="GPU",
    )
    if queue_handles:
        fig.legend(
            queue_handles,
            queues,
            loc="lower center",
            ncol=min(5, len(queues)),
            frameon=False,
            bbox_to_anchor=(0.5, -0.02),
            title="Queue",
        )
    fig.suptitle("Software Stressors vs. Hardware Counters", y=1.08)
    save(fig, outdir, "cross_gpu_profile_validation_alignment")


def plot_compact_table(df: pd.DataFrame, outdir: Path) -> None:
    rows = []
    for spec in PANEL_SPECS:
        sub = df[df["aspect"].astype(str) == spec["aspect"]]
        for _, row in sub.iterrows():
            rows.append({
                "GPU": row["gpu_label"],
                "Aspect": spec["title"],
                "Selected": f"{row.get('queue', '')}/{row.get('workload', '')}",
                "Software": row.get(spec["x"], np.nan),
                "HardwareNorm": row.get(spec["y"], np.nan),
                "HardwareRaw": row.get(spec["raw_y"], np.nan),
                "HardwareSource": row.get(spec["source"], ""),
            })
    if not rows:
        return
    table = pd.DataFrame(rows)
    table.to_csv(outdir / "cross_gpu_profile_validation_compact.csv", index=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("profile_validation_csv", nargs="+", help="profile_validation_joined.csv files")
    ap.add_argument("--label", action="append", default=[], help="GPU label for each input, may repeat")
    ap.add_argument("--outdir", default="results/cross_gpu/profile_validation")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    df = load_inputs(args.profile_validation_csv, args.label)
    df.to_csv(outdir / "cross_gpu_profile_validation_joined.csv", index=False)
    plot_alignment(df, outdir)
    plot_compact_table(df, outdir)
    print(f"Wrote cross-GPU profile validation plots to {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
