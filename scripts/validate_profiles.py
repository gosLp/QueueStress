#!/usr/bin/env python3
"""Join QueueStress profiler CSVs with hardware counter outputs.

The profiler scripts produce one QueueStress software CSV and one hardware
profile per selected row. NVIDIA runs use Nsight Compute raw CSVs. AMD runs use
rocprofv3 counter_collection.csv files. This script pairs those outputs,
extracts a small set of validation counters, and writes matplotlib PNG/PDF
plots.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import re
import statistics
from pathlib import Path
from typing import Any


CONFIG_KEYS = [
    "backend",
    "gpu",
    "queue",
    "workload",
    "blocks",
    "threads_per_block",
    "capacity",
    "shards",
    "shard_mode",
    "ops_per_thread",
    "batch_size",
    "producer_pct",
    "payload_words",
    "compute_iters",
    "bank_stride",
    "bank_words",
    "extra_shmem_bytes",
]

STRING_CONFIG_KEYS = {"backend", "gpu", "queue", "workload", "shard_mode"}

SOFTWARE_METRICS = [
    "kernel_ms",
    "attempted_ops",
    "successful_ops",
    "successful_mops_s",
    "attempted_mops_s",
    "estimated_payload_gib_s",
    "success_rate",
    "boundary_rate",
    "cas_per_attempt",
    "shared_ops_per_attempt",
    "block_success_cv",
]

HARDWARE_METRICS = {
    "ncu_kernel_ms": "gpu__time_duration.sum",
    "dram_gbyte_s": "dram__bytes.sum.per_second",
    "dram_read_mib": "dram__bytes_read.sum",
    "dram_write_mib": "dram__bytes_write.sum",
    "dram_pct": "gpu__dram_throughput.sum.pct_of_peak_sustained_elapsed",
    "compute_memory_pct": "gpu__compute_memory_throughput.sum.pct_of_peak_sustained_elapsed",
    "sm_throughput_pct": "sm__throughput.sum.pct_of_peak_sustained_elapsed",
    "issue_active_pct": "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "warps_active_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "eligible_warps_per_cycle": "smsp__warps_eligible.avg.per_cycle_active",
    "l2_read_sectors": "lts__t_sectors_srcunit_tex_op_read.sum",
    "l2_write_sectors": "lts__t_sectors_srcunit_tex_op_write.sum",
    "l2_atom_sectors": "lts__t_sectors_srcunit_tex_op_atom.sum",
    "l2_atom_cas_sectors": "lts__t_sectors_srcunit_tex_op_atom_dot_cas.sum",
    "l2_atom_alu_sectors": "lts__t_sectors_srcunit_tex_op_atom_dot_alu.sum",
    "l2_atom_cas_requests": "lts__t_requests_srcunit_tex_op_atom_dot_cas.sum",
    "l2_atom_alu_requests": "lts__t_requests_srcunit_tex_op_atom_dot_alu.sum",
    "global_atom_cas_inst": "smsp__inst_executed_op_generic_atom_dot_cas.sum",
    "global_atom_alu_inst": "smsp__inst_executed_op_generic_atom_dot_alu.sum",
    "global_ld_inst": "smsp__sass_inst_executed_op_global_ld.sum",
    "global_st_inst": "smsp__sass_inst_executed_op_global_st.sum",
    "shared_ld_inst": "smsp__sass_inst_executed_op_shared_ld.sum",
    "shared_st_inst": "smsp__sass_inst_executed_op_shared_st.sum",
    "shared_inst": "smsp__sass_inst_executed_op_shared.sum",
    "shared_bank_conflicts": "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
    "shared_excessive_wavefronts": "derived__memory_l1_wavefronts_shared_excessive",
}

DERIVED_METRICS = [
    "global_atom_cas_inst_per_attempt",
    "global_atom_alu_inst_per_attempt",
    "l2_atom_cas_requests_per_attempt",
    "l2_atom_alu_requests_per_attempt",
    "l2_read_write_sectors_per_attempt",
    "global_ldst_inst_per_attempt",
    "shared_bank_conflicts_per_attempt",
    "shared_bank_conflicts_per_shared_op",
    "amd_cu_active_pct",
    "amd_busy_cu_cycles_per_wave_cycle",
    "amd_vmem_inst_per_attempt",
    "amd_active_vmem_per_attempt",
    "amd_flat_inst_per_attempt",
    "amd_valu_inst_per_attempt",
    "amd_lds_inst_per_attempt",
    "amd_hbm_read_mib",
    "amd_hbm_write_mib",
    "amd_hbm_total_mib",
    "amd_hbm_gbyte_s",
    "amd_hbm_bytes_per_attempt",
    "amd_tcc_read_write_per_attempt",
    "amd_tcc_hit_rate",
    "amd_tcp_tcc_read_write_per_attempt",
    "amd_tcc_atomic_per_attempt",
    "amd_tcc_ea_atomic_per_attempt",
    "amd_tcp_tcc_atomic_per_attempt",
    "amd_ta_atomic_wavefront_per_attempt",
    "amd_ta_buffer_wavefront_per_attempt",
    "amd_lds_bank_conflicts_per_attempt",
    "amd_lds_bank_conflicts_per_shared_op",
    "amd_lds_idx_active_per_attempt",
    "amd_td_load_wavefront_per_attempt",
    "amd_td_store_wavefront_per_attempt",
    "amd_td_atomic_wavefront_per_attempt",
    "hardware_memory_signal",
    "hardware_atomic_signal",
    "hardware_compute_signal",
    "hardware_bank_signal",
]

PLOT_METRICS = [
    ("hardware_memory_signal", "Memory signal"),
    ("compute_memory_pct", "Memory % peak"),
    ("hardware_atomic_signal", "Atomic signal"),
    ("l2_atom_cas_requests_per_attempt", "L2 CAS req / attempt"),
    ("sm_throughput_pct", "SM/CU % peak"),
    ("hardware_compute_signal", "Compute/CU signal"),
    ("hardware_bank_signal", "LDS/shared bank signal"),
    ("shared_bank_conflicts_per_shared_op", "Bank conflicts / shared op"),
]

ASPECT_CHECKS = {
    "queue_mediated_memory": ("hardware_memory_signal", "hardware memory signal"),
    "cas_metadata_pressure": ("hardware_atomic_signal", "hardware atomic metadata signal"),
    "boundary_full_empty_pressure": ("profile_boundary_rate", "software full/empty boundary return rate"),
    "queue_fed_sm_compute": ("hardware_compute_signal", "hardware compute/CU activity signal"),
    "shared_lds_bank_probe": ("hardware_bank_signal", "hardware LDS/shared-bank signal"),
    "fairness_sensitivity": ("profile_block_success_cv", "software per-block success coefficient of variation"),
}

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


def clean_number(value: Any) -> float:
    text = "" if value is None else str(value).strip()
    text = text.replace(",", "")
    if not text or text.lower() in {"nan", "no data", "n/a"}:
        return math.nan
    try:
        return float(text)
    except ValueError:
        return math.nan


def fmt(value: Any, digits: int = 4) -> str:
    x = clean_number(value)
    if math.isnan(x):
        return "NA"
    if abs(x) >= 1000 or (0 < abs(x) < 0.001):
        return f"{x:.{digits}e}"
    return f"{x:.{digits}f}".rstrip("0").rstrip(".")


def unit_value(raw: dict[str, str], units: dict[str, str], metric: str) -> tuple[float, str]:
    return clean_number(raw.get(metric, "")), units.get(metric, "")


def convert_duration_to_ms(value: float, unit: str) -> float:
    if math.isnan(value):
        return math.nan
    u = unit.lower()
    if u in {"ms", "millisecond", "milliseconds"}:
        return value
    if u in {"s", "sec", "second", "seconds"}:
        return value * 1000.0
    if u in {"us", "microsecond", "microseconds"}:
        return value / 1000.0
    if u in {"ns", "nanosecond", "nanoseconds"}:
        return value / 1_000_000.0
    return value


def convert_rate_to_gbyte_s(value: float, unit: str) -> float:
    if math.isnan(value):
        return math.nan
    u = unit.lower()
    if "tbyte/s" in u:
        return value * 1000.0
    if "gbyte/s" in u:
        return value
    if "mbyte/s" in u:
        return value / 1000.0
    if "kbyte/s" in u:
        return value / 1_000_000.0
    if "byte/s" in u:
        return value / 1_000_000_000.0
    return value


def convert_size_to_mib(value: float, unit: str) -> float:
    if math.isnan(value):
        return math.nan
    u = unit.lower()
    if "gbyte" in u:
        bytes_value = value * 1_000_000_000.0
    elif "mbyte" in u:
        bytes_value = value * 1_000_000.0
    elif "kbyte" in u:
        bytes_value = value * 1_000.0
    elif "byte" in u:
        bytes_value = value
    else:
        return value
    return bytes_value / (1024.0 * 1024.0)


def config_value(row: dict[str, Any], key: str) -> str:
    value = row.get(key, "")
    if key in STRING_CONFIG_KEYS:
        return str(value).strip()
    x = clean_number(value)
    return "0" if math.isnan(x) else str(int(x))


def config_signature(row: dict[str, Any]) -> tuple[str, ...]:
    return tuple(config_value(row, key) for key in CONFIG_KEYS)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def read_software(path: Path) -> dict[str, Any]:
    rows = read_csv_rows(path)
    if not rows:
        raise ValueError(f"No software rows in {path}")
    row = rows[0]
    out: dict[str, Any] = {"profile_id": path.name.removesuffix("_software.csv")}
    out["software_csv"] = str(path)
    for key in CONFIG_KEYS:
        out[key] = row.get(key, "")
    for key in SOFTWARE_METRICS:
        out[f"profile_{key}"] = clean_number(row.get(key, ""))
    return out


def read_ncu_raw(path: Path) -> dict[str, Any]:
    with path.open(newline="") as fh:
        rows = list(csv.reader(fh))
    if len(rows) < 3:
        raise ValueError(f"Expected header, units, and data rows in {path}")
    raw = dict(zip(rows[0], rows[2]))
    units = dict(zip(rows[0], rows[1]))
    out: dict[str, Any] = {"raw_csv": str(path)}
    out["kernel_name"] = raw.get("Kernel Name", "")
    for label, metric in HARDWARE_METRICS.items():
        value, unit = unit_value(raw, units, metric)
        if label == "ncu_kernel_ms":
            value = convert_duration_to_ms(value, unit)
        elif label == "dram_gbyte_s":
            value = convert_rate_to_gbyte_s(value, unit)
        elif label in {"dram_read_mib", "dram_write_mib"}:
            value = convert_size_to_mib(value, unit)
        out[label] = value
        out[f"{label}_metric"] = metric
        out[f"{label}_unit"] = unit
    return out


def read_rocprofv3_raw(run_dir: Path, profile_id: str) -> dict[str, Any]:
    counter_files = sorted(run_dir.glob("**/*_counter_collection.csv"))
    if not counter_files:
        raise ValueError(f"No rocprofv3 counter_collection.csv files found in {run_dir}")

    all_rows: list[dict[str, str]] = []
    for path in counter_files:
        for row in read_csv_rows(path):
            row["_counter_file"] = str(path)
            all_rows.append(row)
    if not all_rows:
        raise ValueError(f"No rocprofv3 counter rows found in {run_dir}")

    kernel_rows = [
        row for row in all_rows
        if "queue_stress_kernel" in str(row.get("Kernel_Name", ""))
    ]
    if not kernel_rows:
        kernel_rows = all_rows

    counters: dict[str, float] = {}
    durations: list[float] = []
    kernel_name = ""
    meta: dict[str, Any] = {}
    for row in kernel_rows:
        name = str(row.get("Counter_Name", "")).strip()
        if not name:
            continue
        value = clean_number(row.get("Counter_Value", ""))
        if math.isnan(value):
            continue
        counters[name] = counters.get(name, 0.0) + value
        if not kernel_name:
            kernel_name = row.get("Kernel_Name", "")
        for key in ["Workgroup_Size", "LDS_Block_Size", "Scratch_Size", "VGPR_Count", "Accum_VGPR_Count", "SGPR_Count"]:
            if key in row and f"rocprofv3_{key.lower()}" not in meta:
                meta[f"rocprofv3_{key.lower()}"] = clean_number(row.get(key, ""))
        start = clean_number(row.get("Start_Timestamp", ""))
        end = clean_number(row.get("End_Timestamp", ""))
        if not math.isnan(start) and not math.isnan(end) and end >= start:
            durations.append(end - start)

    out: dict[str, Any] = {
        "profiler": "rocprofv3",
        "raw_csv": ";".join(str(path) for path in counter_files),
        "rocprofv3_dir": str(run_dir),
        "kernel_name": kernel_name,
    }
    out.update(meta)
    out.update(counters)
    if durations:
        # rocprofv3 timestamps are nanoseconds on current ROCm releases.
        out["rocprofv3_kernel_ms"] = max(durations) / 1_000_000.0
    return out


def pair_profiles(profile_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for software in sorted(profile_dir.glob("*_software.csv")):
        profile_id = software.name.removesuffix("_software.csv")
        raw = software.with_name(software.name.replace("_software.csv", "_raw.csv"))
        rocprofv3_dir = profile_dir / profile_id
        if not raw.exists() and not rocprofv3_dir.exists():
            print(f"Skipping {software}: missing {raw.name} or {rocprofv3_dir.name}/")
            continue
        row = read_software(software)
        if raw.exists():
            row["profiler"] = "ncu"
            row.update(read_ncu_raw(raw))
        else:
            row.update(read_rocprofv3_raw(rocprofv3_dir, profile_id))
        rows.append(row)
    if not rows:
        raise SystemExit(f"No profiler/software pairs found in {profile_dir}")
    return rows


def attach_selector(rows: list[dict[str, Any]], selector_csv: Path | None) -> None:
    if selector_csv is None:
        for row in rows:
            row["aspect"] = "unlabeled_profile"
            row["subsystem"] = aspect_label(row["aspect"])
        return
    selector_rows = []
    for row in read_csv_rows(selector_csv):
        if "_alt" in str(row.get("aspect", "")):
            continue
        selector_rows.append(row)
    by_config = {config_signature(row): row for row in selector_rows}
    for row in rows:
        sel = by_config.get(config_signature(row))
        if sel is None:
            row["aspect"] = "unmatched_profile"
            row["subsystem"] = aspect_label(row["aspect"])
            row["selector_score"] = ""
            row["interpretation"] = ""
        else:
            row["aspect"] = sel.get("aspect", "")
            row["subsystem"] = sel.get("subsystem", "") or aspect_label(row["aspect"])
            row["selector_score"] = clean_number(sel.get("score", ""))
            row["interpretation"] = sel.get("interpretation", "")


def attach_sweep(rows: list[dict[str, Any]], sweep_csv: Path | None) -> None:
    if sweep_csv is None:
        return
    metric_cols = [
        "successful_mops_s",
        "attempted_mops_s",
        "estimated_payload_gib_s",
        "success_rate",
        "boundary_rate",
        "cas_per_attempt",
        "shared_ops_per_attempt",
        "shared_mops_s",
        "block_success_cv",
    ]
    groups: dict[tuple[str, ...], dict[str, list[float]]] = {}
    for row in read_csv_rows(sweep_csv):
        sig = config_signature(row)
        group = groups.setdefault(sig, {m: [] for m in metric_cols})
        for metric in metric_cols:
            x = clean_number(row.get(metric, ""))
            if not math.isnan(x):
                group[metric].append(x)
    medians: dict[tuple[str, ...], dict[str, float]] = {}
    for sig, values in groups.items():
        medians[sig] = {
            f"sweep_{metric}_median": statistics.median(xs)
            for metric, xs in values.items()
            if xs
        }
    for row in rows:
        row.update(medians.get(config_signature(row), {}))


def safe_div(num: Any, den: Any) -> float:
    n = clean_number(num)
    d = clean_number(den)
    if math.isnan(n) or math.isnan(d) or d == 0:
        return math.nan
    return n / d


def first_finite(row: dict[str, Any], keys: list[str]) -> tuple[float, str]:
    for key in keys:
        value = clean_number(row.get(key, ""))
        if not math.isnan(value):
            return value, key
    return math.nan, ""


def sum_finite(row: dict[str, Any], keys: list[str]) -> float:
    total = 0.0
    seen = False
    for key in keys:
        value = clean_number(row.get(key, ""))
        if not math.isnan(value):
            total += value
            seen = True
    return total if seen else math.nan


def add_derived_metrics(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        attempted = row.get("profile_attempted_ops", "")
        shared_ops = clean_number(row.get("profile_attempted_ops", "")) * clean_number(row.get("profile_shared_ops_per_attempt", ""))
        row["global_atom_cas_inst_per_attempt"] = safe_div(row.get("global_atom_cas_inst", ""), attempted)
        row["global_atom_alu_inst_per_attempt"] = safe_div(row.get("global_atom_alu_inst", ""), attempted)
        row["l2_atom_cas_requests_per_attempt"] = safe_div(row.get("l2_atom_cas_requests", ""), attempted)
        row["l2_atom_alu_requests_per_attempt"] = safe_div(row.get("l2_atom_alu_requests", ""), attempted)
        row["l2_read_write_sectors_per_attempt"] = safe_div(
            clean_number(row.get("l2_read_sectors", "")) + clean_number(row.get("l2_write_sectors", "")),
            attempted,
        )
        row["global_ldst_inst_per_attempt"] = safe_div(
            clean_number(row.get("global_ld_inst", "")) + clean_number(row.get("global_st_inst", "")),
            attempted,
        )
        row["shared_bank_conflicts_per_attempt"] = safe_div(row.get("shared_bank_conflicts", ""), attempted)
        row["shared_bank_conflicts_per_shared_op"] = safe_div(row.get("shared_bank_conflicts", ""), shared_ops)
        row["amd_cu_active_pct"] = 100.0 * safe_div(row.get("GRBM_GUI_ACTIVE", ""), row.get("GRBM_COUNT", ""))
        row["amd_busy_cu_cycles_per_wave_cycle"] = safe_div(row.get("SQ_BUSY_CU_CYCLES", ""), row.get("SQ_WAVE_CYCLES", ""))
        row["amd_vmem_inst_per_attempt"] = safe_div(row.get("SQ_INSTS_VMEM", ""), attempted)
        row["amd_active_vmem_per_attempt"] = safe_div(row.get("SQ_ACTIVE_INST_VMEM", ""), attempted)
        row["amd_flat_inst_per_attempt"] = safe_div(row.get("SQ_INSTS_FLAT", ""), attempted)
        row["amd_valu_inst_per_attempt"] = safe_div(row.get("SQ_INSTS_VALU", ""), attempted)
        row["amd_lds_inst_per_attempt"] = safe_div(row.get("SQ_INSTS_LDS", ""), attempted)
        amd_hbm_read_bytes = clean_number(row.get("TCC_EA_RDREQ_32B_sum", "")) * 32.0
        amd_hbm_write_bytes = clean_number(row.get("TCC_EA_WRREQ_64B_sum", "")) * 64.0
        if math.isnan(amd_hbm_read_bytes):
            amd_hbm_read_bytes = clean_number(row.get("TCC_EA_RDREQ_32B", "")) * 32.0
        if math.isnan(amd_hbm_write_bytes):
            amd_hbm_write_bytes = clean_number(row.get("TCC_EA_WRREQ_64B", "")) * 64.0
        row["amd_hbm_read_mib"] = amd_hbm_read_bytes / (1024.0 * 1024.0) if not math.isnan(amd_hbm_read_bytes) else math.nan
        row["amd_hbm_write_mib"] = amd_hbm_write_bytes / (1024.0 * 1024.0) if not math.isnan(amd_hbm_write_bytes) else math.nan
        amd_hbm_total_bytes = math.nan
        if not math.isnan(amd_hbm_read_bytes) or not math.isnan(amd_hbm_write_bytes):
            amd_hbm_total_bytes = (0.0 if math.isnan(amd_hbm_read_bytes) else amd_hbm_read_bytes) + (0.0 if math.isnan(amd_hbm_write_bytes) else amd_hbm_write_bytes)
        row["amd_hbm_total_mib"] = amd_hbm_total_bytes / (1024.0 * 1024.0) if not math.isnan(amd_hbm_total_bytes) else math.nan
        row["amd_hbm_bytes_per_attempt"] = safe_div(amd_hbm_total_bytes, attempted)
        kernel_ms = clean_number(row.get("rocprofv3_kernel_ms", ""))
        if not math.isnan(amd_hbm_total_bytes) and not math.isnan(kernel_ms) and kernel_ms > 0:
            row["amd_hbm_gbyte_s"] = amd_hbm_total_bytes / (kernel_ms / 1000.0) / 1_000_000_000.0
        else:
            row["amd_hbm_gbyte_s"] = math.nan
        row["amd_tcc_read_write_per_attempt"] = safe_div(sum_finite(row, ["TCC_READ_sum", "TCC_WRITE_sum", "TCC_READ", "TCC_WRITE"]), attempted)
        tcc_hits = sum_finite(row, ["TCC_HIT_sum", "TCC_HIT"])
        tcc_misses = sum_finite(row, ["TCC_MISS_sum", "TCC_MISS"])
        row["amd_tcc_hit_rate"] = safe_div(tcc_hits, (0.0 if math.isnan(tcc_hits) else tcc_hits) + (0.0 if math.isnan(tcc_misses) else tcc_misses))
        row["amd_tcp_tcc_read_write_per_attempt"] = safe_div(sum_finite(row, [
            "TCP_TCC_READ_REQ_sum",
            "TCP_TCC_WRITE_REQ_sum",
            "TCP_TOTAL_READ_sum",
            "TCP_TOTAL_WRITE_sum",
        ]), attempted)
        row["amd_tcc_atomic_per_attempt"] = safe_div(sum_finite(row, ["TCC_ATOMIC_sum", "TCC_ATOMIC"]), attempted)
        row["amd_tcc_ea_atomic_per_attempt"] = safe_div(sum_finite(row, ["TCC_EA_ATOMIC_sum", "TCC_EA_ATOMIC"]), attempted)
        row["amd_tcp_tcc_atomic_per_attempt"] = safe_div(sum_finite(row, [
            "TCP_TCC_ATOMIC_WITH_RET_REQ_sum",
            "TCP_TCC_ATOMIC_WITHOUT_RET_REQ_sum",
            "TCP_TCC_RW_ATOMIC_REQ_sum",
            "TCP_TCC_CC_ATOMIC_REQ_sum",
            "TCP_TCC_NC_ATOMIC_REQ_sum",
            "TCP_TCC_UC_ATOMIC_REQ_sum",
            "TCP_TOTAL_ATOMIC_WITH_RET_sum",
            "TCP_TOTAL_ATOMIC_WITHOUT_RET_sum",
        ]), attempted)
        row["amd_ta_atomic_wavefront_per_attempt"] = safe_div(sum_finite(row, [
            "TA_BUFFER_ATOMIC_WAVEFRONTS_sum",
            "TA_FLAT_ATOMIC_WAVEFRONTS_sum",
        ]), attempted)
        row["amd_ta_buffer_wavefront_per_attempt"] = safe_div(sum_finite(row, [
            "TA_BUFFER_READ_WAVEFRONTS_sum",
            "TA_BUFFER_WRITE_WAVEFRONTS_sum",
        ]), attempted)
        row["amd_lds_bank_conflicts_per_attempt"] = safe_div(row.get("SQ_LDS_BANK_CONFLICT", ""), attempted)
        row["amd_lds_bank_conflicts_per_shared_op"] = safe_div(row.get("SQ_LDS_BANK_CONFLICT", ""), shared_ops)
        row["amd_lds_idx_active_per_attempt"] = safe_div(row.get("SQ_LDS_IDX_ACTIVE", ""), attempted)
        row["amd_td_load_wavefront_per_attempt"] = safe_div(row.get("TD_LOAD_WAVEFRONT_sum", ""), attempted)
        row["amd_td_store_wavefront_per_attempt"] = safe_div(row.get("TD_STORE_WAVEFRONT_sum", ""), attempted)
        row["amd_td_atomic_wavefront_per_attempt"] = safe_div(row.get("TD_ATOMIC_WAVEFRONT_sum", ""), attempted)

        value, source = first_finite(row, [
            "dram_gbyte_s",
            "amd_hbm_gbyte_s",
            "amd_hbm_bytes_per_attempt",
            "amd_tcp_tcc_read_write_per_attempt",
            "amd_tcc_read_write_per_attempt",
            "amd_vmem_inst_per_attempt",
            "amd_active_vmem_per_attempt",
        ])
        row["hardware_memory_signal"] = value
        row["hardware_memory_signal_source"] = source
        value, source = first_finite(row, [
            "l2_atom_cas_requests_per_attempt",
            "global_atom_cas_inst_per_attempt",
            "amd_tcp_tcc_atomic_per_attempt",
            "amd_tcc_atomic_per_attempt",
            "amd_tcc_ea_atomic_per_attempt",
            "amd_ta_atomic_wavefront_per_attempt",
            "amd_td_atomic_wavefront_per_attempt",
            "amd_flat_inst_per_attempt",
        ])
        row["hardware_atomic_signal"] = value
        row["hardware_atomic_signal_source"] = source
        value, source = first_finite(row, [
            "issue_active_pct",
            "sm_throughput_pct",
            "VALUUtilization",
            "VALUBusy",
            "amd_valu_inst_per_attempt",
            "amd_busy_cu_cycles_per_wave_cycle",
            "amd_cu_active_pct",
        ])
        row["hardware_compute_signal"] = value
        row["hardware_compute_signal_source"] = source
        value, source = first_finite(row, [
            "shared_bank_conflicts_per_attempt",
            "LDSBankConflict",
            "LdsBankConflict",
            "amd_lds_bank_conflicts_per_attempt",
            "amd_lds_idx_active_per_attempt",
        ])
        row["hardware_bank_signal"] = value
        row["hardware_bank_signal_source"] = source


def row_label(row: dict[str, Any]) -> str:
    aspect = str(row.get("aspect", "") or "")
    aspect = re.sub(r"_", " ", aspect)
    return f"{aspect}\\n{row.get('queue', '')}/{row.get('workload', '')}"


def load_matplotlib(outdir: Path):
    mpl_cache = outdir / ".matplotlib"
    mpl_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_cache))
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as exc:
        raise SystemExit(
            "matplotlib/numpy are required for profile validation plots. "
            "Run with the stress environment, e.g. "
            "`MPLCONFIGDIR=/tmp/matplotlib stress/bin/python scripts/validate_profiles.py ...` "
            f"({exc})"
        )
    return plt, np


def save_mpl(fig: Any, outdir: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(outdir / f"{name}.png", dpi=240, bbox_inches="tight")
    fig.savefig(outdir / f"{name}.pdf", bbox_inches="tight")
    fig.canvas.draw()


def mpl_label(row: dict[str, Any]) -> str:
    return row_label(row).replace("\\n", "\n")


def plot_hardware_heatmap(rows: list[dict[str, Any]], outdir: Path) -> None:
    plt, np = load_matplotlib(outdir)
    cols = [(c, label.replace(" / ", "\n/ ")) for c, label in PLOT_METRICS]
    data = []
    annotations = []
    for row in rows:
        vals = [clean_number(row.get(col, "")) for col, _ in cols]
        annotations.append([fmt(v, 3) for v in vals])
        data.append(vals)
    arr = np.array(data, dtype=float)
    norm = np.zeros_like(arr, dtype=float)
    for j in range(arr.shape[1]):
        col = arr[:, j]
        finite = col[np.isfinite(col)]
        vmax = finite.max() if finite.size else 0.0
        if vmax > 0:
            norm[:, j] = np.nan_to_num(col / vmax, nan=0.0)
    fig_h = max(4.8, 0.64 * len(rows) + 1.4)
    fig, ax = plt.subplots(figsize=(10.8, fig_h))
    im = ax.imshow(norm, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_title("Profiler validation signature")
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels([mpl_label(row) for row in rows], fontsize=8)
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels([label for _, label in cols], rotation=30, ha="right", fontsize=8)
    for i in range(norm.shape[0]):
        for j in range(norm.shape[1]):
            ax.text(j, i, annotations[i][j], ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.55 else "black")
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("0-1 normalized within counter")
    save_mpl(fig, outdir, "profile_validation_heatmap")
    plt.close(fig)


def plot_counter_panels(rows: list[dict[str, Any]], outdir: Path) -> None:
    plt, np = load_matplotlib(outdir)
    panels = [
        ("hardware_memory_signal", "Hardware memory signal"),
        ("hardware_atomic_signal", "Hardware atomic metadata signal"),
        ("hardware_compute_signal", "Hardware compute/CU signal"),
        ("hardware_bank_signal", "LDS/shared bank signal"),
    ]
    labels = [f"{row.get('queue', '')}/{row.get('workload', '')}" for row in rows]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.4))
    for ax, (col, title) in zip(axes.ravel(), panels):
        vals = np.array([clean_number(row.get(col, "")) for row in rows], dtype=float)
        vals = np.nan_to_num(vals, nan=0.0)
        bars = ax.bar(x, vals, color="#4C78A8")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        ax.grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.7)
        ymax = vals.max() if vals.size and vals.max() > 0 else 1.0
        ax.set_ylim(0, ymax * 1.18)
        for bar, value in zip(bars, vals):
            if value == 0:
                continue
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + ymax * 0.025,
                fmt(value, 3),
                ha="center",
                va="bottom",
                fontsize=7,
            )
    fig.suptitle("Profiled hardware counters by selected queue/workload", y=0.995)
    save_mpl(fig, outdir, "profile_validation_counters")
    plt.close(fig)


def plot_alignment(rows: list[dict[str, Any]], outdir: Path) -> None:
    plt, np = load_matplotlib(outdir)
    first_x = (
        "sweep_estimated_payload_gib_s_median"
        if any("sweep_estimated_payload_gib_s_median" in row for row in rows)
        else "profile_estimated_payload_gib_s"
    )
    first_label = "Sweep payload GiB/s" if first_x.startswith("sweep_") else "Profile payload GiB/s"
    panels = [
        (first_x, "hardware_memory_signal", first_label, "Hardware memory signal"),
        ("profile_cas_per_attempt", "hardware_atomic_signal", "Software CAS marker / attempt", "Hardware atomic signal"),
        ("profile_shared_ops_per_attempt", "hardware_bank_signal", "Software shared ops / attempt", "LDS/shared bank signal"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8))
    labels = [f"{row.get('queue', '')}/{row.get('workload', '')}" for row in rows]
    for ax, (xcol, ycol, xlabel, ylabel) in zip(axes, panels):
        xs = np.array([clean_number(row.get(xcol, "")) for row in rows], dtype=float)
        ys = np.array([clean_number(row.get(ycol, "")) for row in rows], dtype=float)
        mask = np.isfinite(xs) & np.isfinite(ys)
        ax.scatter(xs[mask], ys[mask], s=48, color="#F58518", edgecolors="#222", linewidths=0.6)
        for xval, yval, label in zip(xs[mask], ys[mask], np.array(labels)[mask]):
            ax.annotate(label, (xval, yval), fontsize=7, xytext=(4, 4), textcoords="offset points")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(linestyle=":", linewidth=0.7, alpha=0.7)
        if mask.any():
            ax.margins(x=0.18, y=0.18)
    fig.suptitle("Software selector signals vs. hardware counters", y=1.02)
    save_mpl(fig, outdir, "software_hardware_alignment")
    plt.close(fig)


def write_joined_csv(rows: list[dict[str, Any]], path: Path) -> None:
    preferred = (
        ["profile_id", "aspect", "subsystem", "selector_score"]
        + CONFIG_KEYS
        + [f"profile_{m}" for m in SOFTWARE_METRICS]
        + [f"sweep_{m}_median" for m in SOFTWARE_METRICS if m != "kernel_ms"]
        + list(HARDWARE_METRICS)
        + DERIVED_METRICS
        + [
            "hardware_memory_signal_source",
            "hardware_atomic_signal_source",
            "hardware_compute_signal_source",
            "hardware_bank_signal_source",
            "profiler",
            "rocprofv3_dir",
            "rocprofv3_kernel_ms",
        ]
        + ["interpretation", "software_csv", "raw_csv", "kernel_name"]
    )
    fields = []
    seen = set()
    for key in preferred:
        if key not in seen and any(key in row for row in rows):
            fields.append(key)
            seen.add(key)
    for row in rows:
        for key in row:
            if key.endswith("_metric") or key.endswith("_unit"):
                continue
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def aspect_validation_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        aspect = str(row.get("aspect", ""))
        if aspect not in ASPECT_CHECKS:
            continue
        metric, meaning = ASPECT_CHECKS[aspect]
        value = clean_number(row.get(metric, ""))
        candidates = [
            (clean_number(other.get(metric, "")), other)
            for other in rows
            if not math.isnan(clean_number(other.get(metric, "")))
        ]
        candidates.sort(key=lambda item: item[0], reverse=True)
        rank = ""
        for idx, (_, candidate) in enumerate(candidates, start=1):
            if candidate is row:
                rank = idx
                break
        top_value, top_row = candidates[0] if candidates else (math.nan, {})
        note = "expected top signal" if rank == 1 else "non-top signal; compare against controls"
        if aspect == "cas_metadata_pressure" and rank != 1:
            note = "CAS is present, but another profiled workload is stronger; profile same-workload controls for a cleaner CAS claim"
        out.append({
            "aspect": aspect,
            "subsystem": aspect_label(aspect),
            "queue": row.get("queue", ""),
            "workload": row.get("workload", ""),
            "validation_metric": metric,
            "metric_meaning": meaning,
            "value": value,
            "rank_desc": rank,
            "n_profiled": len(candidates),
            "top_queue": top_row.get("queue", ""),
            "top_workload": top_row.get("workload", ""),
            "top_value": top_value,
            "note": note,
        })
    return out


def write_aspect_validation(rows: list[dict[str, Any]], path: Path) -> list[dict[str, Any]]:
    validations = aspect_validation_rows(rows)
    fields = [
        "aspect",
        "subsystem",
        "queue",
        "workload",
        "validation_metric",
        "metric_meaning",
        "value",
        "rank_desc",
        "n_profiled",
        "top_queue",
        "top_workload",
        "top_value",
        "note",
    ]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(validations)
    return validations


def write_markdown_summary(rows: list[dict[str, Any]], outdir: Path) -> None:
    validations = aspect_validation_rows(rows)
    lines = [
        "# Profile Validation Summary",
        "",
        "Use profiler software CSVs for configuration and event counts. Use the original sweep/selector CSV for normal performance claims; profiler replay/serialization can distort software timing.",
        "",
        "## Strongest Hardware Signals",
        "",
    ]
    checks = [
        ("Memory", "hardware_memory_signal"),
        ("Atomic", "hardware_atomic_signal"),
        ("Compute/CU", "hardware_compute_signal"),
        ("LDS/shared bank", "hardware_bank_signal"),
    ]
    for name, col in checks:
        valid = [(clean_number(row.get(col, "")), row) for row in rows]
        valid = [(value, row) for value, row in valid if not math.isnan(value)]
        if not valid:
            continue
        value, row = max(valid, key=lambda item: item[0])
        lines.append(f"- {name}: `{row.get('queue')}/{row.get('workload')}` (`{col}`={fmt(value, 6)}).")
    lines += [
        "",
        "## Aspect-Level Checks",
        "",
    ]
    for row in validations:
        lines.append(
            f"- `{row['aspect']}`: `{row['queue']}/{row['workload']}` "
            f"rank {row['rank_desc']}/{row['n_profiled']} on `{row['validation_metric']}` "
            f"({fmt(row['value'], 6)}); {row['note']}."
        )
    lines += [
        "",
        "## Validation Rule",
        "",
        "A selector is validated when the selected queue/workload has the expected hardware-counter direction relative to the other profiled selector rows or explicit control rows. Do not claim hardware pressure from software counters alone.",
        "",
    ]
    (outdir / "profile_validation_summary.md").write_text("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("profile_dir", help="Directory containing *_software.csv and *_raw.csv, e.g. results/h100/ncu")
    ap.add_argument("--selector-csv", default=None, help="selector_recommendations.csv used to choose profiles")
    ap.add_argument("--sweep-csv", default=None, help="original run_sweep software CSV for median performance context")
    ap.add_argument("--outdir", default=None, help="output directory; default is results/<gpu>/profile_validation")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    profile_dir = Path(args.profile_dir)
    outdir = Path(args.outdir) if args.outdir else profile_dir.parent / "profile_validation"
    outdir.mkdir(parents=True, exist_ok=True)

    rows = pair_profiles(profile_dir)
    attach_selector(rows, Path(args.selector_csv) if args.selector_csv else None)
    attach_sweep(rows, Path(args.sweep_csv) if args.sweep_csv else None)
    add_derived_metrics(rows)
    rows.sort(key=lambda row: (str(row.get("aspect", "")), str(row.get("queue", "")), str(row.get("workload", ""))))

    summary_path = outdir / "profile_validation_joined.csv"
    write_joined_csv(rows, summary_path)
    aspect_path = outdir / "aspect_validation.csv"
    write_aspect_validation(rows, aspect_path)
    if not args.no_plots:
        plot_hardware_heatmap(rows, outdir)
        plot_counter_panels(rows, outdir)
        plot_alignment(rows, outdir)
    write_markdown_summary(rows, outdir)

    print(f"Joined validation CSV: {summary_path}")
    print(f"Aspect validation CSV: {aspect_path}")
    print(f"Validation outputs:    {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
