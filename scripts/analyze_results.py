#!/usr/bin/env python3
"""Analyze GPUQueueStress CSVs and select candidate stressors.

This script is the paper-facing software-signature pass. It does not replace
Nsight Compute/ROCm hardware counters. It cheaply narrows the search space to
queue/workload configurations worth profiling.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import statistics
from collections import defaultdict
from typing import Callable, Dict, Iterable, List, Tuple

VALID_QUEUES = {"bwd", "bq", "glfq", "gwfq", "sfq"}
BASELINE_QUEUES = {"stream", "transfer"}
CAS_METADATA_QUEUES = {"glfq", "gwfq", "sfq"}

GROUP_KEYS = [
    "backend", "gpu", "queue", "workload", "blocks", "threads_per_block",
    "num_threads", "capacity", "shards", "shard_mode", "ops_per_thread",
    "batch_size", "producer_pct", "payload_words", "compute_iters",
    "bank_stride", "bank_words", "extra_shmem_bytes",
]

SUMMARY_FIELDS = GROUP_KEYS + [
    "repeats", "kernel_ms_median", "kernel_ms_cv", "attempted_ops_median",
    "successful_ops_median", "attempted_mops_s_median", "successful_mops_s_median",
    "estimated_payload_gib_s_median", "stream_norm", "success_rate_median",
    "fail_rate_median", "full_rate_median", "empty_rate_median", "busy_rate_median",
    "boundary_rate_median", "cas_per_attempt_median", "cas_fail_per_attempt_median",
    "spin_per_attempt_median", "spin_per_success_median", "payload_bytes_median",
    "shared_ops_median", "shared_ops_per_attempt_median", "shared_mops_s_median",
    "atomic_attempt_mops_s", "atomic_fail_mops_s", "spin_miters_s",
    "block_success_cv_median", "block_success_gini_median",
]

SELECTOR_FIELDS = [
    "aspect", "subsystem", "score", "backend", "gpu", "queue", "workload", "blocks",
    "threads_per_block", "capacity", "shards", "shard_mode", "ops_per_thread",
    "batch_size", "producer_pct", "payload_words", "compute_iters",
    "bank_stride", "bank_words", "extra_shmem_bytes",
    "successful_mops_s_median", "attempted_mops_s_median",
    "estimated_payload_gib_s_median", "stream_norm", "success_rate_median",
    "boundary_rate_median", "cas_per_attempt_median", "spin_per_attempt_median",
    "shared_mops_s_median", "block_success_cv_median", "kernel_ms_cv",
    "interpretation",
]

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


def to_float(row: Dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        v = row.get(key, "")
        return default if v in (None, "") else float(v)
    except (TypeError, ValueError):
        return default


def median(xs: Iterable[float]) -> float:
    vals = [x for x in xs if not math.isnan(x)]
    return statistics.median(vals) if vals else 0.0


def cv(xs: Iterable[float]) -> float:
    vals = [x for x in xs if not math.isnan(x)]
    if len(vals) < 2:
        return 0.0
    m = statistics.mean(vals)
    return statistics.stdev(vals) / m if m else 0.0


def div(num: float, den: float) -> float:
    return num / den if den else 0.0


def load_rows(path: str, include_unsupported: bool = False) -> List[Dict[str, str]]:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if include_unsupported:
        return rows
    return [r for r in rows if r.get("queue", "") in VALID_QUEUES or r.get("queue", "") in BASELINE_QUEUES]


def stream_baseline_gibs(rows: List[Dict[str, str]]) -> float:
    vals = [to_float(r, "estimated_payload_gib_s") for r in rows
            if r.get("queue") == "stream" and r.get("workload") in {"copy", "scale", "add", "triad"}]
    # Median of the best STREAM kernel is more robust than max of a noisy first repeat.
    by_workload: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        if r.get("queue") == "stream":
            by_workload[r.get("workload", "")].append(to_float(r, "estimated_payload_gib_s"))
    medians = [median(v) for k, v in by_workload.items() if k in {"copy", "scale", "add", "triad"}]
    return max(medians) if medians else (max(vals) if vals else 0.0)


def row_derived(r: Dict[str, str]) -> Dict[str, float]:
    attempted = to_float(r, "attempted_ops")
    success = to_float(r, "successful_ops")
    fail = to_float(r, "enq_fail") + to_float(r, "deq_fail")
    full = to_float(r, "full_returns")
    empty = to_float(r, "empty_returns")
    busy = to_float(r, "busy_returns")
    cas = to_float(r, "cas_attempts")
    cas_fail = to_float(r, "cas_failures")
    broker_queue = r.get("queue") in {"bwd", "bq"}
    if broker_queue:
        cas = 0.0
        cas_fail = 0.0
    spin = to_float(r, "spin_iters")
    payload_bytes = (to_float(r, "payload_loads") + to_float(r, "payload_stores")) * 8.0
    shared_ops = to_float(r, "shared_ops")
    ms = to_float(r, "kernel_ms")
    seconds = ms * 1.0e-3

    return {
        "success_rate": to_float(r, "success_rate", div(success, attempted)),
        "fail_rate": to_float(r, "fail_rate", div(fail, attempted)),
        "full_rate": to_float(r, "full_rate", div(full, attempted)),
        "empty_rate": to_float(r, "empty_rate", div(empty, attempted)),
        "busy_rate": to_float(r, "busy_rate", div(busy, attempted)),
        "boundary_rate": to_float(r, "boundary_rate", div(full + empty, attempted)),
        "cas_per_attempt": div(cas, attempted) if broker_queue else to_float(r, "cas_per_attempt", div(cas, attempted)),
        "cas_fail_per_attempt": div(cas_fail, attempted) if broker_queue else to_float(r, "cas_fail_per_attempt", div(cas_fail, attempted)),
        "spin_per_attempt": to_float(r, "spin_per_attempt", div(spin, attempted)),
        "spin_per_success": to_float(r, "spin_per_success", div(spin, success)),
        "payload_bytes": to_float(r, "payload_bytes", payload_bytes),
        "shared_ops_per_attempt": to_float(r, "shared_ops_per_attempt", div(shared_ops, attempted)),
        "shared_mops_s": div(shared_ops, seconds) / 1.0e6,
        "block_success_cv": to_float(r, "block_success_cv"),
        "block_success_gini": to_float(r, "block_success_gini"),
    }


def summarize(rows: List[Dict[str, str]], stream_gibs: float) -> List[Dict[str, object]]:
    groups: Dict[Tuple[str, ...], List[Dict[str, str]]] = defaultdict(list)
    for r in rows:
        key = tuple(r.get(k, "") for k in GROUP_KEYS)
        groups[key].append(r)

    summaries: List[Dict[str, object]] = []
    for key, rs in groups.items():
        out: Dict[str, object] = {k: key[i] for i, k in enumerate(GROUP_KEYS)}
        ds = [row_derived(r) for r in rs]
        attempted = median(to_float(r, "attempted_ops") for r in rs)
        success = median(to_float(r, "successful_ops") for r in rs)
        attempted_mops = median(to_float(r, "attempted_mops_s") for r in rs)
        successful_mops = median(to_float(r, "successful_mops_s") for r in rs)
        payload_gibs = median(to_float(r, "estimated_payload_gib_s") for r in rs)
        shared_mops = median(d["shared_mops_s"] for d in ds)
        cas_per_attempt = median(d["cas_per_attempt"] for d in ds)
        cas_fail_per_attempt = median(d["cas_fail_per_attempt"] for d in ds)
        spin_per_attempt = median(d["spin_per_attempt"] for d in ds)
        out.update({
            "repeats": len(rs),
            "kernel_ms_median": median(to_float(r, "kernel_ms") for r in rs),
            "kernel_ms_cv": cv(to_float(r, "kernel_ms") for r in rs),
            "attempted_ops_median": attempted,
            "successful_ops_median": success,
            "attempted_mops_s_median": attempted_mops,
            "successful_mops_s_median": successful_mops,
            "estimated_payload_gib_s_median": payload_gibs,
            "stream_norm": div(payload_gibs, stream_gibs),
            "success_rate_median": median(d["success_rate"] for d in ds),
            "fail_rate_median": median(d["fail_rate"] for d in ds),
            "full_rate_median": median(d["full_rate"] for d in ds),
            "empty_rate_median": median(d["empty_rate"] for d in ds),
            "busy_rate_median": median(d["busy_rate"] for d in ds),
            "boundary_rate_median": median(d["boundary_rate"] for d in ds),
            "cas_per_attempt_median": cas_per_attempt,
            "cas_fail_per_attempt_median": cas_fail_per_attempt,
            "spin_per_attempt_median": spin_per_attempt,
            "spin_per_success_median": median(d["spin_per_success"] for d in ds),
            "payload_bytes_median": median(d["payload_bytes"] for d in ds),
            "shared_ops_median": median(to_float(r, "shared_ops") for r in rs),
            "shared_ops_per_attempt_median": median(d["shared_ops_per_attempt"] for d in ds),
            "shared_mops_s_median": shared_mops,
            "atomic_attempt_mops_s": attempted_mops * cas_per_attempt,
            "atomic_fail_mops_s": attempted_mops * cas_fail_per_attempt,
            "spin_miters_s": attempted_mops * spin_per_attempt,
            "block_success_cv_median": median(d["block_success_cv"] for d in ds),
            "block_success_gini_median": median(d["block_success_gini"] for d in ds),
        })
        summaries.append(out)
    return summaries


def write_csv(path: str, fields: List[str], rows: List[Dict[str, object]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def num(r: Dict[str, object], k: str) -> float:
    try:
        return float(r.get(k, 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def top(summary: List[Dict[str, object]], pred: Callable[[Dict[str, object]], bool], score: Callable[[Dict[str, object]], float], n: int = 5) -> List[Tuple[float, Dict[str, object]]]:
    rows = [(score(r), r) for r in summary if pred(r)]
    rows = [(s, r) for s, r in rows if math.isfinite(s)]
    rows.sort(key=lambda x: x[0], reverse=True)
    return rows[:n]


def selector(summary: List[Dict[str, object]]) -> List[Dict[str, object]]:
    valid = lambda r: r.get("queue") in VALID_QUEUES
    selectors = [
        ("queue_mediated_memory",
         lambda r: valid(r) and r.get("workload") == "memory" and num(r, "payload_words") > 0 and num(r, "success_rate_median") >= 0.80,
         lambda r: num(r, "stream_norm") * num(r, "success_rate_median") / (1.0 + num(r, "kernel_ms_cv")),
         "Highest stable queue-mediated payload bandwidth, normalized to STREAM/BabelStream."),
        ("cas_metadata_pressure",
         lambda r: valid(r) and r.get("queue") in CAS_METADATA_QUEUES and num(r, "success_rate_median") >= 0.50 and num(r, "cas_per_attempt_median") > 0,
         lambda r: num(r, "atomic_attempt_mops_s") * num(r, "success_rate_median") / (1.0 + num(r, "kernel_ms_cv")),
         "High successful CAS-heavy metadata activity without devolving into a near-zero-success failure storm."),
        ("ticket_spin_pressure",
         lambda r: valid(r) and r.get("queue") in {"bwd", "bq", "gwfq"} and num(r, "spin_per_attempt_median") > 0 and num(r, "success_rate_median") >= 0.80 and num(r, "boundary_rate_median") < 0.20,
         lambda r: num(r, "spin_miters_s") / (1.0 + num(r, "kernel_ms_cv")),
         "FAA/ticket waiting pressure under mostly successful progress, separated from boundary full/empty storms."),
        ("boundary_full_empty_pressure",
         lambda r: valid(r) and num(r, "boundary_rate_median") > 0.05,
         lambda r: num(r, "boundary_rate_median") * num(r, "attempted_mops_s_median") / (1.0 + num(r, "kernel_ms_cv")),
         "Controlled full/empty return pressure; useful for testing queue boundary behavior."),
        ("gwfq_patience_pressure",
         lambda r: valid(r) and r.get("queue") == "gwfq" and num(r, "spin_per_attempt_median") > 0,
         lambda r: num(r, "spin_miters_s") * max(num(r, "success_rate_median"), 0.05) / (1.0 + num(r, "kernel_ms_cv")),
         "GWFQ-specific patience/slow-path pressure; useful for tuning enq/deq patience by architecture."),
        ("queue_fed_sm_compute",
         lambda r: valid(r) and r.get("workload") == "compute" and num(r, "compute_iters") > 0 and num(r, "success_rate_median") >= 0.80,
         lambda r: num(r, "successful_mops_s_median") * num(r, "success_rate_median") / (1.0 + num(r, "kernel_ms_cv")),
         "Queue-fed ALU work: queue must keep consumers supplied while compute executes."),
        ("shared_lds_bank_probe",
         lambda r: valid(r) and r.get("workload") == "bank" and num(r, "shared_ops_median") > 0,
         lambda r: num(r, "shared_mops_s_median") / (1.0 + num(r, "kernel_ms_cv")),
         "Fixed shared-memory/LDS probe volume attached to queue ops; validate with bank-conflict counters."),
        ("fairness_sensitivity",
         lambda r: valid(r) and num(r, "success_rate_median") >= 0.50 and num(r, "block_success_cv_median") > 0,
         lambda r: num(r, "block_success_cv_median") * num(r, "successful_mops_s_median") / (1.0 + num(r, "kernel_ms_cv")),
         "Per-block work-distribution variance; useful for persistent-kernel scheduling fairness studies."),
    ]
    out: List[Dict[str, object]] = []
    for aspect, pred, score, interp in selectors:
        for rank, (s, r) in enumerate(top(summary, pred, score, n=3), start=1):
            row = {k: r.get(k, "") for k in SELECTOR_FIELDS}
            row["aspect"] = aspect if rank == 1 else f"{aspect}_alt{rank}"
            row["subsystem"] = aspect_label(row["aspect"])
            row["score"] = s
            row["interpretation"] = interp
            out.append(row)
    return out


def print_selector(rows: List[Dict[str, object]]) -> None:
    print("\nSelected candidate stressors")
    print("----------------------------")
    if not rows:
        print("  no valid candidates")
        return
    for r in rows:
        if "_alt" in str(r["aspect"]):
            continue
        label = r.get("subsystem") or aspect_label(r["aspect"])
        print(f"  {label}: queue={r['queue']} workload={r['workload']} "
              f"score={float(r['score']):.4g} mops={float(r['successful_mops_s_median']):.3f} "
              f"gib/s={float(r['estimated_payload_gib_s_median']):.3f} stream_norm={float(r['stream_norm']):.3%} "
              f"success={float(r['success_rate_median']):.2%} boundary={float(r['boundary_rate_median']):.2%} "
              f"cas/att={float(r['cas_per_attempt_median']):.3f} spin/att={float(r['spin_per_attempt_median']):.3f}")


def write_takeaways(path: str, source_csv: str, stream_gibs: float, selectors: List[Dict[str, object]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write("# GPUQueueStress software-signature takeaways\n\n")
        fh.write(f"Input CSV: `{source_csv}`\n\n")
        fh.write(f"STREAM/BabelStream-style baseline used for normalization: **{stream_gibs:.3f} GiB/s**.\n\n")
        fh.write("## Candidate stressors\n\n")
        for r in selectors:
            if "_alt" in str(r["aspect"]):
                continue
            label = r.get("subsystem") or aspect_label(r["aspect"])
            fh.write(f"- **{label}**: `{r['queue']}` / `{r['workload']}`; ")
            fh.write(f"score={float(r['score']):.4g}, success={float(r['success_rate_median']):.2%}, ")
            fh.write(f"Mops/s={float(r['successful_mops_s_median']):.3f}, payload GiB/s={float(r['estimated_payload_gib_s_median']):.3f}. ")
            fh.write(f"{r['interpretation']}\n")
        fh.write("\n## Guardrail\n\n")
        fh.write("These are software-side stress signatures. Treat them as candidate selectors. ")
        fh.write("Paper claims about DRAM, L2, SM/CU active, occupancy, warp divergence, and shared-memory/LDS bank conflicts require hardware-counter validation using Nsight Compute or ROCm Compute Profiler.\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="GPUQueueStress CSV file")
    ap.add_argument("--outdir", default=None, help="directory for summary CSVs and notes")
    ap.add_argument("--include-unsupported", action="store_true", help="include queues not in the current valid set")
    args = ap.parse_args()

    rows = load_rows(args.csv, include_unsupported=args.include_unsupported)
    stream_gibs = stream_baseline_gibs(rows)
    summary = summarize(rows, stream_gibs)
    selected = selector(summary)

    print(f"Loaded {len(rows)} rows; summarized into {len(summary)} configurations")
    if stream_gibs:
        print(f"STREAM-style normalization baseline: {stream_gibs:.3f} GiB/s")
    else:
        print("STREAM-style normalization baseline missing; stream_norm will be zero")
    print_selector(selected)
    print("\nInterpretation guardrail: software selectors first, profiler counters second.")

    if args.outdir:
        os.makedirs(args.outdir, exist_ok=True)
        write_csv(os.path.join(args.outdir, "summary_by_config.csv"), SUMMARY_FIELDS, summary)
        write_csv(os.path.join(args.outdir, "selector_recommendations.csv"), SELECTOR_FIELDS, selected)
        write_takeaways(os.path.join(args.outdir, "paper_takeaways.md"), args.csv, stream_gibs, selected)
        print(f"\nWrote analysis files to {args.outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
