#!/usr/bin/env python3
"""Profile selected QueueStress selector rows.

By default this profiles only the top row for each aspect from
selector_recommendations.csv. Use --include-alt when you intentionally want the
nearby alternatives too.
"""
from __future__ import annotations

import argparse
import csv
import os
import shlex
import subprocess
import sys
from pathlib import Path

CAS_METADATA_QUEUES = {"glfq", "gwfq", "sfq"}


def nonempty(row: dict[str, str], key: str) -> str:
    v = row.get(key, "")
    return "" if v is None else str(v).strip()


def normalize_backend(value: str) -> str:
    v = value.lower()
    if v in {"cuda", "nvidia"}:
        return "cuda"
    if v in {"hip", "amd"}:
        return "hip"
    raise SystemExit(f"Unsupported backend: {value}")


def is_alt(aspect: str) -> bool:
    return "_alt" in aspect


def row_int(row: dict[str, str], key: str, default: str = "0") -> str:
    v = nonempty(row, key)
    if not v:
        return default
    try:
        return str(int(float(v)))
    except ValueError:
        return default


def derived_batch_size(row: dict[str, str]) -> str:
    v = nonempty(row, "batch_size")
    if v:
        return row_int(row, "batch_size", "1")
    if nonempty(row, "workload") == "memory" and row_int(row, "payload_words", "0") != "0":
        return "4"
    return "1"


def derived_bank_words(row: dict[str, str]) -> str:
    v = nonempty(row, "bank_words")
    if v:
        return row_int(row, "bank_words", "0")
    if row_int(row, "bank_stride", "0") != "0":
        return "2048"
    return "0"


def profile_args(row: dict[str, str], repeats: int, warmup: int) -> list[str]:
    q = nonempty(row, "queue")
    workload = nonempty(row, "workload")
    args = [
        "--queue", q,
        "--workload", workload,
        "--blocks", row_int(row, "blocks", "64"),
        "--threads", row_int(row, "threads_per_block", "256"),
        "--ops", row_int(row, "ops_per_thread", "256"),
        "--capacity", row_int(row, "capacity", "32768"),
        "--shards", row_int(row, "shards", "1"),
        "--shard-mode", nonempty(row, "shard_mode") or "global",
        "--batch-size", derived_batch_size(row),
        "--producer-pct", row_int(row, "producer_pct", "50"),
        "--payload-words", row_int(row, "payload_words", "0"),
        "--compute-iters", row_int(row, "compute_iters", "0"),
        "--bank-stride", row_int(row, "bank_stride", "0"),
        "--bank-words", derived_bank_words(row),
        "--extra-shmem-bytes", row_int(row, "extra_shmem_bytes", "0"),
        "--repeats", str(repeats),
        "--warmup", str(warmup),
    ]
    if q == "glfq":
        args += ["--probe-patience", "2048"]
    elif q == "gwfq":
        args += ["--enq-patience", "4096", "--deq-patience", "16384"]
    return args


def profile_valid(row: dict[str, str]) -> bool:
    aspect = nonempty(row, "aspect").split("_alt", 1)[0]
    q = nonempty(row, "queue")
    if aspect == "cas_metadata_pressure" and q not in CAS_METADATA_QUEUES:
        print(
            f"Skipping stale CAS selector row: {nonempty(row, 'aspect')} uses {q}. "
            "Regenerate selector_recommendations.csv with scripts/analyze_results.py.",
            file=sys.stderr,
        )
        return False
    return True


def load_rows(path: Path, include_alt: bool, aspects: set[str], limit: int | None) -> list[dict[str, str]]:
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    selected: list[dict[str, str]] = []
    seen_base_aspects: set[str] = set()
    for row in rows:
        aspect = nonempty(row, "aspect")
        base_aspect = aspect.split("_alt", 1)[0]
        if aspects and base_aspect not in aspects and aspect not in aspects:
            continue
        if not profile_valid(row):
            continue
        if not include_alt:
            if base_aspect in seen_base_aspects:
                continue
            seen_base_aspects.add(base_aspect)
        selected.append(row)
        if limit is not None and len(selected) >= limit:
            break
    return selected


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("selector_csv", help="results/<gpu>/analysis/<run>/selector_recommendations.csv")
    ap.add_argument("--backend", default="cuda", choices=["cuda", "hip", "nvidia", "amd"])
    ap.add_argument("--bin", default=None, help="QueueStress binary path")
    ap.add_argument("--result-bucket", default=None, help="results/<bucket>/... output bucket")
    ap.add_argument("--gpu-name", default=None, help="detected GPU label override")
    ap.add_argument("--profile-script", default=None, help="override profiler script path")
    ap.add_argument("--include-alt", action="store_true", help="also profile _alt rows")
    ap.add_argument("--aspect", action="append", default=[], help="aspect to profile; may repeat")
    ap.add_argument("--limit", type=int, default=None, help="maximum rows to profile after filtering")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="print commands without running profilers")
    args = ap.parse_args()

    selector = Path(args.selector_csv)
    backend = normalize_backend(args.backend)
    script = Path(args.profile_script) if args.profile_script else Path("scripts/profile_nvidia.sh" if backend == "cuda" else "scripts/profile_amd.sh")
    rows = load_rows(selector, args.include_alt, set(args.aspect), args.limit)
    if not rows:
        print("No selector rows matched.", file=sys.stderr)
        return 1

    env = os.environ.copy()
    env["GQS_BACKEND"] = backend
    if args.bin:
        env["GQS_BIN"] = args.bin
    if args.result_bucket:
        env["GQS_RESULT_BUCKET"] = args.result_bucket
    if args.gpu_name:
        env["GQS_GPU_NAME"] = args.gpu_name

    for row in rows:
        aspect = nonempty(row, "aspect")
        q = nonempty(row, "queue")
        workload = nonempty(row, "workload")
        cmd = [str(script)] + profile_args(row, args.repeats, args.warmup)
        print(f"\n## {aspect}: {q}/{workload}")
        print(shlex.join(cmd))
        if not args.dry_run:
            subprocess.run(cmd, check=True, env=env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
