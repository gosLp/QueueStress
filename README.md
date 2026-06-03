# GPUQueueStress / QueueStress

GPUQueueStress is a research harness for the IISWC-style question:

> Can concurrent GPU queues act as controlled, repeatable stressors for GPU subsystems that STREAM/BabelStream do not target?

This is **not** a queue-throughput leaderboard. The goal is to treat queue/workload combinations as microarchitectural probes for dynamic-concurrency behavior: global metadata contention, L2/atomic pressure, ticket/spin behavior, boundary full/empty pressure, queue-fed compute, occupancy sensitivity, sharding/locality, per-block fairness, and fixed shared-memory/LDS bank-conflict probes.

STREAM/BabelStream remain the right baseline for sustained streaming memory bandwidth. QueueStress complements them by probing synchronization-heavy and dynamic producer/consumer behavior.

## Current valid queues

| Queue | Intended role in this harness |
|---|---|
| `bwd` | Wrapped around the uploaded Broker Queue `enqueue_bwd/dequeue_bwd` path by default. Low-overhead FAA/count/ticket baseline; good for queue-fed compute, sharding, scheduling, and bank-probe throughput. |
| `bq` | Wrapped around the uploaded linearizable Broker Queue path by default. Useful for ordering/linearization overhead and controlled boundary full/empty behavior. |
| `glfq` | Wrapped around the uploaded/tested `fast_queue_gpu` implementation by default. High-throughput global lock-free queue; strong candidate for CAS/metadata pressure and queue-fed compute. Use `EXTRA_FLAGS="-DGQS_USE_INTERNAL_GLFQ=1"` only for the internal bounded CAS-ring stressor. |
| `gwfq` | Wrapped around the uploaded wait-free GPU queue by default. Useful for FAA/ticket, slow-path/helping, and progress-sensitivity studies. Use `EXTRA_FLAGS="-DGQS_USE_INTERNAL_GWFQ=1"` only for the old bounded ticket stressor. |
| `sfq` | Internal Scalable-FIFO-style nonblocking ticket ring. Included as a phase/CAS/failure-behavior probe; treat low-success configurations as failure-storm stressors, not normal throughput results. Do not present this as the uploaded `sfqueue_hip` implementation until that external implementation is wrapped into the generic harness. |

Unsupported/broken queues are excluded from the default build and all sweeps. The source files you uploaded are preserved under `external/user_queues/` for reference.

Default external queue capacities are compile-time constants: `GQS_BROKER_CAPACITY=32768`, `FQ_N=32768`, and `GQS_GWFQ_CAPACITY=16384`. Runtime `--capacity` is still honored by internal fallback queues and payload sizing, but external queue rows report the effective compiled capacity in the CSV. External GWFQ also has a fixed default participant table of `2^14 - 1 = 16383` threads, so the harness and sweep script cap GWFQ launches below that limit.

## Build

### NVIDIA CUDA

```bash
make cuda CUDA_ARCH=80 GPU_NAME=a100    # build/cuda_a100_sm80
make cuda CUDA_ARCH=90 GPU_NAME=h100    # build/cuda_h100_sm90
make cuda CUDA_ARCH=90 GPU_NAME=gh200   # build/cuda_gh200_sm90
make cuda CUDA_ARCH=89 GPU_NAME=l40s    # build/cuda_l40s_sm89
```

### AMD HIP / ROCm

```bash
make hip HIP_ARCH=gfx90a GPU_NAME=mi210   # build/hip_mi210_gfx90a
make hip HIP_ARCH=gfx942 GPU_NAME=mi300   # build/hip_mi300_gfx942
```

Each build lives in its own directory, so moving between GPUs does not require
`make clean`. To run a specific binary, either pass `GQS_BIN` or set the matching
build tag:

```bash
GQS_BIN=build/cuda_h100_sm90/gpu_queue_stress_cuda scripts/run_sweep.sh
GQS_BUILD_TAG=cuda_h100_sm90 scripts/run_sweep.sh
```

Optional: shrink the external GLFQ ring for quick contention bring-up:

```bash
make clean
make cuda CUDA_ARCH=90 EXTRA_FLAGS="-DFQ_N=4096"
```

Optional: rebuild with smaller external Broker/GWFQ capacities for boundary-pressure bring-up:

```bash
make cuda CUDA_ARCH=80 EXTRA_FLAGS="-DGQS_BROKER_CAPACITY=4096 -DGQS_GWFQ_CAPACITY=4096 -DGQS_GWFQ_THRIDX_BITS=12"
```

When changing `GQS_GWFQ_THRIDX_BITS`, set the matching sweep cap as well, for example `GQS_GWFQ_MAX_THREADS=4095 scripts/run_sweep.sh`.

## First run

```bash
scripts/smoke_test.sh
```

Then run the fixed-work paper sweep:

```bash
scripts/run_sweep.sh
```

The sweep now:

1. Excludes unsupported queues.
2. Uses fixed blocks/threads/ops for queue-to-queue comparisons.
3. Runs queue/workload cases one process at a time with a timeout.
4. Runs memory-payload, boundary-skew, sharding, and occupancy/scheduler sweeps.
5. Automatically writes analysis CSVs and plots.

Outputs:

```text
results/<gpu>/csv/<run>.csv
results/<gpu>/logs/<run>.log
results/<gpu>/analysis/<run>/summary_by_config.csv
results/<gpu>/analysis/<run>/selector_recommendations.csv
results/<gpu>/analysis/<run>/paper_takeaways.md
results/<gpu>/plots/<run>/*.png
results/<gpu>/plots/<run>/*.pdf
```

The GPU bucket is detected from `GQS_GPU_NAME`, `nvidia-smi`, ROCm tooling, or
the hostname fallback. Override it explicitly when running on shared systems:

```bash
GQS_GPU_NAME=h100 GQS_BUILD_TAG=cuda_h100_sm90 scripts/run_sweep.sh
GQS_GPU_NAME=mi210 GQS_BUILD_TAG=hip_mi210_gfx90a GQS_BACKEND=hip scripts/run_sweep.sh
```

For mixed-GPU nodes, you can force only the results folder without changing the
detected GPU label:

```bash
scripts/run_sweep.sh --backend hip --bin build/hip_gfx90a/gpu_queue_stress_hip --result-bucket mi210
```

This writes to `results/mi210/...`. Environment equivalents are also supported:

```bash
GQS_BACKEND=hip GQS_BIN=build/hip_gfx90a/gpu_queue_stress_hip GQS_RESULT_BUCKET=mi210 scripts/run_sweep.sh
```

If only one binary exists under `build/`, `scripts/run_sweep.sh` infers the
backend from that binary. For HIP runs, the scripts prefer ROCm GPU detection and
fall back to the HIP build tag, for example `results/hip_gfx90a`, instead of
using `nvidia-smi`.

You can reduce or expand the sweep with environment variables:

```bash
GQS_REPEATS=5 GQS_BLOCKS=128 GQS_OPS=256 scripts/run_sweep.sh
GQS_REPEATS=1 GQS_BLOCKS=32  GQS_OPS=64  scripts/run_sweep.sh   # quick debug
```

## Aspect presets

```bash
BIN=build/cuda_h100_sm90/gpu_queue_stress_cuda
GPU=h100
mkdir -p "results/$GPU/csv"

"$BIN" --list-recommendations
```

Useful one-off runs:

```bash
# Queue-mediated memory traffic, normalized later against STREAM/BabelStream
"$BIN" --aspect memory_bw --repeats 5 --csv "results/$GPU/csv/memory_bw.csv"

# CAS/global metadata pressure
"$BIN" --aspect l2_atomic --ops 128 --probe-patience 2048 --repeats 5 --csv "results/$GPU/csv/l2_atomic.csv"

# FAA/ticket/spin pressure
"$BIN" --aspect faa_ticket --ops 128 --enq-patience 4096 --deq-patience 16384 --repeats 5 --csv "results/$GPU/csv/faa_ticket.csv"

# Full/empty boundary behavior. External Broker capacity is compile-time;
# rebuild with EXTRA_FLAGS="-DGQS_BROKER_CAPACITY=1024" for a tiny-ring run.
"$BIN" --aspect boundary --repeats 5 --csv "results/$GPU/csv/boundary.csv"

# Queue-fed compute/SM-CU pressure
"$BIN" --aspect sm_compute --repeats 5 --csv "results/$GPU/csv/sm_compute.csv"

# Fixed shared-memory/LDS bank-probe attached to queue operations
"$BIN" --aspect bank_conflict --repeats 5 --csv "results/$GPU/csv/bank.csv"
```

## Analysis and plotting

Analyze any raw CSV:

```bash
python3 scripts/analyze_results.py results/h100/csv/<run>.csv --outdir results/h100/analysis/<run>
```

Generate publication-style plots:

```bash
scripts/replot_results.sh results/h100/csv/<run>.csv
```

The replot wrapper uses `stress/bin/python` when available and infers:

```text
results/<gpu>/analysis/<run>
results/<gpu>/plots/<run>
```

You can also replot directly from an existing analysis directory:

```bash
scripts/replot_results.sh results/h100/analysis/<run>
```

Combine multiple GPUs after you have one CSV per device:

```bash
scripts/compare_gpus.sh \
  results/gh200/csv/<run>.csv \
  results/a100/csv/<run>.csv \
  results/mi210/csv/<run>.csv \
  --outdir results/cross_gpu
```

After hardware-counter validation exists for multiple GPUs, make one compact
software-vs-hardware validation figure:

```bash
scripts/compare_profile_validations.sh \
  results/h100/profile_validation/profile_validation_joined.csv \
  results/a100/profile_validation/profile_validation_joined.csv \
  results/mi210/profile_validation/profile_validation_joined.csv \
  --outdir results/cross_gpu/profile_validation
```

Generated figures include:

- `memory_vs_stream`: queue-mediated payload bandwidth and percent of STREAM-style baseline.
- `stress_signature_heatmap`: normalized software pressure signature for each queue/workload.
- `selector_candidates`: best candidate queue/workload per target aspect.
- `cross_gpu_selector_heatmap`: selected queue/workload by GPU and subsystem aspect.
- `cross_gpu_profile_validation_alignment`: software selector signal vs. profiled
  hardware counter for memory, CAS/atomic metadata, SM issue, and shared/LDS bank pressure.
- `boundary_vs_cas`: boundary pressure vs. CAS metadata pressure.
- `occupancy_sensitivity`: throughput sensitivity to threads/block and dynamic shared memory.
- `sharding_scaling`: global contention vs. queue sharding/locality.

## New software-side metrics

The binary emits raw counts plus derived columns:

| Metric | Meaning |
|---|---|
| `success_rate`, `fail_rate` | Progress quality. High stress with near-zero success is flagged as a failure-storm, not a clean benchmark. |
| `full_rate`, `empty_rate`, `boundary_rate` | Controlled boundary-condition pressure. |
| `cas_per_attempt`, `cas_fail_per_attempt` | Software-side CAS marker pressure. Broker BQ/BWD are not counted as CAS; validate all final L2/atomic claims with hardware counters. |
| `spin_per_attempt`, `spin_per_success` | Ticket/slot-wait pressure. |
| `payload_bytes`, `estimated_payload_gib_s`, `stream_norm` | Queue-mediated memory traffic and normalization to STREAM/BabelStream. |
| `shared_ops_per_attempt`, `shared_mops_s` | Fixed shared-memory/LDS probe volume. Validate with bank-conflict counters. |
| `block_success_cv`, `block_success_gini` | Per-block work-distribution fairness/imbalance. |
| `kernel_ms_cv` | Runtime stability across repeats, computed by the analyzer. |

## Hardware-counter validation

The software selector proposes candidates. Paper claims require hardware counters.

Automate profiling the top selector row for each aspect:

```bash
python3 scripts/profile_selectors.py \
  results/h100/analysis/<run>/selector_recommendations.csv \
  --backend cuda \
  --bin build/cuda_h100_sm90/gpu_queue_stress_cuda \
  --result-bucket h100
```

Use `--dry-run` to preview commands, `--aspect <name>` to profile one aspect,
and `--include-alt` only when you want nearby alternatives/control cases.

Join the resulting profiler software rows with Nsight raw counters:

```bash
scripts/validate_profiles.sh \
  results/h100/ncu \
  --selector-csv results/h100/analysis/<run>/selector_recommendations.csv \
  --sweep-csv results/h100/csv/<run>.csv
```

### NVIDIA

```bash
scripts/profile_nvidia.sh --aspect l2_atomic --repeats 1 --warmup 0 --ops 128 --probe-patience 2048
```

`profiles/nvidia_metrics.txt` contains a focused metric list for SM active, occupancy/eligible warps, DRAM throughput, L2 throughput, global load/store bytes, shared-memory bank conflicts, branch behavior, and stall reasons.

### AMD

```bash
scripts/profile_amd.sh --aspect l2_atomic --repeats 1 --warmup 0 --ops 128 --probe-patience 2048
```

Use ROCm Compute Profiler/rocprofiler-compute output to validate CU active, L2/TCC, memory, LDS, and wavefront behavior.

## BabelStream baseline

Run official BabelStream separately and keep Copy/Triad numbers as the streaming-memory reference:

```bash
BACKEND=cuda scripts/run_babelstream.sh
BACKEND=hip  scripts/run_babelstream.sh
```

The built-in stream option is only a quick sanity check:

```bash
"$BIN" --only-stream --repeats 5 --csv "results/$GPU/csv/stream_sanity.csv"
```

## Paper framing

The strongest paper is not “which queue is fastest?” It is:

> Queue/workload combinations form a compact benchmark family for dynamic GPU execution behavior. STREAM/BabelStream measure streaming memory bandwidth; QueueStress exposes synchronization-heavy behavior: L2/atomics, ticket/spin progress, producer/consumer boundary pressure, queue-fed compute, occupancy sensitivity, sharding/locality, and fairness.

See `docs/paper_plan.md` and `docs/metric_dictionary.md` for the paper plan and metric definitions.
