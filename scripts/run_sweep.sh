#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

usage() {
  cat >&2 <<'EOF'
Usage: scripts/run_sweep.sh [options]

Options:
  --result-bucket NAME   Write to results/NAME/... after slug normalization.
  --results-dir DIR      Write directly to DIR/... instead of results/<bucket>/...
  --results-root DIR     Use DIR/<bucket>/... instead of results/<bucket>/...
  --gpu-name NAME        Set detected GPU label for this run.
  --backend cuda|hip     Select backend.
  --bin PATH             Select binary.
  -h, --help             Show this help.

Environment equivalents:
  GQS_RESULT_BUCKET, GQS_RESULTS_DIR, GQS_RESULTS_ROOT, GQS_GPU_NAME,
  GQS_BACKEND, GQS_BIN
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --result-bucket|--bucket)
      [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2; exit 2; }
      export GQS_RESULT_BUCKET="$2"
      shift 2
      ;;
    --results-dir)
      [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2; exit 2; }
      export GQS_RESULTS_DIR="$2"
      shift 2
      ;;
    --results-root)
      [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2; exit 2; }
      export GQS_RESULTS_ROOT="$2"
      shift 2
      ;;
    --gpu-name)
      [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2; exit 2; }
      export GQS_GPU_NAME="$2"
      shift 2
      ;;
    --backend)
      [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2; exit 2; }
      export GQS_BACKEND="$2"
      shift 2
      ;;
    --bin)
      [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2; exit 2; }
      export GQS_BIN="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown run_sweep option: $1" >&2
      usage
      exit 2
      ;;
  esac
done

BACKEND="$(gqs_infer_backend)"
BIN="$(gqs_default_bin "$BACKEND")"
OUTDIR="$(gqs_results_base "$BACKEND")"
PYTHON="$(gqs_python)"
REPEATS="${GQS_REPEATS:-3}"
WARMUP="${GQS_WARMUP:-1}"
THREADS="${GQS_THREADS:-256}"
BLOCKS="${GQS_BLOCKS:-64}"
OPS="${GQS_OPS:-256}"
CAPACITY="${GQS_CAPACITY:-32768}"
CASE_TIMEOUT="${GQS_CASE_TIMEOUT:-180}"
GWFQ_MAX_THREADS="${GQS_GWFQ_MAX_THREADS:-16383}"
RUN_ID="$(gqs_run_id queue_stress)"
CSV_DIR="$OUTDIR/csv"
LOG_DIR="$OUTDIR/logs"
ANALYSIS_DIR="$OUTDIR/analysis/$RUN_ID"
PLOTS_DIR="$OUTDIR/plots/$RUN_ID"
mkdir -p "$CSV_DIR" "$LOG_DIR" "$ANALYSIS_DIR" "$PLOTS_DIR"
OUT="$CSV_DIR/$RUN_ID.csv"
LOG="$LOG_DIR/$RUN_ID.log"

if [[ ! -x "$BIN" ]]; then
  echo "Executable not found: $BIN" >&2
  echo "Build first, e.g. make cuda CUDA_ARCH=80 GPU_NAME=a100 or make hip HIP_ARCH=gfx90a GPU_NAME=mi210" >&2
  echo "Or pass GQS_BIN=/path/to/gpu_queue_stress_<backend>." >&2
  exit 1
fi

run_case() {
  local label="$1"; shift
  echo "== $label ==" | tee -a "$LOG"
  if command -v timeout >/dev/null 2>&1; then
    if ! timeout "${CASE_TIMEOUT}"s "$BIN" "$@" >>"$LOG" 2>&1; then
      echo "!! skipped/timeout: $label" | tee -a "$LOG"
      return 0
    fi
  else
    if ! "$BIN" "$@" >>"$LOG" 2>&1; then
      echo "!! failed: $label" | tee -a "$LOG"
      return 0
    fi
  fi
}

run_csv_case() {
  local label="$1"; shift
  run_case "$label" "$@" --append --no-header --csv "$OUT"
}

blocks_for_queue() {
  local q="$1"
  local threads="$2"
  if [[ "$q" == "gwfq" ]]; then
    local blocks=$((GWFQ_MAX_THREADS / threads))
    (( blocks < 1 )) && blocks=1
    (( blocks > BLOCKS )) && blocks="$BLOCKS"
    echo "$blocks"
  else
    echo "$BLOCKS"
  fi
}

queues=(bwd bq glfq gwfq sfq)
workloads=(mixed pingpong boundary memory compute bank)

echo "Result bucket: $(gqs_result_bucket "$BACKEND")" | tee "$LOG"
echo "Detected GPU: $(gqs_gpu_slug "$BACKEND")" | tee -a "$LOG"
echo "Binary: $BIN" | tee -a "$LOG"
echo "Writing $OUT" | tee -a "$LOG"
"$BIN" --only-stream --threads "$THREADS" --repeats "$REPEATS" --warmup "$WARMUP" --csv "$OUT" >>"$LOG" 2>&1
run_csv_case "transfer baseline" --only-transfer --repeats "$REPEATS" --warmup "$WARMUP"

# Fixed-work queue/workload matrix. Queues use the same blocks, threads, and ops
# except external GWFQ, which is capped below its compiled thread-record limit.
for workload in "${workloads[@]}"; do
  for q in "${queues[@]}"; do
    extra=()
    q_blocks="$(blocks_for_queue "$q" "$THREADS")"
    case "$q" in
      glfq) extra+=(--probe-patience 2048) ;;
      gwfq) extra+=(--enq-patience 4096 --deq-patience 16384) ;;
    esac
    case "$workload" in
      memory)   extra+=(--payload-words 16 --batch-size 4) ;;
      compute)  extra+=(--compute-iters 512) ;;
      bank)     extra+=(--bank-stride 32 --bank-words 2048) ;;
      boundary) extra+=(--capacity 1024 --producer-pct 90) ;;
    esac
    run_csv_case "queue=$q workload=$workload" --queue "$q" --workload "$workload" \
      --blocks "$q_blocks" --threads "$THREADS" --ops "$OPS" --capacity "$CAPACITY" \
      --repeats "$REPEATS" --warmup "$WARMUP" "${extra[@]}"
  done
done

# Queue-mediated memory sweep: payload size moves from metadata-dominated to
# payload-traffic-dominated. This is normalized against STREAM in analysis.
for payload in 1 4 16 64; do
  for q in bwd bq glfq gwfq; do
    extra=()
    q_blocks="$(blocks_for_queue "$q" "$THREADS")"
    [[ "$q" == "glfq" ]] && extra+=(--probe-patience 2048)
    [[ "$q" == "gwfq" ]] && extra+=(--enq-patience 4096 --deq-patience 16384)
    run_csv_case "memory_payload q=$q payload=$payload" --queue "$q" --workload memory \
      --blocks "$q_blocks" --threads "$THREADS" --ops "$OPS" --capacity "$CAPACITY" \
      --repeats "$REPEATS" --warmup "$WARMUP" --payload-words "$payload" --batch-size 4 "${extra[@]}"
  done
done

# Boundary sweep: producer/consumer skew controls full-vs-empty pressure.
for pct in 10 30 50 70 90; do
  for q in bwd bq glfq gwfq; do
    extra=()
    q_blocks="$(blocks_for_queue "$q" "$THREADS")"
    [[ "$q" == "glfq" ]] && extra+=(--probe-patience 2048)
    [[ "$q" == "gwfq" ]] && extra+=(--enq-patience 4096 --deq-patience 16384)
    run_csv_case "boundary q=$q producer=$pct" --queue "$q" --workload boundary \
      --blocks "$q_blocks" --threads "$THREADS" --ops "$OPS" --capacity "$CAPACITY" \
      --repeats "$REPEATS" --warmup "$WARMUP" --capacity 1024 --producer-pct "$pct" "${extra[@]}"
  done
done

# Sharding sweep: separates global contention from per-block/local queues.
for shards in 1 2 4 8 16; do
  for mode in global block random; do
    for q in bwd bq glfq gwfq; do
      extra=()
      q_blocks="$(blocks_for_queue "$q" "$THREADS")"
      [[ "$q" == "glfq" ]] && extra+=(--probe-patience 2048)
      [[ "$q" == "gwfq" ]] && extra+=(--enq-patience 4096 --deq-patience 16384)
      run_csv_case "shard q=$q shards=$shards mode=$mode" --queue "$q" --workload mixed \
        --blocks "$q_blocks" --threads "$THREADS" --ops "$OPS" --capacity "$CAPACITY" \
        --repeats "$REPEATS" --warmup "$WARMUP" --shards "$shards" --shard-mode "$mode" "${extra[@]}"
    done
  done
done

# Occupancy/scheduler sensitivity. Use BWD and GLFQ as low-overhead and CAS-heavy
# representatives, respectively.
for q in bwd glfq gwfq; do
  for t in 64 128 256 512; do
    for shmem in 0 16384 32768 49152; do
      extra=()
      q_blocks="$(blocks_for_queue "$q" "$t")"
      [[ "$q" == "glfq" ]] && extra+=(--probe-patience 2048)
      [[ "$q" == "gwfq" ]] && extra+=(--enq-patience 4096 --deq-patience 16384)
      run_csv_case "occupancy q=$q threads=$t shmem=$shmem" --queue "$q" --workload pingpong \
        --blocks "$q_blocks" --threads "$t" --ops "$OPS" --capacity "$CAPACITY" \
        --extra-shmem-bytes "$shmem" --repeats "$REPEATS" --warmup "$WARMUP" "${extra[@]}"
    done
  done
done

"$PYTHON" scripts/analyze_results.py "$OUT" --outdir "$ANALYSIS_DIR" | tee -a "$LOG" || true
"$PYTHON" scripts/plot_results.py "$OUT" --analysis-dir "$ANALYSIS_DIR" --outdir "$PLOTS_DIR" | tee -a "$LOG" || true

echo "Done: $OUT" | tee -a "$LOG"
echo "Log:  $LOG" | tee -a "$LOG"
echo "Analysis: $ANALYSIS_DIR" | tee -a "$LOG"
echo "Plots:    $PLOTS_DIR" | tee -a "$LOG"
