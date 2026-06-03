#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

BACKEND="$(gqs_infer_backend)"
BIN="$(gqs_default_bin "$BACKEND")"
OUTDIR="$(gqs_results_base "$BACKEND")"
THREADS="${GQS_THREADS:-128}"
TIMEOUT="${GQS_CASE_TIMEOUT:-90}"
RUN_ID="$(gqs_run_id smoke)"
CSV_DIR="$OUTDIR/csv"
LOG_DIR="$OUTDIR/logs"
mkdir -p "$CSV_DIR" "$LOG_DIR"
OUT="$CSV_DIR/$RUN_ID.csv"
LOG="$LOG_DIR/$RUN_ID.log"

if [[ ! -x "$BIN" ]]; then
  echo "Executable not found: $BIN" >&2
  exit 1
fi

run_one() {
  local q="$1"
  local extra=()
  case "$q" in
    glfq) extra+=(--probe-patience 1024 --capacity 4096) ;;
    gwfq) extra+=(--enq-patience 2048 --deq-patience 4096 --capacity 4096) ;;
    *) extra+=(--capacity 4096) ;;
  esac
  echo "smoke queue=$q" | tee -a "$LOG"
  if command -v timeout >/dev/null 2>&1; then
    timeout "${TIMEOUT}"s "$BIN" --queue "$q" --workload pingpong --threads "$THREADS" \
      --ops 16 --repeats 1 --warmup 0 --append --no-header --csv "$OUT" "${extra[@]}" >>"$LOG" 2>&1 || {
        echo "FAILED/TIMEOUT queue=$q" | tee -a "$LOG"
        return 0
      }
  else
    "$BIN" --queue "$q" --workload pingpong --threads "$THREADS" \
      --ops 16 --repeats 1 --warmup 0 --append --no-header --csv "$OUT" "${extra[@]}" >>"$LOG" 2>&1 || {
        echo "FAILED queue=$q" | tee -a "$LOG"
        return 0
      }
  fi
}

echo "Result bucket: $(gqs_result_bucket "$BACKEND")" | tee "$LOG"
echo "Detected GPU: $(gqs_gpu_slug "$BACKEND")" | tee -a "$LOG"
echo "Binary: $BIN" | tee -a "$LOG"
"$BIN" --only-stream --stream-elements 1048576 --threads "$THREADS" --repeats 1 --warmup 0 --csv "$OUT" >>"$LOG" 2>&1
for q in bwd bq glfq gwfq sfq; do run_one "$q"; done

echo "Smoke CSV: $OUT" | tee -a "$LOG"
echo "Smoke log: $LOG" | tee -a "$LOG"
