#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

BACKEND="${GQS_BACKEND:-cuda}"
BIN="$(gqs_default_bin "$BACKEND")"
OUTDIR="$(gqs_results_base "$BACKEND")/ncu"
mkdir -p "$OUTDIR"

if ! command -v ncu >/dev/null 2>&1; then
  echo "ncu not found. Load/install NVIDIA Nsight Compute first." >&2
  exit 1
fi

if [[ ! -x "$BIN" ]]; then
  echo "Executable not found: $BIN" >&2
  exit 1
fi

NAME="$(gqs_run_id ncu)"
REPORT="$OUTDIR/$NAME"

has_csv_arg() {
  local a
  for a in "$@"; do
    if [[ "$a" == "--csv" ]]; then
      return 0
    fi
  done
  return 1
}

# Default is only a seed. For final paper profiling, pass exact --queue/--workload/knobs.
ARGS=(--queue glfq --workload mixed --repeats 1 --warmup 0 --ops 128 --probe-patience 2048 --threads 256 --csv "$OUTDIR/${NAME}_software.csv")
if [[ $# -gt 0 ]]; then
  ARGS=("$@")
fi
if ! has_csv_arg "${ARGS[@]}"; then
  ARGS+=(--csv "$OUTDIR/${NAME}_software.csv")
fi

# Discovery pass: broad, slow, useful for first validation.
ncu \
  --target-processes all \
  --set full \
  --kernel-name regex:queue_stress_kernel \
  -f -o "$REPORT" \
  "$BIN" "${ARGS[@]}"

# Export raw CSV from the saved report.
ncu \
  --import "${REPORT}.ncu-rep" \
  --page raw \
  --csv \
  --log-file "$OUTDIR/${NAME}_raw.csv"

echo "Nsight Compute report: ${REPORT}.ncu-rep"
echo "Raw CSV export:        $OUTDIR/${NAME}_raw.csv"
