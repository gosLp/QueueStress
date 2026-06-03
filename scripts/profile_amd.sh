#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$SCRIPT_DIR/common.sh"

BACKEND="${GQS_BACKEND:-hip}"
BIN="$(gqs_default_bin "$BACKEND")"

if [[ ! -x "$BIN" ]]; then
  echo "Executable not found: $BIN" >&2
  exit 1
fi

has_csv_arg() {
  local a
  for a in "$@"; do
    if [[ "$a" == "--csv" ]]; then
      return 0
    fi
  done
  return 1
}

choose_profiler() {
  if [[ -n "${GQS_AMD_PROFILER:-}" ]]; then
    printf '%s\n' "$GQS_AMD_PROFILER"
    return
  fi
  if [[ -n "${ROCPROFILER_COMPUTE:-}" ]]; then
    printf '%s\n' compute
    return
  fi
  if command -v rocprofiler-compute >/dev/null 2>&1 || command -v rocprof-compute >/dev/null 2>&1; then
    printf '%s\n' compute
    return
  fi
  if command -v rocprofv3 >/dev/null 2>&1; then
    printf '%s\n' rocprofv3
    return
  fi
  if command -v rocprofv2 >/dev/null 2>&1; then
    printf '%s\n' rocprofv2
    return
  fi
  printf '%s\n' none
}

write_rocprofv2_metrics() {
  local src="$1"
  local dst="$2"
  awk '
    /^[[:space:]]*#/ || /^[[:space:]]*$/ { next }
    {
      sub(/^[[:space:]]*pmc:[[:space:]]*/, "")
      for (i = 1; i <= NF; ++i) print $i
    }
  ' "$src" > "$dst"
}

write_rocprofv3_metrics() {
  local src="$1"
  local dst="$2"
  local skipped="${dst%.txt}_skipped.txt"
  : > "$dst"
  : > "$skipped"
  while IFS= read -r raw_line; do
    [[ "$raw_line" =~ ^[[:space:]]*pmc: ]] || continue
    if command -v rocprofv3-avail >/dev/null 2>&1; then
      local line="${raw_line#*pmc:}"
      # shellcheck disable=SC2206
      local counters=($line)
      if rocprofv3-avail pmc-check "${counters[@]}" >/dev/null 2>>"$skipped"; then
        echo "$raw_line" >> "$dst"
      else
        echo "skipped unsupported group: $raw_line" >> "$skipped"
      fi
    else
      echo "$raw_line" >> "$dst"
    fi
  done < "$src"
  if [[ -s "$skipped" ]]; then
    echo "Some AMD PMC groups were skipped; see $skipped" >&2
  fi
}

NAME="$(gqs_run_id queue_stress)"
PROF_KIND="$(choose_profiler)"

case "$PROF_KIND" in
  compute)
    OUTDIR="$(gqs_results_base "$BACKEND")/rocprofiler_compute"
    ;;
  rocprofv3)
    OUTDIR="$(gqs_results_base "$BACKEND")/rocprofv3"
    ;;
  rocprofv2)
    OUTDIR="$(gqs_results_base "$BACKEND")/rocprofv2"
    ;;
  *)
    echo "No AMD profiler found. Load ROCm profiling tools or set GQS_AMD_PROFILER=rocprofv3|rocprofv2|compute." >&2
    echo "Detected neither rocprofiler-compute/rocprof-compute, rocprofv3, nor rocprofv2." >&2
    exit 1
    ;;
esac
mkdir -p "$OUTDIR"

ARGS=(--aspect l2_atomic --repeats 1 --warmup 0 --ops 128 --probe-patience 2048 --threads 256 --csv "$OUTDIR/${NAME}_software.csv")
if [[ $# -gt 0 ]]; then
  ARGS=("$@")
fi
if ! has_csv_arg "${ARGS[@]}"; then
  ARGS+=(--csv "$OUTDIR/${NAME}_software.csv")
fi

METRICS_FILE="${GQS_AMD_METRICS_FILE:-$ROOT_DIR/profiles/amd_rocprof_metrics.txt}"
KERNEL_REGEX="${GQS_AMD_KERNEL_REGEX:-queue_stress_kernel}"

echo "AMD profiler: $PROF_KIND"
echo "Binary:       $BIN"
echo "Output dir:   $OUTDIR"
echo "Software CSV: $OUTDIR/${NAME}_software.csv"

case "$PROF_KIND" in
  compute)
    PROF="${ROCPROFILER_COMPUTE:-}"
    if [[ -z "$PROF" ]]; then
      PROF="$(command -v rocprofiler-compute || command -v rocprof-compute || true)"
    fi
    "$PROF" profile -n "$NAME" --path "$OUTDIR" -- "$BIN" "${ARGS[@]}"
    echo "ROCm Compute Profiler output directory: $OUTDIR/$NAME"
    ;;

  rocprofv3)
    if [[ ! -f "$METRICS_FILE" ]]; then
      echo "AMD metrics file not found: $METRICS_FILE" >&2
      exit 1
    fi
    V3_METRICS="$OUTDIR/${NAME}_rocprofv3_metrics.txt"
    write_rocprofv3_metrics "$METRICS_FILE" "$V3_METRICS"
    if [[ ! -s "$V3_METRICS" ]]; then
      echo "No pmc: groups found in AMD metrics file: $METRICS_FILE" >&2
      exit 1
    fi
    # rocprofv3 accepts an input file with one pmc: group per pass and writes
    # pass-specific counter_collection.csv files under the output directory.
    rocprofv3 \
      -i "$V3_METRICS" \
      --kernel-include-regex "$KERNEL_REGEX" \
      --output-format csv \
      -d "$OUTDIR/$NAME" \
      -o "$NAME" \
      -- "$BIN" "${ARGS[@]}"
    echo "rocprofv3 output directory: $OUTDIR/$NAME"
    echo "Metrics file:              $V3_METRICS"
    ;;

  rocprofv2)
    if [[ ! -f "$METRICS_FILE" ]]; then
      echo "AMD metrics file not found: $METRICS_FILE" >&2
      exit 1
    fi
    V2_METRICS="$OUTDIR/${NAME}_rocprofv2_metrics.txt"
    write_rocprofv2_metrics "$METRICS_FILE" "$V2_METRICS"
    mkdir -p "$OUTDIR/$NAME"
    rocprofv2 \
      -i "$V2_METRICS" \
      --plugin file \
      -d "$OUTDIR/$NAME" \
      -o "$NAME" \
      "$BIN" "${ARGS[@]}"
    echo "rocprofv2 output directory: $OUTDIR/$NAME"
    echo "Metrics file:             $V2_METRICS"
    ;;
esac
