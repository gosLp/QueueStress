#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

usage() {
  cat >&2 <<'EOF'
Usage: scripts/replot_results.sh <csv-or-analysis-dir> [plot_results.py options]

Examples:
  scripts/replot_results.sh results/amd_instinct_mi210/csv/queue_stress_illyad_20260602_212303.csv
  scripts/replot_results.sh results/amd_instinct_mi210/analysis/queue_stress_illyad_20260602_212303
  GQS_PYTHON=stress/bin/python scripts/replot_results.sh results/h100/csv/<run>.csv
EOF
}

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
  usage
  exit 0
fi

gqs_setup_python_env
PYTHON="$(gqs_python)"
exec "$PYTHON" "$SCRIPT_DIR/plot_results.py" "$@"
