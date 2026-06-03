#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

usage() {
  cat >&2 <<'EOF'
Usage: scripts/compare_gpus.sh <queue_stress.csv>... [compare_gpus.py options]

Example:
  scripts/compare_gpus.sh \
    results/h100/csv/<run>.csv \
    results/a100/csv/<run>.csv \
    results/mi210/csv/<run>.csv \
    --outdir results/cross_gpu
EOF
}

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
  usage
  exit 0
fi

gqs_setup_python_env
PYTHON="$(gqs_python)"
exec "$PYTHON" "$SCRIPT_DIR/compare_gpus.py" "$@"
