#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

usage() {
  cat >&2 <<'EOF'
Usage: scripts/validate_profiles.sh <profile-dir> [validate_profiles.py options]

Example:
  scripts/validate_profiles.sh results/h100/ncu \
    --selector-csv results/h100/analysis/<run>/selector_recommendations.csv \
    --sweep-csv results/h100/csv/<run>.csv
EOF
}

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
  usage
  exit 0
fi

gqs_setup_python_env
PYTHON="$(gqs_python)"
exec "$PYTHON" "$SCRIPT_DIR/validate_profiles.py" "$@"
