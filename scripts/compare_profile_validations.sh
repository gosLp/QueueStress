#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

usage() {
  cat >&2 <<'EOF'
Usage: scripts/compare_profile_validations.sh <profile_validation_joined.csv>... [options]

Example:
  scripts/compare_profile_validations.sh \
    results/h100/profile_validation/profile_validation_joined.csv \
    results/mi210/profile_validation/profile_validation_joined.csv \
    --outdir results/cross_gpu/profile_validation
EOF
}

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
  usage
  exit 0
fi

gqs_setup_python_env
PYTHON="$(gqs_python)"
exec "$PYTHON" "$SCRIPT_DIR/compare_profile_validations.py" "$@"
