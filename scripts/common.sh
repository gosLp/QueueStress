#!/usr/bin/env bash

gqs_slug() {
  local s="${1:-unknown}"
  s="$(printf '%s' "$s" | tr '[:upper:]' '[:lower:]')"
  s="$(printf '%s' "$s" | sed 's/[^a-z0-9._-][^a-z0-9._-]*/_/g; s/^_*//; s/_*$//')"
  if [[ -z "$s" ]]; then s="unknown"; fi
  printf '%s\n' "$s"
}

gqs_infer_backend() {
  if [[ -n "${GQS_BACKEND:-}" ]]; then
    printf '%s\n' "$GQS_BACKEND"
    return
  fi

  if [[ -n "${GQS_BIN:-}" ]]; then
    case "$GQS_BIN" in
      *gpu_queue_stress_hip*|*"/hip"*) printf '%s\n' hip; return ;;
      *gpu_queue_stress_cuda*|*"/cuda"*) printf '%s\n' cuda; return ;;
    esac
  fi

  if [[ -n "${GQS_BUILD_TAG:-}" ]]; then
    case "$GQS_BUILD_TAG" in
      hip*) printf '%s\n' hip; return ;;
      cuda*) printf '%s\n' cuda; return ;;
    esac
  fi

  local hits=()
  while IFS= read -r p; do
    hits+=("$p")
  done < <(find build -type f \( -name gpu_queue_stress_cuda -o -name gpu_queue_stress_hip \) -perm -u+x 2>/dev/null | sort)

  if [[ "${#hits[@]}" -eq 1 ]]; then
    case "${hits[0]}" in
      *gpu_queue_stress_hip) printf '%s\n' hip; return ;;
      *gpu_queue_stress_cuda) printf '%s\n' cuda; return ;;
    esac
  fi

  printf '%s\n' cuda
}

gqs_detect_nvidia_gpu_name() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    return
  fi
  local idx="${CUDA_VISIBLE_DEVICES:-}"
  idx="${idx%%,*}"
  local name=""
  if [[ "$idx" =~ ^[0-9]+$ ]]; then
    name="$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$idx" 2>/dev/null | head -n 1 || true)"
  fi
  if [[ -z "$name" ]]; then
    name="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || true)"
  fi
  if [[ -n "$name" ]]; then
    printf '%s\n' "$name"
  fi
}

gqs_detect_rocm_gpu_name() {
  local name=""
  if command -v rocm-smi >/dev/null 2>&1; then
    name="$(rocm-smi --showproductname 2>/dev/null | awk -F: '/Card series|Card model|GPU/ {gsub(/^[ \t]+|[ \t]+$/, "", $NF); if ($NF != "") {print $NF; exit}}' || true)"
  fi
  if [[ -z "$name" ]] && command -v rocminfo >/dev/null 2>&1; then
    name="$(rocminfo 2>/dev/null | awk -F: '/Marketing Name|Name/ {gsub(/^[ \t]+|[ \t]+$/, "", $NF); if ($NF ~ /AMD|Instinct|MI[0-9]|gfx/) {print $NF; exit}}' || true)"
  fi
  if [[ -n "$name" ]]; then
    printf '%s\n' "$name"
  fi
}

gqs_backend_fallback_name() {
  local backend="${1:-$(gqs_infer_backend)}"
  local exe="gpu_queue_stress_${backend}"
  local bin="${GQS_BIN:-}"
  if [[ -z "$bin" ]]; then
    bin="$(find build -path "*/${exe}" -type f -perm -u+x -printf '%T@ %p\n' 2>/dev/null | sort -nr | awk 'NR == 1 {print $2}' || true)"
  fi
  if [[ -n "$bin" ]]; then
    local d
    d="$(basename "$(dirname "$bin")")"
    if [[ "$d" == "${backend}"* ]]; then
      printf '%s\n' "$d"
      return
    fi
  fi

  if [[ "$backend" == "hip" ]]; then
    if [[ -n "${GQS_BUILD_TAG:-}" ]]; then printf '%s\n' "$GQS_BUILD_TAG"; return; fi
    if [[ -n "${HIP_ARCH:-}" ]]; then printf '%s\n' "hip_${HIP_ARCH}"; return; fi
    printf '%s\n' hip
    return
  fi
  if [[ -n "${GQS_BUILD_TAG:-}" ]]; then printf '%s\n' "$GQS_BUILD_TAG"; return; fi
  if [[ -n "${CUDA_ARCH:-}" ]]; then printf '%s\n' "cuda_sm${CUDA_ARCH}"; return; fi
  printf '%s\n' cuda
}

gqs_detect_gpu_name() {
  local backend="${1:-$(gqs_infer_backend)}"
  if [[ -n "${GQS_GPU_NAME:-}" ]]; then
    printf '%s\n' "$GQS_GPU_NAME"
    return
  fi

  local name=""
  if [[ "$backend" == "hip" ]]; then
    name="$(gqs_detect_rocm_gpu_name || true)"
    if [[ -n "$name" ]]; then
      printf '%s\n' "$name"
      return
    fi
    gqs_backend_fallback_name "$backend"
    return
  elif [[ "$backend" == "cuda" ]]; then
    name="$(gqs_detect_nvidia_gpu_name || true)"
    if [[ -n "$name" ]]; then
      printf '%s\n' "$name"
      return
    fi
    gqs_backend_fallback_name "$backend"
    return
  fi

  name="$(gqs_detect_nvidia_gpu_name || true)"
  if [[ -z "$name" ]]; then
    name="$(gqs_detect_rocm_gpu_name || true)"
  fi
  if [[ -n "$name" ]]; then
    printf '%s\n' "$name"
  else
    hostname
  fi
}

gqs_gpu_slug() {
  local backend="${1:-$(gqs_infer_backend)}"
  if [[ -n "${GQS_GPU_SLUG:-}" ]]; then
    gqs_slug "$GQS_GPU_SLUG"
  else
    gqs_slug "$(gqs_detect_gpu_name "$backend")"
  fi
}

gqs_result_bucket() {
  local backend="${1:-$(gqs_infer_backend)}"
  local bucket="${GQS_RESULT_BUCKET:-${GQS_RESULTS_BUCKET:-${GQS_RESULTS_SUBDIR:-}}}"
  if [[ -n "$bucket" ]]; then
    gqs_slug "$bucket"
  else
    gqs_gpu_slug "$backend"
  fi
}

gqs_results_base() {
  local backend="${1:-$(gqs_infer_backend)}"
  if [[ -n "${GQS_RESULTS_DIR:-}" ]]; then
    printf '%s\n' "$GQS_RESULTS_DIR"
    return
  fi
  local root="${GQS_RESULTS_ROOT:-${GQS_OUTDIR:-results}}"
  printf '%s/%s\n' "$root" "$(gqs_result_bucket "$backend")"
}

gqs_setup_python_env() {
  if [[ -z "${MPLCONFIGDIR:-}" ]]; then
    export MPLCONFIGDIR="${TMPDIR:-/tmp}/gqs_matplotlib_${USER:-user}"
  fi
  mkdir -p "$MPLCONFIGDIR" 2>/dev/null || true
}

gqs_python_has_plot_deps() {
  local py="$1"
  "$py" - <<'PY' >/dev/null 2>&1
import sys
if sys.version_info < (3, 8):
    raise SystemExit(1)
import numpy
import pandas
import matplotlib
PY
}

gqs_python() {
  if [[ -n "${GQS_PYTHON:-}" ]]; then
    printf '%s\n' "$GQS_PYTHON"
    return
  fi

  gqs_setup_python_env

  local candidates=()
  [[ -n "${SCRIPT_DIR:-}" && -x "${SCRIPT_DIR}/../stress/bin/python" ]] && candidates+=("${SCRIPT_DIR}/../stress/bin/python")
  [[ -x "stress/bin/python" ]] && candidates+=("stress/bin/python")
  [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]] && candidates+=("${CONDA_PREFIX}/bin/python")
  candidates+=(python3 python)

  local py
  for py in "${candidates[@]}"; do
    if command -v "$py" >/dev/null 2>&1 && gqs_python_has_plot_deps "$py"; then
      printf '%s\n' "$py"
      return
    fi
  done

  printf '%s\n' python3
}

gqs_default_bin() {
  local backend="${1:-cuda}"
  if [[ -n "${GQS_BIN:-}" ]]; then
    printf '%s\n' "$GQS_BIN"
    return
  fi

  local exe="gpu_queue_stress_${backend}"
  if [[ -n "${GQS_BUILD_TAG:-}" && -x "build/${GQS_BUILD_TAG}/${exe}" ]]; then
    printf '%s\n' "build/${GQS_BUILD_TAG}/${exe}"
    return
  fi

  local arch_tag=""
  if [[ "$backend" == "cuda" && -n "${CUDA_ARCH:-}" ]]; then
    arch_tag="sm${CUDA_ARCH}"
  elif [[ "$backend" == "hip" && -n "${HIP_ARCH:-}" ]]; then
    arch_tag="${HIP_ARCH}"
  fi
  if [[ -n "$arch_tag" ]]; then
    local tag="${backend}"
    if [[ -n "${GQS_GPU_NAME:-}${GQS_GPU_SLUG:-}" ]]; then
      tag="${tag}_$(gqs_gpu_slug)"
    fi
    tag="${tag}_${arch_tag}"
    if [[ -x "build/${tag}/${exe}" ]]; then
      printf '%s\n' "build/${tag}/${exe}"
      return
    fi
  fi

  if [[ -x "build/${exe}" ]]; then
    printf '%s\n' "build/${exe}"
    return
  fi

  local latest=""
  latest="$(find build -path "*/${exe}" -type f -perm -u+x -printf '%T@ %p\n' 2>/dev/null | sort -nr | awk 'NR == 1 {print $2}' || true)"
  if [[ -n "$latest" ]]; then
    printf '%s\n' "$latest"
    return
  fi

  printf '%s\n' "build/${backend}/${exe}"
}

gqs_run_id() {
  local prefix="${1:-queue_stress}"
  printf '%s_%s_%s\n' "$prefix" "$(hostname)" "$(date +%Y%m%d_%H%M%S)"
}
