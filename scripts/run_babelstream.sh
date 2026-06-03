#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

BACKEND="${BACKEND:-cuda}"
ROOT="${BABELSTREAM_DIR:-external/babelstream}"
CUDA_HOME="${CUDA_HOME:-/package/cuda/12.8.1}"
CUDA_ARCH="${CUDA_ARCH:-sm_80}"
GPU_SLUG="$(gqs_gpu_slug "$BACKEND")"
OUTDIR="$(gqs_results_base "$BACKEND")/babelstream"

mkdir -p external "$OUTDIR"

if [[ ! -d "$ROOT/.git" ]]; then
  git clone https://github.com/uob-hpc/babelstream "$ROOT"
fi

BUILD_DIR="$ROOT/build-${BACKEND}-${GPU_SLUG}"
if [[ "$BACKEND" == "cuda" ]]; then
  BUILD_DIR="${BUILD_DIR}-${CUDA_ARCH}"
fi

CMAKE_EXTRA_FLAGS=()
if [[ "$BACKEND" == "cuda" ]]; then
  CMAKE_EXTRA_FLAGS+=(
    "-DCMAKE_CUDA_COMPILER=${CUDA_HOME}/bin/nvcc"
    "-DCUDA_ARCH=${CUDA_ARCH}"
  )
fi

cmake -S "$ROOT" -B "$BUILD_DIR" \
  -DMODEL="$BACKEND" \
  -DCMAKE_BUILD_TYPE=Release \
  "${CMAKE_EXTRA_FLAGS[@]}"

cmake --build "$BUILD_DIR" -j

"$BUILD_DIR"/babelstream \
  > "$OUTDIR/babelstream_${BACKEND}_$(hostname)_$(date +%Y%m%d_%H%M%S).txt"
