#!/usr/bin/env bash
# Source-tree Python wrapper. No dependency installation, downloads, or queue.
set -euo pipefail
SOURCE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export MARS_PROJECT_ROOT="${MARS_PROJECT_ROOT:-$SOURCE_ROOT}"
export PYTHONPATH="$SOURCE_ROOT/src:$SOURCE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
if [[ -n "${MARS_CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$MARS_CUDA_VISIBLE_DEVICES"
fi
if [[ $# -eq 0 ]]; then
  echo 'Usage: env/run.sh [Python arguments] (does not start any queue)' >&2
  exit 2
fi
exec "${MARS_PYTHON:-python3}" "$@"
