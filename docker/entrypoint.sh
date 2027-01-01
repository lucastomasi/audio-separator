#!/usr/bin/env bash
set -euo pipefail

export AUDIO_SEPARATOR_MODE="${AUDIO_SEPARATOR_MODE:-web}"
export AUDIO_SEPARATOR_DATA="${AUDIO_SEPARATOR_DATA:-/data}"
export AUDIO_SEPARATOR_MODELS="${AUDIO_SEPARATOR_MODELS:-/models}"
export AUDIO_SEPARATOR_HOST="${AUDIO_SEPARATOR_HOST:-0.0.0.0}"
export AUDIO_SEPARATOR_PORT="${AUDIO_SEPARATOR_PORT:-7860}"
export AUDIO_SEPARATOR_VC_PYTHON="${AUDIO_SEPARATOR_VC_PYTHON:-/opt/venv-vc/bin/python}"

mkdir -p "$AUDIO_SEPARATOR_DATA/users" "$AUDIO_SEPARATOR_MODELS/uvr" "$AUDIO_SEPARATOR_MODELS/rvc"

# Cap BLAS/torch threads to the container CPU quota.
THREADS="${AUDIO_SEPARATOR_CPU_THREADS:-}"
if [ -z "$THREADS" ]; then
  THREADS="$(python - <<'PY'
from cpu_threads import default_cpu_threads
print(default_cpu_threads())
PY
)"
fi
export AUDIO_SEPARATOR_CPU_THREADS="$THREADS"
export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export NUMEXPR_NUM_THREADS="$THREADS"

exec python web_app.py
