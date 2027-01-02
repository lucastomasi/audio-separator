#!/bin/bash
# Create/refresh the isolated VoiceStudio / OmniVoice venv (CPU).
# Needs network. Only "Instalar motor VoiceStudio" runs it;
# Clonar / Cambiar letra never install or download anything.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REQ="$ROOT/requirements-omni.txt"

if [[ -n "${AUDIO_SEPARATOR_OMNI_PYTHON:-}" ]]; then
  VENV="$(cd "$(dirname "$AUDIO_SEPARATOR_OMNI_PYTHON")/.." && pwd)"
else
  VENV="$ROOT/.venv-omni"
fi
PY="$VENV/bin/python"
MARKER='import torch, transformers, torchaudio, soundfile; from transformers import HubertModel, DacModel'

export PATH="/usr/local/bin:/Library/Frameworks/Python.framework/Versions/3.12/bin:/opt/homebrew/bin:${PATH:-/usr/bin:/bin}:$HOME/.local/bin"
export PYTHONNOUSERSITE=1
unset PYTHONPATH || true

find_python312() {
  local candidate
  for candidate in \
    python3.12 \
    "$HOME/.local/bin/python3.12" \
    /usr/local/bin/python3.12 \
    /Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12 \
    /opt/homebrew/bin/python3.12
  do
    if command -v "$candidate" >/dev/null 2>&1; then
      candidate="$(command -v "$candidate" 2>/dev/null || echo "$candidate")"
    fi
    if [[ -x "$candidate" ]] && "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info[:2]==(3,12) else 1)' 2>/dev/null; then
      echo "$candidate"
      return 0
    fi
  done
  return 1
}

if [[ -x "$PY" ]] && "$PY" -c "$MARKER" >/dev/null 2>&1; then
  echo "ok $VENV"
  exit 0
fi

if [[ ! -f "$REQ" ]]; then
  echo "Falta $REQ" >&2
  exit 1
fi

if [[ ! -x "$PY" ]]; then
  if command -v uv >/dev/null 2>&1; then
    echo "Creando $VENV con uv"
    uv venv --python 3.12 "$VENV"
  elif [[ -x "$HOME/.local/bin/uv" ]]; then
    echo "Creando $VENV con uv"
    "$HOME/.local/bin/uv" venv --python 3.12 "$VENV"
  else
    BOOT_PY="$(find_python312)" || {
      echo "Falta Python 3.12 (python.org, Homebrew o uv)." >&2
      exit 1
    }
    echo "Creando $VENV"
    "$BOOT_PY" -m venv "$VENV"
  fi
fi

echo "Instalando dependencias de VoiceStudio (primera vez, varios minutos)…"
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$PY" --upgrade pip wheel
  uv pip install --python "$PY" --prefer-binary -r "$REQ"
elif [[ -x "$HOME/.local/bin/uv" ]]; then
  "$HOME/.local/bin/uv" pip install --python "$PY" --upgrade pip wheel
  "$HOME/.local/bin/uv" pip install --python "$PY" --prefer-binary -r "$REQ"
else
  "$PY" -m pip install --upgrade pip wheel
  "$PY" -m pip install --prefer-binary -r "$REQ"
fi

if ! "$PY" -c "$MARKER" >/dev/null 2>&1; then
  "$PY" -c "$MARKER" || true
  echo "No pude importar el motor VoiceStudio después de instalarlo." >&2
  exit 1
fi
"$PY" -c "import torch; print('omni-venv', torch.__version__)"
echo "ok $VENV"
