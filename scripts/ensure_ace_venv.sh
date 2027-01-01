#!/bin/bash
# Create/refresh the isolated song-generation venv (ACE-Step 1.5, CPU).
# Needs network. Only "Instalar generador" (Ajustes > Instalación) runs it;
# Generar canción never installs or downloads anything.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REQ="$ROOT/requirements-ace.txt"
# Pinned ACE-Step 1.5 source (MIT). Installed with --no-deps: the pins that
# work on torch 2.2.2 live in requirements-ace.txt.
ACE_COMMIT="2e59c9d00d62c86ddb3d3b779203a20663f001f7"
ACE_SRC="https://github.com/ACE-Music/ACE-Step-1.5/archive/${ACE_COMMIT}.tar.gz"

if [[ -n "${AUDIO_SEPARATOR_ACE_PYTHON:-}" ]]; then
  VENV="$(cd "$(dirname "$AUDIO_SEPARATOR_ACE_PYTHON")/.." && pwd)"
else
  VENV="$ROOT/.venv-ace"
fi
PY="$VENV/bin/python"
MARKER='import torch, transformers, diffusers, pytorch_wavelets; from acestep.handler import AceStepHandler'

export PATH="/usr/local/bin:/Library/Frameworks/Python.framework/Versions/3.12/bin:/opt/homebrew/bin:${PATH:-/usr/bin:/bin}"
export PYTHONNOUSERSITE=1
unset PYTHONPATH || true

find_python312() {
  local candidate
  for candidate in \
    python3.12 \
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
  BOOT_PY="$(find_python312)" || {
    echo "Falta Python 3.12 (python.org o Homebrew)." >&2
    exit 1
  }
  echo "Creando $VENV"
  "$BOOT_PY" -m venv "$VENV"
fi

echo "Instalando dependencias del generador (primera vez, varios minutos)…"
"$PY" -m pip install --upgrade pip wheel
"$PY" -m pip install --prefer-binary -r "$REQ"
echo "Instalando ACE-Step 1.5 (${ACE_COMMIT:0:7})…"
"$PY" -m pip install --no-deps "ace-step @ $ACE_SRC"

if ! "$PY" -c "$MARKER" >/dev/null 2>&1; then
  "$PY" -c "$MARKER" || true
  echo "No pude importar ACE-Step después de instalarlo." >&2
  exit 1
fi
"$PY" -c "import torch; print('ace-venv', torch.__version__)"
echo "ok $VENV"
