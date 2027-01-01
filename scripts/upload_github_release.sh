#!/bin/bash
# Upload the sell DMG to a GitHub Release. Requires: gh auth login, and a tag.
# Usage:
#   ./scripts/upload_github_release.sh v2.0.0
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TAG="${1:-}"
DMG="$ROOT/dist/Audio-Separator-macOS-Intel.dmg"
REPO="${AUDIO_SEPARATOR_GITHUB_REPO:-lucastomasi/audio-separator}"

if [[ -z "$TAG" ]]; then
  echo "Uso: $0 v2.0.0" >&2
  exit 1
fi
if [[ ! -f "$DMG" ]]; then
  echo "ERROR: falta $DMG — corré ./scripts/build_release.sh primero." >&2
  exit 1
fi
if ! command -v gh >/dev/null 2>&1; then
  echo "ERROR: instalá GitHub CLI (gh) y autenticáte." >&2
  exit 1
fi

NOTES="$(cat <<EOF
Audio Separator ${TAG} — Mac Intel (y Apple Silicon con Rosetta).

Primera vez: clic derecho → Abrir.
Los modelos se bajan en Ajustes → Completar instalación (no van en el DMG).
Premium: suscripción mensual por Mercado Pago.
EOF
)"

if gh release view "$TAG" --repo "$REPO" >/dev/null 2>&1; then
  gh release upload "$TAG" "$DMG" --repo "$REPO" --clobber
else
  gh release create "$TAG" "$DMG" --repo "$REPO" --title "Audio Separator ${TAG}" --notes "$NOTES"
fi

echo "Release: https://github.com/${REPO}/releases/tag/${TAG}"
echo "Asset esperado:"
echo "  https://github.com/${REPO}/releases/download/${TAG}/Audio-Separator-macOS-Intel.dmg"
echo "Actualizá DOWNLOAD_URL en server/wrangler.toml si el tag no es 'latest'."
