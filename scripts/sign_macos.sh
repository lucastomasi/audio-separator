#!/bin/bash
# Codesign Audio Separator.app. Developer ID when provided; otherwise ad-hoc.
# Optional notarization when Apple credentials are in the environment.
set -euo pipefail

APP="${1:-}"
if [[ -z "$APP" || ! -d "$APP" ]]; then
  echo "Uso: scripts/sign_macos.sh \"/ruta/Audio Separator.app\"" >&2
  exit 1
fi

IDENTITY="${AUDIO_SEPARATOR_SIGN_IDENTITY:-${DEVELOPER_ID_APPLICATION:-}}"
ENTITLEMENTS="${AUDIO_SEPARATOR_ENTITLEMENTS:-}"

sign_args=(--force --deep --timestamp)
if [[ -n "$IDENTITY" ]]; then
  echo "==> Codesign con Developer ID: $IDENTITY"
  sign_args+=(--options runtime --sign "$IDENTITY")
else
  echo "==> Codesign ad-hoc (sin Developer ID)"
  sign_args+=(--sign -)
fi
if [[ -n "$ENTITLEMENTS" && -f "$ENTITLEMENTS" ]]; then
  sign_args+=(--entitlements "$ENTITLEMENTS")
fi

if ! command -v codesign >/dev/null 2>&1; then
  echo "AVISO: codesign no está en este sistema; se omite la firma."
  exit 0
fi

codesign "${sign_args[@]}" "$APP"
codesign --verify --deep --strict "$APP" || true

if [[ -z "$IDENTITY" ]]; then
  echo "Firma ad-hoc lista. En el Mac de destino: clic derecho → Abrir."
  exit 0
fi

NOTARY_PROFILE="${AUDIO_SEPARATOR_NOTARY_PROFILE:-}"
APPLE_ID="${AUDIO_SEPARATOR_APPLE_ID:-${APPLE_ID:-}}"
APPLE_TEAM="${AUDIO_SEPARATOR_TEAM_ID:-${APPLE_TEAM_ID:-}}"
APPLE_PASS="${AUDIO_SEPARATOR_APP_PASSWORD:-${APPLE_APP_PASSWORD:-}}"

if [[ -z "$NOTARY_PROFILE" && ( -z "$APPLE_ID" || -z "$APPLE_TEAM" || -z "$APPLE_PASS" ) ]]; then
  echo "Firmado con Developer ID. Para notarizar, definí AUDIO_SEPARATOR_NOTARY_PROFILE"
  echo "o AUDIO_SEPARATOR_APPLE_ID + AUDIO_SEPARATOR_TEAM_ID + AUDIO_SEPARATOR_APP_PASSWORD."
  exit 0
fi

if ! command -v xcrun >/dev/null 2>&1; then
  echo "AVISO: xcrun no está; no se notarizó."
  exit 0
fi

ZIP="$(mktemp -t audio-separator-notarize).zip"
ditto -c -k --keepParent "$APP" "$ZIP"
echo "==> Notarizando"
if [[ -n "$NOTARY_PROFILE" ]]; then
  xcrun notarytool submit "$ZIP" --keychain-profile "$NOTARY_PROFILE" --wait
else
  xcrun notarytool submit "$ZIP" \
    --apple-id "$APPLE_ID" \
    --team-id "$APPLE_TEAM" \
    --password "$APPLE_PASS" \
    --wait
fi
xcrun stapler staple "$APP"
rm -f "$ZIP"
echo "Notarizado y stapled: $APP"
