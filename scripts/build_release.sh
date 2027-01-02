#!/bin/bash
# Build the sellable Mac Intel .app + .dmg: ad-hoc signed, models NOT bundled.
# First launch: Ajustes → Instalación → Completar instalación downloads UVR/RVC.
# Run on the owner's Mac (Intel or Rosetta) with Python 3.12, ffmpeg, and both venvs.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP="$ROOT/dist/Audio Separator.app"
RES="$APP/Contents/Resources"
APPDIR="$RES/app"
VENV="$RES/venv"
SRC_VENV="$ROOT/.venv"

echo "==> Release de venta (sin pesos). Root: $ROOT"
if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "ERROR: el .app/.dmg se arma en un Mac." >&2
  exit 1
fi
if [[ ! -x "$SRC_VENV/bin/python" || ! -x "$ROOT/.venv-vc/bin/python" ]]; then
  echo "==> Faltan venvs; bootstrap"
  bash "$ROOT/scripts/bootstrap_macos.sh" --root "$ROOT"
fi

echo "==> App skeleton"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$RES/bin" "$RES/app"
echo -n "APPL????" > "$APP/Contents/PkgInfo"
VERSION="$("$SRC_VENV/bin/python" -c "from version import APP_VERSION, APP_BUILD; print(APP_VERSION + ' ' + APP_BUILD)")"
SHORT="${VERSION%% *}"
BUILD="${VERSION##* }"
cat > "$APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleDisplayName</key>
	<string>Audio Separator</string>
	<key>CFBundleExecutable</key>
	<string>Audio Separator</string>
	<key>CFBundleIconFile</key>
	<string>Audio Separator.icns</string>
	<key>CFBundleIdentifier</key>
	<string>com.lucastomasi.audioseparator</string>
	<key>CFBundleName</key>
	<string>Audio Separator</string>
	<key>CFBundlePackageType</key>
	<string>APPL</string>
	<key>CFBundleShortVersionString</key>
	<string>${SHORT}</string>
	<key>CFBundleVersion</key>
	<string>${BUILD}</string>
	<key>NSHumanReadableCopyright</key>
	<string>© Lucas Tomasi. Procesamiento local.</string>
	<key>LSMinimumSystemVersion</key>
	<string>13.0</string>
	<key>NSHighResolutionCapable</key>
	<true/>
</dict>
</plist>
EOF

echo "==> Bundle CPython 3.12"
SRC_PY="$("$SRC_VENV/bin/python" -c "import os, sys; print(os.path.realpath(sys.executable))")"
UV_ROOT="$(cd "$(dirname "$SRC_PY")/.." && pwd)"
if [[ ! -x "$UV_ROOT/bin/python3.12" ]]; then
  echo "ERROR: no encuentro CPython relocatable en $UV_ROOT"
  exit 1
fi
mkdir -p "$RES/python"
rsync -a --delete --exclude '__pycache__' --exclude '*.pyc' "$UV_ROOT/" "$RES/python/"
if [[ ! -x "$VENV/bin/python" ]]; then
  "$RES/python/bin/python3.12" -m venv "$VENV"
fi
if [[ ! -f "$ROOT/third_party/vc/rvc/train/train.py" ]]; then
  echo "ERROR: falta third_party/vc"
  exit 1
fi

echo "==> App sources (sin ONNX ni pesos RVC)"
mkdir -p "$APPDIR"
while IFS= read -r f; do
  [[ -n "$f" ]] || continue
  cp -f "$ROOT/$f" "$APPDIR/$f"
done < <("$SRC_VENV/bin/python" -c "from bundle_py import BUNDLE_PY; print('\\n'.join(BUNDLE_PY))")
cp -f "$ROOT/ui.css" "$ROOT/ui.js" "$ROOT/NOTICE.md" "$ROOT/LICENSE" "$APPDIR/"
mkdir -p "$APPDIR/pwa" "$APPDIR/mdx_models" "$APPDIR/scripts"
cp -f "$ROOT"/pwa/* "$APPDIR/pwa/"
cp -f "$ROOT/mdx_models/data.json" "$APPDIR/mdx_models/data.json"
cp -f "$ROOT/convert_rvc.sh" "$APPDIR/convert_rvc.sh"
cp -f "$ROOT/requirements-macos.txt" "$ROOT/requirements-vc.txt" "$ROOT/requirements-ace.txt" "$ROOT/requirements-omni.txt" "$APPDIR/"
chmod +x "$APPDIR/convert_rvc.sh"
if git -C "$ROOT" rev-parse HEAD >/dev/null 2>&1; then
  git -C "$ROOT" rev-parse HEAD > "$APPDIR/.installed_commit"
fi

mkdir -p "$APPDIR/library/models/rvc/hubert_base" \
  "$APPDIR/library/models/rvc_voices" \
  "$APPDIR/library/models/uvr" \
  "$APPDIR/library/voices"
: > "$APPDIR/library/models/rvc/.gitkeep"
: > "$APPDIR/library/models/rvc/hubert_base/.gitkeep"
printf '%s\n' '{"items": []}' > "$APPDIR/library/library.json"
cp -f "$ROOT/scripts/ensure_vc_venv.sh" "$ROOT/scripts/bootstrap_macos.sh" \
  "$ROOT/scripts/macos_launcher.sh" "$ROOT/scripts/ensure_ace_venv.sh" \
  "$ROOT/scripts/ensure_omni_venv.sh" "$APPDIR/scripts/"
chmod +x "$APPDIR/scripts/"*.sh
mkdir -p "$APPDIR/third_party/vc" "$APPDIR/third_party/ace" "$APPDIR/third_party/omnivoice"
rsync -a --delete --exclude '__pycache__' --exclude '.venv-vc' \
  "$ROOT/third_party/vc/" "$APPDIR/third_party/vc/"
cp -f "$ROOT/third_party/ace/gen_worker.py" "$ROOT/third_party/ace/fetch_models.py" \
  "$APPDIR/third_party/ace/"
rsync -a --delete --exclude '__pycache__' \
  "$ROOT/third_party/omnivoice/" "$APPDIR/third_party/omnivoice/"

echo "==> venv de la UI"
SRC_SP="$SRC_VENV/lib/python3.12/site-packages"
DST_SP="$VENV/lib/python3.12/site-packages"
mkdir -p "$DST_SP"
rsync -a --delete \
  --exclude '__pycache__' --exclude '*.pyc' \
  --exclude 'pip' --exclude 'pip-*' \
  "$SRC_SP/" "$DST_SP/"
"$VENV/bin/python" -m pip install --prefer-binary "setuptools==80.10.2" || true
bash "$ROOT/scripts/relocate_venv.sh" "$VENV"

echo "==> venv de conversión"
mkdir -p "$RES/venv-vc"
rsync -a --delete --exclude '__pycache__' "$ROOT/.venv-vc/" "$RES/venv-vc/"
bash "$ROOT/scripts/relocate_venv.sh" "$RES/venv-vc"

echo "==> ffmpeg"
FFMPEG_SRC="$(command -v ffmpeg || true)"
FFPROBE_SRC="$(command -v ffprobe || true)"
if [[ -z "$FFMPEG_SRC" || -z "$FFPROBE_SRC" ]]; then
  echo "ERROR: falta ffmpeg/ffprobe en este Mac" >&2
  exit 1
fi
cp -f "$FFMPEG_SRC" "$RES/bin/ffmpeg"
cp -f "$FFPROBE_SRC" "$RES/bin/ffprobe"
chmod +x "$RES/bin/ffmpeg" "$RES/bin/ffprobe"

cp -f "$ROOT/scripts/macos_launcher.sh" "$APP/Contents/MacOS/Audio Separator"
chmod +x "$APP/Contents/MacOS/Audio Separator"
if [[ -f "$ROOT/assets/app_icon.icns" ]]; then
  cp -f "$ROOT/assets/app_icon.icns" "$APP/Contents/Resources/Audio Separator.icns"
fi

echo "==> Firma ad-hoc (sin Apple Developer ID)"
# Force ad-hoc for the sell build unless the owner later sets a Developer ID.
if [[ -z "${AUDIO_SEPARATOR_SIGN_IDENTITY:-}${DEVELOPER_ID_APPLICATION:-}" ]]; then
  bash "$ROOT/scripts/sign_macos.sh" "$APP"
else
  bash "$ROOT/scripts/sign_macos.sh" "$APP"
fi

echo "==> DMG"
STAGE="$ROOT/dist/dmg-root"
DMG="$ROOT/dist/Audio-Separator-macOS-Intel.dmg"
rm -rf "$STAGE"
mkdir -p "$STAGE"
ditto "$APP" "$STAGE/Audio Separator.app"
ln -s /Applications "$STAGE/Applications"
# Buyer instructions live next to the app.
cat > "$STAGE/LEEME.txt" <<'EOF'
Audio Separator — instalación

1. Arrastrá Audio Separator.app a Aplicaciones.
2. Primera vez: clic derecho sobre la app → Abrir → Abrir.
   (No uses doble clic: macOS bloquea apps sin Developer ID.)
3. En la app: Ajustes → Instalación → Completar instalación
   (baja los modelos; hace falta internet solo esa vez).

Disco: dejá ~8 GB libres para la app + modelos base.
Con Generar canción (ACE-Step) hacen falta ~15 GB o más.
EOF
rm -f "$DMG"
hdiutil create -volname "Audio Separator" -srcfolder "$STAGE" -ov -format UDZO "$DMG"
rm -rf "$STAGE"

echo "==> Done"
du -sh "$APP" "$DMG"
echo "DMG: $DMG"
echo "Primera vez: clic derecho → Abrir"
echo "Modelos: Completar instalación (no van en el DMG)"
