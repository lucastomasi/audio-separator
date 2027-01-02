# Audio Separator

App **local** para Mac **Intel** (o Apple Silicon con Rosetta): separar voz/instrumental, entrenar y convertir voz con RVC, unir pistas. Todo el audio se procesa en esta máquina; el resultado queda en disco. **No es un servicio online.**

Con el zip full enlatado, Separar / Entrenar / Convertir / Unir van **sin internet**. YouTube y Completar instalación (solo el zip lite o un clone) son opcionales y sí usan red.

## Gratis y Premium

La primera vez arranca una **prueba de 7 días** de Premium. Después queda el plan Gratis, salvo que actives una licencia.

| | Gratis | Premium |
|---|---|---|
| Separar voz / instrumental | Sí | Sí |
| Recortar, Unir, Acordes, Abrir carpeta | Sí | Sí |
| Exportar | MP3 | MP3, WAV, FLAC |
| Duración por canción | Hasta 4 minutos | Sin tope |
| Separaciones | 5 por día | Sin tope |
| YouTube | No | Sí |
| Convertir voz (RVC) | No | Sí |
| Entrenar RVC | No | Sí |
| Cambiar letra | No | Sí |
| Generar canción | No | Sí |
| Registrar autoría en Autograpp | No | Sí |
| Voz principal / quitar reverb | No | Sí |
| Varias canciones a la vez | No | Sí |

**Ajustes → Licencia:** estado (activa / renovación pendiente / vencida), activar clave, desactivar, **Comprar Premium**, **Gestionar suscripción**, **Restaurar compra**. Comprar abre la landing (`AUDIO_SEPARATOR_CHECKOUT_URL`). Si hay red, la app renueva la clave sola; sin red sigue Premium hasta el `exp` de la clave.

La licencia se guarda en `~/Library/Application Support/Audio Separator/license.json` y **sobrevive a las actualizaciones**. La validación es offline (Ed25519). La clave privada **no** va en el repo.

Para cobrar y desplegar: `docs/VENDER.md`. El DMG de venta (`scripts/build_release.sh`) no trae modelos: la primera vez, Completar instalación.

### Emitir claves

```bash
python3 scripts/issue_license.py keygen --out-dir ~/.audio-separator-keys --write-public
python3 scripts/issue_license.py issue \
  --private-key ~/.audio-separator-keys/license_private.pem \
  --email cliente@ejemplo.com \
  --plan premium
# vencimiento opcional:
#   --days 365
```

`--write-public` pega la clave pública en `licensing.py`. Guardá la privada fuera de git.

## Requisitos

- macOS 13+
- CPU x86_64 o Rosetta 2
- Python 3.12 (python.org o Homebrew) — lo usa el `.app` del clone la primera vez
- ffmpeg: el zip full ya lo copia. En un clone, `requirements-macos.txt` instala `imageio-ffmpeg` (no hace falta `brew`) si no hay un ffmpeg en el PATH
- ~3 GB libres para el `.app` standalone

## Arranque con un clic (sin Terminal)

El repo trae `Audio Separator.app` al lado de `desktop.py`. En el Finder: clic derecho → **Abrir**.

Ese `.app` hace todo solo: crea `.venv` y `.venv-vc` si faltan, instala `requirements-macos.txt` + `requirements-vc.txt`, arranca el worker de conversión y abre la ventana nativa. El primer clic baja PyTorch 2.2.2 y puede tardar varios minutos. El log queda en `~/Library/Logs/Audio Separator/launch.log`.

Para regenerar el `.app` (no hace falta en un clone normal):

```bash
./scripts/build_launcher_app.sh
```

## App empaquetada (zip full / lite)

| Zip | Qué trae |
|---|---|
| `Audio-Separator-macOS-Intel.zip` | Full, pesos adentro (~2 GB) |
| `Audio-Separator-macOS-Intel-Lite.zip` | Sin ~700 MB de RVC; **Completar instalación** la primera vez |

**Entregable:** `dist/Audio-Separator-macOS-Intel.zip` y `dist/Audio-Separator-macOS-Intel.dmg`. En el DMG, arrastrá `Audio Separator.app` a Aplicaciones. Clic derecho → **Abrir**. No hace falta Terminal ni Grok.

Sin `AUDIO_SEPARATOR_SIGN_IDENTITY` (o `DEVELOPER_ID_APPLICATION`) el build firma **ad-hoc**. Con Developer ID firma de verdad; si además hay perfil de notarytool o Apple ID + Team ID + app password, notariza.

El alias de desarrollo en `~/grok` **no** es el producto.

Los zip **no** van en git. Se arman en un Mac Intel (o Rosetta) que ya tenga Python 3.12, ffmpeg y los pesos:

```bash
./scripts/build_standalone.sh        # si faltan .venv / .venv-vc, los crea
./scripts/build_standalone_lite.sh
```

Firma y notarización (opcionales, en el Mac de build):

```bash
export AUDIO_SEPARATOR_SIGN_IDENTITY="Developer ID Application: Tu Nombre (TEAMID)"
export AUDIO_SEPARATOR_NOTARY_PROFILE="audio-separator-notary"
# o:
# export AUDIO_SEPARATOR_APPLE_ID="vos@ejemplo.com"
# export AUDIO_SEPARATOR_TEAM_ID="TEAMID"
# export AUDIO_SEPARATOR_APP_PASSWORD="xxxx-xxxx-xxxx-xxxx"
./scripts/build_standalone.sh
```

`build_standalone.sh` copia los venvs al `.app`. `macos_launcher.sh` (el ejecutable del `.app`) vuelve a instalar deps si el zip llegó incompleto y el Mac tiene Python 3.12.

## Flujo

1. **Canción** — archivo local (YouTube es opcional y usa red)  
2. **Separar** — voz / instrumental en este Mac  
3. **Resultado** — `~/Downloads/Audio Separator`  
4. **Voz (RVC)** — Entrenar (cada epoch se guarda) → Convertir  
5. **Unir**

Cerrar la ventana no corta un train ya largado. No relances el mismo nombre si sigue corriendo.

**Ajustes → Actualizaciones:** Buscar actualizaciones y Actualizar app. En un clone usa git; en el `.app` copia solo el código y deja modelos, venvs y biblioteca. Después hay que cerrar y volver a abrir. La licencia en Application Support no se toca.

**Ajustes → Acerca de:** versión, estado de licencia y créditos de los modelos.

**Ajustes → VoiceStudio:** motor local OmniVoice (el de VoiceStudio), **solo uso personal** (pesos CC-BY-NC). Primera vez: Ajustes → Instalación → Instalar motor VoiceStudio. Después clona una voz desde un audio de referencia, habla o diseña una voz, y aparece como modo en Cambiar letra. Corre en esta Mac, sin servidor remoto.

**Ajustes → Autograpp:** clave opt-in. **Registrar autoría en Autograpp** hashea el archivo o la letra en esta Mac y abre el enlace para firmar. El audio no se sube.

**Cambiar letra:** Premium. Transcribí la letra (faster-whisper small; medium es opcional), editá solo las frases que quieras, y la app canta esas líneas sobre la melodía original. Las frases iguales quedan con la voz original. Si no hay modelo RVC del cantante, **Entrenar voz de esta canción** arma un modelo rápido con la voz separada.

**Generar canción:** Premium. Primera vez: Ajustes → Instalación → Instalar generador (ACE-Step, varios GB). Después corre sin internet.

## Desarrollo (manual, equivalente al .app)

```bash
git clone https://github.com/lucastomasi/audio-separator.git
cd audio-separator
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-macos.txt
python3.12 -m venv .venv-vc
.venv-vc/bin/pip install -r requirements-vc.txt
python desktop.py
```

O: `bash scripts/macos_launcher.sh` (mismo bootstrap que el `.app`).

Hay **dos venvs a propósito**. Un solo environment no puede satisfacer Gradio 6.20 y el stack Applio a la vez:

| Archivo | Para | Pins que importan |
|---|---|---|
| `requirements-macos.txt` | UI / UVR / desktop | `torch==2.2.2`, `gradio==6.20.0`, `huggingface-hub>=1.2,<2`, `imageio-ffmpeg`. Sin transformers, coqui-tts ni infer-rvc-python. |
| `requirements-vc.txt` | Convertir + Entrenar (`third_party/vc`) | `torch==2.2.2`, `transformers==4.53.3`, `huggingface-hub==0.36.2`, `librosa>=0.10,<0.11`, `faiss-cpu==1.10.0` (wheel x86_64 macOS 13), `imageio-ffmpeg` |
| `requirements.txt` | Space/Linux | `torch==2.9.1` (no lo uses en el Mac Intel) |

`torch==2.2.2` es el último wheel x86_64 de macOS. Coqui/XTTS y Edge/ElevenLabs no entran: no hay Texto → habla en la app.

### Lo que no viene en el clone

| Hace falta | Dónde |
|---|---|
| Pesos RVC (HuBERT, RMVPE, f0G/D) | App → **Completar instalación**, o `library/models/rvc/` |
| ONNX UVR | `mdx_models/*.onnx` (no se suben). El zip **full** es un enlatado: los copia del Mac de build. Sin esos archivos `build_standalone.sh` aborta. |

## iPhone (Safari, agregar a inicio)

No es una app nativa ni un IPA. Es esta misma página en la pantalla de inicio.

`desktop.py` abre la ventana en la Mac. Para llegar desde el iPhone, en la computadora que procesa el audio:

```bash
AUDIO_SEPARATOR_HOST=0.0.0.0 python app.py
```

La terminal imprime una URL con `access_token`. Esa URL es la llave: no la pases. En el iPhone, en la misma red, abrila en Safari usando la IP de esa computadora (no `127.0.0.1`). Después: Compartir → **Agregar a inicio**. El ícono abre Audio Separator sin la barra de Safari.

Demucs y RVC, y la separación UVR, corren en esa computadora o en la GPU en la nube que hospeda el servidor. El teléfono solo muestra la interfaz. Sin `AUDIO_SEPARATOR_HOST`, el servidor sigue cerrado a localhost. Si el ícono abre un error, volvé a abrir la URL impresa en Safari y agregalo de nuevo.



Tests:

```bash
.venv/bin/python -m unittest discover -s tests -q
cd server && npm test
```

No abras `desktop.py` y `./convert_rvc.sh` a la vez (OpenMP en Intel).

## Licencia

MIT del glue: `LICENSE`. Modelos y webui de terceros: `NOTICE.md`.
