"""Single status channel for the Gradio bar.

Jobs never interpolate exception text into the UI. Tracebacks go to
~/Library/Logs/audio-separator.log (and logger).
"""
from __future__ import annotations

import os
import re
import traceback
from datetime import datetime

from utils import logger

IDLE = "Elegí una canción. Después: Separar → Convertir → Unir."
RUN_SEPARATE = "Separando… puede tardar varios minutos. No cierres la ventana."
RUN_TRAIN = "Entrenando… no cierres Separar ni Convertir; cerrar la ventana no lo corta."
RUN_CONVERT = "Convirtiendo voz… puede tardar un rato."
RUN_INSTALL = "Completando instalación… solo baja lo que falte."
RUN_REMIX = "Uniendo voz e instrumental…"
RUN_REMUX = "Pegando audio al video…"
RUN_CLIP = "Recortando audio…"
RUN_CHORDS = "Estimando acordes… puede tardar un minuto en Intel. No cierres la ventana."
RUN_LYRIC = "Cambiando la letra… puede tardar varios minutos en Intel. No cierres la ventana."
RUN_SONG = "Generando canción… en CPU tarda varios minutos. No cierres la ventana."
RUN_INSTALL_SONG = "Instalando el generador… baja varios GB, puede tardar."
RUN_INSTALL_OMNI = "Instalando VoiceStudio… baja el motor y los pesos, puede tardar."
RUN_TRANSCRIBE = "Transcribiendo la letra original… puede tardar un minuto en Intel."
RUN_TTS_INSTALL = "Instalando voces TTS… solo baja lo que falte."
RUN_ASR_INSTALL = "Instalando el transcriptor de letra… solo baja lo que falte."
RUN_UPDATE_CHECK = "Buscando actualizaciones…"
RUN_UPDATE_APPLY = "Actualizando la app… no cierres la ventana."
READY = "Audio listo. Elegí qué extraer y pulsá Separar."

KIND_IDLE = "idle"
KIND_RUN = "run"
KIND_OK = "ok"
KIND_ERROR = "error"

MSG_SEPARATE = "No se pudo separar."
MSG_TRAIN = "Falló el entrenamiento."
MSG_CONVERT = "No se pudo convertir la voz."
MSG_REMIX = "No se pudo armar el remix."
MSG_REMUX = "No se pudo pegar el audio al video."
MSG_COVER = "No se pudo generar la portada."
MSG_INSTALL = "Falló la descarga. Pulsá Completar instalación de nuevo."
MSG_CHORDS = "No se pudieron estimar los acordes."
MSG_LYRIC = "No se pudo cambiar la letra."
MSG_SONG = "No se pudo generar la canción."
MSG_INSTALL_SONG = "Falló la instalación del generador. Pulsá Instalar generador de nuevo."
MSG_INSTALL_OMNI = (
    "Falló la instalación de VoiceStudio. Pulsá Instalar motor VoiceStudio de nuevo."
)
MSG_TRANSCRIBE = "No se pudo transcribir la letra original."
MSG_TTS_INSTALL = "Falló la instalación de voces TTS."
MSG_ASR_INSTALL = "Falló la instalación del transcriptor."
MSG_UPDATE = "No se pudo actualizar la app."


def log_file() -> str:
    return os.path.expanduser("~/Library/Logs/audio-separator.log")


def append_log(text: str) -> str:
    path = log_file()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    stamp = datetime.now().isoformat(timespec="seconds")
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(f"[{stamp}] {text.rstrip()}\n")
    return path


def log_exception(where: str, exc: BaseException) -> str:
    logger.error("%s: %s", where, exc, exc_info=exc)
    return append_log(f"{where}: {exc}\n{traceback.format_exc()}")


def _usable_valueerror(exc: BaseException) -> str | None:
    if not isinstance(exc, ValueError):
        return None
    msg = str(exc).strip()
    if not msg or len(msg) > 280:
        return None
    lowered = msg.lower()
    if "traceback" in lowered or "is not defined" in lowered:
        return None
    if any(
        token in lowered
        for token in (
            "httpconnection",
            "urllib3",
            "urllib.error",
            "name or service not known",
            "failed to resolve",
            "error: [youtube]",
            "caused by transporterror",
        )
    ):
        return None
    # Block stack/path leaks, not Spanish product messages that mention hubert_base/.
    if 'File "' in msg or "File '" in msg or ".py:" in msg:
        return None
    if msg.startswith("/") or msg.startswith("~/"):
        return None
    if re.search(r"(?:^|\s)/[^\s]+", msg):
        return None
    return msg


def fail(where: str, exc: BaseException, user_msg: str) -> str:
    """Log the exception; return a short Spanish line for the status bar."""
    owned = _usable_valueerror(exc)
    try:
        from occupancy import is_busy_error

        if is_busy_error(exc):
            return owned or user_msg
    except Exception:
        pass
    log_exception(where, exc)
    return owned or user_msg


def status_update(kind: str, text: str):
    import gradio as gr

    classes = {
        KIND_ERROR: ["is-error"],
        KIND_RUN: ["is-run"],
        KIND_OK: ["is-ok"],
        KIND_IDLE: ["is-idle"],
    }.get(kind, [])
    return gr.update(value=text, elem_classes=classes)
