"""Online multi-user web mode. Desktop stays the default."""
from __future__ import annotations

import os

MODE_ENV = "AUDIO_SEPARATOR_MODE"
WEB_MAX_UPLOAD_BYTES = 50 * 1024 * 1024
WEB_MAX_SECONDS = 8 * 60
WEB_DAILY_JOBS = 20
WEB_JOB_TIMEOUT_SECONDS = 25 * 60
WEB_FILE_TTL_SECONDS = 24 * 60 * 60
WEB_SESSION_TTL_SECONDS = 7 * 24 * 60 * 60

DISABLED_TRAIN = (
    "Entrenar no está disponible online. Usá la app de Mac para entrenar una voz "
    "y después subí el .pth (y el .index si lo tenés) en Convertir."
)
DISABLED_SONG = (
    "Generar canción (ACE-Step) no está disponible online: pide mucha memoria y "
    "tarda varios minutos en CPU. Usá la app de Mac."
)
DISABLED_VOICESTUDIO = (
    "VoiceStudio no está disponible online. Convertí con un modelo RVC que subas vos."
)
DISABLED_UPDATES = (
    "Las actualizaciones online las aplica el servidor. No hace falta actualizar desde acá."
)
DISABLED_INSTALL = (
    "Los modelos del servidor se instalan al arrancar. No hace falta Completar instalación."
)
YOUTUBE_BLOCKED = (
    "YouTube bloqueó la descarga desde este servidor. Bajá el audio en tu dispositivo "
    "y subilo en la pestaña Archivo."
)
PRIVACY_NOTE = (
    "Privacidad: el audio se procesa en el servidor de Audio Separator. "
    "Cada cuenta tiene su carpeta. Los archivos se borran solos a las 24 horas. "
    "No guardamos el audio en los registros."
)
QUEUE_IDLE = "Cola libre. Podés lanzar un trabajo."


def enabled() -> bool:
    return (os.environ.get(MODE_ENV) or "").strip().lower() == "web"


def cookie_secure() -> bool:
    raw = (os.environ.get("AUDIO_SEPARATOR_COOKIE_SECURE") or "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def session_secret() -> str:
    value = (os.environ.get("AUDIO_SEPARATOR_SESSION_SECRET") or "").strip()
    if value:
        return value
    if enabled():
        raise RuntimeError("Falta AUDIO_SEPARATOR_SESSION_SECRET.")
    return "desktop-unused"


def daily_job_limit() -> int:
    raw = (os.environ.get("AUDIO_SEPARATOR_DAILY_JOBS") or "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return WEB_DAILY_JOBS


def job_timeout_seconds() -> int:
    raw = (os.environ.get("AUDIO_SEPARATOR_JOB_TIMEOUT") or "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return WEB_JOB_TIMEOUT_SECONDS


def file_ttl_seconds() -> int:
    raw = (os.environ.get("AUDIO_SEPARATOR_FILE_TTL") or "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return WEB_FILE_TTL_SECONDS
