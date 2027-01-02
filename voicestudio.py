"""Local VoiceStudio / OmniVoice engine. Remote URL/key is a hidden fallback.

The engine runs on this Mac in .venv-omni. Weights live in Application Support.
Spanish OmniVoice weights are CC-BY-NC: labelled solo uso personal.
"""
from __future__ import annotations

import json
import os
import wave
from pathlib import Path

SETTINGS_NAME = "voicestudio.json"
SHORT_TEXT = 280

MSG_OFF = (
    "VoiceStudio no está instalado. En Ajustes → Instalación pulsá "
    "Instalar motor VoiceStudio."
)
MSG_CONFIG = MSG_OFF
MSG_PERSONAL = (
    "VoiceStudio / OmniVoice: solo uso personal. Los pesos de OmniVoice "
    "son CC-BY-NC. Corre en esta Mac, sin servidor remoto."
)
INSTALL_LABEL = "Instalar motor VoiceStudio"


def settings_path() -> Path:
    from app_env import data_dir

    return Path(data_dir()) / SETTINGS_NAME


def _empty() -> dict:
    return {"enabled": True, "url": "", "api_key": ""}


def load_settings() -> dict:
    data = _empty()
    path = settings_path()
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            loaded = {}
        if isinstance(loaded, dict):
            data["enabled"] = bool(loaded.get("enabled", True))
            data["url"] = str(loaded.get("url") or "").strip()
            data["api_key"] = str(loaded.get("api_key") or "").strip()
    env_url = (os.environ.get("AUDIO_SEPARATOR_VOICESTUDIO_URL") or "").strip()
    env_key = (os.environ.get("AUDIO_SEPARATOR_VOICESTUDIO_KEY") or "").strip()
    if env_url:
        data["url"] = env_url
    if env_key:
        data["api_key"] = env_key
    return data


def save_settings(*, enabled=None, url=None, api_key=None) -> dict:
    current = load_settings()
    if enabled is not None:
        current["enabled"] = bool(enabled)
    if url is not None:
        current["url"] = str(url or "").strip().rstrip("/")
    if api_key is not None:
        key = str(api_key or "").strip()
        if key:
            current["api_key"] = key
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
    os.chmod(path, 0o600)
    return current


def local_ready() -> bool:
    try:
        from omnivoice_runner import voicestudio_ready

        return voicestudio_ready()
    except Exception:
        return False


def remote_ready() -> bool:
    data = load_settings()
    return bool(data.get("url") and data.get("api_key"))


def enabled() -> bool:
    return local_ready() or remote_ready()


def status_markdown() -> str:
    if local_ready():
        return "**VoiceStudio:** motor local listo. " + MSG_PERSONAL
    try:
        from omnivoice_runner import engine_ready, missing_models

        if engine_ready() and missing_models():
            return (
                "**VoiceStudio:** faltan pesos. Pulsá "
                f"{INSTALL_LABEL}. " + MSG_PERSONAL
            )
    except Exception:
        pass
    if remote_ready():
        return (
            "**VoiceStudio:** motor local no instalado; hay un respaldo remoto "
            "oculto. " + MSG_PERSONAL
        )
    return (
        "**VoiceStudio:** no instalado. Pulsá "
        f"{INSTALL_LABEL} en Ajustes → Instalación. " + MSG_PERSONAL
    )


def _chunks(text: str) -> list[str]:
    text = " ".join(str(text or "").split())
    if not text:
        return []
    if len(text) <= SHORT_TEXT:
        return [text]
    parts = []
    buf = ""
    for word in text.split(" "):
        candidate = (buf + " " + word).strip()
        if len(candidate) > SHORT_TEXT and buf:
            parts.append(buf)
            buf = word
        else:
            buf = candidate
    if buf:
        parts.append(buf)
    return parts


def _concat_wavs(paths, dest):
    if len(paths) == 1:
        with open(paths[0], "rb") as src, open(dest, "wb") as out:
            out.write(src.read())
        return dest
    frames = []
    params = None
    for path in paths:
        with wave.open(path, "rb") as handle:
            if params is None:
                params = handle.getparams()
            frames.append(handle.readframes(handle.getnframes()))
    with wave.open(dest, "wb") as out:
        out.setparams(params)
        for chunk in frames:
            out.writeframes(chunk)
    return dest


def _ref_text_for(ref_audio: str, ref_text: str | None = None) -> str:
    text = str(ref_text or "").strip()
    if text:
        return text
    try:
        from lyrics_asr import transcribe_vocal, transcript_text as _transcript_text

        transcript_text = _transcript_text

        payload = transcribe_vocal(ref_audio, language="es")
        text = transcript_text(payload)
        if text:
            return text
    except Exception:
        pass
    raise ValueError(
        "Para clonar hace falta transcribir la referencia. "
        "Instalá el transcriptor en Ajustes."
    )


def _local_speak(text, dest, *, language="es", instruct=None, ref_audio=None, ref_text=None):
    from omnivoice_runner import synthesize

    chunks = _chunks(text)
    if not chunks:
        raise ValueError("Escribí un texto.")
    dest = os.path.abspath(dest)
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    if len(chunks) == 1:
        return synthesize(
            chunks[0],
            dest,
            ref_audio=ref_audio,
            ref_text=ref_text,
            instruct=instruct,
            language=language or "es",
        )
    pieces = []
    tmp_dir = dest + ".parts"
    os.makedirs(tmp_dir, exist_ok=True)
    try:
        for index, chunk in enumerate(chunks):
            part = os.path.join(tmp_dir, f"{index:03d}.wav")
            synthesize(
                chunk,
                part,
                ref_audio=ref_audio,
                ref_text=ref_text,
                instruct=instruct,
                language=language or "es",
            )
            pieces.append(part)
        _concat_wavs(pieces, dest)
    finally:
        for name in os.listdir(tmp_dir) if os.path.isdir(tmp_dir) else []:
            try:
                os.remove(os.path.join(tmp_dir, name))
            except OSError:
                pass
        try:
            os.rmdir(tmp_dir)
        except OSError:
            pass
    if not os.path.isfile(dest) or os.path.getsize(dest) < 44:
        raise ValueError("VoiceStudio no produjo audio.")
    return dest


def speak(text: str, dest: str, *, voice: str = "alloy", language: str = "es") -> str:
    if local_ready():
        instruct = None
        if voice and voice not in ("alloy", "auto", ""):
            instruct = voice
        return _local_speak(text, dest, language=language, instruct=instruct)
    if remote_ready():
        return _remote_speak(text, dest, voice=voice, language=language)
    raise ValueError(MSG_OFF)


def clone(text: str, ref_audio: str, dest: str, *, language: str = "es", ref_text: str | None = None) -> str:
    text = str(text or "").strip()
    if not text:
        raise ValueError("Escribí un texto.")
    if not ref_audio or not os.path.isfile(ref_audio):
        raise ValueError("Falta el audio de referencia para clonar.")
    if local_ready():
        transcript = _ref_text_for(ref_audio, ref_text)
        return _local_speak(
            text, dest, language=language, ref_audio=ref_audio, ref_text=transcript
        )
    if remote_ready():
        return _remote_clone(text, ref_audio, dest, language=language)
    raise ValueError(MSG_OFF)


def design(text: str, dest: str, *, instruct: str, language: str = "es") -> str:
    if not local_ready():
        raise ValueError(MSG_OFF)
    instruct = str(instruct or "").strip()
    if not instruct:
        raise ValueError("Describí la voz (por ejemplo: female, low pitch).")
    return _local_speak(text, dest, language=language, instruct=instruct)


def create_clone_profile(name: str, ref_audio: str) -> dict:
    if not ref_audio or not os.path.isfile(ref_audio):
        raise ValueError("Falta el audio de referencia.")
    return {"ok": True, "name": str(name or "voz"), "local": True}


def transcribe(audio_path: str, *, language: str | None = "es") -> str:
    if remote_ready() and not local_ready():
        return _remote_transcribe(audio_path, language=language)
    raise ValueError(
        "VoiceStudio local no transcribe. Usá el transcriptor de la app."
    )


def health() -> dict:
    if local_ready():
        return {"ok": True, "engine": "local"}
    if remote_ready():
        return _remote_health()
    raise ValueError(MSG_OFF)


# --- hidden remote fallback (env / leftover settings only) -----------------

def _remote_speak(text, dest, *, voice="alloy", language="es"):
    return _remote_request_audio(
        text, dest, path="/v1/audio/speech", language=language, voice=voice
    )


def _remote_clone(text, ref_audio, dest, *, language="es"):
    import urllib.request

    dest = os.path.abspath(dest)
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    boundary = "----AudioSeparatorVoiceStudio"
    with open(ref_audio, "rb") as handle:
        audio_bytes = handle.read()
    body = _multipart(
        {"text": text[:SHORT_TEXT], "language": language or "es", "kind": "clone"},
        "ref_audio",
        os.path.basename(ref_audio),
        audio_bytes,
        boundary,
    )
    payload = _remote_http(
        "POST",
        "/generate",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        raw=True,
    )
    if not payload or len(payload) < 44:
        raise ValueError("VoiceStudio no produjo el clon.")
    with open(dest, "wb") as handle:
        handle.write(payload)
    return dest


def _remote_transcribe(audio_path, *, language="es"):
    if not audio_path or not os.path.isfile(audio_path):
        raise ValueError("Falta el audio para transcribir.")
    boundary = "----AudioSeparatorVoiceStudioASR"
    with open(audio_path, "rb") as handle:
        audio_bytes = handle.read()
    fields = {"model": "whisper-1"}
    if language:
        fields["language"] = language
    body = _multipart(fields, "file", os.path.basename(audio_path), audio_bytes, boundary)
    payload = _remote_http(
        "POST",
        "/v1/audio/transcriptions",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    if isinstance(payload, dict):
        text = str(payload.get("text") or "").strip()
        if text:
            return text
    raise ValueError("VoiceStudio no devolvió letra.")


def _remote_health():
    payload = _remote_http("GET", "/health")
    return payload if isinstance(payload, dict) else {"ok": True}


def _remote_request_audio(text, dest, *, path, language, voice):
    chunks = _chunks(text)
    if not chunks:
        raise ValueError("Escribí un texto.")
    dest = os.path.abspath(dest)
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    pieces = []
    tmp_dir = dest + ".parts"
    os.makedirs(tmp_dir, exist_ok=True)
    try:
        for index, chunk in enumerate(chunks):
            payload = _remote_http(
                "POST",
                path,
                data={
                    "model": "omnivoice",
                    "input": chunk,
                    "voice": voice or "alloy",
                    "response_format": "wav",
                    "language": language or "es",
                },
                raw=True,
            )
            if not payload or len(payload) < 44:
                raise ValueError("VoiceStudio no produjo audio.")
            part = os.path.join(tmp_dir, f"{index:03d}.wav")
            with open(part, "wb") as handle:
                handle.write(payload)
            pieces.append(part)
        _concat_wavs(pieces, dest)
    finally:
        for name in os.listdir(tmp_dir) if os.path.isdir(tmp_dir) else []:
            try:
                os.remove(os.path.join(tmp_dir, name))
            except OSError:
                pass
        try:
            os.rmdir(tmp_dir)
        except OSError:
            pass
    return dest


def _remote_http(method, path, *, data=None, headers=None, raw=False):
    import urllib.error
    import urllib.request

    settings = load_settings()
    url = (settings.get("url") or "").rstrip("/")
    key = settings.get("api_key") or ""
    if not url or not key:
        raise ValueError(MSG_OFF)
    req_headers = {
        "Authorization": f"Bearer {key}",
        "User-Agent": "AudioSeparator-VoiceStudio",
    }
    if headers:
        req_headers.update(headers)
    body = data
    if isinstance(data, (dict, list)):
        body = json.dumps(data).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    request = urllib.request.Request(url + path, data=body, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            payload = response.read()
            if raw:
                return payload
            if not payload:
                return {}
            try:
                return json.loads(payload.decode("utf-8"))
            except json.JSONDecodeError:
                return {"raw": payload}
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace")[:180]
        except Exception:
            detail = ""
        text = f"VoiceStudio respondió {exc.code}. " + (detail or "Reintentá.")
        if key:
            text = text.replace(key, "***")
        raise ValueError(text) from None
    except (urllib.error.URLError, TimeoutError, OSError):
        raise ValueError("VoiceStudio remoto no respondió.") from None


def _multipart(fields, file_field, filename, blob, boundary) -> bytes:
    lines = []
    for key, value in fields.items():
        lines.append(f"--{boundary}\r\n".encode("utf-8"))
        lines.append(
            f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode("utf-8")
        )
        lines.append(str(value).encode("utf-8") + b"\r\n")
    lines.append(f"--{boundary}\r\n".encode("utf-8"))
    lines.append(
        (
            f'Content-Disposition: form-data; name="{file_field}"; '
            f'filename="{filename}"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n"
        ).encode("utf-8")
    )
    lines.append(blob)
    lines.append(b"\r\n")
    lines.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(lines)
