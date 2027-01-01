"""Optional VoiceStudio remote engine. Off by default. Local TTS/ASR stay default.

VoiceStudio is the owner's self-hosted server (OpenAI-compatible TTS plus clone,
profiles, and transcription). Spanish OmniVoice on that server is non-commercial:
this hook is labelled solo uso personal and is never required.

The URL and API key live in Application Support. The key is never logged.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

SETTINGS_NAME = "voicestudio.json"
DEFAULT_TIMEOUT = 45
HEALTH_TIMEOUT = 12
MAX_RETRIES = 4
SHORT_TEXT = 280
RETRY_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504, 524})

MSG_OFF = (
    "VoiceStudio está apagado. En Ajustes → VoiceStudio podés activarlo "
    "(solo uso personal)."
)
MSG_CONFIG = "Falta la URL o la clave de VoiceStudio. Guardalas en Ajustes."
MSG_PERSONAL = (
    "VoiceStudio / OmniVoice: solo uso personal. El motor de español no es "
    "comercial. Los motores locales siguen siendo el predeterminado."
)


def settings_path() -> Path:
    from app_env import data_dir

    return Path(data_dir()) / SETTINGS_NAME


def _empty() -> dict:
    return {"enabled": False, "url": "", "api_key": ""}


def load_settings() -> dict:
    data = _empty()
    path = settings_path()
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            loaded = {}
        if isinstance(loaded, dict):
            data["enabled"] = bool(loaded.get("enabled"))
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


def enabled() -> bool:
    data = load_settings()
    return bool(data.get("enabled") and data.get("url") and data.get("api_key"))


def status_markdown() -> str:
    data = load_settings()
    if not data.get("enabled"):
        return (
            "**VoiceStudio:** apagado. " + MSG_PERSONAL
        )
    if not data.get("url") or not data.get("api_key"):
        return "**VoiceStudio:** falta URL o clave. " + MSG_PERSONAL
    return (
        f"**VoiceStudio:** activo en `{_safe_host(data['url'])}`. "
        + MSG_PERSONAL
    )


def _safe_host(url: str) -> str:
    text = str(url or "").strip()
    for prefix in ("https://", "http://"):
        if text.lower().startswith(prefix):
            text = text[len(prefix) :]
            break
    return text.split("/", 1)[0] or "(sin URL)"


def _base_url() -> str:
    url = load_settings().get("url") or ""
    if not url:
        raise ValueError(MSG_CONFIG)
    if not (url.startswith("http://") or url.startswith("https://")):
        raise ValueError("La URL de VoiceStudio tiene que empezar con http:// o https://.")
    return url.rstrip("/")


def _headers(extra=None) -> dict:
    key = load_settings().get("api_key") or ""
    if not key:
        raise ValueError(MSG_CONFIG)
    headers = {
        "Authorization": f"Bearer {key}",
        "User-Agent": "AudioSeparator-VoiceStudio",
    }
    if extra:
        headers.update(extra)
    return headers


def _redact(text: str) -> str:
    key = load_settings().get("api_key") or ""
    out = str(text or "")
    if key:
        out = out.replace(key, "***")
    return out


def _request(method, path, *, data=None, headers=None, timeout=DEFAULT_TIMEOUT, raw=False):
    url = _base_url() + path
    req_headers = _headers(headers)
    body = data
    if isinstance(data, (dict, list)):
        body = json.dumps(data).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    request = urllib.request.Request(url, data=body, headers=req_headers, method=method)
    last_error = None
    for attempt in range(MAX_RETRIES):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = response.read()
                if raw:
                    return payload, response.headers.get("Content-Type", "")
                if not payload:
                    return {}
                try:
                    return json.loads(payload.decode("utf-8"))
                except json.JSONDecodeError:
                    return {"raw": payload}
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code not in RETRY_STATUSES or attempt == MAX_RETRIES - 1:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", "replace")[:180]
                except Exception:
                    detail = ""
                raise ValueError(
                    _redact(
                        f"VoiceStudio respondió {exc.code}. "
                        + (detail or "Reintentá en un rato.")
                    )
                ) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempt == MAX_RETRIES - 1:
                raise ValueError(
                    "VoiceStudio no respondió. Revisá la URL en Ajustes "
                    "(el servidor cambia de dirección seguido)."
                ) from None
        time.sleep(min(8, 1.5 * (attempt + 1)))
    raise ValueError(_redact(str(last_error) or "VoiceStudio no respondió."))


def health() -> dict:
    if not enabled() and not (load_settings().get("url") and load_settings().get("api_key")):
        raise ValueError(MSG_CONFIG)
    payload = _request("GET", "/health", timeout=HEALTH_TIMEOUT)
    if isinstance(payload, dict):
        return payload
    return {"ok": True}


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


def speak(text: str, dest: str, *, voice: str = "alloy", language: str = "es") -> str:
    """OpenAI-compatible TTS. Short texts, retries on cold-start 524."""
    if not enabled():
        raise ValueError(MSG_OFF)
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
            payload, _ctype = _request(
                "POST",
                "/v1/audio/speech",
                data={
                    "model": "omnivoice",
                    "input": chunk,
                    "voice": voice or "alloy",
                    "response_format": "wav",
                    "language": language or "es",
                },
                timeout=DEFAULT_TIMEOUT,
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
    if not os.path.isfile(dest) or os.path.getsize(dest) < 44:
        raise ValueError("VoiceStudio no produjo audio.")
    return dest


def clone(text: str, ref_audio: str, dest: str, *, language: str = "es") -> str:
    """Clone with POST /generate and a local reference clip. Never uploads more than needed."""
    if not enabled():
        raise ValueError(MSG_OFF)
    text = str(text or "").strip()
    if not text:
        raise ValueError("Escribí un texto.")
    if not ref_audio or not os.path.isfile(ref_audio):
        raise ValueError("Falta el audio de referencia para clonar.")
    dest = os.path.abspath(dest)
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    boundary = "----AudioSeparatorVoiceStudio"
    filename = os.path.basename(ref_audio)
    with open(ref_audio, "rb") as handle:
        audio_bytes = handle.read()
    fields = {
        "text": text[:SHORT_TEXT],
        "language": language or "es",
        "kind": "clone",
    }
    body = _multipart(fields, "ref_audio", filename, audio_bytes, boundary)
    payload, _ctype = _request(
        "POST",
        "/generate",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        timeout=max(DEFAULT_TIMEOUT, 60),
        raw=True,
    )
    if not payload or len(payload) < 44:
        raise ValueError("VoiceStudio no produjo el clon.")
    with open(dest, "wb") as handle:
        handle.write(payload)
    return dest


def create_clone_profile(name: str, ref_audio: str) -> dict:
    if not enabled():
        raise ValueError(MSG_OFF)
    if not ref_audio or not os.path.isfile(ref_audio):
        raise ValueError("Falta el audio de referencia.")
    boundary = "----AudioSeparatorVoiceStudioProfile"
    with open(ref_audio, "rb") as handle:
        audio_bytes = handle.read()
    body = _multipart(
        {"name": str(name or "voz"), "kind": "clone"},
        "ref_audio",
        os.path.basename(ref_audio),
        audio_bytes,
        boundary,
    )
    payload = _request(
        "POST",
        "/profiles",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        timeout=DEFAULT_TIMEOUT,
    )
    return payload if isinstance(payload, dict) else {"ok": True}


def transcribe(audio_path: str, *, language: str | None = "es") -> str:
    if not enabled():
        raise ValueError(MSG_OFF)
    if not audio_path or not os.path.isfile(audio_path):
        raise ValueError("Falta el audio para transcribir.")
    boundary = "----AudioSeparatorVoiceStudioASR"
    with open(audio_path, "rb") as handle:
        audio_bytes = handle.read()
    fields = {"model": "whisper-1"}
    if language:
        fields["language"] = language
    body = _multipart(
        fields, "file", os.path.basename(audio_path), audio_bytes, boundary
    )
    payload = _request(
        "POST",
        "/v1/audio/transcriptions",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        timeout=max(DEFAULT_TIMEOUT, 90),
    )
    if isinstance(payload, dict):
        text = str(payload.get("text") or "").strip()
        if text:
            return text
    raise ValueError("VoiceStudio no devolvió letra.")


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


def _concat_wavs(paths, dest):
    if len(paths) == 1:
        with open(paths[0], "rb") as src, open(dest, "wb") as out:
            out.write(src.read())
        return dest
    import wave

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
