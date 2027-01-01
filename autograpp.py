"""Optional Autograpp authorship seal. Hash stays local; only hash + metadata leave.

Premium, opt-in. The audio/lyrics file is never uploaded. Autograpp prepares a
one-time signing URL; the person signs on autogr.app. No DNDA filing from here.
"""
from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

MCP_URL = "https://autogr.app/api/mcp"
VERIFY_URL = "https://autogr.app/api/public/verificar/"
SETTINGS_NAME = "autograpp.json"
ORIGEN = "Audio Separator"

MSG_KEY = (
    "Para registrar autoría hace falta la clave de Autograpp (agr_…) "
    "en Ajustes → Autograpp. La huella se calcula en esta Mac."
)
MSG_FILE = "Elegí el archivo exportado (canción o letra) para calcular la huella."


def settings_path() -> Path:
    from app_env import data_dir

    return Path(data_dir()) / SETTINGS_NAME


def load_settings() -> dict:
    data = {"api_key": ""}
    path = settings_path()
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            loaded = {}
        if isinstance(loaded, dict):
            data["api_key"] = str(loaded.get("api_key") or "").strip()
    env_key = (os.environ.get("AUDIO_SEPARATOR_AUTOGRAPP_KEY") or "").strip()
    if env_key:
        data["api_key"] = env_key
    return data


def save_settings(*, api_key=None) -> dict:
    current = load_settings()
    if api_key is not None:
        key = str(api_key or "").strip()
        if key:
            current["api_key"] = key
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
    os.chmod(path, 0o600)
    return current


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_sha256(text: str) -> str:
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()


def _mime_for(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    return {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".flac": "audio/flac",
        ".m4a": "audio/mp4",
        ".ogg": "audio/ogg",
        ".txt": "text/plain",
        ".md": "text/plain",
    }.get(ext, "application/octet-stream")


def _tipo_for(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext in {".wav", ".mp3", ".flac", ".m4a", ".ogg"}:
        return "audio"
    if ext in {".txt", ".md"}:
        return "texto"
    return "otro"


def _redact(text: str) -> str:
    key = load_settings().get("api_key") or ""
    out = str(text or "")
    if key:
        out = out.replace(key, "***")
    return out


def _mcp(method: str, params: dict | None = None, *, token: str | None = None) -> dict:
    payload = {"jsonrpc": "2.0", "id": 1, "method": method}
    if params is not None:
        payload["params"] = params
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "User-Agent": "AudioSeparator-Autograpp",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(
        MCP_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            raw = response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        raise ValueError(
            _redact(f"Autograpp respondió {exc.code}. Revisá la clave en Ajustes.")
        ) from None
    except (urllib.error.URLError, TimeoutError, OSError):
        raise ValueError("Autograpp no respondió. Probá de nuevo más tarde.") from None
    data = _parse_mcp_body(raw)
    if data.get("error"):
        message = data["error"]
        if isinstance(message, dict):
            message = message.get("message") or message
        raise ValueError(_redact(str(message)))
    return data.get("result") or {}


def _parse_mcp_body(raw: str) -> dict:
    text = (raw or "").strip()
    if text.startswith("{"):
        return json.loads(text)
    for line in text.splitlines():
        if line.startswith("data:"):
            chunk = line[5:].strip()
            if chunk.startswith("{"):
                return json.loads(chunk)
    raise ValueError("Autograpp devolvió una respuesta ilegible.")


def _tool_payload(result: dict) -> dict:
    structured = result.get("structuredContent")
    if isinstance(structured, dict):
        return structured
    content = result.get("content") or []
    if content and isinstance(content[0], dict):
        text = content[0].get("text") or ""
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return {"mensaje": text}
    return result if isinstance(result, dict) else {}


def prepare_hash(
    sha256: str,
    *,
    titulo: str,
    filename: str = "",
    mime: str = "",
    tipo: str = "audio",
    descripcion: str = "",
) -> dict:
    token = load_settings().get("api_key") or ""
    if not token:
        raise ValueError(MSG_KEY)
    sha256 = str(sha256 or "").strip().lower()
    if len(sha256) != 64 or any(c not in "0123456789abcdef" for c in sha256):
        raise ValueError("La huella SHA-256 no es válida.")
    _mcp(
        "initialize",
        {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": ORIGEN, "version": "2.0.0"},
        },
        token=token,
    )
    arguments = {
        "titulo": (titulo or "Obra de Audio Separator")[:180],
        "sha256": sha256,
        "origen": ORIGEN,
        "tipo": tipo or "audio",
    }
    if filename:
        arguments["filename"] = os.path.basename(filename)
    if mime:
        arguments["mimeType"] = mime
    if descripcion:
        arguments["descripcion"] = descripcion[:400]
    result = _mcp(
        "tools/call",
        {"name": "autografiar_hash", "arguments": arguments},
        token=token,
    )
    if result.get("isError"):
        payload = _tool_payload(result)
        raise ValueError(_redact(str(payload.get("mensaje") or payload)))
    return _tool_payload(result)


def confirm_url(payload: dict) -> str:
    if not isinstance(payload, dict):
        return ""
    for key in ("url", "enlace", "confirm_url", "href", "link"):
        value = str(payload.get(key) or "").strip()
        if value.startswith("https://"):
            return value
    text = json.dumps(payload, ensure_ascii=False)
    marker = "https://autogr.app/"
    index = text.find(marker)
    if index >= 0:
        end = index
        while end < len(text) and text[end] not in " \n\"'<>":
            end += 1
        return text[index:end]
    return ""


def register_file(path: str, *, titulo: str = "", open_browser: bool = True) -> dict:
    """Hash *path* locally and ask Autograpp to prepare a signing link."""
    path = str(path or "")
    if isinstance(path, dict):
        path = path.get("path") or path.get("name") or ""
    if not path or not os.path.isfile(path):
        raise ValueError(MSG_FILE)
    digest = file_sha256(path)
    payload = prepare_hash(
        digest,
        titulo=titulo or os.path.splitext(os.path.basename(path))[0],
        filename=path,
        mime=_mime_for(path),
        tipo=_tipo_for(path),
        descripcion="Huella calculada en Audio Separator. El archivo no se subió.",
    )
    url = confirm_url(payload)
    if open_browser and url:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    return {
        "sha256": digest,
        "url": url,
        "payload": payload,
        "filename": os.path.basename(path),
    }


def register_lyrics(text: str, *, titulo: str = "", open_browser: bool = True) -> dict:
    body = str(text or "").strip()
    if not body:
        raise ValueError("No hay letra para registrar.")
    digest = text_sha256(body)
    payload = prepare_hash(
        digest,
        titulo=titulo or "Letra",
        filename="letra.txt",
        mime="text/plain",
        tipo="texto",
        descripcion="Huella de la letra, calculada en Audio Separator.",
    )
    url = confirm_url(payload)
    if open_browser and url:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    return {"sha256": digest, "url": url, "payload": payload, "filename": "letra.txt"}
