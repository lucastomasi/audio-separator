"""Local lyric transcription for Cambiar letra. No mid-job download."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

import audio_io

ASR_SR = 16000
MODEL_REPO = "Systran/faster-whisper-tiny"
MODEL_FILES = ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt")
MISSING_ASR = (
    "Falta el transcriptor de letra. En Ajustes pulsá Instalar transcriptor "
    "(faster-whisper tiny, local, sin bajar a mitad del trabajo)."
)
NO_VOCALS = "No encontré voz cantada para transcribir. Separá la voz o cargá otra canción."
LINE_MISMATCH = (
    "Dejá una línea por frase, igual que la letra original. "
    "Así cada cambio reemplaza exactamente esa frase."
)

_SPACE = re.compile(r"\s+")


def asr_dir() -> Path:
    from app_env import data_dir

    path = Path(data_dir()) / "library" / "models" / "asr" / "faster-whisper-tiny"
    path.mkdir(parents=True, exist_ok=True)
    return path


def cache_dir() -> Path:
    from app_env import data_dir

    path = Path(data_dir()) / "lyric_transcripts"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _file_ok(path: Path, min_size: int = 16) -> bool:
    try:
        return path.is_file() and path.stat().st_size >= min_size
    except OSError:
        return False


def asr_ready() -> bool:
    root = asr_dir()
    return all(_file_ok(root / name, 16 if name != "model.bin" else 1_000_000) for name in MODEL_FILES)


def missing_asr_assets() -> list[str]:
    if asr_ready():
        return []
    return ["faster-whisper tiny"]


def asr_status_line() -> str:
    if asr_ready():
        return "Transcriptor de letra listo (faster-whisper tiny, local)."
    return MISSING_ASR


def _hf_url(filename: str) -> str:
    return f"https://huggingface.co/{MODEL_REPO}/resolve/main/{filename}"


def _download_file(url: str, dest: Path) -> None:
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "AudioSeparator"})
    with urllib.request.urlopen(request, timeout=180) as response, open(tmp, "wb") as handle:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
    if tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Descarga vacía: {dest.name}")
    tmp.replace(dest)


def install_asr_assets(log=None) -> list[str]:
    """Download faster-whisper tiny into data_dir. Only missing files."""

    def _log(msg: str):
        if log:
            log(msg)

    dest = asr_dir()
    written: list[str] = []
    if asr_ready():
        _log("OK faster-whisper tiny")
        return written
    for name in MODEL_FILES:
        local = dest / name
        min_size = 1_000_000 if name == "model.bin" else 16
        if _file_ok(local, min_size):
            continue
        _log(f"Descargando {name}…")
        _download_file(_hf_url(name), local)
        written.append(name)
    if not asr_ready():
        raise RuntimeError("Transcriptor incompleto.")
    _log("Listo faster-whisper tiny")
    return written


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def cache_path_for(audio_path: str) -> Path:
    return cache_dir() / f"{file_sha256(audio_path)}.json"


def load_cached_transcript(audio_path: str) -> dict | None:
    if not audio_path or not os.path.isfile(audio_path):
        return None
    path = cache_path_for(audio_path)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or not data.get("lines"):
        return None
    return data


def save_cached_transcript(audio_path: str, payload: dict) -> Path:
    path = cache_path_for(audio_path)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def normalize_lyric_line(text: str) -> str:
    return _SPACE.sub(" ", (text or "").strip()).casefold()


def lines_from_transcript(payload: dict | None) -> list[str]:
    if not payload:
        return []
    lines = []
    for item in payload.get("lines") or []:
        text = str(item.get("text") or "").strip()
        if text:
            lines.append(text)
    return lines


def transcript_text(payload: dict | None) -> str:
    return "\n".join(lines_from_transcript(payload))


def timings_from_transcript(payload: dict | None) -> list[tuple[float, float]]:
    out = []
    if not payload:
        return out
    for item in payload.get("lines") or []:
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        start = float(item.get("start") or 0.0)
        end = float(item.get("end") or start)
        out.append((start, max(start + 0.05, end)))
    return out


def _vocal_rms(path: str) -> float:
    wave, _sr = audio_io.load(path, mono=True, sr=ASR_SR)
    wave = np.asarray(wave, dtype=np.float32)
    if wave.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(wave))))


def _load_mono_16k(path: str) -> np.ndarray:
    wave, _sr = audio_io.load(path, mono=True, sr=ASR_SR)
    return np.asarray(wave, dtype=np.float32)


def _group_words_into_lines(words: list[dict], max_gap: float = 0.55) -> list[dict]:
    lines: list[dict] = []
    current: list[dict] = []

    def flush():
        if not current:
            return
        text = " ".join(str(item.get("word") or "").strip() for item in current).strip()
        text = _SPACE.sub(" ", text)
        if not text:
            current.clear()
            return
        lines.append(
            {
                "text": text,
                "start": float(current[0]["start"]),
                "end": float(current[-1]["end"]),
                "words": list(current),
            }
        )
        current.clear()

    for item in words:
        token = str(item.get("word") or "").strip()
        if not token:
            continue
        start = float(item.get("start") or 0.0)
        end = float(item.get("end") or start)
        if current and start - float(current[-1]["end"]) > max_gap:
            flush()
        current.append({"word": token, "start": start, "end": max(start, end)})
        if token[-1:] in ".!?…":
            flush()
    flush()
    return lines


def _lines_from_segments(segments) -> list[dict]:
    words: list[dict] = []
    fallback: list[dict] = []
    for segment in segments:
        text = str(getattr(segment, "text", "") or "").strip()
        start = float(getattr(segment, "start", 0.0) or 0.0)
        end = float(getattr(segment, "end", start) or start)
        seg_words = getattr(segment, "words", None) or []
        if seg_words:
            for word in seg_words:
                token = str(getattr(word, "word", "") or "").strip()
                if not token:
                    continue
                words.append(
                    {
                        "word": token,
                        "start": float(getattr(word, "start", start) or start),
                        "end": float(getattr(word, "end", end) or end),
                    }
                )
        elif text:
            fallback.append(
                {
                    "text": text,
                    "start": start,
                    "end": max(start + 0.05, end),
                    "words": [],
                }
            )
    if words:
        grouped = _group_words_into_lines(words)
        if grouped:
            return grouped
    return fallback


def transcribe_vocal(
    audio_path: str,
    *,
    language: str | None = "es",
    force: bool = False,
    progress=None,
) -> dict:
    """Transcribe a vocal stem. Spanish by default; language=None auto-detects."""
    if not audio_path or not os.path.isfile(audio_path):
        raise ValueError("Falta la voz para transcribir la letra.")
    if not force:
        cached = load_cached_transcript(audio_path)
        if cached:
            return cached
    if _vocal_rms(audio_path) < 0.004:
        raise ValueError(NO_VOCALS)
    if not asr_ready():
        try:
            import voicestudio

            if voicestudio.enabled():
                text = voicestudio.transcribe(
                    audio_path, language=None if not language or language == "auto" else language
                )
                lines = []
                for raw in str(text or "").splitlines() or [text]:
                    line = _SPACE.sub(" ", str(raw or "")).strip()
                    if line:
                        lines.append(
                            {"text": line, "start": 0.0, "end": 0.05, "words": []}
                        )
                if not lines:
                    raise ValueError(NO_VOCALS)
                payload = {
                    "source": os.path.abspath(audio_path),
                    "sha256": file_sha256(audio_path),
                    "language": language or "es",
                    "lines": lines,
                    "engine": "voicestudio",
                }
                save_cached_transcript(audio_path, payload)
                return payload
        except ValueError:
            raise
        except Exception:
            pass
        raise ValueError(MISSING_ASR)
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise ValueError(
            "Falta faster-whisper en esta instalación. Reinstalá la app."
        ) from exc

    if progress:
        try:
            progress(0.15, desc="Cargando transcriptor…")
        except Exception:
            pass

    model = WhisperModel(
        str(asr_dir()),
        device="cpu",
        compute_type="int8",
        local_files_only=True,
    )
    audio = _load_mono_16k(audio_path)
    lang = None if not language or language == "auto" else language
    if progress:
        try:
            progress(0.35, desc="Transcribiendo la letra original…")
        except Exception:
            pass
    segments, info = model.transcribe(
        audio,
        language=lang,
        word_timestamps=True,
        vad_filter=True,
        beam_size=5,
        condition_on_previous_text=False,
    )
    lines = _lines_from_segments(list(segments))
    if not lines:
        raise ValueError(NO_VOCALS)
    detected = getattr(info, "language", None) or lang or "es"
    payload = {
        "source": os.path.abspath(audio_path),
        "sha256": file_sha256(audio_path),
        "language": detected,
        "lines": lines,
    }
    save_cached_transcript(audio_path, payload)
    if progress:
        try:
            progress(1.0, desc="Letra original lista")
        except Exception:
            pass
    return payload
