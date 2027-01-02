"""Local lyric transcription for Cambiar letra. No mid-job download."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

import audio_io
from spanish_syllables import syllabify_word

ASR_SR = 16000
MODEL_FILES = ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt")
MODELS = {
    "tiny": {
        "repo": "Systran/faster-whisper-tiny",
        "dirname": "faster-whisper-tiny",
        "min_bin": 1_000_000,
        "label": "faster-whisper tiny",
    },
    "small": {
        "repo": "Systran/faster-whisper-small",
        "dirname": "faster-whisper-small",
        "min_bin": 10_000_000,
        "label": "faster-whisper small",
    },
    "medium": {
        "repo": "Systran/faster-whisper-medium",
        "dirname": "faster-whisper-medium",
        "min_bin": 20_000_000,
        "label": "faster-whisper medium",
    },
}
DEFAULT_INSTALL = "small"
MISSING_ASR = (
    "Falta el transcriptor de letra. En Ajustes pulsá Instalar transcriptor "
    "(faster-whisper small, local, sin bajar a mitad del trabajo)."
)
NO_VOCALS = "No encontré voz cantada para transcribir. Separá la voz o cargá otra canción."
LINE_MISMATCH = (
    "Dejá una línea por frase, igual que la letra original. "
    "Así cada cambio reemplaza exactamente esa frase."
)

_SPACE = re.compile(r"\s+")


def asr_root() -> Path:
    from app_env import data_dir

    path = Path(data_dir()) / "library" / "models" / "asr"
    path.mkdir(parents=True, exist_ok=True)
    return path


def model_dir(name: str) -> Path:
    spec = MODELS.get(name) or MODELS["tiny"]
    path = asr_root() / spec["dirname"]
    path.mkdir(parents=True, exist_ok=True)
    return path


def asr_dir() -> Path:
    """Directory of the best installed model, else the install target (small)."""
    chosen = installed_model() or DEFAULT_INSTALL
    return model_dir(chosen)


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


def model_ready(name: str) -> bool:
    spec = MODELS.get(name)
    if not spec:
        return False
    root = model_dir(name)
    min_bin = int(spec["min_bin"])
    return all(
        _file_ok(root / fname, 16 if fname != "model.bin" else min_bin)
        for fname in MODEL_FILES
    )


def installed_model() -> str | None:
    for name in ("medium", "small", "tiny"):
        if model_ready(name):
            return name
    return None


def asr_ready() -> bool:
    return installed_model() is not None


def missing_asr_assets() -> list[str]:
    if asr_ready():
        return []
    return [MODELS[DEFAULT_INSTALL]["label"]]


def asr_status_line() -> str:
    name = installed_model()
    if name:
        return f"Transcriptor de letra listo ({MODELS[name]['label']}, local)."
    return MISSING_ASR


def _hf_url(repo: str, filename: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/main/{filename}"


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


def install_asr_assets(log=None, size: str | None = None) -> list[str]:
    """Download faster-whisper weights into data_dir. Only missing files.

    Default is small (mejor letra cantada en Intel). tiny queda de respaldo
    si ya estaba. medium es opcional: size='medium'.
    """

    def _log(msg: str):
        if log:
            log(msg)

    wanted = (size or DEFAULT_INSTALL).strip().lower()
    if wanted not in MODELS:
        wanted = DEFAULT_INSTALL
    written: list[str] = []
    # Keep tiny available as a light fallback, then install the requested size.
    order = []
    if wanted != "tiny":
        order.append("tiny")
    order.append(wanted)
    for name in order:
        spec = MODELS[name]
        dest = model_dir(name)
        if model_ready(name):
            _log(f"OK {spec['label']}")
            continue
        for fname in MODEL_FILES:
            local = dest / fname
            min_size = int(spec["min_bin"]) if fname == "model.bin" else 16
            if _file_ok(local, min_size):
                continue
            _log(f"Descargando {spec['label']} / {fname}…")
            _download_file(_hf_url(spec["repo"], fname), local)
            written.append(f"{name}/{fname}")
        if not model_ready(name) and name == wanted:
            raise RuntimeError("Transcriptor incompleto.")
        if model_ready(name):
            _log(f"Listo {spec['label']}")
    if not asr_ready():
        raise RuntimeError("Transcriptor incompleto.")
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
    model = installed_model() or "none"
    return cache_dir() / f"{file_sha256(audio_path)}.{model}.json"


def _legacy_cache_path(audio_path: str) -> Path:
    return cache_dir() / f"{file_sha256(audio_path)}.json"


def load_cached_transcript(audio_path: str) -> dict | None:
    if not audio_path or not os.path.isfile(audio_path):
        return None
    for path in (cache_path_for(audio_path), _legacy_cache_path(audio_path)):
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and data.get("lines"):
            return data
    return None


def save_cached_transcript(audio_path: str, payload: dict) -> Path:
    path = cache_path_for(audio_path)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    # Keep the legacy name so older jobs still find a transcript.
    legacy = _legacy_cache_path(audio_path)
    if not legacy.is_file():
        legacy.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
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


def words_from_transcript(payload: dict | None) -> list[list[dict]]:
    out = []
    if not payload:
        return out
    for item in payload.get("lines") or []:
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        out.append(list(item.get("words") or []))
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


def refine_word_times(audio: np.ndarray, words: list[dict], sr: int = ASR_SR) -> list[dict]:
    """Nudge Whisper word bounds toward local energy onsets (forced alignment-lite)."""
    if audio.size == 0 or not words:
        return words
    hop = max(32, int(0.01 * sr))
    env = []
    for i in range(0, audio.size, hop):
        frame = audio[i : i + hop]
        env.append(float(np.mean(np.abs(frame))) if frame.size else 0.0)
    env = np.asarray(env, dtype=np.float32)
    if env.size == 0:
        return words
    thresh = max(0.008, float(np.median(env) * 1.4))
    refined = []
    for item in words:
        start = float(item.get("start") or 0.0)
        end = float(item.get("end") or start)
        a = max(0, int(start * sr / hop) - 4)
        b = min(env.size - 1, int(end * sr / hop) + 4)
        window = env[a : b + 1]
        if window.size:
            voiced = np.where(window >= thresh)[0]
            if voiced.size:
                start = (a + int(voiced[0])) * hop / float(sr)
                end = (a + int(voiced[-1]) + 1) * hop / float(sr)
        token = str(item.get("word") or "").strip()
        syllables = syllabify_word(token)
        refined.append(
            {
                "word": token,
                "start": start,
                "end": max(start + 0.02, end),
                "syllables": syllables,
            }
        )
    return refined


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
        current.append(
            {
                "word": token,
                "start": start,
                "end": max(start, end),
                "syllables": item.get("syllables") or syllabify_word(token),
            }
        )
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

            if voicestudio.remote_ready() and not voicestudio.local_ready():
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

    chosen = installed_model() or DEFAULT_INSTALL
    model = WhisperModel(
        str(model_dir(chosen)),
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
    for line in lines:
        line["words"] = refine_word_times(audio, list(line.get("words") or []))
        if line["words"]:
            line["start"] = float(line["words"][0]["start"])
            line["end"] = float(line["words"][-1]["end"])
    detected = getattr(info, "language", None) or lang or "es"
    payload = {
        "source": os.path.abspath(audio_path),
        "sha256": file_sha256(audio_path),
        "language": detected,
        "engine": MODELS[chosen]["label"],
        "lines": lines,
    }
    save_cached_transcript(audio_path, payload)
    if progress:
        try:
            progress(1.0, desc="Letra original lista")
        except Exception:
            pass
    return payload
