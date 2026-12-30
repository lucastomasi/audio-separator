"""Dataset QC, loudness, overtraining pick. App venv: numpy/soundfile."""
from __future__ import annotations

import os
import re

import numpy as np
import soundfile as sf

import audio_io

MIN_CLIP_SEC = 0.40
MAX_CLIP_SEC = 12.0
TARGET_RMS = 0.08
CLIP_PEAK = 0.99
QUIET_RMS = 0.008

TRAIN_PRESETS = {
    "rapido": {"epochs": 12, "sample_rate": 40000, "label": "Rápido"},
    "calidad": {"epochs": 30, "sample_rate": 40000, "label": "Calidad"},
    "maxima": {"epochs": 60, "sample_rate": 48000, "label": "Máxima"},
}


def train_preset(name: str | None) -> dict:
    key = (name or "calidad").strip().lower()
    aliases = {
        "rápido": "rapido",
        "rapido": "rapido",
        "calidad": "calidad",
        "máxima": "maxima",
        "maxima": "maxima",
        "Rápido": "rapido",
        "Calidad": "calidad",
        "Máxima": "maxima",
    }
    key = aliases.get(name or "", key)
    return dict(TRAIN_PRESETS.get(key) or TRAIN_PRESETS["calidad"])


def _mono(wave) -> np.ndarray:
    audio = np.asarray(wave, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=0 if audio.shape[0] <= 8 else 1)
    return audio.reshape(-1)


def clip_stats(path: str) -> dict | None:
    try:
        wave, sr = audio_io.load(path, mono=True, sr=None)
    except Exception:
        return None
    audio = _mono(wave)
    if audio.size == 0 or sr <= 0:
        return None
    duration = audio.size / float(sr)
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(np.square(audio)) + 1e-12))
    silent = float(np.mean(np.abs(audio) < 0.01))
    return {
        "path": path,
        "sr": int(sr),
        "duration": duration,
        "peak": peak,
        "rms": rms,
        "silent_ratio": silent,
        "clipped": peak >= CLIP_PEAK,
        "too_short": duration < MIN_CLIP_SEC,
        "too_quiet": rms < QUIET_RMS,
        "too_silent": silent > 0.92,
    }


def is_usable_clip(stats: dict | None) -> bool:
    if not stats:
        return False
    if stats["too_short"] or stats["too_quiet"] or stats["too_silent"]:
        return False
    return True


def normalize_loudness_file(src: str, dest: str, target_rms: float = TARGET_RMS) -> str:
    wave, sr = audio_io.load(src, mono=True, sr=None)
    audio = _mono(wave)
    rms = float(np.sqrt(np.mean(np.square(audio)) + 1e-12))
    if rms > 1e-6:
        audio = audio * (float(target_rms) / rms)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.95:
        audio = audio / peak * 0.95
    os.makedirs(os.path.dirname(os.path.abspath(dest)) or ".", exist_ok=True)
    sf.write(dest, audio.astype(np.float32), int(sr))
    return dest


def dataset_report(paths: list[str]) -> dict:
    rows = []
    usable = 0.0
    rejected = 0
    for path in paths or []:
        stats = clip_stats(path)
        if stats is None:
            rejected += 1
            continue
        ok = is_usable_clip(stats)
        stats["usable"] = ok
        rows.append(stats)
        if ok:
            usable += float(stats["duration"])
        else:
            rejected += 1
    minutes = usable / 60.0
    quality = "insuficiente"
    if minutes >= 10:
        quality = "excelente"
    elif minutes >= 4:
        quality = "buena"
    elif minutes >= 1.5:
        quality = "justa"
    return {
        "clips": len(rows),
        "rejected": rejected,
        "usable_seconds": round(usable, 2),
        "usable_minutes": round(minutes, 2),
        "quality": quality,
        "rows": rows,
    }


def format_report(report: dict) -> str:
    minutes = float(report.get("usable_minutes") or 0)
    quality = report.get("quality") or "insuficiente"
    rejected = int(report.get("rejected") or 0)
    clips = int(report.get("clips") or 0)
    text = (
        f"Dataset: {minutes:.1f} min útiles en {clips} archivo(s). "
        f"Calidad: {quality}."
    )
    if rejected:
        text += f" Descarté {rejected} clip(s) cortos, mudos o saturados."
    if minutes < 1.5:
        text += " Con menos de 1,5 min el clon sale inestable."
    elif minutes < 4:
        text += " Con 4–10 min suele quedar más fiel."
    return text


_EPOCH_RE = re.compile(
    r"lowest_value=([0-9.]+)\s+\(epoch\s+(\d+)\s+and\s+step\s+(\d+)\)",
    re.I,
)
_FINAL_RE = re.compile(
    r"Lowest generator loss:\s*([0-9.]+)\s+at epoch\s+(\d+),\s+step\s+(\d+)",
    re.I,
)
_GEN_RE = re.compile(r"epoch=(\d+).*loss gen", re.I)


def parse_best_checkpoint(log_text: str) -> dict | None:
    """Read Applio train log and return the epoch with lowest generator loss."""
    best = None
    for match in _FINAL_RE.finditer(log_text or ""):
        best = {
            "loss": float(match.group(1)),
            "epoch": int(match.group(2)),
            "step": int(match.group(3)),
        }
    if best:
        return best
    last = None
    for match in _EPOCH_RE.finditer(log_text or ""):
        last = {
            "loss": float(match.group(1)),
            "epoch": int(match.group(2)),
            "step": int(match.group(3)),
        }
    return last


def overtraining_warning(log_text: str, best: dict | None) -> str | None:
    if not best:
        return None
    last_epoch = None
    for match in re.finditer(r"epoch=(\d+)", log_text or ""):
        last_epoch = int(match.group(1))
    if last_epoch is None:
        return None
    if last_epoch >= int(best["epoch"]) + 10:
        return (
            f"El mejor checkpoint fue epoch {best['epoch']} "
            f"(loss {best['loss']}). Seguir hasta {last_epoch} puede sobreentrenar."
        )
    return None


def pick_weight_for_epoch(paths: list[str], epoch: int, step: int | None = None) -> str | None:
    scored = []
    for path in paths or []:
        name = os.path.basename(path)
        match = re.search(r"_(\d+)e_(\d+)s\.pth$", name)
        if not match:
            continue
        file_epoch = int(match.group(1))
        file_step = int(match.group(2))
        scored.append((abs(file_epoch - int(epoch)), abs(file_step - int(step or file_step)), path))
    if not scored:
        return None
    scored.sort()
    return scored[0][2]
