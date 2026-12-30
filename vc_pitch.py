"""Pitch helpers for Convertir. App venv only: numpy/scipy, no torch."""
from __future__ import annotations

import math

import numpy as np

F0_MIN = 70.0
F0_MAX = 800.0
HOP = 256


def _mono(wave) -> np.ndarray:
    audio = np.asarray(wave, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=0 if audio.shape[0] <= 8 else 1)
    return audio.reshape(-1)


def estimate_f0_track(wave, sr: int, hop: int = HOP) -> np.ndarray:
    """Autocorrelation F0 per hop. Unvoiced frames are 0."""
    audio = _mono(wave)
    sr = int(sr or 16000)
    hop = max(64, int(hop))
    if audio.size < hop * 2:
        return np.zeros(1, dtype=np.float32)
    n_frames = 1 + max(0, (audio.size - hop) // hop)
    f0 = np.zeros(n_frames, dtype=np.float32)
    min_lag = max(2, int(sr / F0_MAX))
    max_lag = min(hop - 1, int(sr / F0_MIN))
    if max_lag <= min_lag:
        return f0
    window = np.hanning(hop).astype(np.float32)
    for index in range(n_frames):
        frame = audio[index * hop : index * hop + hop]
        if frame.size < hop:
            break
        if float(np.max(np.abs(frame))) < 0.01:
            continue
        framed = (frame - float(np.mean(frame))) * window
        corr = np.correlate(framed, framed, mode="full")[hop - 1 :]
        if corr[0] <= 1e-9:
            continue
        segment = corr[min_lag : max_lag + 1]
        lag = int(np.argmax(segment)) + min_lag
        peak = float(corr[lag] / corr[0])
        if peak < 0.35:
            continue
        f0[index] = float(sr) / float(lag)
    return f0


def median_voiced_f0(wave, sr: int) -> float:
    track = estimate_f0_track(wave, sr)
    voiced = track[track > 0]
    if voiced.size < 3:
        return 0.0
    return float(np.median(voiced))


def hz_to_midi(hz: float) -> float:
    if hz <= 0:
        return 0.0
    return 69.0 + 12.0 * math.log2(hz / 440.0)


def suggest_pitch_shift(source_hz: float, target_hz: float, limit: int = 12) -> int:
    """Semitone shift that maps source median F0 toward the target voice."""
    if source_hz <= 0 or target_hz <= 0:
        return 0
    delta = 12.0 * math.log2(target_hz / source_hz)
    shift = int(round(delta))
    return max(-int(limit), min(int(limit), shift))


def model_target_hz(model_info: dict | None) -> float:
    """Guess a target median F0 from stored model metadata."""
    info = model_info or {}
    for key in ("median_f0", "target_f0", "f0_median"):
        try:
            value = float(info.get(key) or 0)
        except (TypeError, ValueError):
            value = 0.0
        if value > 0:
            return value
    gender = str(info.get("voice_gender") or info.get("gender") or "").lower()
    if gender in {"f", "female", "mujer", "femenina"}:
        return 220.0
    if gender in {"m", "male", "hombre", "masculina"}:
        return 130.0
    sr = info.get("sr") or info.get("sample_rate") or 0
    try:
        sr = int(sr)
    except (TypeError, ValueError):
        sr = 0
    # 48 kHz models are often studio singers; keep a neutral mid target.
    if sr >= 48000:
        return 175.0
    return 165.0


def f0_rmse(source_f0, converted_f0, pitch_semitones: int = 0) -> float:
    """RMSE in Hz after applying the conversion pitch shift to the source."""
    src = np.asarray(source_f0, dtype=np.float64).reshape(-1)
    dst = np.asarray(converted_f0, dtype=np.float64).reshape(-1)
    n = min(src.size, dst.size)
    if n <= 0:
        return 0.0
    src = src[:n] * (2.0 ** (float(pitch_semitones) / 12.0))
    dst = dst[:n]
    voiced = (src > 0) & (dst > 0)
    if not np.any(voiced):
        return 0.0
    err = src[voiced] - dst[voiced]
    return float(np.sqrt(np.mean(err * err)))
