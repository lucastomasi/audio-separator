"""Objective metrics for Cambiar letra. Local numpy/scipy, optional ASR."""
from __future__ import annotations

import numpy as np

from singing_align import load_mono, phrase_metrics, yin_f0_track
from vc_pitch import f0_rmse

SR = 44100


def _logmel(wave, sr: int, n_mels: int = 40) -> np.ndarray:
    audio = np.asarray(wave, dtype=np.float32).reshape(-1)
    n_fft = 1024
    hop = 256
    if audio.size < n_fft:
        audio = np.pad(audio, (0, n_fft - audio.size))
    window = np.hanning(n_fft).astype(np.float32)
    frames = []
    for start in range(0, audio.size - n_fft + 1, hop):
        spec = np.abs(np.fft.rfft(audio[start : start + n_fft] * window)) ** 2
        frames.append(spec)
    spec = np.stack(frames, axis=1) if frames else np.zeros((n_fft // 2 + 1, 1))
    # Mel filterbank (Slaney-ish), no librosa.
    n_freq = spec.shape[0]
    mel_min = 0.0
    mel_max = 2595.0 * np.log10(1.0 + (sr / 2.0) / 700.0)
    mels = np.linspace(mel_min, mel_max, n_mels + 2)
    hz = 700.0 * (10 ** (mels / 2595.0) - 1.0)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_freq), dtype=np.float32)
    for i in range(n_mels):
        left, center, right = bins[i], bins[i + 1], bins[i + 2]
        for j in range(left, center):
            if 0 <= j < n_freq and center != left:
                fb[i, j] = (j - left) / float(center - left)
        for j in range(center, right):
            if 0 <= j < n_freq and right != center:
                fb[i, j] = (right - j) / float(right - center)
    mel = np.dot(fb, spec)
    return np.log(np.maximum(mel, 1e-8))


def speaker_embedding(path: str, sr: int = SR) -> np.ndarray:
    wave = load_mono(path, sr=sr)
    mel = _logmel(wave, sr)
    mean = mel.mean(axis=1)
    std = mel.std(axis=1)
    vec = np.concatenate([mean, std]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec = vec / norm
    return vec


def speaker_similarity(path_a: str, path_b: str) -> float:
    a = speaker_embedding(path_a)
    b = speaker_embedding(path_b)
    return float(np.dot(a, b))


def wer(reference: str, hypothesis: str) -> float:
    ref = [tok for tok in (reference or "").casefold().split() if tok]
    hyp = [tok for tok in (hypothesis or "").casefold().split() if tok]
    if not ref:
        return 0.0 if not hyp else 1.0
    dp = np.zeros((len(ref) + 1, len(hyp) + 1), dtype=np.int32)
    for i in range(len(ref) + 1):
        dp[i, 0] = i
    for j in range(len(hyp) + 1):
        dp[0, j] = j
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + cost)
    return float(dp[len(ref), len(hyp)]) / float(len(ref))


def melody_rmse(original_path: str, converted_path: str) -> float:
    original = load_mono(original_path)
    converted = load_mono(converted_path)
    n = min(original.size, converted.size)
    return f0_rmse(yin_f0_track(original[:n], SR), yin_f0_track(converted[:n], SR))


def summarize_pair(original_path: str, converted_path: str, target_text: str | None = None) -> dict:
    metrics = phrase_metrics(original_path, converted_path)
    metrics["speaker_similarity"] = speaker_similarity(original_path, converted_path)
    metrics["f0_rmse_hz"] = melody_rmse(original_path, converted_path)
    if target_text:
        metrics["target_text"] = target_text
    return metrics
