"""Post-conversion polish and quality metrics. Local CPU, no extra models."""
from __future__ import annotations

import os

import numpy as np
import soundfile as sf

import audio_io
from vc_pitch import estimate_f0_track, f0_rmse, median_voiced_f0

PREVIEW_SECONDS = 8.0
TARGET_LUFS_RMS = 0.08


def _mono(wave) -> np.ndarray:
    audio = np.asarray(wave, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=0 if audio.shape[0] <= 8 else 1)
    return np.ascontiguousarray(audio.reshape(-1), dtype=np.float32)


def load_mono(path: str, sr: int | None = None):
    wave, file_sr = audio_io.load(path, mono=True, sr=sr)
    return _mono(wave), int(file_sr)


def write_wav(path: str, wave, sr: int) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    audio = _mono(wave)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.99:
        audio = audio / peak * 0.99
    sf.write(path, audio, int(sr))
    return os.path.abspath(path)


def extract_preview_clip(src: str, dest: str, seconds: float = PREVIEW_SECONDS) -> str:
    """Highest-energy window, for A/B before converting the whole song."""
    wave, sr = load_mono(src, sr=None)
    take = min(wave.size, max(1, int(float(seconds) * sr)))
    start = 0
    if wave.size > take:
        hop = max(1, take // 4)
        best = -1.0
        for offset in range(0, wave.size - take + 1, hop):
            energy = float(np.mean(np.abs(wave[offset : offset + take])))
            if energy > best:
                best = energy
                start = offset
    clip = wave[start : start + take]
    if clip.size < int(0.3 * sr):
        clip = wave[:take] if wave.size else np.zeros(int(sr), dtype=np.float32)
    return write_wav(dest, clip, sr)


def _rms(wave) -> float:
    audio = _mono(wave)
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio)) + 1e-12))


def match_loudness(converted, reference) -> np.ndarray:
    out = _mono(converted)
    ref_rms = _rms(reference)
    out_rms = _rms(out)
    if ref_rms <= 1e-6 or out_rms <= 1e-6:
        return out
    gain = ref_rms / out_rms
    gain = max(0.0625, min(16.0, gain))
    return (out * gain).astype(np.float32)


def deess(wave, sr: int, amount: float = 0.35) -> np.ndarray:
    """Gentle high-band ducking around sibilants (4–10 kHz)."""
    audio = _mono(wave)
    if audio.size < 32 or amount <= 0:
        return audio
    from scipy.signal import butter, sosfilt

    nyquist = max(1000.0, float(sr) / 2.0)
    low = min(4000.0, nyquist * 0.45)
    high = min(10000.0, nyquist * 0.95)
    if high <= low + 100:
        return audio
    sos = butter(2, [low / nyquist, high / nyquist], btype="band", output="sos")
    band = sosfilt(sos, audio).astype(np.float32)
    envelope = np.abs(band)
    thresh = float(np.percentile(envelope, 85)) + 1e-6
    duck = np.clip((envelope - thresh) / (thresh * 2.0), 0.0, 1.0) * float(amount)
    return (audio - band * duck).astype(np.float32)


def gentle_compress(wave, threshold: float = 0.35, ratio: float = 2.2) -> np.ndarray:
    audio = _mono(wave)
    mag = np.abs(audio)
    over = mag > threshold
    if not np.any(over):
        return audio
    compressed = audio.copy()
    excess = mag[over] - threshold
    compressed[over] = np.sign(audio[over]) * (threshold + excess / float(ratio))
    return compressed.astype(np.float32)


def high_shelf_air(wave, sr: int, gain_db: float = 1.5) -> np.ndarray:
    audio = _mono(wave)
    if audio.size < 32 or abs(gain_db) < 0.05:
        return audio
    from scipy.signal import butter, sosfilt

    nyquist = max(1000.0, float(sr) / 2.0)
    cutoff = min(8000.0, nyquist * 0.85)
    sos = butter(1, cutoff / nyquist, btype="high", output="sos")
    air = sosfilt(sos, audio).astype(np.float32)
    gain = 10.0 ** (float(gain_db) / 20.0) - 1.0
    return (audio + air * gain).astype(np.float32)


def formant_shift(wave, sr: int, semitones: float) -> np.ndarray:
    """Cheap cepstral formant warp. 0 leaves the audio unchanged."""
    audio = _mono(wave)
    shift = float(semitones or 0.0)
    if abs(shift) < 0.05 or audio.size < 64:
        return audio
    factor = 2.0 ** (shift / 12.0)
    n_fft = 1024
    hop = 256
    window = np.hanning(n_fft).astype(np.float32)
    out = np.zeros_like(audio)
    norm = np.zeros_like(audio)
    for start in range(0, max(1, audio.size - n_fft), hop):
        frame = audio[start : start + n_fft]
        if frame.size < n_fft:
            frame = np.pad(frame, (0, n_fft - frame.size))
        spec = np.fft.rfft(frame * window)
        mag = np.abs(spec)
        phase = np.angle(spec)
        freqs = np.linspace(0.0, 1.0, mag.size)
        warped = np.interp(np.clip(freqs / factor, 0.0, 1.0), freqs, mag)
        rebuilt = np.fft.irfft(warped * np.exp(1j * phase), n=n_fft).astype(np.float32)
        out[start : start + n_fft] += rebuilt * window
        norm[start : start + n_fft] += window * window
    voiced = norm > 1e-6
    out[voiced] /= norm[voiced]
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    src_peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1e-6 and src_peak > 1e-6:
        out *= src_peak / peak
    return out.astype(np.float32)


def restore_unvoiced(converted, original, sr: int, mix: float = 0.65) -> np.ndarray:
    """Put original breaths / silence back where the source is unvoiced."""
    conv = _mono(converted)
    orig = _mono(original)
    n = min(conv.size, orig.size)
    if n <= 0:
        return conv
    conv = conv[:n].copy()
    orig = orig[:n]
    hop = 256
    f0 = estimate_f0_track(orig, sr, hop=hop)
    strength = max(0.0, min(1.0, float(mix)))
    for index, freq in enumerate(f0):
        a = index * hop
        b = min(n, a + hop)
        if a >= n:
            break
        energy = float(np.mean(np.abs(orig[a:b])))
        if freq <= 0 and energy < 0.04:
            conv[a:b] = (1.0 - strength) * conv[a:b] + strength * orig[a:b]
        elif freq <= 0 and energy >= 0.04:
            # Breath: keep a bit of original air.
            breath = min(0.45, strength)
            conv[a:b] = (1.0 - breath) * conv[a:b] + breath * orig[a:b]
    if conv.size < _mono(converted).size:
        tail = _mono(converted)[n:]
        conv = np.concatenate([conv, tail])
    return conv.astype(np.float32)


def post_process_vocal(
    converted_path: str,
    reference_path: str | None,
    dest: str,
    *,
    enable: bool = True,
    deess_amount: float = 0.35,
    compress: bool = True,
    air_db: float = 1.5,
    loudness_match: bool = True,
    formant_semitones: float = 0.0,
    keep_unvoiced: bool = True,
) -> str:
    wave, sr = load_mono(converted_path, sr=None)
    reference = None
    if reference_path and os.path.isfile(reference_path):
        reference, _ = load_mono(reference_path, sr=sr)
    if abs(float(formant_semitones or 0.0)) >= 0.05:
        wave = formant_shift(wave, sr, formant_semitones)
    if enable:
        if keep_unvoiced and reference is not None:
            wave = restore_unvoiced(wave, reference, sr)
        wave = deess(wave, sr, amount=deess_amount)
        if compress:
            wave = gentle_compress(wave)
        wave = high_shelf_air(wave, sr, gain_db=air_db)
        if loudness_match and reference is not None:
            wave = match_loudness(wave, reference)
    return write_wav(dest, wave, sr)


def spectral_embedding(wave, sr: int, bands: int = 24) -> np.ndarray:
    """Tiny log-mel-ish embedding for local speaker similarity, no extra weights."""
    audio = _mono(wave)
    if audio.size < 64:
        return np.zeros(bands, dtype=np.float32)
    n_fft = 1024
    hop = 512
    window = np.hanning(n_fft).astype(np.float32)
    specs = []
    for start in range(0, max(1, audio.size - n_fft), hop):
        frame = audio[start : start + n_fft]
        if frame.size < n_fft:
            break
        mag = np.abs(np.fft.rfft(frame * window))
        specs.append(mag)
    if not specs:
        mag = np.abs(np.fft.rfft(np.pad(audio, (0, max(0, n_fft - audio.size)))[:n_fft] * window))
        specs = [mag]
    stacked = np.mean(np.stack(specs, axis=0), axis=0)
    edges = np.linspace(0, stacked.size, bands + 1).astype(int)
    feat = []
    for i in range(bands):
        sl = stacked[edges[i] : max(edges[i] + 1, edges[i + 1])]
        feat.append(float(np.log(np.mean(sl) + 1e-8)))
    vec = np.asarray(feat, dtype=np.float32)
    norm = float(np.linalg.norm(vec) + 1e-8)
    return vec / norm


def cosine_similarity(a, b) -> float:
    left = np.asarray(a, dtype=np.float32).reshape(-1)
    right = np.asarray(b, dtype=np.float32).reshape(-1)
    n = min(left.size, right.size)
    if n <= 0:
        return 0.0
    left = left[:n]
    right = right[:n]
    denom = float(np.linalg.norm(left) * np.linalg.norm(right) + 1e-8)
    return float(np.dot(left, right) / denom)


def click_score(wave, sr: int) -> float:
    """Mean absolute second difference. Lower is smoother."""
    audio = _mono(wave)
    if audio.size < 4:
        return 0.0
    delta = np.diff(audio, n=2)
    return float(np.mean(np.abs(delta)))


def measure_conversion(
    source_path: str,
    converted_path: str,
    *,
    pitch: int = 0,
    reference_path: str | None = None,
) -> dict:
    src, sr = load_mono(source_path, sr=16000)
    conv, _ = load_mono(converted_path, sr=16000)
    src_f0 = estimate_f0_track(src, 16000)
    conv_f0 = estimate_f0_track(conv, 16000)
    ref_path = reference_path or source_path
    ref, _ = load_mono(ref_path, sr=16000)
    similarity = cosine_similarity(
        spectral_embedding(ref, 16000), spectral_embedding(conv, 16000)
    )
    return {
        "speaker_similarity": round(similarity, 4),
        "f0_rmse_hz": round(f0_rmse(src_f0, conv_f0, pitch_semitones=pitch), 3),
        "click_score": round(click_score(conv, 16000), 6),
        "source_median_f0": round(median_voiced_f0(src, 16000), 2),
        "converted_median_f0": round(median_voiced_f0(conv, 16000), 2),
        "sample_rate": sr,
    }
