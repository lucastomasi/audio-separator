"""Speech-to-singing alignment for Cambiar letra. numpy/scipy/pedalboard only."""
from __future__ import annotations

import os

import numpy as np
import soundfile as sf

import audio_io
from spanish_syllables import syllabify_line
from vc_pitch import HOP, estimate_f0_track, f0_rmse

SR = 44100
FMIN = 70.0
FMAX = 900.0


def _mono(wave) -> np.ndarray:
    audio = np.asarray(wave, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=0 if audio.shape[0] <= 8 else 1)
    return np.ascontiguousarray(audio.reshape(-1), dtype=np.float32)


def load_mono(path: str, sr: int = SR) -> np.ndarray:
    wave, _ = audio_io.load(path, mono=True, sr=sr)
    return _mono(wave)


def write_wav(path: str, wave, sr: int = SR) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    audio = _mono(wave)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.99:
        audio = audio / peak * 0.99
    sf.write(path, audio, int(sr))
    return os.path.abspath(path)


def yin_f0_track(wave, sr: int, hop: int = HOP) -> np.ndarray:
    """YIN F0. Window is long enough for low notes at 44.1 kHz."""
    audio = _mono(wave)
    sr = int(sr or SR)
    hop = max(64, int(hop))
    win = max(hop * 4, int(sr / FMIN) + 8, 1024)
    if audio.size < win:
        audio = np.pad(audio, (0, win - audio.size))
    n_frames = 1 + max(0, (audio.size - win) // hop)
    f0 = np.zeros(max(1, n_frames), dtype=np.float32)
    min_tau = max(2, int(sr / FMAX))
    max_tau = min(win // 2, int(sr / FMIN))
    if max_tau <= min_tau:
        return f0
    for index in range(n_frames):
        frame = audio[index * hop : index * hop + win]
        if frame.size < win or float(np.max(np.abs(frame))) < 0.012:
            continue
        framed = (frame - float(np.mean(frame))).astype(np.float64)
        nfft = 1 << (2 * win - 1).bit_length()
        spec = np.fft.rfft(framed, nfft)
        corr = np.fft.irfft(spec * np.conjugate(spec), nfft)[: max_tau + 1]
        energy = np.concatenate([[0.0], np.cumsum(framed * framed)])
        diff = np.zeros(max_tau + 1, dtype=np.float64)
        total = energy[win]
        for tau in range(1, max_tau + 1):
            left = energy[win - tau]
            right = total - energy[tau]
            diff[tau] = left + right - 2.0 * corr[tau]
        cmnd = np.ones_like(diff)
        running = 0.0
        for tau in range(1, max_tau + 1):
            running += diff[tau]
            cmnd[tau] = diff[tau] * tau / max(running, 1e-12)
        tau = None
        for candidate in range(min_tau, max_tau):
            if cmnd[candidate] < 0.15 and cmnd[candidate] <= cmnd[candidate + 1]:
                tau = candidate
                break
        if tau is None:
            segment = cmnd[min_tau : max_tau + 1]
            best = int(np.argmin(segment)) + min_tau
            if cmnd[best] > 0.4:
                continue
            tau = best
        # Parabolic interpolation around the chosen lag.
        if 1 <= tau < max_tau:
            a, b, c = cmnd[tau - 1], cmnd[tau], cmnd[tau + 1]
            denom = a - 2 * b + c
            if abs(denom) > 1e-12:
                tau = tau + 0.5 * (a - c) / denom
        f0[index] = float(sr) / float(tau)
    return f0


def _smooth_f0(track: np.ndarray) -> np.ndarray:
    out = np.asarray(track, dtype=np.float32).copy()
    if out.size < 3:
        return out
    voiced = out > 0
    for i in range(1, out.size - 1):
        if not voiced[i]:
            continue
        window = out[max(0, i - 2) : i + 3]
        vals = window[window > 0]
        if vals.size:
            out[i] = float(np.median(vals))
    return out


def stretch_wave(wave, sr: int, target_samples: int) -> np.ndarray:
    audio = _mono(wave)
    target_samples = max(1, int(target_samples))
    if audio.size == 0:
        return np.zeros(target_samples, dtype=np.float32)
    if audio.size == target_samples:
        return audio
    try:
        import pedalboard

        factor = audio.size / float(target_samples)
        stretched = pedalboard.time_stretch(
            audio,
            samplerate=float(sr),
            stretch_factor=float(factor),
            high_quality=True,
            preserve_formants=True,
        )
        out = _mono(stretched)
    except Exception:
        idx = np.linspace(0, audio.size - 1, target_samples)
        out = np.interp(idx, np.arange(audio.size), audio).astype(np.float32)
    if out.size < target_samples:
        out = np.pad(out, (0, target_samples - out.size))
    return out[:target_samples].astype(np.float32)


def _envelope(wave, hop: int) -> np.ndarray:
    audio = np.abs(_mono(wave))
    if audio.size == 0:
        return np.zeros(1, dtype=np.float32)
    n = 1 + max(0, (audio.size - 1) // hop)
    env = np.zeros(n, dtype=np.float32)
    for i in range(n):
        frame = audio[i * hop : i * hop + hop]
        env[i] = float(np.mean(frame)) if frame.size else 0.0
    kernel = np.array([0.2, 0.6, 0.2], dtype=np.float32)
    if env.size >= 3:
        env = np.convolve(env, kernel, mode="same")
    return env


def syllable_spans(wave, sr: int, expected: int) -> list[tuple[int, int]]:
    """Energy-peak syllable nuclei, then split/merge to the expected count."""
    audio = _mono(wave)
    hop = max(64, int(0.01 * sr))
    env = _envelope(audio, hop)
    expected = max(1, int(expected))
    if audio.size < hop * 2:
        return [(0, audio.size)]
    thresh = max(0.012, float(np.median(env) + 0.35 * np.std(env)))
    peaks = []
    min_gap = max(1, int(0.07 * sr / hop))
    last = -min_gap
    for i in range(1, env.size - 1):
        if env[i] >= thresh and env[i] >= env[i - 1] and env[i] >= env[i + 1]:
            if i - last >= min_gap:
                peaks.append(i)
                last = i
    if not peaks:
        peaks = [int(np.argmax(env))]
    bounds = [0]
    for left, right in zip(peaks, peaks[1:]):
        mid = (left + right) // 2
        bounds.append(mid * hop)
    bounds.append(audio.size)
    spans = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1) if bounds[i + 1] > bounds[i]]
    return _fit_span_count(spans, expected, audio.size)


def _fit_span_count(spans: list[tuple[int, int]], expected: int, total: int) -> list[tuple[int, int]]:
    items = list(spans) or [(0, total)]
    while len(items) > expected:
        lengths = [b - a for a, b in items]
        # Merge the shortest neighbour pair.
        best = 0
        best_len = lengths[0] + lengths[1]
        for i in range(len(items) - 1):
            pair = lengths[i] + lengths[i + 1]
            if pair < best_len:
                best = i
                best_len = pair
        a = items[best][0]
        b = items[best + 1][1]
        items[best : best + 2] = [(a, b)]
    while len(items) < expected:
        lengths = [b - a for a, b in items]
        idx = int(np.argmax(lengths))
        a, b = items[idx]
        mid = (a + b) // 2
        if mid <= a or mid >= b:
            break
        items[idx : idx + 1] = [(a, mid), (mid, b)]
    return items


def note_spans_from_f0(f0: np.ndarray, hop: int, sr: int, total: int) -> list[tuple[int, int]]:
    track = _smooth_f0(f0)
    need = 1 + max(0, (total - 1) // hop)
    if track.size < need:
        pad = np.full(need - track.size, track[-1] if track.size else 0.0, dtype=np.float32)
        track = np.concatenate([track, pad]) if track.size else pad
    if track.size == 0:
        return [(0, total)]
    spans = []
    start = 0
    prev_midi = None
    for i, hz in enumerate(track):
        midi = None if hz <= 0 else 69.0 + 12.0 * np.log2(max(hz, 1e-6) / 440.0)
        jump = (
            prev_midi is not None
            and midi is not None
            and abs(midi - prev_midi) >= 0.85
        )
        silence = hz <= 0 and prev_midi is not None
        if (jump or silence) and i > start:
            spans.append((start * hop, min(total, i * hop)))
            start = i
        if midi is not None:
            prev_midi = midi
        elif silence:
            prev_midi = None
    spans.append((start * hop, total))
    cleaned = [(a, b) for a, b in spans if b - a >= int(0.04 * sr)]
    return cleaned or [(0, total)]


def dtw_map(src_lens: list[int], dst_lens: list[int]) -> list[int]:
    """Map each destination syllable onto a source syllable index."""
    n = max(1, len(src_lens))
    m = max(1, len(dst_lens))
    src = np.asarray(src_lens or [1], dtype=np.float64)
    dst = np.asarray(dst_lens or [1], dtype=np.float64)
    src = src / max(src.sum(), 1.0)
    dst = dst / max(dst.sum(), 1.0)
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.0
    ptr = np.zeros((n + 1, m + 1), dtype=np.int8)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            step = abs(src[i - 1] - dst[j - 1])
            choices = (
                (cost[i - 1, j - 1], 0),
                (cost[i - 1, j], 1),
                (cost[i, j - 1], 2),
            )
            best, move = min(choices, key=lambda item: item[0])
            cost[i, j] = best + step
            ptr[i, j] = move
    i, j = n, m
    pairs = []
    while i > 0 and j > 0:
        pairs.append((i - 1, j - 1))
        move = ptr[i, j]
        if move == 0:
            i -= 1
            j -= 1
        elif move == 1:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    mapping = [0] * m
    for src_i, dst_j in pairs:
        mapping[dst_j] = src_i
    last = 0
    for j in range(m):
        if mapping[j] == 0 and j > 0 and pairs:
            mapping[j] = last
        last = mapping[j]
    return mapping


def align_tts_to_original(
    tts_wave,
    original_wave,
    sr: int,
    new_text: str,
    original_text: str | None = None,
) -> np.ndarray:
    tts = _mono(tts_wave)
    original = _mono(original_wave)
    if original.size == 0:
        return tts
    new_sylls = syllabify_line(new_text) or ["a"]
    old_sylls = syllabify_line(original_text or "") or new_sylls
    tts_spans = syllable_spans(tts, sr, len(new_sylls))
    hop = HOP
    orig_f0 = yin_f0_track(original, sr, hop=hop)
    orig_notes = note_spans_from_f0(orig_f0, hop, sr, original.size)
    orig_spans = syllable_spans(original, sr, max(len(old_sylls), len(orig_notes)))
    if len(orig_spans) != len(new_sylls):
        orig_spans = _fit_span_count(orig_spans, len(new_sylls), original.size)
    src_lens = [b - a for a, b in tts_spans]
    dst_lens = [b - a for a, b in orig_spans]
    mapping = dtw_map(src_lens, dst_lens)
    pieces = []
    for dst_i, (dst_a, dst_b) in enumerate(orig_spans):
        src_i = mapping[min(dst_i, len(mapping) - 1)]
        src_i = min(src_i, len(tts_spans) - 1)
        src_a, src_b = tts_spans[src_i]
        chunk = tts[src_a:src_b]
        pieces.append(stretch_wave(chunk, sr, max(1, dst_b - dst_a)))
    aligned = np.concatenate(pieces) if pieces else tts
    return stretch_wave(aligned, sr, original.size)


def _stft(wave, n_fft: int, hop: int):
    audio = _mono(wave)
    window = np.hanning(n_fft).astype(np.float32)
    if audio.size < n_fft:
        audio = np.pad(audio, (0, n_fft - audio.size))
    n_frames = 1 + max(0, (audio.size - n_fft) // hop)
    spec = np.empty((n_frames, n_fft // 2 + 1), dtype=np.complex64)
    for i in range(n_frames):
        frame = audio[i * hop : i * hop + n_fft] * window
        spec[i] = np.fft.rfft(frame)
    return spec, window


def _envelope_mag(mag: np.ndarray, lifter: int = 40) -> np.ndarray:
    logmag = np.log(np.maximum(mag, 1e-7))
    cep = np.fft.irfft(logmag)
    cep[lifter:-lifter] = 0
    env = np.exp(np.fft.rfft(cep).real)
    return env.astype(np.float32)


def impose_f0(source_wave, guide_wave, sr: int, hop: int = HOP) -> np.ndarray:
    """Keep the source envelope/lyrics; sing them on the guide F0 (melody + vibrato)."""
    source = _mono(source_wave)
    guide = _mono(guide_wave)
    n = min(source.size, guide.size)
    source = source[:n]
    guide = guide[:n]
    if n < hop * 4:
        return source
    n_fft = 1024
    spec, window = _stft(source, n_fft, hop)
    guide_f0 = _smooth_f0(yin_f0_track(guide, sr, hop=hop))
    source_f0 = _smooth_f0(yin_f0_track(source, sr, hop=hop))
    out = np.zeros(n + n_fft, dtype=np.float32)
    norm = np.zeros_like(out)
    win_sq = window * window
    phases = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    for i in range(spec.shape[0]):
        mag = np.abs(spec[i]).astype(np.float32)
        env = _envelope_mag(mag)
        f0 = float(guide_f0[min(i, guide_f0.size - 1)]) if guide_f0.size else 0.0
        src_f0 = float(source_f0[min(i, source_f0.size - 1)]) if source_f0.size else 0.0
        frame = np.zeros(n_fft, dtype=np.float32)
        t = np.arange(n_fft, dtype=np.float64) / float(sr)
        if f0 >= FMIN:
            harmonic = 1
            while harmonic * f0 < sr * 0.48:
                freq = harmonic * f0
                amp = float(np.interp(freq, freqs, env))
                phases[harmonic] = phases[harmonic] + 2.0 * np.pi * freq * hop / sr
                frame += (amp * np.sin(2.0 * np.pi * freq * t + phases[harmonic])).astype(
                    np.float32
                )
                harmonic += 1
            # Keep a little of the original consonants so lyrics stay intelligible.
            if src_f0 < FMIN:
                frame = 0.35 * frame + 0.65 * np.fft.irfft(spec[i], n=n_fft).astype(np.float32)
            else:
                noise = np.fft.irfft(spec[i] * (mag > np.median(mag) * 2.5), n=n_fft)
                frame = 0.82 * frame + 0.18 * noise.astype(np.float32)
        else:
            frame = np.fft.irfft(spec[i], n=n_fft).astype(np.float32)
        start = i * hop
        out[start : start + n_fft] += frame * window
        norm[start : start + n_fft] += win_sq
    voiced = norm > 1e-6
    out[voiced] /= norm[voiced]
    return out[:n].astype(np.float32)


def match_phrase(converted, original, sr: int) -> np.ndarray:
    """Match loudness envelope, gentle EQ tilt, and original breaths."""
    out = _mono(converted)
    ref = _mono(original)
    n = min(out.size, ref.size)
    out = out[:n].copy()
    ref = ref[:n]
    hop = max(64, int(0.02 * sr))
    env_out = _envelope(out, hop)
    env_ref = _envelope(ref, hop)
    gain = np.ones(out.size, dtype=np.float32)
    for i in range(min(env_out.size, env_ref.size)):
        g = env_ref[i] / max(env_out[i], 1e-4)
        g = float(np.clip(g, 0.125, 16.0))
        a = i * hop
        b = min(out.size, a + hop)
        gain[a:b] = g
    if gain.size >= 8:
        kernel = np.hanning(9).astype(np.float32)
        kernel /= kernel.sum()
        gain = np.convolve(gain, kernel, mode="same")
    out *= gain
    # Spectral tilt: match average log-magnitude in 8 bands.
    n_fft = 2048
    if n >= n_fft:
        spec_o = np.abs(np.fft.rfft(out[:n_fft] * np.hanning(n_fft)))
        spec_r = np.abs(np.fft.rfft(ref[:n_fft] * np.hanning(n_fft)))
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
        bands = [0, 200, 500, 1000, 2000, 4000, 8000, 12000, sr / 2]
        eq = np.ones_like(spec_o)
        for lo, hi in zip(bands, bands[1:]):
            mask = (freqs >= lo) & (freqs < hi)
            if not np.any(mask):
                continue
            ratio = float(np.mean(spec_r[mask]) / max(np.mean(spec_o[mask]), 1e-6))
            eq[mask] = float(np.clip(ratio, 0.5, 2.0))
        # Apply as a static filter on the whole phrase.
        full = np.fft.rfft(out)
        full_freqs = np.fft.rfftfreq(out.size, d=1.0 / sr)
        curve = np.interp(full_freqs, freqs, eq)
        out = np.fft.irfft(full * curve, n=out.size).astype(np.float32)
    # Breaths: original unvoiced energy that the new line does not cover.
    f0 = yin_f0_track(ref, sr)
    breath = np.zeros_like(ref)
    for i, hz in enumerate(f0):
        a = i * HOP
        b = min(ref.size, a + HOP)
        if hz <= 0 and float(np.mean(np.abs(ref[a:b]))) > 0.01:
            breath[a:b] = ref[a:b]
    out = out + 0.55 * breath[: out.size]
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.99:
        out = out / peak * 0.99
    return out.astype(np.float32)


def sing_line(
    tts_path: str,
    original_path: str,
    dest: str,
    *,
    new_text: str,
    original_text: str | None = None,
    sr: int = SR,
) -> str:
    tts = load_mono(tts_path, sr=sr)
    original = load_mono(original_path, sr=sr)
    aligned = align_tts_to_original(tts, original, sr, new_text, original_text)
    sung = impose_f0(aligned, original, sr)
    polished = match_phrase(sung, original, sr)
    return write_wav(dest, polished, sr)


def phrase_metrics(original_path: str, converted_path: str, sr: int = SR) -> dict:
    original = load_mono(original_path, sr=sr)
    converted = load_mono(converted_path, sr=sr)
    n = min(original.size, converted.size)
    orig_f0 = yin_f0_track(original[:n], sr)
    conv_f0 = yin_f0_track(converted[:n], sr)
    hop = HOP
    orig_on = np.where(np.abs(original[:n]) > 0.02)[0]
    conv_on = np.where(np.abs(converted[:n]) > 0.02)[0]
    timing = 0.0
    if orig_on.size and conv_on.size:
        timing = abs(int(orig_on[0]) - int(conv_on[0])) / float(sr)
    duration_err = abs(original.size - converted.size) / float(sr)
    return {
        "f0_rmse_hz": f0_rmse(orig_f0, conv_f0),
        "timing_error_sec": float(timing),
        "duration_error_sec": float(duration_err),
        "hop": hop,
    }
