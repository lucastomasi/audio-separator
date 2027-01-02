"""Swap song lyrics onto the original melodic bed. Local only."""
from __future__ import annotations

import os
import subprocess
import tempfile

import numpy as np
import soundfile as sf

import audio_io
import diarize
from remix import remix_to_wav
from youtube_lib import ffmpeg_binary

SR = 44100
ATEMPO_MIN = 0.75
ATEMPO_MAX = 1.35
NO_LYRICS = "Escribí la letra nueva, una frase por línea."
NO_SONG = "Falta la canción o el instrumental."
SILENCE_RMS = 0.008
NEAR_SILENT_FRAC = 0.75
LINE_GAIN_MIN = 1.0 / 32.0
LINE_GAIN_MAX = 32.0


def work_dir() -> str:
    from app_env import data_dir

    path = os.path.join(data_dir(), "lyric_output")
    os.makedirs(path, exist_ok=True)
    return path


def split_lyric_lines(text: str) -> list[str]:
    lines = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if line:
            lines.append(line)
    if not lines and (text or "").strip():
        lines = [text.strip()]
    return lines


def detect_vocal_intervals(vocal_path: str) -> list[tuple[float, float]]:
    duration = float(audio_io.get_duration(filename=vocal_path))
    ffmpeg = ffmpeg_binary()
    if not ffmpeg:
        raise ValueError("No encuentro ffmpeg.")
    cmd = [
        ffmpeg,
        "-i",
        vocal_path,
        "-af",
        "silencedetect=noise=-35dB:d=0.35",
        "-f",
        "null",
        "-",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    stderr = (result.stderr or "") + (result.stdout or "")
    starts, ends = diarize.parse_silence_times(stderr)
    regions = diarize.speech_regions(duration, starts, ends)
    if not regions:
        regions = [(0.0, duration)]
    return regions


def assign_lines_to_intervals(
    lines: list[str], intervals: list[tuple[float, float]]
) -> list[tuple[str, float, float]]:
    if not lines:
        raise ValueError(NO_LYRICS)
    if not intervals:
        raise ValueError("No encontré frases de voz en la canción.")
    if len(lines) == len(intervals):
        return [(line, start, end) for line, (start, end) in zip(lines, intervals)]
    t0 = intervals[0][0]
    t1 = intervals[-1][1]
    span = max(0.05, t1 - t0)
    weights = [max(1, len(line)) for line in lines]
    total = float(sum(weights))
    assigned = []
    cursor = t0
    for index, line in enumerate(lines):
        if index == len(lines) - 1:
            end = t1
        else:
            end = cursor + span * (weights[index] / total)
        assigned.append((line, cursor, max(cursor + 0.05, end)))
        cursor = end
    return assigned


def _atempo_filter(ratio: float) -> str:
    ratio = max(ATEMPO_MIN, min(ATEMPO_MAX, float(ratio)))
    parts = []
    remain = ratio
    while remain > 2.0:
        parts.append("atempo=2.0")
        remain /= 2.0
    while remain < 0.5:
        parts.append("atempo=0.5")
        remain /= 0.5
    parts.append(f"atempo={remain:.4f}")
    return ",".join(parts)


def _mono(wave) -> np.ndarray:
    audio = np.asarray(wave, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=0 if audio.shape[0] <= 8 else 1)
    return np.ascontiguousarray(audio.reshape(-1), dtype=np.float32)


def _load_mono(path: str) -> np.ndarray:
    wave, _ = audio_io.load(path, mono=True, sr=SR)
    return _mono(wave)


def _rms(wave) -> float:
    audio = _mono(wave)
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio)) + 1e-12))


def silent_fraction(wave, hop_ms: float = 10.0, thresh: float = 0.01) -> float:
    audio = _mono(wave)
    hop = max(1, int(SR * float(hop_ms) / 1000.0))
    n = max(1, audio.size // hop)
    quiet = 0
    for index in range(n):
        frame = audio[index * hop : (index + 1) * hop]
        if _rms(frame) < thresh:
            quiet += 1
    return quiet / float(n)


def clip_is_near_silent(path: str, original_path: str | None = None) -> bool:
    if not path or not os.path.isfile(str(path)):
        return True
    wave = _load_mono(path)
    if wave.size == 0 or _rms(wave) < SILENCE_RMS:
        return True
    frac = silent_fraction(wave)
    if original_path and os.path.isfile(str(original_path)):
        orig = _load_mono(original_path)
        orig_frac = silent_fraction(orig) if orig.size else 1.0
        if orig_frac < 0.50 and frac >= NEAR_SILENT_FRAC:
            return True
        if _rms(orig) >= 0.02 and _rms(wave) < 0.25 * _rms(orig) and frac >= 0.60:
            return True
    elif frac >= NEAR_SILENT_FRAC:
        return True
    return False


def trim_silence(wave, thresh: float = SILENCE_RMS, pad_sec: float = 0.04) -> np.ndarray:
    audio = _mono(wave)
    if audio.size == 0:
        return audio
    hop = max(1, int(0.01 * SR))
    first = None
    last = None
    for offset in range(0, audio.size, hop):
        if _rms(audio[offset : offset + hop]) >= thresh:
            if first is None:
                first = offset
            last = offset + hop
    if first is None:
        return audio
    pad = int(pad_sec * SR)
    start = max(0, first - pad)
    end = min(audio.size, (last or audio.size) + pad)
    return audio[start:end]


def fit_wave_to_samples(wave, need: int) -> np.ndarray:
    audio = _mono(wave)
    need = max(1, int(need))
    if audio.size == 0:
        return np.zeros(need, dtype=np.float32)
    if audio.size == need:
        return audio
    try:
        from singing_align import stretch_wave

        return stretch_wave(audio, SR, need)
    except Exception:
        if audio.size < need:
            return np.pad(audio, (0, need - audio.size)).astype(np.float32)
        idx = np.linspace(0, audio.size - 1, need)
        return np.interp(idx, np.arange(audio.size), audio).astype(np.float32)


def match_line_to_original(clip_wave, original_wave) -> np.ndarray:
    out = _mono(clip_wave).copy()
    ref = _mono(original_wave)
    n = min(out.size, ref.size) if ref.size else out.size
    if n <= 0:
        return out
    out = out[:n]
    ref = ref[:n] if ref.size else ref
    orig_rms = _rms(ref) if ref.size else 0.0
    out_rms = _rms(out)
    if orig_rms <= 1e-6 or out_rms <= 1e-6:
        return out.astype(np.float32)
    gain = float(np.clip(orig_rms / out_rms, LINE_GAIN_MIN, LINE_GAIN_MAX))
    out = out * gain
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.99:
        out = out * (0.99 / peak)
    return out.astype(np.float32)


def conform_clip_to_slot(
    clip_path: str,
    original_path: str,
    start: float,
    end: float,
    dest: str,
    *,
    trim: bool = False,
) -> str:
    clip = _load_mono(clip_path)
    if trim:
        trimmed = trim_silence(clip)
        if _rms(trimmed) >= SILENCE_RMS:
            clip = trimmed
    need = max(1, int(round(max(0.05, float(end) - float(start)) * SR)))
    fitted = fit_wave_to_samples(clip, need)
    if original_path and os.path.isfile(str(original_path)):
        orig = _load_mono(original_path)
        if orig.size != need:
            orig = fit_wave_to_samples(orig, need)
        fitted = match_line_to_original(fitted, orig)
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    sf.write(dest, fitted, SR)
    return dest


def fit_duration(src: str, dest: str, target_sec: float, *, trim: bool = False) -> str:
    current = float(audio_io.get_duration(filename=src) or 0.0)
    target_sec = max(0.05, float(target_sec))
    if current <= 0:
        raise ValueError("La síntesis no produjo audio.")
    wave, _ = audio_io.load(src, mono=True, sr=SR)
    wave = _mono(wave)
    if trim:
        trimmed = trim_silence(wave)
        if _rms(trimmed) >= SILENCE_RMS:
            wave = trimmed
    need = int(round(target_sec * SR))
    try:
        wave = fit_wave_to_samples(wave, need)
    except Exception:
        ffmpeg = ffmpeg_binary()
        if not ffmpeg:
            raise ValueError("No encuentro ffmpeg.")
        ratio = current / target_sec
        cmd = [ffmpeg, "-y", "-i", src]
        if abs(current - target_sec) > 0.04:
            cmd.extend(["-filter:a", _atempo_filter(ratio)])
        cmd.extend(["-ar", str(SR), "-ac", "1", dest])
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode != 0 or not os.path.isfile(dest):
            raise ValueError("No pude ajustar la duración de la voz nueva.")
        wave, _ = audio_io.load(dest, mono=True, sr=SR)
        wave = fit_wave_to_samples(wave, need)
    sf.write(dest, wave, SR)
    return dest


def assemble_vocal(
    clips: list[tuple[str, float, float]], total_sec: float, dest: str
) -> str:
    total = int(round(max(total_sec, 0.05) * SR))
    canvas = np.zeros(total, dtype=np.float32)
    for path, start, end in clips:
        wave, _ = audio_io.load(path, mono=True, sr=SR)
        wave = _mono(wave)
        a = max(0, int(round(float(start) * SR)))
        slot_end = int(round(float(end) * SR)) if end is not None else a + wave.shape[0]
        b = min(total, max(a, slot_end))
        need = b - a
        if need <= 0:
            continue
        piece = fit_wave_to_samples(wave, need)
        fade = min(int(0.04 * SR), piece.shape[0] // 4, need)
        if fade > 1:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            existing = canvas[a : a + fade]
            if float(np.max(np.abs(existing))) > 1e-5:
                piece = piece.copy()
                piece[:fade] = existing * (1.0 - ramp) + piece[:fade] * ramp
                canvas[a : a + fade] = 0
        canvas[a:b] += piece
    peak = float(np.max(np.abs(canvas))) if canvas.size else 0.0
    if peak > 0.99:
        canvas = canvas / peak * 0.99
    sf.write(dest, canvas, SR)
    return dest


def _ensure_stems(song_path, vocal_path, inst_path, work):
    vocal = vocal_path if vocal_path and os.path.isfile(str(vocal_path)) else None
    inst = inst_path if inst_path and os.path.isfile(str(inst_path)) else None
    if vocal and inst:
        return vocal, inst
    source = song_path if song_path and os.path.isfile(str(song_path)) else None
    if not source:
        raise ValueError(NO_SONG)
    from uvr_runtime import process_uvr_task

    result = process_uvr_task(
        orig_song_path=source,
        main_vocals=False,
        dereverb=False,
        song_id="letra",
        only_voiceless=False,
    )
    got_vocal = vocal
    got_inst = inst
    if isinstance(result, (list, tuple)):
        if len(result) >= 5 and result[4]:
            got_vocal = got_vocal or result[4]
        elif result and result[0]:
            got_vocal = got_vocal or result[0]
        if len(result) >= 2 and result[1]:
            got_inst = got_inst or result[1]
    if not got_vocal or not os.path.isfile(str(got_vocal)):
        raise ValueError("No salió la voz original.")
    if not got_inst or not os.path.isfile(str(got_inst)):
        raise ValueError("No salió el instrumental original.")
    vocal_copy = os.path.join(work, "vocal_orig.wav")
    inst_copy = os.path.join(work, "inst_orig.wav")
    _to_wav(got_vocal, vocal_copy)
    _to_wav(got_inst, inst_copy)
    return vocal_copy, inst_copy


def _to_wav(src: str, dest: str) -> str:
    wave, _ = audio_io.load(src, mono=False, sr=SR)
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    if wave.ndim == 1:
        sf.write(dest, wave, SR)
    else:
        sf.write(dest, np.asarray(wave).T, SR)
    return dest


def _ref_clip(vocal_path: str, dest: str, seconds: float = 10.0) -> str:
    wave, _ = audio_io.load(vocal_path, mono=True, sr=S3_SR)
    take = min(wave.shape[0], int(seconds * S3_SR))
    start = 0
    if wave.shape[0] > take:
        hop = max(1, take // 4)
        best = -1.0
        for offset in range(0, wave.shape[0] - take + 1, hop):
            window = wave[offset : offset + take]
            energy = float(np.mean(np.abs(window)))
            silent = float(np.mean(np.abs(window) < 0.01))
            score = energy * (1.0 - silent)
            if score > best:
                best = score
                start = offset
    clip = wave[start : start + take]
    if clip.size < int(0.4 * S3_SR):
        clip = wave[:take] if wave.size else np.zeros(int(S3_SR), dtype=np.float32)
    sf.write(dest, clip, S3_SR)
    return dest


S3_SR = 24000


def _copy_vocal_slice(vocal_path: str, start: float, end: float, dest: str) -> str:
    wave, _ = audio_io.load(vocal_path, mono=True, sr=SR)
    a = max(0, int(round(float(start) * SR)))
    b = min(wave.shape[0], int(round(float(end) * SR)))
    clip = wave[a:b] if b > a else np.zeros(int(0.08 * SR), dtype=np.float32)
    sf.write(dest, clip, SR)
    return dest


def _write_mono(path: str, wave) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    sf.write(path, _mono(wave), SR)
    return path


def _trim_tts_file(path: str) -> str:
    wave = _load_mono(path)
    trimmed = trim_silence(wave)
    if trimmed.size and _rms(trimmed) >= SILENCE_RMS:
        _write_mono(path, trimmed)
    return path


def _fallback_original_line(
    vocal_path: str, start: float, end: float, dest: str, index: int, warnings: list[str]
) -> str:
    _copy_vocal_slice(vocal_path, start, end, dest)
    warnings.append(
        f"La frase {index + 1} salió muda o falló; dejé la voz original y conviene regenerarla."
    )
    return dest


def render_changed_line(
    *,
    index: int,
    line: str,
    start: float,
    end: float,
    work: str,
    vocal_path: str,
    original_text: str | None,
    synthesize,
    model: str | None,
    pitch: int = 0,
    melody_strength: float = 0.92,
    warnings: list[str] | None = None,
    prefix: str = "line",
) -> str:
    """TTS → sing → fit → optional RVC → slot fill + loudness match.

    Retries once when TTS/sing/RVC produce near-silence. Falls back to the
    original phrase and records a warning if the line still fails.
    """
    warnings = warnings if warnings is not None else []
    slot = max(0.08, float(end) - float(start))
    orig_slice = os.path.join(work, f"{prefix}_{index:03d}_orig.wav")
    _copy_vocal_slice(vocal_path, start, end, orig_slice)
    fitted = os.path.join(work, f"{prefix}_{index:03d}.wav")

    def _attempt(tag: str) -> str | None:
        raw = os.path.join(work, f"{prefix}_{index:03d}_{tag}_raw.wav")
        synthesize(line, raw)
        if clip_is_near_silent(raw, orig_slice):
            return None
        _trim_tts_file(raw)
        sung = os.path.join(work, f"{prefix}_{index:03d}_{tag}_sung.wav")
        try:
            from singing_align import sing_line

            sing_line(
                raw,
                orig_slice,
                sung,
                new_text=line,
                original_text=original_text,
            )
            source = sung
        except Exception:
            source = raw
        staged = os.path.join(work, f"{prefix}_{index:03d}_{tag}_fit.wav")
        fit_duration(source, staged, slot, trim=source == raw)
        if clip_is_near_silent(staged, orig_slice):
            fit_duration(raw, staged, slot, trim=True)
        voiced = staged
        if model and os.path.isfile(str(model)):
            from rvc_engine import convert_voice

            strength = float(melody_strength or 0.0)
            if strength <= 0:
                strength = 0.92
            try:
                voiced = convert_voice(
                    staged,
                    model,
                    pitch=int(pitch or 0),
                    copy_downloads=False,
                    guide_f0_audio=orig_slice if strength > 0 else None,
                    melody_strength=strength,
                )
            except Exception:
                voiced = staged
        conformed = os.path.join(work, f"{prefix}_{index:03d}_{tag}_ok.wav")
        conform_clip_to_slot(voiced, orig_slice, start, end, conformed, trim=False)
        if clip_is_near_silent(conformed, orig_slice):
            return None
        return conformed

    rendered = _attempt("a")
    if rendered is None:
        rendered = _attempt("b")
    if rendered is None:
        return _fallback_original_line(vocal_path, start, end, fitted, index, warnings)
    wave = _load_mono(rendered)
    _write_mono(fitted, wave)
    return fitted


def align_edited_lines(
    new_lines: list[str],
    original_lines: list[str] | None,
    timings: list[tuple[float, float]] | None,
    vocal_path: str,
) -> list[tuple[str, float, float, bool]]:
    """Map each edited line to the original phrase timing.

    Returns (new_text, start, end, unchanged).
    """
    if original_lines and timings and len(original_lines) == len(timings):
        if len(new_lines) != len(original_lines):
            from lyrics_asr import LINE_MISMATCH

            raise ValueError(LINE_MISMATCH)
        from lyrics_asr import normalize_lyric_line

        aligned = []
        for new, old, (start, end) in zip(new_lines, original_lines, timings):
            unchanged = normalize_lyric_line(new) == normalize_lyric_line(old)
            aligned.append((new, float(start), float(end), unchanged))
        return aligned
    intervals = detect_vocal_intervals(vocal_path)
    assigned = assign_lines_to_intervals(new_lines, intervals)
    return [(line, start, end, False) for line, start, end in assigned]


def swap_lyrics(
    lyrics: str,
    *,
    song_path: str | None = None,
    vocal_path: str | None = None,
    instrumental_path: str | None = None,
    ref_audio_path: str | None = None,
    mode: str = "zero-shot",
    rvc_model: str | None = None,
    language: str = "es",
    melody_strength: float = 0.0,
    pitch: int = 0,
    voice_db: float = 0.0,
    instrumental_db: float = 0.0,
    original_lyrics: str | None = None,
    phrase_timings: list[tuple[float, float]] | None = None,
    progress=None,
) -> dict:
    import tts_clone

    lines = split_lyric_lines(lyrics)
    if not lines:
        raise ValueError(NO_LYRICS)
    work = tempfile.mkdtemp(prefix="letra_", dir=work_dir())
    vocal, inst = _ensure_stems(song_path, vocal_path, instrumental_path, work)
    if progress:
        try:
            progress(0.15, desc="Buscando frases…")
        except Exception:
            pass
    original_lines = split_lyric_lines(original_lyrics or "")
    assigned = align_edited_lines(lines, original_lines or None, phrase_timings, vocal)
    ref = ref_audio_path if ref_audio_path and os.path.isfile(str(ref_audio_path)) else None
    if not ref:
        ref = _ref_clip(vocal, os.path.join(work, "ref.wav"))
    clips = []
    warnings: list[str] = []
    mode_key = (mode or "zero-shot").lower()
    use_rvc = "rvc" in mode_key or "biblioteca" in mode_key
    use_studio = "voicestudio" in mode_key or "omnivoice" in mode_key
    needs_tts = any(not unchanged for _line, _start, _end, unchanged in assigned)
    remote = False
    try:
        import voicestudio

        if use_studio:
            remote = voicestudio.local_ready() or voicestudio.remote_ready()
        else:
            remote = voicestudio.remote_ready() and not voicestudio.local_ready()
    except Exception:
        remote = False
    if needs_tts and use_studio and not remote:
        raise ValueError(
            "Falta el motor VoiceStudio. Pulsá Instalar motor VoiceStudio "
            "en Ajustes > Instalación."
        )
    if needs_tts and not remote and not use_studio:
        if use_rvc and not (
            tts_clone.chatterbox_ready()
            or tts_clone.piper_ready()
            or tts_clone._hf_token()
        ):
            raise ValueError(tts_clone.MISSING_TTS)
        if not use_rvc and not tts_clone.chatterbox_ready() and not tts_clone._hf_token():
            raise ValueError(tts_clone.MISSING_TTS)
    for index, (line, start, end, unchanged) in enumerate(assigned):
        if progress:
            try:
                progress(0.2 + 0.5 * index / max(1, len(assigned)), desc="Armando frases…")
            except Exception:
                pass
        fitted = os.path.join(work, f"line_{index:03d}.wav")
        if unchanged:
            _copy_vocal_slice(vocal, start, end, fitted)
            clips.append((fitted, start, end, True))
            continue
        try:
            from occupancy import raise_if_cancelled

            raise_if_cancelled()
        except ImportError:
            pass

        def _synthesize(text, dest, _index=index):
            used_remote = False
            if use_studio or remote:
                try:
                    import voicestudio

                    if use_rvc:
                        voicestudio.speak(text, dest, language=language or "es")
                    elif ref:
                        ref_text = None
                        if original_lines and _index < len(original_lines):
                            ref_text = original_lines[_index]
                        voicestudio.clone(
                            text, ref, dest, language=language or "es", ref_text=ref_text
                        )
                    else:
                        voicestudio.speak(text, dest, language=language or "es")
                    used_remote = True
                except Exception:
                    if use_studio:
                        raise
                    used_remote = False
            if not used_remote:
                tts_clone.synthesize_line(
                    text,
                    mode="chatterbox" if tts_clone.chatterbox_ready() else (
                        "piper" if use_rvc else "chatterbox"
                    ),
                    ref_audio_path=ref,
                    language=language or "es",
                    out_path=dest,
                )

        old_text = original_lines[index] if index < len(original_lines) else None
        line_model = None
        keep_original_phrases = bool(original_lines and phrase_timings)
        if (
            rvc_model
            and os.path.isfile(str(rvc_model))
            and keep_original_phrases
        ):
            line_model = rvc_model
        fitted = render_changed_line(
            index=index,
            line=line,
            start=start,
            end=end,
            work=work,
            vocal_path=vocal,
            original_text=old_text,
            synthesize=_synthesize,
            model=line_model,
            pitch=int(pitch or 0),
            melody_strength=float(melody_strength or 0.0),
            warnings=warnings,
        )
        clips.append((fitted, start, end, False))
    inst_dur = float(audio_io.get_duration(filename=inst))
    model = rvc_model if rvc_model and os.path.isfile(str(rvc_model)) else None
    keep_original_phrases = bool(original_lines and phrase_timings)
    clips_for_mix = [(path, start, end) for path, start, end, _unchanged in clips]
    raw_vocal = os.path.join(work, "new_vocal_raw.wav")
    assemble_vocal(clips_for_mix, inst_dur, raw_vocal)
    voiced = raw_vocal
    if model and not keep_original_phrases:
        if progress:
            try:
                progress(0.78, desc="Pasando la voz clonada…")
            except Exception:
                pass
        from rvc_engine import convert_voice

        strength = float(melody_strength or 0.0)
        if strength <= 0:
            strength = 0.92
        voiced = convert_voice(
            raw_vocal,
            model,
            pitch=int(pitch or 0),
            copy_downloads=False,
            guide_f0_audio=vocal if strength > 0 else None,
            melody_strength=strength,
        )
        matched = os.path.join(work, "new_vocal_matched.wav")
        conform_clip_to_slot(voiced, vocal, 0.0, inst_dur, matched, trim=False)
        voiced = matched
    elif int(pitch or 0) != 0:
        voiced = raw_vocal
    voice_out = os.path.join(work_dir(), "letra-voz.wav")
    _to_wav(voiced, voice_out)
    final_wav = os.path.join(work_dir(), "letra-final.wav")
    remix_to_wav(
        voice_out,
        inst,
        final_wav,
        delay_milliseconds=0,
        match_duration=True,
        voice_db=float(voice_db or 0),
        instrumental_db=float(instrumental_db or 0),
    )
    session = {
        "work": work,
        "vocal_orig": vocal,
        "inst_orig": inst,
        "voice": voice_out,
        "final": final_wav,
        "lines": [
            {
                "index": index,
                "text": assigned[index][0],
                "start": assigned[index][1],
                "end": assigned[index][2],
                "unchanged": assigned[index][3],
                "clip": clips[index][0] if index < len(clips) else None,
            }
            for index in range(len(assigned))
        ],
        "original_lyrics": original_lyrics or "",
        "new_lyrics": lyrics,
        "mode": mode_key,
        "rvc_model": model,
        "language": language or "es",
        "melody_strength": float(melody_strength or 0.0),
        "pitch": int(pitch or 0),
        "warnings": list(warnings),
    }
    _save_session(session)
    if progress:
        try:
            progress(1.0, desc="Listo")
        except Exception:
            pass
    return {
        "voice": voice_out,
        "final": final_wav,
        "work": work,
        "vocal_orig": vocal,
        "inst_orig": inst,
        "session": session,
        "warnings": list(warnings),
    }


def session_path() -> str:
    return os.path.join(work_dir(), "letra-sesion.json")


def _save_session(payload: dict) -> str:
    import json

    path = session_path()
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return path


def load_session() -> dict | None:
    import json

    path = session_path()
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def preview_line(index: int, which: str = "nueva") -> str:
    session = load_session()
    if not session:
        raise ValueError("Primero cambiá la letra para poder escuchar una frase.")
    lines = session.get("lines") or []
    idx = int(index)
    if idx < 0 or idx >= len(lines):
        raise ValueError("Elegí una frase de la lista.")
    item = lines[idx]
    dest = os.path.join(work_dir(), f"letra-preview-{which}.wav")
    if which == "original":
        _copy_vocal_slice(
            session["vocal_orig"], float(item["start"]), float(item["end"]), dest
        )
        return dest
    clip = item.get("clip")
    if clip and os.path.isfile(str(clip)):
        _to_wav(clip, dest)
        return dest
    raise ValueError("No hay audio nuevo para esa frase.")


def remix_session(session: dict | None = None, voice_db: float = 0.0, instrumental_db: float = 0.0) -> dict:
    session = session or load_session()
    if not session:
        raise ValueError("No hay una sesión de Cambiar letra.")
    clips = []
    work = session.get("work") or work_dir()
    vocal_orig = session.get("vocal_orig")
    for index, item in enumerate(session.get("lines") or []):
        clip = item.get("clip")
        if clip and os.path.isfile(str(clip)):
            start = float(item["start"])
            end = float(item["end"])
            dest = os.path.join(work, f"line_{index:03d}_remix.wav")
            orig_slice = os.path.join(work, f"line_{index:03d}_orig.wav")
            if vocal_orig and os.path.isfile(str(vocal_orig)):
                _copy_vocal_slice(vocal_orig, start, end, orig_slice)
                conform_clip_to_slot(clip, orig_slice, start, end, dest, trim=False)
                clips.append((dest, start, end))
            else:
                clips.append((clip, start, end))
    inst = session["inst_orig"]
    inst_dur = float(audio_io.get_duration(filename=inst))
    raw_vocal = os.path.join(session.get("work") or work_dir(), "new_vocal_raw.wav")
    assemble_vocal(clips, inst_dur, raw_vocal)
    voice_out = os.path.join(work_dir(), "letra-voz.wav")
    _to_wav(raw_vocal, voice_out)
    final_wav = os.path.join(work_dir(), "letra-final.wav")
    remix_to_wav(
        voice_out,
        inst,
        final_wav,
        delay_milliseconds=0,
        match_duration=True,
        voice_db=float(voice_db or 0),
        instrumental_db=float(instrumental_db or 0),
    )
    session["voice"] = voice_out
    session["final"] = final_wav
    _save_session(session)
    return {"voice": voice_out, "final": final_wav, "session": session}


def replace_line_clip(index: int, clip_path: str, unchanged: bool = False) -> dict:
    session = load_session()
    if not session:
        raise ValueError("No hay una sesión de Cambiar letra.")
    lines = session.get("lines") or []
    idx = int(index)
    if idx < 0 or idx >= len(lines):
        raise ValueError("Elegí una frase de la lista.")
    item = lines[idx]
    start = float(item["start"])
    end = float(item["end"])
    work = session.get("work") or work_dir()
    orig_slice = os.path.join(work, f"line_{idx:03d}_orig.wav")
    _copy_vocal_slice(session["vocal_orig"], start, end, orig_slice)
    dest = os.path.join(work, f"line_{idx:03d}_replaced.wav")
    conform_clip_to_slot(clip_path, orig_slice, start, end, dest, trim=False)
    lines[idx]["clip"] = dest
    lines[idx]["unchanged"] = bool(unchanged)
    session["lines"] = lines
    _save_session(session)
    return remix_session(session)


def keep_original_line(index: int) -> dict:
    session = load_session()
    if not session:
        raise ValueError("No hay una sesión de Cambiar letra.")
    lines = session.get("lines") or []
    idx = int(index)
    if idx < 0 or idx >= len(lines):
        raise ValueError("Elegí una frase de la lista.")
    item = lines[idx]
    dest = os.path.join(session.get("work") or work_dir(), f"line_{idx:03d}_keep.wav")
    _copy_vocal_slice(session["vocal_orig"], float(item["start"]), float(item["end"]), dest)
    item["previous_clip"] = item.get("clip")
    return replace_line_clip(idx, dest, unchanged=True)


def regenerate_line(
    index: int,
    new_text: str,
    *,
    mode: str = "zero-shot",
    rvc_model: str | None = None,
    ref_audio_path: str | None = None,
    language: str = "es",
    melody_strength: float = 0.92,
    pitch: int = 0,
) -> dict:
    import tts_clone

    session = load_session()
    if not session:
        raise ValueError("Primero cambiá la letra; después podés regenerar una frase.")
    lines = session.get("lines") or []
    idx = int(index)
    if idx < 0 or idx >= len(lines):
        raise ValueError("Elegí una frase de la lista.")
    text = (new_text or "").strip()
    if not text:
        raise ValueError(NO_LYRICS)
    item = lines[idx]
    work = session.get("work") or work_dir()
    start = float(item["start"])
    end = float(item["end"])
    use_rvc = "rvc" in (mode or "").lower() or "biblioteca" in (mode or "").lower()
    use_studio = "voicestudio" in (mode or "").lower() or "omnivoice" in (mode or "").lower()
    ref = ref_audio_path if ref_audio_path and os.path.isfile(str(ref_audio_path)) else None
    if not ref:
        ref = _ref_clip(session["vocal_orig"], os.path.join(work, "ref.wav"))

    def _synthesize(line_text, dest):
        if use_studio:
            import voicestudio

            if ref:
                voicestudio.clone(line_text, ref, dest, language=language or "es")
            else:
                voicestudio.speak(line_text, dest, language=language or "es")
            return
        tts_clone.synthesize_line(
            line_text,
            mode="piper" if use_rvc else "chatterbox",
            ref_audio_path=ref,
            language=language or "es",
            out_path=dest,
        )

    original_lines = split_lyric_lines(session.get("original_lyrics") or "")
    old_text = original_lines[idx] if idx < len(original_lines) else None
    model = rvc_model if rvc_model and os.path.isfile(str(rvc_model)) else session.get("rvc_model")
    warnings: list[str] = []
    fitted = render_changed_line(
        index=idx,
        line=text,
        start=start,
        end=end,
        work=work,
        vocal_path=session["vocal_orig"],
        original_text=old_text,
        synthesize=_synthesize,
        model=model if model and os.path.isfile(str(model)) else None,
        pitch=int(pitch or 0),
        melody_strength=float(melody_strength or 0.92),
        warnings=warnings,
        prefix="regen",
    )
    dest = os.path.join(work, f"line_{idx:03d}_regen.wav")
    _write_mono(dest, _load_mono(fitted))
    item["previous_clip"] = item.get("clip")
    item["text"] = text
    item["clip"] = dest
    item["unchanged"] = False
    session["lines"] = lines
    if warnings:
        session["warnings"] = list(session.get("warnings") or []) + warnings
    _save_session(session)
    result = remix_session(session)
    result["warnings"] = warnings
    return result


def undo_line(index: int) -> dict:
    session = load_session()
    if not session:
        raise ValueError("No hay una sesión de Cambiar letra.")
    lines = session.get("lines") or []
    idx = int(index)
    if idx < 0 or idx >= len(lines):
        raise ValueError("Elegí una frase de la lista.")
    previous = lines[idx].get("previous_clip")
    if not previous or not os.path.isfile(str(previous)):
        raise ValueError("No hay un cambio anterior para deshacer en esa frase.")
    lines[idx]["clip"], lines[idx]["previous_clip"] = previous, lines[idx].get("clip")
    session["lines"] = lines
    _save_session(session)
    return remix_session(session)
