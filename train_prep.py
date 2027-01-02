"""Voice-only prep before RVC train. No Gradio."""
import hashlib
import os
import shutil
import subprocess
import tempfile
import uuid

import audio_io
import diarize
import library
from rvc_train import _src_path
from youtube_lib import ffmpeg_binary

# 21 min with vocal + dereverb was 5.4 h on Intel. Vocal-only is one of those two passes.
_REF_SECONDS = 21 * 60
_REF_HOURS = 5.4 / 2
LONG_SEC = 180.0
NO_SPEECH = "No hay habla para entrenar. Paro."
NO_VOCAL = "No salió voz separada. Paro."


def eta_hours(duration_sec):
    seconds = max(0.0, float(duration_sec or 0))
    return seconds / _REF_SECONDS * _REF_HOURS


# Intel iMac CPU (owner measurement): ~25 s/it, ~75 it/epoch on 3.4 min of voice.
CPU_SEC_PER_IT = 25.0
AUDIO_SEC_PER_IT = (3.4 * 60.0) / 75.0


def train_eta_seconds(duration_sec, epochs, sec_per_it=None):
    """Honest CPU train time from dataset length and epoch count."""
    duration = max(0.0, float(duration_sec or 0))
    n_epochs = max(1, int(epochs or 1))
    pace = float(sec_per_it if sec_per_it is not None else CPU_SEC_PER_IT)
    iters = max(1.0, duration / max(AUDIO_SEC_PER_IT, 0.1))
    return n_epochs * iters * max(pace, 0.1)


def format_train_eta(duration_sec, epochs, sec_per_it=None):
    seconds = train_eta_seconds(duration_sec, epochs, sec_per_it=sec_per_it)
    minutes = seconds / 60.0
    epoch_min = train_eta_seconds(duration_sec, 1, sec_per_it=sec_per_it) / 60.0
    if minutes >= 90:
        total = f"~{minutes / 60.0:.1f} h"
    else:
        total = f"~{max(1, int(round(minutes)))} min"
    return (
        f"ETA de entrenamiento {total} "
        f"(~{epoch_min:.0f} min por epoch en esta CPU, {int(epochs or 1)} epochs)."
    )


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sep_cache_dir() -> str:
    from app_env import data_dir

    path = os.path.join(data_dir(), "RVC", "sep-cache")
    os.makedirs(path, exist_ok=True)
    return path


def cached_vocal_path(src: str, *, dereverb: bool = False) -> str:
    digest = file_sha256(src)
    suffix = "dereverb" if dereverb else "voz"
    return os.path.join(sep_cache_dir(), f"{digest}.{suffix}.wav")


def load_cached_vocal(src: str, *, dereverb: bool = False) -> str | None:
    dest = cached_vocal_path(src, dereverb=dereverb)
    if os.path.isfile(dest) and os.path.getsize(dest) > 0:
        return dest
    return None


def store_cached_vocal(src: str, vocal: str, *, dereverb: bool = False) -> str:
    dest = cached_vocal_path(src, dereverb=dereverb)
    if os.path.abspath(vocal) != os.path.abspath(dest):
        shutil.copy2(vocal, dest)
    return dest


def instrumental_energy_ratio(path: str) -> float | None:
    """Bass-band energy over total. Isolated vocals sit well below a mix."""
    try:
        wave, sr = audio_io.load(path, mono=True, sr=16000)
    except Exception:
        return None
    import numpy as np

    audio = np.asarray(wave, dtype=np.float32).reshape(-1)
    if audio.size < int(sr or 0):
        return None
    take = min(audio.size, int(sr) * 20)
    spec = np.abs(np.fft.rfft(audio[:take]))
    freqs = np.fft.rfftfreq(take, 1.0 / float(sr))
    power = spec * spec
    total = float(np.sum(power) + 1e-12)
    bass = float(np.sum(power[freqs < 150.0]))
    return bass / total


def looks_like_clean_vocal(path: str) -> bool:
    name = os.path.basename(path).casefold()
    tokens = ("voz", "vocal", "vocals", "acapella", "a_cappella")
    named = any(token in name for token in tokens)
    ratio = instrumental_energy_ratio(path)
    if ratio is None:
        return named
    if ratio <= 0.10:
        return True
    if named and ratio <= 0.18:
        return True
    return False


def names_match(given, channel):
    def norm(value):
        return "".join(c for c in (value or "").casefold() if c.isalnum())

    left, right = norm(given), norm(channel)
    if not left or not right:
        return False
    return left in right or right in left


def silence_seconds(duration, starts, ends):
    total = 0.0
    pending = list(ends)
    span = float(duration)
    for start in starts:
        end = pending.pop(0) if pending else span
        if end < start:
            continue
        total += min(end, span) - max(float(start), 0.0)
    return min(total, span)


def speech_regions_for_train(duration, starts, ends):
    span = float(duration)
    if span <= 0:
        raise ValueError(NO_SPEECH)
    if silence_seconds(span, starts, ends) >= span * 0.95:
        raise ValueError(NO_SPEECH)
    regions = diarize.speech_regions(span, starts, ends)
    spoken = sum(end - start for start, end in regions)
    if spoken < 0.4:
        raise ValueError(NO_SPEECH)
    return regions


def _silence_events(path):
    ffmpeg = ffmpeg_binary()
    if not ffmpeg:
        raise ValueError("No encuentro ffmpeg.")
    cmd = [
        ffmpeg,
        "-i",
        path,
        "-af",
        "silencedetect=noise=-35dB:d=0.35",
        "-f",
        "null",
        "-",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    stderr = (result.stderr or "") + (result.stdout or "")
    return diarize.parse_silence_times(stderr)


def _write_speech(src, regions):
    """Cut speech regions with the concat demuxer (no giant filter_complex)."""
    ffmpeg = ffmpeg_binary()
    if not ffmpeg:
        raise ValueError("No encuentro ffmpeg.")
    dest_dir = tempfile.mkdtemp(prefix="train_prep_")
    dest = os.path.join(dest_dir, "habla.wav")
    part_paths = []
    batch = 24
    for index, (start, end) in enumerate(regions):
        part = os.path.join(dest_dir, f"p{index:04d}.wav")
        cmd = [
            ffmpeg,
            "-y",
            "-ss",
            f"{float(start):.3f}",
            "-to",
            f"{float(end):.3f}",
            "-i",
            src,
            "-acodec",
            "pcm_s16le",
            part,
        ]
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode != 0 or not os.path.isfile(part) or os.path.getsize(part) == 0:
            raise ValueError(NO_SPEECH)
        part_paths.append(part)

    def _concat(paths, out_path):
        list_path = out_path + ".txt"
        with open(list_path, "w", encoding="utf-8") as handle:
            for path in paths:
                safe = path.replace("'", "'\\''")
                handle.write(f"file '{safe}'\n")
        cmd = [
            ffmpeg,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            list_path,
            "-c",
            "copy",
            out_path,
        ]
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode != 0 or not os.path.isfile(out_path) or os.path.getsize(out_path) == 0:
            raise ValueError(NO_SPEECH)

    if len(part_paths) <= batch:
        _concat(part_paths, dest)
        return dest
    merged = []
    for offset in range(0, len(part_paths), batch):
        chunk_out = os.path.join(dest_dir, f"batch_{offset:04d}.wav")
        _concat(part_paths[offset : offset + batch], chunk_out)
        merged.append(chunk_out)
    _concat(merged, dest)
    return dest


def trim_if_long(path, duration):
    if duration <= LONG_SEC:
        return path, duration
    starts, ends = _silence_events(path)
    regions = speech_regions_for_train(duration, starts, ends)
    spoken = sum(end - start for start, end in regions)
    if spoken >= duration * 0.98:
        return path, duration
    dest = _write_speech(path, regions)
    return dest, audio_io.get_duration(filename=dest)


def _prep_dir():
    from app_env import data_dir

    path = os.path.join(data_dir(), "RVC", "prep")
    os.makedirs(path, exist_ok=True)
    return path


def _keep_one(src):
    dest = os.path.join(_prep_dir(), f"{uuid.uuid4().hex}.wav")
    shutil.copy2(src, dest)
    return dest


def _drop_trim_temp(path):
    parent = os.path.dirname(os.path.abspath(path))
    if os.path.basename(parent).startswith("train_prep_"):
        shutil.rmtree(parent, ignore_errors=True)


def discard_prep_copies():
    from app_env import data_dir

    folder = os.path.join(data_dir(), "RVC", "prep")
    if os.path.isdir(folder):
        shutil.rmtree(folder, ignore_errors=True)


def separate_voice_only(path, progress=None):
    from uvr_runtime import output_dir, process_uvr_task

    song_id = hashlib.sha1(os.path.abspath(path).encode()).hexdigest()[:12]
    result = process_uvr_task(
        orig_song_path=path,
        main_vocals=False,
        dereverb=False,
        song_id=song_id,
        only_voiceless=False,
        progress=progress,
    )
    vocal = None
    if isinstance(result, (list, tuple)):
        if len(result) >= 5 and result[4]:
            vocal = result[4]
        elif result and result[0]:
            vocal = result[0]
    elif isinstance(result, str):
        vocal = result
    if not vocal or not os.path.isfile(vocal) or os.path.getsize(vocal) == 0:
        raise ValueError(NO_VOCAL)
    kept = _keep_one(vocal)
    song_dir = os.path.join(output_dir, song_id)
    if os.path.isdir(song_dir):
        shutil.rmtree(song_dir, ignore_errors=True)
    _drop_trim_temp(path)
    return os.path.abspath(kept)


def _report(progress, eta, already):
    if progress is None:
        return
    if already:
        text = "ETA estimada ~0.0 h. La voz ya está separada."
    else:
        text = f"ETA estimada ~{eta:.1f} h. Separando solo voz, sin dereverb."
    try:
        progress(0.02, desc=text)
    except TypeError:
        progress(0.02)


def _paths(files):
    found = []
    for item in files or []:
        path = _src_path(item)
        if path and os.path.isfile(path):
            found.append(os.path.abspath(path))
    return found


def channel_mismatch_warning(exp_name, files):
    """Warn when the train name differs from the YouTube channel. Does not stop."""
    name = (exp_name or "").strip()
    if not name:
        raise ValueError("Poné un nombre para la voz.")
    meta = library.get_session_meta()
    channel = meta.get("last_youtube_channel")
    if not channel:
        return None
    linked = set()
    for key in ("last_audio_path", "last_video_path", "last_vocal_path"):
        value = meta.get(key)
        if value:
            linked.add(os.path.abspath(value))
    if not linked:
        return None
    used = False
    for path in _paths(files):
        if path in linked:
            used = True
            break
    if not used:
        return None
    if not names_match(name, channel):
        return f"El canal es «{channel}», no «{name}». Sigo igual."
    return None


def assert_channel_matches(exp_name, files):
    """Kept for callers; mismatch is a warning, not a hard stop."""
    return channel_mismatch_warning(exp_name, files)


def _is_last_vocal(path):
    meta = library.get_session_meta()
    saved = meta.get("last_vocal_path")
    if not saved:
        return False
    if os.path.abspath(path) != os.path.abspath(saved):
        return False
    origin = meta.get("last_vocal_song")
    current = meta.get("last_song_stem")
    if origin and current and origin != current:
        return False
    source = meta.get("last_vocal_source")
    last_audio = meta.get("last_audio_path")
    if source and last_audio:
        if os.path.abspath(source) != os.path.abspath(last_audio):
            return False
    return True


def _maybe_dereverb(path, enabled):
    if not enabled:
        return path
    try:
        from uvr_runtime import process_uvr_task

        result = process_uvr_task(
            orig_song_path=path,
            main_vocals=False,
            dereverb=True,
            song_id="train_dereverb",
            only_voiceless=False,
        )
        vocal = None
        if isinstance(result, (list, tuple)):
            if len(result) >= 5 and result[4]:
                vocal = result[4]
            elif result and result[0]:
                vocal = result[0]
        if vocal and os.path.isfile(vocal) and os.path.getsize(vocal) > 0:
            return _keep_one(vocal)
    except Exception:
        return path
    return path


def _enhance_vocal(path):
    """Loudness-normalise and drop unusable clips. Skip if the file is not audio."""
    from train_quality import clip_stats, is_usable_clip, normalize_loudness_file

    stats = clip_stats(path)
    if stats is None:
        return path
    dest = os.path.join(_prep_dir(), f"{uuid.uuid4().hex}.wav")
    try:
        normalize_loudness_file(path, dest)
    except Exception:
        return path
    polished = clip_stats(dest) or stats
    if not is_usable_clip(polished) and is_usable_clip(stats):
        return path
    if not is_usable_clip(polished) and stats.get("duration", 0) >= 0.4:
        return dest
    if not is_usable_clip(polished):
        raise ValueError(
            "El audio es demasiado corto, mudo o saturado para entrenar."
        )
    return dest


def prepare_for_train(files, progress=None, dereverb=False, already_vocal=False):
    paths = _paths(files)
    if not paths:
        raise ValueError("Subí al menos un audio de la voz a entrenar.")
    ready = []
    for path in paths:
        duration = float(audio_io.get_duration(filename=path))
        work, duration = trim_if_long(path, duration)
        cached = load_cached_vocal(path, dereverb=dereverb)
        already = bool(
            already_vocal
            or _is_last_vocal(path)
            or looks_like_clean_vocal(path)
        )
        _report(progress, eta_hours(duration), already or bool(cached))
        if cached:
            vocal = cached
        elif already:
            if os.path.abspath(work) != os.path.abspath(path):
                kept = _keep_one(work)
                _drop_trim_temp(work)
                vocal = kept
            else:
                vocal = work
            vocal = _maybe_dereverb(vocal, dereverb)
        else:
            vocal = separate_voice_only(work, progress=progress)
            vocal = _maybe_dereverb(vocal, dereverb)
        enhanced = _enhance_vocal(vocal)
        if not cached:
            enhanced = store_cached_vocal(path, enhanced, dereverb=dereverb)
        ready.append(enhanced)
    try:
        from train_quality import dataset_report, format_report

        report = dataset_report(ready)
        if progress is not None:
            try:
                progress(0.08, desc=format_report(report))
            except Exception:
                pass
    except Exception:
        pass
    return ready
