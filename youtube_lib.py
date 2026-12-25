"""Download YouTube as high-fidelity WAV (and optional MP4). No Gradio/torch."""
import os
import re
import shutil
import subprocess

from audio_text import normalize_media_url, youtube_watch_url

# Prefer lossless/work files first; never prefer 192 kbps mp3.
AUDIO_EXTS = ("wav", "flac", "m4a", "opus", "ogg", "webm", "mp3")
VIDEO_EXTS = ("mp4", "mkv", "webm", "mov")
VIDEO_FILE_EXTS = (".mp4", ".mkv", ".webm", ".mov", ".m4v", ".avi")
YOUTUBE_ID_RE = re.compile(
    r"(?:v=|/youtu\.be/|/shorts/|/embed/)([A-Za-z0-9_-]{11})"
)


def downloads_dir():
    from library import data_home

    path = os.path.join(data_home(), "downloads")
    os.makedirs(path, exist_ok=True)
    return path


def extract_youtube_id(url):
    url = normalize_media_url(url)
    if not url:
        return None
    match = YOUTUBE_ID_RE.search(url)
    return match.group(1) if match else None


def canonical_youtube_url(url):
    """Validate host and return (watch URL, video id)."""
    return youtube_watch_url(url)


def _youtube_error_blob(exc):
    parts = [str(exc or "")]
    cause = getattr(exc, "__cause__", None) or getattr(exc, "__context__", None)
    if cause is not None:
        parts.append(str(cause))
    for attr in ("stderr", "msg", "exc_info"):
        value = getattr(exc, attr, None)
        if value:
            parts.append(str(value))
    return " ".join(parts).lower()


def raise_youtube_failure(exc, fallback):
    blob = _youtube_error_blob(exc)
    if "not a bot" in blob or "sign in to confirm" in blob:
        raise ValueError(
            "YouTube pidió iniciar sesión para confirmar que no sos un bot. "
            "Actualizá yt-dlp o reintentá más tarde."
        ) from exc
    raise ValueError(fallback) from exc


def existing_audio(video_id, directory=None):
    if not video_id:
        return None
    directory = directory or downloads_dir()
    for ext in AUDIO_EXTS:
        candidate = os.path.join(directory, f"{video_id}.{ext}")
        if os.path.isfile(candidate) and os.path.getsize(candidate) > 0:
            return os.path.abspath(candidate)
    return None


def ffmpeg_binary():
    here = os.path.dirname(os.path.abspath(__file__))
    bundled = os.path.abspath(os.path.join(here, "..", "bin", "ffmpeg"))
    if os.path.isfile(bundled):
        return bundled
    found = shutil.which("ffmpeg")
    if found:
        return found
    home = os.path.expanduser("~/.local/bin/ffmpeg")
    if os.path.isfile(home):
        return home
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            return exe
    except Exception:
        pass
    return None


def extract_audio_from_media(
    source_path, dest_path=None, *, sample_rate=40000, mono=True
):
    """Pull the audio track out of a video (or any ffmpeg-readable file) to WAV."""
    if not source_path or not os.path.isfile(source_path):
        raise ValueError("Falta el video para sacar el audio.")
    ffmpeg = ffmpeg_binary()
    if not ffmpeg:
        raise ValueError("No encuentro ffmpeg para sacar el audio.")
    if dest_path is None:
        directory = downloads_dir()
        os.makedirs(directory, exist_ok=True)
        stem = os.path.splitext(os.path.basename(source_path))[0]
        dest_path = os.path.join(directory, f"{stem}.wav")
    dest_path = os.path.abspath(dest_path)
    os.makedirs(os.path.dirname(dest_path) or ".", exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-i",
        source_path,
        "-vn",
        "-ac",
        "1" if mono else "2",
        "-ar",
        str(int(sample_rate)),
        "-c:a",
        "pcm_s16le",
        dest_path,
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not os.path.isfile(dest_path) or os.path.getsize(dest_path) == 0:
        raise ValueError("No se pudo sacar el audio del video.")
    return dest_path


def node_binary():
    found = shutil.which("node")
    if found:
        return found
    fallback = "/usr/local/bin/node"
    return fallback if os.path.isfile(fallback) else None


def existing_video(video_id, directory=None):
    if not video_id:
        return None
    directory = directory or downloads_dir()
    for ext in VIDEO_EXTS:
        candidate = os.path.join(directory, f"{video_id}.{ext}")
        if os.path.isfile(candidate) and os.path.getsize(candidate) > 0:
            return os.path.abspath(candidate)
    return None


def ydl_audio_options(directory):
    """bestaudio → WAV 48 kHz 24-bit (no MP3 192)."""
    opts = {
        "format": "bestaudio/best",
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
            }
        ],
        "postprocessor_args": {
            "FFmpegExtractAudio": ["-ar", "48000", "-sample_fmt", "s32"],
        },
        "overwrites": True,
        "noplaylist": True,
        "no_warnings": True,
        "quiet": True,
        "outtmpl": os.path.join(directory, "%(id)s.%(ext)s"),
        "restrictfilenames": True,
        "remote_components": ["ejs:github"],
        "concurrent_fragment_downloads": 4,
    }
    return _ydl_runtime(opts)


def ydl_video_options(directory):
    """Merge best video+audio to mp4; do not re-encode video."""
    opts = {
        "format": "bv*+ba/b",
        "merge_output_format": "mp4",
        "overwrites": True,
        "noplaylist": True,
        "no_warnings": True,
        "quiet": True,
        "outtmpl": os.path.join(directory, "%(id)s.%(ext)s"),
        "restrictfilenames": True,
        "remote_components": ["ejs:github"],
        "concurrent_fragment_downloads": 4,
    }
    return _ydl_runtime(opts)


def _ydl_runtime(opts):
    node_path = node_binary()
    if node_path:
        opts["js_runtimes"] = {"node": {"path": node_path}}
    ffmpeg_path = ffmpeg_binary()
    if ffmpeg_path:
        opts["ffmpeg_location"] = ffmpeg_path
    return opts


def ydl_options(directory):
    """Back-compat alias: high-quality audio extract."""
    return ydl_audio_options(directory)


def identity_line(channel, title, video_id):
    return f"{channel} — {title} ({video_id})"


def probe_youtube(url):
    """Channel, title and id. Does not download."""
    url, _video_id = canonical_youtube_url(url)
    import yt_dlp

    opts = _ydl_runtime(
        {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "skip_download": True,
            "remote_components": ["ejs:github"],
        }
    )
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as exc:
        raise_youtube_failure(exc, "No pude leer canal, título e id de YouTube.")
    info, note = _playlist_first(info)
    channel = info.get("channel") or info.get("uploader") or info.get("uploader_id")
    title = info.get("title")
    video_id = info.get("id") or extract_youtube_id(url)
    if not channel or not title or not video_id:
        raise ValueError("YouTube no devolvió canal, título e id.")
    return {"channel": channel, "title": title, "id": video_id, "note": note}


def _playlist_first(info):
    if not info:
        raise ValueError("YouTube no devolvió información.")
    note = None
    if info.get("_type") == "playlist":
        entries = [entry for entry in (info.get("entries") or []) if entry]
        if not entries:
            raise ValueError("Esa lista no tiene videos.")
        info = entries[0]
        note = "Tomé el primer tema de la lista."
    return info, note


def to_work_wav(source_path, video_id, directory=None):
    """Ensure a 48 kHz WAV work file exists next to the download."""
    directory = directory or downloads_dir()
    wav_path = os.path.join(directory, f"{video_id}.wav")
    if os.path.isfile(wav_path) and os.path.getsize(wav_path) > 0:
        return os.path.abspath(wav_path)
    if not source_path or not os.path.isfile(source_path):
        raise ValueError("No hay audio fuente para WAV de trabajo.")
    ffmpeg = ffmpeg_binary()
    if not ffmpeg:
        raise ValueError("No encuentro ffmpeg para convertir a WAV 48 kHz.")
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-i",
        source_path,
        "-ar",
        "48000",
        "-ac",
        "2",
        "-c:a",
        "pcm_s24le",
        wav_path,
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not os.path.isfile(wav_path):
        raise ValueError("No pude crear el WAV de trabajo 48 kHz.")
    return os.path.abspath(wav_path)


_TIME_FORMAT_MSG = (
    "No entendí el tiempo. Usá m:ss, h:mm:ss o segundos (ej. 0:15 o 75)."
)


def parse_seconds(value):
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", ".")
    if not text:
        return None
    try:
        if ":" in text:
            parts = [float(p) for p in text.split(":")]
            if len(parts) == 2:
                return parts[0] * 60 + parts[1]
            if len(parts) == 3:
                return parts[0] * 3600 + parts[1] * 60 + parts[2]
            raise ValueError(_TIME_FORMAT_MSG)
        return float(text)
    except ValueError as exc:
        if str(exc) == _TIME_FORMAT_MSG:
            raise
        raise ValueError(_TIME_FORMAT_MSG) from exc


def _source_audio_layout(path):
    """Keep original channels and sample rate when clipping."""
    try:
        import soundfile as sf

        info = sf.info(path)
        channels = int(info.channels) or 2
        rate = int(info.samplerate) or 44100
        return max(1, channels), max(8000, rate)
    except Exception:
        pass
    ffmpeg = ffmpeg_binary()
    probe = None
    if ffmpeg:
        sibling = os.path.join(os.path.dirname(ffmpeg), "ffprobe")
        if os.path.isfile(sibling):
            probe = sibling
    probe = probe or shutil.which("ffprobe")
    if probe:
        try:
            raw = subprocess.check_output(
                [
                    probe,
                    "-v",
                    "error",
                    "-select_streams",
                    "a:0",
                    "-show_entries",
                    "stream=channels,sample_rate",
                    "-of",
                    "json",
                    path,
                ],
                stderr=subprocess.STDOUT,
            )
            import json

            streams = json.loads(raw).get("streams") or []
            if streams:
                channels = int(streams[0].get("channels") or 2)
                rate = int(float(streams[0].get("sample_rate") or 44100))
                return max(1, channels), max(8000, rate)
        except Exception:
            pass
    return 2, 44100


def clip_audio(source_path, start=None, end=None, directory=None):
    if not source_path or not os.path.isfile(source_path):
        raise ValueError("Falta el audio para recortar.")
    start_s = parse_seconds(start)
    end_s = parse_seconds(end)
    if start_s is None and end_s is None:
        raise ValueError("Indicá inicio y/o fin para recortar.")
    if start_s is not None and start_s < 0:
        raise ValueError("El inicio no puede ser negativo.")
    if end_s is not None and start_s is not None and end_s <= start_s:
        raise ValueError("El fin tiene que ser después del inicio.")

    directory = directory or downloads_dir()
    os.makedirs(directory, exist_ok=True)
    base = os.path.splitext(os.path.basename(source_path))[0]
    dest = os.path.join(directory, f"{base}.wav")
    if os.path.abspath(dest) == os.path.abspath(source_path):
        dest = os.path.join(directory, f"{base}-recorte.wav")
    ffmpeg = ffmpeg_binary()
    if not ffmpeg:
        raise ValueError("No encuentro ffmpeg para recortar.")
    channels, rate = _source_audio_layout(source_path)
    cmd = [ffmpeg, "-y", "-loglevel", "error"]
    if start_s is not None:
        cmd.extend(["-ss", str(start_s)])
    cmd.extend(["-i", source_path])
    if end_s is not None:
        if start_s is not None:
            cmd.extend(["-t", str(end_s - start_s)])
        else:
            cmd.extend(["-to", str(end_s)])
    cmd.extend(["-ac", str(channels), "-ar", str(rate), "-c:a", "pcm_s16le", dest])
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not os.path.isfile(dest) or os.path.getsize(dest) == 0:
        raise ValueError("No se pudo recortar el audio.")
    return os.path.abspath(dest)


def download_audio(url, directory=None):
    audio, _video, reused, note = download_media(url, with_video=False, directory=directory)
    return audio, reused, note


def download_video(url, directory=None):
    directory = directory or downloads_dir()
    os.makedirs(directory, exist_ok=True)
    url, video_id = canonical_youtube_url(url)
    cached = existing_video(video_id, directory)
    if cached:
        return cached, True

    import yt_dlp

    try:
        with yt_dlp.YoutubeDL(ydl_video_options(directory)) as ydl:
            info = ydl.extract_info(url, download=True)
    except Exception as exc:
        raise_youtube_failure(
            exc,
            "No se pudo descargar el video de YouTube. "
            "Revisa el enlace e inténtalo de nuevo.",
        )
    info, _ = _playlist_first(info)
    video_id = info.get("id") or video_id
    path = existing_video(video_id, directory)
    if not path:
        raise ValueError("La descarga de video terminó, pero no encontré el MP4.")
    return path, False


def download_media(url, with_video=True, directory=None):
    """Audio WAV 48 kHz (+ optional MP4). Returns audio, video, reused, note."""
    url, cached_id = canonical_youtube_url(url)

    directory = directory or downloads_dir()
    os.makedirs(directory, exist_ok=True)

    cached_audio = existing_audio(cached_id, directory)
    cached_video = existing_video(cached_id, directory) if with_video else None
    reused = bool(cached_audio)
    note = None

    if not cached_audio:
        import yt_dlp

        try:
            with yt_dlp.YoutubeDL(ydl_audio_options(directory)) as ydl:
                info = ydl.extract_info(url, download=True)
        except Exception as exc:
            raise_youtube_failure(
                exc,
                "No se pudo descargar el audio de YouTube. "
                "Revisa el enlace e inténtalo de nuevo.",
            )
        info, note = _playlist_first(info)
        video_id = info.get("id") or cached_id
        if not video_id:
            raise ValueError("No pude identificar el video de YouTube.")
        cached_audio = existing_audio(video_id, directory)
        if not cached_audio:
            raise ValueError("La descarga terminó, pero no encontré el archivo de audio.")
        cached_id = video_id

    wav = to_work_wav(cached_audio, cached_id, directory)

    video_path = cached_video
    if with_video and not video_path:
        try:
            video_path, _ = download_video(url, directory)
        except ValueError as exc:
            note = (note + " " if note else "") + f"Video omitido: {exc}"

    return wav, video_path, reused, note
