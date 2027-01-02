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


def _short_failure_detail(exc):
    text = " ".join(str(exc or "").split())
    if not text:
        return ""
    lowered = text.lower()
    if "traceback" in lowered or 'file "' in lowered:
        return ""
    if len(text) > 140:
        text = text[:137] + "…"
    if text.startswith("/") or " /" in f" {text}":
        return ""
    return text


def raise_youtube_failure(exc, fallback):
    blob = _youtube_error_blob(exc)
    if "not a bot" in blob or "sign in to confirm" in blob:
        raise ValueError(
            "YouTube pidió iniciar sesión para confirmar que no sos un bot. "
            "Actualizá yt-dlp o reintentá más tarde."
        ) from exc
    if "ffmpeg" in blob and ("not found" in blob or "no such file" in blob):
        raise ValueError(
            "No encuentro ffmpeg para unir o convertir el video. "
            "Reinstalá la app o Completar instalación."
        ) from exc
    if any(
        token in blob
        for token in (
            "name or service not known",
            "failed to resolve",
            "nodename nor servname",
            "temporary failure in name resolution",
            "network is unreachable",
            "connection refused",
            "timed out",
            "timeout",
        )
    ):
        raise ValueError(
            "No hay conexión para hablar con YouTube. "
            "Revisá internet e intentá de nuevo."
        ) from exc
    detail = _short_failure_detail(exc)
    if detail and detail.lower() not in fallback.lower():
        lowered = detail.lower()
        if any(
            token in lowered
            for token in ("error:", "httpconnection", "urllib", "traceback", "youtube]")
        ):
            raise ValueError(fallback) from exc
        raise ValueError(f"{fallback} {detail}") from exc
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
    if not os.path.isdir(directory):
        return None
    prefix = f"{video_id}."
    try:
        names = os.listdir(directory)
    except OSError:
        return None
    found = []
    for name in names:
        lower = name.lower()
        if not lower.startswith(prefix.lower()):
            continue
        if re.search(r"\.f\d+\.", lower):
            continue
        if lower.endswith((".part", ".ytdl", ".temp", ".tmp")):
            continue
        if not lower.endswith(tuple("." + ext for ext in VIDEO_EXTS)):
            continue
        candidate = os.path.join(directory, name)
        if os.path.isfile(candidate) and os.path.getsize(candidate) > 0:
            found.append(os.path.abspath(candidate))
    if not found:
        return None
    found.sort(key=lambda path: (0 if path.lower().endswith(".mp4") else 1, path))
    return found[0]


def _cancel_hook(_status):
    try:
        from occupancy import raise_if_cancelled

        raise_if_cancelled()
    except ImportError:
        return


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
        "progress_hooks": [_cancel_hook],
    }
    return _ydl_runtime(opts)


def ydl_video_options(directory):
    """Prefer H.264+AAC MP4 so Finder/QuickTime on macOS can play it."""
    opts = {
        "format": (
            "bv*[vcodec^=avc1][ext=mp4]+ba[acodec^=mp4a]/"
            "bv*[ext=mp4]+ba[ext=m4a]/"
            "b[ext=mp4]/"
            "bv*+ba/b"
        ),
        "merge_output_format": "mp4",
        "overwrites": True,
        "noplaylist": True,
        "no_warnings": True,
        "quiet": True,
        "outtmpl": os.path.join(directory, "%(id)s.%(ext)s"),
        "restrictfilenames": True,
        "remote_components": ["ejs:github"],
        "concurrent_fragment_downloads": 4,
        "progress_hooks": [_cancel_hook],
    }
    return _ydl_runtime(opts)


def _ffprobe_binary():
    ffmpeg = ffmpeg_binary()
    if ffmpeg:
        sibling = os.path.join(os.path.dirname(ffmpeg), "ffprobe")
        if os.path.isfile(sibling):
            return sibling
    return shutil.which("ffprobe")


def probe_video_codecs(path):
    """Return (video_codec, audio_codec, container) or (None, None, None)."""
    probe = _ffprobe_binary()
    if not probe or not path or not os.path.isfile(path):
        return None, None, None
    try:
        raw = subprocess.check_output(
            [
                probe,
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,codec_name",
                "-of",
                "json",
                path,
            ],
            stderr=subprocess.STDOUT,
        )
        import json

        streams = json.loads(raw).get("streams") or []
    except Exception:
        return None, None, None
    video_codec = None
    audio_codec = None
    for stream in streams:
        kind = (stream.get("codec_type") or "").lower()
        name = (stream.get("codec_name") or "").lower()
        if kind == "video" and not video_codec:
            video_codec = name
        elif kind == "audio" and not audio_codec:
            audio_codec = name
    container = os.path.splitext(path)[1].lower().lstrip(".")
    return video_codec, audio_codec, container


def is_quicktime_mp4(path):
    video_codec, audio_codec, container = probe_video_codecs(path)
    if container != "mp4":
        return False
    if video_codec not in {"h264", "avc1"}:
        return False
    if audio_codec and audio_codec not in {"aac", "mp4a"}:
        return False
    return True


def ensure_quicktime_mp4(source_path, dest_path=None):
    """Make a Finder/QuickTime-playable MP4 (H.264 + AAC) with video and audio."""
    if not source_path or not os.path.isfile(source_path):
        raise ValueError("No encontré el video descargado para convertirlo a MP4.")
    if dest_path is None:
        stem, _ext = os.path.splitext(source_path)
        dest_path = stem + ".mp4"
    dest_path = os.path.abspath(dest_path)
    source_path = os.path.abspath(source_path)
    if is_quicktime_mp4(source_path):
        if source_path != dest_path:
            shutil.copy2(source_path, dest_path)
        return dest_path
    ffmpeg = ffmpeg_binary()
    if not ffmpeg:
        raise ValueError("No encuentro ffmpeg para armar el MP4 del video.")
    os.makedirs(os.path.dirname(dest_path) or ".", exist_ok=True)
    tmp_path = dest_path + ".tmp.mp4"
    video_codec, audio_codec, _container = probe_video_codecs(source_path)
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", source_path]
    if video_codec in {"h264", "avc1"}:
        cmd.extend(["-c:v", "copy"])
    else:
        cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast"])
    if audio_codec in {"aac", "mp4a"}:
        cmd.extend(["-c:a", "copy"])
    elif audio_codec:
        cmd.extend(["-c:a", "aac", "-b:a", "192k"])
    else:
        cmd.extend(["-an"])
    cmd.extend(["-movflags", "+faststart", tmp_path])
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not os.path.isfile(tmp_path) or os.path.getsize(tmp_path) == 0:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        err = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
        detail = _short_failure_detail(err) if err else ""
        message = "ffmpeg no pudo armar el MP4 del video."
        if detail:
            message = f"{message} {detail}"
        raise ValueError(message)
    os.replace(tmp_path, dest_path)
    if source_path != dest_path and os.path.isfile(source_path):
        try:
            os.remove(source_path)
        except OSError:
            pass
    return dest_path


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
        dest = os.path.join(directory, f"{video_id}.mp4")
        return ensure_quicktime_mp4(cached, dest), True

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
        requested = info.get("requested_downloads") or []
        for item in requested:
            candidate = item.get("filepath") or item.get("filename")
            if candidate and os.path.isfile(candidate) and os.path.getsize(candidate) > 0:
                path = os.path.abspath(candidate)
                break
    if not path:
        raise ValueError("La descarga de video terminó, pero no encontré el MP4.")
    dest = os.path.join(directory, f"{video_id}.mp4")
    path = ensure_quicktime_mp4(path, dest)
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
    if with_video and video_path:
        dest = os.path.join(directory, f"{cached_id}.mp4")
        video_path = ensure_quicktime_mp4(video_path, dest)
    elif with_video and not video_path:
        video_path, _ = download_video(url, directory)

    return wav, video_path, reused, note
