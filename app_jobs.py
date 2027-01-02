import os
import gradio as gr
from utils import logger
from exports import (
    copy_to_downloads,
    current_song_stem,
    export_label,
    export_stem,
    open_exports_dir,
    pretty_path,
    saved_status,
    song_exports_dir,
    song_stem,
)
from uvr_runtime import (
    IS_ZERO_GPU,
    unlock_run_button,
    lock_run_button,
    sound_separate,
    convert_format,
)
from ui_widgets import FORMAT_OPTIONS
from ui_status import (
    IDLE as IDLE_STATUS,
    KIND_ERROR,
    KIND_OK,
    KIND_RUN,
    MSG_CONVERT,
    MSG_COVER,
    MSG_INSTALL,
    MSG_REMIX,
    MSG_REMUX,
    MSG_TRAIN,
    READY as READY_STATUS,
    MSG_CHORDS,
    MSG_LYRIC,
    MSG_TRANSCRIBE,
    MSG_TTS_INSTALL,
    MSG_ASR_INSTALL,
    MSG_UPDATE,
    RUN_CHORDS,
    RUN_LYRIC,
    RUN_TRANSCRIBE,
    RUN_TTS_INSTALL,
    RUN_ASR_INSTALL,
    RUN_UPDATE_APPLY,
    RUN_UPDATE_CHECK,
    RUN_CLIP,
    RUN_CONVERT,
    RUN_INSTALL,
    RUN_REMIX,
    RUN_REMUX,
    RUN_TRAIN,
    fail,
    status_update,
)

DEMO_SONG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test.mp3")
DEMO_STATUS = "Demo cargada (test.mp3). Pulsá Separar. Podés cambiar el archivo cuando quieras."


def _ok(text):
    return status_update(KIND_OK, text)


def _err(where, exc, default):
    return status_update(KIND_ERROR, fail(where, exc, default))


def demo_song_path():
    """Serve the bundled demo from an allowed output folder, not the repo."""
    if not os.path.isfile(DEMO_SONG):
        return None
    from app_env import data_dir
    import shutil

    dest_dir = os.path.join(data_dir(), "downloads")
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, "test.mp3")
    if (
        not os.path.isfile(dest)
        or os.path.getsize(dest) != os.path.getsize(DEMO_SONG)
    ):
        shutil.copy2(DEMO_SONG, dest)
    return dest


def servable_media(path):
    """Drop repo-root files Gradio cannot cache (blocked_paths includes the app)."""
    if not path or not os.path.isfile(str(path)):
        return None
    from app_env import package_dir

    real = os.path.realpath(path)
    code = os.path.realpath(package_dir())
    if real == code or real.startswith(code + os.sep):
        return None
    return path


def ensure_demo_voice():
    """Register bundled smoke_voice.pth into the live library dir."""
    import library
    from app_env import package_dir

    library.ensure_dirs()
    folder = library.PATHS["rvc_voices"]
    pth = os.path.join(folder, "smoke_voice.pth")
    bundled = os.path.join(
        package_dir(), "library", "models", "rvc_voices", "smoke_voice.pth"
    )
    src = pth if os.path.isfile(pth) else bundled
    if not os.path.isfile(src):
        return None
    item = library.register("rvc_voices", src, "smoke_voice.pth")
    index_src = os.path.splitext(src)[0] + ".index"
    if os.path.isfile(index_src):
        library.register("rvc_voices", index_src, "smoke_voice.index")
    return item["path"]


def load_demo_bundle():
    """Preload demo song + refresh RVC lists. Never disables other inputs."""
    ensure_demo_voice()
    rvc_upd = refresh_library_ui()
    song = demo_song_path()
    if song:
        remember_song(song, stem="test", clip_start=0, clear_video=True)
        cleanup_work_temps()
    run = unlock_run_button() if song else gr.update()
    status = _ok(DEMO_STATUS if song else IDLE_STATUS)
    return song, run, rvc_upd, status, _chords_button_for_audio(song), None, None


def _install_status_line():
    try:
        from install_rvc_assets import (
            first_install_ready,
            missing_first_install_assets,
        )

        if first_install_ready():
            return IDLE_STATUS
        missing = missing_first_install_assets()
        return (
            f"Faltan {len(missing)} archivos (UVR y/o RVC). "
            "Pulsá Completar instalación. Solo baja lo que no tengas."
        )
    except Exception:
        return IDLE_STATUS


def install_rvc_job(current_aud=None, progress=gr.Progress()):
    unlock = unlock_install_button()
    keep_aud = _gradio_path(current_aud)
    try:
        from install_rvc_assets import (
            install_first_time_assets,
            missing_first_install_assets,
        )

        lines = []

        def _log(msg):
            lines.append(msg)
            try:
                progress((min(len(lines), 8)) / 10, desc=str(msg)[:80])
            except Exception:
                pass

        written = install_first_time_assets(log=_log)
        try:
            from rvc_engine import ensure_vc_engine, sync_support_into_applio

            _log("Preparando motor de conversión…")
            ensure_vc_engine()
            sync_support_into_applio()
            written.append("motor")
            from rvc_deps import ensure_for_install

            _log("Revisando módulos de Entrenar/Convertir…")
            ensure_for_install(log=_log)
            written.append("modulos")
        except Exception as exc:
            _log("Motor: falló")
            raise
        left = missing_first_install_assets()
        if left:
            return (
                status_update(
                    KIND_ERROR,
                    "Instalación incompleta. Pulsá Completar instalación de nuevo.",
                ),
                "\n".join(lines[-12:]),
                _keep(),
                gr.update(),
                gr.update(),
                unlock,
                gr.update(),
            )
        if keep_aud and os.path.isfile(str(keep_aud)):
            song = keep_aud
            run = unlock_run_button()
            rvc_upd = refresh_library_ui()
            chords_on = _chords_button_for_audio(song)
        else:
            song, run, rvc_upd, _demo_status, chords_on, _vid, _remux = load_demo_bundle()
        note = (
            f"Listo ({len(written)} archivos). "
            "Ya podés Separar / Entrenar / Convertir."
        )
        log = "\n".join(lines[-12:]) or note
        return _ok(note), log, song, run, rvc_upd, unlock, chords_on
    except Exception as error:
        return (
            _err("install_rvc_job", error, MSG_INSTALL),
            MSG_INSTALL,
            _keep(),
            gr.update(),
            gr.update(),
            unlock,
            gr.update(),
        )



SKIP_BUSY = "Había un trabajo en curso. No lancé el segundo. Esperá o pulsá Cancelar."


def _busy_lock(unlock, idle_label):
    from job_progress import busy_message, note_busy_click, set_toast

    msg = busy_message()
    if msg:
        note_busy_click()
        set_toast(msg)
        return unlock() if callable(unlock) else gr.update(), status_update(KIND_RUN, msg)
    return None


def heavy_preflight():
    from job_progress import busy_message, note_busy_click, set_toast

    msg = busy_message()
    if msg:
        note_busy_click()
        set_toast(msg)
        return status_update(KIND_RUN, msg)
    return gr.update()


def guard_heavy_job():
    from job_progress import busy_message, set_toast, take_skip

    if take_skip():
        msg = busy_message() or SKIP_BUSY
        set_toast(msg)
        return msg
    msg = busy_message()
    if msg:
        set_toast(msg)
        return msg
    return None


def lock_separate_button():
    busy = _busy_lock(unlock_run_button, "Separar audio")
    if busy:
        return busy
    return lock_run_button()


def lock_download_button():
    busy = _busy_lock(unlock_download_button, "Descargar")
    if busy:
        return busy
    return (
        gr.update(interactive=False, value="Descargando…"),
        status_update(KIND_RUN, "Descargando de YouTube…"),
    )


def open_folder_status(reveal=None):
    """Open the current song folder. Never raises into Gradio."""
    try:
        shown, revealed = open_exports_dir(reveal=reveal)
    except Exception as error:
        return _err(
            "open_folder",
            error,
            "No pude abrir la carpeta.",
        )
    pretty = pretty_path(shown)
    if revealed:
        return _ok(f"Mostrando en Finder: {pretty}")
    return _ok(f"Carpeta abierta: {pretty}")


def export_youtube_files(audio_path, video_path, song):
    """Copy YouTube WAV/MP4 into ~/Downloads/Audio Separator/<canción>/."""
    paths = []
    labels = []
    stem = export_stem(song) or "audio"
    if audio_path and os.path.isfile(audio_path):
        paths.append(audio_path)
        labels.append(stem)
    if video_path and os.path.isfile(video_path):
        paths.append(video_path)
        labels.append(stem)
    if not paths:
        return song_exports_dir(song), [], audio_path, video_path
    directory, copied = copy_to_downloads(paths, labels, song=song)
    audio_saved = audio_path
    video_saved = video_path
    audio_copied = [item for item in copied if item.lower().endswith((".wav", ".flac", ".m4a", ".mp3"))]
    video_copied = [item for item in copied if item.lower().endswith((".mp4", ".mkv", ".webm", ".mov"))]
    if audio_copied:
        audio_saved = audio_copied[0]
    if video_copied:
        video_saved = video_copied[0]
    return directory, copied, audio_saved, video_saved


def unlock_download_button():
    return gr.update(interactive=True, value="Descargar")


def lock_install_button():
    busy = _busy_lock(unlock_install_button, "Completar instalación")
    if busy:
        return busy
    return (
        gr.update(interactive=False, value="Instalando…"),
        status_update(KIND_RUN, RUN_INSTALL),
    )


def unlock_install_button():
    return gr.update(interactive=True, value="Completar instalación")


def lock_convert_button():
    busy = _busy_lock(unlock_convert_button, "Convertir voz")
    if busy:
        return busy
    return (
        gr.update(interactive=False, value="Convirtiendo…"),
        status_update(KIND_RUN, RUN_CONVERT),
    )


def unlock_convert_button():
    return gr.update(interactive=True, value="Convertir voz")


def lock_train_button():
    busy = _busy_lock(unlock_train_button, "Entrenar")
    if busy:
        return busy
    return (
        gr.update(interactive=False, value="Entrenando…"),
        status_update(KIND_RUN, RUN_TRAIN),
    )


def unlock_train_button():
    return gr.update(interactive=True, value="Entrenar")


def lock_join_button():
    busy = _busy_lock(unlock_join_button, "Unir")
    if busy:
        return busy
    return (
        gr.update(interactive=False, value="Uniendo…"),
        status_update(KIND_RUN, RUN_REMIX),
    )


def unlock_join_button():
    return gr.update(interactive=True, value="Unir")


def lock_clip_button():
    busy = _busy_lock(unlock_clip_button, "Recortar")
    if busy:
        return busy
    return (
        gr.update(interactive=False, value="Recortando…"),
        status_update(KIND_RUN, RUN_CLIP),
    )


def unlock_clip_button():
    return gr.update(interactive=True, value="Recortar")


def lock_chords_button():
    busy = _busy_lock(unlock_chords_button, "Estimar acordes")
    if busy:
        return busy
    return (
        gr.update(interactive=False, value="Estimando…"),
        status_update(KIND_RUN, RUN_CHORDS),
    )


def unlock_chords_button():
    return gr.update(interactive=True, value="Estimar acordes")


def _chords_button_for_audio(path):
    if path:
        return unlock_chords_button()
    return gr.update(interactive=False, value="Estimar acordes")


def _keep():
    return gr.update()


def cleanup_work_temps():
    """Drop remix/rvc leftovers when the song changes or a new mix is written."""
    from app_env import data_dir

    for name in ("remix_output", "rvc_output", "lyric_output"):
        folder = os.path.join(data_dir(), name)
        if not os.path.isdir(folder):
            continue
        for entry in os.listdir(folder):
            path = os.path.join(folder, entry)
            try:
                if os.path.isdir(path):
                    import shutil

                    shutil.rmtree(path, ignore_errors=True)
                else:
                    os.remove(path)
            except OSError:
                pass


def _safe_download_name(name):
    """Keep persisted upload names short. Never chain -subido onto -subido."""
    raw = os.path.basename(str(name or "").replace("\\", "/")) or "audio.wav"
    stem, ext = os.path.splitext(raw)
    ext = ext or ".wav"
    while stem.endswith("-subido"):
        stem = stem[: -len("-subido")]
    stem = stem.strip(".-") or "audio"
    # Leave room for a short uniqueness suffix under NAME_MAX (255).
    if len(stem) > 80:
        stem = stem[:80]
    return stem + ext


def _same_audio_bytes(left, right):
    try:
        if not left or not right:
            return False
        if not os.path.isfile(left) or not os.path.isfile(right):
            return False
        if os.path.realpath(left) == os.path.realpath(right):
            return True
        return os.path.getsize(left) == os.path.getsize(right) and os.path.getsize(left) > 0
    except OSError:
        return False


def persist_audio_file(path, orig_name=None):
    """Copy a Gradio temp upload into data/downloads so reload can restore it."""
    path = _gradio_path(path)
    if not path or not os.path.isfile(str(path)):
        return None
    import shutil
    from youtube_lib import downloads_dir
    from exports import exports_dir, is_inside

    dest_dir = downloads_dir()
    real = os.path.realpath(path)
    if real.startswith(os.path.realpath(dest_dir) + os.sep):
        return os.path.abspath(path)
    if is_inside(real, exports_dir()):
        return os.path.abspath(path)
    name = _safe_download_name(orig_name or path)
    dest = os.path.join(dest_dir, name)
    if os.path.isfile(dest) and os.path.realpath(dest) != real:
        if _same_audio_bytes(dest, path):
            return os.path.abspath(dest)
        stem, ext = os.path.splitext(name)
        digest = ""
        try:
            import hashlib

            hasher = hashlib.sha256()
            with open(path, "rb") as handle:
                hasher.update(handle.read(1024 * 1024))
            digest = hasher.hexdigest()[:8]
        except OSError:
            digest = "dup"
        dest = os.path.join(dest_dir, f"{stem}-{digest}{ext or '.wav'}")
        if os.path.isfile(dest) and _same_audio_bytes(dest, path):
            return os.path.abspath(dest)
    if os.path.realpath(dest) != real:
        shutil.copy2(path, dest)
    return os.path.abspath(dest)


def remember_song(
    path,
    stem=None,
    *,
    clip_start=0,
    video_path=None,
    youtube=None,
    clear_video=False,
):
    import library

    fields = {
        "last_audio_path": os.path.abspath(path) if path else None,
        "last_song_stem": stem or (export_stem(path) if path else None),
        "clip_start": float(clip_start or 0),
        "boot_empty": None,
    }
    if youtube:
        fields.update(
            {
                "last_youtube_url": youtube.get("url"),
                "last_youtube_channel": youtube.get("channel"),
                "last_youtube_title": youtube.get("title"),
                "last_youtube_id": youtube.get("id"),
                "last_video_path": video_path,
            }
        )
    elif clear_video:
        fields.update(
            {
                "last_video_path": None,
                "last_youtube_url": None,
                "last_youtube_channel": None,
                "last_youtube_title": None,
                "last_youtube_id": None,
            }
        )
        previous = None
        try:
            previous = library.get_session_meta().get("last_audio_path")
        except Exception:
            previous = None
        same_song = (
            previous
            and path
            and os.path.isfile(str(previous))
            and os.path.isfile(str(path))
            and (
                os.path.realpath(str(previous)) == os.path.realpath(str(path))
                or _same_audio_bytes(previous, path)
            )
        )
        if not same_song:
            fields.update(
                {
                    "last_vocal_path": None,
                    "last_vocal_song": None,
                    "last_vocal_source": None,
                }
            )
    elif video_path is not None:
        fields["last_video_path"] = video_path
    library.set_session_meta(**fields)


def clear_song_session(*, boot_empty=True):
    import library

    library.set_session_meta(
        last_audio_path=None,
        last_video_path=None,
        last_vocal_path=None,
        last_vocal_song=None,
        last_vocal_source=None,
        last_song_stem=None,
        last_youtube_url=None,
        last_youtube_channel=None,
        last_youtube_title=None,
        last_youtube_id=None,
        clip_start=None,
        boot_empty=True if boot_empty else None,
    )
    cleanup_work_temps()


def _premium_block(feature):
    import licensing

    try:
        licensing.require_premium(feature)
    except licensing.LicenseError as error:
        return str(error)
    return None


def audio_downloader(url_media, with_video=True, progress=gr.Progress()):
    unlock = unlock_download_button()
    skipped = guard_heavy_job()
    if skipped:
        return (
            _keep(),
            _keep(),
            gr.update(),
            status_update(KIND_RUN, skipped),
            unlock,
            gr.update(),
            gr.update(),
            gr.update(),
        )
    blocked = _premium_block("youtube")
    if blocked:
        return (
            _keep(),
            _keep(),
            gr.update(),
            status_update(KIND_ERROR, blocked),
            unlock,
            gr.update(),
            gr.update(),
            gr.update(),
        )
    if IS_ZERO_GPU and url_media and "youtube.com" in url_media:
        gr.Info("Esta opción no está disponible en Hugging Face.")
        return (
            _keep(),
            _keep(),
            gr.update(),
            _ok("YouTube no está disponible aquí."),
            unlock,
            gr.update(),
            gr.update(),
            gr.update(),
        )
    from youtube_lib import download_media, identity_line, probe_youtube
    from job_progress import finish, wrap_progress
    import occupancy

    video_error = None
    video_path = None
    progress = wrap_progress(progress, "youtube", "Descargando de YouTube")
    try:
        occupancy.clear_cancel()
        occupancy.acquire(occupancy.HOLD_YOUTUBE)
        ident = probe_youtube(url_media)
        line = identity_line(ident["channel"], ident["title"], ident["id"])
        try:
            progress(0.05, desc=line)
        except Exception:
            pass
        try:
            progress(0.15, desc="Descargando de YouTube…")
        except Exception:
            pass
        path, video_path, reused, note = download_media(
            url_media, with_video=False
        )
        video_error = None
        if with_video:
            try:
                progress(0.55, desc="Descargando video MP4…")
            except Exception:
                pass
            from youtube_lib import download_video

            try:
                video_path, _video_reused = download_video(url_media)
            except ValueError as error:
                video_path = None
                video_error = error
            except Exception as error:
                video_path = None
                video_error = error
        try:
            progress(0.85, desc="Preparando WAV 48 kHz…")
        except Exception:
            pass
    except ValueError as error:
        finish(str(error), kind="error")
        return (
            _keep(),
            _keep(),
            gr.update(),
            _err("audio_downloader", error, "No pude descargar."),
            unlock,
            gr.update(),
            gr.update(),
            gr.update(),
        )
    except Exception as error:
        finish("No pude descargar.", kind="error")
        return (
            _keep(),
            _keep(),
            gr.update(),
            _err("audio_downloader", error, "No pude descargar."),
            unlock,
            gr.update(),
            gr.update(),
            gr.update(),
        )
    finally:
        try:
            occupancy.release(occupancy.HOLD_YOUTUBE)
        except Exception:
            pass
    song = export_stem(ident["title"])
    try:
        export_dir, copied, path, video_path = export_youtube_files(
            path, video_path, song
        )
    except Exception:
        export_dir, copied = song_exports_dir(song), []
    if reused:
        status = "Audio (WAV 48 kHz) ya estaba. Listo para separar."
    else:
        status = "Audio WAV 48 kHz listo. Extraé y Separá."
    if video_path:
        status += " Video MP4 también listo."
    elif with_video:
        detail = ""
        if video_error is not None:
            from ui_status import fail

            detail = fail(
                "audio_downloader_video",
                video_error,
                "No se pudo descargar el video de YouTube.",
            )
        status += f" {detail or 'No se pudo descargar el video de YouTube.'}"
    if note:
        status = f"{note} {status}"
    status = f"{line}. {status} {saved_status(export_dir, copied)}"
    save_hint = saved_status(export_dir, copied)
    try:
        remember_song(
            path,
            stem=song,
            clip_start=0,
            video_path=video_path,
            youtube={
                "url": url_media,
                "channel": ident["channel"],
                "title": ident["title"],
                "id": ident["id"],
            },
        )
        cleanup_work_temps()
    except Exception:
        pass
    video_out = video_path if video_path else None
    files_out = copied or None
    finish(status, kind="ok")
    return (
        path,
        video_out,
        unlock_run_button(),
        (
            _ok(status)
            if (video_path or not with_video)
            else status_update(KIND_ERROR, status)
        ),
        unlock,
        _chords_button_for_audio(path),
        save_hint,
        files_out,
    )


def clip_for_clone(source_path, start, end):
    from youtube_lib import clip_audio, parse_seconds
    import library

    unlock = unlock_clip_button()
    try:
        source_path = _gradio_path(source_path)
        path = clip_audio(source_path, start, end)
        library.register("voices", path)
        song = current_song_stem(source_path)
        label = export_stem(song)
        _, copied = copy_to_downloads([path], [label], song=song)
        saved = copied[0] if copied else path
        start_s = parse_seconds(start) or 0
        remember_song(saved, stem=song, clip_start=start_s)
        folder = os.path.dirname(saved) if saved else song_exports_dir(song)
        return (
            saved,
            _ok(
                f"Recorte listo ({start}–{end}). "
                f"{saved_status(folder, [saved] if saved else [])}"
            ),
            unlock,
        )
    except ValueError as error:
        return _keep(), _err("clip_for_clone", error, "No pude recortar."), unlock
    except Exception as error:
        return _keep(), _err("clip_for_clone", error, "No pude recortar."), unlock


def on_audio_ready(audio_value):
    orig = None
    if isinstance(audio_value, dict):
        orig = audio_value.get("orig_name")
    path = _gradio_path(audio_value)
    same = False
    if path:
        try:
            import library

            meta = library.get_session_meta()
            last = meta.get("last_audio_path")
            same = bool(
                last
                and os.path.isfile(str(path))
                and (
                    os.path.realpath(str(path)) == os.path.realpath(str(last))
                    or _same_audio_bytes(path, last)
                )
            )
            if not same:
                persisted = persist_audio_file(audio_value, orig_name=orig) or path
                if last and _same_audio_bytes(persisted, last):
                    same = True
                    path = last
                else:
                    remember_song(
                        persisted,
                        stem=export_stem(orig or persisted),
                        clip_start=0,
                        clear_video=True,
                    )
                    cleanup_work_temps()
                    path = persisted
        except Exception:
            pass
        return (
            gr.update() if same else path,
            unlock_run_button(),
            gr.update() if same else _ok(READY_STATUS),
            _chords_button_for_audio(path),
            _keep() if same else None,
            _keep() if same else None,
        )
    return (
        None,
        gr.update(interactive=False, value="Separar audio"),
        _ok(IDLE_STATUS),
        _chords_button_for_audio(None),
        None,
        None,
    )


def reset_job():
    clear_song_session(boot_empty=True)
    return (
        None,
        None,
        None,
        None,
        _ok(IDLE_STATUS),
        gr.update(interactive=False, value="Separar audio"),
        "",
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        "Falta la voz y el instrumental.",
        gr.update(interactive=False, value="Unir"),
        "",
        None,
        _chords_button_for_audio(None),
        None,
        None,
        None,
        None,
        None,
        "",
        "",
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        gr.update(interactive=True, value="Cambiar letra"),
        None,
        (
            "Todavía no hay archivos de YouTube. "
            "Cuando descargues, van a "
            "`~/Downloads/Audio Separator/<canción>/`."
        ),
        "",
        "",
    )


def refresh_library():
    import library

    library.ensure_dirs()
    rvc = library.dropdown_choices(library.list_rvc_voices())
    return gr.update(choices=rvc, value=(rvc[0][1] if rvc else None))


def refresh_library_ui():
    return refresh_library()


def _gradio_path(file_obj):
    """Normalize Gradio File/Audio values to a local filesystem path."""
    if not file_obj:
        return None
    if isinstance(file_obj, str):
        return file_obj if os.path.exists(file_obj) else file_obj
    if isinstance(file_obj, dict):
        for key in ("path", "name", "orig_name"):
            value = file_obj.get(key)
            if isinstance(value, str) and value:
                return value
        return None
    if isinstance(file_obj, (list, tuple)) and file_obj:
        return _gradio_path(file_obj[0])
    return getattr(file_obj, "name", None) or getattr(file_obj, "path", None)


def _support_files(hubert_file, rmvpe_file, g_file, d_file):
    import library
    import rvc_engine

    loaded = []
    hubert = _gradio_path(hubert_file)
    if hubert:
        if os.path.isdir(hubert) and rvc_engine._is_transformers_hubert_dir(hubert):
            loaded.append("hubert (carpeta Transformers; no se pisa)")
        elif str(hubert).lower().endswith((".pt", ".pth")):
            loaded.append(
                "hubert ignorado (hace falta carpeta hubert_base/ "
                "con config.json + model.safetensors, no un .pth de voz)"
            )
        else:
            library.register("rvc", hubert, "hubert_base.pt")
            loaded.append("hubert")
    rmvpe = _gradio_path(rmvpe_file)
    if rmvpe:
        library.register("rvc", rmvpe, "rmvpe.pt")
        loaded.append("rmvpe")
    g_path = _gradio_path(g_file)
    if g_path:
        library.register("rvc", g_path, "f0G40k.pth")
        loaded.append("f0G40k")
    d_path = _gradio_path(d_file)
    if d_path:
        library.register("rvc", d_path, "f0D40k.pth")
        loaded.append("f0D40k")
    return loaded


def load_support_weights(hubert_file, rmvpe_file, g_file=None, d_file=None):
    """Biblioteca: solo pesos de soporte. No toca voces ni el dropdown."""
    loaded = _support_files(hubert_file, rmvpe_file, g_file, d_file)
    if not loaded:
        return _ok("Elegí archivos y pulsá Cargar.")
    return _ok(f"Cargado: {', '.join(loaded)}.")


def load_voice_into_library(model_file, index_file, current=None):
    """Convertir: copia .pth/.index a Voces y deja esa voz elegida."""
    import library

    unchanged = gr.update()
    model_path = None
    index_note = None
    model = _gradio_path(model_file)
    if model and str(model).lower().endswith(".zip"):
        model_path = library.import_voice_archive(model)
        model = model_path
    elif model:
        stem = os.path.splitext(os.path.basename(model))[0]
        model_path = library.place_voice_file(model, stem)
    index = _gradio_path(index_file)
    if index and model_path:
        library.place_beside(model_path, index, ".index")
        index_note = "índice"
    elif index and not model_path:
        stem = os.path.splitext(os.path.basename(index))[0]
        library.place_named(index, stem, ".index")
        index_note = os.path.basename(index)
    if not model_path and not index_note:
        return unchanged, _ok("Elegí un .pth o un .index."), unchanged, unchanged
    choices = library.dropdown_choices(library.list_rvc_voices())
    selected = model_path or current
    if selected:
        rvc_upd = gr.update(choices=choices, value=selected)
    else:
        rvc_upd = refresh_library_ui()
    bits = []
    if model_path:
        bits.append(os.path.basename(model_path))
    if index_note:
        bits.append(index_note)
    cleared = gr.update(value=None)
    return rvc_upd, _ok(f"Cargado: {', '.join(bits)}."), cleared, cleared


def train_rvc_job(
    exp_name,
    dataset_files,
    epochs=10,
    hire_gpu=False,
    runpod_key=None,
    progress=gr.Progress(),
    preset=None,
    already_vocal=False,
):
    unlock = unlock_train_button()
    skipped = guard_heavy_job()
    if skipped:
        return refresh_library_ui(), status_update(KIND_RUN, skipped), unlock
    blocked = _premium_block("train")
    if blocked:
        return refresh_library_ui(), status_update(KIND_ERROR, blocked), unlock
    channel_note = None
    from job_progress import finish, wrap_progress

    progress = wrap_progress(progress, "train", "Entrenando")
    try:
        from rvc_train import train_voice

        try:
            progress(0.05, desc="Entrenando (CPU, puede tardar)…")
        except Exception:
            pass

        files = dataset_files or []
        if isinstance(files, (str, os.PathLike)):
            files = [files]
        elif not isinstance(files, (list, tuple)):
            files = [files]
        files = [_gradio_path(item) or item for item in files]
        from train_prep import channel_mismatch_warning

        channel_note = channel_mismatch_warning(exp_name, files)
        if hire_gpu and runpod_key:
            from gpu_secrets import save as save_secrets

            save_secrets({"RUNPOD_API_KEY": runpod_key})
        pth, index = train_voice(
            exp_name,
            files,
            epochs=epochs,
            progress=progress,
            preset=preset,
            already_vocal=already_vocal,
        )
        import library

        rvc_upd = refresh_library_ui()
        rvc_upd = gr.update(
            choices=library.dropdown_choices(library.list_rvc_voices()),
            value=pth,
        )
        note = f"Modelo listo: {os.path.basename(pth)}"
        if index:
            note += " (+index)"
        note += ". Ya podés Convertir."
        if channel_note:
            note = f"{channel_note} {note}"
        bar = _ok(note)
        finish(note, kind="ok")
        return rvc_upd, bar, unlock
    except ValueError as error:
        rvc_upd = refresh_library_ui()
        text = str(error)
        if "sigue entrenando" in text or "Convertir está bloqueado" in text:
            bar = status_update(KIND_RUN, text)
        else:
            bar = _err("train_rvc_job", error, MSG_TRAIN)
        finish(text, kind="error")
        return rvc_upd, bar, unlock
    except Exception as error:
        rvc_upd = refresh_library_ui()
        bar = _err("train_rvc_job", error, MSG_TRAIN)
        finish(MSG_TRAIN, kind="error")
        return rvc_upd, bar, unlock


def rvc_job(
    audio_path,
    library_model,
    train_files=None,
    allow_same=False,
    pitch=0,
    index_rate=0.75,
    protect=0.33,
    rms_mix_rate=0.25,
    f0_method="hybrid",
    auto_pitch=False,
    formant_shift=0.0,
    post_process=True,
    preset=None,
    preview_only=False,
    filter_radius=0,
    progress=gr.Progress(),
):
    import library
    from rvc_engine import convert_voice

    unlock = unlock_convert_button()
    skipped = guard_heavy_job()
    if skipped:
        return _keep(), _keep(), status_update(KIND_RUN, skipped), unlock
    blocked = _premium_block("rvc")
    if blocked:
        return _keep(), _keep(), status_update(KIND_ERROR, blocked), unlock
    from job_progress import wrap_progress

    progress = wrap_progress(progress, "convert", "Convirtiendo voz")
    try:
        progress(0.08, desc="Preparando motor de conversión…")
    except Exception:
        pass

    audio_path = _gradio_path(audio_path)
    if not audio_path or not os.path.isfile(audio_path):
        msg = "Falta el audio a convertir. Cargalo en este tab."
        from job_progress import finish

        finish(msg, kind="error")
        return _keep(), _keep(), status_update(KIND_ERROR, msg), unlock
    train_paths = []
    for item in train_files or []:
        got = _gradio_path(item) or (item if isinstance(item, str) else None)
        if got:
            train_paths.append(os.path.abspath(got))
    if os.path.abspath(audio_path) in train_paths and not allow_same:
        from job_progress import finish

        finish("Ese archivo está en Entrenar.", kind="error")
        return (
            _keep(),
            _keep(),
            status_update(
                KIND_ERROR,
                "Ese archivo está en Entrenar. Marcá "
                "«Este archivo está en Entrenar» si es a propósito.",
            ),
            unlock,
        )

    model_path = library_model
    if model_path and os.path.isfile(model_path) and not library.is_installed_voice(model_path):
        stem = os.path.splitext(os.path.basename(model_path))[0]
        model_path = library.place_voice_file(model_path, stem)
    if not model_path:
        msg = "Elegí un modelo en Convertir."
        from job_progress import finish

        finish(msg, kind="error")
        return _keep(), _keep(), status_update(KIND_ERROR, msg), unlock
    index_path = library.find_index_for_model(model_path) if model_path else None
    try:
        try:
            progress(0.35, desc="Convirtiendo voz…")
        except Exception:
            pass
        try:
            index_rate = float(index_rate)
        except (TypeError, ValueError):
            index_rate = 0.75
        try:
            protect = float(protect)
        except (TypeError, ValueError):
            protect = 0.33
        try:
            rms_mix_rate = float(rms_mix_rate)
        except (TypeError, ValueError):
            rms_mix_rate = 0.25
        if not index_path:
            index_rate = 0.0
        out_path = convert_voice(
            audio_path,
            model_path,
            index_path=index_path,
            pitch=int(pitch or 0),
            index_rate=index_rate,
            f0_method=f0_method or "hybrid",
            protect=protect,
            rms_mix_rate=rms_mix_rate,
            filter_radius=int(filter_radius or 0),
            auto_pitch=bool(auto_pitch),
            formant_shift=float(formant_shift or 0.0),
            post_process=bool(post_process),
            preview_only=bool(preview_only),
        )
        try:
            progress(1.0, desc="Listo")
        except Exception:
            pass
        name = os.path.basename(audio_path)
        model_name = os.path.splitext(os.path.basename(model_path))[0]
        index_bit = "sí" if index_path else "no"
        note = (
            f"Melodía: {name}. Voz: {model_name}. Índice: {index_bit}. "
            f"{saved_status(os.path.dirname(out_path), [out_path])}"
        )
        from job_progress import finish

        finish(note, kind="ok")
        return (
            out_path,
            out_path,
            _ok(note),
            unlock,
        )
    except ValueError as error:
        from job_progress import finish

        finish(str(error), kind="error")
        return _keep(), _keep(), _err("rvc_job", error, MSG_CONVERT), unlock
    except Exception as error:
        from job_progress import finish

        finish(MSG_CONVERT, kind="error")
        return _keep(), _keep(), _err("rvc_job", error, MSG_CONVERT), unlock


def remix_job(
    voice_path,
    instrumental_path,
    delay_milliseconds,
    match_duration,
    voice_db,
    instrumental_db,
    target_format,
    progress=gr.Progress(),
):
    unlock = unlock_join_button()
    skipped = guard_heavy_job()
    if skipped:
        return _keep(), _keep(), status_update(KIND_RUN, skipped), unlock
    from job_progress import wrap_progress

    progress = wrap_progress(progress, "remix", "Uniendo pistas")
    try:
        try:
            progress(0.3, desc="Uniendo pistas…")
        except Exception:
            pass
        voice_path = _gradio_path(voice_path)
        instrumental_path = _gradio_path(instrumental_path)
        from app_env import data_dir

        cleanup_work_temps()
        out_dir = os.path.join(data_dir(), "remix_output")
        os.makedirs(out_dir, exist_ok=True)
        wav_path = os.path.join(out_dir, "remix.wav")
        from remix import remix_to_wav

        remix_to_wav(
            voice_path,
            instrumental_path,
            wav_path,
            delay_milliseconds=delay_milliseconds or 0,
            match_duration=bool(match_duration),
            voice_db=voice_db or 0,
            instrumental_db=instrumental_db or 0,
        )
        files = convert_format([wav_path], out_dir, target_format or "WAV")
        final = files[0]
        song = current_song_stem(instrumental_path or voice_path)
        label = export_label(song, "unir")
        export_dir, copied = copy_to_downloads([final], [label], song=song)
        saved = copied[0] if copied else final
        fmt = (target_format or "WAV").upper()
        note = f"Pistas unidas ({fmt}). {saved_status(export_dir, copied)}"
        from job_progress import finish

        finish(note, kind="ok")
        return (
            saved,
            saved,
            _ok(note),
            unlock,
        )
    except ValueError as error:
        from job_progress import finish

        finish(str(error), kind="error")
        return _keep(), _keep(), _err("remix_job", error, MSG_REMIX), unlock
    except Exception as error:
        from job_progress import finish

        finish(MSG_REMIX, kind="error")
        return _keep(), _keep(), _err("remix_job", error, MSG_REMIX), unlock


def remux_job(video_path, audio_path, progress=gr.Progress()):
    try:
        video_path = _gradio_path(video_path)
        audio_path = _gradio_path(audio_path)
        from app_env import data_dir
        from video_remux import is_still_image, remux_audio

        out_dir = os.path.join(data_dir(), "Trabajos", "Remux")
        os.makedirs(out_dir, exist_ok=True)
        raw = os.path.join(out_dir, "remux.mp4")
        image = is_still_image(video_path)
        try:
            progress(0.4, desc="Pegando audio a la imagen…" if image else "Pegando audio al video…")
        except Exception:
            pass
        clip_start = 0
        try:
            import library

            clip_start = library.get_session_meta().get("clip_start") or 0
        except Exception:
            clip_start = 0
        remux_audio(
            video_path, audio_path, raw, shortest=True, clip_start=clip_start
        )
        song = current_song_stem(audio_path or video_path)
        label = export_label(song, "video")
        _, copied = copy_to_downloads([raw], [label], song=song)
        if copied and os.path.isfile(raw):
            try:
                os.remove(raw)
            except OSError:
                pass
        saved = copied[0] if copied else raw
        if image:
            note = "Imagen + audio (AAC 320k)."
        else:
            note = "Video + audio nuevo (H.264 + AAC 320k)."
        folder = os.path.dirname(saved) if saved else song_exports_dir(song)
        return saved, _ok(f"{note} {saved_status(folder, [saved] if saved else [])}")
    except ValueError as error:
        return _keep(), _err("remux_job", error, MSG_REMUX)
    except Exception as error:
        return _keep(), _err("remux_job", error, MSG_REMUX)


def chords_job(audio_path, progress=gr.Progress()):
    unlock = unlock_chords_button()
    empty = _keep(), _keep(), unlock
    skipped = guard_heavy_job()
    if skipped:
        return empty[0], empty[1], status_update(KIND_RUN, skipped), unlock
    from job_progress import finish, wrap_progress

    progress = wrap_progress(progress, "chords", "Estimando acordes")
    try:
        path = _gradio_path(audio_path)
        if not path or not os.path.isfile(str(path)):
            raise ValueError("Elegí una canción en Canción.")
        import occupancy

        occupancy.clear_cancel()
        occupancy.acquire(occupancy.HOLD_CHORDS)
        try:
            try:
                progress(0.2, desc="Estimando acordes…")
            except Exception:
                pass
            from chords import estimate_song

            text, out_path, _segments = estimate_song(path)
            try:
                progress(0.85, desc="Guardando texto…")
            except Exception:
                pass
            song = current_song_stem(path)
            label = export_label(song, "acordes")
            export_dir, copied = copy_to_downloads([out_path], [label], song=song)
            saved = copied[0] if copied else out_path
            note = f"Listo. {saved_status(export_dir, copied)}"
            finish(note, kind="ok")
            return (
                text,
                saved,
                _ok(note),
                unlock,
            )
        finally:
            occupancy.release(occupancy.HOLD_CHORDS)
    except ValueError as error:
        finish(str(error), kind="error")
        return empty[0], empty[1], _err("chords_job", error, MSG_CHORDS), unlock
    except Exception as error:
        finish(MSG_CHORDS, kind="error")
        return empty[0], empty[1], _err("chords_job", error, MSG_CHORDS), unlock


def cover_job(title, artist, audio_path, artistic):
    try:
        from album_cover import generate_cover, save_cover_with_audio

        audio_path = _gradio_path(audio_path)
        cover = None
        gemini_note = ""
        if artistic:
            try:
                from gemini_cover import available as gemini_on, generate_png
                from exports import unique_path, exports_dir

                if gemini_on():
                    dest = unique_path(exports_dir(), "portada_gemini.png")
                    cover = str(generate_png(title or "", artist or "", dest))
            except Exception:
                cover = None
                gemini_note = " Gemini no anduvo; portada local."
        if not cover:
            cover = generate_cover(title or "Audio Separator", artist or "", artistic=bool(artistic))
        saved = save_cover_with_audio(cover, audio_path)
        used = "Gemini" if cover and "portada_gemini" in cover else "local"
        folder = os.path.dirname(saved) if saved else None
        extra = f" {saved_status(folder, [saved])}" if saved else ""
        return saved, _ok(f"Portada lista ({used}).{gemini_note}{extra}")
    except ValueError as error:
        return _keep(), _err("cover_job", error, MSG_COVER)
    except Exception as error:
        return _keep(), _err("cover_job", error, MSG_COVER)


def lock_lyric_button():
    busy = _busy_lock(unlock_lyric_button, "Cambiar letra")
    if busy:
        return busy
    return (
        gr.update(interactive=False, value="Cambiando letra…"),
        status_update(KIND_RUN, RUN_LYRIC),
    )


def unlock_lyric_button():
    return gr.update(interactive=True, value="Cambiar letra")


def lock_tts_install_button():
    return (
        gr.update(interactive=False, value="Instalando TTS…"),
        status_update(KIND_RUN, RUN_TTS_INSTALL),
    )


def unlock_tts_install_button():
    return gr.update(interactive=True, value="Instalar voces TTS")


def tts_status_text():
    try:
        from tts_clone import tts_status_line

        return tts_status_line()
    except Exception:
        return "Faltan voces TTS. Instalalas acá."


def asr_status_text():
    try:
        from lyrics_asr import asr_status_line

        return asr_status_line()
    except Exception:
        return "Falta el transcriptor de letra. Instalalo acá."


def lock_asr_install_button():
    return (
        gr.update(interactive=False, value="Instalando transcriptor…"),
        status_update(KIND_RUN, RUN_ASR_INSTALL),
    )


def unlock_asr_install_button():
    return gr.update(interactive=True, value="Instalar transcriptor")


def install_asr_job(progress=gr.Progress()):
    unlock = unlock_asr_install_button()
    lines = []

    def _log(msg):
        lines.append(str(msg))
        try:
            progress(min(0.95, len(lines) / 6), desc=str(msg)[:80])
        except Exception:
            pass

    try:
        from lyrics_asr import asr_status_line, install_asr_assets, missing_asr_assets

        install_asr_assets(log=_log)
        left = missing_asr_assets()
        if left:
            return (
                status_update(KIND_ERROR, "Instalación del transcriptor incompleta."),
                "\n".join(lines[-12:]),
                asr_status_line(),
                unlock,
            )
        note = asr_status_line()
        return _ok(note), "\n".join(lines[-12:]) or note, note, unlock
    except Exception as error:
        return (
            _err("install_asr_job", error, MSG_ASR_INSTALL),
            MSG_ASR_INSTALL,
            asr_status_text(),
            unlock,
        )


def _vocal_for_lyrics(song_path, vocal_path, inst_path):
    vocal_path = _gradio_path(vocal_path)
    song_path = _gradio_path(song_path)
    inst_path = _gradio_path(inst_path)
    if vocal_path and os.path.isfile(vocal_path):
        return vocal_path
    source = song_path if song_path and os.path.isfile(song_path) else None
    if not source:
        raise ValueError("Cargá la canción o la voz separada para transcribir la letra.")
    from lyric_swap import _ensure_stems, work_dir
    import tempfile

    work = tempfile.mkdtemp(prefix="letra_asr_", dir=work_dir())
    vocal, _inst = _ensure_stems(source, None, inst_path, work)
    return vocal


def transcribe_lyrics_job(
    song_path,
    vocal_path,
    inst_path,
    language="es",
    force=False,
    progress=gr.Progress(),
    quiet=False,
):
    blocked = _premium_block("lyric")
    if blocked:
        if quiet:
            return _keep(), _keep(), _keep()
        return _keep(), _keep(), status_update(KIND_ERROR, blocked)
    song_path = _gradio_path(song_path)
    vocal_path = _gradio_path(vocal_path)
    inst_path = _gradio_path(inst_path)
    if not song_path and not vocal_path:
        return _keep(), _keep(), _keep()
    try:
        progress(0.08, desc=RUN_TRANSCRIBE)
    except Exception:
        pass
    try:
        from lyrics_asr import load_cached_transcript, transcribe_vocal, transcript_text

        vocal = _vocal_for_lyrics(song_path, vocal_path, inst_path)
        cached = None if force else load_cached_transcript(vocal)
        if cached:
            text = transcript_text(cached)
            status = (
                _keep()
                if quiet
                else _ok("Letra original en caché. Editá solo las líneas que quieras cambiar.")
            )
            return (text, text, status)
        from lyrics_asr import asr_ready

        if quiet and not asr_ready():
            return _keep(), _keep(), _keep()
        # Spanish by default; Whisper auto-detects the sung language.
        payload = transcribe_vocal(
            vocal,
            language=None,
            force=bool(force),
            progress=progress,
        )
        text = transcript_text(payload)
        lang = payload.get("language") or language or "es"
        status = (
            _keep()
            if quiet
            else _ok(
                f"Letra original lista ({lang}). Editá solo las líneas que quieras cambiar."
            )
        )
        return (text, text, status)
    except ValueError as error:
        if quiet:
            return _keep(), _keep(), _keep()
        return _keep(), _keep(), _err("transcribe_lyrics_job", error, MSG_TRANSCRIBE)
    except Exception as error:
        if quiet:
            return _keep(), _keep(), _keep()
        return _keep(), _keep(), _err("transcribe_lyrics_job", error, MSG_TRANSCRIBE)


def install_tts_job(progress=gr.Progress()):
    unlock = unlock_tts_install_button()
    lines = []

    def _log(msg):
        lines.append(str(msg))
        try:
            progress(min(0.95, len(lines) / 12), desc=str(msg)[:80])
        except Exception:
            pass

    try:
        from tts_clone import install_tts_assets, missing_tts_assets, tts_status_line

        install_tts_assets(log=_log)
        left = missing_tts_assets()
        if left:
            return (
                status_update(KIND_ERROR, "Instalación TTS incompleta."),
                "\n".join(lines[-12:]),
                tts_status_line(),
                unlock,
            )
        note = tts_status_line()
        return _ok(note), "\n".join(lines[-12:]) or note, note, unlock
    except Exception as error:
        return (
            _err("install_tts_job", error, MSG_TTS_INSTALL),
            MSG_TTS_INSTALL,
            tts_status_text(),
            unlock,
        )


def lyric_job(
    song_path,
    vocal_path,
    inst_path,
    mode,
    ref_audio,
    rvc_model,
    lyrics,
    language,
    melody_strength,
    pitch,
    voice_db,
    instrumental_db,
    target_format,
    progress=gr.Progress(),
):
    unlock = unlock_lyric_button()
    keep = (_keep(), _keep(), _keep(), unlock)
    skipped = guard_heavy_job()
    if skipped:
        return keep[0], keep[1], keep[2], status_update(KIND_RUN, skipped), unlock
    blocked = _premium_block("lyric")
    if blocked:
        return keep[0], keep[1], keep[2], status_update(KIND_ERROR, blocked), unlock
    import occupancy
    from job_progress import wrap_progress

    progress = wrap_progress(progress, "lyric", "Cambiando letra")

    try:
        occupancy.clear_cancel()
        occupancy.acquire(occupancy.HOLD_LYRIC)
    except ValueError as error:
        return keep[0], keep[1], keep[2], _err("lyric_job", error, MSG_LYRIC), unlock
    try:
        from lyric_swap import swap_lyrics
        from uvr_runtime import convert_format

        song_path = _gradio_path(song_path)
        vocal_path = _gradio_path(vocal_path)
        inst_path = _gradio_path(inst_path)
        ref_audio = _gradio_path(ref_audio)
        original_lyrics = None
        phrase_timings = None
        try:
            from lyrics_asr import (
                lines_from_transcript,
                load_cached_transcript,
                timings_from_transcript,
                transcript_text,
            )

            vocal_for_cache = vocal_path if vocal_path and os.path.isfile(str(vocal_path)) else None
            cached = load_cached_transcript(vocal_for_cache) if vocal_for_cache else None
            if cached:
                original_lyrics = transcript_text(cached)
                phrase_timings = timings_from_transcript(cached)
                if not lines_from_transcript(cached):
                    original_lyrics = None
                    phrase_timings = None
        except Exception:
            original_lyrics = None
            phrase_timings = None
        result = swap_lyrics(
            lyrics,
            song_path=song_path,
            vocal_path=vocal_path,
            instrumental_path=inst_path,
            ref_audio_path=ref_audio,
            mode=mode or "zero-shot",
            rvc_model=rvc_model,
            language=language or "es",
            melody_strength=float(melody_strength or 0),
            pitch=int(pitch or 0),
            voice_db=float(voice_db or 0),
            instrumental_db=float(instrumental_db or 0),
            original_lyrics=original_lyrics,
            phrase_timings=phrase_timings,
            progress=progress,
        )
        song = current_song_stem(song_path or inst_path or vocal_path)
        voice_label = export_label(song, "letra-voz")
        final_label = export_label(song, "letra-final")
        fmt = (target_format or "WAV").upper()
        files = convert_format([result["final"]], os.path.dirname(result["final"]), fmt)
        final = files[0]
        export_dir, copied = copy_to_downloads(
            [result["voice"], final],
            [voice_label, final_label],
            song=song,
        )
        voice_saved = copied[0] if copied else result["voice"]
        final_saved = copied[1] if len(copied) > 1 else final
        note = f"Letra nueva lista. {saved_status(export_dir, copied)}"
        warnings = result.get("warnings") or []
        if warnings:
            note = note + " " + " ".join(str(item) for item in warnings)
        from job_progress import finish

        finish(note, kind="ok")
        return (
            voice_saved,
            final_saved,
            final_saved,
            _ok(note),
            unlock,
        )
    except ValueError as error:
        from job_progress import finish

        finish(str(error), kind="error")
        return _keep(), _keep(), _keep(), _err("lyric_job", error, MSG_LYRIC), unlock
    except Exception as error:
        from job_progress import finish

        finish(MSG_LYRIC, kind="error")
        return _keep(), _keep(), _keep(), _err("lyric_job", error, MSG_LYRIC), unlock
    finally:
        occupancy.release(occupancy.HOLD_LYRIC)


def _line_index(value) -> int:
    try:
        number = int(value or 1)
    except (TypeError, ValueError):
        number = 1
    return max(1, number) - 1


def preview_lyric_original_job(line_number):
    blocked = _premium_block("lyric")
    if blocked:
        return _keep(), status_update(KIND_ERROR, blocked)
    try:
        from lyric_swap import preview_line

        path = preview_line(_line_index(line_number), "original")
        return path, _ok("Frase original lista para comparar.")
    except ValueError as error:
        return _keep(), _err("preview_lyric_original_job", error, MSG_LYRIC)
    except Exception as error:
        return _keep(), _err("preview_lyric_original_job", error, MSG_LYRIC)


def preview_lyric_new_job(line_number):
    blocked = _premium_block("lyric")
    if blocked:
        return _keep(), status_update(KIND_ERROR, blocked)
    try:
        from lyric_swap import preview_line

        path = preview_line(_line_index(line_number), "nueva")
        return path, _ok("Frase nueva lista para comparar.")
    except ValueError as error:
        return _keep(), _err("preview_lyric_new_job", error, MSG_LYRIC)
    except Exception as error:
        return _keep(), _err("preview_lyric_new_job", error, MSG_LYRIC)


def regenerate_lyric_line_job(
    line_number,
    lyrics,
    mode,
    rvc_model,
    ref_audio,
    language,
    melody_strength,
    pitch,
):
    blocked = _premium_block("lyric")
    keep = (_keep(), _keep(), _keep(), status_update(KIND_ERROR, blocked) if blocked else _keep())
    if blocked:
        return keep[0], keep[1], keep[2], keep[3]
    try:
        from lyric_swap import regenerate_line, split_lyric_lines

        lines = split_lyric_lines(lyrics)
        idx = _line_index(line_number)
        if idx >= len(lines):
            raise ValueError("Elegí una frase que exista en la letra nueva.")
        result = regenerate_line(
            idx,
            lines[idx],
            mode=mode or "zero-shot",
            rvc_model=rvc_model,
            ref_audio_path=_gradio_path(ref_audio),
            language=language or "es",
            melody_strength=float(melody_strength or 0.92),
            pitch=int(pitch or 0),
        )
        return result["voice"], result["final"], result["final"], _ok("Frase regenerada.")
    except ValueError as error:
        return _keep(), _keep(), _keep(), _err("regenerate_lyric_line_job", error, MSG_LYRIC)
    except Exception as error:
        return _keep(), _keep(), _keep(), _err("regenerate_lyric_line_job", error, MSG_LYRIC)


def keep_lyric_line_job(line_number):
    blocked = _premium_block("lyric")
    if blocked:
        return _keep(), _keep(), _keep(), status_update(KIND_ERROR, blocked)
    try:
        from lyric_swap import keep_original_line

        result = keep_original_line(_line_index(line_number))
        return result["voice"], result["final"], result["final"], _ok("Quedó la voz original en esa frase.")
    except ValueError as error:
        return _keep(), _keep(), _keep(), _err("keep_lyric_line_job", error, MSG_LYRIC)
    except Exception as error:
        return _keep(), _keep(), _keep(), _err("keep_lyric_line_job", error, MSG_LYRIC)


def undo_lyric_line_job(line_number):
    blocked = _premium_block("lyric")
    if blocked:
        return _keep(), _keep(), _keep(), status_update(KIND_ERROR, blocked)
    try:
        from lyric_swap import undo_line

        result = undo_line(_line_index(line_number))
        return result["voice"], result["final"], result["final"], _ok("Deshice el último cambio de esa frase.")
    except ValueError as error:
        return _keep(), _keep(), _keep(), _err("undo_lyric_line_job", error, MSG_LYRIC)
    except Exception as error:
        return _keep(), _keep(), _keep(), _err("undo_lyric_line_job", error, MSG_LYRIC)


def lyric_quick_train_job(song_path, vocal_path, inst_path, progress=gr.Progress()):
    blocked = _premium_block("train")
    if blocked:
        return refresh_library_ui(), status_update(KIND_ERROR, blocked)
    try:
        from lyric_swap import _ensure_stems, work_dir
        from rvc_train import train_voice
        import tempfile
        import library

        vocal = _vocal_for_lyrics(song_path, vocal_path, inst_path)
        work = tempfile.mkdtemp(prefix="letra_train_", dir=work_dir())
        if not vocal_path:
            vocal, _inst = _ensure_stems(
                _gradio_path(song_path), None, _gradio_path(inst_path), work
            )
        name = "cantante_cancion"
        pth, _index = train_voice(
            name, [vocal], epochs=12, progress=progress, preset="rapido"
        )
        rvc_upd = gr.update(
            choices=library.dropdown_choices(library.list_rvc_voices()),
            value=pth,
        )
        return rvc_upd, _ok(
            "Entrené una voz rápida con la voz de esta canción. Elegí modo RVC y volvé a Cambiar letra."
        )
    except ValueError as error:
        return refresh_library_ui(), _err("lyric_quick_train_job", error, MSG_TRAIN)
    except Exception as error:
        return refresh_library_ui(), _err("lyric_quick_train_job", error, MSG_TRAIN)


def update_version_text():
    try:
        from app_updater import current_version_text

        return current_version_text()
    except Exception:
        return "Versión instalada: desconocida."


def update_detail_idle():
    return "Pulsá Buscar actualizaciones para ver si hay una versión nueva."


def lock_check_updates_button():
    return (
        gr.update(interactive=False, value="Buscando…"),
        status_update(KIND_RUN, RUN_UPDATE_CHECK),
    )


def unlock_check_updates_button():
    return gr.update(interactive=True, value="Buscar actualizaciones")


def lock_apply_update_button():
    return (
        gr.update(interactive=False, value="Actualizando…"),
        status_update(KIND_RUN, RUN_UPDATE_APPLY),
    )


def unlock_apply_update_button():
    return gr.update(interactive=True, value="Actualizar app")


def _update_detail(result):
    lines = [result.get("message") or ""]
    summary = (result.get("summary") or "").strip()
    date = (result.get("date") or "").strip()
    remote = (result.get("remote") or "").strip()
    if result.get("available") and summary:
        lines.append(f"Novedad: {summary}")
    if date:
        lines.append(f"Fecha: {date}")
    if remote:
        lines.append(f"Remoto: {remote[:7]}")
    if result.get("needs_restart"):
        lines.append("Cerrá y volvé a abrir la app para aplicar los cambios.")
    return "\n".join(line for line in lines if line)


def check_updates_job():
    unlock = unlock_check_updates_button()
    try:
        from app_updater import check_for_updates

        result = check_for_updates()
        kind = KIND_OK if result.get("ok") else KIND_ERROR
        return (
            status_update(kind, result.get("message") or MSG_UPDATE),
            update_version_text(),
            _update_detail(result),
            unlock,
            gr.update(interactive=True, value="Actualizar app"),
        )
    except Exception as error:
        return (
            _err("check_updates_job", error, MSG_UPDATE),
            update_version_text(),
            MSG_UPDATE,
            unlock,
            gr.update(interactive=True, value="Actualizar app"),
        )


def apply_update_job():
    unlock = unlock_apply_update_button()
    try:
        from app_updater import apply_update

        result = apply_update()
        if result.get("ok") and result.get("needs_restart"):
            try:
                from rvc_deps import ensure_for_install

                ensure_for_install()
            except Exception:
                detail = _update_detail(result)
                detail += "\nSi Entrenar falla, pulsá Reparar."
                return (
                    status_update(KIND_OK, result.get("message") or MSG_UPDATE),
                    update_version_text(),
                    detail,
                    gr.update(interactive=False, value="Actualizar app"),
                )
        kind = KIND_OK if result.get("ok") else KIND_ERROR
        apply_on = not bool(result.get("ok"))
        return (
            status_update(kind, result.get("message") or MSG_UPDATE),
            update_version_text(),
            _update_detail(result),
            gr.update(interactive=apply_on, value="Actualizar app"),
        )
    except Exception as error:
        return (
            _err("apply_update_job", error, MSG_UPDATE),
            update_version_text(),
            MSG_UPDATE,
            unlock,
        )


def batch_separate_job(files, stem, target_format="MP3", progress=gr.Progress()):
    """Premium: separate several local songs in one pass."""
    skipped = guard_heavy_job()
    if skipped:
        return None, status_update(KIND_RUN, skipped)
    blocked = _premium_block("batch")
    if blocked:
        return None, status_update(KIND_ERROR, blocked)
    from job_progress import wrap_progress

    progress = wrap_progress(progress, "batch", "Separando lote")
    paths = []
    for item in files or []:
        path = _gradio_path(item) or (item if isinstance(item, str) else None)
        if path and os.path.isfile(str(path)):
            paths.append(str(path))
    if not paths:
        from job_progress import finish

        finish("Elegí al menos una canción para el lote.", kind="error")
        return None, status_update(KIND_ERROR, "Elegí al menos una canción para el lote.")
    from uvr_runtime import _sound_separate
    import licensing

    copied_all = []
    errors = []
    total = len(paths)
    for index, path in enumerate(paths, start=1):
        try:
            progress((index - 1) / total, desc=f"Lote {index}/{total}…")
        except Exception:
            pass
        try:
            licensing.guard_separation(
                path, target_format=target_format, batch_count=1
            )
            _vocal, _bg, copied, _status, _btn = _sound_separate(
                path,
                stem,
                False,
                False,
                True,
                True,
                0.15,
                0.7,
                0.8,
                0.2,
                0.0,
                0.0,
                -15,
                4.0,
                1,
                100,
                0,
                120,
                11000,
                0.1,
                0.5,
                0.25,
                -20,
                2.5,
                15,
                80,
                3,
                target_format,
                progress=progress,
            )
            licensing.record_separation()
            if copied:
                copied_all.extend(copied if isinstance(copied, list) else [copied])
        except Exception as error:
            errors.append(f"{os.path.basename(path)}: {error}")
    from job_progress import finish

    if not copied_all and errors:
        finish("No pude separar el lote.", kind="error")
        return None, status_update(KIND_ERROR, "No pude separar el lote. " + errors[0])
    note = f"Lote listo: {len(paths) - len(errors)} de {total} canciones."
    if errors:
        note += " Algunas fallaron."
    finish(note, kind="ok")
    return copied_all or None, _ok(note)


def license_status_markdown():
    import licensing

    return licensing.status_markdown()


def license_badge_markdown():
    import licensing

    return licensing.badge_markdown()


def activate_license_job(license_key):
    import licensing

    try:
        licensing.activate(license_key or "")
        return (
            licensing.status_markdown(),
            licensing.badge_markdown(),
            _ok("Licencia Premium activada."),
            "",
        )
    except licensing.LicenseError as error:
        return (
            licensing.status_markdown(),
            licensing.badge_markdown(),
            status_update(KIND_ERROR, str(error)),
            license_key or "",
        )
    except Exception as error:
        return (
            licensing.status_markdown(),
            licensing.badge_markdown(),
            _err("activate_license_job", error, "No pude activar esa clave."),
            license_key or "",
        )


def deactivate_license_job():
    import licensing

    licensing.deactivate()
    return (
        licensing.status_markdown(),
        licensing.badge_markdown(),
        _ok("Licencia desactivada. Quedó el plan que corresponda."),
        "",
    )


def buy_premium_job():
    import licensing

    url = licensing.open_checkout()
    return _ok(f"Abrí el pago en el navegador: {url}")


def manage_subscription_job():
    import licensing

    url = licensing.open_manage()
    return _ok(f"Abrí la gestión de la suscripción: {url}")


def restore_purchase_job(email):
    import licensing

    try:
        message = licensing.restore_purchase(email or "")
        return (
            licensing.status_markdown(),
            licensing.badge_markdown(),
            _ok(message),
        )
    except licensing.LicenseError as error:
        return (
            licensing.status_markdown(),
            licensing.badge_markdown(),
            status_update(KIND_ERROR, str(error)),
        )
    except Exception as error:
        return (
            licensing.status_markdown(),
            licensing.badge_markdown(),
            _err("restore_purchase_job", error, "No pude restaurar la compra."),
        )


def refresh_license_job():
    import licensing

    licensing.maybe_refresh(force=True)
    return (
        licensing.status_markdown(),
        licensing.badge_markdown(),
        _ok("Licencia actualizada."),
    )


def dismiss_welcome_job():
    import licensing

    licensing.dismiss_onboarding()
    return gr.update(visible=False)


def refresh_license_chrome():
    import licensing

    licensing.maybe_refresh()
    premium = licensing.is_premium()
    welcome_on = licensing.needs_onboarding()
    return (
        licensing.badge_markdown(),
        gr.update(visible=welcome_on),
        licensing.welcome_markdown(),
        licensing.upsell_markdown(licensing.FEATURE_YOUTUBE),
        licensing.upsell_markdown(licensing.FEATURE_RVC),
        licensing.upsell_markdown(licensing.FEATURE_LYRIC),
        licensing.upsell_markdown(licensing.FEATURE_TRAIN),
        licensing.upsell_markdown(licensing.FEATURE_BATCH),
        licensing.upsell_markdown(licensing.FEATURE_SONG),
        licensing.status_markdown(),
        licensing.about_markdown(),
        "" if premium else licensing.limits_markdown(),
    )


def rename_voice_job(model_path, new_name):
    import library

    try:
        placed = library.rename_voice(model_path, new_name)
    except ValueError as error:
        return refresh_library_ui(), _err("rename_voice_job", error, "No pude renombrar la voz.")
    choices = library.dropdown_choices(library.list_rvc_voices())
    return gr.update(choices=choices, value=placed), _ok(f"Voz renombrada: {os.path.basename(placed)}")


def delete_voice_job(model_path):
    import library

    try:
        library.delete_voice(model_path)
    except ValueError as error:
        return refresh_library_ui(), _err("delete_voice_job", error, "No pude borrar la voz.")
    return refresh_library_ui(), _ok("Voz borrada de la biblioteca.")


def import_voice_url_job(url, current=None):
    import library

    try:
        placed = library.import_voice_url(url)
    except Exception as error:
        return (
            gr.update(),
            _err("import_voice_url_job", error, "No pude importar esa URL."),
        )
    choices = library.dropdown_choices(library.list_rvc_voices())
    value = placed if str(placed).endswith(".pth") else current
    return gr.update(choices=choices, value=value), _ok(f"Importado: {os.path.basename(str(placed))}")


def apply_convert_preset_job(preset, model_path):
    from voice_presets import load_model_preset, merge_preset, preset_values

    chosen = merge_preset(preset_values(preset), load_model_preset(model_path) if model_path else None)
    return (
        chosen.get("index_rate", 0.75),
        chosen.get("protect", 0.33),
        chosen.get("rms_mix_rate", 0.25),
        chosen.get("f0_method", "hybrid"),
        bool(chosen.get("post_process", True)),
    )


def save_convert_preset_job(model_path, index_rate, protect, rms_mix_rate, f0_method, post_process):
    from voice_presets import save_model_preset

    try:
        save_model_preset(
            model_path,
            {
                "index_rate": float(index_rate),
                "protect": float(protect),
                "rms_mix_rate": float(rms_mix_rate),
                "f0_method": f0_method or "hybrid",
                "post_process": bool(post_process),
            },
        )
    except ValueError as error:
        return _err("save_convert_preset_job", error, "No pude guardar el preset.")
    return _ok("Preset guardado para este modelo.")


def suggest_pitch_job(audio_path, model_path):
    audio_path = _gradio_path(audio_path)
    if not audio_path or not os.path.isfile(str(audio_path)):
        return 0, _err("suggest_pitch_job", ValueError("Falta el audio."), "Falta el audio a convertir.")
    try:
        import audio_io
        import library
        from vc_pitch import median_voiced_f0, model_target_hz, suggest_pitch_shift

        wave, sr = audio_io.load(audio_path, mono=True, sr=16000)
        source_hz = median_voiced_f0(wave, sr)
        target_hz = model_target_hz(library.inspect_voice_model(model_path) if model_path else {})
        shift = suggest_pitch_shift(source_hz, target_hz)
        note = (
            f"Tono sugerido: {shift:+d} st "
            f"(fuente {source_hz:.0f} Hz → modelo ~{target_hz:.0f} Hz)."
        )
        return shift, _ok(note)
    except Exception as error:
        return 0, _err("suggest_pitch_job", error, "No pude estimar el tono.")


def preview_rvc_job(
    audio_path,
    library_model,
    train_files=None,
    allow_same=False,
    pitch=0,
    index_rate=0.75,
    protect=0.33,
    rms_mix_rate=0.25,
    f0_method="hybrid",
    auto_pitch=False,
    formant_shift=0.0,
    post_process=True,
    preset=None,
    progress=gr.Progress(),
):
    converted, remix, status, unlock = rvc_job(
        audio_path,
        library_model,
        train_files,
        allow_same,
        pitch,
        index_rate,
        protect,
        rms_mix_rate,
        f0_method,
        auto_pitch,
        formant_shift,
        post_process,
        preset,
        True,
        0,
        progress,
    )
    source_preview = _keep()
    try:
        from vc_quality import extract_preview_clip
        from app_env import data_dir

        path = _gradio_path(audio_path)
        if path and os.path.isfile(path):
            dest = os.path.join(data_dir(), "rvc_output", "preview_src.wav")
            source_preview = extract_preview_clip(path, dest)
    except Exception:
        source_preview = _keep()
    return source_preview, converted, status, unlock


def analyze_train_dataset_job(dataset_files, epochs=30):
    from train_quality import dataset_report, format_report
    from train_prep import _paths, format_train_eta
    import audio_io

    files = dataset_files or []
    if isinstance(files, (str, os.PathLike)):
        files = [files]
    paths = _paths(files)
    if not paths:
        return _ok("Subí audios para ver minutos útiles.")
    report = format_report(dataset_report(paths))
    duration = 0.0
    for path in paths:
        try:
            duration += float(audio_io.get_duration(filename=path))
        except Exception:
            continue
    try:
        n_epochs = int(epochs or 30)
    except (TypeError, ValueError):
        n_epochs = 30
    eta = format_train_eta(duration, n_epochs)
    return _ok(f"{report} {eta}")


def repair_train_deps_job():
    from rvc_deps import repair

    try:
        result = repair()
    except Exception as error:
        return (
            _err("repair_train_deps_job", error, "No pude reparar los módulos."),
            gr.update(visible=True),
            "No pude reparar los módulos.",
        )
    kind = KIND_OK if result.get("ok") else KIND_ERROR
    message = result.get("message") or ""
    return (
        status_update(kind, message),
        gr.update(visible=not bool(result.get("ok"))),
        message,
    )


def boot_train_deps_job():
    from rvc_deps import check_report

    try:
        report = check_report()
    except Exception:
        return gr.update(visible=False), ""
    if report.get("ok"):
        return gr.update(visible=False), ""
    return gr.update(visible=True, value="Reparar"), report.get("message") or ""


def apply_train_preset_job(preset):
    from train_quality import train_preset

    chosen = train_preset(preset)
    return int(chosen.get("epochs") or 30)


def test_trained_voice_job(model_path, sample_audio=None, progress=gr.Progress()):
    """One-click convert of a short clip with the selected library voice."""
    audio = _gradio_path(sample_audio)
    if not audio or not os.path.isfile(str(audio)):
        try:
            import library

            meta = library.get_session_meta()
            audio = meta.get("last_vocal_path") or meta.get("last_audio_path")
        except Exception:
            audio = None
    if not audio or not os.path.isfile(str(audio)):
        return _keep(), _keep(), status_update(
            KIND_ERROR, "No hay un audio de prueba. Convertí o separá una voz primero."
        ), unlock_convert_button()
    return rvc_job(
        audio,
        model_path,
        pitch=0,
        preview_only=True,
        preset="fiel",
        progress=progress,
    )


def voicestudio_status_text():
    try:
        import voicestudio

        return voicestudio.status_markdown()
    except Exception:
        return "VoiceStudio: no instalado."


def lock_omni_install_button():
    busy = _busy_lock(unlock_omni_install_button, "Instalar motor VoiceStudio")
    if busy:
        return busy
    return (
        gr.update(interactive=False, value="Instalando VoiceStudio…"),
        status_update(KIND_RUN, "Instalando VoiceStudio… baja el motor y los pesos, puede tardar."),
    )


def unlock_omni_install_button():
    return gr.update(interactive=True, value="Instalar motor VoiceStudio")


def install_omni_job(progress=gr.Progress()):
    unlock = unlock_omni_install_button()
    skipped = guard_heavy_job()
    if skipped:
        return status_update(KIND_RUN, skipped), gr.update(), gr.update(), unlock
    from job_progress import finish, wrap_progress

    progress = wrap_progress(progress, "install_omni", "Instalando VoiceStudio")
    lines = []

    def _log(msg):
        lines.append(str(msg))
        try:
            progress(min(0.95, len(lines) / 20), desc=str(msg)[:80])
        except Exception:
            pass

    try:
        from omnivoice_runner import install_engine
        import voicestudio

        install_engine(log=_log)
        note = "VoiceStudio listo. Ya podés clonar y hablar en esta Mac."
        finish(note, kind="ok")
        return (
            _ok(note),
            "\n".join(lines[-12:] + [note]),
            voicestudio.status_markdown(),
            unlock,
        )
    except Exception as error:
        from ui_status import MSG_INSTALL_OMNI

        finish(MSG_INSTALL_OMNI, kind="error")
        return (
            _err("install_omni_job", error, MSG_INSTALL_OMNI),
            "\n".join(lines[-12:]) or MSG_INSTALL_OMNI,
            voicestudio_status_text(),
            unlock,
        )


def clone_voicestudio_job(ref_audio, text, instruct, progress=gr.Progress()):
    import voicestudio
    from app_env import data_dir
    from job_progress import finish, wrap_progress

    skipped = guard_heavy_job()
    if skipped:
        return None, status_update(KIND_RUN, skipped)
    ref_audio = _gradio_path(ref_audio)
    dest = os.path.join(data_dir(), "clone_output", "voicestudio.wav")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    import occupancy

    try:
        occupancy.clear_cancel()
        occupancy.acquire(occupancy.HOLD_OMNI)
    except ValueError as error:
        return None, _err("clone_voicestudio_job", error, "No se pudo clonar la voz.")
    progress = wrap_progress(progress, "omni", "Generando con VoiceStudio")
    try:
        if ref_audio and os.path.isfile(str(ref_audio)):
            voicestudio.clone(text, ref_audio, dest, language="es")
        elif str(instruct or "").strip():
            voicestudio.design(text, dest, instruct=instruct, language="es")
        else:
            voicestudio.speak(text, dest, language="es")
        note = "VoiceStudio generó el audio en esta Mac."
        finish(note, kind="ok")
        return dest, _ok(note)
    except Exception as error:
        finish("No se pudo clonar la voz.", kind="error")
        return None, _err("clone_voicestudio_job", error, "No se pudo clonar la voz.")
    finally:
        occupancy.release(occupancy.HOLD_OMNI)


def speak_voicestudio_job(text, instruct, progress=gr.Progress()):
    return clone_voicestudio_job(None, text, instruct, progress=progress)


def probe_voicestudio_job():
    import voicestudio

    try:
        payload = voicestudio.health()
    except Exception as error:
        return _err("probe_voicestudio_job", error, "VoiceStudio no está listo.")
    detail = ""
    if isinstance(payload, dict):
        detail = str(payload.get("engine") or payload.get("status") or payload.get("ok") or "ok")
    return _ok(f"VoiceStudio listo ({detail}). Solo uso personal.")


def save_autograpp_job(api_key):
    import autograpp

    autograpp.save_settings(api_key=api_key)
    if autograpp.load_settings().get("api_key"):
        return _ok("Clave de Autograpp guardada en esta Mac. El archivo no se sube.")
    return _ok("Autograpp queda opt-in: pegá la clave agr_… cuando quieras registrar.")


def autograpp_file_job(path, titulo=""):
    blocked = _premium_block("autograpp")
    if blocked:
        return status_update(KIND_ERROR, blocked)
    import autograpp

    try:
        result = autograpp.register_file(
            _gradio_path(path) or path, titulo=titulo or "", open_browser=True
        )
    except Exception as error:
        return _err(
            "autograpp_file_job",
            error,
            "No se pudo preparar el registro en Autograpp.",
        )
    url = result.get("url") or ""
    digest = result.get("sha256") or ""
    note = f"Huella lista ({digest[:12]}…). El archivo no salió de esta Mac."
    if url:
        note += " Abrí el enlace de Autograpp para firmar."
    return _ok(note)


def autograpp_lyrics_job(text, titulo=""):
    blocked = _premium_block("autograpp")
    if blocked:
        return status_update(KIND_ERROR, blocked)
    import autograpp

    try:
        result = autograpp.register_lyrics(text, titulo=titulo or "Letra", open_browser=True)
    except Exception as error:
        return _err(
            "autograpp_lyrics_job",
            error,
            "No se pudo preparar el registro de la letra.",
        )
    digest = result.get("sha256") or ""
    return _ok(
        f"Huella de la letra lista ({digest[:12]}…). Firmá en Autograpp para el sello."
    )


