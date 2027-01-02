"""Gradio jobs for Generar canción (ACE-Step 1.5 on CPU). No torch here."""
from __future__ import annotations

import gradio as gr

from exports import copy_to_downloads, export_label
from ui_status import (
    KIND_ERROR,
    KIND_OK,
    KIND_RUN,
    MSG_INSTALL_SONG,
    MSG_SONG,
    RUN_INSTALL_SONG,
    RUN_SONG,
    fail,
    status_update,
)

GEN_LABEL = "Generar canción"
INSTALL_LABEL = "Instalar generador"

LANGUAGES = [
    ("Automático", "unknown"),
    ("Español", "es"),
    ("Inglés", "en"),
    ("Portugués", "pt"),
    ("Italiano", "it"),
    ("Francés", "fr"),
]


def generator_ready() -> bool:
    try:
        from ace_runner import generator_ready as _ready

        return _ready()
    except Exception:
        return False


def lock_song_button():
    from app_jobs import _busy_lock

    busy = _busy_lock(unlock_song_button, GEN_LABEL)
    if busy:
        return busy
    return (
        gr.update(interactive=False, value="Generando…"),
        status_update(KIND_RUN, RUN_SONG),
    )


def unlock_song_button():
    return gr.update(interactive=True, value=GEN_LABEL)


def lock_song_install_button():
    return (
        gr.update(interactive=False, value="Instalando…"),
        status_update(KIND_RUN, RUN_INSTALL_SONG),
    )


def unlock_song_install_button():
    return gr.update(interactive=True, value=INSTALL_LABEL)


def _title_from(caption: str) -> str:
    words = [w for w in str(caption or "").split() if w][:5]
    return "-".join(words) or "cancion"


def song_job(
    caption,
    lyrics,
    instrumental,
    duration,
    bpm,
    seed,
    vocal_language,
    progress=gr.Progress(),
):
    unlock = unlock_song_button()
    from app_jobs import guard_heavy_job
    from job_progress import finish, wrap_progress

    skipped = guard_heavy_job()
    if skipped:
        return None, None, status_update(KIND_RUN, skipped), unlock
    import licensing

    try:
        licensing.require_premium(licensing.FEATURE_SONG)
    except licensing.LicenseError as error:
        from ui_status import KIND_ERROR, status_update

        return (
            None,
            None,
            status_update(KIND_ERROR, str(error)),
            unlock,
        )
    try:
        import occupancy
        from ace_runner import generate_song

        occupancy.clear_cancel()
        occupancy.acquire(occupancy.HOLD_SONG)
        progress = wrap_progress(progress, "song", "Generando canción")
        try:
            out = generate_song(
                caption,
                lyrics,
                instrumental=bool(instrumental),
                duration=float(duration or 30),
                bpm=int(bpm) if bpm else None,
                seed=int(seed) if seed is not None else -1,
                vocal_language=vocal_language or "unknown",
                progress=progress,
            )
        finally:
            occupancy.release(occupancy.HOLD_SONG)
        song = _title_from(caption)
        label = export_label(song, "cancion")
        export_dir, copied = copy_to_downloads([out], [label], song=song)
        saved = copied[0] if copied else out
        note = f"Listo. La canción está en {export_dir}."
        finish(note, kind="ok")
        return (
            saved,
            saved,
            status_update(KIND_OK, note),
            unlock,
        )
    except Exception as error:
        finish(MSG_SONG, kind="error")
        return (
            None,
            None,
            status_update(KIND_ERROR, fail("song_job", error, MSG_SONG)),
            unlock,
        )


def install_song_job(progress=gr.Progress()):
    unlock = unlock_song_install_button()
    lines = []

    def _log(msg):
        lines.append(str(msg))
        try:
            progress(min(len(lines), 40) / 50, desc=str(msg)[:80])
        except Exception:
            pass

    try:
        from ace_runner import install_generator

        install_generator(log=_log)
        note = "Generador listo. Ya podés usar Generar canción."
        return (
            status_update(KIND_OK, note),
            "\n".join(lines[-12:] + [note]),
            unlock,
            unlock_song_button(),
        )
    except Exception as error:
        return (
            status_update(KIND_ERROR, fail("install_song_job", error, MSG_INSTALL_SONG)),
            "\n".join(lines[-12:]) or MSG_INSTALL_SONG,
            unlock,
            gr.update(),
        )
