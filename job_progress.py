"""Live job status that survives tab switches and window reloads.

Heavy jobs write stage / percent / ETA here. The UI polls /job-progress
every second so the bar stays honest even when Gradio's own tracker is
hidden or the original click is gone after a reload.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

_LOCK = threading.Lock()
_STATE = {
    "running": False,
    "job": None,
    "stage": "",
    "percent": None,
    "eta_s": None,
    "started": None,
    "updated": None,
    "elapsed_s": 0,
    "message": "",
    "kind": "idle",
}
_HEARTBEAT = None
_HEARTBEAT_STOP = threading.Event()
_SKIP = 0
_TOAST = ""
_TOAST_AT = 0.0

JOB_LABELS = {
    "separate": "Separando voz",
    "youtube": "Descargando de YouTube",
    "convert": "Convirtiendo voz",
    "train": "Entrenando",
    "lyric": "Cambiando letra",
    "song": "Generando canción",
    "chords": "Estimando acordes",
    "remix": "Uniendo pistas",
    "install": "Completando instalación",
    "batch": "Separando lote",
    "transcribe": "Transcribiendo letra",
    "omni": "Generando con VoiceStudio",
    "install_omni": "Instalando VoiceStudio",
}


def progress_path() -> Path:
    from app_env import data_dir

    path = Path(data_dir()) / "library" / "train_runs" / "job_progress.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _fmt_elapsed(seconds: float) -> str:
    total = max(0, int(seconds))
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def _fmt_eta(seconds: float | None) -> str | None:
    if seconds is None:
        return None
    remain = max(0, int(round(seconds)))
    if remain < 60:
        return f"faltan ~{remain} s"
    minutes = max(1, int(round(remain / 60.0)))
    if minutes == 1:
        return "faltan ~1 min"
    return f"faltan ~{minutes} min"


def format_message(state: dict | None = None) -> str:
    data = state if state is not None else snapshot()
    if not data.get("running"):
        return data.get("message") or ""
    stage = (data.get("stage") or JOB_LABELS.get(data.get("job") or "", "Trabajando")).strip()
    percent = data.get("percent")
    elapsed = float(data.get("elapsed_s") or 0)
    if percent is None or float(percent) <= 0:
        return f"{stage} — {_fmt_elapsed(elapsed)}"
    pct = int(round(max(0.0, min(1.0, float(percent))) * 100))
    eta = _fmt_eta(data.get("eta_s"))
    if eta:
        return f"{stage} — {pct}% — {eta}"
    return f"{stage} — {pct}% — {_fmt_elapsed(elapsed)}"


def _persist_unlocked() -> None:
    payload = dict(_STATE)
    payload["message"] = format_message(payload)
    try:
        progress_path().write_text(json.dumps(payload), encoding="utf-8")
    except OSError:
        pass


def _refresh_times_unlocked() -> None:
    started = _STATE.get("started")
    now = time.time()
    if started:
        _STATE["elapsed_s"] = max(0.0, now - float(started))
    percent = _STATE.get("percent")
    if (
        _STATE.get("running")
        and percent is not None
        and float(percent) > 0.04
        and started
    ):
        elapsed = float(_STATE["elapsed_s"] or 0)
        frac = min(0.99, float(percent))
        _STATE["eta_s"] = max(0.0, elapsed * (1.0 - frac) / frac)
    elif percent is None or float(percent or 0) <= 0.04:
        _STATE["eta_s"] = None
    _STATE["updated"] = now
    _STATE["message"] = format_message(_STATE)


def _heartbeat_loop() -> None:
    while not _HEARTBEAT_STOP.wait(1.0):
        with _LOCK:
            if not _STATE.get("running"):
                break
            _refresh_times_unlocked()
            _persist_unlocked()


def _ensure_heartbeat() -> None:
    global _HEARTBEAT
    if _HEARTBEAT is not None and _HEARTBEAT.is_alive():
        return
    _HEARTBEAT_STOP.clear()
    _HEARTBEAT = threading.Thread(
        target=_heartbeat_loop, name="job-progress", daemon=True
    )
    _HEARTBEAT.start()


def start(job: str, stage: str | None = None) -> dict:
    label = stage or JOB_LABELS.get(job, "Trabajando")
    with _LOCK:
        now = time.time()
        _STATE.update(
            {
                "running": True,
                "job": job,
                "stage": label,
                "percent": None,
                "eta_s": None,
                "started": now,
                "updated": now,
                "elapsed_s": 0,
                "kind": "run",
            }
        )
        _STATE["message"] = format_message(_STATE)
        _persist_unlocked()
    _ensure_heartbeat()
    return snapshot()


def update(percent=None, stage: str | None = None, job: str | None = None) -> dict:
    with _LOCK:
        if not _STATE.get("running"):
            now = time.time()
            _STATE.update(
                {
                    "running": True,
                    "started": now,
                    "kind": "run",
                    "job": job or _STATE.get("job") or "job",
                }
            )
        if job:
            _STATE["job"] = job
        if stage:
            _STATE["stage"] = str(stage)[:120]
        if percent is not None:
            try:
                value = float(percent)
            except (TypeError, ValueError):
                value = None
            if value is not None:
                if value > 1.0:
                    value = value / 100.0
                _STATE["percent"] = max(0.0, min(1.0, value))
        _refresh_times_unlocked()
        _persist_unlocked()
    _ensure_heartbeat()
    return snapshot()


def finish(message: str = "", kind: str = "ok") -> dict:
    _HEARTBEAT_STOP.set()
    with _LOCK:
        _STATE.update(
            {
                "running": False,
                "percent": 1.0 if kind == "ok" else _STATE.get("percent"),
                "eta_s": 0,
                "kind": kind,
                "message": message or _STATE.get("message") or "",
                "updated": time.time(),
            }
        )
        _persist_unlocked()
    return snapshot()


def clear() -> None:
    finish("", kind="idle")
    with _LOCK:
        _STATE.update(
            {
                "job": None,
                "stage": "",
                "percent": None,
                "eta_s": None,
                "started": None,
                "elapsed_s": 0,
                "message": "",
                "kind": "idle",
            }
        )
        _persist_unlocked()


def snapshot() -> dict:
    with _LOCK:
        data = dict(_STATE)
        if data.get("running"):
            _refresh_times_unlocked()
            data = dict(_STATE)
        data["message"] = format_message(data)
        toast = current_toast()
        data["toast"] = toast
        return data


def is_running() -> bool:
    with _LOCK:
        if _STATE.get("running"):
            return True
    disk = _read_disk()
    return bool(disk and disk.get("running"))


def _read_disk() -> dict | None:
    path = progress_path()
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def reconnect_snapshot() -> dict:
    """Prefer live memory; fall back to disk after a window reload."""
    live = snapshot()
    if live.get("running"):
        return live
    disk = _read_disk()
    if disk and disk.get("running"):
        try:
            from occupancy import snapshot as occ_snapshot

            if occ_snapshot() is None:
                disk = dict(disk)
                disk["running"] = False
        except Exception:
            pass
        disk["message"] = format_message(disk)
        disk["toast"] = current_toast()
        return disk
    live["toast"] = current_toast()
    return live


def note_busy_click() -> None:
    global _SKIP
    with _LOCK:
        _SKIP += 1


def take_skip() -> bool:
    global _SKIP
    with _LOCK:
        if _SKIP > 0:
            _SKIP -= 1
            return True
        return False


def set_toast(text: str) -> str:
    global _TOAST, _TOAST_AT
    _TOAST = str(text or "").strip()
    _TOAST_AT = time.time()
    return _TOAST


def current_toast(ttl: float = 4.0) -> str:
    if not _TOAST:
        return ""
    if time.time() - _TOAST_AT > ttl:
        return ""
    return _TOAST


def busy_message() -> str | None:
    try:
        from occupancy import blocked_message, snapshot as occ_snapshot

        occ = occ_snapshot()
        if occ is not None:
            return blocked_message(occ)
    except Exception:
        pass
    if is_running():
        state = reconnect_snapshot()
        updated = float(state.get("updated") or 0)
        if state.get("running") and (time.time() - updated) < 8:
            stage = state.get("stage") or "un trabajo"
            return f"{stage} está en curso. Esperá a que termine o pulsá Cancelar."
        clear()
    return None


def wrap_progress(progress, job: str, stage: str | None = None):
    """Start the live bar and forward Gradio progress ticks into it."""
    start(job, stage)

    def tracked(frac=None, desc=None, **kwargs):
        label = desc or kwargs.get("desc") or stage
        update(frac, stage=label, job=job)
        if progress is None:
            return
        try:
            if desc is not None:
                progress(frac, desc=desc)
            elif frac is not None:
                progress(frac)
        except Exception:
            pass

    tracked.track_tqdm = getattr(progress, "track_tqdm", False)
    return tracked


def busy_outputs(arity: int, status_index: int, unlock=None):
    """Build a no-op Gradio return that only updates the status slot."""
    import gradio as gr

    from ui_status import KIND_RUN, status_update

    msg = busy_message() or "Hay un trabajo en curso. Esperá a que termine o pulsá Cancelar."
    set_toast(msg)
    values = [gr.update() for _ in range(arity)]
    values[status_index] = status_update(KIND_RUN, msg)
    if unlock is not None and arity:
        values[-1] = unlock
    return tuple(values)
