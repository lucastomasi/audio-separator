"""Single-worker job queue, per-user daily limits, timeouts, ETA."""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field

from web_mode import daily_job_limit, enabled, job_timeout_seconds

_LOCK = threading.RLock()
_COND = threading.Condition(_LOCK)
_QUEUE: list["QueuedJob"] = []
_CURRENT: "QueuedJob | None" = None
_HISTORY: list[float] = []
_DEFAULT_ETA = {
    "separate": 180.0,
    "convert": 120.0,
    "youtube": 40.0,
    "remix": 20.0,
    "chords": 25.0,
    "lyric": 240.0,
    "clip": 8.0,
    "batch": 300.0,
}


class QueueError(ValueError):
    pass


@dataclass
class QueuedJob:
    job_id: str
    user_id: str
    kind: str
    created: float
    started: float | None = None
    finished: float | None = None
    cancelled: bool = False
    error: str | None = None
    event: threading.Event = field(default_factory=threading.Event)


def _limits_path(user_id: str) -> str:
    from app_env import server_data_dir

    folder = os.path.join(server_data_dir(), "limits")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f"{user_id}.json")


def _today() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime())


def jobs_used_today(user_id: str) -> int:
    path = _limits_path(user_id)
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return 0
    if not isinstance(data, dict) or data.get("day") != _today():
        return 0
    try:
        return int(data.get("count") or 0)
    except (TypeError, ValueError):
        return 0


def _bump_usage(user_id: str) -> int:
    used = jobs_used_today(user_id) + 1
    path = _limits_path(user_id)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump({"day": _today(), "count": used}, handle)
    os.replace(tmp, path)
    return used


def remaining_today(user_id: str) -> int:
    return max(0, daily_job_limit() - jobs_used_today(user_id))


def _eta_seconds(kind: str) -> float:
    with _LOCK:
        if _HISTORY:
            avg = sum(_HISTORY[-8:]) / min(8, len(_HISTORY))
            return max(8.0, avg)
    return float(_DEFAULT_ETA.get(kind, 90.0))


def snapshot_for(user_id: str | None = None) -> dict:
    with _LOCK:
        waiting = list(_QUEUE)
        current = _CURRENT
    position = 0
    eta = 0.0
    mine = None
    if current is not None:
        elapsed = time.time() - (current.started or current.created)
        remain = max(5.0, _eta_seconds(current.kind) - elapsed)
        eta += remain
        if user_id and current.user_id == user_id:
            mine = current
            position = 0
    for index, job in enumerate(waiting, start=1):
        eta += _eta_seconds(job.kind)
        if user_id and job.user_id == user_id and mine is None:
            mine = job
            position = index if current is not None else index
    if current is None and waiting and user_id and waiting[0].user_id == user_id:
        position = 1
        mine = waiting[0]
    ahead = 0
    if mine is not None:
        if current is not None and current.job_id != mine.job_id:
            ahead += 1
        for job in waiting:
            if job.job_id == mine.job_id:
                break
            ahead += 1
        position = ahead
    return {
        "busy": current is not None,
        "waiting": len(waiting),
        "position": position,
        "eta_seconds": int(eta) if (current or waiting) else 0,
        "kind": (current.kind if current else None),
        "mine": None
        if mine is None
        else {
            "job_id": mine.job_id,
            "kind": mine.kind,
            "position": position,
            "running": current is not None and current.job_id == mine.job_id,
        },
    }


def status_markdown(user_id: str | None = None) -> str:
    snap = snapshot_for(user_id)
    left = remaining_today(user_id) if user_id else daily_job_limit()
    if not snap["busy"] and snap["waiting"] == 0:
        return f"Cola libre. Te quedan **{left}** trabajos hoy."
    eta = snap["eta_seconds"]
    mins = max(1, int((eta + 59) // 60))
    mine = snap.get("mine")
    if mine and mine.get("running"):
        return (
            f"Tu trabajo está corriendo ({mine['kind']}). "
            f"ETA ≈ {mins} min. Te quedan **{left}** trabajos hoy."
        )
    if mine:
        pos = int(mine.get("position") or 0) + 1
        return (
            f"Estás en la cola: puesto **{pos}**. "
            f"ETA ≈ {mins} min. Te quedan **{left}** trabajos hoy."
        )
    return (
        f"Hay un trabajo en curso. Espera ≈ {mins} min. "
        f"Te quedan **{left}** trabajos hoy."
    )


def enqueue(user_id: str, kind: str) -> QueuedJob:
    if not user_id:
        raise QueueError("Tenés que entrar de nuevo.")
    if remaining_today(user_id) <= 0:
        raise QueueError(
            f"Llegaste al tope de {daily_job_limit()} trabajos por día. Probá mañana."
        )
    job = QueuedJob(
        job_id=uuid.uuid4().hex[:12],
        user_id=user_id,
        kind=kind,
        created=time.time(),
    )
    with _COND:
        _QUEUE.append(job)
        _COND.notify_all()
    return job


def _take_if_head(job: QueuedJob) -> bool:
    global _CURRENT
    with _COND:
        if _CURRENT is not None:
            return False
        if not _QUEUE or _QUEUE[0] is not job:
            return False
        _QUEUE.pop(0)
        job.started = time.time()
        _CURRENT = job
        _bump_usage(job.user_id)
        return True


def finish(job: QueuedJob, error: str | None = None) -> None:
    global _CURRENT
    with _COND:
        job.finished = time.time()
        job.error = error
        if job.started:
            _HISTORY.append(max(1.0, job.finished - job.started))
            del _HISTORY[:-16]
        if _CURRENT is job:
            _CURRENT = None
        job.event.set()
        _COND.notify_all()


def wait_for_turn(job: QueuedJob, timeout: float | None = None) -> None:
    deadline = time.time() + (timeout if timeout is not None else job_timeout_seconds() * 3)
    while time.time() < deadline:
        if job.cancelled:
            raise QueueError("Cancelado.")
        if _take_if_head(job):
            return
        with _LOCK:
            if _CURRENT is job:
                return
        time.sleep(0.05)
    cancel_job(job.job_id, job.user_id)
    raise QueueError("La cola tardó demasiado. Probá de nuevo.")


def cancel_job(job_id: str, user_id: str) -> bool:
    with _COND:
        for job in list(_QUEUE):
            if job.job_id == job_id and job.user_id == user_id:
                job.cancelled = True
                _QUEUE.remove(job)
                job.event.set()
                _COND.notify_all()
                return True
        if _CURRENT and _CURRENT.job_id == job_id and _CURRENT.user_id == user_id:
            _CURRENT.cancelled = True
            try:
                import occupancy

                occupancy.request_cancel()
            except Exception:
                pass
            return True
    return False


def cancel_user(user_id: str) -> bool:
    with _LOCK:
        current = _CURRENT
        waiting = [job for job in _QUEUE if job.user_id == user_id]
    cancelled = False
    for job in waiting:
        cancelled = cancel_job(job.job_id, user_id) or cancelled
    if current and current.user_id == user_id:
        cancelled = cancel_job(current.job_id, user_id) or cancelled
    return cancelled


from contextlib import contextmanager


@contextmanager
def exclusive(user_id: str, kind: str):
    """Hold the global worker slot for a generator-style Gradio job."""
    if not enabled():
        yield None
        return
    job = enqueue(user_id, kind)
    timed_out = {"flag": False}

    def _watch():
        if job.event.wait(job_timeout_seconds()):
            return
        timed_out["flag"] = True
        try:
            import occupancy

            occupancy.request_cancel()
        except Exception:
            pass

    try:
        wait_for_turn(job)
        watcher = threading.Thread(target=_watch, name="audiosep-timeout", daemon=True)
        watcher.start()
        yield job
        if timed_out["flag"]:
            finish(job, "timeout")
            raise QueueError("El trabajo tardó demasiado y se cortó.")
        if job.cancelled:
            finish(job, "cancelled")
            raise QueueError("Cancelado.")
        finish(job)
    except Exception:
        if not job.event.is_set():
            finish(job, "error")
        raise


def run_exclusive(user_id: str, kind: str, fn, *args, **kwargs):
    """Wait in the global queue, then run *fn* with a timeout."""
    if not enabled():
        return fn(*args, **kwargs)
    job = enqueue(user_id, kind)
    try:
        wait_for_turn(job)
        timeout = job_timeout_seconds()
        result: dict = {}
        error: dict = {}

        def _target():
            try:
                result["value"] = fn(*args, **kwargs)
            except Exception as exc:
                error["exc"] = exc

        worker = threading.Thread(target=_target, name=f"audiosep-{kind}", daemon=True)
        worker.start()
        worker.join(timeout)
        if worker.is_alive():
            try:
                import occupancy

                occupancy.request_cancel()
                occupancy.cancel_current()
            except Exception:
                pass
            finish(job, "timeout")
            raise QueueError("El trabajo tardó demasiado y se cortó.")
        if job.cancelled:
            finish(job, "cancelled")
            raise QueueError("Cancelado.")
        if "exc" in error:
            finish(job, str(error["exc"]))
            raise error["exc"]
        finish(job)
        return result.get("value")
    except Exception:
        if not job.event.is_set():
            finish(job, "error")
        raise


def reset_for_tests() -> None:
    global _CURRENT
    with _COND:
        _QUEUE.clear()
        _CURRENT = None
        _HISTORY.clear()
        _COND.notify_all()
