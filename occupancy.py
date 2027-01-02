"""Single Intel-CPU occupancy lock. File + ps. Do not import torch."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

HOLD_UVR = "uvr"
HOLD_TRAIN = "train"
HOLD_CONVERT = "convert"
HOLD_CHORDS = "chords"
HOLD_LYRIC = "lyric"
HOLD_SONG = "song"
HOLD_YOUTUBE = "youtube"
HOLD_OMNI = "omni"

MSG_TRAIN = "Hay un entrenamiento en curso. Convertir está bloqueado."
MSG_CONVERT = "Hay una conversión en curso. Esperá a que termine."
MSG_UVR = "Se está separando audio. Esperá a que termine."
MSG_CHORDS = "Se están estimando acordes. Esperá a que termine."
MSG_LYRIC = "Se está cambiando la letra. Esperá a que termine."
MSG_SONG = "Se está generando una canción. Esperá a que termine."
MSG_YOUTUBE = "Se está descargando de YouTube. Esperá a que termine."
MSG_OMNI = "VoiceStudio está generando audio. Esperá a que termine."

_MESSAGES = {
    HOLD_TRAIN: MSG_TRAIN,
    HOLD_CONVERT: MSG_CONVERT,
    HOLD_UVR: MSG_UVR,
    HOLD_CHORDS: MSG_CHORDS,
    HOLD_LYRIC: MSG_LYRIC,
    HOLD_SONG: MSG_SONG,
    HOLD_YOUTUBE: MSG_YOUTUBE,
    HOLD_OMNI: MSG_OMNI,
}

MSG_CANCELLED = "Cancelado."
_CANCEL = threading.Event()


def request_cancel() -> None:
    _CANCEL.set()


def clear_cancel() -> None:
    _CANCEL.clear()


def is_cancelled() -> bool:
    return _CANCEL.is_set()


def raise_if_cancelled() -> None:
    if _CANCEL.is_set():
        raise ValueError(MSG_CANCELLED)


@dataclass(frozen=True)
class Occupancy:
    holder: str
    pid: int | None = None
    exp: str | None = None
    pgid: int | None = None


def lock_path() -> Path:
    from app_env import data_dir

    path = Path(data_dir()) / "library" / "train_runs" / "occupancy.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def blocked_message(occ: Occupancy | None) -> str:
    if occ is None:
        return MSG_TRAIN
    return _MESSAGES.get(occ.holder, MSG_TRAIN)


def is_busy_error(exc: BaseException) -> bool:
    if not isinstance(exc, ValueError):
        return False
    text = str(exc).strip()
    return text in _MESSAGES.values() or text == MSG_CANCELLED


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _ps_commands() -> str:
    try:
        return subprocess.check_output(["ps", "ax", "-o", "command="], text=True)
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return ""


def _train_from_ps(text: str) -> Occupancy | None:
    for line in text.splitlines():
        if "train.train" not in line:
            continue
        exp = None
        parts = line.split()
        for i, part in enumerate(parts):
            if part == "-e" and i + 1 < len(parts):
                exp = parts[i + 1]
                break
        return Occupancy(HOLD_TRAIN, exp=exp)
    return None


def _parse_lock(data: dict) -> Occupancy | None:
    holder = data.get("holder")
    if holder not in _MESSAGES:
        return None
    pid = data.get("pid")
    try:
        pid = int(pid) if pid is not None else None
    except (TypeError, ValueError):
        pid = None
    pgid = data.get("pgid")
    try:
        pgid = int(pgid) if pgid is not None else None
    except (TypeError, ValueError):
        pgid = None
    exp = data.get("exp")
    return Occupancy(holder, pid=pid, exp=str(exp) if exp else None, pgid=pgid)


def _read_lock() -> Occupancy | None:
    path = lock_path()
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    locked = _parse_lock(data)
    if locked is None:
        return None
    if locked.pid is not None and not _pid_alive(locked.pid):
        _clear_lock()
        return None
    return locked


def _clear_lock() -> None:
    path = lock_path()
    try:
        path.unlink()
    except OSError:
        pass


def snapshot() -> Occupancy | None:
    """Who holds Intel right now. Train ps wins; else the lock file.

    An idle infer_worker.py is not a Convert job — that process may exist only
    while a conversion runs (and is torn down afterward). Rely on acquire/release.
    """
    text = _ps_commands()
    train = _train_from_ps(text)
    if train is not None:
        return train
    locked = _read_lock()
    if locked is not None:
        return locked
    _clear_lock()
    return None


def _payload(holder: str, exp: str | None, pid: int | None = None, pgid: int | None = None):
    pid = os.getpid() if pid is None else pid
    if pgid is None:
        try:
            pgid = os.getpgid(pid)
        except OSError:
            pgid = pid
    return {
        "holder": holder,
        "exp": exp,
        "pid": pid,
        "pgid": pgid,
        "started": time.time(),
    }


def _write_lock(payload: dict) -> None:
    lock_path().write_text(json.dumps(payload), encoding="utf-8")


def _exclusive_create(payload: dict) -> bool:
    path = lock_path()
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    try:
        fd = os.open(str(path), flags, 0o644)
    except FileExistsError:
        return False
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload))
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        _clear_lock()
        raise
    return True


def acquire(holder: str, exp: str | None = None) -> Occupancy:
    if holder not in _MESSAGES:
        raise ValueError("Ocupación inválida.")
    current = snapshot()
    if current is not None:
        same = (
            current.holder == holder
            and current.pid is not None
            and current.pid == os.getpid()
        )
        if not same:
            raise ValueError(blocked_message(current))
        payload = _payload(holder, exp or current.exp)
        _write_lock(payload)
        return Occupancy(holder, pid=os.getpid(), exp=payload.get("exp"), pgid=payload.get("pgid"))
    payload = _payload(holder, exp)
    if _exclusive_create(payload):
        return Occupancy(holder, pid=os.getpid(), exp=exp, pgid=payload.get("pgid"))
    current = snapshot()
    if current is not None:
        same = (
            current.holder == holder
            and current.pid is not None
            and current.pid == os.getpid()
        )
        if same:
            return current
        raise ValueError(blocked_message(current))
    if _exclusive_create(payload):
        return Occupancy(holder, pid=os.getpid(), exp=exp, pgid=payload.get("pgid"))
    current = snapshot()
    raise ValueError(blocked_message(current))


def adopt(holder: str, exp: str | None = None, pid: int | None = None, pgid: int | None = None) -> Occupancy:
    """Take over a lock already held for this holder (parent → supervisor)."""
    locked = _read_lock()
    payload = _payload(holder, exp or (locked.exp if locked else None), pid=pid, pgid=pgid)
    if locked is None:
        if not _exclusive_create(payload):
            locked = _read_lock()
            if locked is None or locked.holder != holder:
                raise ValueError(blocked_message(locked))
        else:
            return Occupancy(
                holder,
                pid=payload["pid"],
                exp=payload.get("exp"),
                pgid=payload.get("pgid"),
            )
    if locked is not None and locked.holder != holder:
        raise ValueError(blocked_message(locked))
    _write_lock(payload)
    return Occupancy(
        holder,
        pid=payload["pid"],
        exp=payload.get("exp"),
        pgid=payload.get("pgid"),
    )


def release(holder: str) -> None:
    locked = _read_lock()
    if locked is None:
        _clear_lock()
        return
    if locked.holder != holder:
        return
    if locked.pid is not None and locked.pid != os.getpid() and _pid_alive(locked.pid):
        return
    _clear_lock()


def _kill_group(pid: int | None, pgid: int | None, sig: int) -> None:
    if pgid:
        try:
            os.killpg(pgid, sig)
            return
        except OSError:
            pass
    if pid:
        try:
            os.kill(pid, sig)
        except OSError:
            pass


def cancel_current(timeout: float = 2.0) -> bool:
    """Stop the holder. Never SIGTERM this process: UVR/RVC jobs run in-process."""
    request_cancel()
    locked = _read_lock()
    if locked is None:
        snap = snapshot()
        if snap is None:
            try:
                from vc_runner import stop_vc_worker

                stop_vc_worker()
            except Exception:
                pass
            try:
                from omnivoice_runner import stop_omni_worker

                stop_omni_worker()
            except Exception:
                pass
            return False
        locked = snap
    pid = locked.pid
    pgid = locked.pgid or pid
    if pid is None and pgid is None:
        _clear_lock()
        return True
    if pid == os.getpid():
        try:
            from vc_runner import stop_vc_worker

            stop_vc_worker()
        except Exception:
            pass
        try:
            from ace_runner import stop_song_worker

            stop_song_worker()
        except Exception:
            pass
        try:
            from omnivoice_runner import stop_omni_worker

            stop_omni_worker()
        except Exception:
            pass
        return True
    _kill_group(pid, pgid, signal.SIGTERM)
    deadline = time.time() + max(0.2, float(timeout))
    while time.time() < deadline:
        alive = False
        if pid and _pid_alive(pid):
            alive = True
        if pgid:
            try:
                os.killpg(pgid, 0)
                alive = True
            except OSError:
                pass
        if not alive:
            break
        time.sleep(0.1)
    else:
        _kill_group(pid, pgid, signal.SIGKILL)
    _clear_lock()
    return True
