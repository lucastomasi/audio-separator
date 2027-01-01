"""Delete per-user audio older than the TTL. Never logs file contents."""
from __future__ import annotations

import os
import threading
import time

from web_mode import file_ttl_seconds

_STARTED = False
_LOCK = threading.Lock()
_SKIP_NAMES = frozenset({"limits", "sessions"})
_AUDIO_EXT = (
    ".wav",
    ".mp3",
    ".flac",
    ".m4a",
    ".ogg",
    ".aac",
    ".mp4",
    ".mkv",
    ".webm",
    ".mov",
    ".pth",
    ".index",
    ".zip",
)


def _users_root() -> str:
    from app_env import server_data_dir

    path = os.path.join(server_data_dir(), "users")
    os.makedirs(path, exist_ok=True)
    return path


def _too_old(path: str, cutoff: float) -> bool:
    try:
        return os.path.getmtime(path) < cutoff
    except OSError:
        return False


def sweep_once(*, now: float | None = None, ttl: int | None = None) -> dict:
    stamp = now if now is not None else time.time()
    age = int(ttl if ttl is not None else file_ttl_seconds())
    cutoff = stamp - age
    removed = 0
    scanned = 0
    root = _users_root()
    for dirpath, dirnames, filenames in os.walk(root, topdown=False):
        dirnames[:] = [name for name in dirnames if name not in _SKIP_NAMES]
        for name in filenames:
            path = os.path.join(dirpath, name)
            scanned += 1
            if not _too_old(path, cutoff):
                continue
            try:
                os.remove(path)
                removed += 1
            except OSError:
                pass
        if dirpath != root:
            try:
                if not os.listdir(dirpath):
                    os.rmdir(dirpath)
            except OSError:
                pass
    return {"removed": removed, "scanned": scanned, "ttl": age}


def start_sweeper(interval: float = 600.0) -> None:
    global _STARTED
    with _LOCK:
        if _STARTED:
            return
        _STARTED = True

    def _loop():
        while True:
            try:
                sweep_once()
            except Exception:
                pass
            time.sleep(max(30.0, float(interval)))

    thread = threading.Thread(target=_loop, name="audiosep-sweeper", daemon=True)
    thread.start()
