"""Isolated conversion worker client. Do not import torch here."""
from __future__ import annotations

import json
import os
import select
import subprocess
import tempfile
import threading
import time

from cpu_threads import apply_thread_env


def _paths():
    from app_env import data_dir, home, vc_python as env_vc_python, vc_root as env_vc_root

    data = data_dir()
    return {
        "app": home(),
        "log": os.path.join(data, "library", "train_runs", "vc_infer.log"),
        "pid": os.path.join(data, "library", "train_runs", "vc_worker.pid"),
        "py": env_vc_python(),
        "root": env_vc_root(),
    }


def vc_root():
    return _paths()["root"]


def vc_python():
    return _paths()["py"]


def infer_log_path():
    return _paths()["log"]


_worker: subprocess.Popen | None = None
_lock = threading.Lock()


def _write_infer_log(msg: str) -> None:
    log = infer_log_path()
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "a", encoding="utf-8") as handle:
        handle.write(str(msg).rstrip() + "\n")


def last_infer_tail(n: int = 12) -> str:
    log = infer_log_path()
    if not os.path.isfile(log):
        return ""
    try:
        with open(log, encoding="utf-8", errors="replace") as handle:
            lines = handle.readlines()
        return "".join(lines[-n:]).rstrip()
    except OSError:
        return ""


def ensure_vc_engine():
    py = vc_python()
    if os.path.isfile(py) and os.access(py, os.X_OK):
        return py
    script = os.path.join(_paths()["app"], "scripts", "ensure_vc_venv.sh")
    if not os.path.isfile(script):
        msg = "Falta el motor de conversión. Pulsá Completar instalación."
        _write_infer_log("python missing: " + py + " | " + msg)
        raise ValueError(msg)
    result = subprocess.run(
        ["bash", script],
        cwd=_paths()["app"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 or not os.path.isfile(py):
        err = (result.stderr or result.stdout or "").strip()[-800:]
        msg = (
            "Falta el motor de conversión. Pulsá Completar instalación. " + err
        )
        _write_infer_log(msg)
        raise ValueError(msg)
    return py


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _stop_unlocked() -> None:
    global _worker
    proc = _worker
    _worker = None
    if proc and proc.poll() is None:
        try:
            proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
            proc.stdin.flush()
            proc.wait(timeout=8)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    pid_path = _paths()["pid"]
    if os.path.isfile(pid_path):
        try:
            pid = int(open(pid_path, encoding="utf-8").read().strip())
        except (OSError, ValueError):
            pid = None
        if pid and _pid_alive(pid):
            try:
                os.kill(pid, 15)
            except OSError:
                pass
        try:
            os.remove(pid_path)
        except OSError:
            pass


def stop_vc_worker() -> None:
    with _lock:
        _stop_unlocked()


def _support_env(env: dict) -> dict:
    """Point the worker at data_dir HuBERT / RMVPE without writing the .app."""
    try:
        from rvc_engine import local_fcpe_path, local_hubert_path, local_rmvpe_path

        hubert = local_hubert_path()
        rmvpe = local_rmvpe_path()
        fcpe = local_fcpe_path()
        if hubert:
            env["AUDIO_SEPARATOR_HUBERT_DIR"] = hubert
        if rmvpe:
            env["AUDIO_SEPARATOR_RMVPE"] = rmvpe
        if fcpe:
            env["AUDIO_SEPARATOR_FCPE"] = fcpe
    except Exception:
        pass
    try:
        from app_env import rvc_work_dir

        work = rvc_work_dir()
        env.setdefault("AUDIO_SEPARATOR_RVC_LOGS", os.path.join(work, "logs"))
        env.setdefault("AUDIO_SEPARATOR_RVC_WEIGHTS", os.path.join(work, "weights"))
        env.setdefault("AUDIO_SEPARATOR_RVC_INDICES", os.path.join(work, "indices"))
    except Exception:
        pass
    return env


def _spawn_worker() -> subprocess.Popen:
    py = ensure_vc_engine()
    worker = os.path.join(vc_root(), "infer_worker.py")
    if not os.path.isfile(worker):
        msg = "Falta el motor de conversión. Pulsá Completar instalación."
        _write_infer_log("infer_worker missing: " + worker)
        raise ValueError(msg)
    log_path = infer_log_path()
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    log = open(log_path, "a", encoding="utf-8")
    env = os.environ.copy()
    apply_thread_env(env)
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    _support_env(env)
    try:
        proc = subprocess.Popen(
            [py, "-u", worker],
            cwd=vc_root(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
            bufsize=1,
            env=env,
        )
    finally:
        try:
            log.close()
        except OSError:
            pass
    with open(_paths()["pid"], "w", encoding="utf-8") as handle:
        handle.write(str(proc.pid))
    _write_infer_log(f"--- worker pid={proc.pid} ---")
    return proc


def _get_worker() -> subprocess.Popen:
    global _worker
    if _worker is not None and _worker.poll() is None:
        return _worker
    _worker = _spawn_worker()
    return _worker


def _stdout_fileno(proc: subprocess.Popen):
    stdout = proc.stdout
    if stdout is None:
        return None
    try:
        return stdout.fileno()
    except Exception:
        return None


def _readline_deadline(proc: subprocess.Popen, deadline: float) -> str:
    """Read one stdout line, honoring *deadline* even if the worker hangs."""
    remaining = deadline - time.time()
    if remaining <= 0:
        raise ValueError("Timeout esperando al motor de conversión.")
    fd = _stdout_fileno(proc)
    if fd is not None:
        ready, _, _ = select.select([fd], [], [], remaining)
        if not ready:
            raise ValueError("Timeout esperando al motor de conversión.")
        return proc.stdout.readline()

    holder: dict = {}

    def _read():
        try:
            holder["line"] = proc.stdout.readline()
        except Exception as exc:
            holder["error"] = exc

    thread = threading.Thread(target=_read, daemon=True)
    thread.start()
    thread.join(remaining)
    if thread.is_alive():
        raise ValueError("Timeout esperando al motor de conversión.")
    if "error" in holder:
        raise holder["error"]
    return holder.get("line") or ""


def _ask(proc: subprocess.Popen, payload: dict, timeout: float = 3600) -> dict:
    line = json.dumps(payload, ensure_ascii=False) + "\n"
    proc.stdin.write(line)
    proc.stdin.flush()
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            from occupancy import raise_if_cancelled

            raise_if_cancelled()
        except ImportError:
            pass
        if proc.poll() is not None:
            raise ValueError("El motor de conversión se cerró.")
        raw = _readline_deadline(proc, deadline)
        if not raw:
            raise ValueError("El motor de conversión no respondió.")
        raw = raw.strip()
        if not raw:
            continue
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            continue
    raise ValueError("Timeout esperando al motor de conversión.")


def _infer_output_path() -> str:
    """Writable path under allowed/export roots (not system temp)."""
    from app_env import data_dir

    out_dir = os.path.join(data_dir(), "rvc_output")
    os.makedirs(out_dir, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir=out_dir)
    handle.close()
    return handle.name


def run_vc_infer(
    audio_path: str,
    model_path: str,
    index_path: str | None = None,
    *,
    pitch: int = 0,
    index_rate: float = 0.66,
    f0_method: str = "rmvpe",
    protect: float = 0.33,
    filter_radius: int = 0,
    rms_mix_rate: float = 0.25,
    guide_f0_audio: str | None = None,
    melody_strength: float = 0.0,
    proposed_pitch: bool = False,
    proposed_pitch_threshold: float = 155.0,
    embedder: str = "contentvec",
) -> str:
    out_path = _infer_output_path()
    job = {
        "cmd": "infer",
        "input": os.path.abspath(audio_path),
        "output": out_path,
        "pth": os.path.abspath(model_path),
        "index": os.path.abspath(index_path) if index_path and os.path.isfile(str(index_path)) else "",
        "pitch": int(pitch),
        "index_rate": float(index_rate),
        "protect": float(protect),
        "f0_method": f0_method or "rmvpe",
        "filter_radius": int(filter_radius),
        "rms_mix_rate": float(rms_mix_rate),
        "split_audio": not (guide_f0_audio and float(melody_strength or 0) > 0),
        "embedder": embedder or "contentvec",
        "guide_f0_audio": os.path.abspath(guide_f0_audio) if guide_f0_audio else "",
        "melody_strength": float(melody_strength or 0.0),
        "proposed_pitch": bool(proposed_pitch),
        "proposed_pitch_threshold": float(proposed_pitch_threshold or 155.0),
    }
    last_error = None
    for attempt in range(2):
        with _lock:
            try:
                proc = _get_worker()
                reply = _ask(proc, job)
            except Exception as exc:
                last_error = exc
                _stop_unlocked()
                continue
        if reply.get("ok") and reply.get("path") and os.path.isfile(reply["path"]):
            # Drop torch/HuBERT RAM as soon as Convert finishes. Next Convert
            # cold-starts the worker; idle app must not keep a second process.
            with _lock:
                _stop_unlocked()
            return os.path.abspath(reply["path"])
        last_error = ValueError(reply.get("error") or "sin audio")
        with _lock:
            _stop_unlocked()
    tail = last_infer_tail(20)
    raise ValueError(
        "La conversión no produjo audio. Log: "
        + infer_log_path()
        + (f" ({last_error})" if last_error else "")
        + (("\n" + tail) if tail else "")
    )
