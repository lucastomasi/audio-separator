"""Song generation client (ACE-Step 1.5 in .venv-ace). Do not import torch here.

Generar canción never downloads. Missing engine or weights fail with a pointer
to "Instalar generador" (Ajustes > Instalación), the only step that uses the
network for this feature.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time

MSG_MISSING = "Falta el generador de canciones. Pulsá Instalar generador en Ajustes > Instalación."

# Folder -> files that must exist (any one of the weight names is enough).
_WEIGHT_NAMES = (
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "diffusion_pytorch_model.safetensors",
    "diffusion_pytorch_model.bin",
)
_COMPONENTS = {
    "acestep-v15-turbo": ("config.json", "silence_latent.pt"),
    "vae": ("config.json",),
    "Qwen3-Embedding-0.6B": ("config.json",),
}

_lock = threading.Lock()
_song_proc: subprocess.Popen | None = None


def stop_song_worker() -> None:
    proc = _song_proc
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.kill()
    except OSError:
        pass


def _paths():
    from app_env import ace_checkpoints_dir, ace_python, ace_root, data_dir, home

    data = data_dir()
    return {
        "app": home(),
        "py": ace_python(),
        "root": ace_root(),
        "checkpoints": ace_checkpoints_dir(),
        "out": os.path.join(data, "song_output"),
        "log": os.path.join(data, "library", "train_runs", "song_gen.log"),
    }


def log_path() -> str:
    return _paths()["log"]


def _write_log(msg: str) -> None:
    path = log_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(str(msg).rstrip() + "\n")


def last_log_tail(n: int = 12) -> str:
    path = log_path()
    if not os.path.isfile(path):
        return ""
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return "".join(handle.readlines()[-n:]).rstrip()
    except OSError:
        return ""


def missing_models(checkpoints: str | None = None) -> list[str]:
    root = checkpoints or _paths()["checkpoints"]
    missing = []
    for folder, required in _COMPONENTS.items():
        path = os.path.join(root, folder)
        if not any(os.path.isfile(os.path.join(path, name)) for name in _WEIGHT_NAMES):
            missing.append(folder)
            continue
        if any(not os.path.isfile(os.path.join(path, name)) for name in required):
            missing.append(folder)
    return missing


def engine_ready() -> bool:
    py = _paths()["py"]
    return os.path.isfile(py) and os.access(py, os.X_OK)


def generator_ready() -> bool:
    return engine_ready() and not missing_models()


def _run_logged(cmd, log, cwd):
    """Run cmd, stream its lines to log(), raise ValueError on failure."""
    _write_log("$ " + " ".join(cmd))
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    tail = []
    for line in proc.stdout:
        line = line.rstrip()
        if not line:
            continue
        _write_log(line)
        tail = (tail + [line])[-6:]
        if log:
            log(line)
    if proc.wait() != 0:
        raise ValueError("Falló la instalación del generador. " + " | ".join(tail[-2:]))


def install_generator(log=None) -> None:
    """Create .venv-ace and download the weights. Uses the network."""
    paths = _paths()
    script = os.path.join(paths["app"], "scripts", "ensure_ace_venv.sh")
    if not os.path.isfile(script):
        raise ValueError("Falta scripts/ensure_ace_venv.sh.")
    if log:
        log("Preparando motor (ACE-Step 1.5)…")
    _run_logged(["bash", script], log, paths["app"])
    if not engine_ready():
        raise ValueError("Falló la instalación del generador.")
    if missing_models(paths["checkpoints"]):
        os.makedirs(paths["checkpoints"], exist_ok=True)
        if log:
            log("Bajando modelos (varios GB)…")
        fetch = os.path.join(paths["root"], "fetch_models.py")
        _run_logged([paths["py"], "-u", fetch, paths["checkpoints"]], log, paths["root"])
    left = missing_models(paths["checkpoints"])
    if left:
        raise ValueError("Faltan modelos del generador: " + ", ".join(left))


def _worker_env() -> dict:
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    env.pop("PYTHONPATH", None)
    return env


def generate_song(
    caption: str,
    lyrics: str = "",
    *,
    instrumental: bool = False,
    duration: float = 30.0,
    bpm: int | None = None,
    seed: int = -1,
    vocal_language: str = "unknown",
    progress=None,
    timeout: float = 4 * 3600,
) -> str:
    """Generate one song on CPU. Returns the path of the WAV in song_output."""
    caption = str(caption or "").strip()
    if not caption:
        raise ValueError("Escribí una descripción de la canción.")
    paths = _paths()
    if not engine_ready() or missing_models(paths["checkpoints"]):
        raise ValueError(MSG_MISSING)
    worker = os.path.join(paths["root"], "gen_worker.py")
    if not os.path.isfile(worker):
        raise ValueError(MSG_MISSING)
    os.makedirs(paths["out"], exist_ok=True)
    job = {
        "caption": caption[:500],
        "lyrics": str(lyrics or "")[:4000],
        "instrumental": bool(instrumental),
        "duration": float(duration),
        "bpm": int(bpm) if bpm else None,
        "seed": int(seed) if seed is not None else -1,
        "vocal_language": vocal_language or "unknown",
        "checkpoints": paths["checkpoints"],
        "out_dir": paths["out"],
    }
    global _song_proc
    with _lock:
        os.makedirs(os.path.dirname(paths["log"]), exist_ok=True)
        log = open(paths["log"], "a", encoding="utf-8")
        try:
            proc = subprocess.Popen(
                [paths["py"], "-u", worker],
                cwd=paths["root"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                text=True,
                bufsize=1,
                env=_worker_env(),
            )
            _song_proc = proc
            log.write(f"\n--- song worker pid={proc.pid} ---\n")
            log.flush()
            reply = _talk(proc, job, progress, timeout)
        finally:
            _song_proc = None
            log.close()
    if reply.get("ok") and reply.get("path") and os.path.isfile(reply["path"]):
        return os.path.abspath(reply["path"])
    tail = last_log_tail(15)
    raise ValueError(
        (reply.get("error") or "El generador no produjo audio.")
        + " Log: "
        + log_path()
        + (("\n" + tail) if tail else "")
    )


def _talk(proc: subprocess.Popen, job: dict, progress, timeout: float) -> dict:
    try:
        proc.stdin.write(json.dumps(job, ensure_ascii=False) + "\n")
        proc.stdin.flush()
        proc.stdin.close()
        deadline = time.time() + timeout
        reply = {}
        for raw in proc.stdout:
            try:
                from occupancy import raise_if_cancelled

                raise_if_cancelled()
            except ImportError:
                pass
            if time.time() > deadline:
                raise ValueError("El generador tardó demasiado.")
            raw = raw.strip()
            if not raw:
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if "progress" in msg:
                if progress:
                    try:
                        progress(float(msg["progress"]), desc=msg.get("desc") or "Generando…")
                    except Exception:
                        pass
                continue
            reply = msg
        proc.wait(timeout=30)
        if not reply:
            raise ValueError("El generador se cerró sin responder.")
        return reply
    finally:
        # One process per song: the 2B model in float32 holds ~10 GB of RAM.
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
        for stream in (proc.stdin, proc.stdout):
            try:
                if stream and not stream.closed:
                    stream.close()
            except OSError:
                pass
