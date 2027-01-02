"""VoiceStudio / OmniVoice client (.venv-omni). Do not import torch here.

Clonar / Cambiar letra never download. Missing engine or weights fail with a
pointer to "Instalar motor VoiceStudio".
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time

MSG_MISSING = (
    "Falta el motor VoiceStudio. Pulsá Instalar motor VoiceStudio "
    "en Ajustes > Instalación."
)

_WEIGHT_NAMES = (
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
)

_lock = threading.Lock()
_omni_proc: subprocess.Popen | None = None


def stop_omni_worker() -> None:
    proc = _omni_proc
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.kill()
    except OSError:
        pass


def _paths():
    from app_env import data_dir, home, omni_models_dir, omni_python, omni_root

    data = data_dir()
    return {
        "app": home(),
        "py": omni_python(),
        "root": omni_root(),
        "models": omni_models_dir(),
        "log": os.path.join(data, "library", "train_runs", "omnivoice.log"),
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


def missing_models(models: str | None = None) -> list[str]:
    root = models or _paths()["models"]
    missing = []
    if not os.path.isfile(os.path.join(root, "config.json")):
        missing.append("config.json")
    if not any(os.path.isfile(os.path.join(root, name)) for name in _WEIGHT_NAMES):
        missing.append("pesos")
    tokenizer = os.path.join(root, "audio_tokenizer")
    if not os.path.isfile(os.path.join(tokenizer, "config.json")):
        missing.append("audio_tokenizer")
    return missing


def engine_ready() -> bool:
    py = _paths()["py"]
    return os.path.isfile(py) and os.access(py, os.X_OK)


def voicestudio_ready() -> bool:
    return engine_ready() and not missing_models()


def _run_logged(cmd, log, cwd):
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
        raise ValueError(
            "Falló la instalación de VoiceStudio. " + " | ".join(tail[-2:])
        )


def install_engine(log=None) -> None:
    """Create .venv-omni and download the weights. Uses the network."""
    paths = _paths()
    script = os.path.join(paths["app"], "scripts", "ensure_omni_venv.sh")
    if not os.path.isfile(script):
        raise ValueError("Falta scripts/ensure_omni_venv.sh.")
    if log:
        log("Preparando motor VoiceStudio (OmniVoice)…")
    _run_logged(["bash", script], log, paths["app"])
    if not engine_ready():
        raise ValueError("Falló la instalación de VoiceStudio.")
    if missing_models(paths["models"]):
        os.makedirs(paths["models"], exist_ok=True)
        if log:
            log("Bajando modelos OmniVoice (unos 2–3 GB)…")
        fetch = os.path.join(paths["root"], "fetch_models.py")
        _run_logged([paths["py"], "-u", fetch, paths["models"]], log, paths["root"])
    left = missing_models(paths["models"])
    if left:
        raise ValueError("Faltan modelos de VoiceStudio: " + ", ".join(left))


def _worker_env() -> dict:
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    env["USE_HUB_KERNELS"] = "0"
    root = _paths()["root"]
    env["PYTHONPATH"] = root
    return env


def synthesize(
    text: str,
    dest: str,
    *,
    ref_audio: str | None = None,
    ref_text: str | None = None,
    instruct: str | None = None,
    language: str = "es",
    progress=None,
    timeout: float = 1800,
) -> str:
    """Speak, clone, or design a voice on CPU. Returns dest WAV path."""
    text = str(text or "").strip()
    if not text:
        raise ValueError("Escribí un texto.")
    paths = _paths()
    if not engine_ready() or missing_models(paths["models"]):
        raise ValueError(MSG_MISSING)
    worker = os.path.join(paths["root"], "infer_worker.py")
    if not os.path.isfile(worker):
        raise ValueError(MSG_MISSING)
    dest = os.path.abspath(dest)
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    job = {
        "text": text[:4000],
        "dest": dest,
        "model_dir": paths["models"],
        "language": language or "es",
        "ref_audio": ref_audio or "",
        "ref_text": ref_text or "",
        "instruct": instruct or "",
    }
    global _omni_proc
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
            _omni_proc = proc
            log.write(f"\n--- omnivoice worker pid={proc.pid} ---\n")
            log.flush()
            reply = _talk(proc, job, progress, timeout)
        finally:
            _omni_proc = None
            log.close()
    if reply.get("ok") and reply.get("path") and os.path.isfile(reply["path"]):
        return os.path.abspath(reply["path"])
    tail = last_log_tail(15)
    raise ValueError(
        (reply.get("error") or "VoiceStudio no produjo audio.")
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
            if time.time() > deadline:
                raise ValueError("VoiceStudio tardó demasiado.")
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
            raise ValueError("VoiceStudio se cerró sin responder.")
        return reply
    finally:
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
