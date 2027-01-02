"""CPU thread defaults for Intel Mac. Honors OMP/MKL env if already set."""
from __future__ import annotations

import os
import sys


def default_cpu_threads() -> str:
    """Reasonable OpenMP/MKL thread count. Env wins; else 2–4."""
    for key in ("AUDIO_SEPARATOR_CPU_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        raw = (os.environ.get(key) or "").strip()
        if raw.isdigit() and int(raw) > 0:
            return str(int(raw))
    cpu = os.cpu_count() or 2
    if sys.platform == "darwin":
        return str(max(2, min(4, cpu)))
    return str(max(2, min(4, cpu)))


def apply_thread_env(env: dict | None = None) -> dict:
    """Fill OMP/MKL in *env* (or os.environ) without forcing 1."""
    target = os.environ if env is None else env
    threads = default_cpu_threads()
    if not (target.get("OMP_NUM_THREADS") or "").strip():
        target["OMP_NUM_THREADS"] = threads
    if not (target.get("MKL_NUM_THREADS") or "").strip():
        target["MKL_NUM_THREADS"] = threads
    return target


def ort_thread_count() -> int:
    """ONNX Runtime intra-op threads for CPU MDX. Matches cpu_threads."""
    try:
        return max(1, int(default_cpu_threads()))
    except (TypeError, ValueError):
        return 2
