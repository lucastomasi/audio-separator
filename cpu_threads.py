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
    cpu = _available_cpus()
    if sys.platform == "darwin":
        return str(max(2, min(4, cpu)))
    # Online containers advertise a CPU cap; honor it instead of the host count.
    if (os.environ.get("AUDIO_SEPARATOR_MODE") or "").strip().lower() == "web":
        return str(max(1, cpu))
    return str(max(2, min(4, cpu)))


def _available_cpus() -> int:
    cpu = os.cpu_count() or 2
    quota = _cgroup_cpus()
    if quota:
        return max(1, min(cpu, quota))
    return cpu


def _cgroup_cpus() -> int | None:
    try:
        raw = open("/sys/fs/cgroup/cpu.max", encoding="utf-8").read().strip().split()
        if raw and raw[0] != "max":
            quota = int(raw[0])
            period = int(raw[1]) if len(raw) > 1 else 100000
            if quota > 0 and period > 0:
                return max(1, quota // period)
    except (OSError, ValueError, IndexError):
        pass
    try:
        quota = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", encoding="utf-8").read())
        period = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us", encoding="utf-8").read())
        if quota > 0 and period > 0:
            return max(1, quota // period)
    except (OSError, ValueError):
        pass
    return None


def apply_thread_env(env: dict | None = None) -> dict:
    """Fill OMP/MKL in *env* (or os.environ) without forcing 1."""
    target = os.environ if env is None else env
    threads = default_cpu_threads()
    if not (target.get("OMP_NUM_THREADS") or "").strip():
        target["OMP_NUM_THREADS"] = threads
    if not (target.get("MKL_NUM_THREADS") or "").strip():
        target["MKL_NUM_THREADS"] = threads
    return target
