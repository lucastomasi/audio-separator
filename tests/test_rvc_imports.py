"""Import every top-level module used under third_party/vc/rvc.

Runs in the same interpreter the trainer uses when that venv exists.
The default unittest venv skips if the RVC stack is not installed; CI
runs this file again inside a requirements-vc venv so a missing wheel
fails the build.
"""
from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path

import rvc_deps


ROOT = Path(__file__).resolve().parents[1]
VC_ROOT = ROOT / "third_party" / "vc"


def _trainer_python() -> str:
    override = os.environ.get("AUDIO_SEPARATOR_VC_PYTHON") or os.environ.get(
        "AUDIO_SEPARATOR_RVC_IMPORT_PYTHON"
    )
    if override and os.path.isfile(override):
        return override
    try:
        from app_env import vc_python

        path = vc_python()
        if os.path.isfile(path):
            return path
    except Exception:
        pass
    return sys.executable


def _stack_available(python: str) -> bool:
    try:
        proc = subprocess.run(
            [python, "-c", "import torch, librosa, numpy, transformers, faiss"],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0


class RvcImportTests(unittest.TestCase):
    def test_scan_is_not_empty(self):
        mods = rvc_deps.scan_rvc_modules()
        self.assertGreaterEqual(len(mods), 10)
        self.assertIn("noisereduce", mods)

    def test_trainer_venv_imports_every_rvc_module(self):
        python = _trainer_python()
        force = os.environ.get("AUDIO_SEPARATOR_RVC_IMPORT_CHECK") == "1"
        if not force and not _stack_available(python):
            self.skipTest("el venv del entrenador no tiene el stack RVC")
        missing = rvc_deps.missing_modules(python)
        self.assertEqual(
            missing,
            [],
            "faltan imports en el venv del entrenador: " + ", ".join(missing),
        )

    def test_import_probe_uses_vc_tree(self):
        self.assertTrue((VC_ROOT / "rvc" / "train" / "train.py").is_file())
        self.assertTrue((VC_ROOT / "rvc" / "infer" / "infer.py").is_file())
