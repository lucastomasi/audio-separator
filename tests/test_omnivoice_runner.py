"""OmniVoice runner talks to a fake worker. No torch, no weight download."""
import json
import os
import stat
import sys
import tempfile
import unittest
from unittest import mock

import omnivoice_runner

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FAKE_WORKER = r'''
import json, os, sys
job = json.loads(sys.stdin.readline())
print(json.dumps({"progress": 0.4, "desc": "Generando voz…"}), flush=True)
mode = os.environ.get("FAKE_MODE", "ok")
if mode == "fail":
    print(json.dumps({"ok": False, "error": "VoiceStudio no produjo audio."}), flush=True)
    raise SystemExit(1)
dest = job["dest"]
os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
with open(dest, "wb") as handle:
    handle.write(b"RIFF" + b"\0" * 64)
print(json.dumps({"ok": True, "path": dest}), flush=True)
'''


def _write(path, data=b"x"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(data)


def _fill_models(root):
    _write(os.path.join(root, "config.json"), b"{}")
    _write(os.path.join(root, "model.safetensors"), b"w")
    _write(os.path.join(root, "audio_tokenizer", "config.json"), b"{}")


class OmniRunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = os.path.join(self.tmp.name, "app")
        self.data = os.path.join(self.tmp.name, "data")
        os.makedirs(os.path.join(self.home, "third_party", "omnivoice"))
        self.py = os.path.join(self.tmp.name, "py")
        with open(self.py, "w") as handle:
            handle.write(f"#!/bin/sh\nexec {sys.executable} \"$@\"\n")
        os.chmod(self.py, os.stat(self.py).st_mode | stat.S_IEXEC)
        env = {
            "AUDIO_SEPARATOR_HOME": self.home,
            "AUDIO_SEPARATOR_DATA": self.data,
            "AUDIO_SEPARATOR_OMNI_PYTHON": self.py,
        }
        patcher = mock.patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.models = os.path.join(self.data, "models", "omnivoice")

    def _install_fake_worker(self):
        _write(
            os.path.join(self.home, "third_party", "omnivoice", "infer_worker.py"),
            FAKE_WORKER.encode("utf-8"),
        )

    def test_missing_models_lists_parts(self):
        missing = omnivoice_runner.missing_models(self.models)
        self.assertIn("config.json", missing)
        self.assertIn("pesos", missing)
        self.assertIn("audio_tokenizer", missing)

    def test_synthesize_requires_install(self):
        dest = os.path.join(self.data, "out.wav")
        with self.assertRaises(ValueError) as ctx:
            omnivoice_runner.synthesize("hola", dest)
        self.assertIn("Instalar motor VoiceStudio", str(ctx.exception))

    def test_synthesize_runs_worker(self):
        self._install_fake_worker()
        _fill_models(self.models)
        dest = os.path.join(self.data, "out.wav")
        path = omnivoice_runner.synthesize("hola", dest, language="es")
        self.assertEqual(path, os.path.abspath(dest))
        self.assertTrue(os.path.isfile(dest))

    def test_worker_failure_is_spanish(self):
        self._install_fake_worker()
        _fill_models(self.models)
        dest = os.path.join(self.data, "out.wav")
        with mock.patch.dict(os.environ, {"FAKE_MODE": "fail"}):
            with self.assertRaises(ValueError) as ctx:
                omnivoice_runner.synthesize("hola", dest)
        self.assertIn("no produjo audio", str(ctx.exception).lower())

    def test_stop_omni_worker_is_idle_safe(self):
        omnivoice_runner.stop_omni_worker()

    def test_install_script_and_pins(self):
        with open(os.path.join(ROOT, "requirements-omni.txt")) as handle:
            req = handle.read()
        for pin in ("torch==2.2.2", "transformers==4.57.6", "numpy>=1.26,<2"):
            self.assertIn(pin, req)
        with open(os.path.join(ROOT, "scripts", "ensure_omni_venv.sh")) as handle:
            script = handle.read()
        self.assertIn("requirements-omni.txt", script)
        self.assertIn(".venv-omni", script)
        self.assertTrue(
            os.access(os.path.join(ROOT, "scripts", "ensure_omni_venv.sh"), os.X_OK)
        )
