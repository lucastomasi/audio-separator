import importlib
import json
import os
import stat
import sys
import tempfile
import types
import unittest
from dataclasses import dataclass, field
from typing import List, Optional
from unittest import mock

import ace_runner

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _write(path, data=b"x"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(data)


def _fill_models(root):
    _write(os.path.join(root, "acestep-v15-turbo", "model.safetensors"))
    _write(os.path.join(root, "acestep-v15-turbo", "config.json"), b"{}")
    _write(os.path.join(root, "acestep-v15-turbo", "silence_latent.pt"))
    _write(os.path.join(root, "vae", "diffusion_pytorch_model.safetensors"))
    _write(os.path.join(root, "vae", "config.json"), b"{}")
    _write(os.path.join(root, "Qwen3-Embedding-0.6B", "model.safetensors"))
    _write(os.path.join(root, "Qwen3-Embedding-0.6B", "config.json"), b"{}")


FAKE_WORKER = r'''
import json, os, sys
job = json.loads(sys.stdin.readline())
print("ruido de la librería")  # stray print must be ignored
print(json.dumps({"progress": 0.5, "desc": "Generando…"}), flush=True)
mode = os.environ.get("FAKE_MODE", "ok")
if mode == "fail":
    print(json.dumps({"ok": False, "error": "El generador no produjo audio."}), flush=True)
    raise SystemExit(1)
out = os.path.join(job["out_dir"], "song.wav")
with open(out, "wb") as h:
    h.write(b"RIFF" + b"\0" * 64)
with open(os.path.join(job["out_dir"], "seen.json"), "w") as h:
    json.dump({"job": job, "offline": os.environ.get("HF_HUB_OFFLINE")}, h)
print(json.dumps({"ok": True, "path": out}), flush=True)
'''


class AceRunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = os.path.join(self.tmp.name, "app")
        self.data = os.path.join(self.tmp.name, "data")
        os.makedirs(os.path.join(self.home, "third_party", "ace"))
        # A tiny "python" that is the test interpreter, standing in for .venv-ace.
        self.py = os.path.join(self.tmp.name, "py")
        with open(self.py, "w") as handle:
            handle.write(f"#!/bin/sh\nexec {sys.executable} \"$@\"\n")
        os.chmod(self.py, os.stat(self.py).st_mode | stat.S_IEXEC)
        env = {
            "AUDIO_SEPARATOR_HOME": self.home,
            "AUDIO_SEPARATOR_DATA": self.data,
            "AUDIO_SEPARATOR_ACE_PYTHON": self.py,
        }
        patcher = mock.patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.ckpt = os.path.join(self.data, "library", "models", "ace-step")

    def _install_fake_worker(self):
        _write(
            os.path.join(self.home, "third_party", "ace", "gen_worker.py"),
            FAKE_WORKER.encode("utf-8"),
        )

    def test_missing_models_lists_each_component(self):
        self.assertEqual(
            ace_runner.missing_models(self.ckpt),
            ["acestep-v15-turbo", "vae", "Qwen3-Embedding-0.6B"],
        )
        _fill_models(self.ckpt)
        self.assertEqual(ace_runner.missing_models(self.ckpt), [])
        os.remove(os.path.join(self.ckpt, "acestep-v15-turbo", "silence_latent.pt"))
        self.assertEqual(ace_runner.missing_models(self.ckpt), ["acestep-v15-turbo"])

    def test_generate_without_models_points_to_install_and_spawns_nothing(self):
        self._install_fake_worker()
        with mock.patch.object(ace_runner.subprocess, "Popen") as popen:
            with self.assertRaises(ValueError) as ctx:
                ace_runner.generate_song("rock")
        self.assertIn("Instalar generador", str(ctx.exception))
        popen.assert_not_called()

    def test_generate_needs_a_description(self):
        with self.assertRaises(ValueError):
            ace_runner.generate_song("   ")

    def test_generate_runs_worker_offline_and_returns_wav(self):
        _fill_models(self.ckpt)
        self._install_fake_worker()
        seen = []
        path = ace_runner.generate_song(
            "rock alternativo",
            "[verse]\nhola",
            duration=20,
            seed=7,
            progress=lambda value, desc=None: seen.append((value, desc)),
        )
        self.assertTrue(os.path.isfile(path))
        self.assertTrue(path.startswith(os.path.join(self.data, "song_output")))
        self.assertEqual(seen, [(0.5, "Generando…")])
        with open(os.path.join(self.data, "song_output", "seen.json")) as handle:
            info = json.load(handle)
        self.assertEqual(info["offline"], "1")
        self.assertEqual(info["job"]["checkpoints"], self.ckpt)
        self.assertEqual(info["job"]["seed"], 7)
        self.assertEqual(info["job"]["duration"], 20.0)

    def test_worker_error_is_reported_with_log(self):
        _fill_models(self.ckpt)
        self._install_fake_worker()
        with mock.patch.dict(os.environ, {"FAKE_MODE": "fail"}):
            with self.assertRaises(ValueError) as ctx:
                ace_runner.generate_song("rock")
        self.assertIn("no produjo audio", str(ctx.exception))
        self.assertIn("song_gen.log", str(ctx.exception))

    def test_install_script_and_requirements_pin_intel_stack(self):
        with open(os.path.join(ROOT, "requirements-ace.txt")) as handle:
            req = handle.read()
        for pin in ("torch==2.2.2", "transformers==4.57.6", "diffusers==0.35.2"):
            self.assertIn(pin, req)
        with open(os.path.join(ROOT, "scripts", "ensure_ace_venv.sh")) as handle:
            script = handle.read()
        self.assertIn("--no-deps", script)
        self.assertIn("requirements-ace.txt", script)


@dataclass
class _Params:
    task_type: str = "text2music"
    caption: str = ""
    lyrics: str = ""
    instrumental: bool = False
    duration: float = -1.0
    bpm: Optional[int] = None
    vocal_language: str = "unknown"
    inference_steps: int = 8
    seed: int = -1
    thinking: bool = True
    use_cot_metas: bool = True
    use_cot_caption: bool = True
    use_cot_language: bool = True


@dataclass
class _Config:
    batch_size: int = 2
    use_random_seed: bool = True
    seeds: Optional[List[int]] = None
    audio_format: str = "flac"


class GenWorkerParamsTests(unittest.TestCase):
    def setUp(self):
        fake_pkg = types.ModuleType("acestep")
        fake_inf = types.ModuleType("acestep.inference")
        fake_inf.GenerationParams = _Params
        fake_inf.GenerationConfig = _Config
        patcher = mock.patch.dict(
            sys.modules, {"acestep": fake_pkg, "acestep.inference": fake_inf}
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        sys.path.insert(0, os.path.join(ROOT, "third_party", "ace"))
        self.addCleanup(sys.path.remove, os.path.join(ROOT, "third_party", "ace"))
        self.worker = importlib.import_module("gen_worker")
        self.addCleanup(sys.modules.pop, "gen_worker", None)

    def test_dit_only_and_wav(self):
        params, config = self.worker.build_params(
            {"caption": "pop", "lyrics": "[verse] hola", "duration": 30, "seed": 3}
        )
        self.assertFalse(params.thinking)
        self.assertFalse(params.use_cot_metas)
        self.assertFalse(params.instrumental)
        self.assertEqual(params.lyrics, "[verse] hola")
        self.assertEqual(config.batch_size, 1)
        self.assertEqual(config.audio_format, "wav")
        self.assertEqual(config.seeds, [3])
        self.assertFalse(config.use_random_seed)

    def test_empty_lyrics_means_instrumental_and_limits(self):
        params, config = self.worker.build_params(
            {"caption": "lofi", "lyrics": "", "duration": 9999, "bpm": 5, "seed": -1}
        )
        self.assertTrue(params.instrumental)
        self.assertEqual(params.lyrics, "[Instrumental]")
        self.assertEqual(params.duration, self.worker.MAX_SECONDS)
        self.assertIsNone(params.bpm)
        self.assertTrue(config.use_random_seed)


if __name__ == "__main__":
    unittest.main()
