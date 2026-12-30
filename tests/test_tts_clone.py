import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

import tts_clone


def _tone(path, seconds=0.4, sr=24000, freq=220.0):
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    wave = (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    sf.write(path, wave, sr)
    return path


class FakeSession:
    def __init__(self, path, sess_options=None, providers=None):
        self.path = path
        self._inputs = []

    def get_inputs(self):
        return self._inputs

    def run(self, _outs, feeds):
        name = Path(self.path).name
        if "speech_encoder" in name:
            return [
                np.zeros((1, 4, 8), dtype=np.float32),
                np.array([[1, 2]], dtype=np.int64),
                np.zeros((1, 8), dtype=np.float32),
                np.zeros((1, 8, 4), dtype=np.float32),
            ]
        if "embed_tokens" in name:
            ids = feeds.get("input_ids")
            seq = int(ids.shape[1]) if ids is not None else 1
            return [np.zeros((1, seq, 8), dtype=np.float32)]
        if "language_model" in name:
            vocab = 7000
            logits = np.zeros((1, 2, vocab), dtype=np.float32)
            logits[0, -1, tts_clone.STOP_SPEECH_TOKEN] = 10.0
            return [logits]
        if "conditional_decoder" in name:
            wav = np.zeros((1, 2400), dtype=np.float32)
            wav[0, ::20] = 0.1
            return [wav]
        audio = np.zeros((1, 1, 2205), dtype=np.float32)
        audio[0, 0, ::15] = 0.2
        return [audio]


class TtsCloneTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = self.tmp.name
        self.patch = mock.patch("app_env.data_dir", return_value=self.data)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def _write_chatterbox(self):
        root = tts_clone.chatterbox_dir()
        root.mkdir(parents=True, exist_ok=True)
        for name in (
            "speech_encoder.onnx",
            "embed_tokens.onnx",
            "conditional_decoder.onnx",
            "language_model_q4.onnx",
        ):
            (root / name).write_bytes(b"onnx" + b"\x00" * 32)
        tokenizer = {
            "model": {
                "vocab": {"[es]": 1, "h": 2, "o": 3, "l": 4, "a": 5, "<unk>": 0},
                "merges": [],
            },
            "added_tokens": [{"id": 1, "content": "[es]"}],
        }
        (root / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")
        return root

    def _write_piper(self):
        root = tts_clone.piper_dir()
        root.mkdir(parents=True, exist_ok=True)
        (root / f"{tts_clone.PIPER_VOICE}.onnx").write_bytes(b"onnx" + b"\x00" * 32)
        config = {
            "audio": {"sample_rate": 22050},
            "inference": {"noise_scale": 0.667, "length_scale": 1, "noise_w": 0.8},
            "phoneme_id_map": {
                "^": [1],
                "$": [2],
                "_": [0],
                "a": [14],
                "o": [27],
                "l": [24],
                " ": [3],
            },
        }
        (root / f"{tts_clone.PIPER_VOICE}.onnx.json").write_text(
            json.dumps(config), encoding="utf-8"
        )
        return root

    def test_missing_when_empty(self):
        missing = tts_clone.missing_tts_assets()
        self.assertIn("Chatterbox ONNX q4", missing)
        self.assertIn("Piper es_AR daniela", missing)
        self.assertIn("Faltan", tts_clone.tts_status_line())

    def test_install_downloads_mocked(self):
        def fake_download(url, dest, token=None):
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            if str(dest).endswith(".json"):
                Path(dest).write_text('{"ok": true, "pad": "xxxxxxxx"}', encoding="utf-8")
            else:
                Path(dest).write_bytes(b"weight" + b"\x00" * 32)

        with mock.patch.object(tts_clone, "_download_file", side_effect=fake_download):
            written = tts_clone.install_tts_assets()
        self.assertTrue(written)
        self.assertTrue(tts_clone.chatterbox_ready())
        self.assertTrue(tts_clone.piper_ready())
        self.assertEqual(tts_clone.missing_tts_assets(), [])

    def test_chatterbox_requires_weights(self):
        ref = os.path.join(self.data, "ref.wav")
        _tone(ref)
        with self.assertRaises(ValueError) as ctx:
            tts_clone.synthesize_chatterbox("hola", ref)
        self.assertIn("TTS", str(ctx.exception))

    def test_chatterbox_mocked_session_writes_wav(self):
        self._write_chatterbox()
        ref = os.path.join(self.data, "ref.wav")
        _tone(ref)
        out = os.path.join(self.data, "out.wav")
        with mock.patch("onnxruntime.InferenceSession", FakeSession):
            path = tts_clone.synthesize_chatterbox(
                "hola", ref, language="es", exaggeration=0.5, out_path=out
            )
        self.assertEqual(path, os.path.abspath(out))
        self.assertTrue(os.path.isfile(out))
        self.assertGreater(os.path.getsize(out), 44)

    def test_piper_mocked_session_writes_wav(self):
        self._write_piper()
        out = os.path.join(self.data, "piper.wav")
        with mock.patch("onnxruntime.InferenceSession", FakeSession):
            path = tts_clone.synthesize_piper("hola", out_path=out)
        self.assertTrue(os.path.isfile(path))
        wave, sr = sf.read(path)
        self.assertEqual(sr, 22050)
        self.assertGreater(len(wave), 10)

    def test_sample_token_greedy_when_cold(self):
        logits = np.zeros((1, 8), dtype=np.float32)
        logits[0, 3] = 4.0
        token = tts_clone._sample_token(logits, temperature=0.0)
        self.assertEqual(int(token.flatten()[0]), 3)

    def test_zero_index_rate_helpers(self):
        import importlib.util

        path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "third_party",
            "vc",
            "infer_worker.py",
        )
        spec = importlib.util.spec_from_file_location("infer_worker", path)
        worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(worker)
        self.assertEqual(worker._job_float({"index_rate": 0.0}, "index_rate", 0.75), 0.0)
        self.assertEqual(worker._job_float({}, "index_rate", 0.75), 0.75)
        self.assertEqual(worker._job_float({"protect": 0.0}, "protect", 0.5), 0.0)


if __name__ == "__main__":
    unittest.main()
