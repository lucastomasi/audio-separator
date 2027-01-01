"""VoiceStudio stays optional, local engines stay default, secrets stay off logs."""
import io
import json
import os
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

import voicestudio


def _write_wav(path, frames=800):
    with wave.open(path, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * frames)


class VoiceStudioSettingsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.patch = mock.patch("app_env.data_dir", return_value=self.tmp.name)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_off_by_default(self):
        self.assertFalse(voicestudio.enabled())
        self.assertIn("apagado", voicestudio.status_markdown().lower())
        self.assertIn("solo uso personal", voicestudio.status_markdown().lower())

    def test_save_keeps_key_out_of_status_and_file_mode(self):
        voicestudio.save_settings(
            enabled=True,
            url="https://studio.example:8443/",
            api_key="secret-voice-key",
        )
        self.assertTrue(voicestudio.enabled())
        text = voicestudio.status_markdown()
        self.assertIn("studio.example:8443", text)
        self.assertNotIn("secret-voice-key", text)
        path = Path(voicestudio.settings_path())
        self.assertEqual(oct(path.stat().st_mode & 0o777), "0o600")
        stored = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(stored["api_key"], "secret-voice-key")

    def test_speak_requires_enable(self):
        dest = os.path.join(self.tmp.name, "out.wav")
        with self.assertRaises(ValueError) as ctx:
            voicestudio.speak("hola", dest)
        self.assertIn("apagado", str(ctx.exception).lower())


class VoiceStudioHttpTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.patch = mock.patch("app_env.data_dir", return_value=self.tmp.name)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        voicestudio.save_settings(
            enabled=True, url="https://vs.example", api_key="k-secret"
        )
        self.wav = os.path.join(self.tmp.name, "ref.wav")
        _write_wav(self.wav)

    def test_health_and_speech_retry_on_524(self):
        calls = {"n": 0}

        class _Resp:
            def __init__(self, payload, ctype="application/json"):
                self._payload = payload
                self.headers = {"Content-Type": ctype}

            def read(self):
                return self._payload

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_urlopen(request, timeout=0):
            calls["n"] += 1
            url = request.full_url
            self.assertNotIn("k-secret", url)
            auth = request.headers.get("Authorization") or request.get_header(
                "Authorization"
            )
            self.assertEqual(auth, "Bearer k-secret")
            if url.endswith("/health"):
                return _Resp(b'{"ok": true}')
            if calls["n"] < 3:
                raise voicestudio.urllib.error.HTTPError(
                    url, 524, "cold", hdrs=None, fp=io.BytesIO(b"cold start")
                )
            wav_path = os.path.join(self.tmp.name, "tts.wav")
            _write_wav(wav_path)
            return _Resp(Path(wav_path).read_bytes(), "audio/wav")

        dest = os.path.join(self.tmp.name, "out.wav")
        with mock.patch("voicestudio.urllib.request.urlopen", side_effect=fake_urlopen):
            with mock.patch("voicestudio.time.sleep"):
                self.assertTrue(voicestudio.health().get("ok"))
                voicestudio.speak("hola desde el estudio", dest)
        self.assertTrue(os.path.isfile(dest))
        self.assertGreaterEqual(calls["n"], 3)

    def test_error_text_redacts_key(self):
        def boom(request, timeout=0):
            raise voicestudio.urllib.error.HTTPError(
                request.full_url, 401, "no", hdrs=None, fp=io.BytesIO(b"denied")
            )

        with mock.patch("voicestudio.urllib.request.urlopen", side_effect=boom):
            with self.assertRaises(ValueError) as ctx:
                voicestudio.health()
        self.assertNotIn("k-secret", str(ctx.exception))

    def test_chunks_keep_short_lines(self):
        self.assertEqual(voicestudio._chunks("hola"), ["hola"])
        long = "palabra " * 80
        parts = voicestudio._chunks(long)
        self.assertGreater(len(parts), 1)
        self.assertTrue(all(len(part) <= voicestudio.SHORT_TEXT for part in parts))
