"""VoiceStudio is a local OmniVoice engine. Remote URL/key stay hidden."""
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


class VoiceStudioLocalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.patch = mock.patch("app_env.data_dir", return_value=self.tmp.name)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_status_asks_for_local_install(self):
        with mock.patch("voicestudio.local_ready", return_value=False):
            with mock.patch("voicestudio.remote_ready", return_value=False):
                text = voicestudio.status_markdown().lower()
        self.assertIn("instalar motor voicestudio", text)
        self.assertIn("solo uso personal", text)
        self.assertNotIn("url", text)
        self.assertNotIn("clave", text)

    def test_speak_requires_local_engine(self):
        dest = os.path.join(self.tmp.name, "out.wav")
        with mock.patch("voicestudio.local_ready", return_value=False):
            with mock.patch("voicestudio.remote_ready", return_value=False):
                with self.assertRaises(ValueError) as ctx:
                    voicestudio.speak("hola", dest)
        self.assertIn("instalar motor voicestudio", str(ctx.exception).lower())

    def test_clone_uses_local_runner(self):
        ref = os.path.join(self.tmp.name, "ref.wav")
        dest = os.path.join(self.tmp.name, "out.wav")
        _write_wav(ref)

        def fake_speak(text, dest, **kwargs):
            _write_wav(dest)
            self.seen = kwargs
            return dest

        with mock.patch("voicestudio.local_ready", return_value=True):
            with mock.patch("voicestudio._local_speak", side_effect=fake_speak):
                voicestudio.clone("hola", ref, dest, ref_text="hola referencia")
        self.assertEqual(self.seen.get("ref_audio"), ref)
        self.assertEqual(self.seen.get("ref_text"), "hola referencia")
        self.assertTrue(os.path.isfile(dest))

    def test_chunks_keep_short_lines(self):
        self.assertEqual(voicestudio._chunks("hola"), ["hola"])
        long = "palabra " * 80
        parts = voicestudio._chunks(long)
        self.assertGreater(len(parts), 1)
        self.assertTrue(all(len(part) <= voicestudio.SHORT_TEXT for part in parts))

    def test_hidden_remote_settings_stay_off_status(self):
        voicestudio.save_settings(
            enabled=True,
            url="https://studio.example:8443/",
            api_key="secret-voice-key",
        )
        with mock.patch("voicestudio.local_ready", return_value=False):
            text = voicestudio.status_markdown()
        self.assertNotIn("secret-voice-key", text)
        path = Path(voicestudio.settings_path())
        self.assertEqual(oct(path.stat().st_mode & 0o777), "0o600")
