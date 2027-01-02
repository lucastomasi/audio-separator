"""Local lyric transcription cache, line grouping, and phrase alignment."""
import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import soundfile as sf

import lyric_swap
import lyrics_asr


def _wav(path, seconds=1.0, sr=44100, freq=196.0, silent=False):
    n = int(sr * seconds)
    t = np.linspace(0, seconds, n, endpoint=False)
    wave = np.zeros(n, dtype=np.float32) if silent else (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    sf.write(path, wave, sr)
    return path


class LyricsAsrHelpersTests(unittest.TestCase):
    def test_group_words_splits_on_pause_and_stop(self):
        words = [
            {"word": "Hola", "start": 0.0, "end": 0.3},
            {"word": "mundo.", "start": 0.32, "end": 0.7},
            {"word": "Otra", "start": 1.6, "end": 1.9},
            {"word": "frase", "start": 1.95, "end": 2.3},
        ]
        lines = lyrics_asr._group_words_into_lines(words)
        self.assertEqual([item["text"] for item in lines], ["Hola mundo.", "Otra frase"])
        self.assertAlmostEqual(lines[0]["start"], 0.0)
        self.assertAlmostEqual(lines[1]["start"], 1.6)

    def test_normalize_ignores_case_and_spaces(self):
        self.assertEqual(
            lyrics_asr.normalize_lyric_line("  Hola   Mundo "),
            lyrics_asr.normalize_lyric_line("hola mundo"),
        )

    def test_cache_roundtrip(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        wav = _wav(os.path.join(tmp.name, "voz.wav"))
        payload = {
            "lines": [{"text": "hola", "start": 0.0, "end": 0.8, "words": []}],
            "language": "es",
        }
        with mock.patch("app_env.data_dir", return_value=tmp.name):
            lyrics_asr.save_cached_transcript(wav, payload)
            cached = lyrics_asr.load_cached_transcript(wav)
        self.assertEqual(lyrics_asr.transcript_text(cached), "hola")
        self.assertEqual(lyrics_asr.timings_from_transcript(cached), [(0.0, 0.8)])

    def test_silent_vocal_is_graceful(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        wav = _wav(os.path.join(tmp.name, "silencio.wav"), silent=True)
        with mock.patch("app_env.data_dir", return_value=tmp.name):
            with mock.patch.object(lyrics_asr, "asr_ready", return_value=True):
                with self.assertRaises(ValueError) as ctx:
                    lyrics_asr.transcribe_vocal(wav, force=True)
        self.assertIn("voz", str(ctx.exception).lower())

    def test_missing_model_asks_install(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        wav = _wav(os.path.join(tmp.name, "voz.wav"))
        with mock.patch("app_env.data_dir", return_value=tmp.name):
            with mock.patch.object(lyrics_asr, "asr_ready", return_value=False):
                with self.assertRaises(ValueError) as ctx:
                    lyrics_asr.transcribe_vocal(wav, force=True)
        self.assertIn("Instalar transcriptor", str(ctx.exception))


class PhraseAlignTests(unittest.TestCase):
    def test_unchanged_line_keeps_original_slice(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        vocal = _wav(os.path.join(tmp.name, "voz.wav"), seconds=1.2, freq=220.0)
        inst = _wav(os.path.join(tmp.name, "inst.wav"), seconds=1.2, freq=110.0)
        synth_calls = []

        def fake_synth(text, **kwargs):
            synth_calls.append(text)
            dest = kwargs.get("out_path")
            _wav(dest, seconds=0.3, freq=440.0)
            return dest

        with mock.patch("app_env.data_dir", return_value=tmp.name):
            with mock.patch("tts_clone.chatterbox_ready", return_value=True):
                with mock.patch("tts_clone.synthesize_line", side_effect=fake_synth):
                    result = lyric_swap.swap_lyrics(
                        "hola\nmundo nuevo",
                        vocal_path=vocal,
                        instrumental_path=inst,
                        original_lyrics="hola\nmundo",
                        phrase_timings=[(0.0, 0.5), (0.6, 1.1)],
                        mode="zero-shot",
                    )
        self.assertEqual(synth_calls, ["mundo nuevo"])
        self.assertTrue(os.path.isfile(result["voice"]))
        kept, _ = sf.read(os.path.join(result["work"], "line_000.wav"))
        original, _ = sf.read(vocal)
        self.assertGreater(len(kept), 100)
        # The unchanged phrase is a slice of the original vocal, not the 440 Hz synth.
        self.assertLess(float(np.max(np.abs(kept))), 0.25)
        self.assertGreater(float(np.max(np.abs(original))), 0.15)

    def test_line_count_mismatch_is_spanish(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        vocal = _wav(os.path.join(tmp.name, "voz.wav"))
        inst = _wav(os.path.join(tmp.name, "inst.wav"), freq=90.0)
        with mock.patch("app_env.data_dir", return_value=tmp.name):
            with self.assertRaises(ValueError) as ctx:
                lyric_swap.swap_lyrics(
                    "solo una",
                    vocal_path=vocal,
                    instrumental_path=inst,
                    original_lyrics="hola\nmundo",
                    phrase_timings=[(0.0, 0.4), (0.5, 0.9)],
                )
        self.assertIn("una línea por frase", str(ctx.exception))


class TranscribeJobTests(unittest.TestCase):
    def test_transcribe_job_prefills_both_boxes(self):
        import app_jobs

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        wav = _wav(os.path.join(tmp.name, "voz.wav"))
        payload = {
            "language": "es",
            "lines": [
                {"text": "primera", "start": 0.0, "end": 0.4},
                {"text": "segunda", "start": 0.5, "end": 0.9},
            ],
        }
        with mock.patch("app_jobs._premium_block", return_value=None):
            with mock.patch("lyrics_asr.load_cached_transcript", return_value=None):
                with mock.patch("lyrics_asr.transcribe_vocal", return_value=payload):
                    original, nueva, status = app_jobs.transcribe_lyrics_job(
                        wav, wav, None, "es"
                    )
        self.assertEqual(original, "primera\nsegunda")
        self.assertEqual(nueva, "primera\nsegunda")
        text = status.get("value", status) if isinstance(status, dict) else str(status)
        self.assertIn("Letra original", str(text))

    def test_quiet_transcribe_does_not_clobber_status(self):
        import app_jobs

        with mock.patch("app_jobs._premium_block", return_value=None):
            with mock.patch(
                "app_jobs._vocal_for_lyrics",
                side_effect=ValueError(lyrics_asr.MISSING_ASR),
            ):
                original, nueva, status = app_jobs.transcribe_lyrics_job(
                    "/tmp/song.wav", "/tmp/voz.wav", None, "es", quiet=True
                )
        self.assertIsNotNone(original)
        self.assertIsNotNone(nueva)
        self.assertIsInstance(status, dict)

    def test_transcribe_error_keeps_boxes(self):
        import app_jobs

        with mock.patch("app_jobs._premium_block", return_value=None):
            with mock.patch(
                "app_jobs._vocal_for_lyrics",
                side_effect=ValueError(lyrics_asr.NO_VOCALS),
            ):
                original, nueva, status = app_jobs.transcribe_lyrics_job(
                    "/tmp/song.wav", "/tmp/voz.wav", None, "es"
                )
        self.assertIsNotNone(original)
        self.assertIsNotNone(nueva)
        text = status.get("value", status) if isinstance(status, dict) else str(status)
        self.assertIn("voz", str(text).lower())


if __name__ == "__main__":
    unittest.main()
