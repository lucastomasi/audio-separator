"""Spanish syllables, singing alignment, and lyric metrics."""
import os
import tempfile
import unittest

import numpy as np
import soundfile as sf

import lyric_metrics
import singing_align
import spanish_syllables


def _tone(path, seconds=0.6, sr=44100, freq=220.0, vibrato=0.0):
    n = int(sr * seconds)
    t = np.linspace(0, seconds, n, endpoint=False)
    inst = freq * (1.0 + vibrato * np.sin(2 * np.pi * 5.5 * t))
    phase = np.cumsum(2 * np.pi * inst / sr)
    wave = (0.25 * np.sin(phase)).astype(np.float32)
    sf.write(path, wave, sr)
    return path


class SpanishSyllableTests(unittest.TestCase):
    def test_basic_words(self):
        self.assertEqual(spanish_syllables.syllabify_word("hola"), ["ho", "la"])
        self.assertEqual(spanish_syllables.syllabify_word("cantar"), ["can", "tar"])
        self.assertGreaterEqual(spanish_syllables.syllable_count("quiero cantar"), 3)

    def test_diphthong_stays_together(self):
        parts = spanish_syllables.syllabify_word("cielo")
        self.assertEqual(parts[0], "cie")


class SingingAlignTests(unittest.TestCase):
    def test_stretch_changes_length_not_empty(self):
        wave = np.sin(np.linspace(0, 20, 8000)).astype(np.float32)
        out = singing_align.stretch_wave(wave, 44100, 12000)
        self.assertEqual(out.size, 12000)
        self.assertGreater(float(np.max(np.abs(out))), 0.1)

    def test_impose_f0_follows_guide_melody(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        speech = _tone(os.path.join(tmp.name, "speech.wav"), freq=140.0)
        guide = _tone(os.path.join(tmp.name, "guide.wav"), freq=330.0, vibrato=0.02)
        dest = os.path.join(tmp.name, "sung.wav")
        singing_align.sing_line(
            speech, guide, dest, new_text="hola mundo", original_text="hola mundo"
        )
        metrics = singing_align.phrase_metrics(guide, dest)
        self.assertLess(metrics["duration_error_sec"], 0.05)
        # After F0 imposition the sung line should sit closer to 330 Hz than 140 Hz.
        sung = singing_align.load_mono(dest)
        f0 = singing_align.yin_f0_track(sung, 44100)
        voiced = f0[f0 > 0]
        self.assertGreater(voiced.size, 5)
        self.assertGreater(float(np.median(voiced)), 220.0)

    def test_speaker_similarity_self_is_high(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = _tone(os.path.join(tmp.name, "a.wav"), freq=200.0)
        self.assertGreater(lyric_metrics.speaker_similarity(path, path), 0.99)
        self.assertEqual(lyric_metrics.wer("hola mundo", "hola mundo"), 0.0)
        self.assertGreater(lyric_metrics.wer("hola mundo", "chau"), 0.4)


class LyricSessionTests(unittest.TestCase):
    def test_preview_needs_session(self):
        import lyric_swap

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        from unittest import mock

        with mock.patch("app_env.data_dir", return_value=tmp.name):
            with self.assertRaises(ValueError) as ctx:
                lyric_swap.preview_line(0, "nueva")
        self.assertIn("letra", str(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main()
