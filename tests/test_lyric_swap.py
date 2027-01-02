import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import soundfile as sf

import lyric_swap


def _wav(path, seconds=1.0, sr=44100, freq=196.0, silent_mid=False, amp=0.2):
    n = int(sr * seconds)
    t = np.linspace(0, seconds, n, endpoint=False)
    wave = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    if silent_mid:
        wave[n // 3 : 2 * n // 3] = 0
    sf.write(path, wave, sr)
    return path


def _rms(wave):
    audio = np.asarray(wave, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio)) + 1e-12))


def _db_delta(new_rms, orig_rms):
    return 20.0 * np.log10((new_rms + 1e-12) / (orig_rms + 1e-12))


def _silent_fraction(wave, sr=44100, hop_ms=10, thresh=0.01):
    audio = np.asarray(wave, dtype=np.float32).reshape(-1)
    hop = max(1, int(sr * hop_ms / 1000.0))
    n = max(1, audio.size // hop)
    quiet = 0
    for index in range(n):
        frame = audio[index * hop : (index + 1) * hop]
        if _rms(frame) < thresh:
            quiet += 1
    return quiet / float(n)


def _slice(wave, start, end, sr=44100):
    audio = np.asarray(wave, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    a = max(0, int(round(start * sr)))
    b = min(audio.shape[0], int(round(end * sr)))
    return audio[a:b]


class LyricSwapHelpersTests(unittest.TestCase):
    def test_split_lines(self):
        self.assertEqual(
            lyric_swap.split_lyric_lines("hola\n\nmundo\n"),
            ["hola", "mundo"],
        )

    def test_assign_equal_and_proportional(self):
        lines = ["una", "dos"]
        intervals = [(0.0, 1.0), (1.2, 2.0)]
        paired = lyric_swap.assign_lines_to_intervals(lines, intervals)
        self.assertEqual(len(paired), 2)
        self.assertEqual(paired[0][0], "una")
        more = lyric_swap.assign_lines_to_intervals(
            ["a", "bb", "ccc"], [(0.0, 3.0)]
        )
        self.assertEqual(len(more), 3)
        self.assertAlmostEqual(more[0][1], 0.0)
        self.assertAlmostEqual(more[-1][2], 3.0)

    def test_atempo_clamped(self):
        filt = lyric_swap._atempo_filter(0.1)
        self.assertIn("atempo=0.75", filt)
        filt = lyric_swap._atempo_filter(3.0)
        self.assertIn("atempo=1.35", filt)


class LyricSwapFlowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = self.tmp.name
        self.patch = mock.patch("app_env.data_dir", return_value=self.data)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_swap_reuses_stems_and_mixes(self):
        vocal = _wav(os.path.join(self.data, "voz.wav"), seconds=1.2, silent_mid=True)
        inst = _wav(os.path.join(self.data, "inst.wav"), seconds=1.2, freq=110.0)
        synth = _wav(os.path.join(self.data, "tts.wav"), seconds=0.4, freq=330.0)

        def fake_synth(text, **kwargs):
            dest = kwargs.get("out_path")
            _wav(dest, seconds=0.35, freq=300.0)
            return dest

        with mock.patch("tts_clone.chatterbox_ready", return_value=True):
            with mock.patch("tts_clone.synthesize_line", side_effect=fake_synth):
                with mock.patch(
                    "lyric_swap.detect_vocal_intervals",
                    return_value=[(0.0, 0.5), (0.7, 1.2)],
                ):
                    with mock.patch("exports.copy_to_downloads", return_value=(self.data, [])):
                        result = lyric_swap.swap_lyrics(
                            "hola\nmundo",
                            vocal_path=vocal,
                            instrumental_path=inst,
                            mode="zero-shot",
                            melody_strength=0.0,
                        )
        self.assertTrue(os.path.isfile(result["voice"]))
        self.assertTrue(os.path.isfile(result["final"]))
        wave, sr = sf.read(result["final"])
        self.assertEqual(sr, 44100)
        self.assertGreater(len(wave), 1000)

    def test_missing_tts_raises(self):
        vocal = _wav(os.path.join(self.data, "voz.wav"))
        inst = _wav(os.path.join(self.data, "inst.wav"), freq=90.0)
        with mock.patch("tts_clone.chatterbox_ready", return_value=False):
            with mock.patch("tts_clone._hf_token", return_value=None):
                with self.assertRaises(ValueError) as ctx:
                    lyric_swap.swap_lyrics(
                        "hola",
                        vocal_path=vocal,
                        instrumental_path=inst,
                    )
        self.assertIn("TTS", str(ctx.exception))

    def test_rvc_mode_calls_convert_with_guide(self):
        vocal = _wav(os.path.join(self.data, "voz.wav"), seconds=1.0)
        inst = _wav(os.path.join(self.data, "inst.wav"), seconds=1.0, freq=90.0)
        model = os.path.join(self.data, "voz.pth")
        with open(model, "wb") as handle:
            handle.write(b"pth")
        converted = _wav(os.path.join(self.data, "conv.wav"), seconds=1.0, freq=250.0)

        def fake_synth(text, **kwargs):
            dest = kwargs.get("out_path")
            _wav(dest, seconds=0.3)
            return dest

        with mock.patch("tts_clone.chatterbox_ready", return_value=True):
            with mock.patch("tts_clone.piper_ready", return_value=True):
                with mock.patch("tts_clone.synthesize_line", side_effect=fake_synth):
                    with mock.patch(
                        "lyric_swap.detect_vocal_intervals",
                        return_value=[(0.0, 1.0)],
                    ):
                        with mock.patch(
                            "rvc_engine.convert_voice", return_value=converted
                        ) as convert:
                            lyric_swap.swap_lyrics(
                                "nueva",
                                vocal_path=vocal,
                                instrumental_path=inst,
                                mode="Voz RVC de biblioteca",
                                rvc_model=model,
                                melody_strength=0.8,
                                pitch=2,
                            )
        convert.assert_called_once()
        kwargs = convert.call_args.kwargs
        self.assertEqual(kwargs["pitch"], 2)
        self.assertEqual(kwargs["melody_strength"], 0.8)
        self.assertEqual(kwargs["guide_f0_audio"], vocal)


class LyricSwapLoudnessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = self.tmp.name
        self.patch = mock.patch("app_env.data_dir", return_value=self.data)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.sr = 44100
        self.timings = [(0.10, 1.00), (1.30, 2.20)]
        duration = 2.40
        t = np.linspace(0, duration, int(self.sr * duration), endpoint=False)
        vocal = np.zeros_like(t, dtype=np.float32)
        for start, end, freq in ((0.10, 1.00, 220.0), (1.30, 2.20, 247.0)):
            a = int(start * self.sr)
            b = int(end * self.sr)
            tt = np.arange(b - a) / float(self.sr)
            vocal[a:b] = 0.22 * np.sin(2 * np.pi * freq * tt)
        self.vocal_wave = vocal
        self.vocal = os.path.join(self.data, "voz.wav")
        self.inst = os.path.join(self.data, "inst.wav")
        sf.write(self.vocal, vocal, self.sr)
        # Hot instrumental so a naive sum would clip without a limiter.
        sf.write(self.inst, (0.85 * np.sin(2 * np.pi * 110.0 * t)).astype(np.float32), self.sr)
        self.model = os.path.join(self.data, "voz.pth")
        with open(self.model, "wb") as handle:
            handle.write(b"pth")

    def _quiet_padded_tts(self, text, **kwargs):
        dest = kwargs.get("out_path")
        seconds = 0.45
        n = int(self.sr * seconds)
        wave = np.zeros(n, dtype=np.float32)
        a, b = int(0.10 * self.sr), int(0.35 * self.sr)
        tt = np.arange(b - a) / float(self.sr)
        wave[a:b] = 0.035 * np.sin(2 * np.pi * 330.0 * tt)
        sf.write(dest, wave, self.sr)
        return dest

    def _attenuating_rvc(self, path, model, **kwargs):
        wave, sr = sf.read(path)
        audio = np.asarray(wave, dtype=np.float32)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        audio = audio * (10 ** (-10.0 / 20.0))
        audio = audio[: max(1, int(0.80 * audio.size))]
        dest = path + ".rvc.wav"
        sf.write(dest, audio, sr)
        return dest

    def _run_rvc_swap(self, synth=None, convert=None):
        synth = synth or self._quiet_padded_tts
        convert = convert or self._attenuating_rvc
        with mock.patch("tts_clone.chatterbox_ready", return_value=True):
            with mock.patch("tts_clone.piper_ready", return_value=True):
                with mock.patch("tts_clone.synthesize_line", side_effect=synth):
                    with mock.patch("rvc_engine.convert_voice", side_effect=convert):
                        return lyric_swap.swap_lyrics(
                            "aa\nbb",
                            vocal_path=self.vocal,
                            instrumental_path=self.inst,
                            original_lyrics="xx\nyy",
                            phrase_timings=self.timings,
                            mode="Voz RVC de biblioteca",
                            rvc_model=self.model,
                            melody_strength=0.92,
                        )

    def test_replaced_lines_match_original_loudness(self):
        result = self._run_rvc_swap()
        voice, sr = sf.read(result["voice"])
        self.assertEqual(sr, self.sr)
        for start, end in self.timings:
            new_rms = _rms(_slice(voice, start, end, sr))
            orig_rms = _rms(_slice(self.vocal_wave, start, end, sr))
            self.assertLessEqual(abs(_db_delta(new_rms, orig_rms)), 3.0)

    def test_tts_audio_does_not_leave_near_silent_slots(self):
        result = self._run_rvc_swap()
        voice, sr = sf.read(result["voice"])
        for start, end in self.timings:
            frac = _silent_fraction(_slice(voice, start, end, sr), sr=sr)
            self.assertLess(frac, 0.35)

    def test_final_mix_peak_at_most_minus_one_dbfs(self):
        result = self._run_rvc_swap()
        mixed, _ = sf.read(result["final"])
        peak = float(np.max(np.abs(mixed)))
        ceiling = 10 ** (-1.0 / 20.0)
        self.assertLessEqual(peak, ceiling + 1e-4)
        self.assertLess(float(np.mean(np.abs(mixed) > 0.99)), 0.001)

    def test_silent_tts_retries_then_warns_and_falls_back(self):
        calls = {"n": 0}

        def silent_then_maybe(text, **kwargs):
            calls["n"] += 1
            dest = kwargs.get("out_path")
            sf.write(dest, np.zeros(int(0.3 * self.sr), dtype=np.float32), self.sr)
            return dest

        result = self._run_rvc_swap(synth=silent_then_maybe)
        self.assertGreaterEqual(calls["n"], 2)
        warnings = result.get("warnings") or []
        self.assertTrue(warnings)
        joined = " ".join(str(item) for item in warnings).lower()
        self.assertTrue("frase" in joined or "silenc" in joined or "fall" in joined)
        voice, sr = sf.read(result["voice"])
        for start, end in self.timings:
            frac = _silent_fraction(_slice(voice, start, end, sr), sr=sr)
            self.assertLess(frac, 0.50)

    def test_session_remix_and_replace_keep_line_level(self):
        result = self._run_rvc_swap()
        session = result["session"]
        remixed = lyric_swap.remix_session(session)
        voice, sr = sf.read(remixed["voice"])
        start, end = self.timings[0]
        new_rms = _rms(_slice(voice, start, end, sr))
        orig_rms = _rms(_slice(self.vocal_wave, start, end, sr))
        self.assertLessEqual(abs(_db_delta(new_rms, orig_rms)), 3.0)

        quiet = os.path.join(self.data, "quiet-replace.wav")
        slot = end - start
        n = int(slot * self.sr)
        tt = np.arange(n) / float(self.sr)
        sf.write(quiet, (0.03 * np.sin(2 * np.pi * 300.0 * tt)).astype(np.float32), self.sr)
        replaced = lyric_swap.replace_line_clip(0, quiet)
        voice, sr = sf.read(replaced["voice"])
        new_rms = _rms(_slice(voice, start, end, sr))
        self.assertLessEqual(abs(_db_delta(new_rms, orig_rms)), 3.0)
        mixed, _ = sf.read(replaced["final"])
        self.assertLessEqual(float(np.max(np.abs(mixed))), 10 ** (-1.0 / 20.0) + 1e-4)

    def test_regenerate_line_matches_original_level(self):
        self._run_rvc_swap()

        def louder_tts(text, **kwargs):
            dest = kwargs.get("out_path")
            seconds = 0.40
            n = int(self.sr * seconds)
            tt = np.arange(n) / float(self.sr)
            sf.write(dest, (0.05 * np.sin(2 * np.pi * 310.0 * tt)).astype(np.float32), self.sr)
            return dest

        with mock.patch("tts_clone.synthesize_line", side_effect=louder_tts):
            with mock.patch("rvc_engine.convert_voice", side_effect=self._attenuating_rvc):
                regenerated = lyric_swap.regenerate_line(
                    1,
                    "bb",
                    mode="Voz RVC de biblioteca",
                    rvc_model=self.model,
                )
        voice, sr = sf.read(regenerated["voice"])
        start, end = self.timings[1]
        new_rms = _rms(_slice(voice, start, end, sr))
        orig_rms = _rms(_slice(self.vocal_wave, start, end, sr))
        self.assertLessEqual(abs(_db_delta(new_rms, orig_rms)), 3.0)
        mixed, _ = sf.read(regenerated["final"])
        self.assertLessEqual(float(np.max(np.abs(mixed))), 10 ** (-1.0 / 20.0) + 1e-4)


class LyricJobUiTests(unittest.TestCase):
    def test_error_preserves_outputs(self):
        import app_jobs

        voice, final, archivo, status, _btn = app_jobs.lyric_job(
            None, None, None, "zero", None, None, "", "es", 0, 0, 0, 0, "wav"
        )
        self.assertIsNotNone(voice)
        self.assertIsNotNone(final)
        self.assertIsNotNone(archivo)
        text = status.get("value", status) if isinstance(status, dict) else str(status)
        self.assertTrue(text)


if __name__ == "__main__":
    unittest.main()
