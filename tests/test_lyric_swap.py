import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import soundfile as sf

import lyric_swap


def _wav(path, seconds=1.0, sr=44100, freq=196.0, silent_mid=False):
    n = int(sr * seconds)
    t = np.linspace(0, seconds, n, endpoint=False)
    wave = (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    if silent_mid:
        wave[n // 3 : 2 * n // 3] = 0
    sf.write(path, wave, sr)
    return path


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
