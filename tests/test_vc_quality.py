import os
import tempfile
import unittest

import numpy as np
import soundfile as sf

import train_quality
import vc_pitch
import vc_quality
import voice_presets


def _tone(path, seconds=1.0, sr=16000, freq=220.0, silent=False):
    n = int(sr * seconds)
    t = np.linspace(0, seconds, n, endpoint=False)
    wave = (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    if silent:
        wave[:] = 0
    sf.write(path, wave, sr)
    return path


class PitchTests(unittest.TestCase):
    def test_median_f0_near_tone(self):
        sr = 16000
        t = np.linspace(0, 1.0, sr, endpoint=False)
        wave = (0.3 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
        hz = vc_pitch.median_voiced_f0(wave, sr)
        self.assertGreater(hz, 180)
        self.assertLess(hz, 260)

    def test_suggest_pitch_shift_octave(self):
        self.assertEqual(vc_pitch.suggest_pitch_shift(110.0, 220.0), 12)
        self.assertEqual(vc_pitch.suggest_pitch_shift(220.0, 220.0), 0)

    def test_f0_rmse_zero_when_equal(self):
        f0 = np.array([0, 200, 210, 0], dtype=np.float32)
        self.assertAlmostEqual(vc_pitch.f0_rmse(f0, f0, 0), 0.0, places=5)


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_preview_clip_writes_wav(self):
        src = _tone(os.path.join(self.tmp.name, "src.wav"), seconds=2.0)
        dest = os.path.join(self.tmp.name, "prev.wav")
        out = vc_quality.extract_preview_clip(src, dest, seconds=0.5)
        self.assertTrue(os.path.isfile(out))
        wave, sr = sf.read(out)
        self.assertGreater(len(wave), 100)

    def test_post_process_and_metrics(self):
        src = _tone(os.path.join(self.tmp.name, "src.wav"), seconds=0.8, freq=196)
        conv = _tone(os.path.join(self.tmp.name, "conv.wav"), seconds=0.8, freq=200)
        dest = os.path.join(self.tmp.name, "polished.wav")
        vc_quality.post_process_vocal(conv, src, dest, enable=True)
        metrics = vc_quality.measure_conversion(src, dest, pitch=0, reference_path=src)
        self.assertIn("speaker_similarity", metrics)
        self.assertIn("f0_rmse_hz", metrics)
        self.assertIn("click_score", metrics)
        self.assertGreaterEqual(metrics["speaker_similarity"], 0.0)

    def test_formant_zero_is_identity_length(self):
        wave = np.sin(np.linspace(0, 20, 4000)).astype(np.float32) * 0.2
        out = vc_quality.formant_shift(wave, 16000, 0.0)
        self.assertEqual(out.shape, wave.shape)


class PresetTests(unittest.TestCase):
    def test_named_presets(self):
        natural = voice_presets.preset_values("Natural")
        fiel = voice_presets.preset_values("Fiel")
        creativo = voice_presets.preset_values("Creativo")
        self.assertEqual(natural["f0_method"], "hybrid")
        self.assertGreater(fiel["index_rate"], natural["index_rate"])
        self.assertGreater(creativo["index_rate"], fiel["index_rate"])

    def test_save_and_load_model_preset(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        model = os.path.join(tmp.name, "voz.pth")
        with open(model, "wb") as handle:
            handle.write(b"pth")
        voice_presets.save_model_preset(model, {"index_rate": 0.4})
        loaded = voice_presets.load_model_preset(model)
        self.assertEqual(loaded["index_rate"], 0.4)


class TrainQualityTests(unittest.TestCase):
    def test_presets_cpu(self):
        self.assertEqual(train_quality.train_preset("Rápido")["epochs"], 12)
        self.assertEqual(train_quality.train_preset("Calidad")["epochs"], 30)
        self.assertEqual(train_quality.train_preset("Máxima")["sample_rate"], 48000)

    def test_dataset_report_minutes(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = _tone(os.path.join(tmp.name, "a.wav"), seconds=2.0, sr=16000)
        report = train_quality.dataset_report([path])
        self.assertGreater(report["usable_seconds"], 1.5)
        text = train_quality.format_report(report)
        self.assertIn("min útiles", text)

    def test_rejects_silence(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = _tone(os.path.join(tmp.name, "mute.wav"), seconds=1.0, silent=True)
        stats = train_quality.clip_stats(path)
        self.assertFalse(train_quality.is_usable_clip(stats))

    def test_parse_best_checkpoint(self):
        log = (
            "voz | epoch=10 | step=100 | lowest_value=12.5 (epoch 8 and step 80)\n"
            "Lowest generator loss: 11.2 at epoch 8, step 80\n"
        )
        best = train_quality.parse_best_checkpoint(log)
        self.assertEqual(best["epoch"], 8)
        picked = train_quality.pick_weight_for_epoch(
            ["voz_5e_50s.pth", "voz_8e_80s.pth", "voz_10e_100s.pth"],
            8,
            80,
        )
        self.assertTrue(picked.endswith("voz_8e_80s.pth"))
        warn = train_quality.overtraining_warning(log + "epoch=20\n", best)
        self.assertIn("sobreentrenar", warn)


class SplitCrossfadeTests(unittest.TestCase):
    def test_merge_source_crossfades(self):
        path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "third_party",
            "vc",
            "rvc",
            "lib",
            "tools",
            "split_audio.py",
        )
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        self.assertIn("CROSSFADE_MS", text)
        self.assertIn("OVERLAP_MS", text)
        self.assertIn("_crossfade", text)
        pipeline = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "third_party",
            "vc",
            "rvc",
            "infer",
            "pipeline.py",
        )
        with open(pipeline, encoding="utf-8") as handle:
            src = handle.read()
        self.assertIn('f0_method in ("hybrid", "rmvpe+fcpe", "median")', src)


if __name__ == "__main__":
    unittest.main()
