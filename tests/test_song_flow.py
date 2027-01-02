"""Song identity, persistence, error preservation, and writable work dirs."""
import os
import tempfile
import unittest
from unittest import mock

import app_jobs
import occupancy
import uvr_runtime


class ErrorPreserveTests(unittest.TestCase):
    def test_clip_error_keeps_audio(self):
        with mock.patch("youtube_lib.clip_audio", side_effect=ValueError("No entendí el tiempo. Usá m:ss, h:mm:ss o segundos (ej. 0:15 o 75).")):
            audio, status, _unlock = app_jobs.clip_for_clone("/tmp/a.wav", "abc", "0:10")
        self.assertTrue(isinstance(audio, dict) or getattr(audio, "get", None))
        self.assertNotEqual(audio, None)
        text = status.get("value", status) if isinstance(status, dict) else str(status)
        self.assertIn("m:ss", str(text))

    def test_youtube_error_keeps_audio(self):
        with mock.patch("youtube_lib.probe_youtube", side_effect=ValueError("Pega un enlace de YouTube.")):
            aud, video, _run, status, _btn, _chords, _hint, _files = (
                app_jobs.audio_downloader("nope")
            )
        self.assertIsNotNone(aud)
        self.assertIsNotNone(video)

    def test_convert_error_keeps_outputs(self):
        audio, remix, status, _btn = app_jobs.rvc_job(None, None)
        self.assertIsNotNone(audio)
        self.assertIsNotNone(remix)
        self.assertIn("Falta", str(status))

    def test_remix_error_keeps_outputs(self):
        audio, archivo, status, _btn = app_jobs.remix_job(
            None, None, 0, False, 0, 0, "WAV"
        )
        self.assertIsNotNone(audio)
        self.assertIsNotNone(archivo)

    def test_install_keeps_loaded_song(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        song = os.path.join(tmp.name, "mia.wav")
        with open(song, "wb") as handle:
            handle.write(b"wav")
        with mock.patch(
            "install_rvc_assets.install_first_time_assets", return_value=["x"]
        ):
            with mock.patch("rvc_engine.ensure_vc_engine"):
                with mock.patch("rvc_engine.sync_support_into_applio"):
                    with mock.patch("rvc_deps.ensure_for_install"):
                        with mock.patch(
                            "install_rvc_assets.missing_first_install_assets",
                            return_value=[],
                        ):
                            with mock.patch(
                                "app_jobs.load_demo_bundle",
                                side_effect=AssertionError("no pisa"),
                            ):
                                with mock.patch(
                                    "app_jobs.refresh_library_ui", return_value="rvc"
                                ):
                                    out = app_jobs.install_rvc_job(song)
        self.assertEqual(out[2], song)

    def test_install_incomplete_does_not_clear_audio(self):
        with mock.patch(
            "install_rvc_assets.install_first_time_assets", return_value=[]
        ):
            with mock.patch("rvc_engine.ensure_vc_engine"):
                with mock.patch("rvc_engine.sync_support_into_applio"):
                    with mock.patch("rvc_deps.ensure_for_install"):
                        with mock.patch(
                            "install_rvc_assets.missing_first_install_assets",
                            return_value=["rmvpe.pt"],
                        ):
                            out = app_jobs.install_rvc_job("/tmp/mia.wav")
        self.assertIsNotNone(out[2])
        self.assertNotEqual(out[2], None)


class PersistAndIdentityTests(unittest.TestCase):
    def test_upload_copies_into_downloads_and_sets_session(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        src = os.path.join(tmp.name, "Mi Cancion.wav")
        with open(src, "wb") as handle:
            handle.write(b"wav")
        downloads = os.path.join(tmp.name, "downloads")
        os.makedirs(downloads)
        saved = {}

        def fake_meta(**fields):
            saved.update(fields)
            return fields

        with mock.patch("youtube_lib.downloads_dir", return_value=downloads):
            with mock.patch("library.get_session_meta", return_value={}):
                with mock.patch("library.set_session_meta", side_effect=fake_meta):
                    path, *_rest = app_jobs.on_audio_ready(
                        {"path": src, "orig_name": "Mi Cancion.wav"}
                    )
        self.assertTrue(os.path.isfile(path))
        self.assertTrue(path.startswith(downloads))
        self.assertEqual(saved.get("last_song_stem"), "Mi-Cancion")
        self.assertEqual(saved.get("clip_start"), 0)
        self.assertIsNone(saved.get("last_youtube_id"))

    def test_persist_reuses_same_bytes_instead_of_chaining_subido(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        downloads = os.path.join(tmp.name, "downloads")
        os.makedirs(downloads)
        original = os.path.join(downloads, "tema.wav")
        with open(original, "wb") as handle:
            handle.write(b"same-bytes")
        incoming = os.path.join(tmp.name, "tema.wav")
        with open(incoming, "wb") as handle:
            handle.write(b"same-bytes")
        with mock.patch("youtube_lib.downloads_dir", return_value=downloads):
            saved = app_jobs.persist_audio_file(incoming, orig_name="tema-subido.wav")
        self.assertEqual(os.path.realpath(saved), os.path.realpath(original))
        self.assertFalse(
            any(name.startswith("tema-subido") for name in os.listdir(downloads))
        )

    def test_reset_sets_boot_empty(self):
        saved = {}

        def fake_meta(**fields):
            saved.update(fields)
            return fields

        with mock.patch("library.set_session_meta", side_effect=fake_meta):
            with mock.patch("app_jobs.cleanup_work_temps"):
                app_jobs.reset_job()
        self.assertTrue(saved.get("boot_empty"))
        self.assertIsNone(saved.get("last_audio_path"))
        self.assertIsNone(saved.get("last_video_path"))


class WritableDirTests(unittest.TestCase):
    def test_remix_writes_under_data_dir(self):
        import inspect

        src = inspect.getsource(app_jobs.remix_job)
        self.assertIn("data_dir()", src)
        self.assertNotIn('os.path.dirname(os.path.abspath(__file__)), "remix_output"', src)

    def test_uvr_models_dir_is_writable_data(self):
        import install_rvc_assets

        path = str(install_rvc_assets.uvr_models_dir())
        self.assertIn("mdx_models", path)
        self.assertNotEqual(
            os.path.realpath(path),
            os.path.realpath(install_rvc_assets.package_uvr_models_dir()),
        )

    def test_save_audio_fallback_writes_wav(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        dest = os.path.join(tmp.name, "voz_converted.mp3")
        audio = __import__("numpy").zeros(32, dtype="float32")
        with mock.patch.object(uvr_runtime.sf, "write", side_effect=[OSError("no mp3"), None]) as writer:
            # first write fails, fallback writes wav
            def write_side(path, data, sr, format=None):
                if str(path).endswith(".mp3"):
                    raise OSError("no mp3")
                with open(path, "wb") as handle:
                    handle.write(b"RIFF")

            writer.side_effect = write_side
            out = uvr_runtime.save_audio(audio, 44100, dest, "mp3")
        self.assertTrue(out.endswith(".wav"))
        self.assertTrue(os.path.isfile(out))


class TrainLockOrderTests(unittest.TestCase):
    def test_train_voice_acquires_before_supervisor(self):
        import inspect
        import rvc_train

        src = inspect.getsource(rvc_train.train_voice)
        self.assertLess(src.index("occupancy.acquire"), src.index("spawn_supervisor"))
        self.assertIn("adopt", src)


if __name__ == "__main__":
    unittest.main()
