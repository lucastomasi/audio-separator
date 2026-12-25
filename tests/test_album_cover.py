import os
import tempfile
import unittest
from unittest import mock

from album_cover import generate_cover


class CoverTests(unittest.TestCase):
    def test_writes_jpeg(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        dest = os.path.join(tmp.name, "c.jpg")
        path = generate_cover("Hola", "Artista", size=200, dest_path=dest)
        self.assertTrue(os.path.isfile(path))
        self.assertGreater(os.path.getsize(path), 100)

    def test_cover_job_reports_local_when_gemini_fails(self):
        from app_jobs import cover_job

        with mock.patch("gemini_cover.available", return_value=True):
            with mock.patch(
                "gemini_cover.generate_png", side_effect=RuntimeError("no")
            ):
                with mock.patch(
                    "album_cover.generate_cover", return_value="/tmp/local.jpg"
                ):
                    with mock.patch(
                        "album_cover.save_cover_with_audio",
                        return_value="/tmp/saved.jpg",
                    ):
                        saved, status = cover_job("T", "A", "/tmp/a.wav", True)
        self.assertEqual(saved, "/tmp/saved.jpg")

    def test_save_cover_writes_one_file_in_song_folder(self):
        from album_cover import save_cover_with_audio

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cover = os.path.join(tmp.name, "src.jpg")
        audio = os.path.join(tmp.name, "tema.wav")
        with open(cover, "wb") as handle:
            handle.write(b"jpeg-bytes")
        with open(audio, "wb") as handle:
            handle.write(b"wav")
        song_dir = os.path.join(tmp.name, "Tema")
        os.makedirs(song_dir)
        with mock.patch("album_cover.current_song_stem", return_value="Tema"):
            with mock.patch("album_cover.song_exports_dir", return_value=song_dir):
                saved = save_cover_with_audio(cover, audio)
        self.assertEqual(os.path.basename(saved), "Tema-portada.jpg")
        self.assertEqual(os.path.dirname(saved), song_dir)
        copies = [name for name in os.listdir(song_dir) if name.endswith(".jpg")]
        self.assertEqual(copies, ["Tema-portada.jpg"])


if __name__ == "__main__":
    unittest.main()
