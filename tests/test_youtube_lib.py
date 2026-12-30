import os
import tempfile
import unittest
from unittest import mock

from youtube_lib import (
    clip_audio,
    download_audio,
    download_media,
    download_video,
    ensure_quicktime_mp4,
    extract_audio_from_media,
    extract_youtube_id,
    ffmpeg_binary,
    identity_line,
    parse_seconds,
    probe_youtube,
    ydl_options,
    ydl_video_options,
)


class YoutubeIdTests(unittest.TestCase):
    def test_watch_and_short_urls(self):
        self.assertEqual(
            extract_youtube_id("https://www.youtube.com/watch?v=jNQXAC9IVRw"),
            "jNQXAC9IVRw",
        )
        self.assertEqual(extract_youtube_id("https://youtu.be/jNQXAC9IVRw"), "jNQXAC9IVRw")
        self.assertEqual(
            extract_youtube_id("www.youtube.com/watch?v=jNQXAC9IVRw"),
            "jNQXAC9IVRw",
        )

    def test_empty(self):
        self.assertIsNone(extract_youtube_id(""))
        self.assertIsNone(extract_youtube_id(None))

    def test_dns_failure_is_spanish(self):
        from youtube_lib import raise_youtube_failure

        with self.assertRaises(ValueError) as ctx:
            raise_youtube_failure(
                OSError("Failed to resolve 'www.youtube.com'"),
                "No pude leer canal, título e id de YouTube.",
            )
        self.assertIn("conexión", str(ctx.exception).lower())
        self.assertNotIn("youtube.com", str(ctx.exception))


class ParseSecondsTests(unittest.TestCase):
    def test_mm_ss_and_number(self):
        self.assertEqual(parse_seconds("0:15"), 15)
        self.assertEqual(parse_seconds("1:02"), 62)
        self.assertEqual(parse_seconds(25), 25)
        self.assertIsNone(parse_seconds(""))

    def test_clip_requires_times(self):
        tmp = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
        tmp.write(b"x")
        tmp.close()
        self.addCleanup(lambda: os.remove(tmp.name))
        with self.assertRaises(ValueError):
            clip_audio(tmp.name, None, None)

    def test_clip_calls_ffmpeg(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        src = os.path.join(tmp.name, "song.mp3")
        with open(src, "wb") as handle:
            handle.write(b"abc")

        def fake_run(cmd, capture_output=True, text=True):
            dest = cmd[-1]
            with open(dest, "wb") as handle:
                handle.write(b"clip")
            return mock.Mock(returncode=0, stderr="")

        with mock.patch("youtube_lib.ffmpeg_binary", return_value="ffmpeg"):
            with mock.patch("youtube_lib.subprocess.run", side_effect=fake_run):
                path = clip_audio(src, "0:10", "0:20", directory=tmp.name)
        self.assertTrue(path.endswith("song.wav"))
        self.assertTrue(os.path.isfile(path))

    def test_clip_keeps_original_layout(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        src = os.path.join(tmp.name, "song.wav")
        with open(src, "wb") as handle:
            handle.write(b"abc")
        seen = {}

        def fake_run(cmd, capture_output=True, text=True):
            seen["cmd"] = cmd
            dest = cmd[-1]
            with open(dest, "wb") as handle:
                handle.write(b"clip")
            return mock.Mock(returncode=0, stderr="")

        with mock.patch("youtube_lib.ffmpeg_binary", return_value="ffmpeg"):
            with mock.patch(
                "youtube_lib._source_audio_layout", return_value=(2, 48000)
            ):
                with mock.patch("youtube_lib.subprocess.run", side_effect=fake_run):
                    clip_audio(src, "0:10", "0:20", directory=tmp.name)
        self.assertIn("-ac", seen["cmd"])
        self.assertEqual(seen["cmd"][seen["cmd"].index("-ac") + 1], "2")
        self.assertEqual(seen["cmd"][seen["cmd"].index("-ar") + 1], "48000")
        self.assertNotIn("24000", seen["cmd"])

    def test_parse_seconds_invalid_is_spanish(self):
        with self.assertRaises(ValueError) as ctx:
            parse_seconds("abc")
        self.assertIn("m:ss", str(ctx.exception))
        self.assertNotIn("could not convert", str(ctx.exception))

    def test_extract_audio_from_video(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        src = os.path.join(tmp.name, "clip.mp4")
        dest = os.path.join(tmp.name, "clip.wav")
        with open(src, "wb") as handle:
            handle.write(b"mp4")

        def fake_run(cmd, capture_output=True):
            with open(cmd[-1], "wb") as handle:
                handle.write(b"RIFF")
            return mock.Mock(returncode=0)

        with mock.patch("youtube_lib.ffmpeg_binary", return_value="ffmpeg"):
            with mock.patch("youtube_lib.subprocess.run", side_effect=fake_run):
                path = extract_audio_from_media(src, dest)
        self.assertEqual(path, os.path.abspath(dest))
        self.assertTrue(os.path.isfile(path))


class DownloadAudioTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_empty_url(self):
        with self.assertRaises(ValueError):
            download_audio("  ", directory=self.dir)

    def test_rejects_non_youtube_url(self):
        with mock.patch("yt_dlp.YoutubeDL") as ydl:
            with self.assertRaises(ValueError) as ctx:
                download_audio("https://example.com/secret.wav", directory=self.dir)
        self.assertIn("YouTube", str(ctx.exception))
        ydl.assert_not_called()

    def test_rejects_foreign_host_with_youtube_id(self):
        with mock.patch("yt_dlp.YoutubeDL") as ydl:
            with self.assertRaises(ValueError) as ctx:
                download_audio(
                    "https://example.com/watch?v=abcdefghijk", directory=self.dir
                )
        self.assertIn("YouTube", str(ctx.exception))
        ydl.assert_not_called()

    def test_probe_rejects_foreign_host_with_id(self):
        with mock.patch("yt_dlp.YoutubeDL") as ydl:
            with self.assertRaises(ValueError):
                probe_youtube("https://example.com/watch?v=abcdefghijk")
        ydl.assert_not_called()

    def test_bot_check_error_is_spanish(self):
        class FakeYDL:
            def __init__(self, opts):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def extract_info(self, url, download=True):
                raise RuntimeError("Sign in to confirm you're not a bot")

        with mock.patch("yt_dlp.YoutubeDL", FakeYDL):
            with self.assertRaises(ValueError) as ctx:
                download_audio("https://youtu.be/abcdefghijk", directory=self.dir)
        self.assertIn("bot", str(ctx.exception).lower())
        self.assertNotIn("metadata", str(ctx.exception).lower())

    def test_skips_redownload_if_wav_exists(self):
        path = os.path.join(self.dir, "jNQXAC9IVRw.wav")
        with open(path, "wb") as handle:
            handle.write(b"fake-audio")
        with mock.patch("yt_dlp.YoutubeDL") as ydl_cls:
            result, reused, note = download_audio(
                "https://youtu.be/jNQXAC9IVRw", directory=self.dir
            )
        self.assertTrue(reused)
        self.assertIsNone(note)
        self.assertEqual(result, os.path.abspath(path))
        ydl_cls.assert_not_called()

    def test_download_writes_wav(self):
        video_id = "abcdefghijk"

        class FakeYDL:
            def __init__(self, opts):
                self.opts = opts

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def extract_info(self, url, download=True):
                dest = os.path.join(self.dir, f"{video_id}.wav")
                with open(dest, "wb") as handle:
                    handle.write(b"RIFF" + b"\x00" * 12 + b"WAVEfmt ")
                return {"id": video_id, "ext": "wav"}

        FakeYDL.dir = self.dir

        with mock.patch("yt_dlp.YoutubeDL", FakeYDL):
            path, reused, note = download_audio(
                "https://youtu.be/abcdefghijk", directory=self.dir
            )
        self.assertFalse(reused)
        self.assertIsNone(note)
        self.assertTrue(path.endswith(".wav"))
        self.assertTrue(os.path.isfile(path))

    def test_probe_does_not_download(self):
        seen = {}

        class FakeYDL:
            def __init__(self, opts):
                seen["opts"] = opts

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def extract_info(self, url, download=True):
                seen["download"] = download
                seen["url"] = url
                return {
                    "id": "abcdefghijk",
                    "channel": "DotDager",
                    "title": "CFK ERA DE DERECHA",
                }

        with mock.patch("yt_dlp.YoutubeDL", FakeYDL):
            ident = probe_youtube("https://youtu.be/abcdefghijk")
        self.assertEqual(seen["url"], "https://www.youtube.com/watch?v=abcdefghijk")
        self.assertFalse(seen["download"])
        self.assertEqual(ident["channel"], "DotDager")
        self.assertEqual(ident["title"], "CFK ERA DE DERECHA")
        self.assertEqual(ident["id"], "abcdefghijk")
        self.assertEqual(
            identity_line(ident["channel"], ident["title"], ident["id"]),
            "DotDager — CFK ERA DE DERECHA (abcdefghijk)",
        )

    def test_ffmpeg_binary_falls_back_to_imageio(self):
        fake = "/tmp/imageio-ffmpeg-bin"
        imageio = mock.Mock()
        imageio.get_ffmpeg_exe.return_value = fake
        with mock.patch("youtube_lib.shutil.which", return_value=None):
            with mock.patch(
                "youtube_lib.os.path.isfile", side_effect=lambda p: p == fake
            ):
                with mock.patch.dict("sys.modules", {"imageio_ffmpeg": imageio}):
                    self.assertEqual(ffmpeg_binary(), fake)

    def test_options_are_audio_only(self):
        opts = ydl_options(self.dir)
        self.assertIn("bestaudio", opts["format"])
        self.assertTrue(opts["noplaylist"])
        self.assertEqual(opts["postprocessors"][0]["preferredcodec"], "wav")
        self.assertEqual(opts.get("concurrent_fragment_downloads"), 4)


def _write_tiny_mp4(path, *, video_codec="libx264", audio_codec="aac"):
    ffmpeg = ffmpeg_binary() or "ffmpeg"
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=64x64:d=0.2",
        "-f",
        "lavfi",
        "-i",
        "sine=f=440:d=0.2",
        "-c:v",
        video_codec,
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        audio_codec,
        "-shortest",
        path,
    ]
    import subprocess

    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not os.path.isfile(path):
        raise unittest.SkipTest("ffmpeg no pudo crear el MP4 de prueba")
    return path


class DownloadVideoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_video_options_prefer_mp4_and_merge(self):
        opts = ydl_video_options(self.dir)
        self.assertIn("bv*", opts["format"])
        self.assertIn("mp4", opts["format"])
        self.assertEqual(opts["merge_output_format"], "mp4")
        self.assertTrue(opts["noplaylist"])

    def test_download_video_writes_playable_mp4(self):
        video_id = "abcdefghijk"
        source = os.path.join(self.dir, "source.mp4")
        _write_tiny_mp4(source)

        class FakeYDL:
            def __init__(self, opts):
                self.opts = opts

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def extract_info(self, url, download=True):
                dest = os.path.join(self.dir, f"{video_id}.mp4")
                with open(source, "rb") as src, open(dest, "wb") as out:
                    out.write(src.read())
                return {"id": video_id, "ext": "mp4"}

        FakeYDL.dir = self.dir
        with mock.patch("yt_dlp.YoutubeDL", FakeYDL):
            path, reused = download_video(
                "https://youtu.be/abcdefghijk", directory=self.dir
            )
        self.assertFalse(reused)
        self.assertTrue(path.endswith(".mp4"))
        self.assertTrue(os.path.isfile(path))
        self.assertGreater(os.path.getsize(path), 0)

    def test_download_video_error_is_spanish(self):
        class FakeYDL:
            def __init__(self, opts):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def extract_info(self, url, download=True):
                raise RuntimeError("ffmpeg not found")

        with mock.patch("yt_dlp.YoutubeDL", FakeYDL):
            with self.assertRaises(ValueError) as ctx:
                download_video("https://youtu.be/abcdefghijk", directory=self.dir)
        text = str(ctx.exception).lower()
        self.assertTrue("ffmpeg" in text or "video" in text)
        self.assertNotIn("traceback", text)

    def test_ensure_quicktime_transcodes_incompatible_video(self):
        src = os.path.join(self.dir, "clip.mp4")
        dest = os.path.join(self.dir, "ready.mp4")
        try:
            _write_tiny_mp4(src, video_codec="mpeg4", audio_codec="aac")
        except unittest.SkipTest:
            raise
        out = ensure_quicktime_mp4(src, dest)
        self.assertEqual(out, os.path.abspath(dest))
        self.assertTrue(os.path.isfile(dest))
        self.assertGreater(os.path.getsize(dest), 0)

    def test_download_media_with_video_does_not_swallow_errors(self):
        wav = os.path.join(self.dir, "abcdefghijk.wav")
        with open(wav, "wb") as handle:
            handle.write(b"RIFF" + b"\x00" * 12 + b"WAVEfmt ")
        with mock.patch(
            "youtube_lib.download_video",
            side_effect=ValueError("No se pudo descargar el video de YouTube."),
        ):
            with self.assertRaises(ValueError) as ctx:
                download_media(
                    "https://youtu.be/abcdefghijk",
                    with_video=True,
                    directory=self.dir,
                )
        self.assertIn("video", str(ctx.exception).lower())


class YoutubeExportJobTests(unittest.TestCase):
    def test_audio_downloader_exports_titled_files_and_visible_path(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        downloads = os.path.join(tmp.name, "downloads")
        exports_root = os.path.join(tmp.name, "Audio Separator")
        os.makedirs(downloads)
        os.makedirs(exports_root)
        wav = os.path.join(downloads, "abcdefghijk.wav")
        mp4 = os.path.join(downloads, "abcdefghijk.mp4")
        with open(wav, "wb") as handle:
            handle.write(b"RIFF")
        with open(mp4, "wb") as handle:
            handle.write(b"mp4-bytes")

        import app_jobs
        import exports

        with mock.patch.object(exports, "exports_dir", return_value=exports_root):
            with mock.patch.object(
                exports, "_export_roots", return_value=[downloads, exports_root]
            ):
                with mock.patch(
                    "youtube_lib.probe_youtube",
                    return_value={
                        "channel": "Canal",
                        "title": "Mi Cancion",
                        "id": "abcdefghijk",
                        "note": None,
                    },
                ):
                    with mock.patch(
                        "youtube_lib.download_media",
                        return_value=(wav, None, False, None),
                    ):
                        with mock.patch(
                            "youtube_lib.download_video",
                            return_value=(mp4, False),
                        ):
                            with mock.patch("library.set_session_meta"):
                                result = app_jobs.audio_downloader(
                                    "https://youtu.be/abcdefghijk",
                                    with_video=True,
                                )
        audio_out, video_out, _run, status, _btn, _chords, hint, files = result
        song_dir = os.path.join(exports_root, "Mi-Cancion")
        self.assertTrue(os.path.isdir(song_dir))
        self.assertTrue(os.path.realpath(audio_out).startswith(os.path.realpath(song_dir)))
        self.assertTrue(str(video_out).endswith(".mp4"))
        self.assertTrue(os.path.basename(audio_out).startswith("Mi-Cancion"))
        self.assertTrue(os.path.basename(video_out).startswith("Mi-Cancion"))
        text = status["value"] if isinstance(status, dict) else str(status)
        self.assertIn("Guardado en", text)
        self.assertIn("Mi-Cancion", hint)
        self.assertTrue(files)
        self.assertIn("Mi-Cancion.mp4", " ".join(os.path.basename(p) for p in files))

    def test_audio_downloader_video_error_keeps_audio_and_explains(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        wav = os.path.join(tmp.name, "abcdefghijk.wav")
        with open(wav, "wb") as handle:
            handle.write(b"RIFF")
        import app_jobs

        with mock.patch(
            "youtube_lib.probe_youtube",
            return_value={
                "channel": "Canal",
                "title": "Tema",
                "id": "abcdefghijk",
                "note": None,
            },
        ):
            with mock.patch(
                "youtube_lib.download_media",
                return_value=(wav, None, False, None),
            ):
                with mock.patch(
                    "youtube_lib.download_video",
                    side_effect=ValueError(
                        "ffmpeg no pudo armar el MP4 del video."
                    ),
                ):
                    with mock.patch(
                        "app_jobs.export_youtube_files",
                        return_value=(tmp.name, [wav], wav, None),
                    ):
                        with mock.patch("library.set_session_meta"):
                            result = app_jobs.audio_downloader(
                                "https://youtu.be/abcdefghijk",
                                with_video=True,
                            )
        self.assertEqual(result[0], wav)
        self.assertIsNone(result[1])
        status = result[3]
        text = status["value"] if isinstance(status, dict) else str(status)
        self.assertIn("ffmpeg no pudo armar el MP4 del video.", text)
        self.assertIn("is-error", status.get("elem_classes") or [])

    def test_on_audio_ready_keeps_status_when_song_is_unchanged(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        wav = os.path.join(tmp.name, "tema.wav")
        with open(wav, "wb") as handle:
            handle.write(b"RIFF")
        import app_jobs

        with mock.patch(
            "library.get_session_meta",
            return_value={"last_audio_path": wav},
        ):
            path, _run, status, _chords, video, remux = app_jobs.on_audio_ready(wav)
        self.assertIsInstance(path, dict)
        self.assertIsInstance(status, dict)
        self.assertNotEqual(status.get("value"), "Audio listo. Elegí qué extraer y pulsá Separar.")
        self.assertIsInstance(video, dict)
        self.assertIsInstance(remux, dict)


if __name__ == "__main__":
    unittest.main()
