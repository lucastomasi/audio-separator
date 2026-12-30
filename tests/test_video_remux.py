import os
import tempfile
import unittest
from unittest import mock

from video_remux import remux_audio, remux_audio_onto_video


class RemuxTests(unittest.TestCase):
    def test_missing_files(self):
        with self.assertRaises(ValueError):
            remux_audio_onto_video("/no.mp4", "/no.wav", "/out.mp4")

    def test_ffmpeg_command(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        video = os.path.join(tmp.name, "v.mp4")
        audio = os.path.join(tmp.name, "a.wav")
        out = os.path.join(tmp.name, "out.mp4")
        for path in (video, audio):
            with open(path, "wb") as handle:
                handle.write(b"x")

        def fake_run(cmd, capture_output=True):
            self.assertIn("-c:v", cmd)
            self.assertEqual(cmd[cmd.index("-c:v") + 1], "copy")
            self.assertIn("320k", cmd)
            with open(cmd[-1], "wb") as handle:
                handle.write(b"mp4")
            return mock.Mock(returncode=0, stderr=b"")

        with mock.patch("video_remux.ffmpeg_binary", return_value="ffmpeg"):
            with mock.patch(
                "youtube_lib.probe_video_codecs", return_value=("h264", "aac", "mp4")
            ):
                with mock.patch("video_remux.subprocess.run", side_effect=fake_run):
                    path = remux_audio_onto_video(video, audio, out)
        self.assertTrue(os.path.isfile(path))

    def test_non_h264_transcodes_for_quicktime(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        video = os.path.join(tmp.name, "v.webm")
        audio = os.path.join(tmp.name, "a.wav")
        out = os.path.join(tmp.name, "out.mp4")
        for path in (video, audio):
            with open(path, "wb") as handle:
                handle.write(b"x")

        def fake_run(cmd, capture_output=True):
            self.assertEqual(cmd[cmd.index("-c:v") + 1], "libx264")
            self.assertIn("yuv420p", cmd)
            with open(cmd[-1], "wb") as handle:
                handle.write(b"mp4")
            return mock.Mock(returncode=0, stderr=b"")

        with mock.patch("video_remux.ffmpeg_binary", return_value="ffmpeg"):
            with mock.patch(
                "youtube_lib.probe_video_codecs", return_value=("vp9", "opus", "webm")
            ):
                with mock.patch("video_remux.subprocess.run", side_effect=fake_run):
                    path = remux_audio_onto_video(video, audio, out)
        self.assertTrue(os.path.isfile(path))

    def test_clip_start_seeks_video_only(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        video = os.path.join(tmp.name, "v.mp4")
        audio = os.path.join(tmp.name, "a.wav")
        out = os.path.join(tmp.name, "out.mp4")
        for path in (video, audio):
            with open(path, "wb") as handle:
                handle.write(b"x")
        seen = {}

        def fake_run(cmd, capture_output=True):
            seen["cmd"] = cmd
            with open(cmd[-1], "wb") as handle:
                handle.write(b"mp4")
            return mock.Mock(returncode=0, stderr=b"")

        with mock.patch("video_remux.ffmpeg_binary", return_value="ffmpeg"):
            with mock.patch(
                "youtube_lib.probe_video_codecs", return_value=("h264", "aac", "mp4")
            ):
                with mock.patch("video_remux.subprocess.run", side_effect=fake_run):
                    remux_audio_onto_video(video, audio, out, clip_start=12.5)
        self.assertEqual(seen["cmd"][seen["cmd"].index("-ss") + 1], "12.5")
        self.assertLess(seen["cmd"].index("-ss"), seen["cmd"].index("-i"))

    def test_still_image_loops_until_audio_ends(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        image = os.path.join(tmp.name, "cover.png")
        audio = os.path.join(tmp.name, "a.wav")
        out = os.path.join(tmp.name, "out.mp4")
        for path in (image, audio):
            with open(path, "wb") as handle:
                handle.write(b"x")

        def fake_run(cmd, capture_output=True):
            self.assertEqual(cmd[cmd.index("-loop") + 1], "1")
            self.assertEqual(cmd[cmd.index("-c:v") + 1], "libx264")
            self.assertIn("-shortest", cmd)
            self.assertNotIn("copy", cmd)
            with open(cmd[-1], "wb") as handle:
                handle.write(b"mp4")
            return mock.Mock(returncode=0, stderr=b"")

        with mock.patch("video_remux.ffmpeg_binary", return_value="ffmpeg"):
            with mock.patch("video_remux.subprocess.run", side_effect=fake_run):
                path = remux_audio(image, audio, out)
        self.assertTrue(os.path.isfile(path))
        self.assertEqual(path, os.path.abspath(out))


if __name__ == "__main__":
    unittest.main()
