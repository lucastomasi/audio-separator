import os
import tempfile
import unittest
from unittest import mock

import exports


class ExportsTests(unittest.TestCase):
    def test_unique_path_adds_index(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        first = os.path.join(tmp.name, "voz.wav")
        open(first, "w").close()
        second = exports.unique_path(tmp.name, "voz.wav")
        self.assertEqual(os.path.basename(second), "voz (2).wav")

    def test_unique_path_uses_basename_only(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        dest = exports.unique_path(tmp.name, "../secret.wav")
        self.assertEqual(os.path.dirname(dest), tmp.name)
        self.assertEqual(os.path.basename(dest), "secret.wav")

    def test_export_label_uses_song_and_role(self):
        self.assertEqual(exports.export_stem("/tmp/gradio/x/pibe-voz.wav"), "pibe-voz")
        self.assertEqual(exports.song_stem("/tmp/pibe-voz.wav"), "pibe-voz")
        self.assertEqual(exports.song_stem("/tmp/live-video.mp4"), "live-video")
        self.assertEqual(exports.recover_derived_song("pibe-voz"), "pibe")
        self.assertEqual(exports.recover_derived_song("pibe-voz-Palandri"), "pibe")
        self.assertEqual(
            exports.export_label("pibe", "voz", "Palandri"),
            "pibe-voz-Palandri",
        )
        self.assertEqual(
            exports.export_label("pibe", "unir"),
            "pibe-unir",
        )
        self.assertEqual(
            exports.export_stem({"orig_name": "El Pibe.mov", "path": "/tmp/hash"}),
            "El-Pibe",
        )

    def test_copy_to_downloads_only_exportable(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        allowed_root = os.path.join(tmp.name, "Trabajos")
        os.makedirs(allowed_root)
        src = os.path.join(allowed_root, "src.wav")
        with open(src, "wb") as handle:
            handle.write(b"abc")
        outside = os.path.join(tmp.name, "secret.wav")
        with open(outside, "wb") as handle:
            handle.write(b"no")
        dest_root = os.path.join(tmp.name, "out")
        with mock.patch.object(exports, "exports_dir", return_value=dest_root), mock.patch.object(
            exports, "_export_roots", return_value=[allowed_root, dest_root]
        ):
            directory, copied = exports.copy_to_downloads([src, outside], ["voz", "leak"])
        self.assertEqual(directory, dest_root)
        self.assertEqual(len(copied), 1)
        self.assertTrue(copied[0].endswith("voz.wav"))
        with open(copied[0], "rb") as handle:
            self.assertEqual(handle.read(), b"abc")

    def test_copy_to_downloads_uses_song_subfolder(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        allowed_root = os.path.join(tmp.name, "Trabajos")
        os.makedirs(allowed_root)
        src = os.path.join(allowed_root, "src.wav")
        with open(src, "wb") as handle:
            handle.write(b"abc")
        dest_root = os.path.join(tmp.name, "out")
        with mock.patch.object(exports, "exports_dir", return_value=dest_root), mock.patch.object(
            exports, "_export_roots", return_value=[allowed_root, dest_root]
        ):
            directory, copied = exports.copy_to_downloads(
                [src], ["pibe-voz"], song="pibe"
            )
        self.assertEqual(
            os.path.realpath(directory),
            os.path.realpath(os.path.join(dest_root, "pibe")),
        )
        self.assertEqual(len(copied), 1)
        self.assertEqual(os.path.basename(copied[0]), "pibe-voz.wav")
        self.assertTrue(os.path.isfile(copied[0]))

    def test_song_stem_keeps_original_video_suffix(self):
        self.assertEqual(exports.song_stem("tema-video.mp4"), "tema-video")
        self.assertEqual(exports.song_stem("tema-acordes.txt"), "tema-acordes")
        self.assertEqual(exports.recover_derived_song("tema-video"), "tema")
        self.assertEqual(exports.recover_derived_song("tema-acordes"), "tema")

    def test_pretty_path_and_saved_status(self):
        home = os.path.expanduser("~")
        folder = os.path.join(home, "Downloads", "Audio Separator", "Mi-Tema")
        self.assertEqual(
            exports.pretty_path(folder),
            "~/Downloads/Audio Separator/Mi-Tema",
        )
        note = exports.saved_status(folder, [os.path.join(folder, "Mi-Tema.mp4")])
        self.assertIn("~/Downloads/Audio Separator/Mi-Tema/", note)
        self.assertIn("Mi-Tema.mp4", note)

    def test_open_exports_dir_opens_song_folder_when_empty(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        song_dir = os.path.join(tmp.name, "Mi-Cancion")
        os.makedirs(song_dir)
        with mock.patch.object(exports, "exports_dir", return_value=tmp.name):
            with mock.patch.object(exports, "current_song_stem", return_value="Mi-Cancion"):
                with mock.patch.object(exports, "sys_platform_is_darwin", return_value=True):
                    with mock.patch("exports.subprocess.run") as run:
                        run.return_value = mock.Mock(returncode=0, stderr="", stdout="")
                        opened, revealed = exports.open_exports_dir()
        self.assertFalse(revealed)
        self.assertEqual(os.path.realpath(opened), os.path.realpath(song_dir))
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0], ["open", os.path.realpath(song_dir)])

    def test_open_exports_dir_reveals_file_on_macos(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        song_dir = os.path.join(tmp.name, "Mi-Cancion")
        os.makedirs(song_dir)
        video = os.path.join(song_dir, "Mi-Cancion.mp4")
        with open(video, "wb") as handle:
            handle.write(b"mp4")
        with mock.patch.object(exports, "exports_dir", return_value=tmp.name):
            with mock.patch.object(exports, "current_song_stem", return_value="Mi-Cancion"):
                with mock.patch.object(exports, "sys_platform_is_darwin", return_value=True):
                    with mock.patch(
                        "library.get_session_meta",
                        return_value={"last_video_path": video},
                    ):
                        with mock.patch("exports.subprocess.run") as run:
                            run.return_value = mock.Mock(
                                returncode=0, stderr="", stdout=""
                            )
                            opened, revealed = exports.open_exports_dir()
        self.assertTrue(revealed)
        self.assertEqual(os.path.realpath(opened), os.path.realpath(video))
        self.assertEqual(run.call_args.args[0][:2], ["open", "-R"])
        self.assertEqual(
            os.path.realpath(run.call_args.args[0][2]), os.path.realpath(video)
        )

    def test_open_exports_dir_falls_back_to_root(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with mock.patch.object(exports, "exports_dir", return_value=tmp.name):
            with mock.patch.object(exports, "current_song_stem", return_value="audio"):
                with mock.patch.object(exports, "sys_platform_is_darwin", return_value=True):
                    with mock.patch("exports.subprocess.run") as run:
                        run.return_value = mock.Mock(returncode=0, stderr="", stdout="")
                        opened, revealed = exports.open_exports_dir()
        self.assertFalse(revealed)
        self.assertEqual(os.path.realpath(opened), os.path.realpath(tmp.name))
        self.assertEqual(run.call_args.args[0], ["open", tmp.name])

    def test_open_exports_dir_checks_exit_code(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with mock.patch.object(exports, "exports_dir", return_value=tmp.name):
            with mock.patch.object(exports, "current_song_stem", return_value="otra"):
                with mock.patch.object(exports, "sys_platform_is_darwin", return_value=True):
                    with mock.patch("exports.subprocess.run") as run:
                        run.return_value = mock.Mock(returncode=1, stderr="no", stdout="")
                        with self.assertRaises(ValueError):
                            exports.open_exports_dir()


if __name__ == "__main__":
    unittest.main()
