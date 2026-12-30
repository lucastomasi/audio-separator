import os
import tempfile
import unittest
import zipfile
from unittest import mock

import library


class VoiceLibraryAdminTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = os.path.join(self.tmp.name, "Voces")
        self.patch = mock.patch.multiple(
            library,
            ROOT=self.root,
            INDEX=os.path.join(self.root, "library.json"),
            PATHS={
                "uvr": os.path.join(self.root, "models", "uvr"),
                "rvc": os.path.join(self.root, "models", "rvc"),
                "rvc_voices": os.path.join(self.root, "models", "rvc_voices"),
                "voices": os.path.join(self.root, "voices"),
            },
        )
        self.patch.start()
        self.addCleanup(self.patch.stop)
        os.makedirs(self.root, exist_ok=True)

    def _pth(self, name="ana"):
        src = os.path.join(self.tmp.name, f"{name}.pth")
        with open(src, "wb") as handle:
            handle.write(b"pth-bytes")
        return library.place_voice_file(src, name)

    def test_rename_and_delete(self):
        path = self._pth("ana")
        renamed = library.rename_voice(path, "sofia")
        self.assertTrue(os.path.isfile(renamed))
        self.assertIn("sofia", renamed)
        names = [item["name"] for item in library.list_rvc_voices()]
        self.assertIn("sofia", names)
        library.delete_voice(renamed)
        names = [item["name"] for item in library.list_rvc_voices()]
        self.assertNotIn("sofia", names)

    def test_import_zip(self):
        archive = os.path.join(self.tmp.name, "pack.zip")
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("maria.pth", b"voice")
            zf.writestr("maria.index", b"idx")
        placed = library.import_voice_archive(archive)
        self.assertTrue(os.path.isfile(placed))
        self.assertTrue(library.find_index_for_model(placed))

    def test_import_zip_rejects_escape(self):
        archive = os.path.join(self.tmp.name, "bad.zip")
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("../escape.pth", b"nope")
        with self.assertRaises(ValueError):
            library.import_voice_archive(archive)

    def test_inspect_missing_is_safe(self):
        info = library.inspect_voice_model("/no/such.pth")
        self.assertIsNone(info["sr"])

    def test_url_rejects_non_http(self):
        with self.assertRaises(ValueError):
            library.import_voice_url("file:///tmp/a.pth")
