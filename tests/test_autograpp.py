"""Autograpp hashes locally and never sends file bytes."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import autograpp


class AutograppHashTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.patch = mock.patch("app_env.data_dir", return_value=self.tmp.name)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_file_hash_matches_known_vector(self):
        path = os.path.join(self.tmp.name, "obra.wav")
        Path(path).write_bytes(b"abc")
        self.assertEqual(
            autograpp.file_sha256(path),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        )

    def test_register_without_key_asks_for_settings(self):
        path = os.path.join(self.tmp.name, "obra.wav")
        Path(path).write_bytes(b"song")
        with self.assertRaises(ValueError) as ctx:
            autograpp.register_file(path, open_browser=False)
        self.assertIn("Ajustes", str(ctx.exception))

    def test_register_sends_hash_not_bytes(self):
        path = os.path.join(self.tmp.name, "cancion.wav")
        Path(path).write_bytes(b"local-song-bytes")
        autograpp.save_settings(api_key="agr_test_key")
        seen = []

        def fake_mcp(method, params=None, token=None):
            seen.append((method, params, token))
            if method == "initialize":
                return {"ok": True}
            return {
                "structuredContent": {
                    "url": "https://autogr.app/sellar/confirmar/demo",
                    "sha256": autograpp.file_sha256(path),
                }
            }

        with mock.patch.object(autograpp, "_mcp", side_effect=fake_mcp):
            result = autograpp.register_file(
                path, titulo="Mi canción", open_browser=False
            )
        self.assertEqual(result["sha256"], autograpp.file_sha256(path))
        self.assertIn("autogr.app/sellar/confirmar", result["url"])
        dumped = json.dumps(seen)
        self.assertNotIn("local-song-bytes", dumped)
        call = [item for item in seen if item[0] == "tools/call"][0]
        args = call[1]["arguments"]
        self.assertEqual(args["sha256"], result["sha256"])
        self.assertEqual(args["tipo"], "audio")
        self.assertNotIn("archivo", args)
        self.assertEqual(call[2], "agr_test_key")

    def test_status_file_mode_and_redact(self):
        autograpp.save_settings(api_key="agr_secret")
        path = Path(autograpp.settings_path())
        self.assertEqual(oct(path.stat().st_mode & 0o777), "0o600")
        self.assertNotIn("agr_secret", autograpp._redact("clave agr_secret mala"))
