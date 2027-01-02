"""Standalone packaging: DMG, signing fallback, license stays in Application Support."""
import os
import stat
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class PackagingScriptTests(unittest.TestCase):
    def test_sign_script_supports_developer_id_and_adhoc(self):
        path = ROOT / "scripts" / "sign_macos.sh"
        text = path.read_text(encoding="utf-8")
        self.assertTrue(path.stat().st_mode & stat.S_IXUSR)
        self.assertIn("AUDIO_SEPARATOR_SIGN_IDENTITY", text)
        self.assertIn("DEVELOPER_ID_APPLICATION", text)
        self.assertIn("--sign -", text)
        self.assertIn("notarytool submit", text)
        self.assertIn("stapler staple", text)
        self.assertIn("AUDIO_SEPARATOR_NOTARY_PROFILE", text)

    def test_standalone_builds_dmg_and_keeps_intel_pins(self):
        text = (ROOT / "scripts" / "build_standalone.sh").read_text(encoding="utf-8")
        self.assertIn("hdiutil create", text)
        self.assertIn("Applications", text)
        self.assertIn("2.0.0", text)
        req = (ROOT / "requirements-macos.txt").read_text(encoding="utf-8")
        self.assertIn("torch==2.2.2", req)
        self.assertIn("cryptography", req)

    def test_updater_does_not_touch_user_license_dir(self):
        text = (ROOT / "app_updater.py").read_text(encoding="utf-8")
        self.assertIn("mdx_models/", text)
        self.assertIn("library/", text)
        self.assertIn("venv/", text)
        self.assertIn("venv-vc/", text)
        standalone = (ROOT / "scripts" / "build_standalone.sh").read_text(encoding="utf-8")
        self.assertIn("ensure_omni_venv.sh", standalone)
        self.assertIn("requirements-omni.txt", standalone)
        self.assertIn("third_party/omnivoice", standalone)
        license_src = (ROOT / "licensing.py").read_text(encoding="utf-8")
        self.assertIn("license.json", license_src)
        env = (ROOT / "app_env.py").read_text(encoding="utf-8")
        self.assertIn("Application Support", env)
        self.assertIn("Audio Separator", env)

    def test_sell_release_scripts_exist(self):
        build = ROOT / "scripts" / "build_release.sh"
        upload = ROOT / "scripts" / "upload_github_release.sh"
        self.assertTrue(build.is_file())
        self.assertTrue(upload.is_file())
        text = build.read_text(encoding="utf-8")
        self.assertIn("hdiutil create", text)
        self.assertIn("Completar instalación", text)
        self.assertIn("sin pesos", text.lower())
        self.assertNotIn("falta mdx_models", text)
        vender = (ROOT / "docs" / "VENDER.md").read_text(encoding="utf-8")
        self.assertIn("PREMIUM_ARS_AMOUNT", vender)
        self.assertIn("LICENSE_PRIVATE_KEY", vender)
        self.assertIn("clic derecho", vender.lower())

    def test_app_icon_assets_exist(self):
        self.assertTrue((ROOT / "assets" / "app_icon.icns").is_file())
        self.assertTrue((ROOT / "assets" / "app_icon.png").is_file())
        self.assertGreater((ROOT / "assets" / "app_icon.icns").stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
