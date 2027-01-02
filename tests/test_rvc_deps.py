"""Train/convert dependency scan, pins, and Spanish repair copy."""
import os
import unittest
from pathlib import Path
from unittest import mock

import rvc_deps


ROOT = Path(__file__).resolve().parents[1]


class ScanTests(unittest.TestCase):
    def test_scan_finds_owner_missing_modules(self):
        mods = rvc_deps.scan_rvc_modules()
        for name in (
            "noisereduce",
            "torchfcpe",
            "stftpitchshift",
            "bs4",
            "pkg_resources",
            "librosa",
            "torch",
        ):
            self.assertIn(name, mods)
        self.assertNotIn("edge_tts", mods)
        self.assertNotIn("rvc", mods)
        self.assertNotIn("data_utils", mods)

    def test_pins_match_owner_hot_install(self):
        self.assertEqual(rvc_deps.PINNED["setuptools"], "setuptools==80.10.2")
        self.assertEqual(rvc_deps.PINNED["noisereduce"], "noisereduce==3.0.3")
        self.assertEqual(rvc_deps.PINNED["torchfcpe"], "torchfcpe==0.0.4")
        self.assertEqual(rvc_deps.PINNED["stftpitchshift"], "stftpitchshift==2.0")
        self.assertEqual(rvc_deps.PINNED["bs4"], "beautifulsoup4==4.15.0")

    def test_requirement_files_pin_train_packages(self):
        files = (
            "requirements.txt",
            "requirements-macos.txt",
            "requirements-linux.txt",
            "requirements-vc.txt",
        )
        for name in files:
            text = (ROOT / name).read_text(encoding="utf-8")
            self.assertIn("setuptools==80.10.2", text, name)
            self.assertIn("noisereduce==3.0.3", text, name)
            self.assertIn("torchfcpe==0.0.4", text, name)
            self.assertIn("stftpitchshift==2.0", text, name)
            self.assertIn("beautifulsoup4==4.15.0", text, name)
        docker = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("requirements-linux.txt", docker)
        self.assertIn("setuptools==80.10.2", docker)


class ReportTests(unittest.TestCase):
    def test_missing_message_is_spanish_and_asks_for_reparar(self):
        with mock.patch.object(
            rvc_deps, "missing_modules", return_value=["noisereduce", "torchfcpe"]
        ):
            with mock.patch.object(
                rvc_deps, "missing_app_modules", return_value=["noisereduce"]
            ):
                report = rvc_deps.check_report()
        self.assertFalse(report["ok"])
        self.assertIn("Faltan módulos", report["message"])
        self.assertIn("Reparar", report["message"])
        self.assertIn("noisereduce", report["message"])

    def test_ok_message(self):
        with mock.patch.object(rvc_deps, "missing_modules", return_value=[]):
            with mock.patch.object(rvc_deps, "missing_app_modules", return_value=[]):
                report = rvc_deps.check_report()
        self.assertTrue(report["ok"])
        self.assertIn("listo", report["message"])

    def test_repair_installs_missing_pins(self):
        calls = []

        def fake_missing(python=None, modules=None):
            if calls:
                return []
            return ["noisereduce"]

        def fake_pip(python, requirements):
            calls.append((python, list(requirements)))

        with mock.patch.object(rvc_deps, "missing_modules", side_effect=fake_missing):
            with mock.patch.object(
                rvc_deps, "missing_app_modules", side_effect=lambda python=None: fake_missing()
            ):
                with mock.patch.object(rvc_deps, "_pip_install", side_effect=fake_pip):
                    with mock.patch.object(
                        rvc_deps, "trainer_python", return_value="/tmp/vc-python"
                    ):
                        with mock.patch.object(
                            rvc_deps, "app_python", return_value="/tmp/app-python"
                        ):
                            with mock.patch("os.path.isfile", return_value=True):
                                result = rvc_deps.repair()
        self.assertTrue(calls)
        joined = " ".join(req for _py, reqs in calls for req in reqs)
        self.assertIn("noisereduce==3.0.3", joined)
        self.assertIn("setuptools==80.10.2", joined)
        self.assertTrue(result.get("ok") or result.get("repaired") is not None)


class BundleCopyTests(unittest.TestCase):
    def test_rvc_deps_is_bundled(self):
        from bundle_py import BUNDLE_PY

        self.assertIn("rvc_deps.py", BUNDLE_PY)
        self.assertTrue((ROOT / "rvc_deps.py").is_file())

    def test_boot_check_does_not_overwrite_job_status(self):
        import app_jobs

        with mock.patch(
            "rvc_deps.check_report",
            return_value={
                "ok": False,
                "message": "Faltan módulos para Entrenar o Convertir: noisereduce. Pulsá Reparar para instalarlos en esta Mac.",
            },
        ):
            repair_btn, banner = app_jobs.boot_train_deps_job()
        self.assertTrue(repair_btn.get("visible"))
        self.assertIn("Reparar", banner)
        self.assertIn("Faltan módulos", banner)
