"""Playwright flows against the local Gradio shell.

These checks drive the same event chains as the desktop window:
upload → Separar → Convertir/Unir, YouTube chaining, reload restore.
They are not native Mac visual QA.
"""
from __future__ import annotations

import os
import socket
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def _free_port():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def _playwright_or_skip():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise unittest.SkipTest("playwright no está instalado") from exc
    return sync_playwright


def _launch_browser(playwright):
    try:
        return playwright.chromium.launch(headless=True, channel="chrome")
    except Exception:
        try:
            return playwright.chromium.launch(headless=True)
        except Exception as exc:
            raise unittest.SkipTest(f"no hay Chromium: {exc}") from exc


def _write_wav(path, seconds=1.2, rate=16000):
    frames = int(seconds * rate)
    with wave.open(path, "w") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x00\x10" * frames)


class EndToEndFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._sync_playwright = staticmethod(_playwright_or_skip())
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.data = Path(cls._tmpdir.name) / "data"
        cls.data.mkdir()
        cls._old = {
            key: os.environ.get(key)
            for key in (
                "AUDIO_SEPARATOR_TOKEN",
                "AUDIO_SEPARATOR_DATA",
                "AUDIO_SEPARATOR_LICENSE_PUBKEY",
            )
        }
        os.environ["AUDIO_SEPARATOR_TOKEN"] = "c" * 32
        os.environ["AUDIO_SEPARATOR_DATA"] = str(cls.data)
        cls.token = os.environ["AUDIO_SEPARATOR_TOKEN"]
        cls.port = _free_port()
        cls.wav = str(Path(cls._tmpdir.name) / "tema.wav")
        _write_wav(cls.wav, seconds=1.5)
        cls.vocal = str(Path(cls._tmpdir.name) / "tema-voz.wav")
        cls.inst = str(Path(cls._tmpdir.name) / "tema-instrumental.wav")
        _write_wav(cls.vocal, seconds=1.5)
        _write_wav(cls.inst, seconds=1.5)

        def fake_separate(*_args, **_kwargs):
            from ui_status import KIND_OK, status_update
            from uvr_runtime import unlock_run_button
            import library

            library.set_session_meta(
                last_vocal_path=cls.vocal,
                last_vocal_song="tema",
                last_vocal_source=cls.wav,
            )
            yield (
                cls.vocal,
                cls.inst,
                [cls.vocal, cls.inst],
                status_update(KIND_OK, "Listo. Guardado."),
                unlock_run_button(),
            )

        def fake_probe(_url):
            return {"channel": "RHCP", "title": "Californication", "id": "RBIQhLEYOKc"}

        def fake_download(_url, with_video=False):
            return cls.wav, None, False, None

        cls._patches = [
            mock.patch("uvr_runtime.sound_separate", fake_separate),
            mock.patch("app.sound_separate", fake_separate),
            mock.patch("youtube_lib.probe_youtube", fake_probe),
            mock.patch("youtube_lib.download_media", fake_download),
            mock.patch("youtube_lib.download_video", return_value=(None, False)),
            mock.patch("app_jobs._premium_block", return_value=None),
        ]
        for patch in cls._patches:
            patch.start()

        import app
        from pwa_server import launch_with_pwa

        cls.demo = app.build_server()
        launch_with_pwa(
            cls.demo,
            app.launch_kwargs(
                prevent_thread_lock=True,
                quiet=True,
                server_name="127.0.0.1",
                server_port=cls.port,
            ),
        )
        cls.url = f"http://127.0.0.1:{cls.port}/?access_token={cls.token}"

    @classmethod
    def tearDownClass(cls):
        try:
            cls.demo.close()
        except Exception:
            pass
        for patch in getattr(cls, "_patches", []):
            try:
                patch.stop()
            except Exception:
                pass
        cls._tmpdir.cleanup()
        for key, value in cls._old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def _page(self, playwright):
        browser = _launch_browser(playwright)
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        page.goto(self.url, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_selector("#main-tabs", timeout=60000)
        welcome = page.locator("#welcome-btn")
        try:
            if welcome.count() and welcome.is_visible():
                welcome.click(timeout=2000)
                page.wait_for_timeout(200)
        except Exception:
            pass
        return browser, page

    def test_upload_separate_advances_to_convert_and_join(self):
        with type(self)._sync_playwright() as playwright:
            browser, page = self._page(playwright)
            try:
                page.locator("#main-tabs").get_by_role("tab", name="1 Canción").click()
                page.wait_for_timeout(200)
                clear = page.locator("button[aria-label='Clear']")
                if clear.count() and clear.first.is_visible():
                    clear.first.click()
                    page.wait_for_timeout(400)
                page.locator("input[type=file]").first.set_input_files(self.wav)
                page.wait_for_timeout(800)
                page.locator("#main-tabs").get_by_role("tab", name="2 Separar").click()
                page.wait_for_timeout(200)
                page.locator("#run-btn").click()
                status = ""
                for _ in range(20):
                    page.wait_for_timeout(250)
                    status = page.locator("#job-status").inner_text()
                    if "Listo" in status:
                        break
                self.assertIn("Listo", status)
                page.locator("#main-tabs").get_by_role("tab", name="3 Convertir").click()
                page.wait_for_timeout(400)
                wave = page.locator("[data-testid='waveform-Audio a convertir']")
                self.assertTrue(wave.count())
                page.locator("#main-tabs").get_by_role("tab", name="4 Unir").click()
                page.wait_for_timeout(400)
                self.assertTrue(page.locator("[data-testid='waveform-Voz']").count())
            finally:
                page.close()
                browser.close()

    def test_youtube_download_chain_updates_status(self):
        with type(self)._sync_playwright() as playwright:
            browser, page = self._page(playwright)
            try:
                page.locator("#main-tabs").get_by_role("tab", name="1 Canción").click()
                page.get_by_role("tab", name="YouTube").click()
                page.wait_for_timeout(200)
                box = page.get_by_placeholder("https://www.youtube.com/watch?v=")
                box.fill("https://www.youtube.com/watch?v=RBIQhLEYOKc")
                box.dispatch_event("input")
                box.dispatch_event("change")
                page.get_by_role("button", name="Descargar").click()
                deadline = time.time() + 8
                status = ""
                while time.time() < deadline:
                    status = page.locator("#job-status").inner_text()
                    if "YouTube" in status or "WAV" in status or "Listo" in status or "listo" in status.lower():
                        break
                    page.wait_for_timeout(250)
                self.assertTrue(status)
                self.assertNotIn("No hay conexión", status)
                wave = page.locator("[data-testid='waveform-Canción']")
                self.assertTrue(wave.count())
            finally:
                page.close()
                browser.close()

    def test_reload_restores_separated_vocal_into_convert(self):
        vocal = str(self.data / "restored-voz.wav")
        _write_wav(vocal, seconds=1.1)
        import library

        library.set_session_meta(
            last_audio_path=self.wav,
            last_song_stem="tema",
            last_vocal_path=vocal,
            last_vocal_song="tema",
            last_vocal_source=self.wav,
            boot_empty=None,
        )
        with type(self)._sync_playwright() as playwright:
            browser, page = self._page(playwright)
            try:
                page.wait_for_timeout(800)
                page.locator("#main-tabs").get_by_role("tab", name="3 Convertir").click()
                page.wait_for_timeout(500)
                wave = page.locator("[data-testid='waveform-Audio a convertir']")
                self.assertTrue(wave.count())
                page.locator("#main-tabs").get_by_role("tab", name="Entrenar").click()
                page.wait_for_timeout(300)
                page.get_by_role("button", name="Usar voz separada").click()
                page.wait_for_timeout(600)
                self.assertIn("Voz separada", page.locator("#job-status").inner_text())
            finally:
                page.close()
                browser.close()

    def test_settings_and_license_tabs_stay_reachable(self):
        with type(self)._sync_playwright() as playwright:
            browser, page = self._page(playwright)
            try:
                page.locator("#main-tabs").get_by_role("tab", name="Ajustes").click()
                page.wait_for_timeout(200)
                page.get_by_role("tab", name="Licencia").click()
                page.wait_for_timeout(200)
                self.assertTrue(page.get_by_text("Licencia").count())
                page.get_by_role("tab", name="Instalación").click()
                page.wait_for_timeout(200)
                self.assertTrue(page.get_by_role("button", name="Completar instalación").count())
            finally:
                page.close()
                browser.close()


if __name__ == "__main__":
    unittest.main()
