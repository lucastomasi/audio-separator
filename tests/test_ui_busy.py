"""UI stays clickable while a fake long job holds the heavy slot.

Playwright talks to the local Gradio shell. This is a queue/click check,
not native Mac visual QA.
"""
from __future__ import annotations

import os
import socket
import threading
import time
import unittest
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


class BusyUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._sync_playwright = staticmethod(_playwright_or_skip())
        cls._old_token = os.environ.get("AUDIO_SEPARATOR_TOKEN")
        cls._old_data = os.environ.get("AUDIO_SEPARATOR_DATA")
        os.environ["AUDIO_SEPARATOR_TOKEN"] = "b" * 32
        cls._tmpdir = __import__("tempfile").TemporaryDirectory()
        os.environ["AUDIO_SEPARATOR_DATA"] = cls._tmpdir.name
        cls.token = os.environ["AUDIO_SEPARATOR_TOKEN"]
        cls.port = _free_port()
        cls.started = threading.Event()
        cls.release = threading.Event()

        def fake_separate(*_args, **_kwargs):
            import gradio as gr
            import job_progress
            import occupancy
            from ui_status import KIND_RUN, status_update

            occupancy.clear_cancel()
            occupancy.acquire(occupancy.HOLD_UVR)
            job_progress.start("separate", "Separando voz")
            cls.started.set()
            try:
                for step in range(40):
                    if occupancy.is_cancelled() or cls.release.is_set():
                        break
                    job_progress.update(
                        (step + 1) / 40.0, stage="Separando voz"
                    )
                    time.sleep(0.25)
                yield (
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    status_update(KIND_RUN, job_progress.format_message()),
                    gr.update(interactive=True, value="Separar audio"),
                )
            finally:
                occupancy.release(occupancy.HOLD_UVR)
                job_progress.finish("Listo", kind="ok")

        import app
        from pwa_server import launch_with_pwa

        cls._patch = mock.patch("uvr_runtime.sound_separate", fake_separate)
        cls._patch_app = mock.patch.object(app, "sound_separate", fake_separate)
        cls._patch.start()
        cls._patch_app.start()
        cls.addClassCleanup(cls._patch.stop)
        cls.addClassCleanup(cls._patch_app.stop)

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
        cls.release.set()
        try:
            cls._patch.stop()
        except Exception:
            pass
        try:
            cls.demo.close()
        except Exception:
            pass
        if cls._old_token is None:
            os.environ.pop("AUDIO_SEPARATOR_TOKEN", None)
        else:
            os.environ["AUDIO_SEPARATOR_TOKEN"] = cls._old_token
        if cls._old_data is None:
            os.environ.pop("AUDIO_SEPARATOR_DATA", None)
        else:
            os.environ["AUDIO_SEPARATOR_DATA"] = cls._old_data
        try:
            cls._tmpdir.cleanup()
        except Exception:
            pass

    def test_tabs_stay_clickable_during_fake_job(self):
        with type(self)._sync_playwright() as playwright:
            try:
                try:
                    browser = playwright.chromium.launch(headless=True)
                except Exception:
                    browser = playwright.chromium.launch(
                        headless=True, channel="chrome"
                    )
            except Exception as exc:
                raise unittest.SkipTest(f"no hay Chromium: {exc}") from exc
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            try:
                page.goto(self.url, wait_until="domcontentloaded", timeout=60000)
                page.wait_for_selector("#main-tabs", timeout=60000)
                welcome = page.locator("#welcome-btn")
                if welcome.count() and welcome.is_visible():
                    welcome.click()
                    page.wait_for_timeout(300)
                page.get_by_role("tab", name="1 Canción").click()
                demo = page.get_by_role("button", name="Cargar demo")
                if demo.count():
                    demo.click()
                    page.wait_for_timeout(400)
                page.get_by_role("tab", name="2 Separar").click()
                page.wait_for_timeout(200)
                page.locator("#run-btn").click(timeout=10000)
                self.assertTrue(self.started.wait(8), "el trabajo falso no arrancó")
                page.wait_for_timeout(1100)
                bar = page.locator("#job-status")
                text = bar.inner_text()
                self.assertIn("Separando voz", text)
                page.get_by_role("tab", name="Ajustes").click(timeout=3000)
                page.wait_for_timeout(200)
                page.get_by_role("tab", name="Licencia").click(timeout=3000)
                page.get_by_role("tab", name="3 Convertir").click(timeout=3000)
                page.locator("#job-cancel-btn").click(timeout=3000)
                page.wait_for_timeout(400)
            finally:
                self.release.set()
                page.close()
                browser.close()


if __name__ == "__main__":
    unittest.main()
