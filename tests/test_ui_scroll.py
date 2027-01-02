"""Panel scrolling: content that does not fit must be reachable.

Playwright talks to the local Gradio shell. Skip when the package or a
browser binary is missing so the rest of the suite still runs on CI.
"""
from __future__ import annotations

import os
import socket
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

VIEWPORTS = (
    (1440, 900),
    (1280, 720),
    (1024, 640),
    (900, 600),
    (800, 1000),
    (700, 500),
    (390, 844),
)
MAIN_TABS = (
    "1 Canción",
    "2 Separar",
    "3 Convertir",
    "4 Unir",
    "Cambiar letra",
    "Generar canción",
    "Acordes",
    "Entrenar",
    "Ajustes",
)
SONG_SUBTABS = ("Archivo", "YouTube")
SETTINGS_SUBTABS = (
    "Licencia",
    "Acerca de",
    "Instalación",
    "VoiceStudio",
    "Autograpp",
    "Biblioteca",
    "Actualizaciones",
)

PANEL_STATE_JS = """
() => {
  const visible = (el) => {
    if (!el) return false;
    const style = getComputedStyle(el);
    if (style.display === "none" || style.visibility === "hidden") return false;
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  };
  const inView = (rect) =>
    rect.bottom > 0 &&
    rect.top < window.innerHeight &&
    rect.bottom <= window.innerHeight + 3 &&
    rect.top >= -3;
  const tab = [...document.querySelectorAll("#main-tabs > .tabitem")].find(
    (el) => visible(el) && !el.hidden
  );
  const nodes = tab
    ? [...tab.querySelectorAll("button, a, textarea, input, p, li, label, h3")].filter(visible)
    : [];
  const last = nodes.length ? nodes[nodes.length - 1] : tab;
  const rect = last ? last.getBoundingClientRect() : null;
  const welcomeBtn = document.querySelector("#welcome-btn");
  const welcomeVisible = !!(welcomeBtn && welcomeBtn.offsetParent);
  const welcomeRect = welcomeVisible ? welcomeBtn.getBoundingClientRect() : null;
  const column = document.querySelector(
    ".gradio-container .contain > .column, .gradio-container > .main > .wrap > .column"
  );
  return {
    lastText: last ? (last.innerText || last.getAttribute("aria-label") || last.tagName).slice(0, 80) : "",
    lastInView: rect ? inView(rect) : false,
    lastTop: rect ? rect.top : null,
    lastBottom: rect ? rect.bottom : null,
    tabScrollTop: tab ? tab.scrollTop : 0,
    tabScrollHeight: tab ? tab.scrollHeight : 0,
    tabClientHeight: tab ? tab.clientHeight : 0,
    columnScrollTop: column ? column.scrollTop : 0,
    columnScrollHeight: column ? column.scrollHeight : 0,
    columnClientHeight: column ? column.clientHeight : 0,
    welcomeVisible,
    welcomeInView: welcomeRect ? inView(welcomeRect) : false,
    innerHeight: window.innerHeight,
  };
}
"""

RESET_SCROLL_JS = """
() => {
  document.querySelectorAll(
    "#main-tabs > .tabitem, .gradio-container .contain > .column, .gradio-container > .main > .wrap > .column"
  ).forEach((el) => {
    el.scrollTop = 0;
  });
}
"""

SCROLL_LAST_JS = """
() => {
  const visible = (el) => {
    if (!el) return false;
    const style = getComputedStyle(el);
    if (style.display === "none" || style.visibility === "hidden") return false;
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  };
  const tab = [...document.querySelectorAll("#main-tabs > .tabitem")].find(
    (el) => visible(el) && !el.hidden
  );
  const nodes = tab
    ? [...tab.querySelectorAll("button, a, textarea, input, p, li, label, h3")].filter(visible)
    : [];
  const last = nodes.length ? nodes[nodes.length - 1] : tab;
  if (last) last.scrollIntoView({ block: "nearest", inline: "nearest" });
}
"""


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


def _launch_browser(playwright, engine):
    launcher = getattr(playwright, engine)
    try:
        try:
            return launcher.launch(headless=True)
        except Exception:
            if engine == "chromium":
                return launcher.launch(headless=True, channel="chrome")
            raise
    except Exception:
        if engine == "chromium":
            for kwargs in (
                {"channel": "chrome"},
                {"executable_path": "/usr/bin/google-chrome"},
                {"executable_path": "/usr/bin/google-chrome-stable"},
            ):
                try:
                    return launcher.launch(headless=True, **kwargs)
                except Exception:
                    continue
        raise unittest.SkipTest(f"no hay browser Playwright para {engine}")


def _onboarding_path():
    from licensing import onboarding_path

    return Path(onboarding_path())


class PanelScrollTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._sync_playwright = staticmethod(_playwright_or_skip())
        cls._old_token = os.environ.get("AUDIO_SEPARATOR_TOKEN")
        os.environ["AUDIO_SEPARATOR_TOKEN"] = "s" * 32
        cls.token = os.environ["AUDIO_SEPARATOR_TOKEN"]
        cls.port = _free_port()
        onboarding = _onboarding_path()
        cls._old_onboarding = onboarding.read_text(encoding="utf-8") if onboarding.is_file() else None
        if onboarding.is_file():
            onboarding.unlink()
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
        onboarding = _onboarding_path()
        if cls._old_onboarding is None:
            if onboarding.is_file():
                onboarding.unlink()
        else:
            onboarding.write_text(cls._old_onboarding, encoding="utf-8")
        if cls._old_token is None:
            os.environ.pop("AUDIO_SEPARATOR_TOKEN", None)
        else:
            os.environ["AUDIO_SEPARATOR_TOKEN"] = cls._old_token

    def _open(self, browser, width, height):
        page = browser.new_page(viewport={"width": width, "height": height})
        page.goto(self.url, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_selector("#main-tabs", timeout=60000)
        page.wait_for_timeout(900)
        return page

    def _wheel_until(self, page, predicate, width, height, steps=28, delta=700):
        page.mouse.move(width * 0.62, height * 0.58)
        state = page.evaluate(PANEL_STATE_JS)
        if predicate(state):
            return state
        last_marker = None
        stalled = 0
        for _ in range(steps):
            page.mouse.wheel(0, delta)
            page.wait_for_timeout(40)
            state = page.evaluate(PANEL_STATE_JS)
            if predicate(state):
                return state
            marker = (
                state["tabScrollTop"],
                state["columnScrollTop"],
                state["lastBottom"],
            )
            if marker == last_marker:
                stalled += 1
                if stalled >= 3:
                    break
            else:
                stalled = 0
            last_marker = marker
        return state

    def _assert_last_reachable(self, page, width, height, label):
        page.evaluate(RESET_SCROLL_JS)
        page.wait_for_timeout(50)
        state = self._wheel_until(
            page, lambda current: current["lastInView"], width, height
        )
        self.assertTrue(
            state["lastInView"],
            f"{label} {width}x{height}: wheel no alcanzó {state['lastText']!r} "
            f"(top={state['lastTop']}, bottom={state['lastBottom']}, "
            f"tab={state['tabScrollTop']}/{state['tabScrollHeight']})",
        )
        page.evaluate(RESET_SCROLL_JS)
        page.evaluate(SCROLL_LAST_JS)
        after = page.evaluate(PANEL_STATE_JS)
        self.assertTrue(
            after["lastInView"],
            f"{label} {width}x{height}: scrollIntoView no dejó visible {after['lastText']!r}",
        )

    def _run_engine(self, engine):
        with type(self)._sync_playwright() as playwright:
            try:
                browser = _launch_browser(playwright, engine)
            except unittest.SkipTest:
                raise
            except Exception as exc:
                raise unittest.SkipTest(f"no se pudo abrir {engine}: {exc}") from exc
            try:
                for width, height in VIEWPORTS:
                    page = self._open(browser, width, height)
                    try:
                        welcome = page.evaluate(PANEL_STATE_JS)
                        if welcome["welcomeVisible"]:
                            reached = self._wheel_until(
                                page,
                                lambda current: current["welcomeInView"],
                                width,
                                height,
                                steps=16,
                                delta=360,
                            )
                            self.assertTrue(
                                reached["welcomeInView"],
                                f"welcome {width}x{height}: Empezar no entra en pantalla",
                            )
                            page.locator("#welcome-btn").click()
                            page.wait_for_timeout(400)
                        for tab in MAIN_TABS:
                            page.get_by_role("tab", name=tab).click()
                            page.wait_for_timeout(160)
                            subtabs = (None,)
                            if tab == "1 Canción":
                                subtabs = SONG_SUBTABS
                            elif tab == "Ajustes":
                                subtabs = SETTINGS_SUBTABS
                            for sub in subtabs:
                                label = tab if sub is None else f"{tab}/{sub}"
                                if sub is not None:
                                    root = (
                                        "#song-source-tabs"
                                        if tab == "1 Canción"
                                        else "#settings-tabs"
                                    )
                                    page.locator(root).get_by_role("tab", name=sub).click()
                                    page.wait_for_timeout(160)
                                self._assert_last_reachable(page, width, height, label)
                    finally:
                        page.close()
            finally:
                browser.close()

    def test_chromium_panels_scroll_into_view(self):
        self._run_engine("chromium")

    def test_webkit_panels_scroll_into_view(self):
        self._run_engine("webkit")


if __name__ == "__main__":
    unittest.main()
