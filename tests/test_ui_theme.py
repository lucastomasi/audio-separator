"""Unified visual system: tokens, contrast, layout classes, PWA chrome."""
import json
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _hex_to_rgb(value):
    raw = value.strip().lstrip("#")
    if len(raw) == 3:
        raw = "".join(ch * 2 for ch in raw)
    return tuple(int(raw[i : i + 2], 16) / 255 for i in (0, 2, 4))


def _channel(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _luminance(hex_color):
    r, g, b = (_channel(c) for c in _hex_to_rgb(hex_color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(fg, bg):
    lighter = max(_luminance(fg), _luminance(bg))
    darker = min(_luminance(fg), _luminance(bg))
    return (lighter + 0.05) / (darker + 0.05)


def _css_var(css, name):
    match = re.search(rf"{re.escape(name)}\s*:\s*([^;]+);", css)
    if not match:
        raise AssertionError(f"missing CSS token {name}")
    return match.group(1).strip()


class UiThemeTokenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.css = (ROOT / "ui.css").read_text(encoding="utf-8")
        cls.app = (ROOT / "app.py").read_text(encoding="utf-8")
        cls.desktop = (ROOT / "desktop.py").read_text(encoding="utf-8")
        cls.head = (ROOT / "pwa" / "head.html").read_text(encoding="utf-8")
        cls.manifest = json.loads(
            (ROOT / "pwa" / "manifest.webmanifest").read_text(encoding="utf-8")
        )

    def test_css_defines_unified_tokens(self):
        for name in (
            "--as-bg",
            "--as-surface",
            "--as-surface-2",
            "--as-fill",
            "--as-border",
            "--as-text",
            "--as-text-secondary",
            "--as-accent",
            "--as-ok",
            "--as-warn",
            "--as-error",
            "--as-radius",
            "--as-control-h",
            "--as-disabled-bg",
            "--as-disabled-text",
        ):
            self.assertIn(name, self.css)

    def test_css_comment_is_valid(self):
        self.assertNotRegex(self.css, r"(?m)^# Compact")
        self.assertIn("/* Compact empty Gradio", self.css)

    def test_secondary_and_semantic_text_meet_aa(self):
        surface = _css_var(self.css, "--as-surface")
        bg = _css_var(self.css, "--as-bg")
        secondary = _css_var(self.css, "--as-text-secondary")
        text = _css_var(self.css, "--as-text")
        warn = _css_var(self.css, "--as-warn")
        disabled_bg = _css_var(self.css, "--as-disabled-bg")
        disabled_text = _css_var(self.css, "--as-disabled-text")
        self.assertGreaterEqual(contrast_ratio(text, surface), 4.5)
        self.assertGreaterEqual(contrast_ratio(secondary, surface), 4.5)
        self.assertGreaterEqual(contrast_ratio(secondary, bg), 4.5)
        self.assertGreaterEqual(contrast_ratio(warn, surface), 4.5)
        self.assertGreaterEqual(contrast_ratio(disabled_text, disabled_bg), 4.5)
        self.assertGreaterEqual(
            contrast_ratio(
                _css_var(self.css, "--as-accent-text"),
                _css_var(self.css, "--as-accent"),
            ),
            4.5,
        )
        self.assertGreaterEqual(
            contrast_ratio(_css_var(self.css, "--as-text"), _css_var(self.css, "--as-btn-secondary")),
            4.5,
        )

    def test_dark_tokens_meet_aa(self):
        dark = self.css.split("html.dark,", 1)[1].split("}", 1)[0]
        surface = _css_var(dark, "--as-surface")
        bg = _css_var(dark, "--as-bg")
        text = _css_var(dark, "--as-text")
        secondary = _css_var(dark, "--as-text-secondary")
        warn = _css_var(dark, "--as-warn")
        disabled_bg = _css_var(dark, "--as-disabled-bg")
        disabled_text = _css_var(dark, "--as-disabled-text")
        gold_bg = _css_var(dark, "--as-gold-bg")
        gold_ink = _css_var(dark, "--as-gold-ink")
        self.assertGreaterEqual(contrast_ratio(text, surface), 4.5)
        self.assertGreaterEqual(contrast_ratio(secondary, surface), 4.5)
        self.assertGreaterEqual(contrast_ratio(secondary, bg), 4.5)
        self.assertGreaterEqual(contrast_ratio(warn, surface), 4.5)
        self.assertGreaterEqual(contrast_ratio(disabled_text, disabled_bg), 4.5)
        self.assertGreaterEqual(contrast_ratio(gold_ink, gold_bg), 4.5)
        self.assertIn("prefers-color-scheme: dark", self.css)
        self.assertIn(".premium-badge", self.css)
        self.assertIn(".welcome-card", self.css)
        self.assertIn(".upsell-card", self.css)
        self.assertNotIn(".dark .premium-badge p,\n.dark .premium-badge strong", self.css)

    def test_premium_badge_and_welcome_are_readable(self):
        gold_bg = _css_var(self.css, "--as-gold-bg")
        gold_ink = _css_var(self.css, "--as-gold-ink")
        self.assertGreaterEqual(contrast_ratio(gold_ink, gold_bg), 4.5)
        self.assertIn("--as-gold-bg", self.css)
        self.assertIn("--as-gold-ink", self.css)
        self.assertIn(".welcome-copy", self.css)
        self.assertIn("overflow: visible !important;", self.css)
        self.assertIn("#welcome-btn", self.css)
        self.assertIn("brand-lockup", self.app)
        self.assertIn("/pwa/icon-192.png", self.app)
        self.assertTrue((ROOT / "ui.js").is_file())
        js = (ROOT / "ui.js").read_text(encoding="utf-8")
        self.assertIn("unlockWelcome", js)
        self.assertIn("unlockTitles", js)
        self.assertIn("quietGradioChips", js)
        self.assertIn("decorateSidebar", js)
        self.assertIn("placeLicense", js)
        self.assertIn("ensureScrollable", js)
        self.assertIn("as-file-empty", js)
        self.assertIn("feather-file", js)
        self.assertIn("feather-music", js)
        self.assertIn("prefers-color-scheme: dark", js)
        self.assertIn(".step label span", self.css)
        self.assertIn(".as-nav-icon", self.css)
        self.assertIn(".as-nav-label", self.css)
        self.assertIn("as-file-empty", self.css)
        self.assertIn("viewBox='0 0 240 64'", self.css)
        self.assertIn("Los acordes y la tablatura aparecen acá", self.app)
        self.assertIn("panel-subtitle", self.app)

    def test_primary_actions_share_one_rule(self):
        for token in (
            "#run-btn",
            "#rvc-btn",
            "#join-btn",
            "#lyric-btn",
            "#chords-btn",
            "#train-btn",
        ):
            self.assertIn(token, self.css)
        self.assertIn("#lyric-btn button", self.css)
        self.assertNotIn("#install-btn button", self.css)

    def test_controls_share_height_token(self):
        self.assertIn("var(--as-control-h)", self.css)
        self.assertIn('.step textarea[rows="1"]', self.css)
        self.assertIn(".step .wrap:has(.feather-upload)", self.css)
        self.assertIn(".step .empty.small", self.css)
        self.assertIn("Arrastrá o hacé clic", self.css)
        self.assertNotIn(".step .empty,\n.step .upload-container", self.css)
        self.assertIn("flex-wrap: nowrap !important;", self.css)
        self.assertIn("@media (max-width: 720px)", self.css)
        self.assertIn(".action-row", self.css)
        self.assertIn(".step fieldset.block", self.css)
        self.assertIn("button.primary:disabled", self.css)
        self.assertIn("#join-btn:disabled", self.css)
        self.assertIn("#job-status [data-testid=\"status-tracker\"]", self.css)
        self.assertIn("#job-status .pending", self.css)
        self.assertIn("position: fixed !important;", self.css)
        self.assertIn("overflow: clip !important;", self.css)
        self.assertIn("gradio-app,", self.css)
        self.assertIn("max-height: none !important;", self.css)
        self.assertNotIn("calc(100vh - 118px)", self.css)
        self.assertNotIn(".step .form,\n  .gradio-container .row", self.css)
        self.assertIn("#lyric-btn", self.css)
        self.assertIn('[role="tablist"]', self.css)
        self.assertIn(".overflow-dropdown", self.css)
        self.assertIn('[data-testid="status-tracker"].hide', self.css)
        self.assertNotIn(".gradio-container .wrap {", self.css)
        self.assertIn("max-width: none !important;", self.css)
        self.assertIn(".gradio-container .main.fillable", self.css)
        self.assertIn(".gradio-container .auto-margin", self.css)
        self.assertIn(".desk-split", self.css)
        self.assertIn(".desk-pane", self.css)
        self.assertIn("@media (min-width: 980px)", self.css)
        self.assertIn("min-height: 240px !important;", self.css)
        self.assertIn("max-height: 320px !important;", self.css)
        self.assertIn("grid-template-columns: var(--as-nav)", self.css)
        self.assertIn("justify-content: flex-start !important;", self.css)
        self.assertIn("align-self: stretch !important;", self.css)
        self.assertIn("overflow-y: auto !important;", self.css)
        self.assertIn("max-height: 40px !important;", self.css)
        self.assertIn("button.secondary", self.css)
        self.assertIn("--as-btn-secondary", self.css)
        self.assertIn("#chords-out textarea", self.css)

    def test_desktop_window_is_panoramic_and_resizable(self):
        import desktop

        self.assertGreaterEqual(desktop.WINDOW_WIDTH, 1320)
        self.assertLessEqual(desktop.WINDOW_WIDTH, 1400)
        self.assertGreaterEqual(desktop.WINDOW_HEIGHT, 860)
        self.assertLessEqual(desktop.WINDOW_HEIGHT, 900)
        self.assertGreater(desktop.WINDOW_WIDTH / desktop.WINDOW_HEIGHT, 1.45)
        self.assertEqual(desktop.WINDOW_MIN_SIZE[0] >= 980, True)
        self.assertIn("resizable=True", self.desktop)
        self.assertNotIn("width=980", self.desktop)
        self.assertNotIn("height=760", self.desktop)
        wide = desktop.preferred_window_size(1920, 1080)
        self.assertGreaterEqual(wide[0], 1320)
        self.assertGreater(wide[0], wide[1])
        compact = desktop.preferred_window_size(1280, 800)
        self.assertGreaterEqual(compact[0], desktop.WINDOW_MIN_SIZE[0])
        self.assertGreaterEqual(compact[1], desktop.WINDOW_MIN_SIZE[1])
        self.assertLessEqual(compact[0], 1280)
        self.assertLessEqual(compact[1], 800)

    def test_desktop_tabs_use_split_panes(self):
        self.assertGreaterEqual(self.app.count('elem_classes=["desk-split"]'), 6)
        self.assertIn('elem_classes=["desk-pane", "desk-results"]', self.app)
        self.assertIn('elem_classes=["lyric-text"]', self.app)
        self.assertIn("Letra original", self.app)
        self.assertIn("Volver a transcribir", self.app)
        self.assertIn("lines=22", self.app)
        self.assertIn("fill_width=True", self.app)

    def test_pwa_chrome_matches_app_background(self):
        bg = _css_var(self.css, "--as-bg").lower()
        self.assertIn(f'content="{bg}"', self.head.lower())
        self.assertEqual(self.manifest["theme_color"].lower(), bg)
        self.assertEqual(self.manifest["background_color"].lower(), bg)
        self.assertNotIn("#0f172a", self.head.lower())
        self.assertNotEqual(self.manifest["theme_color"].lower(), "#0f172a")

    def test_theme_and_splash_use_same_palette(self):
        self.assertIn('button_primary_background_fill="#1C1915"', self.app)
        self.assertIn('background_fill_primary="#F4F2EC"', self.app)
        self.assertIn('primary_hue="stone"', self.app)
        self.assertNotIn('primary_hue="amber"', self.app)
        self.assertIn("#F4F2EC", self.desktop)
        self.assertIn("#070708", self.desktop)
        self.assertEqual(_css_var(self.css, "--as-bg").upper(), "#F4F2EC")
        self.assertEqual(_css_var(self.css, "--as-accent").upper(), "#1C1915")
        self.assertGreaterEqual(
            contrast_ratio(
                _css_var(self.css, "--as-accent-text"),
                _css_var(self.css, "--as-accent"),
            ),
            4.5,
        )
        self.assertNotIn("#86868B", self.desktop)
        self.assertNotIn("#86868B", self.css)
        self.assertNotIn("#0071E3", self.css)

    def test_tabs_share_action_row_and_search_classes(self):
        self.assertGreaterEqual(self.app.count('elem_classes=["action-row"]'), 6)
        self.assertIn('elem_id="lyric-btn"', self.app)
        self.assertIn('elem_id="settings-tabs"', self.app)
        self.assertIn('elem_classes=["model-search"]', self.app)
        self.assertGreaterEqual(self.app.count('elem_classes=["model-search"]'), 2)
        self.assertIn('gr.Accordion("Ajustes de mezcla"', self.app)
        self.assertIn("Tono (semitonos)", self.app)
        self.assertIn("Cancelar", self.app)
        js = (ROOT / "ui.js").read_text(encoding="utf-8")
        self.assertIn("/job-progress", js)
        self.assertNotIn("setInterval(boot, 800)", js)
        self.assertIn("job-cancel-btn", self.app)
        self.assertIn("Abrir carpeta", self.app)
        self.assertGreaterEqual(self.app.count("Abrir carpeta"), 6)
        self.assertIn("premium-badge", self.app)
        self.assertIn("welcome-card", self.app)
        self.assertIn("Comprar Premium", self.app)


if __name__ == "__main__":
    unittest.main()
