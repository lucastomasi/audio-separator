"""Offline Ed25519 licenses, trial, and Free vs Premium gating."""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
import wave
from pathlib import Path
from unittest import mock

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives import serialization

import licensing


ROOT = Path(__file__).resolve().parents[1]


def _keypair():
    private = Ed25519PrivateKey.generate()
    pub = private.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    import base64

    return private, base64.b64encode(pub).decode("ascii")


def _issue(private, email="ana@example.com", plan="premium", exp=None, iat=None, sid=None, pend=None):
    payload = {
        "v": 1,
        "email": email,
        "plan": plan,
        "iat": int(iat if iat is not None else time.time()),
        "exp": exp,
    }
    if sid:
        payload["sid"] = sid
    if pend is not None:
        payload["pend"] = pend
    signature = private.sign(licensing.canonical_payload(payload))
    return licensing.encode_key(payload, signature)


def _write_wav(path, seconds=1.0, rate=8000):
    frames = int(seconds * rate)
    with wave.open(path, "w") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x00\x00" * frames)


class LicensingStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name) / "data"
        self.data.mkdir()
        self.private, self.pub = _keypair()
        self.env = {
            "AUDIO_SEPARATOR_DATA": str(self.data),
            "AUDIO_SEPARATOR_LICENSE_PUBKEY": self.pub,
        }
        self._patch = mock.patch.dict(os.environ, self.env, clear=False)
        self._patch.start()
        self.addCleanup(self._patch.stop)

    def test_valid_key_activates_premium(self):
        key = _issue(self.private)
        ent = licensing.activate(key)
        self.assertTrue(ent.premium)
        self.assertEqual(ent.plan, "premium")
        self.assertEqual(ent.email, "ana@example.com")
        stored = json.loads((self.data / "license.json").read_text(encoding="utf-8"))
        self.assertEqual(stored["email"], "ana@example.com")
        self.assertTrue((self.data / "license.json").is_file())

    def test_invalid_key_is_rejected(self):
        with self.assertRaises(licensing.LicenseError) as ctx:
            licensing.activate("no-es-una-clave")
        self.assertIn("formato", str(ctx.exception).lower())
        self.assertFalse(licensing._stored_license())

    def test_tampered_payload_is_rejected(self):
        key = _issue(self.private)
        prefix, payload, sig = key.split(".")
        raw = licensing._b64url_decode(payload)
        data = json.loads(raw.decode("utf-8"))
        data["email"] = "otra@example.com"
        forged = (
            prefix
            + "."
            + licensing._b64url_encode(licensing.canonical_payload(data))
            + "."
            + sig
        )
        with self.assertRaises(licensing.LicenseError) as ctx:
            licensing.inspect_key(forged)
        self.assertIn("auténtica", str(ctx.exception).lower())

    def test_tampered_license_file_falls_back(self):
        key = _issue(self.private)
        licensing.activate(key)
        path = self.data / "license.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["email"] = "hacker@example.com"
        data["mac"] = "00" * 32
        path.write_text(json.dumps(data), encoding="utf-8")
        # Force trial to already have started and expired.
        started = int(time.time()) - 10 * 86400
        licensing._write_json(
            licensing.trial_path(),
            {
                "started_at": started,
                "last_seen": int(time.time()),
                "mac": licensing._trial_mac(started, int(time.time())),
            },
        )
        ent = licensing.current_entitlement()
        self.assertFalse(ent.premium)
        self.assertEqual(ent.plan, "free")

    def test_expired_key_is_rejected(self):
        key = _issue(self.private, exp=int(time.time()) - 10)
        with self.assertRaises(licensing.LicenseError) as ctx:
            licensing.activate(key)
        self.assertIn("venc", str(ctx.exception).lower())

    def test_wrong_public_key_rejects_valid_looking_key(self):
        other, _pub = _keypair()
        key = _issue(other)
        with self.assertRaises(licensing.LicenseError):
            licensing.inspect_key(key)

    def test_deactivate_removes_license(self):
        licensing.activate(_issue(self.private))
        self.assertTrue(licensing.is_premium())
        licensing.deactivate()
        self.assertFalse((self.data / "license.json").exists())

    def test_trial_starts_on_first_run_and_unlocks_premium(self):
        self.assertFalse((self.data / "trial.json").exists())
        ent = licensing.current_entitlement()
        self.assertEqual(ent.plan, "trial")
        self.assertTrue(ent.premium)
        self.assertEqual(ent.trial_days_left, licensing.TRIAL_DAYS)
        self.assertTrue((self.data / "trial.json").is_file())

    def test_trial_expires_after_seven_days(self):
        started = 1_700_000_000
        later = started + (licensing.TRIAL_DAYS * 86400) + 10
        licensing._write_json(
            licensing.trial_path(),
            {
                "started_at": started,
                "last_seen": started,
                "mac": licensing._trial_mac(started, started),
            },
        )
        with mock.patch.dict(os.environ, {"AUDIO_SEPARATOR_LICENSE_NOW": str(later)}):
            ent = licensing.current_entitlement()
        self.assertEqual(ent.plan, "free")
        self.assertFalse(ent.premium)

    def test_tampered_trial_does_not_extend(self):
        started = int(time.time())
        licensing._write_json(
            licensing.trial_path(),
            {
                "started_at": started,
                "last_seen": started,
                "mac": "deadbeef",
            },
        )
        ent = licensing.current_entitlement()
        self.assertEqual(ent.plan, "free")
        self.assertFalse(ent.premium)

    def test_checkout_url_uses_env_then_placeholder(self):
        self.assertEqual(licensing.checkout_url(), licensing.DEFAULT_CHECKOUT_URL)
        self.assertIn("workers.dev", licensing.DEFAULT_CHECKOUT_URL)
        with mock.patch.dict(
            os.environ,
            {"AUDIO_SEPARATOR_CHECKOUT_URL": "https://mpago.la/audio-separator"},
        ):
            self.assertEqual(
                licensing.checkout_url(), "https://mpago.la/audio-separator"
            )

    def test_license_lives_in_application_support_not_bundle(self):
        path = licensing.license_path()
        self.assertTrue(path.startswith(str(self.data)))
        self.assertNotIn(".app/Contents/Resources", path)

    def test_issue_script_roundtrip(self):
        keys = Path(self.tmp.name) / "keys"
        # Import via path because scripts is not a package.
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "issue_license", ROOT / "scripts" / "issue_license.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(
            module.main(["keygen", "--out-dir", str(keys)]),
            0,
        )
        priv = keys / "license_private.pem"
        pub = (keys / "license_public.b64").read_text(encoding="utf-8").strip()
        out = Path(self.tmp.name) / "clave.txt"
        self.assertEqual(
            module.main(
                [
                    "issue",
                    "--private-key",
                    str(priv),
                    "--email",
                    "lucas@example.com",
                    "--plan",
                    "premium",
                    "--out",
                    str(out),
                ]
            ),
            0,
        )
        key = out.read_text(encoding="utf-8").strip()
        with mock.patch.dict(os.environ, {"AUDIO_SEPARATOR_LICENSE_PUBKEY": pub}):
            info = licensing.inspect_key(key)
        self.assertEqual(info["email"], "lucas@example.com")
        self.assertIsNone(info["exp"])


class FreeGatingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name) / "data"
        self.data.mkdir()
        self.private, self.pub = _keypair()
        self.env = {
            "AUDIO_SEPARATOR_DATA": str(self.data),
            "AUDIO_SEPARATOR_LICENSE_PUBKEY": self.pub,
        }
        self._patch = mock.patch.dict(os.environ, self.env, clear=False)
        self._patch.start()
        self.addCleanup(self._patch.stop)
        started = int(time.time()) - 10 * 86400
        now = int(time.time())
        licensing._write_json(
            licensing.trial_path(),
            {
                "started_at": started,
                "last_seen": now,
                "mac": licensing._trial_mac(started, now),
            },
        )
        self.short = str(Path(self.tmp.name) / "corta.wav")
        self.long = str(Path(self.tmp.name) / "larga.wav")
        _write_wav(self.short, seconds=2)
        _write_wav(self.long, seconds=licensing.FREE_MAX_SECONDS + 5)

    def test_free_allows_basic_mp3_separation(self):
        licensing.guard_separation(self.short, target_format="MP3")

    def test_free_blocks_wav_best_models_long_and_daily_cap(self):
        with self.assertRaises(licensing.LicenseError) as wav:
            licensing.guard_separation(self.short, target_format="WAV")
        self.assertIn("WAV", str(wav.exception))
        with self.assertRaises(licensing.LicenseError) as best:
            licensing.guard_separation(self.short, main=True, target_format="MP3")
        self.assertIn("voz principal", str(best.exception).lower())
        with self.assertRaises(licensing.LicenseError) as long:
            licensing.guard_separation(self.long, target_format="MP3")
        self.assertIn("4 minutos", str(long.exception))
        for _ in range(licensing.FREE_DAILY_SEPARATIONS):
            licensing.record_separation()
        with self.assertRaises(licensing.LicenseError) as daily:
            licensing.guard_separation(self.short, target_format="MP3")
        self.assertIn("5 separaciones", str(daily.exception))

    def test_free_blocks_premium_jobs_with_upsell(self):
        import app_jobs

        with self.assertRaises(licensing.LicenseError):
            licensing.require_premium(licensing.FEATURE_RVC)
        audio, remix, status, _btn = app_jobs.rvc_job(None, None)
        text = status.get("value", status) if isinstance(status, dict) else str(status)
        self.assertIn("Premium", str(text))
        self.assertIsNotNone(audio)
        self.assertIsNotNone(remix)

        result = app_jobs.audio_downloader("https://youtu.be/abcdefghijk")
        status = result[3]
        text = status.get("value", status) if isinstance(status, dict) else str(status)
        self.assertIn("YouTube es Premium", str(text))

        voice, final, archivo, status, _btn = app_jobs.lyric_job(
            None, None, None, "zero", None, None, "hola", "es", 0, 0, 0, 0, "wav"
        )
        text = status.get("value", status) if isinstance(status, dict) else str(status)
        self.assertIn("Cambiar letra es Premium", str(text))

        _upd, bar, _btn = app_jobs.train_rvc_job("voz", [])
        text = bar.get("value", bar) if isinstance(bar, dict) else str(bar)
        self.assertIn("Entrenar", str(text))
        self.assertIn("Premium", str(text))

    def test_premium_key_lifts_gates(self):
        licensing.activate(_issue(self.private))
        licensing.guard_separation(
            self.long, main=True, dereverb=True, target_format="FLAC", batch_count=3
        )
        licensing.require_premium(licensing.FEATURE_YOUTUBE)
        licensing.require_premium(licensing.FEATURE_LYRIC)
        licensing.require_premium(licensing.FEATURE_SONG)
        licensing.require_premium(licensing.FEATURE_AUTOGRAPP)

    def test_sound_separate_returns_upsell_instead_of_error_crash(self):
        import uvr_runtime

        chunks = list(
            uvr_runtime.sound_separate(
                self.short,
                "Las dos",
                False,
                False,
                target_format="WAV",
            )
        )
        status = chunks[-1][3]
        text = status.get("value", status) if isinstance(status, dict) else str(status)
        self.assertIn("WAV y FLAC son Premium", str(text))


class LicenseUiCopyTests(unittest.TestCase):
    def test_settings_about_and_buy_copy(self):
        text = (ROOT / "app.py").read_text(encoding="utf-8")
        self.assertIn('gr.Tab("Licencia"', text)
        self.assertIn('gr.Tab("Acerca de"', text)
        self.assertIn("Comprar Premium", text)
        self.assertIn("Activar licencia", text)
        self.assertIn("Desactivar", text)
        self.assertIn("Gestionar suscripción", text)
        self.assertIn("Restaurar compra", text)
        self.assertIn("Bienvenido a Audio Separator", text)
        self.assertIn("licensing.py", (ROOT / "bundle_py.py").read_text(encoding="utf-8"))
        self.assertIn("version.py", (ROOT / "bundle_py.py").read_text(encoding="utf-8"))

    def test_private_key_is_not_in_repo(self):
        licensing_src = (ROOT / "licensing.py").read_text(encoding="utf-8")
        self.assertIn("PUBLIC_KEY_B64", licensing_src)
        self.assertNotIn("BEGIN PRIVATE KEY", licensing_src)
        self.assertNotIn("license_private", licensing_src)
        issue = (ROOT / "scripts" / "issue_license.py").read_text(encoding="utf-8")
        self.assertIn("keygen", issue)
        self.assertIn("Ed25519", issue)

    def test_shared_signing_vector_matches_python(self):
        vector = json.loads(
            (ROOT / "tests" / "fixtures" / "license_vector.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            licensing.canonical_payload(vector["payload"]).decode("utf-8"),
            vector["canonical"],
        )
        self.assertNotEqual(vector["public_key_b64"], licensing.PUBLIC_KEY_B64)
        with mock.patch.dict(
            os.environ, {"AUDIO_SEPARATOR_LICENSE_PUBKEY": vector["public_key_b64"]}
        ):
            info = licensing.inspect_key(vector["key"], now=1_700_000_100)
        self.assertEqual(info["email"], "ana@example.com")
        self.assertEqual(info["sid"], "preapproval-test-001")
        self.assertEqual(info["exp"], 1703000000)


class SubscriptionRefreshTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name) / "data"
        self.data.mkdir()
        self.private, self.pub = _keypair()
        self.env = {
            "AUDIO_SEPARATOR_DATA": str(self.data),
            "AUDIO_SEPARATOR_LICENSE_PUBKEY": self.pub,
            "AUDIO_SEPARATOR_LICENSE_SERVER": "https://license.test",
        }
        self._patch = mock.patch.dict(os.environ, self.env, clear=False)
        self._patch.start()
        self.addCleanup(self._patch.stop)
        started = int(time.time()) - 10 * 86400
        now = int(time.time())
        licensing._write_json(
            licensing.trial_path(),
            {
                "started_at": started,
                "last_seen": now,
                "mac": licensing._trial_mac(started, now),
            },
        )

    def test_grace_keeps_premium_as_renewal_pending(self):
        now = int(time.time())
        key = _issue(
            self.private,
            exp=now + 2 * 86400,
            pend=now - 60,
            sid="sub-grace",
        )
        licensing.activate(key)
        ent = licensing.current_entitlement()
        self.assertTrue(ent.premium)
        self.assertEqual(ent.subscription_state, licensing.STATE_PENDING)
        self.assertIn("renovación pendiente", licensing.status_markdown())

    def test_expired_subscription_falls_back_to_free_and_keeps_files(self):
        now = int(time.time())
        song = self.data / "mi-cancion.wav"
        song.write_bytes(b"RIFF")
        key = _issue(self.private, exp=now - 10, pend=now - 86400, sid="sub-old")
        path = licensing.license_path()
        activated_at = now - 40 * 86400
        licensing._write_json(
            path,
            {
                "key": key,
                "activated_at": activated_at,
                "email": "ana@example.com",
                "mac": licensing._license_mac(key, activated_at),
            },
        )
        ent = licensing.current_entitlement()
        self.assertFalse(ent.premium)
        self.assertEqual(ent.plan, "free")
        self.assertEqual(ent.subscription_state, licensing.STATE_EXPIRED)
        self.assertIn("venc", licensing.status_markdown().lower())
        self.assertTrue(song.is_file())
        self.assertEqual(song.read_bytes(), b"RIFF")

    def test_refresh_replaces_key_when_server_returns_a_new_one(self):
        now = int(time.time())
        old = _issue(self.private, exp=now + 86400, pend=now + 3600, sid="sub-1")
        licensing.activate(old)
        new = _issue(self.private, exp=now + 40 * 86400, pend=now + 31 * 86400, sid="sub-1")
        with mock.patch.object(licensing, "_post_json", return_value={"ok": True, "key": new}):
            ent = licensing.maybe_refresh(force=True)
        self.assertTrue(ent.premium)
        stored = json.loads((self.data / "license.json").read_text(encoding="utf-8"))
        self.assertEqual(stored["key"], new)

    def test_refresh_offline_keeps_working_until_exp(self):
        now = int(time.time())
        key = _issue(self.private, exp=now + 10 * 86400, pend=now + 5 * 86400, sid="sub-off")
        licensing.activate(key)
        with mock.patch.object(licensing, "_post_json", return_value=None):
            ent = licensing.maybe_refresh(force=True)
        self.assertTrue(ent.premium)
        self.assertEqual(ent.plan, "premium")

    def test_restore_asks_server_to_resend_email(self):
        with mock.patch.object(
            licensing, "_post_json", return_value={"ok": True}
        ) as posted:
            message = licensing.restore_purchase("ana@example.com")
        posted.assert_called_once()
        self.assertIn("reenviamos", message.lower())
        with self.assertRaises(licensing.LicenseError):
            licensing.restore_purchase("no-es-email")


if __name__ == "__main__":
    unittest.main()
