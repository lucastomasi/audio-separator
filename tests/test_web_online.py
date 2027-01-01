"""Online web mode: auth, queue, daily limits, cleanup, isolation."""
from __future__ import annotations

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
import web_auth
import web_cleanup
import web_queue
from web_context import WebUser, bind_user, user_id_for_email


def _keypair():
    private = Ed25519PrivateKey.generate()
    pub = private.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    import base64

    return private, base64.b64encode(pub).decode("ascii")


def _issue(private, email="ana@example.com", exp=None):
    payload = {
        "v": 1,
        "email": email,
        "plan": "premium",
        "iat": int(time.time()),
        "exp": exp,
    }
    signature = private.sign(licensing.canonical_payload(payload))
    return licensing.encode_key(payload, signature)


def _write_wav(path, seconds=0.2, rate=8000):
    frames = int(seconds * rate)
    with wave.open(path, "w") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x00\x00" * frames)


class WebAuthTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.private, self.pub = _keypair()
        self.env = mock.patch.dict(
            os.environ,
            {
                "AUDIO_SEPARATOR_MODE": "web",
                "AUDIO_SEPARATOR_DATA": self.tmp.name,
                "AUDIO_SEPARATOR_MODELS": os.path.join(self.tmp.name, "models"),
                "AUDIO_SEPARATOR_SESSION_SECRET": "test-session-secret-value",
                "AUDIO_SEPARATOR_LICENSE_PUBKEY": self.pub,
                "AUDIO_SEPARATOR_COOKIE_SECURE": "1",
            },
            clear=False,
        )
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_valid_key_and_email_make_a_user(self):
        key = _issue(self.private, exp=int(time.time()) + 86400)
        user = web_auth.authenticate_license("ana@example.com", key)
        self.assertEqual(user.email, "ana@example.com")
        self.assertEqual(user.user_id, user_id_for_email("ana@example.com"))

    def test_wrong_email_is_rejected(self):
        key = _issue(self.private, exp=int(time.time()) + 86400)
        with self.assertRaises(web_auth.AuthError):
            web_auth.authenticate_license("otra@example.com", key)

    def test_expired_key_is_rejected(self):
        key = _issue(self.private, exp=int(time.time()) - 10)
        with self.assertRaises(web_auth.AuthError):
            web_auth.authenticate_license("ana@example.com", key)

    def test_session_roundtrip_and_cookie_flags(self):
        user = WebUser(user_id=user_id_for_email("ana@example.com"), email="ana@example.com")
        token = web_auth.issue_session(user)
        back = web_auth.read_session(token)
        self.assertEqual(back.email, "ana@example.com")
        header = web_auth.cookie_header(token)
        self.assertIn("HttpOnly", header)
        self.assertIn("Secure", header)
        self.assertIn("SameSite=Lax", header)

    def test_tampered_session_fails(self):
        user = WebUser(user_id=user_id_for_email("ana@example.com"), email="ana@example.com")
        token = web_auth.issue_session(user) + "x"
        with self.assertRaises(web_auth.AuthError):
            web_auth.read_session(token)

    def test_web_entitlement_is_premium_only_with_session(self):
        user = WebUser(user_id=user_id_for_email("ana@example.com"), email="ana@example.com")
        with bind_user(user):
            self.assertTrue(licensing.is_premium())
        self.assertFalse(licensing.is_premium())


class WebQueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.env = mock.patch.dict(
            os.environ,
            {
                "AUDIO_SEPARATOR_MODE": "web",
                "AUDIO_SEPARATOR_DATA": self.tmp.name,
                "AUDIO_SEPARATOR_DAILY_JOBS": "2",
            },
            clear=False,
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        web_queue.reset_for_tests()
        self.addCleanup(web_queue.reset_for_tests)

    def test_second_job_sees_queue_position(self):
        first = web_queue.enqueue("a" * 32, "separate")
        second = web_queue.enqueue("b" * 32, "convert")
        self.assertTrue(web_queue._take_if_head(first))
        snap = web_queue.snapshot_for("b" * 32)
        self.assertGreaterEqual(snap["waiting"], 1)
        text = web_queue.status_markdown("b" * 32)
        self.assertIn("cola", text.lower())
        web_queue.finish(first)
        self.assertTrue(web_queue._take_if_head(second))
        web_queue.finish(second)

    def test_daily_limit(self):
        uid = "c" * 32
        web_queue._bump_usage(uid)
        web_queue._bump_usage(uid)
        with self.assertRaises(web_queue.QueueError):
            web_queue.enqueue(uid, "separate")
        self.assertEqual(web_queue.remaining_today(uid), 0)

    def test_cancel_waiting_job(self):
        first = web_queue.enqueue("d" * 32, "separate")
        waiting = web_queue.enqueue("e" * 32, "separate")
        self.assertTrue(web_queue._take_if_head(first))
        self.assertTrue(web_queue.cancel_job(waiting.job_id, "e" * 32))
        web_queue.finish(first)


class WebCleanupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.env = mock.patch.dict(
            os.environ,
            {
                "AUDIO_SEPARATOR_MODE": "web",
                "AUDIO_SEPARATOR_DATA": self.tmp.name,
            },
            clear=False,
        )
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_sweeper_deletes_old_user_files_only(self):
        uid = user_id_for_email("ana@example.com")
        folder = Path(self.tmp.name) / "users" / uid
        folder.mkdir(parents=True)
        old = folder / "viejo.wav"
        fresh = folder / "nuevo.wav"
        _write_wav(str(old))
        _write_wav(str(fresh))
        old_time = time.time() - 90000
        os.utime(old, (old_time, old_time))
        result = web_cleanup.sweep_once(ttl=86400)
        self.assertGreaterEqual(result["removed"], 1)
        self.assertFalse(old.exists())
        self.assertTrue(fresh.exists())

    def test_users_are_isolated_on_disk(self):
        from app_env import data_dir

        ana = WebUser(user_id=user_id_for_email("ana@example.com"), email="ana@example.com")
        bob = WebUser(user_id=user_id_for_email("bob@example.com"), email="bob@example.com")
        with bind_user(ana):
            ana_dir = data_dir()
        with bind_user(bob):
            bob_dir = data_dir()
        self.assertNotEqual(ana_dir, bob_dir)
        self.assertIn(ana.user_id, ana_dir)
        self.assertIn(bob.user_id, bob_dir)


class WebUiCopyTests(unittest.TestCase):
    def test_desktop_source_keeps_abrir_carpeta(self):
        text = Path(__file__).resolve().parents[1].joinpath("app.py").read_text(encoding="utf-8")
        self.assertIn("Abrir carpeta", text)
        self.assertIn("Descargar zip", text)

    def test_disabled_copy_is_spanish(self):
        from web_mode import DISABLED_SONG, DISABLED_TRAIN, DISABLED_VOICESTUDIO, PRIVACY_NOTE

        self.assertIn("Mac", DISABLED_TRAIN)
        self.assertIn("ACE", DISABLED_SONG)
        self.assertIn("VoiceStudio", DISABLED_VOICESTUDIO)
        self.assertIn("24 horas", PRIVACY_NOTE)


if __name__ == "__main__":
    unittest.main()
