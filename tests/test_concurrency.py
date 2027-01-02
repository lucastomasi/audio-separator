"""Gradio queue: light UI stays free while a heavy job holds the CPU slot."""
import inspect
import unittest

import app
from ui_queue import DEFAULT_CONCURRENCY, HEAVY_CONCURRENCY_ID, LIGHT_CONCURRENCY_ID


class ConcurrencyConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = app.build_server()

    def test_default_queue_is_not_serialized(self):
        source = inspect.getsource(app.build_server)
        self.assertIn("queue_kwargs", source)
        self.assertGreaterEqual(DEFAULT_CONCURRENCY, 4)
        self.assertNotIn("default_concurrency_limit=1", source)

    def test_heavy_jobs_share_one_slot(self):
        found = {}
        for fn in self.demo.fns.values():
            name = fn.fn.__name__ if fn.fn is not None else ""
            if name in app.HEAVY_HANDLERS:
                found[name] = (
                    getattr(fn, "concurrency_id", None),
                    getattr(fn, "concurrency_limit", None),
                    getattr(fn, "queue", None),
                )
        self.assertIn("sound_separate", found)
        self.assertIn("rvc_job", found)
        self.assertIn("audio_downloader", found)
        self.assertIn("clone_voicestudio_job", found)
        self.assertIn("install_omni_job", found)
        for name, (cid, limit, queued) in found.items():
            self.assertEqual(cid, HEAVY_CONCURRENCY_ID, name)
            self.assertEqual(limit, 1, name)
            self.assertTrue(queued, name)

    def test_light_handlers_do_not_queue(self):
        light = {
            "lock_separate_button",
            "lock_convert_button",
            "lock_train_button",
            "_cancel_jobs",
            "_open_folder",
            "refresh_library_ui",
            "activate_license_job",
            "probe_voicestudio_job",
            "_boot_ui",
        }
        seen = set()
        for fn in self.demo.fns.values():
            name = fn.fn.__name__ if fn.fn is not None else ""
            if name in light:
                seen.add(name)
                self.assertFalse(fn.queue, name)
                self.assertEqual(fn.concurrency_id, LIGHT_CONCURRENCY_ID, name)
        self.assertTrue(light.issubset(seen), light - seen)

    def test_cancel_is_wired_and_unqueued(self):
        names = [
            fn.fn.__name__
            for fn in self.demo.fns.values()
            if fn.fn is not None
        ]
        self.assertIn("_cancel_jobs", names)
        source = inspect.getsource(app.get_gui)
        self.assertIn("job_cancel_btn.click", source)
        self.assertIn("occupancy.cancel_current", source)
