"""Live job bar: stage, percent, ETA, skip-on-busy, reconnect."""
import tempfile
import time
import unittest
from unittest import mock

import job_progress


class JobProgressTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.patch = mock.patch("app_env.data_dir", return_value=tmp.name)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        job_progress.clear()
        self.addCleanup(job_progress.clear)

    def test_percent_and_eta_message(self):
        job_progress.start("separate", "Separando voz")
        job_progress.update(0.42, stage="Separando voz")
        text = job_progress.format_message()
        self.assertIn("Separando voz", text)
        self.assertIn("42%", text)
        self.assertIn("faltan", text)

    def test_unknown_percent_shows_elapsed(self):
        job_progress.start("convert", "Convirtiendo voz")
        time.sleep(0.05)
        snap = job_progress.snapshot()
        self.assertIsNone(snap["percent"])
        self.assertIn("Convirtiendo voz", snap["message"])
        self.assertRegex(snap["message"], r"\d+:\d{2}")

    def test_skip_counter_matches_busy_clicks(self):
        job_progress.note_busy_click()
        job_progress.note_busy_click()
        self.assertTrue(job_progress.take_skip())
        self.assertTrue(job_progress.take_skip())
        self.assertFalse(job_progress.take_skip())

    def test_reconnect_reads_disk_when_memory_idle(self):
        job_progress.start("separate", "Separando voz")
        job_progress.update(0.2, stage="Separando voz")
        path = job_progress.progress_path()
        self.assertTrue(path.is_file())
        job_progress._STATE["running"] = False
        with mock.patch("occupancy.snapshot", return_value=object()):
            snap = job_progress.reconnect_snapshot()
        self.assertTrue(snap["running"])
        self.assertIn("Separando voz", snap["message"])

    def test_wrap_progress_forwards_and_stores(self):
        seen = []

        def inner(frac, desc=None):
            seen.append((frac, desc))

        tracked = job_progress.wrap_progress(inner, "separate", "Separando voz")
        tracked(0.5, desc="Separando voz")
        self.assertEqual(seen, [(0.5, "Separando voz")])
        self.assertAlmostEqual(job_progress.snapshot()["percent"], 0.5)
