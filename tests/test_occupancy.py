import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import occupancy


class OccupancyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.patch_data = mock.patch(
            "app_env.data_dir", return_value=self.root
        )
        self.patch_data.start()
        self.addCleanup(self.patch_data.stop)
        occupancy.clear_cancel()
        self.addCleanup(occupancy.clear_cancel)

    def test_acquire_and_snapshot(self):
        with mock.patch.object(occupancy, "_ps_commands", return_value=""):
            occupancy.acquire(occupancy.HOLD_CONVERT)
            snap = occupancy.snapshot()
        self.assertIsNotNone(snap)
        self.assertEqual(snap.holder, occupancy.HOLD_CONVERT)
        occupancy.release(occupancy.HOLD_CONVERT)
        with mock.patch.object(occupancy, "_ps_commands", return_value=""):
            self.assertIsNone(occupancy.snapshot())

    def test_convert_blocked_while_train_ps(self):
        ps = "python -m train.train -e voz_20260919 -sr 40k -f0 1\n"
        with mock.patch.object(occupancy, "_ps_commands", return_value=ps):
            with self.assertRaises(ValueError) as ctx:
                occupancy.acquire(occupancy.HOLD_CONVERT)
        self.assertIn("entrenamiento", str(ctx.exception))
        self.assertIn("Convertir", str(ctx.exception))

    def test_stale_lock_cleared_when_pid_dead(self):
        path = occupancy.lock_path()
        path.write_text(
            '{"holder": "train", "exp": "x", "pid": 99999999, "started": 1}',
            encoding="utf-8",
        )
        with mock.patch.object(occupancy, "_ps_commands", return_value=""):
            with mock.patch.object(occupancy, "_pid_alive", return_value=False):
                self.assertIsNone(occupancy.snapshot())
                self.assertFalse(path.is_file())

    def test_chords_blocks_convert(self):
        with mock.patch.object(occupancy, "_ps_commands", return_value=""):
            occupancy.acquire(occupancy.HOLD_CHORDS)
            with self.assertRaises(ValueError) as ctx:
                occupancy.acquire(occupancy.HOLD_CONVERT)
        self.assertIn("acordes", str(ctx.exception))
        occupancy.release(occupancy.HOLD_CHORDS)

    def test_uvr_blocks_chords(self):
        with mock.patch.object(occupancy, "_ps_commands", return_value=""):
            occupancy.acquire(occupancy.HOLD_UVR)
            with self.assertRaises(ValueError) as ctx:
                occupancy.acquire(occupancy.HOLD_CHORDS)
        self.assertIn("separando", str(ctx.exception))
        occupancy.release(occupancy.HOLD_UVR)

    def test_lock_path_under_data_dir(self):
        path = occupancy.lock_path()
        self.assertTrue(str(path).startswith(self.root))
        self.assertEqual(path.name, "occupancy.json")

    def test_exclusive_create_blocks_second_holder(self):
        with mock.patch.object(occupancy, "_ps_commands", return_value=""):
            occupancy.acquire(occupancy.HOLD_UVR)
            with mock.patch.object(occupancy, "snapshot", return_value=None):
                with self.assertRaises(ValueError):
                    occupancy.acquire(occupancy.HOLD_CONVERT)
        occupancy.release(occupancy.HOLD_UVR)

    def test_cancel_sends_sigterm_then_clears(self):
        occupancy.adopt(occupancy.HOLD_TRAIN, "voz", pid=999999, pgid=999999)
        with mock.patch.object(occupancy, "_pid_alive", return_value=True):
            with mock.patch.object(occupancy, "_kill_group") as killer:
                self.assertTrue(occupancy.cancel_current(timeout=0.2))
        self.assertTrue(killer.called)
        self.assertFalse(occupancy.lock_path().is_file())
        occupancy.clear_cancel()

    def test_cancel_does_not_kill_this_process(self):
        with mock.patch.object(occupancy, "_ps_commands", return_value=""):
            occupancy.acquire(occupancy.HOLD_UVR)
        with mock.patch.object(occupancy, "_kill_group") as killer:
            self.assertTrue(occupancy.cancel_current(timeout=0.2))
        killer.assert_not_called()
        self.assertTrue(occupancy.is_cancelled())
        occupancy.release(occupancy.HOLD_UVR)
        occupancy.clear_cancel()

    def test_youtube_blocks_separate(self):
        with mock.patch.object(occupancy, "_ps_commands", return_value=""):
            occupancy.acquire(occupancy.HOLD_YOUTUBE)
            with self.assertRaises(ValueError) as ctx:
                occupancy.acquire(occupancy.HOLD_UVR)
        self.assertIn("YouTube", str(ctx.exception))
        occupancy.release(occupancy.HOLD_YOUTUBE)

    def test_omni_blocks_convert(self):
        with mock.patch.object(occupancy, "_ps_commands", return_value=""):
            occupancy.acquire(occupancy.HOLD_OMNI)
            with self.assertRaises(ValueError) as ctx:
                occupancy.acquire(occupancy.HOLD_CONVERT)
        self.assertIn("VoiceStudio", str(ctx.exception))
        occupancy.release(occupancy.HOLD_OMNI)

    def test_idle_infer_worker_is_not_busy_convert(self):
        """Warm or leftover infer_worker.py must not block Separar/Entrenar."""
        ps = "/path/.venv-vc/bin/python -u /app/third_party/vc/infer_worker.py\n"
        with mock.patch.object(occupancy, "_ps_commands", return_value=ps):
            self.assertIsNone(occupancy.snapshot())
            occupancy.acquire(occupancy.HOLD_UVR)
        occupancy.release(occupancy.HOLD_UVR)
