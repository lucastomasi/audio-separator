"""CPU thread defaults used by Entrenar."""
import os
import unittest
from unittest import mock

import cpu_threads
import rvc_train


class CpuThreadTests(unittest.TestCase):
    def test_four_core_uses_four_threads(self):
        env = {
            "AUDIO_SEPARATOR_CPU_THREADS": "",
            "OMP_NUM_THREADS": "",
            "MKL_NUM_THREADS": "",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            os.environ.pop("AUDIO_SEPARATOR_CPU_THREADS", None)
            os.environ.pop("OMP_NUM_THREADS", None)
            os.environ.pop("MKL_NUM_THREADS", None)
            with mock.patch("os.cpu_count", return_value=4):
                self.assertEqual(cpu_threads.default_cpu_threads(), "4")

    def test_train_run_does_not_force_two_threads(self):
        import inspect

        src = inspect.getsource(rvc_train._run)
        self.assertIn("default_cpu_threads", src)
        self.assertNotIn('or "2"', src)
        self.assertNotIn("or '2'", src)
