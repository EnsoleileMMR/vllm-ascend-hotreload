"""Linux process-lifetime samples are independent of NPU availability."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks import live_processes as monitor


def worker(rank, pid):
    return {"rank": rank, "resources": {"pid": pid}}


class ProcessTests(unittest.TestCase):
    def test_owner_and_topology(self):
        pids = {101: (90, 10), 102: (90, 11), 90: (80, 12), 300: (80, 1)}
        with patch.object(monitor, "identity", pids.__getitem__):
            self.assertEqual(monitor.roles(80, [worker(0, 300)]), {"api": 80, "engine_worker": 300})
            self.assertEqual(monitor.roles(80, [worker(0, 101), worker(1, 102)]),
                             {"api": 80, "engine": 90, "worker_0": 101, "worker_1": 102})
            for api, workers in ((10, [worker(0, 101)]), (80, [worker(0, 101), worker(1, 101)]),
                                 (80, [worker(0, 80)]), (80, [worker(1, 102)])):
                with self.assertRaises(ValueError):
                    monitor.roles(api, workers)

    def test_pid_reuse(self):
        with patch.object(monitor, "identity", return_value=(80, 42)), self.assertRaises(ValueError):
            monitor.counters(90, (80, 41))

    def test_lifecycle_finish(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            initial = dict(instance="same", rollback_target=None, workers=[worker(0, 90)])
            text = json.dumps(initial)
            (root / "initial.json").write_text(text)
            (root / "cycles.jsonl").touch()
            samples = root / "memory.jsonl"
            with patch.object(monitor, "identity", return_value=(80, 1)), \
                    patch.object(monitor, "counters", side_effect=[{"rss_kib": n} for n in (1, 2, 3, 6)]), \
                    patch.object(monitor.time, "sleep", lambda t: (root / "final.json").write_text(text)):
                result = monitor.monitor(root, 80, samples, 1, 30)
                self.assertEqual(result["samples"], 2)
                self.assertEqual(result["roles"]["engine_worker"]["rss_kib"]["growth"], 4)
                self.assertNotIn("pid", samples.read_text())
                with self.assertRaises(FileExistsError):
                    monitor.monitor(root, 80, samples, 1, 30)

    @unittest.skipUnless(Path("/proc/self/smaps_rollup").is_file(), "requires Linux smaps")
    def test_linux_accounting(self):
        pid = os.getpid()
        actual = monitor.counters(pid, monitor.identity(pid))
        self.assertGreater(actual["rss_kib"], 0)
        self.assertGreater(actual["vmas"], actual["threads"])
