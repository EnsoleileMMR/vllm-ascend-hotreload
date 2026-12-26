"""An identical completion alone cannot establish cold implementation identity."""

import json
from pathlib import Path
import tempfile
import unittest

from benchmarks.live_cold import _ranks


class ColdReceipts(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.d = Path(root.name)
        self.spec = dict(kind="python", site="model.forward", variant="clone")
        self.active = dict(digest="a"*64)
        self.hot = dict(workers=[dict(rank=r, active=self.active, graph=dict(shapes=[1, 2])) for r in (0, 1)],
                        plan=dict(recapture=True))
        for r in (0, 1):
            self.write(r, False, dict(rank=r, digest=self.active["digest"], spec=self.spec, initial=dict(calls=0)))
            self.write(r, True, dict(current=True, installed=True, calls=6, capture_calls=2))

    def write(self, rank, final, data):
        suffix = ".final" if final else ""
        (self.d / f"cold-rank-{rank}{suffix}.json").write_text(json.dumps(data))

    def test_honest_participants(self):
        self.assertEqual(len(_ranks(self.d, self.spec, self.hot)), 2)

    def test_missing_final_evidence(self):
        (self.d / "cold-rank-1.final.json").unlink()
        with self.assertRaises(ValueError):
            _ranks(self.d, self.spec, self.hot)

    def test_one_rank_at_wrong_version(self):
        self.write(1, False, dict(rank=1, digest="b"*64, spec=self.spec, initial=dict(calls=0)))
        with self.assertRaises(ValueError):
            _ranks(self.d, self.spec, self.hot)

    def test_no_calls_drift_or_insufficient_recording(self):
        for extra in (dict(calls=0), dict(current=False), dict(errors=1), dict(capture_calls=1)):
            with self.subTest(extra=extra):
                self.write(0, True, dict(current=True, installed=True, calls=10, capture_calls=2) | extra)
                with self.assertRaises(ValueError):
                    _ranks(self.d, self.spec, self.hot)
