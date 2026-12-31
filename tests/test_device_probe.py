"""A direct NPU check is distinguishable from a real request on every rank."""
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest

from vllm_ascend_hotreload.live import device_probe
from vllm_ascend_hotreload.managed.quick import compact
from vllm_ascend_hotreload.triton_variants.qwen4_inputs import MODULE


SITE = "runner.function." + MODULE + "._hc_gate_mix"


def stats():
    sample = {"operands": {"name": "_hc_gate_mix", "rows": [1, 2, 4, 8, 1023, 1024]},
              "before": "a" * 64, "after": "a" * 64, "unwrapped": "a" * 64, "calls": 6,
              "programs": {"1024": {"variant": {"c" * 64: 1}}}}
    return {"device_checks": {SITE: sample}, "member_calls": [6], "calls": 6,
            "joint": {"launches": {"variant": 1}, "binaries": {"c" * 64: 1}}}


class DeviceProbe(unittest.TestCase):
    def test_reject_wrong_program_and_partial_proofs(self):
        result = stats()
        validate = lambda: device_probe.verified(result, [SITE], [SITE], sealed=True)
        self.assertTrue(validate())
        for change in ({"unwrapped": "b" * 64}, {"calls": 0}, {"programs": {}},
                       {"programs": {"1024": {"variant": {"0" * 64: 1}}}}):
            with patch.dict(result["device_checks"][SITE], change):
                self.assertFalse(validate())
        self.assertFalse(device_probe.verified(result, [SITE], [], sealed=True))
        result["member_calls"][0] = 7
        self.assertFalse(validate())

    def test_only_absent_entries_are_exercised(self):
        m = NS(site=SITE, calls=1)
        value = {"before": "a" * 64, "operands": {"rows": [1, 2]}}
        obj = NS(joint=None, members=[m], device_checks={SITE: value})
        with patch.object(device_probe, "_sample") as sample:
            device_probe.exercise(obj)
            self.assertEqual(obj.device_checks, {})
            sample.assert_not_called()
            obj.device_checks[SITE] = value
            m.calls = 0
            sample.return_value = "b" * 64, {}
            with self.assertRaisesRegex(ValueError, "output changed"):
                device_probe.exercise(obj)
            sample.return_value = "a" * 64, {}
            with self.assertRaisesRegex(ValueError, "missed"):
                device_probe.exercise(obj)

    def test_summary_never_counts_private_calls_as_service_hits(self):
        plan = {"spec": {"site": "definitions.x", "targets": [SITE]},
                "runtime": {"kind": "python", "levels": ["L0", "L1"], "owner": "worker"},
                "modify": ["worker:0"],
                "verify": ["worker:0"], "source": {"launches": ["variant"]}}
        reply = {"code": "TRIAL_RESTORED", "plan": plan,
                 "evidence": {"operator_only": [SITE], "workers": [{"active": {"stats": deepcopy(stats())}}]}}
        summary = compact(reply)
        self.assertEqual(summary["workload_coverage"], "OPERATOR_ONLY")
        self.assertEqual(summary["coverage"]["calls"], 0)
        self.assertEqual(summary["coverage"]["hit_workers"], 0)
        self.assertEqual(summary["coverage"]["verified_workers"], 1)
        self.assertEqual(summary["coverage"]["operator_calls"], 6)
