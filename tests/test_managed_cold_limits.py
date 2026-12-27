"""Pin a scheduler target from a separate cold deployment. No NPU required."""
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from vllm_ascend_hotreload.live import reference
from vllm_ascend_hotreload.managed.cli import message, parse
from vllm_ascend_hotreload.managed.controller import Controller

PRIOR = {"max_num_active_reqs": 8, "max_num_scheduled_tokens": 2048}
TARGET = dict(PRIOR, max_num_active_reqs=4)
MSG = {"action": "limits-reference", "prior": PRIOR, "on_busy": "refuse", "request_id": "cold.1"}


def receipt():
    output = "b" * 64
    meta = {"prior": PRIOR.copy(), "desired": TARGET.copy(), "deployment": "tp2-stock", "output": output}
    return {"instance": "one", "epoch": 0, "request_id": "cold.1", "code": "REFERENCE",
            "first": {"output": output}, "repeat": {"output": output},
            "evidence": meta, "pin": reference._hash(meta)}


class Difference(unittest.TestCase):
    def test_changed_positions_are_per_wave_per_replica_and_bounded(self):
        a, b = "a" * 64, "b" * 64
        left = {"tokens": [[a] * 4, [a] * 12]}
        right = {"tokens": [[a, a, a, b], [b] * 12]}
        report = reference.limit_difference(left, right, 2)
        self.assertEqual(report["code"], "TOKENS_CHANGED")
        self.assertEqual(report["compared_requests"], 16)
        self.assertEqual(report["changed_token_sequences"], 13)
        self.assertEqual(len(report["examples"]), 8)
        self.assertEqual(report["examples"][0], {"wave": 0, "dp": 1, "request": 1})
        self.assertEqual(report["examples"][-1], {"wave": 1, "dp": 1, "request": 0})

    def test_score_drift_requires_matching_token_digests(self):
        sample = {"tokens": [["a" * 64, "b" * 64]], "output": "c" * 64}
        report = reference.limit_difference(sample, dict(sample, output="d" * 64), 2)
        self.assertEqual(report["code"], "SCORES_OR_RANKS_CHANGED")
        self.assertEqual(report["changed_token_sequences"], 0)
        self.assertEqual(reference.limit_difference(sample, sample, 2), {"code": "UNCLASSIFIED"})
        for broken in [None, [], [[]], ["x"], [[None, None]], [["bad", "bad"]], [["a" * 64]]]:
            unknown = reference.limit_difference(sample, {"tokens": broken}, 2)
            self.assertEqual(unknown, {"code": "UNCLASSIFIED"})
        for count in [0, 3, True, None]:
            self.assertEqual(reference.limit_difference(sample, sample, count), {"code": "UNCLASSIFIED"})


class Configuration(unittest.TestCase):
    def test_limit_reference_flags(self):
        args = parse(["--target", "cold", "limits-reference", "--prior-max-num-active-reqs", "8",
                      "--prior-max-num-scheduled-tokens", "2048", "--request-id", "cold.1", "--json"])
        self.assertEqual({"action": args.action, **message(args)}, MSG)
        args.prior_long_prefill_token_threshold = 0
        self.assertEqual(message(args)["prior"]["long_prefill_token_threshold"], 0)
        native = ["vllm", "serve", "model", "--max-num-active-seqs", "4"]
        opt = parse(["serve", "--name", "test", "--limits-profile", "tp2-stock",
                     "--limits-pin", "f" * 64, "--", *native])
        self.assertEqual((opt.limits_profile, opt.limits_pin, opt.native), ("tp2-stock", ["f" * 64], native))
        opt = parse(["serve", "--name", "test", "--limits-profile", "tp2-stock",
                     "--limits-ref", "/trusted", "--", *native])
        self.assertEqual((opt.limits_ref, opt.native), ("/trusted", native))

    def test_signing_domain_is_independent_and_default_has_no_effect(self):
        env = {"RSI_LIVE_PROFILE": "random-session", "RSI_LIVE_LIMITS_REFS": "a" * 64}
        original = dict(env)
        reference.configure(env, None, [])
        self.assertEqual(env, original)
        reference.configure(env, "tp2-stock", [])
        self.assertEqual(env["RSI_LIVE_PROFILE"], "random-session")
        self.assertEqual(env["RSI_LIVE_LIMITS_REFS"], "")
        reference.configure(env, "tp2-stock", ["b" * 64])
        with patch.dict(os.environ, env):
            self.assertEqual(reference.profile(), "tp2-stock")
            self.assertEqual(reference.references(), {"b" * 64})

    def test_untrusted_parameters_and_evidence_do_not_pass(self):
        for name, pins in [(None, ["a" * 64]), ("a b", []), ("a", ["bad"]), ("a", ["f" * 64] * 33)]:
            with self.assertRaises(ValueError):
                reference.configure({}, name, pins)
        for prior in [None, {}, TARGET | {"other": 2}, dict(PRIOR, max_num_active_reqs=True),
                      dict(PRIOR, long_prefill_token_threshold=-1), dict(PRIOR, max_num_scheduled_tokens=0)]:
            self.assertFalse(reference.valid_prior(prior))
        self.assertTrue(reference.confirmed(receipt(), PRIOR))
        for key in ("first", "repeat", "pin", "evidence"):
            invalid = receipt()
            del invalid[key]
            self.assertFalse(reference.confirmed(invalid, PRIOR))
        invalid = receipt()
        invalid["evidence"]["desired"]["max_num_active_reqs"] = 2
        self.assertFalse(reference.confirmed(invalid, PRIOR))
        self.assertFalse(reference.confirmed(receipt(), TARGET))


@unittest.skipUnless(os.name == "posix", "private local approval store")
class LimitStore(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.store = self.root / "trusted"
        self.store.mkdir(mode=0o700)
        self.pin = receipt()["pin"]
        self.path = self.store / (self.pin + ".json")
        self.record = {"code": "REFERENCE", "revision": 0, "profile": "tp2-stock",
                       "evidence": receipt(), "pin": self.pin}
        env = {}
        reference.configure(env, "tp2-stock", [], receipt=self.store)
        with patch.dict(os.environ, env):
            self.control = SimpleNamespace(limit_store=reference.approval_store(), profile="tp2-stock",
                                           instance="live", limit_pins=reference.references())

    def publish(self):
        self.path.write_text(json.dumps(self.record))
        self.path.chmod(0o600)

    def test_live_enrollment_and_removal_are_seen_without_restarting(self):
        self.assertEqual(reference.approval(self.control, self.pin), "MISSING")
        self.publish()
        self.assertEqual(reference.approval(self.control, self.pin), "APPROVED")
        self.assertEqual(reference.approval(self.control, "0" * 64), "MISSING")
        self.control.instance = "one"
        self.assertEqual(reference.approval(self.control, self.pin), "INVALID")
        self.control.instance = "live"
        self.path.unlink()
        self.assertEqual(reference.approval(self.control, self.pin), "MISSING")

    def test_reread_rejects_changed_or_misfiled_receipts(self):
        self.publish()
        env = {}
        reference.configure(env, "tp2-stock", [], receipt=self.path)
        self.assertEqual(env["RSI_LIVE_LIMITS_REFS"], self.pin)
        for profile, path in (("other", self.path), (None, self.store), ("tp2-stock", "")):
            with self.assertRaises(ValueError):
                reference.configure({}, profile, [], receipt=path)
        with self.assertRaises(ValueError):
            reference.configure({}, "tp2-stock", [], receipt=self.store, workspace=self.root)
        self.record["evidence"]["repeat"]["output"] = "a" * 64
        self.publish()
        self.assertEqual(reference.approval(self.control, self.pin), "INVALID")
        self.record["evidence"] = receipt()
        self.record["revision"] = 1
        self.publish()
        self.assertEqual(reference.approval(self.control, self.pin), "INVALID")
        self.record["revision"] = 0
        self.record["evidence"]["evidence"]["desired"]["max_num_active_reqs"] = 3
        self.record["pin"] = self.record["evidence"]["pin"] = reference._hash(self.record["evidence"]["evidence"])
        self.publish()
        self.assertEqual(reference.approval(self.control, self.pin), "INVALID")

    def test_permissions_links_and_directory_replacement_fail_closed(self):
        self.publish()
        self.path.chmod(0o666)
        self.assertEqual(reference.approval(self.control, self.pin), "INVALID")
        self.path.chmod(0o600)
        other = self.root / "outside"
        self.path.rename(other)
        self.path.symlink_to(other)
        self.assertEqual(reference.approval(self.control, self.pin), "INVALID")
        self.store.rename(self.root / "old")
        self.store.mkdir(mode=0o700)
        self.publish()
        self.assertEqual(reference.approval(self.control, self.pin), "INVALID")


@unittest.skipUnless(os.name == "posix", "fsynced Unix receipt directory")
class Calibration(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        c = self.controller = Controller(Path(tmp.name).resolve())
        self.state = {"instance": "one", "revision": 0, "code": "READY",
                      "requests": 0, "features": {}, "startup_limits": TARGET}
        c.discover = AsyncMock(return_value=[(None, self.state)])
        c.request = AsyncMock(return_value=receipt())

    async def test_replay_is_free_and_not_a_publication(self):
        c = self.controller
        r = await c.handle(MSG)
        self.assertEqual((r["code"], r["revision"], r["pin"]), ("REFERENCE", 0, receipt()["pin"]))
        self.assertEqual(await c.handle(MSG), {**r, "replayed": True})
        self.assertEqual(await c.handle({"action": "receipt", "request_id": "cold.1"}), r)
        self.assertEqual((await c.handle(dict(MSG, prior=TARGET)))["code"], "REQUEST_CONFLICT")
        self.assertEqual((await c.handle(dict(MSG, request_id="cold.2")))["code"], "COLD_START_REQUIRED")
        self.assertEqual(c.transactions_started, 1)
        self.assertFalse(c.history)
        c.request.assert_awaited_once()

    async def test_no_implicit_drain_or_warm_service(self):
        self.state["requests"] = 1
        c = self.controller
        self.assertEqual((await c.handle(MSG))["code"], "BUSY")
        self.state["requests"] = 0
        self.assertEqual((await c.handle(dict(MSG, prior={})))["code"], "INVALID_PRIOR")
        self.state["revision"] = 1
        self.assertEqual((await c.handle(MSG))["code"], "COLD_START_REQUIRED")
        self.assertEqual(c.transactions_started, 0)
        c.request.assert_not_awaited()

    async def test_mismatch_does_not_issue_a_pin(self):
        broken = deepcopy(receipt())
        broken["repeat"]["output"] = "7" * 64
        self.controller.request.return_value = broken
        result = await self.controller.handle(MSG)
        self.assertEqual(result["code"], "RECOVERY_REQUIRED")
        self.assertNotIn("pin", result)
        self.assertEqual(self.controller.uncertain, "cold.1")
