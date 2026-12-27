"""A plan can only consume a compatible operator-supplied cold reference."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from vllm_ascend_hotreload.live.family import definition_site, validate_family
from vllm_ascend_hotreload.managed import restart_reference as ref
from vllm_ascend_hotreload.managed.planner import Rejected, digest

NATIVE = ["vllm", "serve", "/model", "--port", "8000", "--tensor-parallel-size", "2"]
PROFILE = "release-v2"
SNAPSHOT = "a" * 64
TARGETS = ["model.forward", "runner.sample"]


def receipt(snapshot=SNAPSHOT, targets=TARGETS):
    canary = {"output": "b"*64, "logits": ["d"*64, "c"*64]}
    meta = {"format": ref._FORMAT, "deployment": PROFILE, "launch": ref._launch(NATIVE), "snapshot": snapshot,
            "model": "e"*64, "receivers": digest(targets), "tp": 2, "canary": deepcopy(canary)}
    pin = digest(meta)
    return {"code": "REFERENCE", "profile": PROFILE, "revision": 0, "pin": pin,
            "evidence": {"code": "REFERENCE", "pin": pin, "evidence": meta, "first": canary,
                         "repeat": deepcopy(canary), "receiver_count": len(targets)}}


class ApprovalTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=Path.cwd() if os.name == "nt" else None)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.work = self.root / "edit"
        self.refs = self.root / "approved"
        self.work.mkdir()
        self.refs.mkdir(mode=0o700)
        self.path = self.refs / (SNAPSHOT + ".json")
        self.env = {}

    def write(self, data=None):
        self.path.write_text(json.dumps(data or receipt()), encoding="utf-8")
        self.path.chmod(0o600)

    def configure(self, path, native=NATIVE, profile=PROFILE, workspace=True):
        return ref.configure(self.env, self.root, native, None, profile, path, self.work if workspace else None)

    def test_late_reference_cannot_switch_a_saved_approval(self):
        policy = self.configure(self.refs)
        self.assertNotIn(ref._APPROVED, self.env)
        with self.assertRaises(Rejected) as exc:
            ref.authorized(policy, SNAPSHOT, TARGETS)
        self.assertEqual(exc.exception.code, "REFERENCE_REQUIRED")
        self.assertEqual(exc.exception.report["filename"], self.path.name)
        self.write()
        pin = ref.authorized(policy, SNAPSHOT, TARGETS)
        self.assertEqual(pin, receipt()["pin"])
        for targets in (TARGETS[:1], TARGETS[::-1]):
            with self.assertRaises(Rejected):
                ref.authorized(policy, SNAPSHOT, targets)
        spec = {"site": definition_site(TARGETS, SNAPSHOT, pin), "kind": "python", "variant": "a" * 64,
                "targets": TARGETS}
        validate_family(spec)
        for modified in (spec["site"] + ".", spec["site"] + ".x", spec["site"][:-1]):
            with self.assertRaises(ValueError):
                validate_family(dict(spec, site=modified))
        self.write(receipt(snapshot="f"*64))
        with self.assertRaises(Rejected) as exc:
            ref.authorized(policy, SNAPSHOT, TARGETS)
        self.assertEqual(exc.exception.code, "TARGET_MISMATCH")

    def test_static_file_freezes_approved_pin_and_checks_runtime_identity(self):
        self.write()
        cfg = self.configure(self.path, [*NATIVE[:4], "9001", *NATIVE[5:]])
        self.path.unlink()
        self.assertEqual(ref.authorized(cfg, SNAPSHOT, TARGETS), receipt()["pin"])
        with self.assertRaises(Rejected):
            ref.authorized(cfg, "f"*64, TARGETS)
        self.write()
        for native in ([*NATIVE[:-1], "4"], [*NATIVE, "--enforce-eager"], ["vllm", "serve", "/other"]):
            with self.assertRaises(ValueError):
                self.configure(self.path, native)
        with self.assertRaises(ValueError):
            self.configure(self.path, profile="another")
        with self.assertRaises(ValueError):
            self.configure(self.path, workspace=False)
        with self.assertRaises(ValueError):
            self.configure(self.work)
        with self.assertRaises(ValueError):
            ref.configure({}, self.root, NATIVE, self.work, PROFILE, None, self.work)
        self.configure(None, profile=None)
        self.assertFalse(self.env)

    def test_unstable_unpinned_malformed_or_truncated_cold_evidence(self):
        def changed(key, value):
            data = receipt()
            data["evidence"][key] = value
            return data
        cases = [dict(receipt(), revision=True), dict(receipt(), revision=1), dict(receipt(), pin="1"*64),
                 changed("repeat", {}), changed("code", "OK"), changed("receiver_count", False)]
        for data in cases:
            self.write(data)
            with self.assertRaises(ValueError):
                self.configure(self.path)
        for raw in (b"[]", b"{}", b"{", b"x"*65537):
            self.path.write_bytes(raw)
            with self.assertRaises(ValueError):
                self.configure(self.path)

    @unittest.skipUnless(os.name == "posix", "POSIX ownership and symbolic links")
    def test_reject_link_or_replaced_directory(self):
        policy = self.configure(self.refs)
        outside = self.root / "other.json"
        outside.write_text(json.dumps(receipt()))
        self.path.symlink_to(outside)
        with self.assertRaises(Rejected):
            ref.authorized(policy, SNAPSHOT, TARGETS)
        self.refs.rename(self.root / "old")
        self.refs.mkdir(mode=0o700)
        self.write()
        with self.assertRaises(Rejected):
            ref.authorized(policy, SNAPSHOT, TARGETS)
        self.refs.chmod(0o777)
        with self.assertRaises(ValueError):
            self.configure(self.refs)

    def test_fail_closed_on_replaced_reference_after_authorization(self):
        from types import SimpleNamespace
        from vllm_ascend_hotreload.live.transaction import Refused
        cfg = self.configure(self.refs)
        data = receipt()
        self.write(data)
        pin = ref.authorized(cfg, SNAPSHOT, TARGETS)
        engine = SimpleNamespace(history=[], group=None)
        spec = {"site": definition_site(TARGETS, SNAPSHOT, pin), "targets": TARGETS}
        context = dict(data["evidence"]["evidence"])
        context.pop("canary")
        with patch.dict(os.environ, self.env), patch.object(ref, "context", return_value=context):
            self.assertEqual(ref.expected(engine, [], spec)["pin"], pin)
            new = receipt()
            proof = new["evidence"]
            for key in (proof["repeat"], proof["first"], proof["evidence"]["canary"]):
                key["output"] = "9"*64
            proof["pin"] = new["pin"] = digest(proof["evidence"])
            self.write(new)
            with self.assertRaises(Refused):
                ref.expected(engine, [], spec)
            self.path.unlink()
            with self.assertRaises(Refused):
                ref.expected(engine, [], spec)
