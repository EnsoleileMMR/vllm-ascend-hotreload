"""CPU dispatch doubles. Tests use the production ownership and temporary window implementation."""
import asyncio
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from tests import test_joint_revision as joint
from vllm_ascend_hotreload.atomic import evidence
from vllm_ascend_hotreload.live import active_window, tool_window, packages
from vllm_ascend_hotreload.live.plan import Plan
from vllm_ascend_hotreload.managed import definition_plan, restart
from vllm_ascend_hotreload.managed.source import lookup_targets


class AtomicKernel(unittest.TestCase):
    setUp = joint.Revision.setUp
    install = joint.Revision.install

    def updated(self, code=None, *, enroll=None):
        from vllm_ascend_hotreload.live.dependencies import index

        async def find(message):
            row = message["identity"]
            if row["kind"] == "jit_consumers":
                aliases = {}
                return {"code": "OK", "matches": index.consumers(row["symbols"], aliases_out=aliases),
                        "jit_aliases": aliases}
            return {"code": "OK", **lookup_targets(self.sites, **message)}

        root = str(self.ws.root)
        current = getattr(self, "active", None)
        if code is not None:
            (self.repo / joint.PATH).write_text(code)
            frozen = None
        else:
            base = self.ws._git("rev-parse", self.ws.base+"^{tree}").decode().strip()
            frozen = restart.Snapshot(base, ())
        plan = asyncio.run(definition_plan.resolve(self.ws, {"worktree": root, "auto_resolve": True,
            "atomic": True}, int(bool(current)), find, current=current, frozen=frozen, reconcile=bool(current)))
        self.assertEqual(plan["code"], "OK")
        spec = plan["spec"]
        contract = Plan("python", spec["site"], spec["variant"], ("L0", "L1"), (), False, tuple(spec["targets"]), ())
        self.active = dict(plan, runtime=contract.to_dict(), base_revision=0)
        previous = getattr(self, "patch", None)
        self.patch = packages.build_family(contract, self.sites, plain=True, prior=previous.joint if previous else None)
        self.assertFalse(self.patch.probes)
        self.assertFalse(self.patch.joint.probes.entries)
        if enroll is not None:
            from vllm_ascend_hotreload.atomic.base import enroll as remember
            remember(enroll, self.patch)
        self.patch.install_plain()
        self.addCleanup(self.patch.restore)
        self.owner = NS(role="worker", active=self.patch, active_plan=contract, layers=[], stage="clean",
                        recovery_tx=None, pending=None, tx=None, parent_probe=None, observer=None, replay=None)

    def observe(self, *, wrong=False, no_launch=False):
        name = joint.NAME+".first"
        req = dict(window_id="one", checks=["kernel"], objects=[name], atomic=True, watch_retired=True)
        obj = active_window.describe(self.patch, self.owner.active_plan)
        win = tool_window.Window(req)
        with patch.object(joint.Kernel, "arg_names", ("x", "BLOCK"), create=True):
            win.start(self.owner, req, [obj])
            try:
                if wrong:
                    self.module.first[(1,)]([7], BLOCK=72)
                elif not no_launch:
                    self.assertEqual(self.alias([7]), 16)
            finally:
                proof = win.finish()["0"]
        self.assertFalse(proof["probes"])
        self.assertTrue(self.patch._owned())
        return {check: evidence.kernel("triton."+check, name, proof, False)
                for check in ("launch", "params", "artifact", "retired")}

    def test_real_slot_parameter_and_retired_scope(self):
        text = joint.BASE.replace("import triton", "import triton\n_BLOCK = 64").replace(
            "first(x):", "first(x, BLOCK):").replace("first[(1,)](x)", "first[(1,)](x, BLOCK=_BLOCK)")
        self.install(text)
        self.updated(text.replace("64", "128"))
        self.assertEqual(self.module._BLOCK, 128)
        self.assertEqual(self.observe(no_launch=True)["launch"]["result"], "NOT_HIT")
        one = self.observe()
        self.assertEqual(one["launch"]["result"], "HIT")
        self.assertEqual(one["params"]["result"], "MATCH")
        self.assertEqual(one["artifact"]["result"], "OBSERVED")
        self.assertEqual(one["params"]["launches"][0]["parameters"], {"BLOCK": 128})
        self.assertEqual(one["retired"]["count"], 0)
        self.assertEqual(self.observe(wrong=True)["params"]["result"], "PARAMETER_MISMATCH")
        self.assertEqual(self.module._BLOCK, 128)
        self.updated()
        self.assertEqual(self.module._BLOCK, 64)
        self.assertEqual(self.observe()["params"]["launches"][0]["parameters"], {"BLOCK": 64})

    def test_replay_does_not_imply_capture_or_coverage(self):
        g = dict(rebuilds=5, entries={"a": 17, "b": 22}, replays={"a": 1, "b": 2},
                 terminal_replays={"b": 1, "a": 2})
        rank = {"graph": g}
        events = list(evidence.graph("graph.replay", rank, rank, None, set(), {}))
        self.assertTrue(all(e["result"] == "GRAPH_MISMATCH" for e in events))
        self.assertEqual(next(evidence.graph("graph.capture", rank, rank, ["b"], {"k"}, {}))["result"],
                         "NOT_RECORDED")
        g["replays"] = g["terminal_replays"] = {"b": 1}
        hit = next(evidence.graph("graph.replay", rank, rank, ["a"], set(), {}))
        self.assertEqual((hit["result"], hit["observed_descriptors"]), ("NOT_HIT", ["b"]))

    def test_base_triton_after_restore_only_enrolled_identity(self):
        from vllm_ascend_hotreload.atomic import base
        text = joint.BASE.replace("import triton", "import triton\n_BLOCK = 64").replace(
            "first(x):", "first(x, BLOCK):").replace("first[(1,)](x)", "first[(1,)](x, BLOCK=_BLOCK)")
        self.install(text)
        original = self.module.first
        owner = NS(role="worker", active=None, layers=[], pending=None, tx=None, sites={}, stage="clean",
                   recovery_tx=None, parent_probe=None, observer=None, replay=None)
        self.updated(text.replace("64", "128"), enroll=owner)
        name = joint.NAME+".first"
        self.assertIn(name, base.available(owner))
        # Installation leaves only the main branch's weak V0 registry. The
        # proof must be reconstructed in a requested observation window.
        self.assertFalse(hasattr(self.patch, "_cold_bindings"))
        self.owner._base_launchers = owner._base_launchers
        self.owner.status = lambda: {}
        self.assertNotIn("cold_bindings", tool_window.inspect(self.owner, {})["active_slots"][0])
        request = dict(atomic=True, checks=["kernel"], selection=dict(parameters=["BLOCK"]), objects=[name])
        slot, = tool_window.inspect(self.owner, request)["active_slots"]
        self.assertEqual(slot["cold_bindings"], {name: owner._base_launchers[name][2]})
        with patch.object(self.patch, "anchored", True, create=True):
            self.assertEqual(base.cold_links(self.owner, self.patch, [name]), {})
        with patch.object(self.owner, "before", object(), create=True):
            self.assertEqual(base.cold_links(self.owner, self.patch, [name]), {})
        with patch.object(self.module, "first", joint.Kernel(original.fn)):
            self.assertEqual(base.cold_links(self.owner, self.patch, [name]), {})
        self.assertEqual(base.cold_links(self.owner, self.patch, ["unrelated"]), {})
        gaps = {}
        self.assertFalse(base.entries(owner, [name], gaps))
        self.assertEqual(gaps[name], "STALE_TARGET")
        self.patch.restore()
        self.assertIs(self.module.first, original)
        gaps = {}
        entry, = base.entries(owner, [name, "not.enrolled"], gaps)
        self.assertEqual(gaps, {"not.enrolled": "NOT_MANAGED"})
        req = dict(window_id="again", base_observation=[name], objects=[name], atomic=True,
                   watch_retired=False, checks=["execution", "kernel"], selection={"parameters": ["BLOCK"]})
        win = tool_window.Window(req)
        view = base.describe(entry[0])
        self.assertEqual(view["origin"], "LIVE_BASE")
        with patch.object(joint.Kernel, "arg_names", ("x", "BLOCK"), create=True):
            win.start(owner, req, [view])
            try:
                self.alias([7])
            finally:
                proof = win.finish()["0"]
        self.assertFalse(proof["probes"])
        hit = evidence.kernel("triton.params", name, proof, False)
        self.assertEqual(hit["launches"][0]["parameters"]["BLOCK"], 64)
        self.assertNotIn("run", vars(original))
        with patch.object(self.module, "first", joint.Kernel(original.fn)):
            self.assertEqual(base._locate(owner, name)[1], "STALE_TARGET")
        self.assertEqual(base.describe(base.entries(owner, [name])[0][0]), view)
