"""Runtime-free V3 domain tests and boundaries against dev/v0.2-test."""
import ast
from copy import deepcopy
import importlib.util
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, Mock

from vllm_ascend_hotreload.contracts import identity, wire
from vllm_ascend_hotreload.contracts.messages import Invalid
from vllm_ascend_hotreload.rollback import checks, history, point, receipts
from vllm_ascend_hotreload.verifier.v3 import evidence, selection, window
from vllm_ascend_hotreload.verifier.v3.reports import Store


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "vllm_ascend_hotreload"


class Boundaries(unittest.TestCase):
    def test_no_reverse_imports_even_in_function_bodies(self):
        # Guard against imports hidden inside runtime branches, including the
        # old atomic compatibility shims. The V2 facade is a composition root.
        for folder, allowed in (("contracts", {"contracts"}),
                                ("rollback", {"contracts", "rollback"}),
                                ("verifier/v3", {"contracts", "verifier"})):
            for path in (ROOT / PACKAGE / folder).glob("*.py"):
                if path.name == "__init__.py" and folder == "rollback":
                    continue
                package = PACKAGE + "." + folder.replace("/", ".")
                for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                    if isinstance(node, ast.ImportFrom):
                        base = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
                        imports = [base + "." + v.name for v in node.names]
                    elif isinstance(node, ast.Import):
                        imports = [v.name for v in node.names]
                    else:
                        continue
                    for name in imports:
                        if name.startswith(PACKAGE + "."):
                            self.assertIn(name.split(".")[1], allowed, (path.name, node.lineno, name))

    def test_imports_without_service_or_accelerator(self):
        for names, excluded in [
                ("verifier.client verifier.v3.window verifier.v3.recorded verifier.v3.reports",
                 "live managed atomic rollback tools verifier.light verifier.full"),
                ("rollback.client rollback.checks rollback.history rollback.receipts rollback.store",
                 "live managed atomic verifier tools"),
                ("atomic.observe atomic.service", "verifier.tools verifier.light verifier.active live.candidate")]:
            code = """
import importlib, sys
sys.path.insert(0, sys.argv[1])
pkg = 'vllm_ascend_hotreload.'
for name in sys.argv[2].split():
    importlib.import_module(pkg + name)
for name in [pkg + s for s in sys.argv[3].split()] + ['vllm', 'torch', 'torch_npu', 'triton']:
    if name in sys.modules:
        raise AssertionError(name)
"""
            result = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(ROOT), names, excluded],
                                    text=True, capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_old_imports_and_hash_domains(self):
        from vllm_ascend_hotreload.atomic import evidence as original, selection as selectors
        from vllm_ascend_hotreload.managed import planner, ipc
        from vllm_ascend_hotreload.verifier import model
        self.assertIs(original.project, evidence.project)
        self.assertIs(selectors.pack, selection.pack)
        self.assertEqual(set(selection.features()["verify_selectors"]),
                         {"binding", "execution", "parameters", "graph", "output",
                          "performance", "resources", "recovery"})
        doc = {"key": [True, 3]}
        self.assertEqual(ipc.encode(doc), identity.encode(doc) + b"\n")
        self.assertEqual(planner.digest(doc), wire.digest(doc))
        self.assertEqual(model.digest(doc), identity.digest(doc))
        self.assertNotEqual(wire.digest(doc), identity.digest(doc))

    def test_capture_does_not_enable_direct_probe(self):
        _, _, opened = window.options({"checks": ["triton.params"], "source": "capture"}, None)
        self.assertFalse(opened)
        payload, _, opened = window.options({"checks": ["triton.params", "graph.replay"]}, None)
        self.assertTrue(opened)
        self.assertEqual(payload["checks"], ["graph", "kernel"])
        _, _, opened = window.options({"checks": ["resources", "binding"]}, None)
        self.assertFalse(opened)

    def test_mismatch_is_an_observation_without_an_implicit_decision(self):
        measures = window.Measurements([[{}]], [9])
        rows = evidence.project({"checks": ["output.tokens"]}, {}, {"worker": []}, None,
                                {"ids": [[[1, 3]]]}, {"actual": {"ids": [[[1, 2]]]}},
                                {}, measures, False)
        self.assertEqual(rows[0]["result"], "OUTPUT_MISMATCH")
        self.assertEqual(rows[0]["first_diff_index"], 1)
        self.assertFalse(evidence.missing(rows))
        self.assertNotIn("rollback", rows[0])

    def test_report_storage_retains_no_mutable_inputs(self):
        book = Store()
        book.report_limit = 1
        doc = {"evidence_id": "one", "facts": [{"rank": 0}]}
        book.save_report(None, doc)
        doc["facts"][0]["rank"] = 3
        self.assertEqual(book.reports["one"].read()["facts"][0]["rank"], 0)
        book.save_report(None, {"evidence_id": "two"})
        self.assertEqual(book.retention("one")["evicted_by"], "REPORT_LIMIT")


class Clients(unittest.IsolatedAsyncioTestCase):
    async def test_one_command_per_operation(self):
        from vllm_ascend_hotreload.tools import Verifier, Rollback
        from vllm_ascend_hotreload.atomic import checkpoint_client, store
        from vllm_ascend_hotreload.rollback import client, store as checkpoints
        self.assertIs(checkpoint_client.Checkpoints, client.Checkpoints)
        self.assertIs(store.Store, checkpoints.Store)
        verifier, rollback = Verifier("dev", protocol=3), Rollback("dev", protocol=3)
        verifier.call = AsyncMock(return_value={"code": "NOT_HIT"})
        rollback.call = AsyncMock(return_value={"code": "RECOVERY_BLOCKED"})
        answer = await verifier.collect(binding=True, objects=["x"])
        self.assertEqual(answer["code"], "NOT_HIT")
        verifier.call.assert_awaited_once_with("collect", objects=["x"], selection={"binding": True},
                                              view_version=1)
        rollback.call.assert_not_awaited()
        await rollback.checkpoints.preflight("stable")
        rollback.call.assert_awaited_once_with("checkpoint.restore", checkpoint_id="stable", dry_run=True)
        rollback.call.reset_mock()
        await rollback.preflight(point_id="parent")
        rollback.call.assert_awaited_once_with("rollback.preflight", point_id="parent")
        verifier.call.assert_awaited_once()


class RecoveryPoint(unittest.TestCase):
    def setUp(self):
        self.spec = dict(site="definitions.test", variant="v2")
        self.point = point.stage(publication="pub", version="v2", revision=2, spec=self.spec, recapture=True,
                                 parent="v1", plan_id="plan", participants=[1, 2], runtime={"id": "verified"},
                                 reference_parent="v1-reference")
        self.state = dict(publication="pub", version="v2", revision=2, lineage=["v1", "v2"],
                          spec=self.spec, receipt=("digest", 200, dict(request_id="pub", code="COMMITTED",
                                                                    point_digest=wire.digest(self.point))))

    def test_identity_binds_receipt_and_version(self):
        point.validate(self.point, **self.state)
        for fields in [dict(publication="other"), dict(version="v1"), dict(revision=3),
                       dict(spec={}), dict(lineage=["v0", "v2"]), dict(receipt=()),
                       dict(receipt=("digest", 200, dict(self.state["receipt"][2], request_id="other")))]:
            with self.subTest(fields=fields), self.assertRaises(point.IntegrityError):
                point.validate(self.point, **dict(self.state, **fields))
        with self.assertRaises(point.IntegrityError):
            point.validate(dict(self.point, runtime={}), **self.state)
        with self.assertRaises(point.IntegrityError):
            point.validate(None, **self.state)

    def test_preflight_is_read_only_and_missing_rank_cannot_grant_undo(self):
        info = point.describe(self.point, version="v2", revision=2, gate_open=True, pending=False,
                              isolated=False, consumed=False, detail=True)
        before = deepcopy(info)
        checks.check(info, {})
        rows = [dict(rank=i, graph_limit=10, graph={"rebuilds": 8}) for i in range(2)]
        self.assertTrue(checks.assess(info, rows, describe=False)["available"])
        lost = checks.assess(info, rows, describe=False, credential="saved", inventory=[])
        self.assertIn("CHECKPOINT_BINDING_CHANGED", lost["blockers"])
        self.assertFalse(lost["available"])
        rows[1]["graph"]["rebuilds"] += 1
        self.assertIn("GRAPH_BUDGET_RANK_1", checks.assess(info, rows, describe=False)["blockers"])
        with self.assertRaises(point.IntegrityError):
            checks.assess(info, [rows[0], rows[0]], describe=False)
        self.assertEqual(info, before)
        with self.assertRaises(Invalid):
            point.inverse(self.point, dict(info, point_id="expired"), {})
        inverse = point.inverse(self.point, info, {"spec": "forged", "runtime": "forged"})
        self.assertEqual(inverse["runtime"], self.point["runtime"])
        self.assertEqual(inverse["spec"], self.spec)

    def test_history_advance_is_single_use_and_separate_from_proposals(self):
        state = NS(history_policy="single", history=[("first", {"variant": "v1"})],
                   rollback_consumed=False, snapshot_parent=None)
        self.assertEqual(history.target(state), "first")
        history.advance(state, self.spec, {"request_id": "pub"}, False)
        self.assertEqual(history.target(state), "pub")
        self.assertEqual(state.snapshot_parent[0], "first")
        history.advance(state, self.spec, {}, True)
        self.assertIsNone(history.target(state))
        self.assertEqual(state.history[0][0], "first")
        self.assertIsNone(state.snapshot_parent)
        self.assertIsNone(point.consumed_link(self.point, protected=True, recapture=True))
        link = point.consumed_link(self.point, protected=False, recapture=True)
        self.assertEqual(set(link), {"subject", "before", "publication_id", "recapture"})

    def test_partial_recovery_never_proves_execution(self):
        saved = dict(code="ROLLED_BACK", published="v1", participant_count=2,
                     integrity=dict(restored=True, managed_state_restored=True, cleanup_confirmed=True,
                                    participants=[dict(rank=0, role="worker", pid=4, stage="clean",
                                                       probe_active=False, graph_ready=True, binding="v1")]))
        self.assertEqual(receipts.recovery(saved, ["graph"])["graph"]["result"], "INCOMPLETE")


class DevIntegration(unittest.TestCase):
    def test_lifecycle_exception_is_not_a_general_delete(self):
        from vllm_ascend_hotreload.managed.definition_plan import _removed_capture_dependency as allowed
        detail = dict(role="worker", pid=23, graphs=["g"], observed_lifecycle={"capture": True},
                      diagnostics=[dict(reason=r) for r in ("CAPTURE_DEPENDENCY", "NO_LIVE_RECEIVER")])
        self.assertTrue(allowed(detail, "delete"))
        self.assertFalse(allowed(detail, "modify"))
        for change in [dict(role="engine"), dict(compiled=True), dict(graphs=[]),
                       dict(references=["alias"]), dict(observed_lifecycle={"startup": True, "capture": True})]:
            self.assertFalse(allowed(dict(detail, **change), "delete"))

    def test_cannot_retire_a_shared_program_or_launcher(self):
        from vllm_ascend_hotreload.live.programs import Registry
        registry = Registry()
        registry._discard = Mock()
        old = Mock()
        launcher = object()
        old.kernels = [(launcher, None)]
        removed = NS(anchored=True, _programs=old)
        parent = NS(anchored=True, joint=None)
        child = NS(covers=lambda p: p is parent, _owned=lambda: True, joint=None)
        registry.pinned.add(old)
        with self.assertRaises(RuntimeError):
            registry.retire_anchor(removed, parent, child)
        registry.pinned.clear()
        parent.joint = NS(guards={"slot": (object(), "attr", launcher)})
        with self.assertRaises(RuntimeError):
            registry.retire_anchor(removed, parent, child)
        parent._programs = old
        registry.retire_anchor(removed, parent, child)
        registry._discard.assert_not_called()
        parent._programs = None
        parent.joint = None
        registry.retire_anchor(removed, parent, child)
        registry._discard.assert_called_once_with(old)
