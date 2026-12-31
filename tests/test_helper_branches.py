"""Evidence of branch selection for new leaf helpers in an installed Python entry."""
import ast
import unittest
from copy import deepcopy
from unittest.mock import patch

from tests import test_joint_revision as fixture
from vllm_ascend_hotreload.live import activation, paths
from vllm_ascend_hotreload.live import branch_calls as calls
from vllm_ascend_hotreload.managed import restart_reference

BASE = """import torch

class Layer:
    def __init__(self):
        self.enabled = False

    def forward(self, x):
        return x[0] + 1
"""
CANDIDATE = BASE.replace(
    "self.enabled = False",
    "self.enabled = False\n        self.gate = torch.empty((8,), device='cpu')",
).replace(
    "return x[0] + 1",
    """if not self.enabled:
            return x[0] + 1
        if len(x) <= self.gate.shape[0]:
            gate = _gate_for_rows(self.gate, len(x))
            gate.fill_(x[0])
            return gate[0].item() + 1
        return x[0] + 1""",
) + """
def _gate_for_rows(workspace, rows):
    return workspace[:rows]
"""
NAME = fixture.NAME + "._gate_for_rows"
ENTRY = fixture.NAME + ".Layer.forward"
WORKSPACE = fixture.NAME + ".Layer.gate"


@unittest.skipUnless(fixture.tensor_backend, "CPU torch unavailable")
class ManagedBranch(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from tests import test_layer_flow as flow
        self.flow = flow.CommandFlow()
        self.flow.addCleanup = self.addCleanup
        with patch.object(flow.layer, "layer", return_value=(BASE, {})):
            self.flow.setUp()
        self.app = self.flow.model.app
        self.app.module.torch = fixture.tensor_backend
        (self.app.repo / fixture.PATH).write_bytes(CANDIDATE.encode())

    async def test_unselected_workspace_then_select_with_the_same_live_code(self):
        trial = await self.flow.hr("try", "--benchmark", "0", expected="TRIAL_RESTORED")
        self.assertEqual(trial["unexercised"], [WORKSPACE, NAME])
        self.assertEqual(trial["workload_coverage"], "PARTIAL")
        self.assertFalse(hasattr(self.app.layer, "gate"))
        record = self.flow.service.records.get(trial["trial_id"])["result"]
        evidence, plan = record["evidence"], record["plan"]
        self.assertTrue(restart_reference.verified(evidence, plan, "trial"))
        joint = evidence["workers"][0]["active"]["stats"]["joint"]
        self.assertEqual(joint["branch_reads"], {NAME: 0})
        self.assertEqual(joint["workspaces"][0]["reads"], 0)
        self.assertEqual(joint["helpers"], {NAME: 0})
        self.assertEqual(joint["probes"], 0)
        for key, value in (("branch_reads", {}), ("branch_reads", {NAME: 1}),
                           ("captures", {NAME: 1}), ("eager_launches", {NAME: 1}), ("helper_digests", {})):
            with patch.dict(joint, {key: value}):
                self.assertFalse(restart_reference.verified(evidence, plan, "trial"))
        with patch.dict(evidence, unexercised=[]):
            self.assertFalse(restart_reference.verified(evidence, plan, "trial"))
        journal = await self.flow.hr("reload", expected="COMMITTED")
        self.assertEqual(journal["unexercised"], [WORKSPACE, NAME])
        self.assertFalse([k for k in vars(self.app.module) if k.startswith("_ascend_hr_")])
        self.app.layer.enabled = True
        self.assertEqual(self.app.alias([9]), 10)
        self.assertEqual(self.app.layer.gate[0].item(), 9)
        await self.flow.hr("rollback", expected="ROLLED_BACK")
        self.assertFalse(hasattr(self.app.module, "_gate_for_rows"))
        self.assertFalse(hasattr(self.app.layer, "gate"))

    async def test_selected_helper_has_real_warmup_and_capture_hits(self):
        self.app.layer.enabled = True
        trial = await self.flow.hr("try", "--benchmark", "0", expected="TRIAL_RESTORED")
        self.assertNotIn("unexercised", trial)
        record = self.flow.service.records.get(trial["trial_id"])["result"]
        evidence, plan = record["evidence"], record["plan"]
        self.assertTrue(restart_reference.verified(evidence, plan, "trial"))
        joint = evidence["workers"][0]["active"]["stats"]["joint"]
        self.assertGreater(joint["branch_reads"][NAME], 0)
        self.assertEqual(joint["branch_reads"][NAME], joint["helpers"][NAME])
        self.assertEqual(joint["captures"][NAME], 2)
        self.assertEqual(joint["workspaces"][0]["reads"], joint["helpers"][NAME])
        self.assertTrue(all(row[NAME] > 0 for row in joint["recordings"].values()))
        with patch.dict(joint["branch_reads"], {NAME: 0}):
            self.assertFalse(restart_reference.verified(evidence, plan, "trial"))

    async def test_conditional_keyword_tracks_only_the_argument_actually_passed(self):
        source = CANDIDATE.replace("if not self.enabled:", "if not len(x):").replace(
            "_gate_for_rows(self.gate, len(x))",
            "_gate_for_rows(workspace=self.gate if self.enabled else torch.empty(8), rows=len(x))",
        )
        (self.app.repo / fixture.PATH).write_bytes(source.encode())
        for enabled in (False, True):
            self.app.layer.enabled = enabled
            trial = await self.flow.hr("try", "--benchmark", "0", expected="TRIAL_RESTORED")
            self.assertEqual(trial.get("unexercised", []), [] if enabled else [WORKSPACE])

    async def test_direct_slice_requires_more_than_metadata_inspection(self):
        source = CANDIDATE.partition("def _gate_for_rows(")[0].replace(
            "_gate_for_rows(self.gate, len(x))", "self.gate[:len(x)]",
        ).replace("if not self.enabled:", "if len(x) <= self.gate.shape[0] and not self.enabled:")
        (self.app.repo / fixture.PATH).write_bytes(source.encode())
        for enabled in (False, True):
            self.app.layer.enabled = enabled
            trial = await self.flow.hr("try", "--benchmark", "0", expected="TRIAL_RESTORED")
            self.assertEqual(trial.get("unexercised", []), [] if enabled else [WORKSPACE])
            record = self.flow.service.records.get(trial["trial_id"])["result"]
            evidence, plan = record["evidence"], record["plan"]
            self.assertTrue(restart_reference.verified(evidence, plan, "trial"))
            joint = evidence["workers"][0]["active"]["stats"]["joint"]
            row, = joint["workspaces"]
            self.assertEqual(row["reads"] > 0, enabled)
            for fake in (False, -1, 0 if enabled else 1):
                with patch.dict(row, reads=fake):
                    self.assertFalse(restart_reference.verified(evidence, plan, "trial"))
            self.assertFalse(hasattr(self.app.layer, "gate"))


class BranchEvidence(unittest.TestCase):
    def setUp(self):
        self.recipe = {"changes": [{"kind": "python", "operation": "modify", "symbol": ENTRY},
                                   {"kind": "python", "operation": "add", "symbol": NAME}],
                       "dependencies": {ENTRY: [NAME]},
                       "definitions": [{"module": fixture.NAME, "qualname": "Layer.forward"}],
                       "helper_digests": {NAME: "c" * 64}}
        self.joint = {"helpers": {NAME: 0}, "helper_digests": self.recipe["helper_digests"],
                      "branch_reads": {NAME: 0}, "captures": {NAME: 0}, "launches": {},
                      "eager_launches": {NAME: 0}, "in_graph": [NAME], "binaries": {},
                      "recordings": {"1": {NAME: 0}},
                      "paths": {"generation": 2, "warmup": {"1": {}}, "capture": {"1": {}}}}

    def observe(self, line):
        node = ast.parse("def forward(self, x):\n    " + line).body[0]
        branches = calls.direct_branches(self.recipe)
        return calls.observe_selection(node, self.recipe["definitions"][0], "observe", branches)

    def test_only_a_pinned_new_leaf_with_one_changed_owner(self):
        self.assertEqual(self.observe("if x: return _gate_for_rows(x)"), {NAME: 0})
        for invalid in ("return alias(_gate_for_rows, x)", "return _gate_for_rows[grid](x)",
                        "return lambda: _gate_for_rows(x)", "return (_gate_for_rows(y) for y in x)",
                        "return _gate_for_rows(x) or _gate_for_rows"):
            self.assertFalse(self.observe(invalid))
        for field in ({"kind": "native"}, {"operation": "modify"}, {"previous_kind": "triton"}):
            with patch.dict(self.recipe["changes"][1], field):
                self.assertFalse(calls.direct_branches(self.recipe))
        for more in ({NAME: ["op"]}, {"another": [NAME]}):
            with patch.dict(self.recipe["dependencies"], more):
                self.assertFalse(calls.direct_branches(self.recipe))
        for wrong in ({"helper_digests": {}}, {"definitions": []}, {"executor_sites": ["executor"]}):
            with patch.dict(self.recipe, wrong):
                self.assertFalse(calls.direct_branches(self.recipe))

    def test_no_exemption_for_missing_or_contradictory_evidence(self):
        self.assertEqual(calls.unselected(self.joint), {NAME})
        for wrong in ({"captures": {NAME: 1}}, {"captures": {}}, {"helpers": {NAME: 1}},
                      {"eager_launches": {NAME: True}}, {"branch_reads": {NAME: 1}},
                      {"branch_reads": {NAME: False}}, {"helper_digests": {}}):
            with patch.dict(self.joint, wrong), self.assertRaises(ValueError):
                calls.unselected(self.joint)
        with patch.dict(self.joint, branch_reads={}):
            self.assertFalse(calls.unselected(self.joint))

    def test_no_exemption_without_graph_control(self):
        scope = paths.recording_scope(self.joint, {"1"}, 2, skipped=[NAME])
        self.assertEqual(scope, {NAME: set()})
        with self.assertRaises(ValueError):
            paths.recording_scope(self.joint, {"1"}, 2)
        for wrong in ({"paths": None}, {"recordings": {"1": {NAME: 1}}},
                      {"paths": {"basis": "complete", "capture": {"1": {}}, "generation": 2}}):
            with patch.dict(self.joint, wrong), self.assertRaises(ValueError):
                paths.recording_scope(self.joint, {"1"}, 2, skipped=[NAME])

    def test_operator_probe_cannot_supply_a_missing_execution(self):
        joint = self.joint
        direct = {"1": {NAME: {"c" * 64: 1}}}
        joint["paths"].update(basis="operator", operator=direct)
        joint["helpers"][NAME] = 1
        with self.assertRaises(ValueError):
            calls.unselected(joint)
        joint["branch_reads"][NAME] = 1
        joint["helpers"][NAME] = 2
        self.assertFalse(calls.unselected(joint))
        joint["paths"]["operator"]["1"][NAME] = {"d" * 64: 1}
        with self.assertRaises(ValueError):
            calls.unselected(joint)

    def test_every_rank_must_agree_and_missing_nonleaf_still_expands(self):
        row = {"active": {"stats": {"installed": True, "current": True, "calls": 1, "joint": self.joint}},
               "graph": {"ready": True}}
        peer = deepcopy(row)
        self.assertEqual(calls.skipped_on_all([row, peer]), [NAME])
        with patch.dict(peer["active"]["stats"], calls=0), self.assertRaises(ValueError):
            calls.skipped_on_all([row, peer])
        with patch.dict(peer["active"]["stats"]["joint"], branch_reads={}), self.assertRaises(ValueError):
            calls.skipped_on_all([row, peer])
        self.joint["helpers"]["stage"] = 0
        self.assertEqual(activation.expansion([row], [{"probe_candidates": [8]}], [], 12, skipped=[NAME]),
                         (["stage"], [8]))
