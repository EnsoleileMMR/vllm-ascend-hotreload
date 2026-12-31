"""One whole-revision binding and one shared retry budget."""
import asyncio
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, Mock, patch

from tests import test_restart_transactions as fixture
from tests.test_activation import absent
from tests.test_restart_equivalence import snapshot
from tests.test_workspace_triton import BASE
from vllm_ascend_hotreload.live import activation, transaction as tx
from vllm_ascend_hotreload.managed import definition_plan
from vllm_ascend_hotreload.managed.restart_reference import _verified_rows


class WideRevision(unittest.IsolatedAsyncioTestCase):
    setUp = fixture.RestartTransactions.setUp
    deploy = fixture.RestartTransactions.deploy
    deploy_jit = fixture.RestartTransactions.deploy_jit
    create = fixture.RestartTransactions.create
    assert_clean = fixture.RestartTransactions.assert_clean

    async def test_nine_changed_methods_on_two_workers(self):
        methods = "".join(f"    def part{i}(self, x): return x + 0\n" for i in range(9))
        chain = "".join(f"        x = self.part{i}(x)\n" for i in range(9))
        before = fixture.BEFORE.replace(b"return torch.tensor", b"x = torch.tensor").replace(
            b"    def compute_logits", (chain + "        return x\n" + methods + "    def compute_logits").encode())
        service = self.deploy_jit(before)
        self.file.write_bytes(before.replace(b"x + 0", b"x - 0"))
        result = await service.handle(dict(action="trial", worktree=str(self.repo),
                                           auto_resolve=True, request_id="nine"))
        self.assertEqual(result["code"], "TRIAL_RESTORED", str(result)[:900])
        self.assertEqual(result["plan"]["source"]["strategy"], "swap_definition")
        self.assertEqual(len(result["plan"]["spec"]["targets"]), 9)
        self.assert_clean()


class StrictExpansion(unittest.TestCase):
    def resolve(self, before, after, direct=()):
        ws = NS(root=".", base="a" * 40, publish=Mock(return_value="b" * 64))

        async def lookup(msg):
            item = msg["identity"]
            if item["kind"] == "triton":
                return dict(code="OK", matches=direct)
            if item["kind"] == "jit_consumers":
                return dict(code="OK", matches=[])
            path = "model." + item["qualname"].split(".")[-1]
            return dict(code="OK", matches=[path], processes=[
                dict(role="worker", receivers=[path], guard="f" * 64, references=0)])

        result = asyncio.run(definition_plan.resolve(
            ws, {"auto_resolve": True}, 0, lookup, frozen=snapshot(before, after)))
        ws.publish.assert_called_once()
        return result

    def test_ambiguous_catalog_does_not_select_a_subset_or_issue_a_spare_grant(self):
        family = NS(module="vllm_ascend.equiv_layer", kernels=("primary", "sibling"))
        with patch("vllm_ascend_hotreload.triton_variants.catalog", return_value={"a": family}):
            for matches in (["a", "b"], ["a"]):
                result = self.resolve(BASE, BASE.replace("'first'", "'changed'"), matches)
                self.assertEqual(result["source"]["strategy"], "joint_update")
                self.assertEqual(result["spec"]["targets"], ["model.dispatch"])

    def test_budget_clamp_does_not_repeat_same_request(self):
        choice = activation.expansion([absent("k")], [{"probe_candidates": [16]}], [64], 16)
        self.assertEqual(choice, (["k"], [15, 64]))

    def test_no_repeat_even_if_producer_suggests_same_rows(self):
        out = {"request_id": "case", "timings": {}}
        control = {"output": "o", "logits": ["l"]}

        async def run(c, spec, undo, reject_rank, stage, **kw):
            stage.update(before=control, restored=control, aborted={"worker": [1]}, plan={"probe_rows": [8]})
            raise tx._Unexercised("miss", ["k"], [8])

        with patch.object(tx, "_change_code", run), patch.object(tx, "_confirm_drain", AsyncMock()) as drain:
            with self.assertRaises(tx._Unexercised):
                asyncio.run(tx._activate(NS(), {}, False, None, out, None, None))
            drain.assert_not_awaited()

    def test_graph_then_input_share_one_attempt_budget(self):
        proof = {"request_id": "case", "timings": {}}
        original = {"output": "a", "logits": ["l"]}
        wider = {"output": "b", "logits": ["l", "m"]}
        participant = dict(rank=0, pid=45, epoch=4, stage="clean", lineage=[])
        calls = []

        async def run(c, spec, undo, reject_rank, stage, **kw):
            calls.append(kw["probe_rows"])
            if kw["graph_hint"] is None:
                stage.update(before=original, restored=original, aborted={"worker": [participant]})
                raise tx._ExpandGraphs(("old", "new"), [(1, 0), (2, 0)])
            if kw["probe_rows"] is None:
                stage.update(before=wider, restored=wider, aborted={"worker": [participant]})
                raise tx._Unexercised("miss", ["k"], [8])
            stage.update(before=wider, workers=[dict(participant, epoch=5)], plan={"probe_rows": [8]})

        with patch.object(tx, "_change_code", run), patch.object(tx, "_confirm_drain", AsyncMock()) as drain:
            asyncio.run(tx._activate(NS(), {}, False, None, proof, None, None))
            self.assertEqual(drain.await_count, 2)
        self.assertEqual(calls, [None, None, [8]])
        plan = {"source": {}, "runtime": {}}
        self.assertEqual(_verified_rows(proof, plan, "apply"), [8])
        self.assertEqual(proof["retries"][0]["attempt"], 2)
        invalid = deepcopy(proof)
        invalid["retries"][0]["attempt"] = 1
        with self.assertRaises(ValueError):
            _verified_rows(invalid, plan, "apply")
        invalid = deepcopy(proof)
        invalid["retries"].append(dict(proof["retries"][0], attempt=3))
        with self.assertRaises(ValueError):
            _verified_rows(invalid, plan, "apply")
