"""Read-only overlays over the actual protocol and CPU TP2 fixture."""
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from . import test_atomic_v3 as fixture
from vllm_ascend_hotreload.atomic import readonly
from vllm_ascend_hotreload.atomic.protocol import Invalid
from vllm_ascend_hotreload.tools.client import Client


class ReadOnly(unittest.IsolatedAsyncioTestCase):
    create = fixture.Atomic.create
    deploy = fixture.Atomic.deploy
    setUp = fixture.Atomic.setUp
    source = fixture.Atomic.source
    body = fixture.Atomic.body
    scheduler_case = fixture.Atomic.scheduler_case
    assert_clean = fixture.Atomic.assert_clean
    close_slot = fixture.Atomic.close_slot
    serve = fixture.Atomic.serve
    call = fixture.Atomic.call
    stage = fixture.Atomic.stage
    plan = fixture.Atomic.plan

    async def test_plain_publish_has_no_verifier_projection_or_new_credential_fields(self):
        self.serve((1, 2))
        fixture.Atomic.no_verifier(self)
        with patch("vllm_ascend_hotreload.live.tx_metrics._enabled", return_value=False), \
                patch("vllm_ascend_hotreload.atomic.recovery.impact") as impact, \
                patch("vllm_ascend_hotreload.atomic.recovery.sources") as sources, \
                patch("vllm_ascend_hotreload.atomic.diagnostics.compilation") as timing, \
                patch("vllm_ascend_hotreload.atomic.base.cold_links") as links:
            staged = await self.stage()
            committed = await self.call("commit", "COMMITTED", tx_id=self.tx)
            for hook in (impact, sources, timing, links):
                hook.assert_not_called()
        for answer in (staged, committed):
            self.assertIsNone(answer["cost"]["triton_compile_ns"])
            self.assertNotIn("triton_compilation", answer["cost"])
            self.assertEqual(answer["verification"]["inference_requests"], 0)
            self.assertEqual(answer["verification"]["probes_opened"], 0)
        self.assertNotIn("impact", self.control._atomic.point)
        self.assertNotIn("impact", committed["transaction"])
        for participant in committed["transaction"]["after"]:
            self.assertFalse({"graph_kind", "graph_entries", "cold_parameters"} & participant.keys())
        pre = await self.call("rollback.preflight", "PREFLIGHT")
        self.assertTrue(pre["scope_complete"])
        self.assertEqual(pre["affected_objects"], sorted(pre["spec"]["targets"]))
        restored = await self.call("rollback.execute", "ROLLED_BACK")
        self.assertEqual(restored["restored_objects"], pre["affected_objects"])
        self.assertNotIn("impact", restored["transaction"])
        receipt = await self.receipt(restored["request_id"], recovery=["binding", "graph"])
        proof = receipt["summary"]["recovery"]
        self.assertEqual(proof["binding"]["restored_objects"], pre["affected_objects"])
        self.assertEqual([r["rebuilt_descriptors"] for r in proof["graph"]["by_rank"]], [2, 2])
        self.assertTrue(self.gate.open)

    async def receipt(self, request_id, code="RECEIPT", **selection):
        with patch.object(self.svc, "discover", side_effect=AssertionError("live query")):
            return await self.call("receipt", code, from_request=request_id, selection=selection, view_version=1)

    async def test_recovery_views_and_timings(self):
        self.serve((1, 2))
        await self.stage()
        aborted = await self.call("abort", "ABORTED", tx_id=self.tx)
        view = await self.receipt(aborted["request_id"], recovery=["binding", "graph", "state"])
        self.assertEqual(view["summary"]["recovery"]["state"]["result"], "NOT_APPLICABLE")
        self.assertEqual(view["evidence"]["missing"], [])
        self.assertEqual(view["not_applicable"], ["recovery.state"])
        self.assertTrue(view["requested"]["complete"])
        self.assertEqual(view["requested"]["measured"], 2)
        graph = view["summary"]["recovery"]["graph"]
        self.assertEqual(graph["replay"], "NOT_OBSERVED")
        self.assertEqual([r["rebuilt_descriptors"] for r in graph["by_rank"]], [2, 2])
        participants = view["summary"]["recovery"]["graph"]["participants"]
        self.assertEqual([r["generation"] for r in participants], [2, 2])
        self.assertEqual(view["cost"]["requests"], 0)
        await self.stage(2)
        committed = await self.call("commit", "COMMITTED", tx_id=self.tx)
        view = await self.receipt(committed["request_id"], performance=["reload", "pause"])
        perf = view["summary"]["performance"]
        self.assertEqual(perf["pause"]["admission_closed_ns"], committed["admission_closed_ns"])
        self.assertEqual(perf["reload"]["transaction_phases_ns"], committed["cost"]["transaction_phases_ns"])
        await self.receipt(committed["request_id"], "NOT_APPLICABLE", recovery=["binding"])
        await self.receipt(committed["receipt_id"], "UNKNOWN_REQUEST", recovery=["binding"])
        rollback = await self.call("rollback.execute", "ROLLED_BACK")
        view = await self.receipt(rollback["request_id"], recovery=["binding", "graph"])
        self.assertTrue(view["complete"])
        self.assertEqual(view["published_at_receipt"], "base")
        self.assertTrue(self.gate.open)
        self.assertEqual(self.client.calls["generate"], 0)

    async def test_stored_observations_do_not_execute_or_renew(self):
        self.serve()
        await self.stage()
        one = await self.call("collect", "OBSERVED", tx_id=self.tx, inputs=self.inputs, checks=["output.tokens"])
        inputs = deepcopy(self.inputs)
        inputs["waves"][0]["count"] = 1
        two = await self.call("collect", "OBSERVED", tx_id=self.tx, inputs=inputs, checks=["output.tokens"])
        timer = self.control._atomic.slot.timer
        with patch.object(self.client, "collective_rpc", side_effect=AssertionError("unexpected RPC")):
            r = await self.call("recorded", "RECORDED", evidence_id=two["evidence_id"],
                                compare_to=one["evidence_id"], view_version=1)
            self.assertFalse(r["complete"])
            self.assertEqual(r["comparison"]["rows"][0]["reason"], "INPUT_CHANGED")
            self.assertTrue(r["still_applicable"])
            await self.call("recorded", "EVIDENCE_MISSING", evidence_id=two["evidence_id"],
                            compare_to="bad", view_version=1)
            self.assertIs(timer, self.control._atomic.slot.timer)
        await self.call("abort", "ABORTED", tx_id=self.tx)
        row = await self.call("recorded", "RECORDED", evidence_id=one["evidence_id"], detail=True, view_version=1)
        self.assertFalse(row["still_applicable"])
        self.assertEqual(row["observations"], one["observations"])

    async def test_hints_opt_in_owner_and_layout(self):
        self.serve()

        async def propose(index, client):
            self.source(index)
            diff = await self.call("diff", "DIFF_READY")
            result = await client.call("resolve", diff_id=diff["diff_id"], hints=True)
            self.assertEqual(result["code"], "PLANNED")
            return result

        first = await propose(1, self.api)
        self.assertEqual(first["hints"], [])
        self.plan_id = first["plan_id"]
        await self.stage(None)
        measured = await self.call("collect", "OBSERVED", tx_id=self.tx, inputs=self.inputs,
                                   checks=["python.execution"])
        await self.call("abort", "ABORTED", tx_id=self.tx)
        second = await propose(2, self.api)
        self.assertEqual(len(second["hints"]), 1)
        hint = second["hints"][0]
        self.assertEqual(hint["evidence_id"], measured["evidence_id"])
        self.assertEqual(hint["inputs"], self.inputs)
        self.assertEqual({r["rank"] for r in hint["hits"]}, {0, 1})
        private = self.svc.atomic.records.get(second["request_id"])["result"]
        self.assertFalse(private.get("hints"))
        other = await propose(2, Client("dev", owner="b"*32, protocol=3))
        self.assertEqual(other["hints"], [])
        self.assertEqual(self.client.calls["generate"], 1)


class Facts(unittest.TestCase):
    def test_real_definition_snapshots_pair_only_matching_launch_routes(self):
        from vllm_ascend_hotreload.live.family import definition_site
        targets = ["model.forward"]
        a = dict(check="triton.params", source="direct", role="worker", pid=17, rank=0, object="jit",
                 result="MATCH", site=definition_site(targets, "a"*64),
                 launches=[dict(site="fn:8", path="jit_run", parameters={"BLOCK_SIZE": 256})])
        b = dict(a, site=definition_site(targets, "b"*64),
                 launches=[dict(a["launches"][0], parameters={"BLOCK_SIZE": 512})])
        doc = dict(input_digest="q", selectors={"parameters": ["BLOCK_SIZE"]})
        change, = readonly._compare(doc, doc, [a], [b])
        self.assertEqual((change["result"], change["site"], change["reference_site"]),
                         ("DIFFERENT", a["site"], b["site"]))
        for rows in ([a, a], [dict(a, pid=18)], [dict(a, rank=1)],
                     [dict(a, site=definition_site(["model.other.forward"], "a"*64))],
                     [dict(a, site=definition_site(targets, "a"*64, "0"*64))],
                     [dict(a, launches=[dict(a["launches"][0], site="fn:3")])]):
            results = list(readonly._compare(doc, doc, rows, [b]))
            self.assertEqual({r["result"] for r in results}, {"NOT_COMPARABLE"})
        self.assertEqual(next(readonly._compare(doc, dict(doc, input_digest="q2"), [a], [b]))["reason"],
                         "INPUT_CHANGED")

        def binding(item, value):
            return dict(check="binding", kind="triton", role="worker", pid=17, rank=0, object="jit",
                        site=item["site"], identity="jit"+str(value), digest="rev"+str(value),
                        declared={"BLOCK_SIZE": value}, result="MATCH")

        x, y = binding(a, 256), binding(b, 512)
        changes = list(readonly._compare(doc, doc, [x, a], [y, b]))
        self.assertEqual([r["result"] for r in changes], ["DIFFERENT", "DIFFERENT"])
        self.assertIn("declared", changes[0]["changed"])
        for altered in (dict(y, kind="python"), dict(y, identity=None), dict(y, pid=91)):
            rows = list(readonly._compare(doc, doc, [x], [altered]))
            self.assertTrue(rows and all(r["result"] == "NOT_COMPARABLE" for r in rows))

    def test_compare_changes_and_coverage(self):
        rows = [dict(check="triton.params", role="worker", rank=i, object=obj, source="direct",
                     launches=[dict(binary="a", parameters={"BLOCK": 128}, site="caller")],
                     result="MATCH") for i, obj in enumerate(("a", "b"))]
        current, gaps = readonly._selected({"observations": rows}, dict(ranks=[0, 1], objects=["a", "b"]))
        self.assertEqual(len(gaps), 2)
        previous = deepcopy(current)
        previous[0]["launches"][0].update(binary="b", parameters={"BLOCK": 64})
        data = {"input_digest": "x"}
        result = list(readonly._compare(data, data, current, previous))
        self.assertEqual([r["result"] for r in result], ["DIFFERENT", "MATCH"])
        self.assertEqual(result[0]["current"]["sample"][0]["parameters"]["BLOCK"], 128)
        previous[0]["launches"][0]["site"] = "other"
        result = list(readonly._compare(data, data, current, previous))
        self.assertEqual(result[0]["result"], "NOT_COMPARABLE")

    def test_resource_delta_and_missing_receipt(self):
        r = dict(check="resources", rank=0, measurement=dict(rss_kb=10), result="OBSERVED")
        before = dict(r, measurement=dict(rss_kb=11))
        self.assertEqual(next(readonly._compare({}, {}, [r], [before]))["delta"], {"rss_kb": -1})
        s = dict(action="commit", request_id="q", code="COMMIT_UNKNOWN", session="test", instance="s")
        ctl = NS(atomic=NS(records={"q": dict(result=s)}), folder=NS(name="test"))
        self.assertEqual(readonly.receipt(ctl, dict(from_request="q"))["code"], "COMMIT_UNKNOWN")
        s["session"] = "other"
        with self.assertRaises(Invalid):
            readonly.receipt(ctl, dict(from_request="q"))

    def test_effective_options_compiled_cache_and_logits(self):
        def summary(current, previous, fields, prior=None):
            left = dict(input_digest="q", selectors={"parameters": fields})
            right = dict(input_digest="q", selectors={"parameters": prior or fields})
            return next(readonly._compare(left, right, [current], [previous]))

        launch = dict(path="jit_run", site="hc", parameters={"num_warps": 8},
                      parameter_sources={"num_warps": "keyword"}, compiled_options={"num_warps": 4})
        cur = dict(check="triton.params", role="worker", rank=0, object="hc", source="direct",
                   launches=[launch], result="OBSERVED")
        old = deepcopy(cur)
        old["launches"][0]["compiled_options"]["num_warps"] = 8
        self.assertEqual(summary(cur, old, ["num_warps"])["result"], "DIFFERENT")
        self.assertEqual(summary(cur, old, ["num_warps"], ["grid"])["reason"], "SELECTORS_CHANGED")
        launch["path"] = "compiled_cache"
        self.assertEqual(summary(cur, old, ["num_warps"])["reason"], "UNPAIRED_LAUNCH")
        launch["compiled_options"] = {}
        self.assertEqual(summary(cur, cur, ["num_warps"])["reason"], "FIELD_NOT_RECORDED")
        logits = dict(check="output.logits", result="MATCH", digest="h", positions=[1], vocab_ids=[0])
        self.assertEqual(summary(logits, logits, [])["result"], "MATCH")
        self.assertEqual(summary(logits, dict(logits, vocab_ids=[1]), [])["reason"], "COORDINATES_CHANGED")
