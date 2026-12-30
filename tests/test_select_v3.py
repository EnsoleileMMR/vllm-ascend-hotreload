"""Public protocol, candidate safety and joint cost of named V3 queries (CPU)."""
import asyncio
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from tests import test_atomic_v3 as v3
from vllm_ascend_hotreload.atomic import cli, evidence, observe, selection, views
from vllm_ascend_hotreload.atomic.protocol import Invalid, validate
from vllm_ascend_hotreload.tools.client import Verifier
from vllm_ascend_hotreload.verifier.adapters.triton import Launches


class Grammar(unittest.TestCase):
    def parse(self, *args):
        return cli.parse(["--protocol", "3", "verify", *args])

    def test_cli_and_sdk_speak_one_language(self):
        options = dict(parameters=["BLOCK_SIZE", "grid"], execution=True,
                       graph=["capture", "replay"], output="tokens", tx_id="t")
        op, data = self.parse("--parameters", "BLOCK_SIZE,grid,grid", "--graph", "capture,replay",
                              "--execution", "--output", "tokens", "--tx", "t")
        self.assertEqual((op, data), selection.pack("collect", options))
        self.assertEqual(self.parse("--binding"), ("collect", {"selection": {"binding": True},
                                                               "view_version": 1}))
        self.assertEqual(self.parse("--check", "binding"), ("collect", {"checks": ["binding"]}))
        op, args = self.parse("--recovery", "binding,state", "--from-request", "r")
        self.assertEqual(op, "receipt")
        validate(op, args)
        op, args = self.parse("--recorded", "--evidence-id", "e", "--compare-to", "f")
        validate(op, args)
        self.assertEqual(args["compare_to"], "f")

    def test_preflight(self):
        for flags in ((), ("--binding", "--check", "binding"), ("--parameters", "A..K"),
                      ("--parameters", "arg.__dict__"), ("--performance", "pause"),
                      ("--recovery", "graph", "--from-request", "rid", "--tx", "t"),
                      ("--execution",), ("--output", "tokens"),
                      ("--arm", "--plan", "p", "--graph", "replay"),
                      ("--arm", "--plan", "p", "--parameters", "arg.shape"),
                      ("--resources", "--baseline-id", "b"), ("--graph", "unknown")):
            with self.subTest(flags=flags), self.assertRaises(Invalid):
                op, data = self.parse(*flags)
                if op != "receipt":
                    data["request_id"] = "r"
                validate(op, data)
        for forged in (dict(selection={"binding": True}, view_version=True),
                       dict(selection={"binding": True}, view_version=1, checks=["binding"]),
                       dict(selection={"output": ["tokens"]}, view_version=1, _capture_only=["output.tokens"])):
            with self.assertRaises(Invalid):
                validate("collect", dict(forged, request_id="r"))

    def test_capture_no_direct_probe_and_ambiguous_scope(self):
        op, data = self.parse("--parameters", "capture.BLOCK_SIZE")
        validate(op, dict(data, request_id="r"))
        call = selection.expand(op, data)
        self.assertFalse(observe._options(call, None)[2])
        call = selection.expand(op, dict(data, selection={"parameters": ["BLOCK_SIZE", "capture.BLOCK_SIZE"]}))
        self.assertEqual(observe._options(call, None)[0]["checks"], ["kernel"])
        worker = {"active_slots": [{"scope": dict(required=["a", "b"], parameters={"a": {}, "b": {}})}]}
        with self.assertRaises(Invalid) as ctx:
            selection.scope(call, [worker], [])
        self.assertEqual(ctx.exception.code, "AMBIGUOUS_TARGET")
        selection.scope(dict(call, objects=["b"]), [worker], [])

    def test_real_launch_export_mismatch_and_missing(self):
        events = Launches()
        fields = ["BLOCK_SIZE", "grid", "artifact", "num_stages"]
        events.selected = fields
        binary = NS(hash="fake-handle", metadata={"num_stages": 3})
        k = NS(arg_names=["BLOCK_SIZE"])
        events.record("k", k, (512,), dict(warmup=True), binary, False)
        events.record("k", k, (512,), dict(grid=(2,), num_stages=2), binary, False)
        proof = dict(expected_parameters={"k": {"BLOCK_SIZE": 128}}, observations=events.export(),
                     calls={"k": 1}, unidentified=0)
        rows = [dict(evidence.kernel(check, "k", proof, False), object="k", check=check,
                     rank=i, source="direct") for i in (0, 1) for check in ("triton.params", "triton.artifact")]
        p = views.project(dict(selection=dict(parameters=fields)), rows)
        values = {r["field"]: r for r in p["summary"]["parameters"]}
        self.assertTrue(p["evidence"]["complete"])
        self.assertEqual(p["evidence"]["measured"], 8)
        size = values["BLOCK_SIZE"]
        self.assertEqual((size["actual"], size["result"]), (512, "PARAMETER_MISMATCH"))
        self.assertEqual(size["count_by_rank"], [1, 1])
        self.assertEqual(size["value_source"], "positional")
        self.assertEqual(values["grid"]["actual"], [2])
        self.assertEqual(values["artifact"]["device_completion"], "NOT_OBSERVED")
        self.assertEqual((values["num_stages"]["actual"], values["num_stages"]["compiled"]), (2, 3))
        gap = views.project(dict(selection=dict(parameters=["unknown"])), rows)
        self.assertFalse(gap["evidence"]["complete"])
        self.assertIsNone(gap["summary"]["parameters"][0]["actual"])

    def test_recorded_fields_are_not_invented(self):
        row = dict(check="triton.params", object="k", source="capture", descriptor="1", rank=0,
                   count=1, launches=[dict(site="k", parameters={"BLOCK_SIZE": 128}, count=1)],
                   result="MATCH", recorded_fields=["grid"])
        r = views.project(dict(selection=dict(parameters=["capture.BLOCK_SIZE"])), [row])
        self.assertFalse(r["evidence"]["complete"])
        self.assertEqual(r["summary"]["parameters"][0]["result"], "NOT_RECORDED")

    def test_grid_independent_of_missing_declared_argument(self):
        proof = dict(expected_parameters={"k": {"BLOCK_SIZE": 128}}, calls={"k": 1}, unidentified=0,
                     observations=[dict(symbol="k", capture=False, count=1, site="caller", parameters={},
                                        grid=[4], warmup=False)])
        for unknown in (0, 1):
            proof["unidentified"] = unknown
            row = dict(evidence.kernel("triton.params", "k", proof, False), rank=0, object="k",
                       source="direct", check="triton.params")
            self.assertEqual(row["result"], "NOT_OBSERVED")
            v = views.project(dict(selection=dict(parameters=["grid"])), [row])
            self.assertEqual(v["evidence"]["complete"], not unknown)
            if not unknown:
                self.assertEqual(v["summary"]["parameters"][0]["actual"], [4])

    def test_temporary_termination_and_capture_are_different(self):
        from vllm_ascend_hotreload.live.kernel_window import KernelWindow

        class Jit:
            arg_names = ["BLOCK_SIZE"]

            def run(self, size, **kwargs):
                return NS(hash="handle")

        graph = False
        jit = Jit()
        probe = KernelWindow(lambda: graph)
        probe.events.selected = ["BLOCK_SIZE", "grid", "artifact"]
        probe.add("k", jit, {"BLOCK_SIZE": 512})
        original = jit.run
        probe.start()
        try:
            jit.run(512, warmup=True)
            jit.run(512, grid=(2,))
            graph = True
            jit.run(128, grid=(4,))
        finally:
            probe.close()
        self.assertEqual(original, jit.run)
        proof = dict(probe.export(), calls={"k": 1}, captures={"k": 1})
        rows = [dict(evidence.kernel("triton.params", "k", proof, captured), rank=0,
                     object="k", source="capture" if captured else "direct", check="triton.params")
                for captured in (False, True)]
        data = dict(selection=dict(parameters=["BLOCK_SIZE", "capture.BLOCK_SIZE"]))
        fields = views.project(data, rows)["summary"]["parameters"]
        self.assertEqual([(f["source"], f["actual"], f["result"]) for f in fields],
                         [("direct", 512, "MATCH"), ("capture", 128, "PARAMETER_MISMATCH")])

    def test_frozen_python_source_name(self):
        plan = {"source": {"definitions": [dict(module="a", qualname="X.f", receivers=["r1", "r2"])]}}
        req = selection.aliases({"objects": ["a.X.f", "r1", "another"]}, plan)
        self.assertEqual(req["objects"], ["r1", "r2", "another"])

    def test_mixed_targets_keep_capture_but_type_fields_per_worker(self):
        from vllm_ascend_hotreload.verifier.model import digest
        slots = [dict(scope=dict(required=["p", "k"], parameters={"k": {"BLOCK_SIZE": 512}}),
                      identities={"p": "fn", "k": "jit"}, site="patch", digest="d")]
        graph = dict(entries={"1": "program"}, rebuilds=1)
        dispatch = dict(symbol="k", count=1, parameters={"BLOCK_SIZE": 512}, site="caller", warmup=False)
        proof = dict(expected_parameters={"k": {"BLOCK_SIZE": 512}}, unidentified=0)
        counts = {"p": 1, "k": 1}
        live = dict(proof, calls=counts, observations=[dict(dispatch, capture=False)],
                    python={"p": {"arguments": {"n": {"result": "OBSERVED", "value": 3}}}})
        worker = dict(pid=34, epoch=1, active_slots=slots, graph=graph, live_proofs={"0": live})
        cap = dict(proof=proof, checks=["graph.capture", "triton.params"], events={"1": [
            dict(dispatch, capture=True)]}, captures={"1": counts}, graph_id=digest(graph["entries"]),
            generation=1, window="w")
        data = selection.expand("collect", dict(view_version=1, objects=["p", "k"],
            selection=dict(execution="entry", graph=["capture"],
                           parameters=["arg.n", "BLOCK_SIZE", "capture.BLOCK_SIZE"])))

        def project(req):
            group = {"worker": [worker]}
            return evidence.project(req, group, group, [cap], None, None, {}, None, True)

        rows = project(data)
        self.assertEqual({r["object"] for r in rows if r["check"] == "graph.capture"}, {"p", "k"})
        self.assertEqual([(r["object"], r["source"]) for r in rows if r["check"] == "triton.params"],
                         [("k", "capture"), ("k", "direct")])
        result = views.project(data, rows, {"complete": True})
        self.assertTrue(result["evidence"]["complete"], result)
        self.assertEqual(len(result["summary"]["parameters"]), 3)
        kernels_only = selection.expand("collect", dict(view_version=1, objects=["p", "k"],
                                        selection=dict(parameters=["BLOCK_SIZE"])))
        self.assertFalse(views.project(kernels_only, project(kernels_only))["evidence"]["complete"])
        for names in (["p"], ["p", "k", "absent"]):
            query = dict(data, objects=names)
            self.assertFalse(views.project(query, project(query), {"complete": True})["evidence"]["complete"])
        legacy = project(dict(data, selection=None))
        self.assertIn(("p", "triton.params", "NOT_APPLICABLE"),
                      {(r["object"], r["check"], r["result"]) for r in legacy})
        cap["events"].clear()
        self.assertFalse(views.project(data, project(data), {"complete": True})["evidence"]["complete"])


class Selectors(unittest.IsolatedAsyncioTestCase):
    create = v3.Atomic.create
    deploy = v3.Atomic.deploy
    setUp = v3.Atomic.setUp
    source = v3.Atomic.source
    body = v3.Atomic.body
    scheduler_case = v3.Atomic.scheduler_case
    assert_clean = v3.Atomic.assert_clean
    close_slot = v3.Atomic.close_slot
    serve = v3.Atomic.serve
    call = v3.Atomic.call
    stage = v3.Atomic.stage
    plan = v3.Atomic.plan

    async def test_eager_compact_group_and_raw_record(self):
        self.serve()
        v = Verifier("dev", protocol=3, owner="a"*32)
        status = await v.status()
        self.assertEqual(set(status["features"]["verify_selectors"]), set(selection.NAMES))
        baseline = await v.baseline(inputs=self.inputs)
        await self.stage()
        start = self.client.calls["generate"]
        r = await v.collect(tx_id=self.tx, binding=True, resources=True)
        self.assertEqual(r["code"], "OBSERVED", r)
        self.assertEqual(self.client.calls["generate"], start)
        self.assertEqual([x["rank"] for x in r["summary"]["binding"]], [0, 1])
        self.assertFalse(r["instrumented"])
        observed = await v.collect(tx_id=self.tx, execution=True, output="tokens", performance="wave",
                                   inputs=self.inputs, baseline_id=baseline["baseline_id"])
        self.assertEqual(observed["code"], "OBSERVED", observed)
        self.assertEqual(self.client.calls["generate"], start+1)
        self.assertEqual(observed["summary"]["output"]["tokens"], "MATCH")
        self.assertEqual(observed["observations"], [])
        self.assertTrue(observed["cleanup"]["confirmed"])
        self.assertTrue(observed["evidence"]["complete"], observed["evidence"])
        self.assertEqual(observed["evidence"]["measured"], 4)
        key = observed["evidence_id"]
        recorded = await v.recorded(key, detail=True)
        self.assertEqual(recorded["summary"], observed["summary"])
        self.assertTrue(recorded["observations"])
        self.assertEqual((await v.last())["report"]["evidence_id"], key)
        legacy = await v.collect(["binding"], tx_id=self.tx)
        self.assertNotIn("summary", legacy)
        self.assertEqual(len(legacy["observations"]), 2)
        end = await self.call("abort", "ABORTED", tx_id=self.tx)
        view = await v.collect(recovery="binding", performance="pause", from_request=end["request_id"])
        self.assertTrue(view["evidence"]["complete"], view)
        self.assertFalse((await v.recorded(key))["still_applicable"])
        self.assertEqual(self.client.calls["generate"], start+1)

    async def test_output_without_reference_and_wrong_target_no_policy(self):
        self.serve()
        v = Verifier("dev", protocol=3, owner="a"*32)
        await self.stage()
        r = await v.collect(tx_id=self.tx, inputs=self.inputs, parameters="BLOCK_SIZE",
                            objects=["absent"], output="tokens")
        self.assertEqual(r["code"], "OBSERVED", r)
        self.assertEqual(r["summary"]["output"]["tokens"], "OBSERVED")
        self.assertEqual(r["summary"]["parameters"][0]["result"], "NOT_INSTALLED")
        self.assertFalse(r["evidence"]["complete"])
        self.assertFalse(self.gate.open)
        self.assertEqual(r["tx_id"], self.tx)
        self.assertEqual(self.client.calls["generate"], 1)
        await self.call("abort", "ABORTED", tx_id=self.tx)

    async def test_timeout_is_not_a_measured_zero(self):
        self.serve()
        v = Verifier("dev", protocol=3, owner="a"*32)
        await self.stage()
        with patch("vllm_ascend_hotreload.live.transaction._batch", side_effect=asyncio.TimeoutError()):
            r = await v.collect(tx_id=self.tx, inputs=self.inputs, execution=True)
        self.assertEqual(r["code"], "OBSERVATION_TIMEOUT", r)
        self.assertEqual(r["progress"]["completed_requests"], 0)
        self.assertFalse(self.gate.open)
        self.assertTrue(r["cleanup"]["confirmed"])
        await self.call("abort", "ABORTED", tx_id=self.tx)
        self.assertTrue(self.gate.open)

    async def test_token_difference_has_complete_evidence(self):
        self.serve()
        v = Verifier("dev", protocol=3, owner="a"*32)
        sample = await v.baseline(inputs=self.inputs)
        await self.stage()

        async def mismatch(*args, terminations, **kwargs):
            terminations.append(dict(length=2, finish_reason="length"))
            return [(9977, 9988)]

        with patch("vllm_ascend_hotreload.live.transaction._batch", mismatch):
            r = await v.collect(tx_id=self.tx, output="tokens", baseline_id=sample["baseline_id"],
                                inputs=self.inputs)
        self.assertEqual(r["summary"]["output"]["tokens"], "OUTPUT_MISMATCH")
        self.assertTrue(r["evidence"]["complete"])
        self.assertFalse(self.gate.open)
        await self.call("abort", "ABORTED", tx_id=self.tx)

    async def test_old_service_does_not_fall_back(self):
        v = Verifier("dev", protocol=3, owner="a"*32)
        with patch("vllm_ascend_hotreload.tools.client.request",
                   return_value={"schema": "hr.agent/3", "code": "STATUS"}) as rpc:
            response = await v.collect(binding=True)
            self.assertEqual(response["code"], "UNSUPPORTED_CAPABILITY")
            self.assertEqual(rpc.await_count, 1)
        with self.assertRaises(Invalid):
            await Verifier("dev").collect(binding=True)
