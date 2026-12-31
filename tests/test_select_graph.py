"""P0 graph evidence tests. Real V3 transaction, CPU TP2 workers and scoped graph doubles."""
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from . import test_atomic_v3 as fixture
from .test_graph_runtime import Descriptor, manager
from vllm_ascend_hotreload.atomic import graph_view, evidence
from vllm_ascend_hotreload.live.graph import Graphs
from vllm_ascend_hotreload.tools.client import Verifier
from vllm_ascend_hotreload.verifier.model import digest


class GraphViews(unittest.IsolatedAsyncioTestCase):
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

    async def test_single_request_two_ranks_one_of_two_descriptors_and_commit_bridge(self):
        self.serve((1, 2))
        v = Verifier("dev", owner="a"*32, protocol=3)
        await self.plan(1)
        arm = await v.arm(plan_id=self.plan_id, graph="capture", descriptors=["1"])
        await self.stage(None, observe_id=arm["observe_id"])
        static = await v.collect(tx_id=self.tx, graph=["inventory", "capture"], descriptors=["1"])
        self.assertEqual(static["cost"]["requests"], 0)
        self.assertEqual(static["summary"]["graph"]["selected"]["covered"], 2)
        q = dict(self.inputs, waves=self.inputs["waves"][:1])
        r = await v.collect(tx_id=self.tx, graph=["replay", "capture", "route"], output="tokens",
                            descriptors=["1"], inputs=q)
        self.assertEqual(r["code"], "OBSERVED", str(r)[:700])
        graph = r["summary"]["graph"]
        self.assertEqual(graph["selected"], dict(expected=2, covered=2, uncovered=[]))
        self.assertEqual((graph["rebuilt"]["expected"], graph["rebuilt"]["covered"]), (4, 2))
        self.assertEqual([j["result"] for j in graph["joins"]], ["HIT", "HIT"])
        self.assertEqual([item["paths"] for item in graph["routes"]], ["GRAPH", "GRAPH"])
        self.assertEqual(self.client.calls["generate"], 1)
        self.assertTrue(r["cleanup"]["confirmed"])
        await self.call("commit", "COMMITTED", tx_id=self.tx)
        released = await v.collect(graph=["replay", "capture"], descriptors=["1"], inputs=q, ranks=[1])
        g = released["summary"]["graph"]
        self.assertTrue(g["complete"], g)
        self.assertEqual([j["tx_id"] for j in g["joins"]], [self.tx])
        self.assertEqual((g["selected"]["covered"], g["rebuilt"]["expected"]), (1, 4))
        self.assertTrue(self.gate.open)

    async def test_legacy_arm_stale_rank_and_explicit_abort_ticket(self):
        self.serve((1, 2))
        v = Verifier("dev", owner="a"*32, protocol=3)
        await self.plan(1)
        arm = await v.arm(["graph.capture"], plan_id=self.plan_id)
        await self.stage(None, observe_id=arm["observe_id"])
        # Corruption is a missing observation. Do not disturb a healthy candidate.
        self.control._atomic.slot.captures[1]["origin"]["rank"] = 0
        r = await v.collect(tx_id=self.tx, graph=["capture", "replay"], inputs=self.inputs)
        g = r["summary"]["graph"]
        self.assertFalse(g["complete"])
        self.assertEqual(g["selected"]["covered"], 2)
        self.assertEqual({e["result"] for e in g["missing"]}, {"STALE_EVIDENCE"})
        self.assertFalse(self.gate.open)
        ticket = await v.arm(on="abort", tx_id=self.tx, graph="capture")
        await self.call("abort", "ABORTED", tx_id=self.tx, observe_id=ticket["observe_id"])
        r = await v.collect(graph=["capture", "replay"], inputs=self.inputs)
        g = r["summary"]["graph"]
        self.assertTrue(g["complete"], g)
        self.assertEqual(g["selected"]["covered"], 4)
        self.assertEqual({j["binding"] for j in g["joins"]}, {"base"})
        self.assertTrue(self.gate.open)

    async def test_unscheduled_capture_never_recaptures(self):
        self.serve((1, 2))
        await self.stage()
        v = Verifier("dev", owner="a"*32, protocol=3)
        q = dict(self.inputs, waves=self.inputs["waves"][:1])
        r = await v.collect(tx_id=self.tx, graph=["capture", "replay"], inputs=q)
        g = r["summary"]["graph"]
        self.assertFalse(g["complete"])
        self.assertEqual({item["result"] for item in g["missing"]}, {"NOT_RECORDED"})
        self.assertEqual({item["replay"] for item in g["inventory"]}, {"HIT", "NOT_HIT"})
        self.assertEqual(g["selected"]["covered"], 0)
        self.assertEqual([r.graphs.rebuilds for r in self.rows], [1, 1])
        self.assertEqual(self.client.calls["generate"], 1)


class Identity(unittest.TestCase):
    def setUp(self):
        self.spec = dict(rank=0, pid=34, epoch=7, role="worker", verification_tx="t", stage="built",
                         active={"digest": "candidate"})
        self.g = dict(entries={"1": 61}, rebuilds=9, ready=True, descriptors={
            "1": dict(owner="target", kind="full", fields={"num_tokens": 1})},
            replays={"1": 1}, terminal_replays={"1": 1})
        self.origin = dict(instance="dev1", rank=0, pid=34, epoch=7, tx_id="t", binding="candidate",
                           generation=9, programs=digest(self.g["entries"]),
                           recovery=False, descriptors=digest(self.g["descriptors"]))
        self.worker = dict(self.spec, graph=self.g, observed_tx="window", active_slots=[])
        self.group = dict(worker=[self.worker])
        self.data = dict(selection={"graph": ["capture", "replay"]}, checks=["graph.capture", "graph.replay"],
                         prior_tx="t", instance="dev1", objects=["kernel"])
        self.record = dict(origin=self.origin, captures={"1": {"kernel": 8}}, checks=["graph.capture"], window="O")
        self.record.update(checksum=digest(self.record), generation=9, graph_id=digest(self.g["entries"]))

    def view(self, rank=None):
        end = self.group if rank is None else dict(worker=[rank])
        caps = graph_view.captures_for(self.data, self.group, end, [self.record])
        rows = evidence.project(self.data, self.group, end, caps, None, None, {}, None, True)
        return graph_view.project(self.data, self.group, end, caps, rows)

    def test_reject_swapped_owner_generation_program_process_version_or_window(self):
        self.assertEqual(self.view()["joins"][0]["result"], "HIT")
        for field, value in (("pid", 35), ("epoch", 8), ("verification_tx", "late"),
                             ("observed_tx", "another"), ("active", {"digest": "wrong"})):
            with self.subTest(field=field):
                self.assertFalse(self.view(dict(self.worker, **{field: value}))["complete"])
        for field, value in (("owner", "draft"), ("kind", "segmented"), ("fields", {"num_tokens": 2})):
            with self.subTest(field=field), patch.dict(self.g["descriptors"]["1"], {field: value}):
                self.assertFalse(self.view()["complete"])
        for field, value in (("entries", {"1": 62}), ("rebuilds", 10), ("terminal_replays", {})):
            with self.subTest(field=field), patch.dict(self.g, {field: value}):
                self.assertFalse(self.view()["complete"])
        for key in ("instance", "prior_tx"):
            with patch.dict(self.data, {key: "wrong"}):
                self.assertFalse(self.view()["complete"])
        with patch.dict(self.record["captures"]["1"], {"kernel": 200}):
            self.assertFalse(self.view()["complete"])

    def test_not_hit_is_distinct_from_unobserved(self):
        self.g["terminal_replays"] = self.g["replays"] = {}
        view = self.view()
        self.assertTrue(view["complete"])
        self.assertEqual((view["joins"][0]["result"], view["selected"]["covered"]), ("NOT_HIT", 0))
        self.assertEqual(self.worker["graph"]["entries"], {"1": 61})
        self.g.pop("terminal_replays")
        self.assertFalse(self.view()["complete"])

    def test_recovery_direct_and_captured_parameters_remain_independent(self):
        from vllm_ascend_hotreload.verifier.v3 import selection, views
        _, request = selection.pack("collect", dict(
            source="base", objects=["kernel"], execution=True, graph="capture,replay",
            parameters="BLOCK_SIZE,grid,capture.BLOCK_SIZE,capture.grid"))
        request = selection.expand("collect", request)
        request.update(prior_tx="undo", instance="dev1")
        self.assertEqual(request["_capture_only"], [])
        self.worker.update(active=None, stage="clean", active_slots=[
            dict(origin="LIVE_BASE", site="s", digest="base", identities={"kernel": "id"},
                 scope=dict(required=["kernel"], parameters={"kernel": {"BLOCK_SIZE": 64}}))])
        event = dict(symbol="kernel", site="s", capture=True, count=8, warmup=False,
                     parameters={"BLOCK_SIZE": 64}, grid=[1])
        proof = dict(expected_parameters={"kernel": {"BLOCK_SIZE": 64}}, unidentified=0)
        direct = dict(event, capture=False, count=1, grid=[4], parameters={"BLOCK_SIZE": 128})
        self.worker["live_proofs"] = {"0": dict(proof, calls={"kernel": 1}, observations=[direct])}
        self.origin.update(binding="base", tx_id="undo", recovery=True)
        self.record.update(checks=["triton.params", "graph.capture"], events={"1": [event]}, proof=proof)
        self.record["checksum"] = digest({k: v for k, v in self.record.items()
                                          if k not in ("checksum", "generation", "graph_id")})
        caps = graph_view.captures_for(request, self.group, self.group, [self.record])
        rows = evidence.project(request, self.group, self.group, caps, None, None, {}, None, True)
        graph = graph_view.project(request, self.group, self.group, caps, rows)
        self.assertEqual(graph["joins"][0]["result"], "HIT")
        result = views.project(request, rows, graph)
        params = {(p["source"], p["field"]): p for p in result["answers"] if p["check"] == "parameters"}
        self.assertEqual(params["direct", "BLOCK_SIZE"]["result"], "PARAMETER_MISMATCH")
        self.assertEqual(params["capture", "BLOCK_SIZE"]["result"], "MATCH")
        self.assertEqual(params["direct", "grid"]["actual"], [4])
        self.assertEqual(params["capture", "grid"]["actual"], [1])

    def test_capture_parameter_and_artifact_join_one_terminal_without_claiming_direct_launch(self):
        self.data.update(selection=dict(graph=["replay"], parameters=["capture.BLOCK", "capture.artifact"]),
                         checks=["triton.params", "triton.artifact", "graph.replay"],
                         _capture=["triton.params", "triton.artifact"],
                         _capture_only=["triton.params", "triton.artifact"])
        event = dict(symbol="kernel", site="s", capture=True, count=8, binary="h",
                     warmup=False, parameters={"BLOCK": 42}, grid=[1])
        self.record.update(checks=self.data["_capture"], events={"1": [event]},
                           proof=dict(expected_parameters={"kernel": {"BLOCK": 42}}, unidentified=0))
        self.record["checksum"] = digest({k: v for k, v in self.record.items()
                                          if k not in ("generation", "graph_id", "checksum")})
        g = self.view()
        self.assertTrue(g["complete"], g)
        self.assertEqual(len(g["joins"]), 1)
        self.assertEqual(g["joins"][0]["source"], "capture_replay")
        self.assertEqual(g["selected"]["covered"], 1)

    def test_scope_does_not_erase_actual_route(self):
        self.worker["routes"] = dict(root_observable=True, eager=1)
        self.g["entries"]["2"] = 42
        self.g["descriptors"]["2"] = dict(owner="target", kind="full", fields={"num_tokens": 2})
        self.data.update(selection=dict(graph=["route", "replay"]), checks=["graph.replay"], descriptors=["2"])
        g = self.view()
        self.assertEqual(g["selected"]["covered"], 0)
        self.assertEqual(g["inventory"][0]["replay"], "NOT_HIT")
        self.assertEqual(g["routes"][0]["paths"], "MIXED")
        self.assertEqual(g["routes"][0]["replay"], {"1": 1})

    def test_mixed_and_nested_fallback_require_positive_root_entry_and_cleanup(self):
        desc = Descriptor(1)
        m = manager(desc)
        model = torch.nn.Identity()
        graphs = Graphs(NS(cudagraph_manager=m, model=model))
        original = m.run_fullgraph
        ctx = NS(get_forward_context=lambda: NS(cudagraph_runtime_mode=NS(name="NONE")))
        with patch.dict(sys.modules, {"vllm.forward_context": ctx}):
            with graphs.replay_probe(), graphs.route_probe() as seen:
                model(1)
                m.run_fullgraph(desc)
                self.assertEqual(seen["eager"], 1)
                self.assertEqual(seen["fallback"], 0)
            self.assertFalse(model._forward_pre_hooks)
            self.assertIs(m.run_fullgraph, original)
            self.worker["routes"] = seen
            self.data["selection"]["graph"].append("route")
            route = self.view()["routes"][0]
            self.assertEqual((route["paths"], route["fallback"]), ("MIXED", "NOT_OBSERVED"))

            m.run_fullgraph = fallback = lambda entry: model(2)
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                with graphs.route_probe() as seen:
                    m.run_fullgraph(desc)
                    raise RuntimeError("test failure")
            self.assertFalse(model._forward_pre_hooks)
            self.assertIs(m.run_fullgraph, fallback)
            self.assertEqual(seen["fallback"], 1)
