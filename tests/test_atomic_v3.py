"""V3 end-to-end tests over the actual local protocol, two Workers and CPU graph doubles."""
import asyncio
import json
from unittest.mock import patch
import unittest

from . import test_agent_tools as fixture
from vllm_ascend_hotreload.tools.client import Client
from vllm_ascend_hotreload.atomic.protocol import SCHEMA
from vllm_ascend_hotreload.atomic import sources


class Atomic(unittest.IsolatedAsyncioTestCase):
    create = fixture.Tools.create
    deploy = fixture.Tools.deploy
    setUp = fixture.Tools.setUp
    source = fixture.Tools.source
    body = fixture.Tools.body
    scheduler_case = fixture.Tools.scheduler_case
    assert_clean = fixture.Tools.assert_clean

    def serve(self, shapes=()):
        fixture.fixture.Transactions.service(self, shapes=shapes)
        self.inputs = fixture.request_set(*(shapes or (1,)))
        frontend = self.svc.request

        async def wire(path, state, action, body):
            reply = await frontend(path, state, action, json.loads(json.dumps(body)))
            return json.loads(json.dumps(reply))

        self.svc.request = wire

        async def send(target, action, **kw):
            message = json.loads(json.dumps(dict(action=action, **kw)))
            return json.loads(json.dumps(await self.svc.handle(message)))

        self.enterContext(patch.object(fixture.client, "request", send))
        self.addAsyncCleanup(self.close_slot)
        self.api = Client("dev", owner="a"*32, protocol=3)

    async def close_slot(self):
        slot = getattr(getattr(self.control, "_atomic", None), "slot", None)
        if slot and not self.control.quarantined:
            await self.api.call("abort", tx_id=slot.tx_id)

    async def call(self, op, code, **data):
        result = await self.api.call(op, **data)
        self.assertEqual(result["code"], code, (op, str(result)[:1450], self.control.quarantined))
        self.assertEqual(result["schema"], SCHEMA)
        return result

    async def plan(self, index):
        self.source(index)
        diff = await self.call("diff", "DIFF_READY")
        row = await self.call("resolve", "PLANNED", diff_id=diff["diff_id"])
        self.plan_id = row["plan_id"]
        return row

    async def stage(self, index=1, **kwargs):
        if index is not None:
            await self.plan(index)
        result = await self.call("apply", "CANDIDATE_INSTALLED", plan_id=self.plan_id, **kwargs)
        self.assertFalse(self.gate.open)
        self.tx = result["tx_id"]
        return result

    async def publish(self, index=1):
        await self.stage(index)
        result = await self.call("commit", "COMMITTED", tx_id=self.tx)
        self.assertTrue(self.gate.open)
        self.assertEqual(result["verification"]["state"], "UNVERIFIED")
        return result

    def no_verifier(self):
        for hook in ("live.tool_window.Window.start", "live.entry_window.EntryWindow.claim",
                     "live.kernel_window.KernelWindow.start", "live.definitions._Probe",
                     "live.graph.Graphs.replay_probe", "live.graph.Graphs.recordings",
                     "atomic.observe.observe", "live.transaction._batch", "atomic.participant._record"):
            self.enterContext(patch("vllm_ascend_hotreload." + hook,
                                    side_effect=AssertionError("unexpected call " + hook)))
        self.enterContext(patch.object(self.client, "generate", side_effect=AssertionError("unexpected inference")))

    async def test_v3_history_rejects_worker_writes_before_dispatch(self):
        self.serve()
        self.svc.policy = "agent"
        self.svc.agent_generation = 0
        await self.publish()
        before = await self.call("rollback.info", "RECOVERY_INFO")
        starts = self.svc.transactions_started
        for action in ("agent_worker", "trial"):
            msg = dict(action=action, request_id="mixed-" + action, session=self.svc.folder.name,
                       expected_revision=1)
            if action == "agent_worker":
                msg.update(variant="worker_hook_" + "a" * 64, agent_generation=0)
            else:
                msg.update(spec=dict(kind="python", site="model.forward", variant="worker_hook_" + "a" * 64))
            self.assertEqual((await self.svc.handle(msg))["code"], "INCOMPATIBLE_HISTORY")
            self.assertIsNone(self.svc.records.get(msg["request_id"]))
        self.assertEqual(self.svc.transactions_started, starts)
        self.assertIsNone(self.svc.uncertain)
        self.assertTrue(self.gate.open)
        inventory = await self.svc.handle(dict(action="sites", selector={"prefix": "model."}))
        self.assertEqual(len(inventory["ranks"]), 2)
        await self.call("rollback.execute", "ROLLED_BACK", point_id=before["point_id"])

    async def test_worker_generation_invalidates_v3_plan_even_at_revision_zero(self):
        self.serve()
        await self.plan(1)
        self.svc.agent_generation = 1
        await self.call("apply", "INCOMPATIBLE_HISTORY", plan_id=self.plan_id)
        await self.call("status", "STATUS")
        self.assertTrue(self.gate.open)
        self.assertIsNone(self.svc.uncertain)
        self.assertEqual(self.control.epoch, 0)

    async def test_pure_transaction_and_single_rollback(self):
        self.serve()
        self.no_verifier()
        first = await self.publish()
        await self.publish(2)
        info = await self.call("rollback.info", "RECOVERY_INFO")
        self.assertEqual(info["depth"], 1)
        self.assertEqual(info["parent_id"], first["published"])
        await self.stage(3)
        row = await self.call("abort", "ABORTED", tx_id=self.tx)
        self.assertTrue(row["integrity"]["managed_state_restored"])
        current = await self.call("rollback.preflight", "PREFLIGHT")
        self.assertEqual(current["point_id"], info["point_id"])
        await self.call("rollback.execute", "STALE_PARENT", parent_id="stale")
        await self.call("rollback.execute", "ROLLED_BACK", point_id=current["point_id"])
        self.assertTrue(self.gate.open)
        self.assertEqual(self.control.active_digest, first["published"])
        await self.call("rollback.execute", "NO_HISTORY")
        self.assertEqual(self.client.calls["generate"], 0)

    async def test_graph_construction_requires_no_validation_run(self):
        self.serve((1, 2))
        self.no_verifier()
        await self.publish()
        self.assertEqual([r.graphs.rebuilds for r in self.rows], [1, 1])
        await self.call("rollback.execute", "ROLLED_BACK")
        self.assertTrue(self.gate.open)
        self.assertEqual([r.graphs.rebuilds for r in self.rows], [2, 2])
        self.assertEqual(self.client.calls["generate"], 0)

    async def test_expiry_preserves_parent(self):
        self.serve()
        await self.publish()
        info = await self.call("rollback.info", "RECOVERY_INFO")
        await self.stage(2, lease_ms=300)
        other = Client("dev", owner="b"*32, protocol=3)
        self.assertEqual((await other.call("abort", tx_id=self.tx))["code"], "NOT_OWNER")
        async def released():
            while self.control._atomic.slot and not self.control.quarantined:
                await asyncio.sleep(.02)
        await asyncio.wait_for(released(), 3)
        result = await self.call("status", "STATUS", tx_id=self.tx)
        self.assertEqual(result["state"], "LEASE_EXPIRED")
        self.assertTrue(self.gate.open)
        current = await self.call("rollback.preflight", "PREFLIGHT")
        self.assertEqual(current["point_id"], info["point_id"])

    async def test_optional_evidence_reuse_and_decision(self):
        self.serve()
        await self.call("last", "NO_REPORT")
        before = await self.call("baseline", "BASELINE_RECORDED", inputs=self.inputs)
        await self.stage()
        base = self.client.calls["generate"]
        static = await self.call("collect", "OBSERVED", tx_id=self.tx,
                                 checks=["python.binding", "cleanup", "ranks", "resources"])
        self.assertEqual(static["cost"]["requests"], 0)
        self.assertEqual(self.client.calls["generate"], base)
        dynamic = await self.call("collect", "OBSERVED", tx_id=self.tx,
                                  checks=["python.execution", "timing", "output.tokens"],
                                  inputs=self.inputs, baseline_id=before["baseline_id"])
        self.assertEqual(self.client.calls["generate"], base+1)
        self.assertEqual([r["result"] for r in dynamic["observations"] if r["check"] == "python.execution"],
                         ["HIT", "HIT"])
        self.assertEqual(dynamic["cost"]["requests"], 1)
        row = await self.call("collect", "OBSERVED", tx_id=self.tx, checks=["python.execution"],
                              objects=["nonexistent"], inputs=self.inputs)
        self.assertFalse(row["complete"])
        self.assertEqual(self.client.calls["generate"], base+2)
        self.assertFalse(self.gate.open)
        last = await self.call("collect", "OBSERVED", tx_id=self.tx, checks=["output.tokens"],
                               inputs=self.inputs, baseline_id=before["baseline_id"])
        self.assertFalse(last["instrumented"])
        self.assertEqual(last["observations"][0]["result"], "MATCH")
        with patch.object(self.client, "collective_rpc", side_effect=AssertionError("unexpected RPC")):
            self.assertTrue((await self.call("last", "LAST_REPORT"))["still_applicable"])
            self.assertTrue((await self.call("recorded", "RECORDED", evidence_id=last["evidence_id"],
                                             checks=["output.tokens"]))["complete"])
        await self.call("commit", "COMMITTED", tx_id=self.tx)
        current = await self.call("baseline", "BASELINE_REUSED", inputs=self.inputs, reuse=True)
        self.assertEqual(current["cost"]["requests"], 0)
        self.assertEqual((await self.call("last", "LAST_REPORT"))["report"]["evidence_id"], last["evidence_id"])
        self.assertEqual(self.client.calls["generate"], base+3)
        self.assertTrue(self.gate.open)

    async def test_capture_is_one_shot_and_replay_is_independent(self):
        self.serve((1, 2))
        await self.plan(1)
        arm = await self.call("arm", "OBSERVER_ARMED", plan_id=self.plan_id, checks=["graph.capture"])
        await self.stage(None, observe_id=arm["observe_id"])
        captured = await self.call("collect", "OBSERVED", tx_id=self.tx, checks=["graph.capture"])
        self.assertEqual(captured["cost"]["requests"], 0)
        self.assertEqual(len(captured["observations"]), 4)
        self.assertTrue(all(r["result"] == "HIT" for r in captured["observations"]), captured["observations"])
        replay = await self.call("collect", "OBSERVED", tx_id=self.tx, checks=["graph.replay", "output.tokens"],
                                 inputs=self.inputs)
        self.assertTrue(replay["complete"], replay["missing"])
        self.assertEqual(replay["cost"]["requests"], 3)
        await self.call("abort", "ABORTED", tx_id=self.tx)
        missing = await self.call("collect", "OBSERVED", checks=["graph.capture"])
        self.assertTrue(all(r["result"] == "NOT_RECORDED" for r in missing["observations"]))
        self.assertTrue(self.gate.open)
        await self.call("apply", "STALE_EVIDENCE", plan_id=self.plan_id, observe_id=arm["observe_id"])

    async def test_binding_only_is_zero_request(self):
        self.serve()
        pause = self.client.calls["pause"]
        row = await self.call("collect", "OBSERVED", checks=["binding", "ranks", "resources"])
        self.assertEqual(row["cost"]["requests"], 0)
        self.assertEqual(pause, self.client.calls["pause"])
        self.assertFalse(row["complete"])
        await self.stage()
        row = await self.call("collect", "OBSERVED", tx_id=self.tx, checks=["binding"], ranks=[1])
        self.assertEqual([r["rank"] for r in row["observations"]], [1])
        await self.call("commit", "COMMITTED", tx_id=self.tx)
        await self.call("baseline", "NO_BASELINE", inputs=self.inputs, reuse=True)
        await self.call("rollback.execute", "ROLLED_BACK")
        self.assertEqual(self.client.calls["generate"], 0)

    def portable(self):
        # Small real, local asset tree. Only the package search path is mocked.
        self.enterContext(patch.object(sources, "_locate", return_value=self.installed.parent))
        self.enterContext(patch.object(sources, "package_roots",
                                       return_value={"vllm_ascend": str(self.installed.parent)}))
        folder = self.root / "model"
        folder.mkdir()
        self.weights = folder / "weights.safetensors"
        self.weights.write_bytes(b"weight fixture")
        (folder / "tokenizer.json").write_bytes(b"{}")
        (folder / "config.json").write_bytes(b"{}")
        self.client.vllm_config.model_config.model = str(folder)
        self.client.vllm_config.model_config.tokenizer = str(folder)

    async def test_checkpoint_v0_to_v5_and_back(self):
        self.serve()
        self.portable()
        self.no_verifier()
        self.source(19)
        saved = await self.call("checkpoint.create", "CHECKPOINT_CREATED", name="baseline")
        self.assertTrue(saved["workspace_diverged"])
        key = saved["checkpoint_id"]
        for i in range(1, 6):
            result = await self.publish(i)
            self.assertEqual(result["rollback"]["depth"], 1)
        self.assertEqual((await self.call("checkpoint.info", "CHECKPOINT_INFO", name="baseline"))["checkpoint_id"], key)
        editor = self.file.read_bytes()
        await self.call("checkpoint.restore", "ONLINE_READY", checkpoint_id=key, dry_run=True)
        row = await self.call("checkpoint.restore", "CHECKPOINT_RESTORED", name="baseline", if_current=key)
        self.assertEqual(row["revision"], 6)
        self.assertEqual(row["content_id"], saved["content_id"])
        self.assertEqual(row["rollback"]["parent_id"], result["published"])
        self.assertTrue(row["workspace_diverged"])
        self.assertEqual(self.file.read_bytes(), editor)
        self.assertTrue(all(self.initial[i].co_consts == fn.__func__.__code__.co_consts
                            for i, fn in enumerate(self.aliases)))
        await self.call("diff", "DIFF_READY")
        await self.call("checkpoint.restore", "NO_CHANGE", checkpoint_id=key)
        await self.call("rollback.execute", "ROLLED_BACK")
        self.assertEqual(self.control.active_digest, result["published"])
        await self.call("rollback.execute", "NO_HISTORY")
        await self.call("diff", "NO_CHANGE")
        self.assertEqual(self.client.calls["generate"], 0)
        self.assertTrue(self.gate.open)

    async def test_named_checkpoint_cas_and_graph_restore(self):
        self.serve((1, 2))
        self.portable()
        key = (await self.call("checkpoint.create", "CHECKPOINT_CREATED", name="stable"))["checkpoint_id"]
        first = await self.publish()
        await self.call("checkpoint.update", "CHECKPOINT_CONFLICT", name="stable", if_current="old")
        moved = await self.call("checkpoint.update", "CHECKPOINT_UPDATED", name="stable", if_current=key, keep_old=True)
        self.assertNotEqual(key, moved["checkpoint_id"])
        self.assertEqual(len((await self.call("checkpoint.list", "CHECKPOINT_LIST"))["checkpoints"]), 2)
        await self.call("checkpoint.restore", "CHECKPOINT_CONFLICT", name="stable", if_current=key)
        restored = await self.call("checkpoint.restore", "CHECKPOINT_RESTORED", checkpoint_id=key)
        self.assertEqual(restored["rollback"]["parent_id"], first["published"])
        self.assertEqual([r.graphs.rebuilds for r in self.rows], [2, 2])
        await self.call("checkpoint.release", "CHECKPOINT_RELEASED", checkpoint_id=key)
        await self.call("checkpoint.restore", "CHECKPOINT_NOT_FOUND", checkpoint_id=key)
        await self.call("checkpoint.restore", "CHECKPOINT_RESTORED", checkpoint_id=moved["checkpoint_id"])
        self.assertEqual([r.graphs.rebuilds for r in self.rows], [3, 3])
        await self.call("checkpoint.release", "CHECKPOINT_IN_USE", checkpoint_id=moved["checkpoint_id"])
        await self.call("checkpoint.release", "CHECKPOINT_RELEASED", name="stable", if_current=moved["checkpoint_id"])
        self.assertEqual(self.client.calls["generate"], 0)

    async def test_durable_sample_and_corruption(self):
        self.serve()
        self.portable()
        base = await self.call("baseline", "BASELINE_RECORDED", inputs=self.inputs)
        cp = await self.call("checkpoint.create", "CHECKPOINT_CREATED", name="saved", reference_id=base["baseline_id"])
        self.control._atomic.observations = None
        self.svc.atomic.cache.clear()
        await self.publish(1)
        ref = await self.call("import_reference", "REFERENCE_IMPORTED", checkpoint_id=cp["checkpoint_id"],
                              reference_id=base["baseline_id"])
        results = await self.call("collect", "OBSERVED", checks=["output.tokens"], inputs=self.inputs,
                                  baseline_id=ref["baseline_id"])
        self.assertEqual(results["observations"][0]["result"], "MATCH")
        self.weights.write_bytes(b"changed")
        await self.call("checkpoint.restore", "DEPENDENCY_UNAVAILABLE", checkpoint_id=cp["checkpoint_id"])
        with self.svc.atomic.library.connect(write=True) as db:
            db.execute("UPDATE objects SET data=? WHERE oid=(SELECT oid FROM objects LIMIT 1)", (b"bad",))
        await self.call("checkpoint.restore", "CHECKPOINT_CORRUPT", checkpoint_id=cp["checkpoint_id"])
        self.assertEqual(self.control.epoch, 1)
        self.assertTrue(self.gate.open)

    async def test_startup_uses_private_materialization(self):
        from vllm_ascend_hotreload.atomic import startup
        from vllm_ascend_hotreload.managed.ipc import MANAGED
        from pathlib import Path
        import os
        self.serve()
        self.portable()
        await self.publish()
        expected = self.file.read_bytes()
        cp = await self.call("checkpoint.create", "CHECKPOINT_CREATED", name="cold")
        self.source(9)
        destination = self.root / "fresh"
        destination.mkdir(mode=0o700)
        path = str(self.svc.atomic.library.path)
        env = {startup.ENV: path, MANAGED: str(destination)}
        with patch.dict(os.environ, {startup.ENV: path}), patch(
                "vllm_ascend_hotreload.managed.restart._locate", return_value=self.installed.parent):
            native = ["vllm", "serve", str(self.root / "model")]
            edits = startup.prepare(destination, env, None, native, cp["checkpoint_id"])
            rel = self.file.relative_to(self.repo)
            self.assertEqual((Path(edits)/rel).read_bytes(), expected)
            self.assertEqual((destination/"cold"/rel).read_bytes(), expected)
            self.assertNotEqual(self.file.read_bytes(), expected)
            with patch.dict(os.environ, env):
                self.assertEqual(startup.witness()[1]["content_id"], cp["content_id"])
                with self.assertRaisesRegex(ValueError, "no managed modules|elsewhere"):
                    startup.origins()

    async def test_decision_order_and_replay(self):
        self.serve()
        sent = self.svc.request
        seen = []

        async def fence(path, state, action, body):
            if action == "v3.release":
                self.assertFalse(self.gate.open)
                entry = self.svc.records.get(body["tx_id"])["result"]
                self.assertTrue(entry["release_pending"])
                seen.append(entry["code"])
            return await sent(path, state, action, body)

        with patch.object(self.svc, "request", fence):
            await self.stage()
            await self.call("commit", "PREFLIGHT", tx_id=self.tx, dry_run=True)
            self.assertFalse(self.gate.open)
            await self.call("commit", "COMMITTED", tx_id=self.tx, request_id="decision")
            replay = await self.call("commit", "COMMITTED", tx_id=self.tx, request_id="decision")
            self.assertTrue(replay["replayed"])
            await self.call("rollback.execute", "ROLLED_BACK")
        self.assertEqual(seen, ["COMMITTED", "ROLLED_BACK"])

    async def test_failure_keeps_previous_and_can_undo(self):
        self.serve((1, 2))
        await self.publish()
        second = await self.publish(2)

        def refused(action, rows):
            if action == "rebuild":
                rows[1].update(ok=False, error="test_build_error")

        self.client.inject = refused
        await self.plan(3)
        declined = await self.call("apply", "NOT_APPLIED", plan_id=self.plan_id)
        self.assertTrue(declined["integrity"]["restored"])
        rollback = await self.call("rollback.execute", "RESTORED_AFTER_ERROR")
        self.assertTrue(rollback["integrity"]["restored"])
        self.assertTrue(self.gate.open)
        self.assertEqual(self.control.active_digest, second["published"])
        self.client.inject = lambda *args: None
        self.assertEqual((await self.call("rollback.info", "RECOVERY_INFO"))["point_id"],
                         second["rollback"]["point_id"])
        await self.call("rollback.execute", "ROLLED_BACK")

    async def test_lost_reverse_ack_isolates(self):
        self.serve()
        await self.publish()
        sent = self.svc.request

        async def lost(path, state, action, body):
            reply = await sent(path, state, action, body)
            if action == "v3.rollback.execute":
                self.assertFalse(self.gate.open)
                raise asyncio.IncompleteReadError(b"", 1)
            return reply

        with patch.object(self.svc, "request", lost):
            reply = await self.call("rollback.execute", "COMMIT_UNKNOWN", request_id="lost")
        self.assertTrue(reply["isolated"])
        self.assertFalse(self.gate.open)
        self.assertTrue((await self.call("rollback.execute", "COMMIT_UNKNOWN", request_id="lost"))["replayed"])
        self.assertFalse(self.gate.open)

    async def test_missing_commit_proof_isolates(self):
        self.serve()
        await self.stage()
        sent = self.svc.request

        async def incomplete(path, state, action, body):
            reply = await sent(path, state, action, body)
            if action == "v3.commit":
                self.assertFalse(self.gate.open)
                reply = json.loads(json.dumps(reply))
                reply["transaction"]["after"].pop()
            return reply

        with patch.object(self.svc, "request", incomplete):
            reply = await self.call("commit", "COMMIT_UNKNOWN", tx_id=self.tx)
        self.assertTrue(reply["isolated"])
        self.assertTrue(self.control.quarantined)
        self.assertFalse(self.gate.open)

    async def test_data_mismatch_does_not_call_rollback(self):
        self.serve()
        sample = await self.call("baseline", "BASELINE_RECORDED", inputs=self.inputs)
        await self.stage()
        from vllm_ascend_hotreload.live import transaction
        async def mismatch(*args, terminations, **kwargs):
            terminations.append(dict(length=2, finish_reason="length"))
            return [(9988, 9999)]
        with patch.object(transaction, "_batch", mismatch):
            observed = await self.call("collect", "OBSERVED", tx_id=self.tx, checks=["output.tokens"],
                                       inputs=self.inputs, baseline_id=sample["baseline_id"])
        self.assertEqual(observed["observations"][0]["result"], "OUTPUT_MISMATCH")
        self.assertFalse(self.gate.open)
        await self.call("commit", "COMMITTED", tx_id=self.tx)
        await self.call("baseline", "NO_BASELINE", inputs=self.inputs, reuse=True)
        await self.call("rollback.execute", "ROLLED_BACK")

    async def test_input_v2_early_stop_and_scope(self):
        from types import SimpleNamespace as NS
        from vllm_ascend_hotreload.atomic.protocol import Invalid
        self.serve()
        req = dict(schema="hr.input/2", sampling=dict(temperature=0, ignore_eos=False),
                   waves=[{"id": "long", "prompts": [[101, 195]], "count": 9}])

        async def stop(prompt, params, request_id):
            self.assertEqual(params.max_tokens, 9)
            self.assertFalse(params.ignore_eos)
            yield NS(finished=True, outputs=[NS(token_ids=[113], finish_reason="stop")])
        with patch.object(self.client, "generate", stop):
            row = await self.call("collect", "OBSERVED", checks=["output.tokens", "timing"], inputs=req)
        self.assertEqual(row["observations"][0]["actual"], [113])
        self.assertEqual(row["observations"][0]["finish_reason"], "stop")
        self.assertFalse(row["instrumented"])
        self.assertTrue(self.gate.open)
        req["sampling"]["temperature"] = 1
        with self.assertRaises(Invalid):
            await self.api.call("collect", checks=["timing"], inputs=req)
        with self.assertRaises(Invalid):
            await self.api.call("apply", plan_id="p", baseline_id="b")
        with self.assertRaises(Invalid):
            await self.api.call("collect", checks=["graph.replay"])

    async def test_scoped_logits_and_numeric_comparison(self):
        import torch
        self.serve()
        model = self.client.vllm_config.model_config
        model.get_vocab_size = lambda: 300
        req = dict(schema="hr.input/2", sampling=dict(temperature=0, ignore_eos=True),
                   waves=[dict(prompts=[[101, 195]], count=1)])
        opts = dict(positions=[0], vocab_ids=[4, 198], inputs=req, max_bytes=16)
        values = torch.zeros((1, 300))
        for w in self.client.workers:
            w.step = lambda index, w=w: w.model_runner.model.compute_logits(values)
        base = await self.call("baseline", "BASELINE_RECORDED", **opts)
        values[0, 198] = 2.5
        seen = await self.call("collect", "OBSERVED", checks=["output.logits", "output.tokens"],
                               baseline_id=base["baseline_id"], **opts)
        self.assertEqual([r["max_abs"] for r in seen["observations"] if r["check"] == "output.logits"], [2.5, 2.5])
        self.assertEqual(seen["observations"][-1]["result"], "MATCH")
        for w in self.client.workers:
            self.assertNotIn("compute_logits", vars(w.model_runner.model))
        opts["max_bytes"] = 8
        await self.call("collect", "BUDGET_EXCEEDED", checks=["output.logits"], **opts)
        self.assertTrue(self.gate.open)

    async def test_capture_restore_and_rollback_tickets(self):
        self.serve((1, 2))
        await self.stage()
        arm = await self.call("arm", "OBSERVER_ARMED", tx_id=self.tx, on="abort", checks=["graph.capture"])
        await self.call("abort", "ABORTED", tx_id=self.tx, observe_id=arm["observe_id"])
        restored = await self.call("collect", "OBSERVED", checks=["graph.capture"])
        self.assertTrue(restored["complete"], restored["missing"])
        self.assertTrue(all(r["capture_window"] == arm["observe_id"] for r in restored["observations"]))
        await self.publish(2)
        point = (await self.call("rollback.status", "RECOVERY_STATUS"))["point_id"]
        arm = await self.call("arm", "OBSERVER_ARMED", point_id=point, on="rollback",
                              checks=["graph.capture"], ranks=[0])
        await self.call("rollback.execute", "ROLLED_BACK", point_id=point, observe_id=arm["observe_id"])
        observed = await self.call("collect", "OBSERVED", checks=["graph.capture"])
        self.assertEqual({(r["rank"], r["result"]) for r in observed["observations"]},
                         {(0, "HIT"), (1, "NOT_RECORDED")})
        self.assertEqual(self.client.calls["generate"], 0)

    async def test_armed_rollback_base_replay_in_one_window(self):
        self.serve((1, 2))
        await self.publish()
        point = (await self.call("rollback.status", "RECOVERY_STATUS"))["point_id"]
        arm = await self.call("arm", "OBSERVER_ARMED", point_id=point, on="rollback",
                              objects=["model.forward"], view_version=1, selection={"graph": ["capture"]})
        rb = await self.call("rollback.execute", "ROLLED_BACK", point_id=point, observe_id=arm["observe_id"])
        self.assertEqual(self.client.calls["generate"], 0)
        options = dict(objects=["model.forward"], source="base", view_version=1, inputs=self.inputs,
                       selection={"execution": "entry", "graph": ["capture", "replay", "route"]})
        out = await self.call("collect", "OBSERVED", **options)
        self.assertEqual(out["cost"]["requests"], 3)
        self.assertEqual(self.client.calls["generate"], 3)
        self.assertTrue(out["cleanup"]["confirmed"])
        links = out["summary"]["graph"]["joins"]
        self.assertEqual({(r["rank"], r["descriptor"]) for r in links}, {(i, d) for i in (0, 1) for d in ("1", "2")})
        self.assertTrue(all(r["result"] == "HIT" and r["tx_id"] == rb["tx_id"]
                            and r["binding"] == "base" and r["capture_window"] == arm["observe_id"]
                            for r in links), links)
        from vllm_ascend_hotreload.rollback.log import linked
        from vllm_ascend_hotreload.contracts.messages import Invalid
        linked(rb, out)
        for field in ("tx_id", "generation", "epoch", "terminal", "program", "descriptor"):
            with patch.dict(links[1], {field: "wrong"}), self.assertRaises(Invalid):
                linked(rb, out)
        self.control._atomic.captures[1]["origin"]["tx_id"] = "old"
        stale = await self.call("collect", "OBSERVED", **options)
        self.assertFalse(stale["requested"]["complete"])
        self.assertFalse(any(r["rank"] == 1 and r["result"] == "HIT" for r in stale["summary"]["graph"]["joins"]))
        self.assertTrue(self.gate.open)

    async def test_leaked_observer_never_opens(self):
        self.serve()
        await self.stage()

        def leak(action, rows):
            if action == "tool-close":
                rows[0]["probe_active"] = True
        self.client.inject = leak
        reply = await self.call("collect", "QUARANTINED", tx_id=self.tx, checks=["python.execution"],
                                inputs=self.inputs)
        self.assertTrue(reply["isolated"])
        self.assertFalse(self.gate.open)

    async def test_checkpoint_failure_keeps_existing_rollback_point(self):
        self.serve()
        self.portable()
        root = await self.call("checkpoint.create", "CHECKPOINT_CREATED", name="v0")
        await self.publish(1)
        await self.publish(2)
        parent = await self.call("rollback.status", "RECOVERY_STATUS")

        def reject(action, rows):
            if action == "install":
                rows[0].update(ok=False, error="injected")
        self.client.inject = reject
        await self.call("checkpoint.restore", "NOT_APPLIED", checkpoint_id=root["checkpoint_id"])
        self.assertEqual(self.control.epoch, 2)
        self.assertEqual((await self.call("rollback.status", "RECOVERY_STATUS"))["point_id"], parent["point_id"])
        self.client.inject = lambda *args: None
        self.assertTrue(self.gate.open)
        await self.call("rollback.execute", "ROLLED_BACK", point_id=parent["point_id"])
        self.assertEqual(self.client.calls["generate"], 0)

    async def test_unix_cli_v3(self):
        import os
        import sys
        from vllm_ascend_hotreload.managed.ipc import CONTROL, directory, listen
        self.serve()
        self.portable()

        async def hr(expected, *args):
            proc = await asyncio.create_subprocess_exec(sys.executable, "-B", "-m",
                "vllm_ascend_hotreload.managed.quick", "--protocol", "3", *args, "--target", "dev",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            out, err = await asyncio.wait_for(proc.communicate(), 30)
            self.assertEqual(proc.returncode, 0, (out[:900], err[:500]))
            row = json.loads(out)
            self.assertEqual(row["code"], expected)
            self.assertEqual(row["schema"], SCHEMA)
            return row

        with patch.dict(os.environ, ASCEND_HOTRELOAD_HOME=str(self.root / "home")):
            async with await listen(directory("dev", create=True) / CONTROL, self.svc.handle):
                cp = await hr("CHECKPOINT_CREATED", "checkpoint", "create", "--name", "known-good")
                self.source(1)
                d = await hr("DIFF_READY", "diff")
                p = await hr("PLANNED", "resolve", "--diff", d["diff_id"])
                t = await hr("CANDIDATE_INSTALLED", "apply", "--plan", p["plan_id"], "--lease-ms", "10000")
                await hr("OBSERVED", "verify", "--check", "binding", "--tx", t["tx_id"])
                await hr("COMMITTED", "commit", "--tx", t["tx_id"])
                await hr("LAST_REPORT", "verify", "--last")
                await hr("PREFLIGHT", "rollback", "--dry-run")
                await hr("CHECKPOINT_RESTORED", "checkpoint", "restore", "--id", cp["checkpoint_id"])
                await hr("ROLLED_BACK", "rollback")
                self.assertTrue(self.gate.open)
                self.assertEqual(self.client.calls["generate"], 0)

    def protect(self):
        """One synthetic receiver mapping, real Worker checkpoint, bindings, bytes and controller."""
        from dataclasses import replace
        from types import SimpleNamespace as NS
        import numpy as np

        self.serve()
        self.client.workers = self.client.workers[:1]
        self.control.tp = 1
        self.client.vllm_config.parallel_config.tensor_parallel_size = 1
        discover = self.svc.discover

        async def single():
            members = await discover()
            members[0][1]["topology"] = {"tp": 1}
            return members

        self.svc.discover = single
        worker = self.rows[0]
        runner = worker.runner
        runner.ids = np.array([7, 11, 13], dtype=np.int32)
        cfg = runner.vllm_config
        cfg.model_config = NS(enforce_eager=True)
        cfg.scheduler_config = NS(async_scheduling=False)
        cfg.cache_config = NS(enable_prefix_caching=False)
        cfg.speculative_config = None
        cfg.parallel_config = NS(tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1)
        classify = worker._classify

        def fields(spec, *, resolved=None, trial=None):
            plan = classify(spec, resolved=resolved)
            if trial is not None:
                trial.update(sites={"runner.step": NS(owner=runner, in_model=False)}, recipe={},
                             effects=[("runner.step", "array", "ids")])
            return replace(plan, actions=plan.actions+("check_trial_state",))

        worker._classify = fields
        return runner

    async def test_protected_data_rollback_uses_latest_bytes(self):
        runner = self.protect()
        original = runner.ids
        await self.stage()
        original[:] = 9
        abort = await self.call("abort", "ABORTED", tx_id=self.tx)
        self.assertEqual(original.tolist(), [7, 11, 13])
        await self.stage()
        original[:] = 55
        commit = await self.call("commit", "COMMITTED", tx_id=self.tx)
        self.assertEqual(original.tolist(), [7, 11, 13])
        original[:] = [1, 3, 5]
        await self.call("rollback.preflight", "PREFLIGHT")

        def changed(action, rows):
            if action == "install":
                original[:] = 12
        self.client.inject = changed
        row = await self.call("rollback.execute", "ROLLED_BACK")
        self.assertTrue(row["integrity"]["checkpoint"])
        import hashlib
        import numpy as np
        for reply, stage, data in ((abort, "abort_final", [7, 11, 13]), (commit, "candidate_final", [7, 11, 13]),
                                   (row, "rollback_final", [1, 3, 5])):
            proof = reply["data_recovery"]
            self.assertTrue(proof["confirmed"] and proof["released"])
            self.assertEqual((proof["stage"], proof["restores"]), (stage, 1))
            field, = proof["fields"]
            self.assertEqual(field["field"], "ids")
            self.assertEqual((field["bytes"], field["changed_restores"], field["binding_only"]), (12, 1, False))
            self.assertEqual(field["saved"], hashlib.sha256(np.asarray(data, dtype=np.int32)).hexdigest())
            self.assertEqual(field["saved"], field["post"])
            self.assertFalse({"events", "token", "resident"} & proof.keys())
            self.assertNotIn("scratch", reply)
            if "transaction" in reply:
                self.assertEqual(reply["transaction"]["checkpoint_id"], proof["checkpoint_id"])
        self.assertNotIn("trial_buffers", self.control.receipts[row["tx_id"]][2])
        self.assertNotIn(commit["tx_id"], self.control.receipts)
        self.assertIs(original, runner.ids)
        self.assertEqual(original.tolist(), [1, 3, 5])
        self.assertEqual(self.client.calls["generate"], 0)

    async def test_protected_data_rebind_cannot_reopen(self):
        runner = self.protect()
        await self.stage()
        runner.ids = runner.ids.copy()
        row = await self.call("abort", "QUARANTINED", tx_id=self.tx)
        self.assertTrue(row["isolated"])
        self.assertFalse(self.gate.open)

    async def test_checkpoint_mismatch_and_read_lease(self):
        self.serve()
        self.portable()
        row = await self.call("checkpoint.create", "CHECKPOINT_CREATED", name="pin")
        key = row["checkpoint_id"]
        with self.svc.atomic.library.pin():
            await self.call("checkpoint.release", "CHECKPOINT_BUSY", name="pin", if_current=key)
        with patch.object(sources, "package_roots", return_value={"vllm_ascend": "/wrong/origin"}):
            await self.call("checkpoint.update", "SOURCE_UNAVAILABLE", name="pin", if_current=key)
        self.assertEqual((await self.call("checkpoint.info", "CHECKPOINT_INFO", name="pin"))["checkpoint_id"], key)
        self.assertTrue(self.gate.open)
        self.assertEqual(self.client.calls["generate"], 0)

    async def test_competing_writer_does_not_quarantine_the_deciding_owner(self):
        self.serve()
        await self.stage()
        sent = self.svc.request
        pending = []

        async def conflict(path, state, action, body):
            if action == "v3.commit":
                pending.append((await self.api.call("commit", tx_id=self.tx, request_id="other"))["code"])
            return await sent(path, state, action, body)

        with patch.object(self.svc, "request", conflict):
            await self.call("commit", "COMMITTED", tx_id=self.tx, request_id="owner")
        self.assertEqual(pending, ["TX_BUSY"])
        self.assertTrue(self.gate.open)
        self.assertFalse(self.control.quarantined)

    async def test_evidence_loss_does_not_consume_undo_right(self):
        self.serve((1, 2))
        await self.publish(1)
        await self.stage(2)
        await self.call("collect", "OBSERVED", tx_id=self.tx, checks=["graph.replay"], inputs=self.inputs)
        self.control._atomic.observations = None
        await self.call("abort", "ABORTED", tx_id=self.tx)
        await self.call("last", "NO_REPORT")
        total = self.client.calls["generate"]
        await self.call("rollback.execute", "ROLLED_BACK")
        self.assertEqual(total, self.client.calls["generate"])
        self.assertTrue(self.gate.open)

    async def test_republish_after_consumed_rollback_keeps_only_one_point(self):
        self.serve()
        self.no_verifier()
        first = await self.publish(1)
        await self.publish(2)
        await self.call("rollback.execute", "ROLLED_BACK")
        third = await self.publish(3)
        self.assertEqual(third["rollback"]["parent_id"], first["published"])
        await self.call("rollback.execute", "ROLLED_BACK")
        self.assertEqual(self.control.active_digest, first["published"])
        await self.call("rollback.execute", "NO_HISTORY")
        self.assertTrue(self.gate.open)

    async def test_early_timer_rearms_without_extending_or_stealing_lease(self):
        self.serve()
        self.no_verifier()
        await self.publish()
        info = await self.call("rollback.info", "RECOVERY_INFO")
        await self.stage(2, lease_ms=350)
        slot = self.control._atomic.slot
        old, deadline, started = slot.timer, slot.expires, slot.wait_start
        old.cancel()  # simulate a one-shot callback already dispatched
        await slot._expired(old)
        renewed = slot.timer
        self.assertIsNot(renewed, old)
        self.assertEqual((slot.expires, slot.wait_start), (deadline, started))
        self.assertFalse(self.gate.open)
        await slot._expired(old)
        self.assertIs(slot.timer, renewed)
        async def released():
            while self.control._atomic.slot and not self.control.quarantined:
                await asyncio.sleep(.01)
        await asyncio.wait_for(released(), 3)
        self.assertTrue(self.gate.open)
        self.assertEqual((await self.call("status", "STATUS", tx_id=self.tx))["state"], "LEASE_EXPIRED")
        self.assertEqual((await self.call("rollback.preflight", "PREFLIGHT"))["point_id"], info["point_id"])

    async def test_queued_old_timer_cannot_reverse_later_decision(self):
        self.serve()
        await self.stage()
        slot = self.control._atomic.slot
        handle = slot.timer
        await self.call("commit", "PREFLIGHT", tx_id=self.tx, dry_run=True)
        self.assertIsNot(slot.timer, handle)
        await slot._expired(handle)
        self.assertIs(self.control._atomic.slot, slot)
        await self.call("commit", "COMMITTED", tx_id=self.tx)
        await slot._expired(handle)
        self.assertTrue(self.gate.open)
        self.assertIsNone(self.control._atomic.slot)

    async def test_explicit_base_receiver_before_and_after_abort(self):
        self.serve()
        fields = dict(source="base", objects=["model.forward"])
        binding = await self.call("collect", "OBSERVED", checks=["python.binding"], **fields)
        self.assertEqual(binding["cost"]["requests"], 0)
        self.assertEqual([r["result"] for r in binding["observations"]], ["OBSERVED"] * 2)
        self.assertTrue(all(not r["patch_installed"] for r in binding["observations"]))
        known = [r["identity"] for r in binding["observations"]]
        before = await self.call("collect", "OBSERVED", checks=["python.execution"], inputs=self.inputs, **fields)
        self.assertEqual([r["result"] for r in before["observations"]], ["HIT"] * 2)
        await self.stage(2)
        await self.call("abort", "ABORTED", tx_id=self.tx)
        after = await self.call("collect", "OBSERVED", checks=["python.execution"], inputs=self.inputs, **fields)
        self.assertEqual([r["identity"] for r in after["observations"]], known)
        self.assertTrue(all(r["result"] == "HIT" and r["origin"] == "LIVE_BASE" for r in after["observations"]))
        await self.publish(3)
        await self.call("collect", "NOT_APPLICABLE", checks=["python.execution"], inputs=self.inputs, **fields)
        await self.call("rollback.execute", "ROLLED_BACK")
        back = await self.call("collect", "OBSERVED", checks=["python.execution"], inputs=self.inputs, **fields)
        self.assertEqual([r["identity"] for r in back["observations"]], known)
        self.assertTrue(self.gate.open)

    async def test_base_scope_unknown_has_no_credit(self):
        self.serve()
        answer = await self.call("collect", "OBSERVED", source="base", objects=["model.missing"],
                                 checks=["python.binding"])
        self.assertFalse(answer["complete"])
        self.assertEqual([r["result"] for r in answer["observations"]], ["NOT_INSTALLED"] * 2)
        self.assertEqual(self.client.calls["generate"], 0)
        self.assertTrue(self.gate.open)

    async def test_local_replies_and_stale_plans_do_not_accumulate(self):
        self.serve()
        self.no_verifier()
        first = await self.publish(1)
        plan = self.plan_id
        previous = first
        for n in range(2, 6):
            current = await self.publish(n)
            self.assertEqual(set(self.control.receipts), {previous["tx_id"], current["tx_id"]})
            self.assertEqual(self.control._atomic.local_replies, set(self.control.receipts))
            self.assertFalse(self.svc.atomic.plans)
            self.assertFalse(self.svc.atomic.diffs)
            previous = current
        await self.call("apply", "STALE_PLAN", plan_id=plan)
        record = await self.call("status", "RECEIPT", receipt_id=first["request_id"])
        self.assertEqual(record["receipt"]["published"], first["published"])
        await self.call("rollback.execute", "ROLLED_BACK")
        self.assertLessEqual(len(self.control.receipts), 2)
        await self.call("rollback.execute", "NO_HISTORY")
        self.assertTrue(self.gate.open)

    async def test_shared_checkpoint_gc_validates_other_manifests_atomically(self):
        self.serve()
        self.portable()
        a = await self.call("checkpoint.create", "CHECKPOINT_CREATED", name="a")
        b = await self.call("checkpoint.create", "CHECKPOINT_CREATED", name="b")
        self.assertEqual(a["storage"]["unique_source_bytes"], b["storage"]["unique_source_bytes"])
        store = self.svc.atomic.library
        with store.connect(write=True) as db:
            shared, = db.execute("SELECT oid FROM links WHERE id=? LIMIT 1", (b["checkpoint_id"],)).fetchone()
            db.execute("DELETE FROM links WHERE id=? AND oid=?", (b["checkpoint_id"], shared))
        match = dict(name="a", if_current=a["checkpoint_id"])
        await self.call("checkpoint.info", "CHECKPOINT_CORRUPT", name="b")
        await self.call("checkpoint.release", "CHECKPOINT_CORRUPT", dry_run=True, **match)
        await self.call("checkpoint.release", "CHECKPOINT_CORRUPT", **match)
        await self.call("checkpoint.update", "CHECKPOINT_CORRUPT", **match)
        intact = await self.call("checkpoint.info", "CHECKPOINT_INFO", name="a")
        self.assertEqual(intact["checkpoint_id"], a["checkpoint_id"])
        with store.connect(write=True) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM copies").fetchone(), (2,))
            self.assertTrue(store.blob(db, shared))
            db.execute("INSERT INTO links VALUES (?,?)", (b["checkpoint_id"], shared))
        await self.call("checkpoint.release", "PREFLIGHT", dry_run=True, **match)
        row = await self.call("checkpoint.release", "CHECKPOINT_RELEASED", **match)
        self.assertEqual(row["reclaimed_source_bytes"], 0)
        await self.call("checkpoint.restore", "NO_CHANGE", checkpoint_id=b["checkpoint_id"])
        row = await self.call("checkpoint.release", "CHECKPOINT_RELEASED", name="b", if_current=b["checkpoint_id"])
        self.assertEqual(row["reclaimed_source_bytes"], b["storage"]["unique_source_bytes"])
        self.assertEqual(row["storage"]["objects"], 0)
        self.assertTrue(self.gate.open)
        self.assertEqual(self.client.calls["generate"], 0)

    async def test_bad_name_mac_refuses_mutation(self):
        self.serve()
        self.portable()
        saved = await self.call("checkpoint.create", "CHECKPOINT_CREATED", name="pinned")
        with self.svc.atomic.library.connect(write=True) as db:
            db.execute("UPDATE refs SET mac=NULL WHERE name='pinned'")
        await self.call("checkpoint.release", "UNTRUSTED_SOURCE", name="pinned", if_current=saved["checkpoint_id"])
        self.assertTrue(self.gate.open)
        self.assertFalse(self.control.quarantined)

    async def test_corrupt_scratch_ack_does_not_release_gate(self):
        self.protect()
        await self.stage()
        sent = self.svc.request

        async def corrupt(path, state, action, body):
            answer = await sent(path, state, action, body)
            if action == "v3.commit":
                self.assertFalse(self.gate.open)
                answer["scratch"]["events"][-1]["fields"][0]["post"] = "0"*64
            return answer

        with patch.object(self.svc, "request", corrupt):
            row = await self.call("commit", "COMMIT_UNKNOWN", tx_id=self.tx)
        self.assertNotIn("data_recovery", row)
        self.assertTrue(row["isolated"])
        self.assertFalse(self.gate.open)
        self.assertTrue(self.control.quarantined)
        self.assertEqual(self.client.calls["generate"], 0)

    async def test_protected_observations_only_report_real_restores(self):
        runner = self.protect()
        await self.plan(1)
        baseline = await self.call("baseline", "BASELINE_RECORDED", plan_id=self.plan_id, inputs=self.inputs)
        self.assertTrue(baseline["cleanup"]["data_restored"])
        self.assertEqual(baseline["data_recovery"]["stage"], "baseline_final")
        await self.stage(None)
        runner.ids[:] = 8
        unused = await self.call("collect", "OBSERVED", checks=["ranks"], tx_id=self.tx)
        self.assertNotIn("data_recovery", unused)
        self.assertFalse(unused["cleanup"]["data_restored"])
        self.assertEqual(runner.ids.tolist(), [8, 8, 8])
        for i in (17, 18):
            runner.ids[:] = i
            report = await self.call("collect", "OBSERVED", checks=["output.tokens"], inputs=self.inputs,
                                     baseline_id=baseline["baseline_id"], tx_id=self.tx)
            self.assertTrue(report["cleanup"]["data_restored"])
            self.assertNotIn("data_recovery", report)
            self.assertEqual(runner.ids.tolist(), [7, 11, 13])
        commit = await self.call("commit", "COMMITTED", tx_id=self.tx)
        detail = commit["data_recovery"]
        self.assertEqual((detail["before_waves"], detail["restores"]), (2, 5))
        self.assertEqual(detail["fields"][0]["changed_restores"], 2)
        self.assertEqual(detail["fields"][0]["saved"], baseline["data_recovery"]["fields"][0]["saved"])
        self.assertTrue(self.gate.open)

    async def test_named_restore_capture_is_scoped_to_resolved_id(self):
        self.serve((1, 2))
        self.portable()
        first = await self.call("checkpoint.create", "CHECKPOINT_CREATED", name="start")
        key = first["checkpoint_id"]
        await self.publish(1)
        other = await self.call("checkpoint.create", "CHECKPOINT_CREATED", name="v1")
        current = await self.publish(2)
        arm = await self.call("arm", "OBSERVER_ARMED", on="restore", checkpoint_id=key, checks=["graph.capture"])
        args = dict(observe_id=arm["observe_id"])
        await self.call("checkpoint.restore", "STALE_EVIDENCE", checkpoint_id=other["checkpoint_id"], **args)
        foreign = Client("dev", owner="b"*32, protocol=3)
        refused = await foreign.call("checkpoint.restore", checkpoint_id=key, **args)
        self.assertEqual(refused["code"], "STALE_EVIDENCE")
        self.assertEqual([r.graphs.rebuilds for r in self.rows], [2, 2])
        self.assertTrue(self.gate.open)
        answer = await self.call("checkpoint.restore", "CHECKPOINT_RESTORED", name="start", if_current=key, **args)
        self.assertEqual(answer["rollback"]["parent_id"], current["published"])
        self.assertEqual(answer["verification"]["probes_opened"], 1)
        self.assertEqual(answer["verification"]["inference_requests"], 0)
        observed = await self.call("collect", "OBSERVED", source="capture", checks=["graph.capture"])
        self.assertEqual(len(observed["observations"]), 4)
        self.assertTrue(all(x["capture_window"] == arm["observe_id"] and x["generation"] == 3 and
                            x["result"] == "HIT" for x in observed["observations"]))
        self.assertNotIn(arm["observe_id"], self.control._atomic.tickets)
        await self.call("checkpoint.restore", "STALE_EVIDENCE", checkpoint_id=other["checkpoint_id"], **args)
        self.assertEqual(self.client.calls["generate"], 0)
        self.assertTrue(self.gate.open)
        back = await self.call("rollback.execute", "ROLLED_BACK")
        self.assertEqual(back["published"], current["published"])

    async def test_no_graph_restore_rejects_ticket_before_admission(self):
        self.serve()
        self.portable()
        key = (await self.call("checkpoint.create", "CHECKPOINT_CREATED", name="base"))["checkpoint_id"]
        one = await self.publish(1)
        arm = await self.call("arm", "OBSERVER_ARMED", on="restore", checkpoint_id=key, checks=["graph.capture"])
        await self.call("checkpoint.restore", "NOT_APPLICABLE", checkpoint_id=key, observe_id=arm["observe_id"])
        self.assertEqual(self.control.epoch, 1)
        self.assertTrue(self.gate.open)
        self.assertEqual(self.control.active_digest, one["published"])
        pure = await self.call("checkpoint.restore", "CHECKPOINT_RESTORED", checkpoint_id=key)
        self.assertEqual(pure["verification"]["state"], "UNVERIFIED")
        self.assertEqual(pure["verification"]["probes_opened"], 0)
        self.assertEqual(self.client.calls["generate"], 0)

    def test_restore_observer_protocol_disallows_mixed_credentials(self):
        from vllm_ascend_hotreload.atomic.cli import parse
        from vllm_ascend_hotreload.atomic.protocol import validate, Invalid
        op, one = parse("--protocol 3 verify --arm --on restore --checkpoint-id cp --check graph.capture".split())
        self.assertEqual(op, "arm")
        validate(op, dict(one, request_id="op"))
        with self.assertRaises(Invalid):
            validate(op, dict(one, request_id="op", plan_id="plan"))
        with self.assertRaises(Invalid):
            parse("--protocol 3 verify --baseline --from-checkpoint cp --checkpoint-id other".split())
        op, other = parse("--protocol 3 checkpoint restore --id cp --observe-id token".split())
        self.assertEqual(op, "checkpoint.restore")
        validate(op, dict(other, request_id="op"))
        with self.assertRaises(Invalid):
            validate(op, dict(other, request_id="op", dry_run=True))

    async def test_cost_accounting_is_outside_plan_and_worker_decision(self):
        self.serve()
        self.no_verifier()
        planned = await self.plan(1)
        self.assertNotIn("cost", planned["plan"])
        self.assertEqual(planned["plan_id"], (await self.plan(1))["plan_id"])
        applied = await self.stage(None)
        for reply in (planned, applied):
            cost = reply["cost"]
            self.assertGreaterEqual(cost["management_ns"], cost["freeze_ns"])
            self.assertGreater(cost["freeze_ns"], 0)
            self.assertGreater(cost["runtime_plan_ns"], 0)
        self.assertNotIn("admission_closed_ns", applied["cost"])
        published = await self.call("commit", "COMMITTED", tx_id=self.tx)
        retired = await self.call("rollback.execute", "ROLLED_BACK")
        for reply in (published, retired):
            cost = reply["cost"]
            self.assertGreater(cost["management_ns"], 0)
            self.assertEqual(cost["admission_closed_ns"], reply["admission_closed_ns"])
            self.assertEqual(cost["transaction_phases_ns"], reply["timings_ns"])
            self.assertGreater(reply["timings_ns"]["drain"], 0)
            self.assertIsNone(cost["triton_compile_ns"])
            self.assertEqual(cost["rank_recapture_ns"], {})
            self.assertEqual(cost["requests"], 0)
            self.assertNotIn("cost", reply["transaction"])
        self.assertEqual(self.client.calls["generate"], 0)

    async def test_graph_cost_distinguishes_rank_spans_and_request_totals(self):
        self.serve((1, 2))
        applied = await self.stage()
        before = applied["cost"]["rank_recapture_ns"]
        self.assertEqual(set(before), {"rebuild"})
        report = await self.call("collect", "OBSERVED", tx_id=self.tx, checks=["graph.replay", "output.tokens"],
                                 inputs=self.inputs)
        counts = report["cost"]
        self.assertEqual([counts[k] for k in ("waves_submitted", "requests", "input_tokens",
                                              "generated_tokens", "extra_requests")], [2, 3, 6, 6, 0])
        self.assertGreater(counts["projection_ns"], 0)
        prior = await self.call("last", "LAST_REPORT")
        self.assertEqual(prior["cost"]["requests"], 0)
        self.assertEqual(prior["report"]["evidence_id"], report["evidence_id"])
        result = await self.call("abort", "ABORTED", tx_id=self.tx)
        spans = result["cost"]["rank_recapture_ns"]
        self.assertEqual(spans["rebuild"], before["rebuild"])
        self.assertEqual(set(spans), {"rebuild", "abort"})
        for phase, times in spans.items():
            self.assertEqual(len(times), 2)
            self.assertTrue(all(0 < ns <= result["timings_ns"][phase] for ns in times))
        self.assertEqual(self.client.calls["generate"], 3)
        self.assertEqual(result["cost"]["requests"], 0)
        self.assertEqual(result["verification"]["inference_requests"], 3)

    async def test_checkpoint_does_not_need_volatile_samples_or_old_receipts(self):
        self.serve((1, 2))
        self.portable()
        ref = await self.call("baseline", "BASELINE_RECORDED", inputs=self.inputs)
        zero = await self.call("checkpoint.create", "CHECKPOINT_CREATED", name="stable",
                               reference_id=ref["baseline_id"])
        self.no_verifier()
        retired = set()
        for n in range(1, 6):
            step = await self.publish(n)
            if n < 4:
                retired.add(step["tx_id"])
            if n == 3:
                middle = await self.call("checkpoint.create", "CHECKPOINT_CREATED", name="middle")
        self.source(77)
        local = self.file.read_bytes()
        state = self.svc.atomic
        self.control._atomic.observations = None
        state.cache.clear()
        state.diffs.clear()
        state.plans.clear()
        self.assertFalse(retired.intersection(self.control.receipts))
        records = self.svc.records
        get = records.get

        def current_only(rid):
            if rid in retired:
                raise AssertionError("read expired record")
            return get(rid)

        self.enterContext(patch.object(records, "get", side_effect=current_only))
        await self.call("last", "NO_REPORT")
        reply = await self.call("checkpoint.restore", "CHECKPOINT_RESTORED", checkpoint_id=zero["checkpoint_id"])
        self.assertEqual(reply["rollback"]["parent_id"], step["published"])
        self.assertEqual(reply["verification"]["state"], "UNVERIFIED")
        self.assertEqual(reply["cost"]["freeze_ns"], 0)
        self.assertEqual(set(reply["cost"]["rank_recapture_ns"]), {"rebuild"})
        await self.call("rollback.execute", "ROLLED_BACK")
        await self.call("rollback.execute", "NO_HISTORY")
        self.assertEqual(self.control.active_digest, step["published"])
        again = await self.call("checkpoint.restore", "CHECKPOINT_RESTORED",
                                name="middle", if_current=middle["checkpoint_id"])
        self.assertEqual(again["running_content_id"], middle["content_id"])
        self.assertEqual(again["rollback"]["parent_id"], step["published"])
        self.assertEqual(self.file.read_bytes(), local)
        await self.call("last", "NO_REPORT")
        intact = await self.call("checkpoint.info", "CHECKPOINT_INFO", name="stable")
        self.assertEqual(intact["reference_id"], ref["baseline_id"])
        self.assertIsNone(self.control._atomic.observations)
        self.assertEqual(self.client.calls["generate"], 3)
        self.assertTrue(self.gate.open)

    async def test_checkpoint_write_failure_after_name_change_is_atomic(self):
        self.serve()
        self.portable()
        self.no_verifier()
        old = await self.call("checkpoint.create", "CHECKPOINT_CREATED", name="anchor")
        current = await self.publish(1)
        dbs = self.svc.atomic.library
        key = old["checkpoint_id"]
        with dbs.connect(write=True) as db:
            db.execute("""CREATE TRIGGER stop_drop BEFORE DELETE ON copies
                          BEGIN SELECT RAISE(ABORT, 'write failure'); END""")
        # Failed UPDATE already wrote the new blobs, descriptor and name in
        # the SQL transaction. Failed release removed the name in that transaction.
        for op in ("checkpoint.update", "checkpoint.release"):
            await self.call(op, "CHECKPOINT_CORRUPT", name="anchor", if_current=key)
            intact = await self.call("checkpoint.info", "CHECKPOINT_INFO", name="anchor")
            self.assertEqual(intact["checkpoint_id"], key)
            self.assertEqual(intact["storage"]["unique_source_bytes"], old["storage"]["unique_source_bytes"])
            with dbs.connect() as db:
                self.assertEqual(db.execute("SELECT id FROM copies").fetchall(), [(key,)])
                self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])
            pre = await self.call("rollback.preflight", "PREFLIGHT")
            self.assertEqual(pre["point_id"], current["rollback"]["point_id"])
            self.assertTrue(self.gate.open)
        with dbs.connect(write=True) as db:
            db.execute("DROP TRIGGER stop_drop")
        refreshed = await self.call("checkpoint.update", "CHECKPOINT_UPDATED", name="anchor", if_current=key)
        self.assertEqual(refreshed["origin"]["version"], current["published"])
        self.assertEqual(self.client.calls["generate"], 0)

    async def test_inconsistent_undo_cleanup_does_not_release(self):
        self.serve()
        self.no_verifier()
        await self.publish()
        sent = self.svc.request
        released = []

        async def corrupt(path, state, action, body):
            if action == "v3.release":
                released.append(action)
            reply = await sent(path, state, action, body)
            if action == "v3.rollback.execute":
                reply["integrity"]["cleanup_confirmed"] = False
            return reply

        with patch.object(self.svc, "request", corrupt):
            result = await self.call("rollback.execute", "COMMIT_UNKNOWN", request_id="rollback-contradiction")
        self.assertTrue(result["isolated"])
        self.assertFalse(self.gate.open)
        self.assertEqual(released, [])

    async def test_wrong_resident_in_release_ack_isolates(self):
        self.serve()
        await self.stage()
        sent = self.svc.request

        async def corrupt(path, state, action, body):
            reply = await sent(path, state, action, body)
            if action == "v3.release":
                reply["resident"] = "base"
            return reply

        with patch.object(self.svc, "request", corrupt):
            result = await self.call("commit", "COMMIT_UNKNOWN", tx_id=self.tx, request_id="wrong-resident")
        self.assertTrue(result["isolated"])
        self.assertFalse(self.gate.open)
        self.assertTrue((await self.call("commit", "COMMIT_UNKNOWN", tx_id=self.tx,
                                         request_id="wrong-resident"))["replayed"])

    async def test_no_disk_for_decision_or_unknown_reply(self):
        self.serve()
        await self.stage()
        persisted = self.svc.records.save
        client_save = self.svc.atomic.records.save
        writes = []

        def lose_after_prepare(rid, fingerprint, entry):
            if entry.get("release_pending"):
                writes.append(entry["code"])
                raise OSError(28, "decision disk full")
            return persisted(rid, fingerprint, entry)

        def lose_reply(rid, fingerprint, entry):
            if entry["code"] == "COMMIT_UNKNOWN":
                writes.append(entry["code"])
                raise OSError(28, "receipt disk full")
            return client_save(rid, fingerprint, entry)

        with patch.object(self.svc.records, "save", lose_after_prepare), patch.object(
                self.svc.atomic.records, "save", lose_reply):
            result = await self.call("commit", "COMMIT_UNKNOWN", tx_id=self.tx, request_id="disk-full")
        self.assertEqual(writes, ["COMMITTED", "COMMIT_UNKNOWN"])
        self.assertFalse(result["receipt_durable"])
        self.assertTrue(result["isolated"])
        self.assertEqual(result["tx_id"], self.tx)
        self.assertFalse(self.gate.open)
        replay = await self.call("commit", "IN_PROGRESS", tx_id=self.tx, request_id="disk-full")
        self.assertTrue(replay["replayed"])
        self.assertFalse(self.gate.open)

    async def test_reply_persistence_failure_cannot_undo_durable_commit(self):
        self.serve()
        self.no_verifier()
        await self.stage()
        client_save = self.svc.atomic.records.save

        def no_final_receipt(rid, fingerprint, entry):
            if entry["code"] == "COMMITTED":
                raise OSError(28, "receipt disk full")
            return client_save(rid, fingerprint, entry)

        with patch.object(self.svc.atomic.records, "save", no_final_receipt):
            result = await self.call("commit", "COMMITTED", tx_id=self.tx, request_id="known-decision")
        self.assertFalse(result["receipt_durable"])
        self.assertTrue(self.gate.open)
        self.assertFalse(self.svc.records.get(self.tx)["result"]["release_pending"])
        self.assertEqual(result["published"], self.control.active_digest)
        replay = await self.call("commit", "IN_PROGRESS", tx_id=self.tx, request_id="known-decision")
        self.assertTrue(replay["replayed"])
        self.assertEqual(self.control.epoch, 1)
        await self.call("rollback.execute", "ROLLED_BACK", point_id=result["rollback"]["point_id"])
        self.assertTrue(self.gate.open)

    async def test_lost_commit_release_ack_isolated_without_reverse(self):
        self.serve()
        await self.stage()
        sent = self.svc.request
        decisions = []

        async def lost(path, state, action, body):
            reply = await sent(path, state, action, body)
            if action in ("v3.commit", "v3.rollback.execute", "v3.abort", "v3.release"):
                decisions.append(action)
            if action == "v3.release":
                self.assertTrue(self.svc.records.get(self.tx)["result"]["release_pending"])
                raise asyncio.IncompleteReadError(b"", 2)
            return reply

        with patch.object(self.svc, "request", lost):
            result = await self.call("commit", "COMMIT_UNKNOWN", tx_id=self.tx, request_id="lost-release")
            replay = await self.call("commit", "COMMIT_UNKNOWN", tx_id=self.tx, request_id="lost-release")
        self.assertEqual(decisions, ["v3.commit", "v3.release"])
        self.assertTrue(replay["replayed"])
        self.assertFalse(self.gate.open)
        self.assertTrue(result["isolated"])

    async def test_budget_loss_on_one_rank_preserves_parent_without_new_graphs(self):
        self.serve((1, 2))
        self.no_verifier()
        first = await self.publish()
        key = first["rollback"]["point_id"]
        rank = self.rows[1]
        old = rank.graph_limit
        with patch.object(rank, "graph_limit", 2):
            check = await self.call("rollback.preflight", "RECOVERY_BLOCKED", point_id=key)
            self.assertEqual(check["blockers"], ["GRAPH_BUDGET_RANK_1"])
            await self.call("rollback.execute", "RECOVERY_BLOCKED", point_id=key)
            self.assertTrue(self.gate.open)
            self.assertEqual([r.graphs.rebuilds for r in self.rows], [1, 1])
        with patch.object(rank, "rss_limit_kb", 1):
            check = await self.call("rollback.execute", "RECOVERY_BLOCKED", point_id=key)
            self.assertEqual(check["blockers"], ["RSS_LIMIT_RANK_1"])
            self.assertEqual([r.graphs.rebuilds for r in self.rows], [1, 1])
        self.assertEqual(rank.graph_limit, old)
        self.assertEqual((await self.call("rollback.status", "RECOVERY_STATUS"))["point_id"], key)
        await self.call("rollback.execute", "ROLLED_BACK", point_id=key)
        self.assertEqual([r.graphs.rebuilds for r in self.rows], [2, 2])
        self.assertTrue(self.gate.open)

    async def test_last_graph_reserve_for_abort_cannot_be_published(self):
        self.serve((1, 2))
        self.no_verifier()
        await self.stage()
        with patch.object(self.rows[0], "graph_limit", 2):
            row = await self.call("commit", "INSUFFICIENT_BUDGET", tx_id=self.tx)
            self.assertIn("GRAPH_BUDGET_RANK_0", row["blockers"])
            self.assertFalse(self.gate.open)
            row = await self.call("abort", "ABORTED", tx_id=self.tx)
            self.assertTrue(row["integrity"]["managed_state_restored"])
        self.assertTrue(self.gate.open)
        self.assertEqual([r.graphs.rebuilds for r in self.rows], [2, 2])
        await self.call("rollback.execute", "NO_HISTORY")

    async def test_held_decision_expiry_cannot_be_released_late(self):
        self.serve()
        await self.stage()
        sent = self.svc.request

        async def late(path, state, action, body):
            if action == "v3.release":
                held = self.control._waiting_release
                self.assertFalse(self.gate.open)
                held._lost()
                self.assertTrue(self.control.quarantined)
            return await sent(path, state, action, body)

        with patch.object(self.svc, "request", late):
            result = await self.call("commit", "COMMIT_UNKNOWN", tx_id=self.tx)
        self.assertTrue(result["isolated"])
        self.assertFalse(self.gate.open)

    async def test_intent_must_be_durable_before_any_install(self):
        self.serve()
        self.no_verifier()
        await self.plan(1)
        with patch.object(self.svc.atomic.records, "save", side_effect=OSError(28, "no disk")):
            await self.call("apply", "UNAVAILABLE", plan_id=self.plan_id, request_id="no-intent")
        self.assertTrue(self.gate.open)
        self.assertEqual(self.control.epoch, 0)
        self.assertIsNone(self.control._atomic.slot)
        self.assertIsNone(self.svc.atomic.pending)
        self.assertIsNone(self.svc.atomic.records.get("no-intent"))
        self.assertFalse(self.svc.uncertain)
