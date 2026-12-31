"""Protocol 2 end-to-end tests with two real Python owners and CPU graph doubles."""
import asyncio
from copy import deepcopy
from unittest.mock import patch
import unittest
from uuid import uuid4

from . import test_active_transactions as fixture
from vllm_ascend_hotreload.tools import client
from vllm_ascend_hotreload.tools.protocol import SCHEMA


def request_set(*sizes):
    return {"schema": "hr.input/1", "sampling": {"temperature": 0, "seed": 7, "ignore_eos": True},
            "waves": [{"prompts": [[101, 195+i] for i in range(n)], "count": 2} for n in sizes]}


class Tools(unittest.IsolatedAsyncioTestCase):
    create = fixture.Transactions.create
    deploy = fixture.Transactions.deploy
    setUp = fixture.Transactions.setUp
    source = fixture.Transactions.source
    body = fixture.Transactions.body
    scheduler_case = fixture.Transactions.scheduler_case
    assert_clean = fixture.Transactions.assert_clean

    def serve(self, shapes=()):
        fixture.Transactions.service(self, shapes=shapes)
        self.inputs = request_set(*(shapes or (1,)))

        async def send(name, action, **kw):
            import json
            msg = json.loads(json.dumps(dict(action=action, **kw)))
            return json.loads(json.dumps(await self.svc.handle(msg)))

        self.enterContext(patch.object(client, "request", send))
        self.api = client.Client("dev", owner="a"*32)
        self.addAsyncCleanup(self.close_slot)

    async def close_slot(self):
        slot = getattr(self.control, "_candidate", None)
        if slot and slot.state == "CANDIDATE":
            await self.api.call("abort", tx_id=slot.tx_id)

    async def call(self, op, code, **data):
        result = await self.api.call(op, **data)
        self.assertEqual(result["code"], code, (op, str(result)[:1300], self.control.quarantined))
        self.assertEqual(result["schema"], SCHEMA)
        return result

    async def prepare(self, index):
        self.source(index)
        diff = await self.call("diff", "DIFF_READY")
        row = await self.call("resolve", "PLANNED", diff_id=diff["diff_id"])
        self.plan_id = row["plan_id"]
        base = await self.call("baseline", "BASELINE_RECORDED", plan_id=self.plan_id, inputs=self.inputs)
        self.baseline_id = base["baseline_id"]
        return row

    async def stage(self, index=1, lease_ms=5000):
        await self.prepare(index)
        previous = self.client.calls["generate"]
        reply = await self.call("apply", "CANDIDATE_INSTALLED", plan_id=self.plan_id, lease_ms=lease_ms)
        self.assertFalse(self.gate.open)
        self.assertEqual(previous, self.client.calls["generate"])
        self.tx = reply["tx_id"]
        return reply

    async def verify(self, graph=False):
        checks = ["binding", "graph" if graph else "execution", "ranks", "output"]
        observed = await self.call("collect", "OBSERVED", tx_id=self.tx, checks=checks,
                                   baseline_id=self.baseline_id, inputs=self.inputs)
        self.assertTrue(observed["complete"], observed["missing"])
        self.assertTrue(all(o["result"] in ("HIT", "MATCH", "OBSERVED") for o in observed["observations"]))
        return observed

    async def publish(self, index=1, graph=False):
        await self.stage(index)
        await self.verify(graph)
        if self.control._candidate.recheck:
            await self.call("collect", "OBSERVED", tx_id=self.tx, checks=["output"],
                            inputs=self.inputs, baseline_id=self.baseline_id)
        count = self.client.calls["generate"]
        row = await self.call("commit", "COMMITTED", tx_id=self.tx)
        self.assertEqual(self.client.calls["generate"], count)
        self.assertTrue(self.gate.open)
        return row

    async def test_observe_off_and_abandon(self):
        self.serve()
        await self.call("last", "NO_REPORT")
        before = self.client.calls.copy()
        row = await self.call("collect", "OBSERVED", checks=["binding", "ranks", "resources"])
        self.assertEqual(row["cost"]["requests"], 0)
        self.assertEqual(before["pause"], self.client.calls["pause"])
        self.assertFalse(row["complete"])
        await self.stage()
        await self.call("commit", "EVIDENCE_REQUIRED", tx_id=self.tx)
        r = await self.verify()
        current = self.client.calls.copy()
        with patch.object(self.client, "collective_rpc", side_effect=AssertionError("no Worker RPC")):
            self.assertEqual((await self.call("last", "LAST_REPORT"))["report"]["evidence_id"], r["evidence_id"])
            saved = await self.call("recorded", "RECORDED", checks=["output"], evidence_id=r["evidence_id"])
            self.assertTrue(saved["still_applicable"])
        self.assertEqual(self.client.calls, current)
        row = await self.call("abort", "ABORTED", tx_id=self.tx)
        self.assertTrue(row["integrity"]["restored"])
        self.assertTrue(self.gate.open)
        self.assertEqual(self.control.epoch, 0)

    async def test_parent_is_preserved(self):
        self.serve()
        await self.publish()
        await self.publish(2)
        pre = await self.call("rollback.info", "RECOVERY_INFO")
        await self.stage(3)
        await self.call("abort", "ABORTED", tx_id=self.tx)
        post = await self.call("rollback.preflight", "PREFLIGHT")
        self.assertEqual(post["parent_id"], pre["parent_id"])
        self.assertEqual(post["depth"], 1)
        await self.call("rollback.execute", "STALE_PARENT", parent_id="wrong")
        await self.call("rollback.execute", "ROLLED_BACK", parent_id=pre["parent_id"])
        self.assertEqual(self.control.active_digest, pre["parent_id"])
        await self.call("rollback.execute", "NO_HISTORY")

    async def test_graph(self):
        self.serve((1, 2))
        await self.publish(graph=True)
        self.assertEqual([w.graphs.rebuilds for w in self.rows], [1, 1])
        await self.call("rollback.execute", "ROLLED_BACK")
        self.assertTrue(self.gate.open)
        self.assertEqual([w.graphs.rebuilds for w in self.rows], [2, 2])

    async def test_expiry_and_owner(self):
        self.serve()
        await self.stage(lease_ms=300)
        other = client.Client("dev", owner="b"*32)
        self.assertEqual((await other.call("abort", tx_id=self.tx))["code"], "NOT_OWNER")
        slot = self.control._candidate
        await asyncio.wait_for(asyncio.shield(slot.task), 3)
        result = await self.call("status", "STATUS", tx_id=self.tx)
        self.assertEqual(result["state"], "LEASE_EXPIRED")
        self.assertTrue(result["restored"])
        self.assertTrue(self.gate.open)

    async def test_idempotent_and_missing_target(self):
        self.serve()
        await self.stage()
        rid = uuid4().hex
        args = dict(tx_id=self.tx, inputs=self.inputs, checks=["execution"],
                    objects=["missing.site"], request_id=rid)
        before = self.client.calls["generate"]
        r = await self.call("collect", "OBSERVED", **args)
        self.assertFalse(r["complete"])
        self.assertTrue((await self.call("collect", "OBSERVED", **args))["replayed"])
        await self.call("collect", "REQUEST_CONFLICT", **dict(args, objects=["another"]))
        self.assertEqual(self.client.calls["generate"], before+1)
        await self.call("commit", "EVIDENCE_REQUIRED", tx_id=self.tx)
        self.assertFalse(self.gate.open)
        await self.call("abort", "ABORTED", tx_id=self.tx)

    async def test_real_miss_never_adds_a_request_or_changes_version(self):
        self.serve()
        await self.stage()
        count = self.client.calls["generate"]
        with patch.object(self.client.workers[0], "step", return_value=None):
            observed = await self.call("collect", "OBSERVED", tx_id=self.tx, checks=["execution", "output"],
                                       inputs=self.inputs, baseline_id=self.baseline_id)
        self.assertEqual(self.client.calls["generate"], count + 1)
        self.assertEqual({(x["rank"], x["result"]) for x in observed["observations"]
                          if x["check"] == "execution"}, {(0, "NOT_HIT"), (1, "HIT")})
        await self.call("commit", "EVIDENCE_REQUIRED", tx_id=self.tx)
        self.assertFalse(self.gate.open)
        await self.verify()
        await self.call("abort", "ABORTED", tx_id=self.tx)

    async def test_contradiction_cannot_be_overwritten(self):
        self.serve()
        await self.stage()
        original = self.client.generate

        async def changed(*args, **kwargs):
            async for r in original(*args, **kwargs):
                r.outputs[0].token_ids[0] += 1
                yield r

        with patch.object(self.client, "generate", changed):
            obs = await self.call("collect", "OBSERVED", tx_id=self.tx, checks=["output"],
                                  baseline_id=self.baseline_id, inputs=self.inputs)
        self.assertEqual(obs["observations"][0]["result"], "OUTPUT_MISMATCH")
        self.assertFalse(self.gate.open)
        await self.verify()
        await self.call("commit", "CONSTRAINT_CONFLICT", tx_id=self.tx)
        self.assertFalse(self.gate.open)
        await self.call("abort", "ABORTED", tx_id=self.tx)

    async def test_unconfirmed_cleanup_isolated(self):
        self.serve()
        await self.stage()

        def lost(action, replies):
            if action == "tool-close":
                replies.pop()

        self.client.inject = lost
        await self.call("collect", "QUARANTINED", tx_id=self.tx, checks=["execution"], inputs=self.inputs)
        self.assertTrue(self.control.quarantined)
        self.assertFalse(self.gate.open)

    async def test_no_hidden_parent_request_and_no_stale_plan(self):
        self.serve()
        self.source(1)
        diff = await self.call("diff", "DIFF_READY")
        res = await self.call("resolve", "PLANNED", diff_id=diff["diff_id"])
        await self.call("apply", "NO_BASELINE", plan_id=res["plan_id"])
        self.assertEqual(self.client.calls["generate"], 0)
        self.assertTrue(self.gate.open)
        self.source(2)
        await self.call("apply", "STALE_WORKSPACE", plan_id=res["plan_id"])

    async def test_live_stable_and_last_use_in_memory_code(self):
        self.serve()
        await self.publish()
        self.source(9)
        used = self.client.calls["generate"]
        active = await self.call("collect", "OBSERVED", checks=["binding", "execution", "output", "ranks"],
                                 inputs=self.inputs, baseline_id=self.baseline_id)
        self.assertTrue(active["complete"])
        self.assertEqual(used+1, self.client.calls["generate"])
        self.assertTrue((await self.call("last", "LAST_REPORT"))["tested_matches"])
        self.assertEqual((await self.call("rollback.status", "RECOVERY_STATUS"))["depth"], 1)
        recovered = await self.call("rollback.execute", "ROLLED_BACK", parent_id="base")
        self.assertEqual(len(recovered["integrity"]["participants"]), 2)
        self.assertTrue(recovered["integrity"]["restored"])

    async def test_disjoint_observations_one_real_replay_per_graph(self):
        self.serve((1, 2))
        await self.stage()
        for index in (1, 0):
            inputs = dict(self.inputs, waves=[self.inputs["waves"][index]])
            observed = await self.call("collect", "OBSERVED", checks=["graph", "output"],
                                       inputs=inputs, descriptors=[str(index+1)], tx_id=self.tx,
                                       baseline_id=self.baseline_id)
            self.assertTrue(observed["complete"])
            if index == 1:
                refused = await self.call("commit", "EVIDENCE_REQUIRED", tx_id=self.tx)
                self.assertEqual([m["waves"] for m in refused["missing"] if m["check"] == "output"], [[0]])
                self.assertEqual([m["target"] for m in refused["missing"] if m["check"] == "graph"], ["1", "1"])
        await self.call("commit", "COMMITTED", tx_id=self.tx)
        self.assertFalse(self.control.light_archive.issue)
        await self.call("rollback.execute", "ROLLED_BACK")

    async def test_disconnect_after_commit_never_inverts_decision(self):
        self.serve()
        await self.stage()
        await self.verify()
        if self.control._candidate.recheck:
            await self.call("collect", "OBSERVED", tx_id=self.tx, checks=["output"],
                            inputs=self.inputs, baseline_id=self.baseline_id)
        send = self.svc.request

        async def lost(path, state, action, body):
            reply = await send(path, state, action, body)
            if action == "v2.commit":
                raise asyncio.IncompleteReadError(b"", 1)
            return reply

        with patch.object(self.svc, "request", lost):
            result = await self.call("commit", "COMMIT_UNKNOWN", tx_id=self.tx, request_id="unknown-commit")
        self.assertTrue(result["isolated"])
        self.assertEqual(self.control.epoch, 1)
        self.assertFalse(self.gate.open)
        self.assertEqual(self.client.calls["abort"], 0)
        replay = await self.call("commit", "COMMIT_UNKNOWN", tx_id=self.tx, request_id="unknown-commit")
        self.assertTrue(replay["replayed"])
        await self.call("rollback.execute", "RECOVERY_REQUIRED")
        self.assertEqual(self.control.epoch, 1)

    async def test_lost_client_reply_separates_unknown_delivery_from_server_safety(self):
        self.serve()
        await self.stage()
        await self.verify()
        if self.control._candidate.recheck:
            await self.call("collect", "OBSERVED", tx_id=self.tx, checks=["output"],
                            inputs=self.inputs, baseline_id=self.baseline_id)
        send = client.request
        decisions = []

        async def lose_reply(name, action, **kw):
            reply = await send(name, action, **kw)
            if action == "v2.commit":
                decisions.append(reply["code"])
                raise asyncio.IncompleteReadError(b"", 1)
            if action == "v2.rollback.execute":
                decisions.append(reply["code"])
                return dict(reply, request_id="other-decision")
            return reply

        for op, saved, inputs in (("commit", "COMMITTED", {"tx_id": self.tx}),
                                  ("rollback.execute", "ROLLED_BACK", {})):
            rid = "lost-client-" + op
            with patch.object(client, "request", lose_reply):
                row = await self.call(op, "COMMIT_UNKNOWN", request_id=rid, **inputs)
            self.assertEqual(row["receipt_id"], rid)
            self.assertIsNone(row["isolated"])
            self.assertIsNone(row["gate_open"])
            result = await self.call("status", "RECEIPT", receipt_id=rid)
            self.assertEqual(result["receipt"]["code"], saved)
            self.assertTrue(self.gate.open)
        self.assertEqual(decisions, ["COMMITTED", "ROLLED_BACK"])
        self.assertEqual(self.control.epoch, 2)

    async def test_controller_unavailable_before_sending_decision(self):
        self.serve()
        with patch.object(client, "request", side_effect=ConnectionResetError()) as send:
            row = await self.call("rollback.execute", "UNAVAILABLE", request_id="before-send")
        self.assertEqual(send.await_count, 1)
        self.assertEqual(send.call_args.args[1], "v2.status")
        self.assertNotIn("receipt_id", row)

    async def test_unobserved_worker_counts_cannot_be_overwritten_by_the_journal(self):
        self.serve((1, 2))
        await self.stage()
        await self.verify(graph=True)
        if self.control._candidate.recheck:
            await self.call("collect", "OBSERVED", tx_id=self.tx, checks=["output"],
                            inputs=self.inputs, baseline_id=self.baseline_id)

        def different(action, rows):
            if action == "status" and "active_slots" in rows[1]:
                graph = rows[1]["graph"]
                graph["replays"]["1"] += 1
                graph["terminal_replays"]["1"] += 1

        self.client.inject = different
        reply = await self.call("commit", "COMMIT_UNKNOWN", tx_id=self.tx)
        self.assertTrue(reply["isolated"])
        self.assertFalse(self.gate.open)
        self.assertEqual(self.control.epoch, 0)

    async def test_controller_checks_dispatch_and_program_against_each_record(self):
        from vllm_ascend_hotreload.verifier import application

        self.serve((1, 2))
        committed = await self.publish(graph=True)
        original = self.svc.records.get(committed["tx_id"])["result"]["evidence"]
        self.assertTrue(application.confirm(original))
        for missing in (True, False):
            forged = deepcopy(original)
            graph = forged["workers"][1]["graph"]
            for label in ("replays", "terminal_replays"):
                if missing:
                    graph[label].pop("1")
                else:
                    graph[label]["1"] += 1
            self.assertFalse(application.confirm(forged))

    def test_equal_totals_do_not_certify_descriptors(self):
        from vllm_ascend_hotreload.verifier.application import matching_replays

        actual = {"1": 1, "2": 2}
        graph = dict(kind="full", shapes=[1, 2], replays=actual, terminal_replays=actual)
        self.assertTrue(matching_replays(graph, actual, actual))
        for counts in ({}, {"1": 3}, {"1": 2, "2": 1}, {"1": True, "2": 2}, dict(actual, extra=0)):
            self.assertFalse(matching_replays(graph, counts, actual))
            self.assertFalse(matching_replays(graph, actual, counts))
            self.assertFalse(matching_replays(dict(graph, terminal_replays=counts), actual, actual))

    async def test_no_traffic_between_worker_and_controller_decision(self):
        self.serve()
        sent = self.svc.request
        seen = []

        async def gate(path, state, action, body):
            if action == "v2.release":
                self.assertFalse(self.gate.open)
                self.assertEqual(body, self.control._waiting_release.guard())
                saved = self.svc.records.get(body["tx_id"])["result"]
                self.assertTrue(saved["evidence"]["release_pending"])
                seen.append(saved["code"])
            return await sent(path, state, action, body)

        with patch.object(self.svc, "request", gate):
            committed = await self.publish()
            self.assertFalse(committed["release_pending"])
            self.assertTrue((await self.call("last", "LAST_REPORT"))["report"]["gate_open"])
            await self.call("rollback.execute", "ROLLED_BACK")
        self.assertEqual(seen, ["COMMITTED", "ROLLED_BACK"])
        self.assertTrue(self.gate.open)

    async def test_rollback_failure_keeps_current_and_retains_parent(self):
        self.serve((1, 2))
        await self.publish(graph=True)
        await self.publish(2, graph=True)
        info = await self.call("rollback.info", "RECOVERY_INFO")

        def stale(action, rows):
            if action == "collect":
                rows[1]["observation_tx"] = "stale"

        self.client.inject = stale
        row = await self.call("rollback.execute", "RESTORED_AFTER_ERROR")
        self.assertTrue(row["integrity"]["restored"] and row["gate_open"] and self.gate.open)
        self.assertEqual(row["published"], info["published"])
        self.assertEqual(row["revision"], 2)
        self.client.inject = lambda *args: None
        self.assertEqual((await self.call("rollback.preflight", "PREFLIGHT"))["parent_id"], info["parent_id"])
        await self.call("rollback.execute", "ROLLED_BACK", parent_id=info["parent_id"])

    async def test_lost_reverse_ack_keeps_gate_closed(self):
        self.serve()
        await self.publish()
        sent = self.svc.request

        async def lost(path, state, action, body):
            reply = await sent(path, state, action, body)
            if action == "v2.reverse":
                self.assertFalse(self.gate.open)
                raise asyncio.IncompleteReadError(b"", 1)
            return reply

        with patch.object(self.svc, "request", lost):
            row = await self.call("rollback.execute", "COMMIT_UNKNOWN")
        self.assertTrue(row["isolated"])
        self.assertFalse(self.gate.open)
        self.assertEqual(self.control.epoch, 2)

    @staticmethod
    def _stale_reverse(action, rows):
        if action == "collect":
            rows[1]["observation_tx"] = "stale"

    async def test_failed_reverse_waits_for_controller_and_keeps_parent(self):
        self.serve((1, 2))
        await self.publish(graph=True)
        await self.publish(2, graph=True)
        before = await self.call("rollback.info", "RECOVERY_INFO")
        sent, seen = self.svc.request, []

        async def inspect(path, state, action, body):
            if action == "v2.release":
                self.assertFalse(self.gate.open)
                item = self.svc.records.get(body["tx_id"])["result"]
                self.assertEqual(item["code"], "RESTORED_AFTER_ERROR")
                self.assertTrue(item["evidence"]["release_pending"])
                seen.append("persisted")
            reply = await sent(path, state, action, body)
            if action == "v2.reverse":
                self.assertFalse(self.gate.open)
                seen.append("recovered")
            return reply

        self.client.inject = self._stale_reverse
        with patch.object(self.svc, "request", inspect):
            first = await self.call("rollback.execute", "RESTORED_AFTER_ERROR", request_id="rev-recovered", detail=True)
            again = await self.call("rollback.execute", "RESTORED_AFTER_ERROR", request_id="rev-recovered", detail=True)
        self.assertEqual(seen, ["recovered", "persisted"])
        self.assertTrue(again["replayed"] and self.gate.open)
        durable = self.svc.records.get(first["tx_id"])["result"]["evidence"]
        self.assertFalse(durable["release_pending"])
        self.assertEqual(first["integrity"]["admission_closed_ns"], durable["admission_closed_ns"])
        self.assertEqual(first["published"], before["published"])
        self.client.inject = lambda *args: None
        await self.call("rollback.execute", "ROLLED_BACK", parent_id=before["parent_id"])

    async def test_missing_reverse_recovery_proof_does_not_reopen(self):
        self.serve()
        await self.publish()
        self.client.inject = self._stale_reverse
        sent = self.svc.request

        async def truncated(path, state, action, body):
            reply = await sent(path, state, action, body)
            if action == "v2.reverse":
                self.assertFalse(self.gate.open)
                reply = deepcopy(reply)
                reply.pop("restored")
            return reply

        with patch.object(self.svc, "request", truncated):
            row = await self.call("rollback.execute", "RECOVERY_REQUIRED")
        self.assertTrue(row["isolated"])
        self.assertFalse(self.gate.open)
        self.assertEqual(self.control.epoch, 1)

    async def test_lost_failed_reverse_ack_never_repeats_or_releases(self):
        self.serve()
        await self.publish()
        self.client.inject = self._stale_reverse
        sent, recovered = self.svc.request, []

        async def disconnect(path, state, action, body):
            if action == "v2.isolate":
                raise ConnectionResetError()
            reply = await sent(path, state, action, body)
            if action == "v2.reverse":
                self.assertFalse(self.gate.open)
                recovered.append(reply["light"]["recovered_id"])
                raise asyncio.IncompleteReadError(b"", 1)
            return reply

        with patch.object(self.svc, "request", disconnect):
            row = await self.call("rollback.execute", "COMMIT_UNKNOWN", request_id="unclear-restore")
            again = await self.call("rollback.execute", "COMMIT_UNKNOWN", request_id="unclear-restore")
            self.assertTrue(again["replayed"])
            self.assertIsNone(row["isolated"])
            self.assertEqual(len(recovered), 1)
            await self.call("rollback.execute", "RECOVERY_REQUIRED")
            status = await self.call("status", "STATUS")
            self.assertEqual((status["decision"], status["state"]), ("restore", "DECIDED"))
        self.assertFalse(self.gate.open)
        self.control._waiting_release.timer.cancel()

    async def test_declined_commit_recovery_waits_for_controller(self):
        from vllm_ascend_hotreload.live import transaction as tx
        self.serve()
        await self.stage()
        await self.verify()
        if self.control._candidate.recheck:
            await self.call("collect", "OBSERVED", tx_id=self.tx, checks=["output"],
                            inputs=self.inputs, baseline_id=self.baseline_id)
        sent, seen = self.svc.request, []

        async def inspect(path, state, action, body):
            if action == "v2.release":
                self.assertFalse(self.gate.open)
                seen.append(self.svc.records.get(body["tx_id"])["result"]["code"])
            reply = await sent(path, state, action, body)
            if action == "v2.commit":
                self.assertFalse(self.gate.open)
            return reply

        with patch.object(self.svc, "request", inspect), patch(
                "vllm_ascend_hotreload.live.candidate.StagedRun.finish",
                side_effect=tx.Refused("verification time budget exceeded")):
            row = await self.call("commit", "RESTORED_AFTER_ERROR", tx_id=self.tx)
        self.assertEqual(seen, ["RESTORED_AFTER_ERROR"])
        self.assertEqual(row["action"], "commit")
        self.assertTrue(row["gate_open"] and self.gate.open)
        self.assertEqual(self.control.epoch, 0)

    async def test_unreachable_controller_never_releases_a_decided_revision(self):
        from vllm_ascend_hotreload.live.release_barrier import _expired

        self.serve()
        await self.publish()
        sent = self.svc.request

        async def unreachable(path, state, action, body):
            if action in ("v2.release", "v2.isolate"):
                raise ConnectionResetError()
            return await sent(path, state, action, body)

        with patch.object(self.svc, "request", unreachable):
            row = await self.call("rollback.execute", "COMMIT_UNKNOWN")
        self.assertIsNone(row["isolated"])
        self.assertFalse(self.gate.open)
        status = await self.call("status", "STATUS")
        self.assertEqual((status["state"], status["decision"]), ("DECIDED", "rollback"))
        pending = self.control._waiting_release
        pending.timer.cancel()
        _expired(self.control, pending)
        self.assertTrue(self.control.quarantined)
        self.assertFalse(self.gate.open)
        await self.call("rollback.execute", "RECOVERY_REQUIRED")

    async def test_incomplete_recovery_never_opens_gate(self):
        self.serve()
        await self.stage()
        with patch("vllm_ascend_hotreload.verifier.application.confirm_recovery", return_value=False):
            await self.call("abort", "QUARANTINED", tx_id=self.tx)
        self.assertTrue(self.control.quarantined)
        self.assertFalse(self.gate.open)

    async def test_cached_write_survives_the_revision_advance(self):
        self.serve()
        await self.stage()
        await self.verify()
        if self.control._candidate.recheck:
            await self.call("collect", "OBSERVED", tx_id=self.tx, checks=["output"],
                            inputs=self.inputs, baseline_id=self.baseline_id)
        args = dict(request_id="publish-once", tx_id=self.tx)
        first = await self.call("commit", "COMMITTED", **args)
        receipt = await self.call("commit", "COMMITTED", **args)
        self.assertTrue(receipt["replayed"])
        self.assertEqual(first["proof_id"], receipt["proof_id"])
        self.assertEqual(self.control.epoch, 1)
        self.assertEqual((await self.call("last", "LAST_REPORT"))["report"]["decision"], "COMMITTED")
        await self.call("rollback.execute", "ROLLED_BACK", request_id="rollback-once")
        replay = await self.call("rollback.execute", "ROLLED_BACK", request_id="rollback-once")
        self.assertTrue(replay["replayed"])
        self.assertEqual(self.control.epoch, 2)

    async def test_interrupted_batch_tracks_partial_work_and_recovers(self):
        self.serve((1, 2))
        await self.stage()
        original = self.client.generate
        calls = 0

        async def fail(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise ValueError("failed wave")
            async for item in original(*args, **kwargs):
                yield item

        with patch.object(self.client, "generate", fail):
            reply = await self.call("collect", "RESTORED_AFTER_ERROR", tx_id=self.tx, checks=["output"],
                                    inputs=self.inputs, baseline_id=self.baseline_id)
        self.assertEqual(reply["interrupted"]["waves_completed"], 1)
        self.assertEqual(reply["interrupted"]["incomplete_waves"], [1])
        self.assertTrue(reply["integrity"]["restored"])
        self.assertTrue(self.gate.open)


class Grammar(unittest.TestCase):
    def test_separate_v2_and_legacy_contracts(self):
        from vllm_ascend_hotreload.tools import cli
        from vllm_ascend_hotreload.tools.protocol import Invalid, validate
        for argv in (["verify"], ["verify", "--last"], ["rollback"], ["try"], ["reload"]):
            self.assertFalse(cli.selected(argv))
        for args, op in ((["verify", "--binding", "--ranks"], "collect"),
                         (["verify", "--last", "--protocol", "2"], "last"),
                         (["rollback", "--status"], "rollback.status"),
                         (["rollback", "--info"], "rollback.info"),
                         (["rollback", "--dry-run"], "rollback.preflight"),
                         (["rollback", "--parent-id", "base"], "rollback.execute")):
            self.assertTrue(cli.selected(args))
            self.assertEqual(cli.parse(args)[0], op)
        with self.assertRaises(Invalid):
            validate("collect", dict(checks=["kernel"]), envelope=False)
        with self.assertRaises(Invalid):
            validate("commit", dict(tx_id="t", passed=True), envelope=False)
