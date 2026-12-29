"""Managed, signed Python version chains. Run without an NPU."""

from copy import deepcopy
import os
import zlib
import unittest
from unittest.mock import patch
import weakref

from tests import test_restart_transactions as fixture
from vllm_ascend_hotreload.live import definition_history as history, worker
from vllm_ascend_hotreload.verifier import application


class History(unittest.IsolatedAsyncioTestCase):
    create = fixture.RestartTransactions.create
    deploy = fixture.RestartTransactions.deploy
    assert_clean = fixture.RestartTransactions.assert_clean
    body = fixture.RestartTransactions.body
    scheduler_case = fixture.RestartTransactions.scheduler_case

    def setUp(self):
        fixture.RestartTransactions.setUp(self)
        self.enterContext(
            patch.dict(
                os.environ,
                ASCEND_HOTRELOAD_VERIFICATION="light",
                ASCEND_HOTRELOAD_LIGHT_AUDIT="1",
                ASCEND_HOTRELOAD_TIMINGS="1",
                RSI_LIVE_MAX_RSS_MIB="4096",
            )
        )
        self.enterContext(patch.object(worker, "_memory", lambda: {"rss_kb": 7134}))

    def service(self, *, shapes=()):
        self.svc = self.deploy("chain", shapes=shapes)
        self.rows = [x.participant for x in self.client.workers]
        self.initial = [fn.__func__.__code__ for fn in self.aliases]
        self.versions = []
        self.receipts = []

    def source(self, number):
        # Other services in this process may still legitimately own a shared
        # linecache pin. Use a test-specific source to isolate retirement.
        number += zlib.crc32(self.id().encode()) * 1000
        suffix = ("v = {%d: torch.tensor([1.0, 2.0, 3.0])}\n        return v[%d]" % (number, number)).encode()
        self.file.write_bytes(fixture.BEFORE.replace(b"return torch.tensor([1.0, 2.0, 3.0])", suffix))

    async def submit(self, number):
        self.source(number)
        return await self.svc.handle(
            {
                "worktree": str(self.repo),
                "auto_resolve": True,
                "action": "apply",
                "request_id": "revision-" + str(number),
            }
        )

    async def commit(self, number):
        result = await self.submit(number)
        info = f"{number} {result['code']} {result.get('reason')} {result.get('evidence', {}).get('reason')}"
        self.assertEqual(result["code"], "COMMITTED", info)
        self.assertTrue(application.confirm(result["evidence"], contract=result["plan"]["verification"]), info)
        self.assertEqual(result["evidence"]["verification"]["mode"], "LIGHT")
        self.assertEqual(result["plan"]["source"].get("parent_lineage", []), self.versions[-2:])
        if self.rows[0].active.monitored:
            (collected,) = [e for e in result["evidence"]["tx_profile"]["events"] if e.get("action") == "collect"]
            real_key = number + zlib.crc32(self.id().encode()) * 1000
            for spans in collected["local_spans"]:
                self.assertEqual(set(spans["return_keys"]), {real_key})
        self.versions.append(result["plan"]["spec"]["variant"])
        self.receipts.append(result)
        self.assertEqual(len(self.control.light_points), 1)
        self.assertEqual(len(self.control.light_references.pins), 1)
        self.assertEqual(len(self.control.history), 1)
        self.assertFalse(list(self.svc.workspace.store.glob("*.grant")))
        self.assertEqual(history.target(self.control), result["request_id"])
        for p in self.rows:
            report = history.inspect_chain(p)
            self.assertEqual(report["versions"], self.versions[-2:])
            self.assertEqual(report["depth"], 1)
            self.assertEqual(report["wrappers"], 0)
            self.assertFalse(report["reachable"])
            if p.layers:
                self.assertTrue(p.layers[0][0].anchored)
                self.assertTrue(p.active.covers(p.layers[0][0]))
        return result

    async def back(self, rid):
        return await self.svc.handle({"action": "rollback", "request_id": rid})

    async def reverse(self):
        parent = [p.layers[-1][0] if p.layers else None for p in self.rows]
        result = await self.back("undo-" + self.receipts[-1]["request_id"])
        self.assertEqual(result["code"], "ROLLED_BACK", str(result)[:500])
        old = self.receipts.pop()
        self.versions = self.versions[-2:-1]
        self.assertTrue(application.reverses(result["evidence"], old["evidence"]))
        self.assertTrue(application.confirm(result["evidence"], contract=old["plan"]["verification"]))
        for p, predecessor in zip(self.rows, parent):
            self.assertIs(p.active, predecessor)
            self.assertEqual(history.inspect_chain(p)["versions"], self.versions)
            self.assertEqual(history.inspect_chain(p)["depth"], 0)
        self.assertFalse(self.control.light_points)
        self.assertFalse(self.control.light_references.pins)
        self.assertIsNone(history.target(self.control))
        self.assertEqual((await self.back("second-" + old["request_id"]))["code"], "NO_HISTORY")
        if not self.versions:
            for fn, first in zip(self.aliases, self.initial):
                self.assertIs(fn.__func__.__code__, first)
            self.assert_clean()

    async def test_temporary_grant_is_regenerated_for_saved_plan_and_trial(self):
        self.service()
        self.source(1)
        planned = await self.svc.handle({"worktree": str(self.repo), "auto_resolve": True, "action": "plan"})
        self.assertEqual(planned["code"], "PLANNED")
        self.assertFalse(list(self.svc.workspace.store.glob("*.grant")))
        trial = await self.svc.handle({"action": "trial", "request_id": "try-1", "plan_id": planned["plan_id"]})
        self.assertEqual(trial["code"], "TRIAL_RESTORED", str(trial)[:500])
        self.assertFalse(list(self.svc.workspace.store.glob("*.grant")))
        kept = await self.svc.handle({"action": "apply", "request_id": "keep-1", "trial_id": "try-1"})
        self.assertEqual(kept["code"], "COMMITTED", str(kept)[:500])
        self.assertFalse(list(self.svc.workspace.store.glob("*.grant")))
        replay = await self.svc.handle({"action": "apply", "request_id": "keep-1", "trial_id": "try-1"})
        self.assertTrue(replay["replayed"])
        self.assertEqual(kept["plan"], replay["plan"])
        self.assertEqual((await self.back("reverse-1"))["code"], "ROLLED_BACK")
        self.assert_clean()

    async def test_existing_grants_are_not_owned_by_this_request(self):
        from vllm_ascend_hotreload.managed.definition_plan import Delivery
        from vllm_ascend_hotreload.managed.source_plan import _ForwardGroup

        self.service()
        d = Delivery(self.svc.workspace)
        edit = _ForwardGroup(b"def replace(original, *args, **kwargs):\n    return original(*args, **kwargs)\n")
        site = "model.forward"
        signed = self.svc.workspace.publish(edit, site)
        self.assertEqual(signed, self.svc.workspace.publish(edit, site, on_create=d.created))
        self.assertIsNone(d.path)
        d.close()
        self.assertEqual(len(list(self.svc.workspace.store.glob("*.grant"))), 1)

    async def test_inactive_receipts_preserve_ipc_bytes_and_do_not_own_the_recovery_point(self):
        from vllm_ascend_hotreload.managed.ipc import encode

        self.service(shapes=(1, 2))
        first = await self.commit(1)
        rid = first["request_id"]
        fingerprint, status, before = self.control.receipts[rid]
        original = encode(before)
        await self.commit(2)
        window = self.control.receipts
        self.assertEqual(window.inventory()["packed"], 1)
        self.assertLess(window.inventory()["packed_bytes"], len(original))
        reread = await self.control.handle("receipt", {"request_id": rid})
        self.assertEqual(reread[0], status)
        self.assertEqual(encode(reread[1]), original)
        self.assertEqual(window[rid][0], fingerprint)
        reread[1].clear()
        self.assertEqual(encode(window[rid][2]), original)
        self.assertEqual(history.target(self.control), "revision-2")
        replay = await self.submit(1)
        self.assertTrue(replay["replayed"])
        self.assertEqual(replay["revision"], 1)
        self.assertEqual(self.control.epoch, 2)
        self.assertEqual(history.target(self.control), "revision-2")
        await self.reverse()

    async def test_hundred_versions_reachable_parent_only(self):
        self.service(shapes=(1, 2))
        archive = self.control.light_archive
        previous = None
        for i in range(1, 101):
            await self.commit(i)
            current, parent = archive.pair
            snapshot = archive.read(self.control)
            self.assertEqual(set(snapshot["recipes"]), {self.versions[-1]})
            self.assertIsInstance(current.data, bytes)
            self.assertIsInstance(parent.data, bytes)
            if previous:
                self.assertIs(parent, previous)
            self.assertEqual(snapshot["parent_id"], parent.checksum)
            self.assertEqual([len(row["slots"]) for row in snapshot["facts"]], [1, 1])
            previous = current
        self.assertEqual(len(set(self.versions)), 100)
        window = self.control.receipts.inventory()
        self.assertEqual((window["entries"], window["packed"]), (100, 99))
        self.assertEqual([r.graphs.rebuilds for r in self.rows], [100, 100])
        self.assertEqual([r.released_count for r in self.rows], [98, 98])
        await self.reverse()
        self.assertEqual([r.graphs.rebuilds for r in self.rows], [101, 101])
        self.assertIsNone(archive.pair[1])
        self.assertEqual(set(archive.read(self.control)["recipes"]), {self.versions[-1]})
        active = await self.svc.handle({"action": "verify-active", "detail": True})
        self.assertEqual(active["code"], "PASS", active.get("report", {}).get("reason"))
        self.assertEqual([r.graphs.rebuilds for r in self.rows], [101, 101])
        # A rolled-back V99 is still resolvable even though it has no undo.
        await self.commit(101)
        await self.reverse()

    async def test_try_and_rejection_do_not_consume_parent_or_key(self):
        self.service(shapes=(1, 2))
        await self.commit(1)
        await self.commit(2)
        initial = [r.active for r in self.rows]
        witness = [weakref.ref(p.layers[0][0]) for p in self.rows]
        points = dict(self.control.light_points)
        self.source(3)
        result = await self.svc.handle(
            {"worktree": str(self.repo), "auto_resolve": True, "action": "trial", "request_id": "try-3"}
        )
        self.assertEqual(result["code"], "TRIAL_RESTORED", str(result)[:500])
        self.assertEqual(points, self.control.light_points)
        self.assertEqual(initial, [r.active for r in self.rows])

        def tamper(action, rows):
            if action == "collect":
                rows[1]["observation_tx"] = "different"

        self.client.inject = tamper
        result = await self.submit(4)
        self.assertEqual(result["code"], "REJECTED", str(result)[:500])
        self.assertTrue(application.confirm_recovery(result["evidence"]))
        self.assertEqual(points, self.control.light_points)
        for r, ref in zip(self.rows, witness):
            self.assertIs(r.layers[0][0], ref())
        self.client.inject = lambda *a: None
        await self.reverse()

    async def test_explicit_rollback_failure_restores_child_and_can_be_retried(self):
        self.service(shapes=(1, 2))
        for i in range(1, 4):
            await self.commit(i)
        child = [r.active for r in self.rows]
        points = dict(self.control.light_points)

        def tamper(action, rows):
            if action == "collect":
                rows[0]["observation_tx"] = "stale"

        self.client.inject = tamper
        result = await self.back("bad-rollback")
        self.assertEqual(result["code"], "REJECTED", str(result)[:500])
        self.assertTrue(application.confirm_recovery(result["evidence"]))
        self.assertEqual(points, self.control.light_points)
        self.assertEqual(child, [r.active for r in self.rows])
        self.assertEqual([r.graphs.rebuilds for r in self.rows], [5, 5])
        self.assertTrue(self.gate.open)
        self.client.inject = lambda *a: None
        await self.reverse()

    @patch("vllm_ascend_hotreload.live.entry_window.EntryWindow.claim", return_value=False)
    async def test_fallback_keeps_the_bound_method_and_rechecks_rollback(self, _):
        self.service(shapes=(1, 2))
        for i in range(1, 4):
            await self.commit(i)
        self.source(4)
        result = await self.svc.handle(
            {"worktree": str(self.repo), "auto_resolve": True, "action": "trial", "request_id": "try-4-no-pep"}
        )
        self.assertEqual(result["code"], "TRIAL_RESTORED", str(result)[:600])
        self.assertEqual(result["evidence"]["restoration"]["light"]["cleanup"], "rechecked")
        await self.reverse()
        self.assertTrue(all("forward" not in vars(fn.__self__) for fn in self.aliases))

    async def test_mixed_owners_retain_and_restore_the_same_direct_parent(self):
        service, options, owner, _, path, _ = self.scheduler_case((1, 2))
        base = path.read_bytes()
        saved = []
        chain = []
        for i in range(1, 5):
            path.write_bytes(base.replace(b"requests + 0", b"requests" + b" + 0" * i))
            self.file.write_bytes(fixture.EQUAL.replace(b".clone()", b".clone()" * i))
            reply = await service.handle({**options, "action": "apply", "request_id": f"joint-{i}"})
            self.assertEqual(reply["code"], "COMMITTED", str(reply)[:800])
            evidence = reply["evidence"]
            self.assertEqual(evidence["verification"]["mode"], "LIGHT")
            self.assertTrue(application.confirm(evidence, contract=reply["plan"]["verification"]))
            chain.append(reply["plan"]["spec"]["variant"])
            if i > 1:
                history.check_retirement(evidence, chain[-3:], {"engine", "worker"})
                self.assertEqual(len(evidence["retention"]["owners"]["worker"]), 2)
                self.assertEqual(len(evidence["retention"]["owners"]["engine"]), 1)
            saved.append([fn.__func__.__code__ for fn in (owner, *self.aliases)])
            self.assertEqual(self.control.engine_code.code_stack, chain[-2:])
            self.assertEqual(self.control.code_stack, chain[-2:])
        undo = await service.handle({"action": "rollback", "request_id": "undo-joint"})
        self.assertEqual(undo["code"], "ROLLED_BACK", str(undo)[:800])
        self.assertTrue(application.reverses(undo["evidence"], evidence))
        for fn, actual in zip((owner, *self.aliases), saved[-2]):
            self.assertIs(fn.__func__.__code__, actual)
        self.assertEqual(self.control.engine_code.code_stack, chain[-2:-1])
        self.assertEqual(self.control.code_stack, chain[-2:-1])
        blocked = await service.handle({"action": "rollback", "request_id": "already-consumed"})
        self.assertEqual(blocked["code"], "NO_HISTORY")

    async def test_corrupt_parent_is_isolated_before_another_install(self):
        from dataclasses import replace

        self.service()
        await self.commit(1)
        await self.commit(2)
        initial = [(r.active, r.layers[0][0]) for r in self.rows]
        pins = self.control.light_references.pins
        key, point = next(iter(pins.items()))
        pins[key] = replace(point, tokens=(((42,),),))
        calls = self.client.calls["install"]
        result = await self.submit(3)
        self.assertEqual(result["code"], "RECOVERY_REQUIRED", str(result)[:400])
        self.assertEqual(calls, self.client.calls["install"])
        self.assertFalse(self.gate.open)
        self.assertEqual(initial, [(r.active, r.layers[0][0]) for r in self.rows])

    async def test_invalid_metadata_blocks_a_destructive_rollback(self):
        self.service()
        for i in range(1, 4):
            await self.commit(i)
        current = [r.active for r in self.rows]
        self.control.snapshot_parent = None
        result = await self.back("incomplete")
        self.assertEqual(result["code"], "RECOVERY_REQUIRED", str(result)[:400])
        self.assertFalse(self.gate.open)
        self.assertEqual(current, [r.active for r in self.rows])

    async def test_lost_anchor_cannot_be_hidden_by_a_successful_trial(self):
        self.service()
        await self.commit(1)
        await self.commit(2)
        self.control.snapshot_parent = None
        self.source(3)
        result = await self.svc.handle(
            {"worktree": str(self.repo), "auto_resolve": True, "action": "trial", "request_id": "broken"}
        )
        self.assertEqual(result["code"], "RECOVERY_REQUIRED", str(result)[:400])
        self.assertFalse(self.gate.open)
        self.assertEqual([r.epoch for r in self.rows], [2, 2])

    async def test_missing_commit_ack_keeps_original_history_and_isolates(self):
        self.service()
        await self.commit(1)
        await self.commit(2)
        old = [r.layers[0][0] for r in self.rows]

        def tamper(action, rows):
            if action == "commit":
                rows.pop()

        self.client.inject = tamper
        result = await self.submit(3)
        self.assertEqual(result["code"], "RECOVERY_REQUIRED")
        self.assertFalse(self.gate.open)
        self.assertEqual([r.layers[0][0] for r in self.rows], old)
        self.assertEqual(self.client.calls["retire"], 1)

    async def test_missing_finalization_ack_does_not_open(self):
        self.service()
        await self.commit(1)

        def tamper(action, rows):
            if action == "retire":
                rows[1]["tx"] = "forged"

        self.client.inject = tamper
        result = await self.submit(2)
        self.assertEqual(result["code"], "RECOVERY_REQUIRED")
        self.assertFalse(self.gate.open)

    async def test_stale_proof_and_rollback_to_ancestor(self):
        self.service()
        for i in range(1, 4):
            r = await self.commit(i)
        from vllm_ascend_hotreload.managed.restart_reference import verified

        for key in ("pid", "lineage", "tx", "rank", "retired", "depth"):
            tampered = deepcopy(r["evidence"])
            tampered["retention"]["owners"]["worker"][0][key] = None
            self.assertFalse(verified(tampered, r["plan"], "apply"))
        rejected = await self.svc.handle({"action": "rollback", "request_id": "stale", "to": 1})
        self.assertEqual(rejected["code"], "UNSUPPORTED_REVISION")
        self.assertTrue(self.gate.open)
        await self.reverse()

    def test_cannot_disable_limits(self):
        for value in ("0", "-1", "104", "all", ""):
            with patch.dict(os.environ, ASCEND_HOTRELOAD_HISTORY=value), self.assertRaises(ValueError):
                history.configured()
