"""Real controller, transaction and restore paths with CPU-only TP2 workers."""
import unittest
from unittest.mock import patch
from . import test_light_history as fixture


class Transactions(unittest.IsolatedAsyncioTestCase):
    create = fixture.History.create
    deploy = fixture.History.deploy
    scheduler_case = fixture.History.scheduler_case
    assert_clean = fixture.History.assert_clean
    body = fixture.History.body
    def service(self, *, shapes=()):
        fixture.History.service(self, shapes=shapes)
        if not shapes:
            # Older Python uses the bytecode observer even for an eager model.
            # The shared capture fixture otherwise reports every call as a capture.
            import torch
            self.enterContext(patch.object(torch.npu, "is_current_stream_capturing", return_value=False))

    setUp = fixture.History.setUp
    source = fixture.History.source
    submit = fixture.History.submit
    commit = fixture.History.commit
    back = fixture.History.back
    reverse = fixture.History.reverse

    async def last(self, action):
        with patch.object(self.client, "collective_rpc", side_effect=AssertionError("Worker call")):
            x = await self.svc.handle(dict(action="verify-last", detail=True))
        self.assertEqual(x["code"], "LAST_REPORT", x.get("reason"))
        self.assertEqual(x["report"]["action"], action)
        self.assertTrue(x["active_matches"])
        return x

    async def verify(self, expected="PASS"):
        book = self.control.light_archive
        pair = book.pair
        generation = [r.graphs.rebuilds for r in self.rows]
        points = dict(self.control.light_points)
        with patch("vllm_ascend_hotreload.managed.definition_plan.Delivery", side_effect=AssertionError("edit")):
            result = await self.svc.handle(dict(action="verify-active", detail=True))
        self.assertEqual(result["code"], expected, (book.issue, str(result)[:1500], self.control.quarantined))
        self.assertTrue(result["report"]["clean"])
        self.assertTrue(self.gate.open)
        self.assertTrue(all(not r._code_status()["probe_active"] for r in self.rows))
        self.assertEqual(points, self.control.light_points)
        self.assertEqual(generation, [r.graphs.rebuilds for r in self.rows])
        if pair[0]:
            self.assertEqual(pair, book.pair)
        self.assertTrue((await self.last("verify"))["tested_matches"])
        return result["report"]

    async def test_v0_and_first_rollback(self):
        self.service()
        self.assertEqual((await self.svc.handle(dict(action="verify-last")))["code"], "NO_REPORT")
        await self.verify("BASELINE_ESTABLISHED")
        await self.commit(1)
        await self.verify()
        await self.reverse()
        await self.last("rollback")
        await self.verify("BASELINE_ESTABLISHED")

    async def test_publication_lru_and_disk_independence(self):
        self.service()
        await self.commit(1)
        self.file.write_bytes(b"unfinished edit")
        self.control.light_references.cache.clear()
        await self.last("reload")
        await self.verify()
        for i in (2, 3):
            await self.commit(i)
            await self.verify()
        await self.reverse()
        await self.verify()

    async def test_first_trial_preserves_its_verified_pre_write_sample(self):
        self.service(shapes=(1, 2))
        self.source(1)
        trial = await self.svc.handle(dict(action="trial", worktree=str(self.repo), auto_resolve=True,
                                           request_id="first-try"))
        self.assertEqual(trial["code"], "TRIAL_RESTORED")
        self.assertFalse((await self.last("try"))["tested_matches"])
        report = await self.verify("BASELINE_ESTABLISHED")
        self.assertEqual(report["evidence"]["observed"], trial["evidence"]["before"])
        self.assertNotIn("first", report["evidence"])
        self.assertFalse(self.control.light_archive.pair[1])
        await self.commit(2)
        await self.verify()

    async def test_engine_only_abort_and_undo_keep_the_correct_workers(self):
        self.svc, opts, _, _, path, _ = self.scheduler_case()
        self.rows = [w.participant for w in self.client.workers]
        await self.verify("BASELINE_ESTABLISHED")
        result = await self.svc.handle(dict(opts, action="apply", request_id="engine1"))
        self.assertEqual(result["code"], "COMMITTED", str(result)[:500])
        report = await self.verify()
        self.assertEqual([r["role"] for r in report["evidence"]["execution"]], ["engine"])
        path.write_bytes(path.read_bytes().replace(b"requests + 0", b"requests + 0 + 0"))

        def stale(action, result):
            for row in result.get("owners", ()):
                if row.get("observation_tx") and row.get("stage") == "built":
                    row["observation_tx"] = "stale"

        self.client.engine_core.inject = stale
        result = await self.svc.handle(dict(opts, action="apply", request_id="engine2"))
        self.assertEqual(result["code"], "REJECTED", str(result)[:500])
        self.assertEqual(result["evidence"]["verification"]["recovery"], "PASS")
        self.client.engine_core.inject = lambda *a: None
        await self.verify()
        self.assertEqual((await self.back("undo-engine"))["code"], "ROLLED_BACK")
        await self.verify("BASELINE_ESTABLISHED")

    async def test_first_rejection_is_not_a_new_baseline_from_the_candidate(self):
        self.service(shapes=(1, 2))

        def stale(action, rows):
            if action == "collect":
                rows[1]["observation_tx"] = "foreign"

        self.client.inject = stale
        rejected = await self.submit(1)
        self.assertEqual(rejected["code"], "REJECTED")
        self.assertEqual((await self.last("reload"))["report"]["recovery"], "PASS")
        self.client.inject = lambda *a: None
        report = await self.verify("BASELINE_ESTABLISHED")
        self.assertEqual(report["evidence"]["observed"], rejected["evidence"]["before"])
        self.assertFalse(self.control.history)
        self.control.light_archive.pair = (None, None)
        with patch.object(self.client, "collective_rpc", side_effect=AssertionError("must not resample V0")):
            retry = await self.svc.handle(dict(action="verify-active", detail=True))
        self.assertEqual(retry["code"], "INCONCLUSIVE")
        self.assertTrue(self.gate.open)

    async def test_mixed_owners_use_one_version_and_replay_every_graph(self):
        self.svc, opts, _, _, _, _ = self.scheduler_case((1, 2))
        self.rows = [w.participant for w in self.client.workers]
        await self.verify("BASELINE_ESTABLISHED")
        self.source(1)
        result = await self.svc.handle(dict(opts, action="apply", request_id="joined"))
        self.assertEqual(result["code"], "COMMITTED", str(result)[:500])
        hits = (await self.verify())["evidence"]["execution"]
        self.assertEqual([(r["role"], r["rank"], len(r["replays"])) for r in hits],
                         [("engine", 0, 0), ("worker", 0, 2), ("worker", 1, 2)])
        self.assertEqual((await self.back("undo-joined"))["code"], "ROLLED_BACK")
        await self.verify("BASELINE_ESTABLISHED")

    async def test_try_rejection_and_failed_rollback_preserve_parent(self):
        self.service(shapes=(1, 2))
        await self.commit(1)
        await self.commit(2)
        await self.verify()
        parent = self.control.light_archive.pair[1]
        self.source(3)
        trial = await self.svc.handle(dict(action="trial", worktree=str(self.repo), auto_resolve=True,
                                           request_id="try-3"))
        self.assertEqual(trial["code"], "TRIAL_RESTORED")
        self.assertFalse((await self.last("try"))["tested_matches"])
        await self.verify()

        def stale(action, rows):
            if action == "collect":
                rows[1]["observation_tx"] = "wrong"

        self.client.inject = stale
        self.assertEqual((await self.submit(4))["code"], "REJECTED")
        last = await self.last("reload")
        self.assertFalse(last["tested_matches"])
        self.assertEqual(last["report"]["recovery"], "PASS")
        failed = last["report"]
        self.assertTrue(failed["tested"])
        self.assertNotEqual(failed["tested"], failed["active"]["worker"])
        await self.verify()
        self.assertEqual((await self.back("stale-proof"))["code"], "REJECTED")
        undo = (await self.last("rollback"))["report"]
        self.assertEqual(undo["recovery"], "PASS")
        self.assertEqual(undo["tested"], parent.read()["version"]["worker"])
        self.assertNotEqual(undo["tested"], undo["active"]["worker"])
        await self.verify()
        self.assertEqual(parent, self.control.light_archive.pair[1])
        self.client.inject = lambda *a: None
        await self.reverse()
        await self.verify()
        self.assertIsNone(self.control.light_archive.pair[1])
