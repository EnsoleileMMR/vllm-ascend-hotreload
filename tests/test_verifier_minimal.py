"""The smallest LIGHT request still needs execution, output, cleanup and parent evidence."""
import asyncio
import copy
import os
import sys
import unittest
from unittest.mock import patch

from tests import test_live_transaction as fixture
from vllm_ascend_hotreload.live import transaction, worker
from vllm_ascend_hotreload.verifier import application


# CPython 3.10/3.11 use a temporary code swap for the restored function.
# Its cleanup requires an additional real request, unlike a PEP 669 window.
RESTORE_RECHECK = not hasattr(sys, "monitoring") or sys.implementation.name != "cpython"


class Light(unittest.IsolatedAsyncioTestCase):
    create = fixture.Transactions.create
    body = fixture.Transactions.body
    apply = fixture.Transactions.apply
    undo = fixture.Transactions.undo
    assert_clean = fixture.Transactions.assert_clean

    def setUp(self):
        fixture.Transactions.setUp(self)
        self.enterContext(patch.dict(os.environ, ASCEND_HOTRELOAD_SESSION="managed"))
        os.environ.pop("ASCEND_HOTRELOAD_VERIFICATION", None)
        self.create()
        self.forbidden = []
        for owner, name in ((transaction, "verify"), (worker.Participant, "_start_probe")):
            self.forbidden.append(self.enterContext(patch.object(owner, name, side_effect=AssertionError(name))))

    def tearDown(self):
        for fn in self.forbidden:
            fn.assert_not_called()
        for name in ("probe", "scores", "seal"):
            self.assertEqual(self.client.calls[name], 0, name)

    async def test_eager_and_graph(self):
        for shapes in ((), (1, 2)):
            with self.subTest(shapes=shapes):
                self.create(shapes)
                status, item = await self.control.handle("trial", self.body())
                self.assertEqual(status, 200, str(item)[:700])
                self.assertTrue(application.confirm(item, trial=True))
                report = item["verification"]
                self.assertEqual(report["mode"], "LIGHT")
                self.assertEqual(report["execution"]["status"], "PASS")
                self.assertEqual(report["accuracy"]["expected"], report["accuracy"]["actual"])
                self.assertNotIn("benchmark", item)
                self.assertEqual(self.client.calls["collect"], 2)
                self.assertTrue(self.client.calls["generate"])
                self.assert_clean()
                body = self.body("real")
                status, answer = await self.control.handle("apply", body)
                self.assertEqual(status, 200)
                self.assertTrue(application.confirm(answer))
                self.assertTrue((await self.control.handle("apply", body))[1]["replayed"])
                self.assert_clean(active=True)
                for rank in self.client.workers:
                    current = rank.participant.active
                    self.assertIs(current.fn, current.published)
                    self.assertIsNot(current.fn, current.instrumented)
                    frozen = current.calls
                    self.assertGreater(frozen, 0)
                    rank.step(0)
                    self.assertEqual(current.calls, frozen)
                    self.assertEqual(rank.participant.graphs.rebuilds, 3 if shapes else 0)
                status, reverted = await self.undo(target="real")
                self.assertEqual(status, 200)
                self.assertTrue(application.confirm(reverted))
                self.assert_clean()

    async def test_rejection_rechecks_parent(self):
        status, result = await self.apply(reject_rank=1)
        self.assertEqual(status, 409, str(result)[:500])
        self.assertTrue(result["baseline_restored"])
        self.assertEqual(result["verification"]["recovery"], "PASS")
        self.assertEqual(result["verification"]["candidate"], "FAIL")
        self.assertEqual(self.client.calls["recover_close"], 1)
        self.assert_clean()

    async def test_recovery_receipt_is_reproducible_and_bound_to_prewrite_identity(self):
        import json
        self.skew()
        status, reply = await self.apply()
        self.assertEqual(status, 409, str(reply)[:500])
        evidence = json.loads(json.dumps(reply))
        self.assertTrue(application.confirm_recovery(evidence))
        for path, value in [
            (("light","abort_id"), "other"),
            (("light","recovered_id"), "other"),
            (("restored","output"), "other"),
            (("recovered_participants","worker",1,"pid"),999999),
            (("recovered_participants","worker",1,"resources"),{}),
            (("recovered_participants","worker",1,"synced"),False),
            (("recovered_participants","worker",0,"graph","terminal_replays"),{}),
            (("verification","recovery_execution","rows",1,"tx"), "old"),
            (("verification","recovery_execution","rows",1,"recordings"),{}),
            (("verification","recovery_execution","rows",1,"proof","probes"),1),
        ]:
            changed = copy.deepcopy(evidence)
            row = changed
            for key in path[:-1]:
                row = row[key]
            row[path[-1]] = value
            self.assertFalse(application.confirm_recovery(changed), str(path))

    async def test_wrong_transaction_rolls_back_and_checks_graph(self):
        def tamper(action, replies):
            if action == "rebuild":
                replies[1]["verification_tx"] = "old"
        self.client.inject = tamper
        status, result = await self.apply()
        self.assertEqual(status, 409, str(result)[:500])
        self.assertEqual(result["outcome"], "NOT_APPLIED")
        self.assertTrue(result["baseline_restored"])
        self.assertEqual([w.participant.graphs.rebuilds for w in self.client.workers], [2, 2])
        self.assert_clean()

    async def test_commit_identity_and_report_tampering(self):
        status, item = await self.apply()
        self.assertEqual(status, 200)
        for key, value in (("pid", 0), ("epoch", 0), ("probe_active", True), ("role", "engine")):
            changed = copy.deepcopy(item)
            changed["workers"][1][key] = value
            self.assertFalse(application.confirm(changed), key)
        changed = copy.deepcopy(item)
        changed["workers"].pop()
        self.assertFalse(application.confirm(changed))

    async def test_missing_ack_never_reopens_admission(self):
        def tamper(action, replies):
            if action == "commit":
                replies.pop()
        self.client.inject = tamper
        status, result = await self.apply()
        self.assertEqual((status, result["code"]), (503, "QUARANTINED"))
        self.assertFalse(self.gate.open)
        self.assertEqual(result["verification"]["status"], "INCONCLUSIVE")
        self.assertEqual(result["verification"]["recovery"], "INCONCLUSIVE")
        self.assertIsNone(result["verification"]["active_version"])
        self.assertFalse(result["verification"]["clean"])
        self.assertFalse(application.confirm(result))

    async def test_trial_refreshes_only_after_real_parent_verification(self):
        for graphs in ((), (1, 2)):
            self.create(graphs)
            for idx, source in enumerate(("sampled", "cache", "cache")):
                status, result = await self.control.handle("trial", self.body("t" + str(idx)))
                self.assertEqual(status, 200, str(result)[:700])
                self.assertEqual(result["before_source"], source)
                self.assertEqual(result["restoration"]["before_source"], "verified_trial")
                self.assertEqual(result["before"], result["restoration"]["after"])
                restored = result["restoration"]
                self.assertEqual("unwrapped" in restored, RESTORE_RECHECK)
                if RESTORE_RECHECK:
                    self.assertEqual(restored["unwrapped"], restored["after"])
                self.assertFalse(self.control.light_points)
                self.assert_clean()
            self.assertEqual(self.client.calls["generate"], (1 + 3 * (3 + RESTORE_RECHECK)) * (3 if graphs else 1))

    async def test_disabled_cache_still_retains_a_recovery_point(self):
        with patch.dict(os.environ, ASCEND_HOTRELOAD_LIGHT_CACHE="0"):
            for idx in range(2):
                status, result = await self.control.handle("trial", self.body("t" + str(idx)))
                self.assertEqual(status, 200)
                self.assertEqual(result["before_source"], "sampled")
                self.assertTrue(result["baseline_restored"])
                self.assert_clean()

    def skew(self, fail_recovery=False):
        original = self.client.generate

        async def generate(*args, **kwargs):
            async for item in original(*args, **kwargs):
                p = self.client.workers[0].participant
                if p.stage == "built" or fail_recovery and p.recovery_tx is not None:
                    item.outputs[0].token_ids[0] += 9
                yield item

        self.client.generate = generate

    async def test_silent_token_change_aborts_and_replays_every_parent_shape(self):
        self.skew()
        status, result = await self.apply()
        self.assertEqual((status, result["outcome"]), (409, "ACCURACY_FAILED"), str(result)[:700])
        self.assertTrue(result["baseline_restored"])
        self.assertEqual(result["restored"], result["before"])
        self.assertNotEqual(result["restored"], result["after"])
        for row in result["verification"]["recovery_execution"]["rows"]:
            self.assertEqual(set(row["replays"]), {"1", "2"})
            self.assertEqual(set(row["recordings"]), {"1", "2"})
            self.assertEqual(row["generation"], 2)
        self.assertNotIn("commit", self.client.calls)
        self.assert_clean()

    async def test_timeout_drains_before_abort_and_checks_recovery(self):
        original = transaction._batch
        for fail_recovery in (False, True):
            with self.subTest(fail_recovery=fail_recovery):
                self.create(())
                calls = []

                async def delayed(*args, **kwargs):
                    calls.append(self.gate.open)
                    if len(calls) == 2 or len(calls) == 3 and fail_recovery:
                        raise asyncio.TimeoutError()
                    return await original(*args, **kwargs)

                with patch.object(transaction, "_batch", delayed):
                    status, result = await self.apply()
                self.assertEqual(calls, [False] * (3 + int(RESTORE_RECHECK and not fail_recovery)))
                self.assertEqual(self.client.calls["abort"], 1)
                self.assertEqual(self.client.calls["recover_close"], 1)
                self.assertTrue(all(w.participant.parent_probe is None for w in self.client.workers))
                if fail_recovery:
                    self.assertEqual((status, result["code"]), (503, "QUARANTINED"))
                    self.assertFalse(self.gate.open)
                    self.assertFalse(result.get("baseline_restored"))
                else:
                    self.assertEqual((status, result["outcome"]), (409, "NOT_HIT"))
                    self.assertEqual(result["verification"]["recovery"], "PASS")
                    self.assertEqual(result["before"], result["restored"])
                    self.assertEqual("recovered_unwrapped" in result, RESTORE_RECHECK)
                    if RESTORE_RECHECK:
                        self.assertEqual(result["recovered_unwrapped"], result["restored"])
                    self.assert_clean()

    async def test_unconfirmed_restoration_quarantines(self):
        self.skew(fail_recovery=True)
        status, result = await self.apply()
        self.assertEqual((status, result["code"]), (503, "QUARANTINED"))
        self.assertFalse(result.get("baseline_restored"))
        self.assertFalse(self.gate.open)
        self.assertTrue(all(w.participant.parent_probe is None for w in self.client.workers))

    async def test_missing_replay_and_stale_graph_entries(self):
        for failure in ("replay", "generation", "entry", "miss", "dirty"):
            self.create()

            def tamper(action, rows):
                if action != "collect":
                    return
                graph = rows[1]["graph"]
                if failure == "replay":
                    graph["replays"].pop("2")
                if failure == "generation":
                    graph["rebuilds"] -= 1
                if failure == "entry":
                    graph["entries"] = {"1": -1, "2": -1}
                if failure == "miss":
                    rows[1]["capture_hits"] = 0
                if failure == "dirty":
                    rows[1]["probe_active"] = True

            self.client.inject = tamper
            status, item = await self.apply()
            self.assertEqual(status, 409, (failure, str(item)[:700]))
            self.assertTrue(item["baseline_restored"])
            self.assertEqual(item["verification"]["recovery"], "PASS")
            self.assert_clean()

    async def test_unconfirmed_parent_graph_does_not_reopen(self):
        self.skew()

        def tamper(action, rows):
            if action == "recover_close":
                rows[1]["graph"]["replays"].clear()
        self.client.inject = tamper
        status, result = await self.apply()
        self.assertEqual((status, result["code"]), (503, "QUARANTINED"))
        self.assertFalse(self.gate.open)

    async def test_lost_parent_or_modified_pin_is_never_replaced_by_candidate(self):
        import dataclasses
        for missing in (False, True):
            self.create()
            status, result = await self.apply()
            self.assertEqual(status, 200, str(result)[:700])
            refs = self.control.light_references
            refs.cache.clear()
            key, point = refs.pins.popitem()
            if not missing:
                refs.pins[key] = dataclasses.replace(point, tokens=(((42,),),))
            status, result = await self.undo()
            self.assertEqual((status, result["code"]), (503, "QUARANTINED"))
            self.assertFalse(self.gate.open)

    async def test_losing_both_reference_maps_does_not_fall_back_to_full(self):
        status, _ = await self.apply()
        self.assertEqual(status, 200)
        self.control.light_references.pins.clear()
        self.control.light_points.clear()
        status, result = await self.undo()
        self.assertEqual((status, result["code"]), (503, "QUARANTINED"))
        self.assertFalse(self.gate.open)

    async def test_prepare_cannot_drop_a_frozen_rebuild_obligation(self):
        def change(action, replies):
            if action == "prepare":
                for row in replies:
                    row["plan"]["recapture"] = False
        self.client.inject = change
        status, result = await self.apply()
        self.assertEqual(status, 409, str(result)[:500])
        self.assertTrue(result["baseline_restored"])
        self.assertFalse(self.client.calls["install"])
        self.assert_clean()

    async def test_one_prepaid_backup_can_cover_a_cold_branch(self):
        from vllm_ascend_hotreload.verifier.model import digest
        self.create(())
        observations = []
        for rank in self.client.workers:
            step = rank.step

            def conditional(index, step=step, rank=rank):
                p = rank.participant
                observations.append((rank.rank, index, p.stage))
                if index or p.active is None:
                    step(index)
            rank.step = conditional
        base = dict(layout=digest({}), hits=["model.forward"], count=1, scores=False)
        options = [dict(base, cost_us=10, prompts=[[195]]),
                   dict(base, cost_us=15, prompts=[[196]], reserve=True),
                   dict(base, cost_us=20, prompts=[[197]], reserve=True)]
        with patch("vllm_ascend_hotreload.verifier.workloads.index", return_value=options):
            status, result = await self.control.handle("trial", self.body())
        self.assertEqual(status, 200, str(result)[:850])
        self.assertEqual(result["light"]["supplementary"], 1)
        self.assertEqual(len(result["light"]["recipes"]), 2)
        self.assertTrue(application.confirm(result, trial=True))
        self.assertEqual([i for rank, i, stage in observations if rank == 1 and stage == "clean"], [0, 1])
        self.assertFalse(any(i == 2 for rank, i, stage in observations))
        self.assert_clean()

    async def test_bad_evidence_does_not_trigger_a_backup(self):
        from vllm_ascend_hotreload.verifier.model import digest
        self.create(())
        option = dict(layout=digest({}), hits=["model.forward"], prompts=[[196]], cost_us=1,
                      count=1, scores=False, reserve=True)

        def fault(action, rows):
            if action == "status" and rows[0]["stage"] == "built":
                rows[1]["active"]["stats"]["retired_calls"] = 1
        self.client.inject = fault
        with patch("vllm_ascend_hotreload.verifier.workloads.index", return_value=[option]):
            status, result = await self.apply()
        self.assertEqual(status, 409, str(result)[:450])
        self.assertTrue(result["baseline_restored"])
        self.assertEqual(result["light"]["supplementary"], 0)
        self.assert_clean()

    async def test_prepare_cannot_disagree_about_parent_obligations(self):
        self.create(())

        def fault(action, rows):
            if action == "prepare":
                # Simulate one participant losing part of its pinned parent plan.
                rows[1]["restore_targets"]["required"].append("other.entry")

        self.client.inject = fault
        status, reply = await self.apply()
        self.assertEqual((status, reply["code"]), (409, "REJECTED"))
        self.assertTrue(reply["baseline_restored"])
        self.assertFalse(self.client.calls["install"])
        self.assert_clean()

    async def test_failed_install_cannot_drop_its_pinned_parent_obligation(self):
        self.create(())

        def fault(action, rows):
            if action == "prepare":
                for row in rows:
                    row["restore_targets"]["required"].append("other.entry")

        self.client.inject = fault
        status, reply = await self.apply(reject_rank=0)
        self.assertEqual((status, reply["code"]), (503, "QUARANTINED"))
        self.assertFalse(self.gate.open)
        self.assertNotIn("baseline_restored", reply)

    async def test_raw_parent_and_proof_must_match_preinstall_state(self):
        from vllm_ascend_hotreload.verifier import recovery
        status, item = await self.control.handle("trial", self.body())
        self.assertEqual(status, 200)
        undo = item["restoration"]
        result = undo["verification"]
        parent = result["execution"]
        self.assertEqual(result["parent_id"], item["verification"]["parent_id"])
        self.assertEqual(recovery.identity(parent, {"worker": undo["workers"]}), result["parent_id"])
        undo["workers"][0]["resources"]["weights"]["hash"] = "not-the-same-resource"
        self.assertFalse(application.confirm(item, trial=True))

    async def test_forged_proof_never_authorizes_release(self):
        status, item = await self.control.handle("trial", self.body())
        self.assertEqual(status, 200)
        for field in ("tx", "generation", "pid", "epoch", "candidate"):
            altered = copy.deepcopy(item)
            report = altered["verification"]
            report["execution"]["evidence"]["records"][0][field] = -1
            report["proof_id"] = application.proof_id(report)
            self.assertFalse(application.confirm(altered, trial=True))
        restored = copy.deepcopy(item)
        report = restored["restoration"]["verification"]
        report["execution"]["rows"][0]["proof"]["captures"]["model.forward"] = 0
        report["proof_id"] = application.proof_id(report)
        self.assertFalse(application.confirm(restored, trial=True))

    async def test_report_survives_json_transport(self):
        import json
        status, item = await self.control.handle("trial", self.body())
        self.assertEqual(status, 200)
        self.assertTrue(application.confirm(json.loads(json.dumps(item)), trial=True))
