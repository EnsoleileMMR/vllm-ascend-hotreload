"""CPU contract tests of the isolated LIGHT command."""
import asyncio
from copy import deepcopy
from dataclasses import asdict
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

from vllm_ascend_hotreload.managed import quick
from vllm_ascend_hotreload.live import transaction as tx
from vllm_ascend_hotreload.verifier import active, archive, light, workloads
from vllm_ascend_hotreload.verifier.model import PASS, INCONCLUSIVE, FAIL

SETTINGS = {"max_num_active_reqs": 8, "max_num_scheduled_tokens": 2048}
SITE = "model.forward"


def participant(rank):
    return dict(role="worker", rank=rank, pid=228 + rank, epoch=0, stage="clean", ok=True,
                verification_tx=None, probe_active=False, lineage=[], receivers=[], active=None,
                graph=dict(ready=True, shapes=[], entries={}, kind="eager", rebuilds=0),
                resources={"weights": {"count": 1}, "kv": {"count": 1}})


def control():
    cfg = NS(cache_config=NS(enable_prefix_caching=False), model_config=NS(model="Q", max_model_len=2048))
    return NS(instance="in-memory", epoch=0, active_digest="base", code_stack=[], code_epoch=0,
              engine_code=NS(active_digest="base", code_stack=[]), tp=2, history_policy="single", history=[],
              lock=asyncio.Lock(), gate=NS(open=True, quarantine=Mock()), host=None, managed=True,
              pending_publication=False, quarantined=None, light_archive=archive.Registry(),
              baseline=None, client=NS(vllm_config=cfg))


def bind(r, digest="v1", name=SITE, *, graphs=False, triton=False):
    pars = {name: {"BLOCK_SIZE": 256}} if triton else {}
    slot = dict(scope={"required": [name], "graphs": [name] if graphs else [], "parameters": pars},
                site=name, digest=digest, kind="triton" if triton else "python", replay=graphs,
                identities={name: str(r["rank"]) + "." + digest})
    r.setdefault("active_slots", []).append(slot)
    r.update(epoch=r["epoch"]+1, receivers=[name],
             active=dict(site=name, digest=digest, variant=digest, stats=dict(current=True, installed=True,
                                                                                sealed=True)))
    r["lineage"].append(digest)
    if graphs:
        g = r["graph"]
        g.update(shapes=[1, 2], kind="full", rebuilds=g["rebuilds"]+1, entries={"a": 112, "b": 113},
                 replays={"a": 1, "b": 1}, terminal_replays={"a": 1, "b": 1})
        r["member_recordings"] = {s: {name: 1} for s in g["entries"]}
    if triton:
        r["active"]["stats"]["observations"] = [launch(name)]
        if graphs:
            r["active"]["stats"]["observations"].append(dict(launch(name), capture=True, count=2))
    return slot


def launch(name):
    return dict(symbol=name, site=name, binary="jit-sha", parameters={"BLOCK_SIZE": 256}, grid=[4, 1, 1],
                capture=False, count=1, warmup=False)


def witness(slot):
    name = slot["site"]
    kernel = slot["kind"] == "triton"
    return dict(required=[name], in_graph=slot["scope"]["graphs"], expected_parameters=slot["scope"]["parameters"],
                captures={name: 0}, calls={name: 1}, kernel_calls={name: 1} if kernel else {},
                observations=[launch(name)] if kernel else [], retired_calls=0, parameter_misses=0,
                errors=[], probes=0, unidentified=0)


class Cli(unittest.IsolatedAsyncioTestCase):
    async def test_last_and_current_use_only_one_management_request(self):
        for last in [True, False]:
            args = quick.parse(["verify", "--target", "vf", "--full"] + (["--last"] if last else []))
            with patch.object(quick, "request", new=AsyncMock(return_value={"code": "NO_REPORT"})) as call:
                await quick.execute(args)
                call.assert_awaited_once_with("vf", "verify-last" if last else "verify-active", detail=True)

    async def test_legacy_options_rejected(self):
        for old in ["--suite", "--performance", "--output", "--ful"]:
            with self.assertRaises((SystemExit, ValueError)):
                quick.parse(["verify", old])


class Check(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.c = control()
        self.ranks = [participant(i) for i in range(2)]
        self.settings = dict(SETTINGS)
        self.waves = []
        self.tokens = (91,)
        self.logs = []
        self.fallback = False
        self.alter = lambda rows: None

        async def drain(c):
            c.gate_closed_ns = tx.tx_metrics.clock()
            c.gate.open = False
            return self.settings

        async def rpc(c, action, data=None):
            self.logs.append(action)
            reply = deepcopy(self.ranks)
            if action == "status":
                return reply
            for r in reply:
                r.update(observed_tx=data["tx"], entered=True)
                if action == "active-close":
                    r.update(synced=True, live_proofs=[witness(slot) for slot in r.get("active_slots", [])],
                             recheck=self.fallback)
            if action == "active-close":
                self.alter(reply)
            return reply

        async def batch(c, prompts, count, *, light, scores):
            self.waves.append(prompts)
            self.assertFalse(c.gate.open)
            self.assertTrue(light)
            return [self.tokens for _ in prompts]

        for hook, fn in {"_batch": batch, "ranks": rpc, "_drain": drain, "resume": None, "pause": None,
                         "_release": None, "_confirm_drain": None}.items():
            op = patch.object(tx, hook, new=AsyncMock(side_effect=fn))
            op.start()
            self.addCleanup(op.stop)

    def publish(self, name=SITE, version="v1", *, graph=False, triton=False, direct=0):
        self.c.active_digest = version
        self.c.code_epoch += 1
        self.c.epoch += 1
        self.c.code_stack.append(version)
        self.c.history = [("request-"+version, {"site": name})]
        for r in self.ranks:
            bind(r, version, name, graphs=graph, triton=triton)
        wave = workloads.Wave(((101, 103, 109, 117, 195),), 1)
        result = dict(code="COMMITTED", request_id="t-"+version, workers=deepcopy(self.ranks),
                      before=light.sample([wave], (((91,),),)),
                      light=dict(model=workloads.model_key(self.c), settings_id=archive.settings_id(self.settings),
                                 recipes=[asdict(wave)]),
                      verification=dict(mode="LIGHT", status=PASS, clean=True, active_version=version,
                                        plan=dict(tx="T-"+version, candidate=version)))
        result["after"] = deepcopy(result["before"])
        if graph:
            kind = "triton" if triton else "python"
            result["verification"]["execution"] = dict(kind="candidate", evidence=dict(records=[
                dict(key=["worker", i, kind, name, wave.key], delta=direct) for i in range(2)]))
        self.c.light_archive.advance(self.c, result, False)
        self.c.light_archive.complete(self.c, "apply", result)
        return result

    async def test_boot_once_and_no_status_on_last(self):
        self.assertEqual(active.last(self.c)["code"], "NO_REPORT")
        first = await active.verify(self.c)
        self.assertEqual(first["code"], "BASELINE_ESTABLISHED", first)
        self.assertEqual(len(self.waves), 2)
        self.assertFalse(first["report"]["native_equivalence"])
        self.assertNotIn("evidence", first["report"])
        previous = self.c.light_archive.recent
        for _ in range(4):
            self.assertTrue(active.last(self.c, detail=True)["tested_matches"])
        self.assertIs(previous, self.c.light_archive.recent)
        self.assertEqual(self.logs, ["status", "status"])
        again = await active.verify(self.c)
        self.assertEqual(again["code"], "BASELINE_ESTABLISHED", again)
        self.assertEqual(len(self.waves), 3)
        self.assertEqual(self.logs[-2:], ["active-open", "active-close"])

    async def test_missing_parent_does_not_fall_back_to_self_sampling(self):
        self.publish()
        book = self.c.light_archive
        point, parent = book.pair
        self.assertEqual(point.read()["parent_id"], parent.checksum)
        for prior in (None, point, archive.Record(parent.data + b" ", parent.checksum)):
            book.pair = point, prior
            result = await active.verify(self.c)
            self.assertEqual(result["code"], INCONCLUSIVE)
            self.assertTrue(self.c.gate.open)
            self.assertFalse(self.logs)
        book.pair = point, parent
        self.assertEqual((await active.verify(self.c))["code"], PASS)

    async def test_rollback_metadata_changed_during_window_isolated(self):
        self.publish()
        book = self.c.light_archive
        self.alter = lambda _: setattr(book, "pair", (book.pair[0], None))
        result = await active.verify(self.c)
        self.assertEqual(result["code"], INCONCLUSIVE)
        self.assertTrue(result["report"]["isolated"])
        self.assertFalse(self.c.gate.open)

    async def test_mixed_targets_coalesce(self):
        self.publish()
        self.publish("triton.foo", "v2", triton=True)
        before = deepcopy(self.c.light_archive.pair)
        self.assertEqual(active.last(self.c)["report"]["action"], "reload")
        result = await active.verify(self.c, detail=True)
        self.assertEqual(result["code"], PASS, result)
        items = result["report"]["evidence"]["execution"]
        self.assertEqual({item["site"] for item in items}, {SITE, "triton.foo"})
        self.assertEqual(len(items), 4)
        self.assertEqual(self.c.light_archive.pair, before)
        self.assertEqual(len(self.waves), 1)
        self.assertTrue(self.c.gate.open)

    async def test_graph_replay_without_python_execution(self):
        self.publish(graph=True)
        def no_python(rows):
            for row in rows:
                row["live_proofs"][0]["calls"][SITE] = 0
        self.alter = no_python
        result = await active.verify(self.c, detail=True)
        self.assertEqual(result["code"], PASS, result)
        self.assertEqual(result["report"]["evidence"]["execution"][0]["replay_only"], [SITE])
        self.ranks[-1]["graph"]["entries"]["a"] += 1
        self.assertEqual((await active.verify(self.c))["code"], INCONCLUSIVE)
        self.assertEqual(len(self.waves), 1)

    async def test_missing_terminal_replay_cannot_be_replaced_by_a_python_hit(self):
        self.publish(graph=True)
        self.alter = lambda rows: rows[1]["graph"]["terminal_replays"].update(b=0)
        result = await active.verify(self.c)
        self.assertEqual(result["code"], FAIL)
        self.assertTrue(result["report"]["isolated"])
        self.assertEqual(self.logs, ["active-open", "active-close"])

    async def test_prefill_dispatch_cannot_be_replaced_by_decode_replay(self):
        self.publish(graph=True, direct=4)
        hit = await active.verify(self.c, detail=True)
        self.assertEqual(hit["report"]["evidence"]["execution"][0]["required_direct"], [SITE])
        self.alter = lambda rows: rows[1]["live_proofs"][0]["calls"].update({SITE: 0})
        result = await active.verify(self.c)
        self.assertEqual(result["code"], INCONCLUSIVE)
        self.assertTrue(result["report"]["clean"])

    async def test_prefill_kernel_required_even_when_all_graphs_replayed(self):
        self.publish("kernel", graph=True, triton=True, direct=1)
        self.alter = lambda rows: rows[1]["live_proofs"][0].update(
            calls={"kernel": 0}, kernel_calls={"kernel": 0}, observations=[])
        self.assertEqual((await active.verify(self.c))["code"], INCONCLUSIVE)

    async def test_rollback_must_not_replace_trusted_binary_with_new_capture(self):
        result = self.publish("kernel", graph=True, triton=True, direct=1)
        old = self.c.light_archive.read(self.c)
        self.ranks[1]["graph"].update(rebuilds=2, entries={"a": 114, "b": 115})
        self.ranks[1]["active"]["stats"]["observations"][1]["binary"] = "foreign"
        with self.assertRaisesRegex(archive.Missing, "specialization"):
            archive._slot_evidence({"worker": self.ranks}, archive.physical({"worker": self.ranks}),
                                   old["evidence"], result)
        self.assertEqual(self.c.light_archive.read(self.c), old)

    async def test_partial_graph_coverage_is_not_a_pass(self):
        self.publish(graph=True)
        def missed(rows):
            rows[1]["graph"].update(replays={"a": 1}, terminal_replays={"a": 1})
        self.alter = missed
        result = await active.verify(self.c)
        self.assertEqual(result["code"], INCONCLUSIVE)
        self.assertTrue(result["report"]["clean"])

    async def test_fused_decode_cannot_replace_the_prefill_kernel(self):
        from vllm_ascend_hotreload.live import gdn_route
        self.publish(gdn_route.SITE, graph=True, triton=True)
        current, parent = self.c.light_archive.pair
        doc = current.read()
        for fact in doc["facts"]:
            entry = self.ranks[fact["rank"]]
            slot = fact["slots"][0]
            slot["decode_layers"] = 2
            slot["scope"]["graphs"] = []
            entry["active_slots"] = [deepcopy(slot)]
            graph = entry["graph"]
            graph["descriptors"] = {k: dict(kind="full", owner="target", num_tokens=n,
                fields=dict(uniform_token_count=1, num_reqs=n)) for k, n in (("a", 1), ("b", 2))}
            entry.update(capture_hits=0, recordings={"a": 2, "b": 2}, member_recordings={
                k: {gdn_route.label(i): 1 for i in range(2)} for k in ("a", "b")})
            observed = archive._capture(entry, slot, None, None, fresh=True)
            fact["graph"] = observed["graph"]
            doc["evidence"][archive._key(fact)][archive._bind(slot)]["capture"] = observed
            broken = deepcopy(entry)
            del broken["member_recordings"]["a"][gdn_route.label(1)]
            with self.assertRaises(ValueError):
                archive._capture(broken, slot, None, None, fresh=True)
        self.c.light_archive.pair = archive.Record.seal(doc), parent
        self.assertEqual((await active.verify(self.c))["code"], PASS)
        def no_prefill(rows):
            rows[0]["live_proofs"][0].update(calls={gdn_route.SITE: 0},
                                              kernel_calls={gdn_route.SITE: 0}, observations=[])
        self.alter = no_prefill
        self.assertEqual((await active.verify(self.c))["code"], INCONCLUSIVE)

    async def test_device_error_closes_hooks_and_keeps_isolation(self):
        self.publish()
        with patch.object(tx, "_batch", new=AsyncMock(side_effect=RuntimeError("device error"))):
            result = await active.verify(self.c)
        self.assertEqual(result["code"], INCONCLUSIVE)
        self.assertTrue(result["report"]["isolated"])
        self.assertFalse(self.c.gate.open)
        self.assertEqual(self.logs, ["active-open", "active-close"])

    async def test_no_hit(self):
        self.publish()
        self.alter = lambda rows: rows[1]["live_proofs"][0]["calls"].update({SITE: 0})
        self.assertEqual((await active.verify(self.c))["code"], INCONCLUSIVE)
        self.assertTrue(self.c.gate.open)

    async def test_fallback_requires_clean_inference(self):
        self.publish()
        self.fallback = True
        self.assertEqual((await active.verify(self.c))["code"], PASS)
        self.assertEqual(len(self.waves), 2)

    async def test_lost_evidence_cannot_self_certify(self):
        self.publish()
        book = self.c.light_archive
        record, parent = book.pair
        book.pair = archive.Record(record.data, "broken"), parent
        self.assertEqual((await active.verify(self.c))["code"], INCONCLUSIVE)
        book.pair = None, parent
        self.assertEqual((await active.verify(self.c))["code"], INCONCLUSIVE)
        self.assertFalse(self.logs or self.waves)
        self.assertTrue(self.c.gate.open)

    async def test_incorrect_launch_quarantined(self):
        self.publish("kernel", triton=True)
        self.alter = lambda rows: rows[1]["live_proofs"][0].update(parameter_misses=1)
        result = await active.verify(self.c)
        self.assertEqual(result["code"], FAIL)
        self.assertFalse(self.c.gate.open)
        self.assertEqual(active.last(self.c)["report"]["status"], FAIL)

    async def test_observed_parameter_wrong_even_if_miss_counter_is_zero(self):
        self.publish("kernel", triton=True)
        self.alter = lambda rows: rows[1]["live_proofs"][0]["observations"][0]["parameters"].update(BLOCK_SIZE=128)
        self.assertEqual((await active.verify(self.c))["code"], FAIL)
        self.assertFalse(self.c.gate.open)

    async def test_incomplete_rank_or_stale_close_is_uncertain(self):
        self.publish()
        self.alter = lambda rows: rows.pop()
        self.assertEqual((await active.verify(self.c))["code"], INCONCLUSIVE)
        self.assertFalse(self.c.gate.open)

    async def test_no_rollback_on_wrong_binary(self):
        self.publish("kernel", triton=True)
        pair = self.c.light_archive.pair
        self.alter = lambda rows: rows[0]["live_proofs"][0]["observations"][0].update(binary="unexpected")
        self.assertEqual((await active.verify(self.c))["code"], FAIL)
        self.assertEqual(self.logs, ["active-open", "active-close"])
        self.assertEqual(self.c.light_archive.pair, pair)

    async def test_untrusted_activation_cannot_authorize_self_reference(self):
        result = self.publish()
        result["after"]["tokens"] = "edited-after"
        self.c.light_archive.advance(self.c, result, False)
        self.assertEqual((await active.verify(self.c))["code"], INCONCLUSIVE)
        self.assertFalse(self.waves)

    async def test_token_mismatch_quarantined(self):
        self.publish()
        self.tokens = (92,)
        self.assertEqual((await active.verify(self.c))["code"], FAIL)
        self.assertTrue(self.c.quarantined)
        self.assertEqual((await active.verify(self.c))["code"], "RECOVERY_REQUIRED")

    async def test_lost_cleanup_is_uncertain(self):
        self.publish()
        self.alter = lambda rows: rows[0].update(synced=False)
        self.assertEqual((await active.verify(self.c))["code"], INCONCLUSIVE)
        self.assertFalse(self.c.gate.open)
        self.c.gate.quarantine.assert_called_once()

    async def test_cancelled_request_records_the_isolated_outcome(self):
        self.publish()
        with patch.object(tx, "_batch", new=AsyncMock(side_effect=asyncio.CancelledError)):
            with self.assertRaises(asyncio.CancelledError):
                await active.verify(self.c)
        last = active.last(self.c)["report"]
        self.assertEqual(last["action"], "verify")
        self.assertEqual(last["status"], INCONCLUSIVE)
        self.assertTrue(last["isolated"])
        self.assertTrue(last["clean"])
        self.assertEqual(self.logs, ["active-open", "active-close"])

    async def test_busy_drain_does_not_overwrite_last(self):
        self.publish()
        prior = active.last(self.c)
        with patch.object(tx, "_drain", new=AsyncMock(side_effect=tx.Refused("draining"))):
            self.assertEqual((await active.verify(self.c))["code"], "BUSY")
        self.assertEqual(active.last(self.c), prior)

    async def test_last_during_operation(self):
        self.publish()
        async with self.c.lock:
            self.assertEqual((await active.verify(self.c))["code"], "BUSY")
            last = active.last(self.c)
            self.assertIsNone(last["active_matches"])
            self.assertIsNone(last["tested_matches"])
            self.assertEqual(last["report"]["action"], "reload")
            self.assertFalse(self.logs or self.waves)
