"""End-to-end peer fencing and verified KV handoff, with simulated devices and Mooncake."""

import json
import logging
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from tests.test_collectives import Transport
from tests.test_engine_group import Engines
from tests.test_kv_format import side
from tests.test_live_transaction import CODE, Rank, resources
from vllm_ascend_hotreload.live import transaction, worker
from vllm_ascend_hotreload.live.plugin import Gate
from vllm_ascend_hotreload.managed import kv_format
from vllm_ascend_hotreload.managed.controller import Controller
from vllm_ascend_hotreload.managed.engine_group import EnginePeer
from vllm_ascend_hotreload.managed.frontends import ApiMember
from vllm_ascend_hotreload.managed.ipc import listen
from vllm_ascend_hotreload.managed.pd_probe import quiet
from vllm_ascend_hotreload.managed.pd_transfer import PEER_ENV, PRODUCER, CONSUMER, idle


class MooncakeConnector:
    __module__ = "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector"

    def __init__(self):
        self.connector_scheduler = NS(_reqs_need_recv={}, _reqs_need_send={}, _reqs_in_batch=set())

    def has_pending_push_work(self):
        return False


def loaded(s, req):
    s.finished_recving_kv_req_ids.remove(req.request_id)
    s.failed_recving_kv_req_ids.discard(req.request_id)


class PairedEngines(Engines):
    def __init__(self, gates, is_p, wire):
        super().__init__(gates)
        self.role = PRODUCER if is_p else CONSUMER
        self.wire = wire
        _, _, info, report = side(is_p)
        self.info, self.format = info, report["format"]
        t = info["topology"]
        t["api"] = len(gates)
        info["features"]["paired"] = True
        info["features"]["kv_transfer"] = True
        dp = t["dp"]
        cores = (self.engine_core.cores + Transport().cores)[:dp]
        self.engine_core.cores = cores
        self.engine_core.members = list(range(dp))
        self.workers = []
        for index, core in enumerate(cores):
            core.engine_index = index
            cfg = core.vllm_config
            cfg.parallel_config.data_parallel_size = dp
            cfg.parallel_config.tensor_parallel_size = t["tp"]
            cfg.parallel_config.prefill_context_parallel_size = t["pcp"]
            cfg.model_config.max_model_len = 4096
            cfg.cache_config = NS(enable_prefix_caching=True)
            cfg.kv_transfer_config = NS(kv_role=self.role, kv_connector="MooncakeConnectorV1")
            self.workers.append([Rank(i, (1, 2)) for i in range(t["pcp"] * t["tp"])])
            core.adapter = self.adapter(index)
            s = core.scheduler
            s.connector = MooncakeConnector()
            s.finished_recving_kv_req_ids, s.failed_recving_kv_req_ids, s._kv_transfer_req_ids = set(), set(), set()
            s._update_waiting_for_remote_kv = lambda req, owner=s: loaded(owner, req)
        self.vllm_config = cores[0].vllm_config

    async def add_request(self, rid, prompt, params, *, data_parallel_rank=0):
        if not getattr(params, "extra_args", None):
            return await super().add_request(rid, prompt, params, data_parallel_rank=data_parallel_rank)
        assert not self.paused and not any(g.open for g in self.wire.gates)
        kv = params.extra_args["kv_transfer_params"]
        n, tokens = params.max_tokens, prompt["prompt_token_ids"]
        rank = data_parallel_rank
        for participant in self.workers[rank]:
            participant.step(0)
        s = self.engine_core.cores[rank].scheduler
        changed = any(w.participant.active for engine in self.wire.engines for group in engine.workers for w in group)
        wrong = changed and self.wire.mode == "different" and self.role == CONSUMER and rank == 2
        logprobs = [{3: NS(logprob=-0.125 if wrong else -0.25, rank=1)}] * n
        item = NS(prompt_token_ids=tokens, outputs=[NS(token_ids=[3] * n, logprobs=logprobs)], finished=True)
        if self.role == PRODUCER:
            assert kv["do_remote_decode"] and n == 1
            s._kv_transfer_req_ids.add(rid)
            self.wire.ids[rid] = s
            item.kv_transfer_params = dict(do_remote_decode=False, do_remote_prefill=True, remote_request_id=rid,
                                           remote_block_ids=[[4, 5]], remote_host="private-worker-address",
                                           remote_port=1980, remote_engine_id="internal-engine")
        else:
            assert kv["do_remote_prefill"] and n == 3
            ref = kv["remote_request_id"]
            producer = self.wire.ids.pop(ref)
            producer._kv_transfer_req_ids.remove(ref)
            kv["num_computed_tokens"] = 0
            self.wire.receives.append((rank, changed))
            if not (changed and self.wire.mode == "local" and rank == 2):
                s.finished_recving_kv_req_ids.add(rid)
                if changed and self.wire.mode == "failed" and rank == 2:
                    s.failed_recving_kv_req_ids.add(rid)
                s._update_waiting_for_remote_kv(NS(request_id=rid, kv_transfer_params=kv,
                                                    num_computed_tokens=len(tokens)))

        async def get():
            return item

        return NS(request_id=rid, close=lambda: None, get=get)


@unittest.skipUnless(os.name == "posix", "Unix sockets")
class Pair(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.dict(os.environ, ASCEND_HOTRELOAD_SESSION=tmp.name, RSI_LIVE_SCHEDULER="1",
                                     TASK_QUEUE_ENABLE="0", ASCEND_HOTRELOAD_PD_PEER="enabled"))
        self.enterContext(patch.dict(sys.modules, {"vllm": NS(SamplingParams=NS)}))
        self.enterContext(patch.object(torch, "npu", NS(synchronize=lambda: None,
                                      is_current_stream_capturing=lambda: True), create=True))
        self.enterContext(patch.object(worker, "_resources", resources))
        self.enterContext(patch.object(worker, "_memory", lambda: {}))
        self.enterContext(patch.object(logging.getLogger(transaction.__name__), "exception"))
        self.wire = NS(gates=[], engines=[], receives=[], ids={}, mode=None)
        self.peers = []
        self.p = await self.deployment("p", "d", 1)
        self.d = await self.deployment("d", "p", 2)

    async def deployment(self, name, peer_name, n):
        root = self.root / name
        root.mkdir(mode=0o700)
        socket = str(self.root / peer_name / "control.sock")
        control = Controller(root, pd_peer=socket)
        gates = [Gate() for _ in range(n)]
        self.wire.gates.extend(gates)
        e = PairedEngines(gates, name == "p", self.wire)
        self.wire.engines.append(e)

        def handler(member):
            async def serve(msg):
                if msg["action"] == "snapshot":
                    return {**e.info, **member.snapshot()}
                assert msg["instance"] == member.instance
                if msg["action"] == "kv-format":
                    return kv_format.record(e.info, member.instance, e.format, workers=4)
                return await member.handle(msg["action"], msg["body"])
            return serve

        for i, gate in enumerate(gates):
            with patch.dict(os.environ, {PEER_ENV: socket}):
                peer = EnginePeer(e, e.info)
            self.peers.append(peer)
            member = ApiMember(e, gate, f"id-{name}-{i}", peer=peer)
            await self.start(root / f"api-{i}.sock", handler(member))
        await self.start(root / "control.sock", control.handle)
        return control

    async def start(self, path, handler):
        server = await listen(path, handler)
        self.addAsyncCleanup(server.wait_closed)
        self.addCleanup(server.close)

    def released(self):
        self.assertTrue(all(g.open for g in self.wire.gates))
        self.assertFalse(self.wire.ids)
        for e in self.wire.engines:
            self.assertFalse(e.paused)
            for core in e.engine_core.cores:
                self.assertTrue(idle(core.scheduler))
                self.assertIsNone(getattr(core, "_rsi_receive", None))

    async def test_prefill_pcp4_to_decode_dp4_trial_publication_and_undo(self):
        plan = await self.p.handle({"action": "plan", "spec": CODE})
        self.assertEqual(plan["code"], "PLANNED", str(plan)[:500])
        self.assertEqual(plan["runtime"]["pair"]["d_dp"], 4)
        self.assertFalse(self.wire.receives)
        trial = await self.p.handle({"action": "trial", "request_id": "t", "plan_id": plan["plan_id"]})
        self.assertEqual(trial["code"], "TRIAL_RESTORED", str(trial)[:900])
        self.released()
        self.assertEqual(self.wire.receives, [(i, changed) for changed in (False, True, False) for i in range(4)])
        self.assertEqual(set(trial["evidence"]["engine"]["pd"]), {"before", "candidate", "restored"})
        self.assertNotIn("private-worker-address", json.dumps(trial))
        self.assertNotIn("internal-engine", json.dumps(trial))
        self.assertNotIn("remote_block_ids", json.dumps(trial))
        receipt = await self.p.handle({"action": "apply", "request_id": "a", "trial_id": "t"})
        self.assertEqual(receipt["code"], "COMMITTED", str(receipt)[:500])
        self.released()
        self.assertEqual((await self.d.handle({"action": "plan", "spec": CODE}))["code"], "BUSY")
        undo = await self.p.handle({"action": "rollback", "request_id": "u", "to": 0})
        self.assertEqual(undo["code"], "ROLLED_BACK", str(undo)[:500])
        self.released()
        self.assertEqual((await self.d.handle({"action": "status"}))["revision"], 0)

    async def test_decode_publishes_only_against_real_handoffs(self):
        trial = await self.d.handle({"action": "trial", "request_id": "d", "spec": CODE})
        self.assertEqual(trial["code"], "TRIAL_RESTORED", str(trial)[:700])
        self.assertEqual(len(self.wire.receives), 12)
        self.released()

    async def test_silent_local_recompute_failed_load_and_numerical_drift_are_reverted(self):
        for mode in ("local", "failed", "different"):
            self.wire.mode = mode
            receipt = await self.p.handle({"action": "apply", "request_id": mode, "spec": CODE})
            self.assertEqual(receipt["code"], "REJECTED", str(receipt)[:700])
            proof = receipt["evidence"]["engine"]
            self.assertFalse(proof["pd"]["candidate"]["passed"])
            self.assertTrue(proof["pd"]["restored"]["passed"])
            self.assertEqual((await self.p.handle({"action": "status"}))["revision"], 0)
            self.released()

    async def test_format_drift_fails_before_quiescence(self):
        self.wire.engines[1].format["kv_dtype"] = "int8"
        result = await self.p.handle({"action": "trial", "request_id": "x", "spec": CODE})
        self.assertEqual(result["code"], "KV_MISMATCH", result)
        self.assertEqual(self.p.transactions_started, 0)
        self.assertFalse(self.wire.receives)
        self.released()

    async def test_peer_busy_refusal_opens_the_local_fence_without_installing(self):
        self.wire.gates[-1].requests = 1
        result = await self.p.handle({"action": "trial", "request_id": "busy", "spec": CODE})
        self.assertEqual(result["code"], "BUSY", result)
        self.assertFalse(self.wire.receives)
        self.released()

    async def test_pending_send_blocks_a_drain_even_when_the_request_table_is_empty(self):
        core = self.wire.engines[0].engine_core.cores[0]
        s = core.scheduler
        self.assertFalse(s.requests)
        for state in (s._kv_transfer_req_ids, s.connector.connector_scheduler._reqs_in_batch):
            state.add("late")
            with self.assertRaisesRegex(transaction.Uncertain, "still pending"):
                await quiet(self.peers[0].control.group, timeout=0)
            state.remove("late")
        await quiet(self.peers[0].control.group, timeout=0)

    async def test_pending_blocks_on_either_side_refuse_before_the_first_probe(self):
        for i, engine in enumerate(self.wire.engines):
            late = engine.engine_core.cores[0].scheduler._kv_transfer_req_ids
            late.add("late")
            result = await self.p.handle({"action": "trial", "request_id": f"busy-{i}", "spec": CODE})
            self.assertEqual(result["code"], "BUSY", result)
            self.assertFalse(self.wire.receives)
            late.clear()
            self.released()
        self.assertEqual([e.cleared for e in self.wire.engines], [0, 0])

    async def test_unknown_decision_closes_all_ingresses_and_marks_both_controllers(self):
        from vllm_ascend_hotreload.managed import engine_group
        lead = engine_group.lead

        async def lost(group, operation, body, *, write=False):
            result = await lead(group, operation, body, write=write)
            if write:
                return {"code": "RECOVERY_REQUIRED"}
            return result

        with patch.object(engine_group, "lead", lost):
            result = await self.p.handle({"action": "apply", "request_id": "lost", "spec": CODE})
        self.assertEqual(result["code"], "RECOVERY_REQUIRED", str(result)[:500])
        self.assertFalse(any(g.open for g in self.wire.gates))
        for ctrl in (self.p, self.d):
            self.assertEqual((await ctrl.handle({"action": "status"}))["code"], "RECOVERY_REQUIRED")
            self.assertEqual((await ctrl.handle({"action": "apply", "request_id": "danger", "spec": CODE}))["code"],
                             "RECOVERY_REQUIRED")
