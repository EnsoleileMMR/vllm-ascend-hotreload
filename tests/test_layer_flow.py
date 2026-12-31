"""Agent commands through the managed endpoint, with CPU graph and JIT stand-ins."""
import os
import sys
import unittest
import uuid
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from tests import test_layer_replacement as layer
from tests import test_live_transaction as sim
from tests.cpu_deployment import deployment
from vllm_ascend_hotreload.live import discovery, worker
from vllm_ascend_hotreload.live.control import Controller
from vllm_ascend_hotreload.managed import ipc, quick
from vllm_ascend_hotreload.managed.endpoint import ManagedEndpoint


class CommandFlow(unittest.IsolatedAsyncioTestCase):
    create = sim.Transactions.create

    def setUp(self):
        sim.Transactions.setUp(self)
        test = self.model = layer.LayerReplacement()
        self.addCleanup(test.doCleanups)
        test.start(layer.layer("original", 60, separate=True))
        app, participant = test.app, test.participant
        self.enterContext(patch.object(torch, "npu", sys.modules["torch"].npu))
        self.enterContext(patch.dict(sys.modules, torch=torch))
        self.enterContext(patch.object(worker, "_resources", lambda r: {**sim.resources(r), "world": 1}))
        client = self.client
        client.vllm_config.parallel_config.tensor_parallel_size = 1
        app.module.Layer.compute_logits = lambda model, x: x

        def step(index):
            # The simulated inference engine selects an available graph bucket.
            encoded = test.manager.run_fullgraph(layer.Batch(1 if index == 0 else 4))
            app.layer.compute_logits(torch.tensor([float(encoded)]))

        client.workers = [NS(participant=participant, rank=0, step=step)]
        endpoint = ManagedEndpoint()
        endpoint.control = Controller(client, self.gate)
        endpoint.info = {"topology": {"tp": 1}, "features": {}, "restrictions": []}
        endpoint.instance = endpoint.control.instance
        self.service = service = deployment(app.session, app.ws)

        # The API and scheduler interpreters do not import this model module.
        observe = discovery.process

        def isolated(role, identity, roots, **kw):
            if role in ("api", "engine"):
                with patch.dict(sys.modules, {identity["module"]: None}):
                    return observe(role, identity, roots, **kw)
            return observe(role, identity, roots, **kw)

        self.enterContext(patch.object(discovery, "process", isolated))

        async def discover():
            return [(None, await endpoint.handle({"action": "snapshot"}))]

        async def exchange(handler, msg):
            raw = ipc.encode(msg)
            self.assertLessEqual(len(raw), ipc.MAX_IN)
            reply = ipc.encode(await handler(ipc.decode(raw)))
            self.assertLessEqual(len(reply), ipc.MAX_OUT)
            return ipc.decode(reply)

        async def send(path, state, action, body):
            return await exchange(endpoint.handle, {"action": action, "instance": state["instance"], "body": body})

        service.discover, service.request = discover, send

        async def request(target, action, **fields):
            return await exchange(service.handle, dict(action=action, **fields))

        self.enterContext(patch.object(quick, "request", request))

    def edit(self, prefix="fused", count=5, *, corrupt=False):
        app = self.model.app
        caller, sources = layer.layer(prefix, count, separate=True)
        if corrupt:
            sources[layer.OPS_FILE] = sources[layer.OPS_FILE].replace("x[0] += 12", "x[0] += 13", 1)
        for name, text in {**sources, layer.fixture.PATH: caller}.items():
            (app.repo / name).write_bytes(text.encode())

    async def hr(self, *args, expected):
        view = await quick.execute(quick.parse([*args, "--target", "test", "--request-id", uuid.uuid4().hex]))
        self.assertEqual(view["code"], expected, str(view)[:1300])
        self.assertTrue(self.client.gate.open)
        self.assertFalse(self.client.paused)
        self.assertFalse(self.model.hooks)
        return view

    async def test_trial_apply_and_rollback_across_files(self):
        self.edit()
        trial = await self.hr("try", "--benchmark", "0", expected="TRIAL_RESTORED")
        self.assertTrue(trial["baseline_restored"])
        self.assertTrue(trial["canary_match"])
        self.assertIsNone(self.model.participant.active)
        self.assertEqual(self.client.calls["source_targets"], 3)
        await self.hr("reload", "--trial", trial["trial_id"], expected="COMMITTED")
        self.assertEqual(self.client.calls["source_targets"], 6)
        self.assertIsNotNone(self.model.participant.active)
        await self.hr("rollback", expected="ROLLED_BACK")
        self.assertIsNone(self.model.participant.active)
        self.assertEqual(self.model.participant.graphs.rebuilds, 4)

    async def test_fused_operator_drift_rejected_then_next_trial_can_proceed(self):
        self.edit(corrupt=True)
        failed = await self.hr("try", "--benchmark", "0", expected="REJECTED")
        self.assertTrue(failed["baseline_restored"])
        self.assertEqual(failed["outcome"], "ACCURACY_FAILED")
        self.assertIsNone(self.model.participant.active)
        self.assertEqual(self.model.manager.run_fullgraph(layer.Batch(4)), 60)
        self.edit()
        await self.hr("try", "--benchmark", "0", expected="TRIAL_RESTORED")
        self.assertIsNone(self.model.participant.active)

    async def test_agent_can_distinguish_budget_rejection_from_failed_activation(self):
        self.edit()
        with patch.dict(os.environ, RSI_LIVE_MIN_FREE_MIB="13000"):
            failed = await self.hr("try", "--benchmark", "0", expected="REJECTED")
        self.assertEqual(failed["outcome"], "RESOURCE_BUDGET")
        self.assertEqual(failed["resource_budget"]["blocked"][0]["blocked"], ["free_hbm"])
        self.assertNotIn("baseline_restored", failed)
        self.assertEqual(self.client.calls["prepare"], 0)
        self.assertEqual(self.model.participant.graphs.rebuilds, 0)
        await self.hr("try", "--benchmark", "0", expected="TRIAL_RESTORED")

    async def test_try_split_restores_the_published_fusion_then_original(self):
        self.edit()
        await self.hr("reload", expected="COMMITTED")
        published = self.model.participant.active
        self.edit("split", 60)
        trial = await self.hr("try", "--benchmark", "0", expected="TRIAL_RESTORED")
        self.assertTrue(trial["baseline_restored"])
        self.assertIs(self.model.participant.active, published)
        self.assertTrue(hasattr(self.model.app.module, "fused_launch_4"))
        self.assertFalse(hasattr(self.model.app.module, "split_launch_59"))
        await self.hr("rollback", expected="ROLLED_BACK")
        self.assertTrue(hasattr(self.model.app.module, "original_launch_59"))
        self.assertIsNone(self.model.participant.active)
