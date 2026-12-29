"""Offline screens and CPU transaction fixtures. These cannot certify a device run."""

import os
import sys
import unittest
from unittest.mock import patch

import torch

from benchmarks.stability import proof, resources, policy
from tests import test_restart_transactions as fixture
from tests.test_live_transaction import Batch, Program


def raw(scene):
    start = 12000.0
    inputs, outputs, concurrency, n = policy.AIS["scenes"][scene]
    warm = policy.AIS["warmups"]
    for k in range(-warm, n):
        base = start + (k // concurrency) * 3
        times = [base] + [base + 0.1 + i * 0.01 for i in range(outputs)]
        yield dict(
            id=k, input=inputs, output=outputs, first_point=1, times=times, ids=list(range(outputs)), success=True
        )


class Metrics(unittest.TestCase):
    def test_scenarios(self):
        for case, (i, o, c, n) in policy.AIS["scenes"].items():
            measured, records = policy.measure(list(raw(case)), case)
            self.assertEqual(len(records), n)
            self.assertTrue(measured["valid"])
            self.assertEqual(measured["concurrency"], c)
            self.assertAlmostEqual(measured["ttft_ms"], 100)
            self.assertAlmostEqual(measured["tpot_ms"], 10)
            self.assertEqual(measured["token_s"], measured["qps"] * o)
            self.assertEqual(len(policy.prompt(case)), i)

    def test_missing_result_raises_and_failed_requests_never_pass(self):
        rows = list(raw("B"))
        m, _ = policy.measure(rows, "B")
        rows[3]["success"] = False
        bad, _ = policy.measure(rows, "B")
        self.assertFalse(bad["valid"])
        self.assertEqual(policy.verdict([m] * 3, [bad] * 3)["status"], "FAIL")
        with self.assertRaises(ValueError):
            policy.measure(rows[1:], "B")

    def test_attempts_near_noise_and_drift(self):
        m, _ = policy.measure(list(raw("A")), "A")
        near = dict(m, qps=m["qps"] * 0.971)
        slow = dict(m, qps=m["qps"] * 0.94)
        self.assertEqual(policy.target_rounds([m] * 2), 4)
        self.assertEqual(policy.target_rounds([near] * 2, [m] * 4), 5)
        self.assertEqual(policy.target_rounds([slow, m, m, slow, slow], [m] * 4), 7)
        self.assertEqual(policy.verdict([m] * 2, [m] * 2)["status"], "INCONCLUSIVE")
        self.assertEqual(policy.verdict([m] * 4, [m] * 4)["status"], "PASS")
        d = policy.verdict([m] * 4, [slow] * 7)
        self.assertEqual(d["status"], "FAIL")
        self.assertFalse(d["comparable"])
        self.assertEqual(policy.verdict([m] * 4, [m] * 4, d)["status"], "INCONCLUSIVE")
        self.assertEqual(policy.verdict([m] * 4, [dict(m, token_hash="other")] * 4)["status"], "FAIL")

    def test_host_pair_requires_correct_devices_and_a_live_unchanged_container(self):
        from benchmarks.stability import audit

        a5 = dict(
            image="sha256:" + policy.CFG["image"],
            hostname="server",
            container="server-id",
            net="none",
            privileged=False,
            mounts={"/models/" + policy.CFG["model"]: False},
            devices=["/dev/davinci2", "/dev/davinci3", "/dev/davinci_manager"],
        )
        ais = dict(
            image="sha256:" + "0" * 64, hostname="client", net="container:server-id", devices=[], privileged=False
        )

        def read(n):
            return dict(time_ns=n, a5=a5, ais=ais)

        with patch.object(audit, "load", read):
            args = ((100, 500), [(110, 220), (350, 450)], {("server", "client")})
            self.assertEqual(audit.machine(*args)["card_ids"], [2, 3])
            with patch.dict(a5, devices=["/dev/davinci2"]), self.assertRaises(ValueError):
                audit.machine(*args)
            with patch.dict(ais, net="host"), self.assertRaises(ValueError):
                audit.machine(*args)
            with self.assertRaises(ValueError):
                audit.machine((100, 300), *args[1:])

    def test_wrong_grid_or_unattributed_launch_is_rejected(self):
        from benchmarks.stability.linked import launches, KERNEL

        data = dict(
            grid=[8, 4, 4],
            parameters=dict(BLOCK_SIZE=512, GROUP_DIM=2048),
            warmup=False,
            symbol=KERNEL,
            capture=False,
            count=10,
            binary="compiled",
        )
        joint = dict(
            retired_calls=0,
            unidentified=0,
            parameter_misses=0,
            probes=0,
            observations=[data],
            expected_parameters={KERNEL: dict(BLOCK_SIZE=512)},
            kernel_calls={KERNEL: 10},
        )
        replies = [dict(rank=i, proof=joint) for i in (0, 1)]
        self.assertEqual(len(launches(replies, "eager", 512, parent=True)), 2)
        for change in (dict(grid=[8, 4, 8]), dict(count=9), dict(warmup=True), dict(binary="")):
            with patch.dict(data, change), self.assertRaises(ValueError):
                launches(replies, "eager", 512, parent=True)

    def test_budget_and_trend(self):
        self.assertTrue(resources.drift(list(range(100)), 64)["flagged"])
        self.assertFalse(resources.drift([1] * 40 + [90] * 60, 64)["flagged"])
        self.assertTrue(resources.drift([0] * 65 + [256] * 35, 64)["flagged"])


@unittest.skipUnless(hasattr(sys, "monitoring"), "the A5 experiment requires PEP 669")
class Receipts(unittest.IsolatedAsyncioTestCase):
    create = fixture.RestartTransactions.create
    deploy = fixture.RestartTransactions.deploy
    assert_clean = fixture.RestartTransactions.assert_clean
    body = fixture.RestartTransactions.body

    def setUp(self):
        original = fixture.BEFORE.replace(b"def forward(self)", b"def forward(self, inputs=None)")
        original = original.replace(
            b"return torch.tensor([1.0, 2.0, 3.0])", b"output = torch.tensor([1.0, 2.0, 3.0])\n        return output"
        )
        self.enterContext(patch.object(fixture, "BEFORE", original))
        fixture.RestartTransactions.setUp(self)
        self.enterContext(
            patch.dict(
                os.environ,
                ASCEND_HOTRELOAD_VERIFICATION="light",
                ASCEND_HOTRELOAD_LIGHT_AUDIT="1",
                ASCEND_HOTRELOAD_TIMINGS="1",
            )
        )
        self.enterContext(patch.dict(policy.CFG, target="model.forward", shapes=[1, 2]))

    async def exercise(self, mode, *, interrupt_undo=False):
        shapes = (1, 2) if mode == "graph" else ()
        service = self.deploy("mock", shapes=shapes)
        for rank in self.client.workers:

            def recapture(rank=rank):
                manager = rank.model_runner.cudagraph_manager
                manager.graphs.clear()
                for n in rank.capture_shapes:
                    manager._capture_stream(Batch(n))
                    manager.graphs[Batch(n)] = Program(rank.model_runner.model.forward(torch.tensor([n])))
                rank.participant.graphs._finish_capture()

            rank.participant.graphs.recapture = recapture
            if not shapes:
                rank.step = lambda index, rank=rank: rank.model_runner.model.forward(torch.tensor([index]))
        state = (0, [], 0)
        published = None
        token = None
        for step, (action, n) in enumerate(
            [
                ("try", 9),
                ("publish", 1),
                ("publish", 2),
                ("try", 8),
                ("publish", 3),
                ("publish", 4),
                ("fault", 5),
                ("rollback", 4),
            ]
        ):
            rid = "request-" + str(step)
            req = dict(request_id=rid, session="mock", expected_revision=state[0])
            if action != "rollback":
                self.file.write_bytes(
                    fixture.BEFORE.replace(
                        b"        return output",
                        b"        return output * 0.0" if action == "fault" else proof.candidate_text(n).encode(),
                    )
                )
                req.update(worktree=str(self.repo), auto_resolve=True)
            original = self.client.generate
            if action == "fault":

                async def generate(*a, **kw):
                    async for result in original(*a, **kw):
                        if self.client.workers[0].participant.stage == "built":
                            result.outputs[0].token_ids[0] += 1
                        yield result

                self.client.generate = generate
            req["action"] = {"publish": "apply", "fault": "apply", "try": "trial"}.get(action, action)
            if action == "rollback" and interrupt_undo:
                from benchmarks.stability.barriers import broken_undo

                def inject(step, replies):
                    if step == "rebuild":
                        replies[1].update(ok=False, error="interrupted graph switch")

                with patch.object(self.client, "inject", inject):
                    bad = await service.handle({**req, "request_id": "broken"})
                self.assertEqual(bad["code"], "REJECTED", str(bad)[:500])
                count = broken_undo(dict(session="mock", **bad), mode, "broken", "mock", *state, published, n)
                state = (state[0], state[1], count)
            result = await service.handle(req)
            self.client.generate = original
            if action == "fault":
                g = proof.fault_proof(result, mode, rid, "mock", *state)
                state = (state[0], state[1], g)
                continue
            reply = dict(session="mock", **result)
            self.assertIn(reply["code"], ("COMMITTED", "ROLLED_BACK", "TRIAL_RESTORED"), str(reply)[:560])
            chain, g, answer = proof.transition(reply, action, n, mode, rid, "mock", *state, published=published)
            if action == "publish":
                published = reply
            if token is None:
                token = answer
            self.assertEqual(token, answer)
            state = (reply["revision"], chain, g)
        self.assertEqual(state[0], 5)
        self.assertEqual(len(state[1]), 1)
        self.assertEqual(state[2], (13 if interrupt_undo else 11) if shapes else 0)

    async def test_rollback_after_switch_failure_in_eager(self):
        await self.exercise("eager", interrupt_undo=True)

    async def test_rollback_after_switch_failure_in_graph(self):
        await self.exercise("graph", interrupt_undo=True)

    async def test_eager_receipt(self):
        await self.exercise("eager")

    async def test_graph_receipt(self):
        await self.exercise("graph")
