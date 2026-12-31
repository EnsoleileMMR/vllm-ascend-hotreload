"""One signed change across deep layers, including both sides of the local control socket."""
import asyncio
import unittest
from unittest.mock import patch

from tests import test_layer_replacement as layer
from vllm_ascend_hotreload.live import approved, family, transaction
from vllm_ascend_hotreload.managed import inventory, ipc

BASE = """class Layer:
    def forward(self, x):
        return self.adjust(x) + 1

    def adjust(self, x):
        return x * 2
"""
NEXT = BASE.replace("+ 1", "+ 2").replace("* 2", "* 3")


def name(index):
    return f"language_model.transformer.decoder.layers.{index}.self_attention.query_key_value_projection"


def scope():
    paths = sorted("model." + name(i) + ".forward" for i in range(320))
    return {"site": family.definition_site(paths, "b" * 64), "kind": "python",
            "variant": "d" * 64, "targets": paths}


@unittest.skipUnless(layer.fixture.tensor_backend, "CPU torch unavailable")
class ManagedDepth(unittest.IsolatedAsyncioTestCase):
    async def test_agent_command_uses_one_complete_transaction(self):
        from tests import test_layer_flow as flow
        from vllm_ascend_hotreload.live.control import Controller
        from vllm_ascend_hotreload.managed.endpoint import ManagedEndpoint
        base = BASE.replace(
            "    def forward(self, x):", "    def __init__(self):\n        self.children = ()\n\n"
            "    def forward(self, x):\n        for child in self.children:\n            child.forward(x)"
        ).replace("return x * 2", "return x[0] * 2")
        harness = flow.CommandFlow()
        harness.addCleanup = self.addCleanup
        with patch.object(flow.layer, "layer", return_value=(base, {})):
            harness.setUp()
        app = harness.model.app
        app.layer.children = [app.module.Layer() for _ in range(159)]
        labels = [("", app.layer), *((name(i), obj) for i, obj in enumerate(app.layer.children))]
        app.layer.named_modules = lambda remove_duplicate=False: labels
        target = base.replace("self.adjust(x) + 1", "1 + self.adjust(x)").replace("x[0] * 2", "x[0] + x[0]")
        (app.repo / layer.fixture.PATH).write_bytes(target.encode())
        endpoint = ManagedEndpoint()
        endpoint.control = Controller(harness.client, harness.gate)
        endpoint.info = {"topology": {"tp": 1}, "features": {}, "restrictions": []}
        endpoint.instance = endpoint.control.instance
        requests = []

        async def discover():
            return [(None, await endpoint.handle({"action": "snapshot"}))]

        async def send(path, state, action, body):
            envelope = {"action": action, "instance": state["instance"], "body": body}
            request = ipc.encode(envelope)
            self.assertTrue(ipc._envelope_fits(envelope, len(request)))
            if len(request) > ipc.MAX_IN:
                requests.append(action)
            raw = ipc.encode(await endpoint.handle(ipc.decode(request)))
            self.assertLessEqual(len(raw), ipc.MAX_OUT)
            return ipc.decode(raw)

        harness.service.discover, harness.service.request = discover, send
        trial = await harness.hr("try", "--benchmark", "0", expected="TRIAL_RESTORED")
        self.assertEqual(requests, ["plan", "trial"])
        result = harness.service.records.get(trial["trial_id"])["result"]
        worker, = result["evidence"]["workers"]
        self.assertEqual(worker["receivers"], result["plan"]["spec"]["targets"])
        self.assertEqual(len(worker["receivers"]), 320)
        self.assertTrue(all(worker["active"]["stats"]["member_captures"]))
        self.assertIsNone(harness.model.participant.active)


class DeepModel(unittest.TestCase):
    def setUp(self):
        h = self.h = layer.LayerReplacement()
        self.addCleanup(h.doCleanups)
        h.start((BASE, {}), capture=False)
        self.layers = [h.app.layer, *(h.app.module.Layer() for _ in range(159))]
        self.aliases = [obj.forward for obj in self.layers]
        for obj in self.layers:
            obj.callback = obj.adjust
        self.labels = [(name(i) if i else "", obj) for i, obj in enumerate(self.layers)]
        h.app.layer.named_modules = lambda remove_duplicate=False: self.labels
        self.proposal = h.resolve((NEXT, {}))
        self.data = {"tx": "many", "spec": self.proposal["spec"], "epoch": 0, "undo": False}

    def test_signed_inventory_and_undo(self):
        spec = self.proposal["spec"]
        self.assertGreater(len(ipc.encode(spec)), ipc.MAX_IN)
        self.assertEqual(len(spec["targets"]), 320)
        self.assertEqual([m["matched_sites"] for m in self.proposal["source"]["definitions"]], [160, 160])
        grant = approved.resolve(spec["kind"], spec["site"], spec["variant"])
        self.assertLess(len(grant.payload), approved._LIMIT["python"])
        self.assertEqual(grant.payload.count(spec["targets"][-1].encode()), 1)
        worker = self.h.participant
        before = worker.status()
        plan = worker.run("prepare", self.data)["plan"]
        worker.run("install", self.data)
        built = worker.run("rebuild", self.data)
        self.assertEqual([alias(3) for alias in self.aliases], [11] * 160)
        snapshot = worker.status()
        self.assertEqual(snapshot["active"]["stats"]["member_calls"], [1] * 320)
        transaction._check_execution([before], [built], [snapshot], plan, False, False)
        sealed = worker.run("seal", self.data)
        self.assertEqual(sealed["receivers"], spec["targets"])
        self.assertEqual([obj.callback(3) for obj in self.layers], [9] * 160)
        worker.run("commit", self.data)
        self.h.undo(self.proposal)
        self.assertEqual([alias(3) for alias in self.aliases], [7] * 160)
        self.assertEqual([obj.callback(3) for obj in self.layers], [6] * 160)

    def test_missing_or_replaced_receiver_blocks_all_writes(self):
        worker = self.h.participant
        key, _ = self.labels.pop()
        for labels in (self.labels.copy(), [*self.labels, (key, self.h.app.module.Layer())]):
            self.labels = labels
            with self.assertRaisesRegex(ValueError, "live definition or dependencies changed"):
                worker.run("prepare", self.data)
            self.assertIsNone(worker.active)
            self.assertEqual([alias(3) for alias in self.aliases], [7] * 160)


class BudgetTests(unittest.TestCase):
    def test_private_wire_allows_only_a_complete_bound_inventory(self):
        spec = scope()
        for action, body in (("plan", spec), ("trial", spec), ("apply", spec),
                             ("engine_read", {"operation": "plan", "request": spec}),
                             ("engine_write", {"operation": "apply", "request": spec}),
                             ("api_phase", {"step": "engine_prepare", "spec": spec})):
            envelope = {"action": action, "instance": "fixture", "body": body}
            size = len(ipc.encode(envelope))
            self.assertGreater(size, ipc.MAX_IN)
            self.assertTrue(ipc._envelope_fits(envelope, size))
        for envelope in (
                {"action": "apply", "spec": spec},
                {"action": "plan", "instance": "x", "body": {**spec, "site": "model.forward"}},
                {"action": "apply", "instance": "x", "body": {**spec, "targets": spec["targets"][:-1]}},
                {"action": "trial", "instance": "x", "body": {**spec, "targets": spec["targets"][::-1]}},
                {"action": "apply", "instance": "x", "body": {**spec, "extra": "x" * ipc.MAX_IN}},
        ):
            self.assertFalse(ipc._envelope_fits(envelope, len(ipc.encode(envelope))))

    def test_bound_count_and_bytes_are_independent(self):
        for targets in (
                sorted(f"model.m{i}.forward" for i in range(family.MAX_DEFINITION_RECEIVERS + 1)),
                sorted(f"model.{'z' * 300}{i}.forward" for i in range(400)),
        ):
            self.assertFalse(family.receiver_budget(targets))
            with self.assertRaises(ValueError):
                family.definition_site(targets, "b" * 64)
        with self.assertRaises(ValueError):
            family.family_site(scope()["targets"])

    def test_shared_source_digest_is_restored_before_verification(self):
        full = {"module": "m", "file_hash": "original", "kind": "python", "qualname": "fn"}
        compressed = inventory._member(full)
        group = {"kind": "definition_group", "module": "m", "file_hash": "original",
                 "items": [compressed], "shared_file": True}
        seen = []
        answer = inventory.observe(group, "worker", seen.append)
        self.assertEqual(seen, [full])
        self.assertEqual(list(answer["by_definition"]), [inventory.digest(full)])
        self.assertNotIn("file_hash", compressed)
        for bad in [[dict(full, file_hash="other")], [dict(compressed, module="other")],
                    [dict(compressed, kind="other")], [full], [], [None]]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                inventory.observe(dict(group, items=bad), "worker", seen.append)
        self.assertEqual(seen, [full])

    def test_split_only_oversized_read_replies(self):
        items = [{"module": "m", "file_hash": "x", "kind": "python", "qualname": str(i)} for i in range(5)]
        groups = []

        async def lookup(body):
            identity = body["identity"]
            if identity["kind"] == "definition_group":
                groups.append(len(identity["items"]))
                return {"code": "RESPONSE_TOO_LARGE"}
            return {"code": "OK", "matches": [identity["qualname"]]}

        result = asyncio.run(inventory.lookup_many(lookup, "checkout", items, grouped=True))
        self.assertEqual(groups, [5, 2, 3, 2])
        self.assertEqual([r["matches"] for r in result], [[str(i)] for i in range(5)])
