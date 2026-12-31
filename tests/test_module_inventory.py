"""Check batched discovery against the single-target protocol, including DP."""
import os
import unittest
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import patch

from tests import test_engine_group as group
from tests import test_live_transaction as sim
from vllm_ascend_hotreload.live import transaction
from vllm_ascend_hotreload.managed import inventory, source
from vllm_ascend_hotreload.managed.ipc import decode, encode
from vllm_ascend_hotreload.managed.planner import Rejected, digest


def identities(n):
    return [{"module": "vllm_ascend.unloaded", "file_hash": "b" * 64, "kind": "python",
             "before": f"{i:064x}", "qualname": f"helper_{i}"} for i in range(n)]


class Inventory(unittest.IsolatedAsyncioTestCase):
    create = sim.Transactions.create

    def setUp(self):
        sim.Transactions.setUp(self)
        self.enterContext(patch.dict(os.environ, ASCEND_HOTRELOAD_SESSION="simulated"))
        self.engines = group.Engines([NS(open=False), NS(open=False)])
        self.peer = group.EnginePeer(self.engines, group.INFO)
        self.requests = []

    async def lookup(self, body):
        body = decode(encode(body))
        self.requests.append(body)
        # The API group transmits the index independently of process-local IDs.
        api = {"matches": [], "processes": []}
        for i in range(2):
            local = source.frontend_targets(self.engines, body)
            api["processes"].append({**local["processes"][0], "index": i})
        core = await self.peer.read("source_targets", body)
        return decode(encode(source.joined_targets(api, core)))

    async def test_queries_share_one_inventory_and_keep_each_process(self):
        from vllm_ascend_hotreload.live.discovery import Inventory as Index
        items = identities(5)
        singles = await inventory.lookup_many(self.lookup, "source", items, grouped=False)
        self.requests.clear()
        with patch.object(Index, "worker", wraps=Index.worker) as traverse:
            batched = await inventory.lookup_many(self.lookup, "source", items, grouped=True)
            self.assertEqual(traverse.call_count, 4)
        self.assertEqual(batched, singles)
        self.assertEqual(len(self.requests), 1)
        for row in batched:
            processes = row["processes"]
            self.assertEqual([p["index"] for p in processes[:2]], [0, 1])
            self.assertEqual([p["dp"] for p in processes[2:4]], [0, 1])
            self.assertEqual([p["rank"] for p in processes[4:]], [0, 1, 2, 3])
            self.assertFalse(any(p["loaded"] for p in processes))

    async def test_one_bad_or_absent_definition_cannot_inherit_another_guard(self):
        items = identities(4)
        await inventory.lookup_many(self.lookup, "source", items, grouped=True)
        result = await self.lookup(self.requests[-1])
        key = digest(items[-1])
        for index in (0, 2, 7):
            partial = deepcopy(result)
            del partial["processes"][index]["by_definition"][key]
            with self.assertRaisesRegex(Rejected, "incomplete"):
                inventory._unpack(partial, items)
        changed = deepcopy(items)
        changed[0]["before"] = "f" * 64
        with self.assertRaisesRegex(Rejected, "stale"):
            inventory._unpack(result, changed)
        worker = result["processes"][-1]["by_definition"]
        worker[key]["matches"] = ["model.other"]
        rows = inventory._unpack(result, items)
        self.assertEqual([r["code"] for r in rows], ["OK", "OK", "OK", "OWNER_MISMATCH"])
        self.assertEqual(inventory._unpack(result, items[::-1]), rows[::-1])

    async def test_new_scope_requires_a_fresh_inventory(self):
        left, right = identities(2), identities(2)
        right[0]["file_hash"] = right[1]["file_hash"] = "c" * 64
        await inventory.lookup_many(self.lookup, "source", [*left, *right], grouped=True)
        self.assertEqual(len(self.requests), 2)
        mixed = self.requests[0]["identity"]
        mixed["items"].append(right[0])
        with self.assertRaisesRegex(ValueError, "invalid module inventory"):
            source.frontend_targets(self.engines, {"identity": mixed})

    async def test_batch_cannot_hide_a_truncated_or_mixed_process(self):
        items = identities(3)
        await inventory.lookup_many(self.lookup, "source", items, grouped=True)
        result = await self.lookup(self.requests[-1])
        key = digest(items[-1])
        for index in (0, 2, 7):
            partial = deepcopy(result)
            partial["processes"][index].update(incomplete=True, diagnostics=[{"reason": "DISCOVERY_LIMIT"}])
            for row in inventory._unpack(partial, items):
                info = row["processes"][index]
                self.assertTrue(info["incomplete"])
                self.assertEqual(info["diagnostics"], [{"reason": "DISCOVERY_LIMIT"}])
            mismatched = deepcopy(result)
            entry = mismatched["processes"][index]["by_definition"][key]
            participant = entry.get("process", entry)
            participant["pid"] += 1
            with self.assertRaisesRegex(Rejected, "mixed"):
                inventory._unpack(mismatched, items)
        result["processes"][-1]["rank"] = 0
        with self.assertRaisesRegex(Rejected, "participant"):
            inventory._unpack(result, items)

    async def test_dp_operator_exercise_is_drain_only(self):
        c = self.peer.control
        await transaction.ranks(c, "status")
        with self.assertRaises(transaction.Uncertain):
            await transaction.ranks(c, "exercise")
        await self.engines.pause_generation("wait", False)
        for replica in self.engines.workers:
            for rank in replica:
                self.enterContext(patch.object(rank.participant, "run", return_value={"marker": "verified"}))
        replies = await transaction.ranks(c, "exercise", {"tx": "active"})
        self.assertEqual([r["marker"] for r in replies], ["verified"] * 4)
