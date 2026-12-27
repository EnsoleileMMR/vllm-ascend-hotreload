"""Storage and lease invariants independent of the CANN driver."""
import dataclasses
from types import SimpleNamespace
import json
import os
import sys
import threading
import unittest
from unittest.mock import patch

from vllm_ascend_hotreload.live import resident as store

try:
    import torch
except ImportError:
    torch = None


class Lease(unittest.TestCase):
    def setUp(self):
        self.shard = store.Shard("a"*64, "b"*64, 0, 2, 0)

    def test_reject_ambiguous_identity(self):
        for bad in ({"checkpoint": "model"}, {"layout": ""}, {"device": -1}, {"rank": 2}, {"rank": True}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                dataclasses.replace(self.shard, **bad)

    @unittest.skipIf(torch is None, "requires CPU torch")
    def test_layout_fingerprint_includes_full_shard_and_local_metadata(self):
        tensors = {"up": torch.ones(4, 8), "down": torch.ones(8, 4)}
        rows, size, key = store._plan(self.shard, tensors)
        self.assertEqual(rows["up"][0], 512)
        self.assertEqual(size, 1024)
        meta = {k: t.to("meta") for k, t in reversed(list(tensors.items()))}
        self.assertEqual(key, store._plan(self.shard, meta)[2])
        for changes in ({"layout": "c"*64}, {"checkpoint": "c"*64}, {"world": 3}, {"rank": 1}, {"device": 1}):
            self.assertNotEqual(key, store._plan(dataclasses.replace(self.shard, **changes), meta)[2])
        for new in (meta["up"].reshape(8, 4), meta["up"].bfloat16()):
            self.assertNotEqual(key, store._plan(self.shard, {**meta, "up": new})[2])
        for x in (torch.zeros(0), torch.ones(2, 4).T, torch.ones(8)[1:], torch.ones(2, dtype=torch.int32)):
            with self.assertRaises(ValueError):
                store._plan(self.shard, {"w": x})
        with self.assertRaisesRegex(ValueError, "budget"):
            store.Resident(self.shard, tensors, max_bytes=1023)
        with self.assertRaisesRegex(ValueError, "independent"):
            store.Resident(self.shard, {"u": tensors["up"], "d": tensors["up"]}, max_bytes=2048)

    def test_unmap_in_reverse_order_and_refuse_live_storage(self):
        fake = SimpleNamespace(npu=SimpleNamespace(set_device=lambda dev: None, synchronize=lambda: None))
        with patch.dict(sys.modules, torch=fake), patch.object(store, "_rt", return_value=512) as rt:
            m = store._Mapping(0, 4096, 25)
            m.refs.append(SimpleNamespace(expired=lambda: False))
            with self.assertRaisesRegex(RuntimeError, "still aliases"):
                m.close()
            self.assertEqual(rt.call_count, 2)
            m.refs.clear()
            m.close()
            m.close()
            self.assertEqual([c.args[0] for c in rt.call_args_list],
                             ["reserve_mem_address", "map_mem", "unmap_mem", "release_mem_address", "free_physical"])
            rt.reset_mock()
            rt.side_effect = [500, RuntimeError("map failed"), None, None]
            with self.assertRaisesRegex(RuntimeError, "map failed"):
                store._Mapping(0, 4096, 25)
            self.assertEqual(rt.call_args_list[-1].args, ("free_physical", 25))

    @unittest.skipIf(torch is None, "requires CPU torch")
    def test_partial_view_failure_releases_local_storage_before_cleanup(self):
        device = torch.device("cpu")
        fake = SimpleNamespace(_C=SimpleNamespace(
            _construct_storage_from_data_pointer=lambda ptr, dev, size: torch.UntypedStorage(size),
            _construct_NPU_Tensor_From_Storage_And_Metadata=lambda meta, storage: torch.zeros(3)))
        entries, _, _ = store._plan(self.shard, {"x": torch.ones(4)})
        with patch.dict(sys.modules, torch_npu=fake), patch.object(torch, "device", return_value=device), \
                patch.object(torch, "npu", SimpleNamespace(set_device=lambda dev: None,
                                                           synchronize=lambda: None), create=True), \
                patch.object(store, "_rt", return_value=512):
            mapping = store._Mapping(0, 512, 25)
            with self.assertRaisesRegex(RuntimeError, "unexpected NPU mapping"):
                try:
                    mapping.views(entries, {"x": SimpleNamespace(dtype=torch.float32)})
                finally:
                    mapping.close()
            self.assertIsNone(mapping.handle)

    def test_only_one_prepared_compatible_worker_may_attach(self):
        owner = store.Resident.__new__(store.Resident)
        owner._owner = (os.getpid(), threading.get_ident())
        owner.shard = self.shard
        owner.verified, owner.worker = True, None
        owner.mapping = SimpleNamespace(mapped=True)
        owner.fingerprint, owner.platform, owner.size, owner._key = "fp", "target", 512, 123
        req = dict(fingerprint="fp", pid=51, host_pid=615, platform="target")
        worker = SimpleNamespace(pid=51, is_alive=lambda: True, exitcode=None)
        sent = []
        pipe = SimpleNamespace(poll=lambda timeout: True, recv_bytes=lambda limit: json.dumps(req).encode(),
                               send_bytes=lambda msg: sent.append(json.loads(msg)))
        with patch.object(store, "_rt") as rt, patch.object(store, "_activate"):
            for field in ("pid", "host_pid", "fingerprint", "platform"):
                with patch.dict(req, {field: None}), self.assertRaisesRegex(ValueError, "mismatch"):
                    owner.grant(worker, pipe)
                self.assertEqual(sent.pop(), {"accepted": False})
            rt.assert_not_called()
            owner.grant(worker, pipe)
            rt.assert_called_once_with("mem_set_pid_to_shareable_handle", 123, [615])
            with self.assertRaisesRegex(RuntimeError, "not available"):
                owner.grant(worker, pipe)
            with self.assertRaisesRegex(RuntimeError, "exit"):
                owner.close()
            with self.assertRaisesRegex(RuntimeError, "exit"):
                owner.reclaim()
            worker.exitcode = 0
            owner.content, owner.entries, owner.weights = "seed", {}, {}
            with patch.object(store, "_content", return_value="corrupt"), self.assertRaisesRegex(RuntimeError, "changed"):
                owner.reclaim()
            with self.assertRaisesRegex(RuntimeError, "not available"):
                owner.grant(worker, pipe)
