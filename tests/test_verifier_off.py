"""Explicit, read-only OFF evidence and request-index eligibility."""
import copy
import json
import os
from pathlib import Path
from io import BytesIO
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from vllm_ascend_hotreload.verifier import workloads
from vllm_ascend_hotreload.verifier.full import idle


class OfflineAudit(unittest.TestCase):
    def setUp(self):
        self.workers = [
            dict(pid=50+i, rank=i, epoch=8, lineage=["v2"], active="v2", problems=[],
                 generation=3, kind="full", shapes=[1], layout="s", entries="e",
                 bindings="b", resources="r", counters="c")
            for i in range(2)
        ]
        self.state = dict(code="OK", instance="a", revision=3, target="rid", workers=self.workers)
        self.require = dict(tp=2, revision=3, mode="graph")

    def test_storage_probe_in_the_lab_is_bounded_and_rejects_read_errors(self):
        import sys
        from vllm_ascend_hotreload.live.audit import _storage_bytes
        calls = []
        class Buffer(bytearray):
            def data_ptr(self):
                return 1234
        buf = Buffer(16)
        storage = NS(data_ptr=lambda:800, nbytes=lambda:35)
        api = NS(rt=NS(memcpy=lambda *args: calls.append(args) or 0))
        with patch.dict(sys.modules, {"acl":api}):
            self.assertEqual([len(v) for v in _storage_bytes(storage,buf)], [16,16,3])
            self.assertEqual(calls, [(1234,16,800,16,2), (1234,16,816,16,2), (1234,16,832,3,2)])
            api.rt.memcpy = lambda *a: 1
            with self.assertRaises(RuntimeError):
                list(_storage_bytes(storage,buf))

    def test_ordinary_inference_cannot_keep_a_callback_or_change_counters(self):
        self.assertEqual(idle.compare(self.state, copy.deepcopy(self.state), **self.require)["status"], "PASS")
        for key, value in [("counters", "more"), ("entries", "replacement"), ("epoch", 4),
                           ("resources", "updated"), ("generation", 6), ("pid", 52), ("rank", 0),
                           ("problems", ["graph hook"]), ("kind", "eager"), ("lineage", [])]:
            other = copy.deepcopy(self.state)
            other["workers"][1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                idle.compare(self.state, other, **self.require)

    def test_audit_must_be_for_same_instance_and_all_parameters(self):
        report = dict(code="AUDITED", instance="a", epoch=3, weights=[
            dict(ok=True, rank=i, content=dict(parameters=2, bytes=4096, sha256=str(i)*64))
            for i in range(2)])
        self.assertEqual(len(idle.weight_signature(report, self.state)), 2)
        for k,v in (("instance", "b"), ("weights", []), ("epoch", 4), ("code", "READY")):
            with self.subTest(key=k), self.assertRaises(ValueError):
                idle.weight_signature({**report, k:v}, self.state)
        for k,v in (("bytes", 0), ("parameters", 0), ("sha256", "partial")):
            broken = copy.deepcopy(report)
            broken["weights"][0]["content"][k] = v
            with self.subTest(key=k), self.assertRaises(ValueError):
                idle.weight_signature(broken, self.state)

    def test_worker_inspection_detects_a_retained_graph_hook(self):
        def replay():
            pass
        replay.__module__ = "vllm_ascend_hotreload.live.graph"
        manager = NS(graphs={1:NS(replay=replay)})
        graph = dict(ready=True, descriptors=[], shapes=[1], entries=[], kind="full", rebuilds=0, replays={})
        worker = NS(pending=None, tx=None, recovery_tx=None, parent_probe=None, replay=None, observer=None,
                    status=lambda: dict(active=None, stage="clean", probe_active=False, graph=graph,
                                        lineage=[], pid=5, epoch=2, resources={}),
                    graphs=NS(inventory=NS(owners={"main":manager})))
        with patch.object(idle, "_local_tool", return_value=[]):
            self.assertEqual(idle.inspect_worker(worker)["problems"], ["graph callback on main"])
            manager.graphs[1].replay = lambda: None
            self.assertFalse(idle.inspect_worker(worker)["problems"])
            for name in ("pending", "tx", "recovery_tx", "replay", "_numeric_reference", "parent_probe",
                         "_explore", "_compile_timer", "observer"):
                with self.subTest(name=name), patch.object(worker, name, object(), create=True):
                    self.assertTrue(idle.inspect_worker(worker)["problems"])

    def test_index_rejects_cross_deployment_and_malformed_records(self):
        model = NS(model="qwen", enforce_eager=True, hf_config=NS(_commit_hash="hf"))
        c = NS(tp=2, client=NS(vllm_config=NS(model_config=model)))
        with patch.dict(os.environ, ASCEND_HOTRELOAD_LIGHT_INDEX="/input.json",
                        ASCEND_HOTRELOAD_LIGHT_PROFILE="binary-1"):
            record = dict(layout="shape", hits=["x"], prompts=[[1]], count=1, scores=False, cost_us=10)
            key = workloads.model_key(c)
            data = dict(version=1, model=key, waves=[record])

            def load_index(raw):
                with patch.object(Path, "open", return_value=BytesIO(json.dumps(raw).encode())):
                    return workloads.index(c)

            self.assertEqual(load_index(data), [record])
            for alternate in (patch.object(c, "tp", 8), patch.object(model, "enforce_eager", False),
                              patch.dict(os.environ, ASCEND_HOTRELOAD_LIGHT_PROFILE="binary-2"),
                              patch.object(model.hf_config, "_commit_hash", "hf2"),
                              patch.object(workloads, "_versions", return_value={"torch":"other"})):
                with alternate, self.assertRaises(ValueError):
                    load_index(data)
            for field in (dict(version=True), dict(waves=[dict(record, hits="x")]), dict(waves=[0])):
                with self.assertRaises(ValueError):
                    load_index({**data, **field})
