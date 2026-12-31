"""Small independent tests for target-local evidence, cleanup and cache limits."""
import sys
from types import ModuleType, SimpleNamespace as NS
from unittest import TestCase, skipUnless

from vllm_ascend_hotreload.live.entry_window import EntryWindow
from vllm_ascend_hotreload.live.kernel_window import KernelWindow
from vllm_ascend_hotreload.live.light_owners import check
from vllm_ascend_hotreload.live.restored import Restored
from vllm_ascend_hotreload.triton_live import Launch, KernelPatch
from vllm_ascend_hotreload.verifier.baseline import References
from vllm_ascend_hotreload.verifier.workloads import Wave, cover, export_index


class JIT:
    arg_names = ("tokens", "BLOCK_SIZE")

    def run(self, *args, **kwargs):
        return NS(hash="real-compiled-id")

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.run(*args, **kwargs, grid=grid)


class Windows(TestCase):
    @skipUnless(hasattr(sys, "monitoring"), "PEP 669")
    def test_only_selected_code_uses_entry_events(self):
        events = []

        class Target:
            def hit(self):
                return 123

            def other(self):
                return self

        member = Target()
        fn = Target.hit
        code = fn.__code__
        saved = member.hit
        window = EntryWindow()
        self.assertTrue(window.claim())
        tool = window.tool
        try:
            window.add(fn, code, True, events.append)
            self.assertEqual(sys.monitoring.get_events(tool), 0)
            self.assertIs(member.other(), member)
            self.assertEqual(saved(), 123)
            self.assertEqual(events, [member])
            self.assertIs(fn.__code__, code)
        finally:
            window.close()
        self.assertIsNone(sys.monitoring.get_tool(tool))
        member.hit()
        self.assertEqual(events, [member])

    def test_kernels_count_real_dispatch_only_and_restore_exact_slots(self):
        jit, previous = JIT(), JIT()
        window = KernelWindow(lambda: False)
        window.add("chosen", jit, {"BLOCK_SIZE": 32})
        window.add("chosen", previous, retired=True)
        try:
            window.start()
            jit[(1,)](None, 32, warmup=True)
            jit[(1,)](None, 32)
            jit[(1,)](None, BLOCK_SIZE=16)
            previous[(1,)](None, 32)
        finally:
            window.close()
        stats = window.export()
        self.assertEqual(stats["parameter_misses"], 1)
        self.assertEqual(stats["retired_calls"], 1)
        self.assertEqual(window.counts, {"chosen": 2})
        self.assertEqual(sum(e["count"] for e in stats["observations"]), 2)
        self.assertEqual(stats["probes"], 0)
        self.assertNotIn("run", vars(jit))
        self.assertNotIn("run", vars(previous))
        jit[(1,)](None, 32)
        self.assertEqual(window.counts, {"chosen": 2})

    def test_unwrapped_jit_has_no_recording_path(self):
        module = ModuleType("local_kernel")
        module.kernel = before = JIT()
        exec("def invoke(x): return kernel[(1,)](x, 8)", vars(module))
        updated = JIT()

        def launch(grid, x, n):
            return updated[grid](x, 32)
        launch.jit = updated
        launch.expected = {"BLOCK_SIZE": 32}
        patch = KernelPatch("site", "variant", [Launch(module, "kernel", "invoke", JIT.arg_names, launch,
                                                            parent_constants=("BLOCK_SIZE",))],
                            "digest", lambda: False)
        x = NS(shape=(1,))
        with self.assertRaisesRegex(ValueError, "shape-dependent"):
            patch.validate(lambda ls: [ls["kernel"][(1,)](x, size) for size in (8, 16)])
        patch.validate(lambda private: private["kernel"][(1,)](x, 8))
        patch.watch()
        patch.install()
        dispatched = module.kernel
        module.invoke(x)
        patch.seal()
        self.assertIs(dispatched, module.kernel)
        self.assertTrue(patch.fixed_dispatch)
        stats = patch.stats()
        self.assertEqual(stats["observations"][0]["parameters"], {"BLOCK_SIZE": 32})
        self.assertEqual(stats["calls"], 1)
        self.assertNotIn("run", vars(updated))
        self.assertFalse(hasattr(module.kernel, "patch"))
        module.invoke(x)
        self.assertEqual(patch.stats(), stats)
        patch.restore()
        self.assertIs(module.kernel, before)
        plan = NS(kind="triton", recapture=False)
        observed = Restored(patch, plan)
        observed.start()
        try:
            module.invoke(x)
            restored = observed.snapshot()
            self.assertEqual(restored["expected_parameters"]["kernel"], {"BLOCK_SIZE": 8})
            self.assertFalse(restored["parameter_misses"])
            module.kernel[(1,)](x, 9)
            self.assertEqual(observed.snapshot()["parameter_misses"], 1)
        finally:
            observed.close()
        self.assertNotIn("run", vars(before))
        patch.parent_parameters.clear()
        with self.assertRaisesRegex(ValueError, "missing original"):
            Restored(patch, plan).start()

    def test_selected_owner_drift_and_sharing_are_detected(self):
        child = NS()
        roots = [("m", child)]
        runner = NS(get_model=lambda: NS(named_modules=lambda **_: roots))
        worker = NS(model_runner=runner)
        members = [NS(site="model.m.forward", target=NS(owner=child)),
                   NS(site="runner.sample_tokens", target=NS(owner=runner))]
        check(runner, worker, members)
        roots.append(("other", child))
        with self.assertRaises(ValueError):
            check(runner, worker, members)
        roots.pop()
        worker.model_runner = NS()
        with self.assertRaises(ValueError):
            check(runner, worker, members)

    def test_refresh_does_not_accept_drift(self):
        now = [0]
        book = References(capacity=1, ttl=5, uses=1, clock=lambda: now[0])
        answer = ((41,),)
        book.verified("sample", "session", answer)
        self.assertEqual(book.lookup("sample", "wrong")[1], "state_changed")
        self.assertEqual(book.lookup("sample", "session"), (answer, "hit"))
        self.assertEqual(book.lookup("sample", "session")[1], "refresh")
        book.verified("next", "session", answer)
        self.assertEqual(book.lookup("sample", "session")[1], "cold")
        now[0] += 5
        self.assertEqual(book.lookup("next", "session")[1], "refresh")
        with self.assertRaisesRegex(ValueError, "drift"):
            book.remember("sample", ((9,),))

    def test_only_rank_complete_workloads_are_exported(self):
        record = dict(model="model", layout="shape", world=2, verified=True,
                      rank_hits=[["a", "b"], ["a"]], cost_us=10,
                      wave=dict(prompts=[[1, 2]], count=1, scores=False))
        data = export_index([record])
        self.assertEqual(data["waves"][0]["hits"], ["a"])
        with self.assertRaises(ValueError):
            export_index([dict(record, world=3)])
        one, two, both = [Wave(((i,),), 1) for i in range(3)]
        self.assertEqual(cover({"a", "b"}, [(one, {"a"}, 5), (two, {"b"}, 5), (both, {"a", "b"}, 7)]), [both])
        self.assertFalse(cover({"a", "b"}, [(one, {"a"}, 5)]))

    def test_graph_mandatory_samples_only_supplement_noncovered_roots(self):
        from unittest.mock import patch
        from vllm_ascend_hotreload.verifier.model import digest
        from vllm_ascend_hotreload.verifier.workloads import make

        cfg = NS(max_model_len=256)
        client = NS(client=NS(vllm_config=NS(model_config=cfg)))
        settings = dict(max_num_active_reqs=8)
        spec = dict(site="definitions.snapshot", targets=["model", "sampler"], capture_targets=["model"])
        graph = {"shapes": [1, 2]}
        row = dict(cost_us=10, count=1, scores=False, layout=digest([1, 2]))
        rows = [dict(row, hits=["model"], prompts=[[9]]),
                dict(row, hits=["sampler"], prompts=[[4]])]
        plan = NS(expected={"1", "2"}, waves=[(1, 0), (2, 0)])
        with patch("vllm_ascend_hotreload.live.transaction.verification_plan", return_value=plan):
            selected, _ = make(client, spec, True, graph, settings, rows)
            self.assertEqual([x.count for x in selected], [2, 2, 1])
            self.assertEqual(selected[-1].prompts, ((4,),))
            rows.append(dict(row, hits=["sampler"], prompts=selected[0].prompts, count=2))
            minimal, _ = make(client, spec, True, graph, settings, rows)
            self.assertEqual(minimal, selected[:2])

    def test_detect_inplace_weight_changes_where_versioned_not_normal_kv_writes(self):
        import torch
        from vllm_ascend_hotreload.live.worker import _metadata

        x = torch.ones(4)
        weights = _metadata([x], parameters=True)
        kv = _metadata([x])
        x[1].zero_()
        self.assertNotEqual(weights, _metadata([x], parameters=True))
        self.assertEqual(kv, _metadata([x]))
        with torch.inference_mode():
            self.assertEqual(_metadata([torch.ones(3)], parameters=True)["count"], 1)

    def test_metadata_releases_nested_rows_without_cyclic_gc(self):
        import gc
        import hashlib
        import torch
        import weakref
        from unittest.mock import patch
        from vllm_ascend_hotreload.live.worker import _metadata

        class Address:
            def __repr__(self):
                return "101"

        address = Address()
        witness = weakref.ref(address)
        stub = NS(data_ptr=witness, size=lambda: (2, 3), stride=lambda: (1, 2),
                  dtype="torch.float16", device="npu:0")
        expected = [(101, (2, 3), (1, 2), "torch.float16", "npu:0", None)] * 2
        enabled = gc.isenabled()
        try:
            gc.disable()
            with patch.object(torch, "is_tensor", new=lambda item: item is stub):
                result = _metadata(iter([stub, {"kv": [None, (stub,)]}]))
            del address
            self.assertIsNone(witness(), "a completed fingerprint retained its temporary row list")
            self.assertEqual(result, dict(count=2, hash=hashlib.sha256(repr(expected).encode()).hexdigest()))
        finally:
            if enabled:
                gc.enable()
