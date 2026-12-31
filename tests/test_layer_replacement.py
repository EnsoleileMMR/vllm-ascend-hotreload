"""Exercise an entire layer through the managed resolver and the real Worker phase machine."""

import asyncio
import gc
import inspect
import linecache
import sys
import unittest
import weakref
from collections import Counter, namedtuple
from contextlib import ExitStack
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch

from tests import test_joint_revision as fixture
from vllm_ascend_hotreload.live import packages, reachability, transaction, worker
from vllm_ascend_hotreload.managed import definition_plan, ipc, restart, source

Batch = namedtuple("Batch", "num_tokens")
PROVIDER = "vllm_ascend.layer_ops"
OPS_FILE = "vllm_ascend/layer_ops.py"


class Recording:
    """A replay sees the captured result until the graph has been rebuilt."""

    def __init__(self, result):
        self.result = result

    def replay(self):
        return self.result


def operators(prefix, count):
    return "".join(f"@triton.jit\ndef {prefix}_kernel_{i}(x):\n    x[0] += {60 // count}\n\n"
                   f"def {prefix}_launch_{i}(x):\n    {prefix}_kernel_{i}[(1,)](x)\n\n"
                   for i in range(count))


def calls(prefix, count, indent=8):
    return "".join(" " * indent + f"{prefix}_launch_{i}(x)\n" for i in range(count))


def layer(prefix, count, *, separate=False, conditional=False):
    body = "class Layer:\n    def forward(self, x):\n"
    if conditional:
        body += "        if len(x) == 1:\n" + calls("fused", 5, indent=12) + "            return x[0]\n"
    body += calls(prefix, count) + "        return x[0]\n"
    definitions = "import triton\n\n" + operators(prefix, count)
    if separate:
        names = ", ".join(f"{prefix}_launch_{i}" for i in range(count))
        return f"from {PROVIDER} import {names}\n\n" + body, {OPS_FILE: definitions}
    if conditional:
        definitions += operators("fused", 5)
    return definitions + body, {}


class LayerReplacement(unittest.TestCase):
    def start(self, initial, *, capture=True):
        ctx = ExitStack()
        self.addCleanup(ctx.close)
        app = self.app = fixture.Revision()
        ctx.callback(app.doCleanups)
        app.setUp()
        # The inventory authenticates the actual exported JIT class and
        # per-device cache even when every Python launcher is unchanged.
        runtime = sys.modules["triton.runtime.jit"] = ModuleType("triton.runtime.jit")
        runtime.JITFunction = fixture.Kernel
        from vllm_ascend_hotreload.live.lifecycle import observe
        participant = NS(rank=0)
        with observe(participant, "worker_constructor"):
            participant.rank = 0
        with observe(participant, "init_device"):
            participant.device = sys.modules["torch"].npu
        with observe(participant, "load_model"):
            app.install(*initial)
        for module in (app.module, sys.modules.get(PROVIDER)):
            if module is not None:
                for obj in vars(module).values():
                    if type(obj) is fixture.Kernel:
                        obj.device_caches = {}
        app.layer.named_modules = lambda remove_duplicate=False: [("", app.layer)]
        npu = sys.modules["torch"].npu
        npu.get_task_queue_enable = lambda: 0
        npu.synchronize = lambda: None
        npu.mem_get_info = lambda: (12 << 30, 16 << 30)
        ctx.enter_context(patch.object(worker, "_memory", return_value={"rss_kb": 1024}))
        ctx.enter_context(patch.object(worker, "_resources", return_value={}))

        # Only the device launch, output and capture back end are simulated.
        # Each JIT object has a distinct function identity, and hook calls
        # must agree with the program returned by the actual launcher.
        hooks = self.hooks = set()
        actual = self.actual = Counter()
        app.triton.knobs = NS(runtime=NS(launch_enter_hook=hooks))

        def launch(kernel, x, *, grid):
            for hook in hooks:
                hook({"function": id(kernel)})
            actual[kernel.fn.__name__, len(x)] += 1
            kernel.fn(x)
            return NS(hash=kernel.fn.__name__, function=id(kernel))

        ctx.enter_context(patch.object(fixture.Kernel, "run", launch))
        sizes = (1, 4) if capture else ()
        with observe(participant, "capture_model"):
            graphs = {Batch(n): Recording(app.alias([0] * n)) for n in sizes}
        self.manager = manager = NS(
            graphs=graphs,
            _graphs_captured=bool(sizes), needs_capture=lambda: bool(sizes),
            _capture_stream=lambda desc: None, _warmup_for_capture=lambda forward: forward(),
        )
        manager.run_fullgraph = lambda desc: manager.graphs[desc].replay()
        runner = NS(model=app.layer, get_model=lambda: app.layer, rank=0,
                    vllm_config=NS(compilation_config=NS(mode=NS(value=0))), cudagraph_manager=manager)
        with observe(participant, "initialize_from_config"):
            participant.model_runner = runner
        p = self.participant = worker.Participant(participant)
        p.graphs.prepare_recapture = p.graphs.validate_hooks

        def record(desc):
            def forward():
                return app.alias([0] * desc.num_tokens)

            manager._warmup_for_capture(forward)
            app.capture = True
            try:
                manager._capture_stream(desc)
                manager.graphs[desc] = Recording(forward())
            finally:
                app.capture = False

        def recapture():
            manager.graphs.clear()
            for n in sizes:
                record(Batch(n))
            p.graphs._finish_capture()

        p.graphs.recapture = recapture

    def resolve(self, target, parent=None, frozen=None, *, grouped=True):
        p, app = self.participant, self.app
        self.queries = []
        if not frozen:
            text, files = target
            for path, contents in {fixture.PATH: text, **files}.items():
                (app.repo / path).write_bytes(contents.encode())

        async def lookup(body):
            item = body["identity"]
            self.queries.append((item["kind"], len(item.get("items", [item]))))
            self.assertLessEqual(len(ipc.encode(body)), ipc.MAX_IN)
            return source.worker_targets([dict(p.run("source_targets", body), rank=0)])

        msg = {"worktree": str(app.repo), "auto_resolve": True}
        return asyncio.run(definition_plan.resolve(
            app.ws, msg, p.epoch, lookup, current=parent, frozen=frozen, grouped=grouped))

    def publish(self, proposal, *, expected=60):
        p = self.participant
        before = p.status()
        data = {"tx": str(p.epoch), "spec": proposal["spec"], "epoch": p.epoch, "undo": False}
        response = p.run("prepare", data)
        plan = response["plan"]
        try:
            p.run("install", data)
            built = p.run("rebuild", data)
            self.assertEqual(self.app.alias([0]), expected)
            snapshot = p.status()
            transaction._check_execution([before], [built], [snapshot], plan, False, False)
            sealed = p.run("seal", data)
            self.assertEqual(sealed["active"]["stats"]["joint"]["probes"], 0)
            self.assertEqual(self.app.alias([0]), expected)
        except Exception:
            p.run("abort", data)
            raise
        p.run("commit", data)
        self.assertFalse(self.hooks)
        return {**proposal, "runtime": plan, "base_revision": before["epoch"]}

    def undo(self, proposal):
        p = self.participant
        data = {"tx": str(p.epoch), "spec": proposal["spec"], "epoch": p.epoch, "undo": True, "verified_trial": True}
        for phase in ("prepare", "install", "rebuild", "commit"):
            p.run(phase, data)

    def test_cross_file_fuse_then_split_and_restore_both_versions(self):
        self.start(layer("base", 60, separate=True))
        original = self.app.module.base_launch_59
        ops = sys.modules[PROVIDER]
        target = layer("fused", 5, separate=True)
        reference = self.resolve(target, grouped=False)
        self.assertEqual(len(self.queries), 62)
        proposal = self.resolve(target)
        self.assertEqual(self.queries, [("jit_consumers", 1), ("definition_group", 60), ("python", 1)])
        self.assertEqual(proposal, reference)
        fused = self.publish(proposal)
        self.assertEqual(len(fused["source"]["changes"]), 196)
        self.assertEqual(fused["spec"]["targets"], ["model.forward"])
        self.assertFalse(hasattr(ops, "base_kernel_59"))
        kept = self.app.module.fused_launch_4
        split = self.publish(self.resolve(layer("next", 60, separate=True), fused))
        self.assertEqual(len(split["source"]["withdrawn"]), 15)
        self.assertFalse(hasattr(self.app.module, "fused_launch_4"))
        self.assertFalse(hasattr(ops, "fused_kernel_4"))
        active = self.participant.active
        stats = active.stats()["joint"]
        self.assertEqual(len(stats["launches"]), 60)
        self.assertEqual(len(stats["helpers"]), 60)
        self.assertEqual(stats["retired_calls"], 0)
        self.assertEqual(len({getattr(ops, f"next_kernel_{i}").fn.__code__.co_filename
                              for i in range(60)}), 1)
        for i in range(60):
            fn = getattr(ops, f"next_kernel_{i}").fn
            self.assertIn(f"@triton.jit\ndef next_kernel_{i}(", inspect.getsource(fn))
            self.assertIn(f"def next_launch_{i}(", inspect.getsource(getattr(ops, f"next_launch_{i}")))
        self.assertEqual(self.manager.run_fullgraph(Batch(4)), 60)
        self.undo(split)
        self.assertIs(self.app.module.fused_launch_4, kept)
        self.assertIn("def fused_launch_4(", inspect.getsource(kept))
        self.assertEqual(self.app.alias([3]), 63)
        self.undo(fused)
        self.assertIs(self.app.module.base_launch_59, original)
        self.assertEqual(self.app.alias([7]), 67)
        self.assertEqual(self.participant.graphs.rebuilds, 4)

    def test_unchanged_launchers_are_individually_verified(self):
        initial = layer("stage", 60)
        self.start(initial)
        updated = initial[0].replace("x[0] += 1", "x[0] += 2")
        reference = self.resolve((updated, {}), grouped=False)
        self.assertEqual(len(self.queries), 61)
        installed, reads, read = self.app.src / fixture.PATH, Counter(), Path.read_bytes

        def counted(path):
            reads[path] += 1
            return read(path)

        with (patch.object(Path, "read_bytes", counted),
              patch.object(reachability, "_live_imports", wraps=reachability._live_imports) as imports):
            grouped = self.resolve((updated, {}))
            self.assertEqual(reads[installed], 1)
            self.assertEqual(imports.call_count, 1)
        self.assertEqual(self.queries, [("jit_consumers", 1), ("definition_group", 60)])
        self.assertEqual(grouped, reference)
        proposal = self.publish(grouped, expected=120)
        self.assertEqual(len(proposal["spec"]["targets"]), 60)
        active = self.participant.active
        self.assertEqual(len({fn.__code__.co_filename for fn in active.changes}), 1)
        self.assertTrue(all(n == 2 for n in active.capture_vector))
        self.assertEqual(self.manager.run_fullgraph(Batch(4)), 120)
        self.undo(proposal)
        self.assertEqual(self.manager.run_fullgraph(Batch(4)), 60)

    def test_file_changed_after_inventory_is_rechecked_at_preparation(self):
        initial = layer("stage", 60)
        self.start(initial)
        updated = initial[0].replace("x[0] += 1", "x[0] += 2")
        proposal = self.resolve((updated, {}))
        installed = self.app.src / fixture.PATH
        installed.write_bytes((initial[0] + "# changed outside the edit tree\n").encode())
        with self.assertRaisesRegex(ValueError, "installed dependency differs: vllm_ascend.test_joint"):
            self.publish(proposal, expected=120)
        self.assertIsNone(self.participant.active)
        self.assertEqual(self.manager.run_fullgraph(Batch(4)), 60)

    def test_long_names_split_inventory_across_rpc_packets_without_losing_guards(self):
        initial = layer("fused_moe_routing_and_quantized_matmul_reduce_scatter_stage", 60)
        self.start(initial, capture=False)
        target = (initial[0].replace("x[0] += 1", "x[0] += 2"), {})
        reference = self.resolve(target, grouped=False)
        proposal = self.resolve(target)
        self.assertEqual([kind for kind, _ in self.queries],
                         ["jit_consumers", "definition_group", "definition_group"])
        self.assertEqual(sum(size for kind, size in self.queries if kind == "definition_group"), 60)
        self.assertEqual(proposal, reference)
        applied = self.publish(proposal, expected=120)
        self.assertEqual(len(self.participant.active.changes), 60)
        self.undo(applied)
        self.assertEqual(self.app.alias([0]), 60)

    def test_conditional_fusion_keeps_non_target_graph_and_shared_implementations(self):
        self.start(layer("base", 60))
        baseline = self.app.module.base_kernel_59
        self.actual.clear()
        proposal = self.publish(self.resolve(layer("base", 60, conditional=True)))
        self.assertIs(self.app.module.base_kernel_59, baseline)
        stats = self.participant.active.stats()["joint"]
        self.assertEqual(stats["paths"]["warmup"], stats["paths"]["capture"])
        self.assertEqual(set(stats["recordings"]["1"].values()), {1})
        self.assertEqual(set(stats["recordings"]["4"].values()), {0})
        self.assertEqual(self.actual["base_kernel_59", 1], 0)
        self.assertGreater(self.actual["base_kernel_59", 4], 0)
        self.assertEqual(self.actual["fused_kernel_4", 4], 0)
        self.undo(proposal)
        self.assertGreater(self.actual["base_kernel_59", 1], 0)
        self.assertFalse(hasattr(self.app.module, "fused_kernel_4"))

    def test_eager_fusion_must_hit_the_new_branch(self):
        self.start(layer("base", 60), capture=False)
        target, _ = layer("base", 60, conditional=True)
        with self.assertRaisesRegex(transaction.Refused, "not reached"):
            self.publish(self.resolve((target.replace("len(x) == 1", "len(x) == 5"), {})))
        self.assertIsNone(self.participant.active)
        self.assertFalse(hasattr(self.app.module, "fused_kernel_4"))
        proposal = self.publish(self.resolve((target, {})))
        self.assertEqual(self.app.alias([1] * 4), 61)
        self.assertEqual(self.actual["base_kernel_59", 4], 1)
        self.assertEqual(self.actual["fused_kernel_4", 4], 0)
        self.undo(proposal)

    def test_missing_one_stage_rejects_the_whole_replacement_even_when_output_matches(self):
        self.start(layer("fused", 5), capture=False)
        original = self.app.module.fused_kernel_4
        split, _ = layer("split", 60)
        split = split.replace("        split_launch_59(x)", "        if len(x) > 1:\n"
                              "            split_launch_59(x)\n        else:\n            x[0] += 1")
        with self.assertRaisesRegex(transaction.Refused, "not reached: .*split_launch_59"):
            self.publish(self.resolve((split, {})))
        self.assertIs(self.app.module.fused_kernel_4, original)
        self.assertEqual(self.app.alias([3]), 63)
        self.assertFalse(hasattr(self.app.module, "split_launch_0"))
        self.assertEqual(self.participant.status()["stage"], "clean")

    def test_replacing_an_import_alias_does_not_retire_a_shared_provider(self):
        base = "class Layer:\n    def forward(self, x):\n        return x[0] + 60\n"
        self.start((base, {OPS_FILE: "def shared(x): return x[0] + 60\n"}), capture=False)
        shared = sys.modules[PROVIDER].shared
        self.app.layer.saved = shared

        def use(name):
            code = f"from {PROVIDER} import shared as {name}\n" + base.replace("x[0] + 60", f"{name}(x)")
            return code, {}

        first = self.publish(self.resolve(use("first")))
        second = self.publish(self.resolve(use("second"), first))
        self.assertFalse(hasattr(self.app.module, "first"))
        self.assertIs(self.app.module.second, shared)
        self.assertIs(sys.modules[PROVIDER].shared, self.app.layer.saved)
        self.undo(second)
        self.assertIs(self.app.module.first, shared)
        self.undo(first)
        self.assertIs(self.app.layer.saved, shared)

    def test_unmodified_consumer_blocks_unsafe_kernel_deletion(self):
        body = "\ndef other(x):\n    old_kernel_1[(1,)](x)\n"
        self.start((layer("old", 60)[0] + body, {}))
        with self.assertRaises(restart.NeedsRebuild) as error:
            self.resolve((layer("new", 5)[0] + body, {}))
        self.assertEqual(error.exception.report["blockers"][0]["code"], "REMOVED_DEPENDENCY")
        self.assertEqual(self.app.alias([3]), 63)
        self.assertFalse(hasattr(self.app.module, "new_kernel_0"))

    def test_many_trials_release_source_slots_without_losing_published_text(self):
        initial = layer("base", 5)
        self.start(initial, capture=False)
        with patch.object(packages, "_sources", weakref.WeakValueDictionary()), \
             patch.object(packages, "_MAX_SOURCES", 8):
            parent = self.publish(self.resolve(layer("published", 5)))
            keep = self.app.module.published_kernel_0.fn
            seen = set()
            for index in range(35):
                filename = f"trial{index}"
                text = layer(filename, 5)[0]
                snapshot = restart.Snapshot("base", (restart.File(fixture.PATH, initial[0].encode(), text.encode()),))
                trial = self.publish(self.resolve(None, parent, frozen=snapshot))
                seen.add(self.participant.active.sources.filename)
                self.undo(trial)
                self.assertLessEqual(len(packages._sources), 8)
            gc.collect()
            self.assertEqual(len(seen), 35)
            self.assertTrue(seen.isdisjoint(linecache.cache))
            self.assertIn("def published_kernel_0(", inspect.getsource(keep))
            self.undo(parent)
