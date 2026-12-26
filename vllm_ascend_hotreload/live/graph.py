"""V2 ACLGraph lifecycle. All graph owners must be quiesced by the caller."""

from collections import Counter
from datetime import timedelta
from contextlib import contextmanager
import gc
import weakref


class Graphs:
    def __init__(self, runner):
        self.runner = runner
        self.manager = m = runner.cudagraph_manager
        self.rebuilds = 0
        self.destroyed = 0
        self.replays = Counter()
        self.breakable = getattr(m, "breakable_cg_runner", None) if getattr(m, "use_breakable_cg", False) else None
        if self.breakable and m.graphs:
            raise ValueError("mixed segmented and full graphs")
        self.plan = self.keys()
        if len({d.num_tokens for d in self.plan}) != len(self.plan):
            raise ValueError("ambiguous graph buckets need descriptor-aware probes")
        if m is not None and m.needs_capture() and not self.plan:
            raise ValueError("incomplete capture at admission")
        if not self.plan:
            return
        # Instrument replay, not just capture-time Python calls.
        if self.breakable:
            replay = self.breakable._replay

            def observe_segment(entry, *args, **kw):
                result = replay(entry, *args, **kw)
                self.replays[entry.batch_descriptor.num_tokens] += 1
                return result

            self.breakable._replay = observe_segment
        else:
            full = m.run_fullgraph

            def observe_full(desc, *args, **kw):
                result = full(desc, *args, **kw)
                self.replays[desc.num_tokens] += 1
                return result

            m.run_fullgraph = observe_full

    def keys(self):
        if self.runner.cudagraph_manager is not self.manager:
            raise RuntimeError("graph manager changed")
        if self.manager is None:
            return frozenset()
        if not self.breakable:
            return frozenset(self.manager.graphs)
        if self.manager.breakable_cg_runner is not self.breakable:
            raise RuntimeError("graph wrapper changed")
        return frozenset(e.batch_descriptor for e in self.breakable.entries.values()
                         if e.capture is not None)

    def snapshot(self):
        keys = self.keys()
        return {"shapes": sorted(k.num_tokens for k in keys),
                "kind": "segmented" if self.breakable else ("full" if self.plan else "eager"),
                "ready": self.plan == keys and (not keys or bool(self.manager._graphs_captured)),
                "replays": {str(k): v for k, v in self.replays.items()},
                "rebuilds": self.rebuilds, "destroyed_full_graphs": self.destroyed}

    @contextmanager
    def recordings(self, candidate):
        """Count real on-stream dispatches per full graph, excluding eager warmups."""
        manager = self.manager
        if candidate is None or self.breakable or not hasattr(manager, "_capture_stream"):
            yield None
            return
        old = manager._capture_stream
        had_attr = "_capture_stream" in vars(manager)
        attr = vars(manager).get("_capture_stream")
        starts, counts = [], {}

        def observe(desc):
            stream = old(desc)
            starts.append((desc.num_tokens, candidate.capture_calls))
            return stream

        manager._capture_stream = observe
        try:
            yield counts
            ends = [n for _, n in starts[1:]] + [candidate.capture_calls]
            for (size, start), end in zip(starts, ends):
                if str(size) in counts:
                    raise RuntimeError("duplicate graph capture descriptor")
                counts[str(size)] = end-start
        finally:
            if manager._capture_stream is not observe:
                raise RuntimeError("capture instrumentation ownership lost")
            if had_attr:
                manager._capture_stream = attr
            else:
                del manager._capture_stream

    @staticmethod
    def fence():
        import torch.distributed as dist
        from vllm.distributed.parallel_state import get_tp_group
        group = get_tp_group()
        if group.world_size > 1:
            if dist.get_backend(group.cpu_group) != "gloo":
                raise RuntimeError("multi-rank recapture needs a CPU rendezvous")
            dist.monitored_barrier(group=group.cpu_group, timeout=timedelta(seconds=60),
                                   wait_all_ranks=True)

    def recapture(self):
        if not self.plan:
            return
        import torch
        from vllm.config import set_current_vllm_config
        from vllm_ascend.device_allocator.sleep_mem_optimized import AclGraphSleepWakeupManager
        from vllm_ascend.worker.sentinel.graph_recovery import _renew_graph_pool, _recapture_model

        r, m = self.runner, self.manager
        with set_current_vllm_config(r.vllm_config):
            torch.npu.synchronize()
            self.fence()
            # FULL graphs are NPU objects. Synchronize all producers first,
            # then explicitly retire device programs before dropping owners.
            old = [weakref.ref(g) for g in m.graphs.values()]
            for program in m.graphs.values():
                program.reset()
                self.destroyed += 1
            if old:
                del program
            AclGraphSleepWakeupManager(r.vllm_config, lambda: r).sleep()
            if self.keys():
                raise RuntimeError("retired graph still active")
            m.hidden_states = m.intermediate_tensors = None
            m.aux_hidden_states = []
            gc.collect()
            if any(ref() is not None for ref in old):
                raise RuntimeError("retired full graph still referenced")
            _renew_graph_pool(r)
            torch.npu.synchronize()
            self.fence()
            _recapture_model(r)
            torch.npu.synchronize()
            self.fence()
            self.rebuilds += 1
            if not self.snapshot()["ready"]:
                raise RuntimeError("capture plan changed")
