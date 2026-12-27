"""V2 ACLGraph lifecycle. All graph owners must be quiesced by the caller."""

from collections import Counter
from datetime import timedelta
from contextlib import contextmanager
import gc
import weakref


def _recapture_group(parallel, tp, world, dist):
    """Determine the group before a write, without entering a collective.

    Independent DP cores report DP=1 inside each process. A shared DP/EP
    model reports its complete world. In both cases all members of that
    model's actual communications group must enter each recording fence.
    """
    size = getattr(parallel, "tensor_parallel_size", tp.world_size)
    if size != tp.world_size:
        raise ValueError("unexpected tensor parallel group")
    width = (size * getattr(parallel, "prefill_context_parallel_size", 1)
             * getattr(parallel, "pipeline_parallel_size", 1)
             * getattr(parallel, "data_parallel_size", 1))
    group = world() if width != size else tp
    if group.world_size != width:
        raise ValueError("graph rendezvous does not include the complete model group")
    if width > 1:
        cpu = getattr(group, "cpu_group", None)
        if cpu is None or dist.get_backend(cpu) != "gloo" or dist.get_world_size(cpu) != width:
            raise ValueError("multi-rank recapture needs a complete Gloo CPU group")
    return group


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

    @contextmanager
    def replay_probe(self):
        """Observe real replays only during a fenced verification wave."""
        self.replays.clear()
        if not self.plan:
            yield
            return
        owner, name = ((self.breakable, "_replay") if self.breakable
                       else (self.manager, "run_fullgraph"))
        original = getattr(owner, name)
        local = name in vars(owner)
        previous = vars(owner).get(name)

        def observe(entry, *args, **kwargs):
            result = original(entry, *args, **kwargs)
            desc = entry.batch_descriptor if self.breakable else entry
            self.replays[desc.num_tokens] += 1
            return result

        setattr(owner, name, observe)
        try:
            yield
        finally:
            if getattr(owner, name) is not observe:
                raise RuntimeError("replay probe ownership lost")
            if local:
                setattr(owner, name, previous)
            else:
                delattr(owner, name)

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
        joint = getattr(candidate, "joint", None)

        def counters():
            roots = getattr(candidate, "capture_vector", (candidate.capture_calls,))
            return roots, joint.capture_vector() if joint else ()

        def observe(desc):
            stream = old(desc)
            starts.append((desc.num_tokens, counters()))
            return stream

        manager._capture_stream = observe
        try:
            yield counts
            ends = [n for _, n in starts[1:]] + [counters()]
            for (size, (start, first)), (end, last) in zip(starts, ends):
                if str(size) in counts:
                    raise RuntimeError("duplicate graph capture descriptor")
                deltas = [b - a for a, b in zip(start, end)]
                if joint:
                    joint.record(size, first, last)
                members = getattr(candidate, "capture_members", getattr(candidate, "members", ()))
                if members:
                    if len(deltas) != len(members):
                        raise ValueError("incomplete recording evidence for the model group")
                    # Evaluate only after every rank has finished capture. A
                    # missing method must not break an in-flight collective.
                    missed = [m.site for m, n in zip(members, deltas) if n <= 0]
                    if missed:
                        raise ValueError(f"missing recording evidence: shape={size}, "
                                         f"missed={len(missed)}, first={missed[0]}")
                counts[str(size)] = sum(deltas) if all(n > 0 for n in deltas) else 0
        finally:
            if manager._capture_stream is not observe:
                raise RuntimeError("capture instrumentation ownership lost")
            if had_attr:
                manager._capture_stream = attr
            else:
                del manager._capture_stream

    def rendezvous(self):
        import torch.distributed as dist
        from vllm.distributed.parallel_state import get_tp_group, get_world_group
        return _recapture_group(self.runner.vllm_config.parallel_config, get_tp_group(), get_world_group, dist)

    def fence(self):
        import torch.distributed as dist
        group = self.rendezvous()
        if group.world_size > 1:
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
