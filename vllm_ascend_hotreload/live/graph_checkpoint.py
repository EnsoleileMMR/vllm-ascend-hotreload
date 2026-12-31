"""A one-trial graph checkpoint, restricted to an isolated V2 target.

The baseline owns its pool until the last restored replay. The candidate
always gets a fresh pool. Nothing is reused across service revisions.
"""
import gc
import os
from dataclasses import fields, is_dataclass
from enum import Enum

from .discovery import _MAX_ENTRIES, stored_fields


_BUFFERS = ("capture_stream", "hidden_states", "intermediate_tensors",
            "aux_hidden_states", "use_aux_hidden_state_outputs")
_INPUTS = ("model", "model_state", "input_buffers", "block_tables", "kv_caches", "attn_groups")


class DispatchTables:
    """Undo a V2 capture driver's host-side edits without retaining graph programs.

    release_graphs() deliberately keeps the capture and dispatch tables. Save
    original list identities too, since draft routing can truncate them in place.
    """
    names = ("_capture_descs", "_decode_descs", "_candidates")

    @staticmethod
    def _plain(desc):
        if is_dataclass(desc) and not isinstance(desc, type) and type(desc).__dataclass_params__.frozen:
            values = (getattr(desc, f.name) for f in fields(desc))
        elif isinstance(desc, tuple) and hasattr(desc, "_fields"):
            values = desc
        else:
            return False
        return all(v is None or type(v) in (int, bool, str) or isinstance(v, Enum) for v in values)

    def __init__(self, inventory):
        self.tables = {}
        for name in inventory.active():
            manager = inventory.owners[name]
            data = stored_fields(manager)
            if "_capture_descs" in data:
                state = self._save(data)
                if state:
                    self.tables[name] = manager, state

    def _save(self, data):
        saved, seen, entries = {}, set(), 0
        for attr in self.names:
            if attr not in data:
                continue
            table = data[attr]
            if type(table) is not dict or len(table) > _MAX_ENTRIES:
                return None
            rows = []
            for key, values in table.items():
                if (type(values) is not list or not (isinstance(key, Enum) or type(key) is str
                        or type(key) is tuple and all(type(x) is int for x in key))):
                    return None
                entries += len(values)
                if entries > _MAX_ENTRIES:
                    return None
                for desc in values:
                    if id(desc) not in seen and not self._plain(desc):
                        return None
                    seen.add(id(desc))
                rows.append((key, values, tuple(values)))
            saved[attr] = table, rows
        return saved

    def restore(self):
        for manager, state in self.tables.values():
            for attr, (table, rows) in state.items():
                table.clear()
                for key, original, values in rows:
                    original[:] = values
                    table[key] = original
                if stored_fields(manager).get(attr) is not table:
                    setattr(manager, attr, table)

    def full_plan(self, inventory):
        """Only a complete, routable V2 FULL plan can replace an existing plan."""
        from .graph_runtime import _data, _signature
        if (not self.tables or self.tables.keys() != inventory.active()
                or any(k[1] != "full" for k in inventory.rows)):
            return None
        plan = {}
        for owner, (manager, state) in self.tables.items():
            if manager is not inventory.owners[owner] or len(state) != len(self.names):
                return None
            groups = state["_capture_descs"][1]
            if len(groups) != 1 or _data(groups[0][0]) != "FULL":
                return None
            descs = groups[0][2]
            keys = [inventory._add({}, owner, "full", d) for d in descs]
            if (len(set(keys)) != len(keys) or set(keys) != {k for k in inventory.rows if k[0] == owner}):
                return None
            # A descriptor is usable only if one of the manager's dispatch
            # indices actually references it. Retired shapes must be absent.
            indexes = {d: i for i, d in enumerate(descs)}
            routes, used = {}, set()
            for attr in ("_decode_descs", "_candidates"):
                rows = routes[attr] = []
                for key, _, values in state[attr][1]:
                    if any(d not in indexes for d in values):
                        return None
                    seq = [indexes[d] for d in values]
                    used.update(seq)
                    rows.append((_data(key), seq))
            if len(used) != len(descs):
                return None
            plan[owner] = keys, routes
        return _signature(plan)


def eligible(graphs, npu, platform, minimum_free_mib):
    """A capability check only. Every rank has to opt in before installation."""
    if (not minimum_free_mib or not minimum_free_mib.isdecimal()
            or len(minimum_free_mib) > 7 or int(minimum_free_mib) < 1):
        return False
    try:
        inventory, runner, manager = graphs.inventory, graphs.runner, graphs.manager
        if (graphs.checkpoint is not None or graphs._rebuilding or graphs._retiring
                or set(inventory.owners) != {"target"} or inventory.wrappers.get("target") is not None
                or not inventory.rows or any(d["kind"] != "full" for d in inventory.rows.values())
                or type(manager.graphs) is not dict or not manager.graphs
                or len(manager.graphs) != len(inventory.rows) or not manager._graphs_captured
                or not callable(getattr(manager, "release_graphs", None))
                or getattr(manager, "breakable_cg_runner", None) is not None
                or getattr(runner, "speculator", None) is not None
                or getattr(runner.vllm_config, "lora_config", None) is not None
                or getattr(runner.model_state, "supports_mm_inputs", False)
                or manager.pool is None or platform._global_graph_pool is not manager.pool
                or inventory.pool_tokens() != inventory.pools
                or set(inventory.pools) != {("target", "pool")}):
            return False
        free, _ = npu.mem_get_info()
        return type(free) is int and free >= int(minimum_free_mib) * 1024 ** 2
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return False


def budget(npu, pool, evidence):
    """Sample only during prepare. No allocator tracing or peak resets."""
    mib = 1 << 20
    try:
        free, total = npu.mem_get_info()
        peak, live = npu.max_memory_allocated(), npu.memory_allocated()
        if (not all(type(n) is int for n in (free, total, peak, live))
                or not 0 <= free <= total or not 0 < live <= peak <= total):
            return False
        size = 0
        try:
            segments = npu.memory_snapshot(mempool_id=pool, include_traces=False)
            size = sum(s["total_size"] for s in segments
                       if tuple(s["segment_pool_id"]) == tuple(pool))
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError, NotImplementedError):
            pass
        # Historical transient demand plus room for a second pool and
        # allocator slack. A missing pool measurement raises the floor.
        reserve = max((4096 if size > 0 else 6144) * mib, total // 20,
                      2 * max(size, 0) + peak - live + 512 * mib)
        evidence.update(free_mib=free // mib, required_mib=(reserve + mib - 1) // mib,
                        pool_mib=(size + mib - 1) // mib if size > 0 else None,
                        transient_mib=(peak - live) // mib)
        return free >= reserve
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return False


def available(graphs, evidence):
    floor = os.environ.get("RSI_LIVE_TRIAL_GRAPH_MIN_FREE_MIB", "auto")
    if not floor or type(graphs.manager).__module__ != "vllm_ascend.worker.v2.aclgraph_utils":
        return False
    import torch
    from vllm.platforms import current_platform
    from vllm_ascend.device_allocator.sleep_mem_optimized import acl_graph
    from .graph_runtime import recovery_module
    graph_recovery = recovery_module()
    if not callable(getattr(graph_recovery, "_renew_graph_pool", None)):
        # Older native managers also own global attention handles. The
        # program-only checkpoint cannot restore those handles safely.
        return False
    # Pool renewal also affects these global wrapper registries. Any
    # unaccounted user of the pool requires the ordinary retirement path.
    other = getattr(graph_recovery, "BreakableACLGraphWrapper", None)
    if list(getattr(acl_graph, "_acl_graph_wrappers", ())) or list(getattr(other, "_all_instances", ())):
        return False
    if not eligible(graphs, torch.npu, type(current_platform), "1" if floor == "auto" else floor):
        return False
    return floor != "auto" or budget(torch.npu, graphs.manager.pool, evidence)


class Baseline:
    def __init__(self, graphs, key, platform):
        manager, index = graphs.manager, graphs.inventory
        table = manager.graphs
        if (platform._global_graph_pool is not manager.pool
                or not index.same_programs(self._current(index)) or index.pool_tokens() != index.pools):
            raise ValueError("trial graph ownership changed before install")
        self.key, self.platform, self.pool = key, platform, manager.pool
        self.table, self.programs = table, dict(table)
        self.references, self.pools = index.programs.copy(), index.pools.copy()
        self.buffers = {k: vars(manager)[k] for k in _BUFFERS if k in vars(manager)}
        self.inputs = {k: vars(graphs.runner).get(k) for k in _INPUTS}
        self.detached = False

    @staticmethod
    def _current(index):
        programs = {}
        if index.scan(programs) != index.rows or any(type(p) is int or p() is None for p in programs.values()):
            raise ValueError("trial needs a complete graph inventory")
        return programs

    def before_capture(self, graphs, programs):
        if (self.detached or self.table is not graphs.manager.graphs or graphs.manager.pool is not self.pool
                or programs.keys() != self.references.keys()
                or any(ref() is not self.references[k]() for k, ref in programs.items())):
            raise RuntimeError("checkpoint does not own this graph set")
        self.detached = True

    def restore(self, graphs):
        manager, index = graphs.manager, graphs.inventory
        if (not self.detached or self.table is not manager.graphs or any(
                vars(graphs.runner).get(k) is not obj for k, obj in self.inputs.items())):
            raise RuntimeError("graph checkpoint inputs changed")
        if (not graphs._rebuilding and (self.platform._global_graph_pool is not manager.pool
                or manager.pool is self.pool or index.pool_tokens() != index.pools
                or not index.same_programs(self._current(index)))):
            raise RuntimeError("trial pool or candidate program changed")
        # A failed capture can contain only part of the expected descriptors.
        candidates = {}
        index.scan(candidates)
        if any(type(p) is int for p in candidates.values()):
            raise RuntimeError("opaque candidate graph cannot be retired")
        retired = [p for k, p in candidates.items() if k not in self.references or p() is not self.references[k]()]
        graphs._rebuilding = True
        manager.release_graphs()
        if manager.graphs:
            raise RuntimeError("candidate graph remains active")
        self.platform._global_graph_pool = manager.pool = self.pool
        for field, value in self.buffers.items():
            setattr(manager, field, value)
        self.table.update(self.programs)
        manager._graphs_captured = True
        index.pools, index.programs = self.pools, self.references
        if any(p() is not None for p in retired):
            gc.collect()
        if (any(p() is not None for p in retired)
                or index.pool_tokens() != self.pools or not index.same_programs(self._current(index))
                or index.capture_schedule() != index.schedule):
            raise RuntimeError("cannot establish restoration of the original graph objects")
        graphs.destroyed += len(retired)
        graphs.replays.clear()
        graphs._rebuilding = False
        graphs.last_restored = self.key
        graphs.checkpoint = None
