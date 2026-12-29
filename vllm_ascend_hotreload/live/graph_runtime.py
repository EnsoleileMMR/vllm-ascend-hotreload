"""V2 graph capabilities and descriptor identity, isolated from the transaction protocol."""
from collections import Counter, OrderedDict
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from functools import partial
from hashlib import sha256
import inspect
import json
import sys
import weakref

from .discovery import stored_fields as _storage, _MAX_OBJECTS, _MAX_ENTRIES


def _data(value):
    if isinstance(value, Enum):
        return value.name
    if value is None or type(value) in (int, bool, str):
        return value
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _data(getattr(value, f.name)) for f in fields(value) if f.compare}
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return {key: _data(getattr(value, key)) for key in value._fields}
    if type(value) is tuple:
        return [_data(x) for x in value]
    raise ValueError("graph descriptor has an unsupported field")


def descriptor(desc):
    if not (is_dataclass(desc) or isinstance(desc, tuple) and hasattr(desc, "_fields")):
        return {k: _data(v) for k, v in _storage(desc).items() if type(k) is str and not k.startswith("_")}
    return _data(desc)


def _signature(row):
    return sha256(json.dumps(row, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:24]


def evidence_keys(graph):
    """Receipt keys are opaque. Token counts only describe the workload."""
    if "descriptors" not in graph:
        return set(map(str, graph["shapes"]))
    rows = graph["descriptors"]
    if not isinstance(rows, dict) or any(
            not isinstance(row, dict) or not isinstance(row.get("fields"), dict)
            or not isinstance(row.get("owner"), str) or not row["owner"]
            or row.get("kind") not in ("full", "segmented")
            or type(row.get("num_tokens")) is not int or row["num_tokens"] <= 0
            or row["fields"].get("num_tokens") != row["num_tokens"]
            for row in rows.values()):
        raise ValueError("invalid graph execution descriptor")
    counts = Counter(d["num_tokens"] for d in rows.values())
    modes = {row["kind"] for row in rows.values()}
    mode = "mixed" if len(modes) > 1 else next(iter(modes), "eager")
    if graph.get("kind", mode) != mode or sorted(counts) != graph["shapes"] or any(
            label != _label(row, counts) for label, row in rows.items()):
        raise ValueError("graph descriptor inventory is inconsistent")
    return set(rows)


def capture_keys(graph, owners=()):
    """Only recording evidence is scoped. Replay always covers the entire inventory."""
    keys = evidence_keys(graph)
    if not owners:
        return keys
    rows = graph.get("descriptors", {})
    if (type(owners) not in (list, tuple) or len(set(owners)) != len(owners)
            or not set(owners) <= {row["owner"] for row in rows.values()}):
        raise ValueError("unknown graph capture owner")
    return {key for key in keys if rows[key]["owner"] in owners}


def _label(row, counts):
    size = row["num_tokens"]
    if counts[size] == 1:
        return str(size)
    return f"{size}-{_signature(row)}"


@dataclass(frozen=True)
class Verification:
    """One immutable workload for baseline, candidate, unwrapped and rollback."""
    waves: tuple[tuple[int, int], ...]
    expected: frozenset[str]
    inventory: str

    @classmethod
    def plan(cls, graph, max_prompt):
        # A workload is only a proposal. The replay probe must still see each
        # exact program, including every dispatch key and auxiliary manager.
        expected = frozenset(evidence_keys(graph))
        if type(max_prompt) is not int or max_prompt < 1:
            raise ValueError("context too short for probe")
        waves = {(1, 0)}
        if "descriptors" not in graph:
            waves.update((n, 0) for n in graph["shapes"])
        for row in graph.get("descriptors", {}).values():
            fields = row["fields"]
            tokens = row["num_tokens"]
            reqs = fields.get("num_reqs", tokens)
            if reqs is not None and (type(reqs) is not int or reqs <= 0):
                raise ValueError("invalid graph request count")
            if (row["kind"] == "segmented" or reqs is None
                    or ("uniform_token_count" in fields and fields["uniform_token_count"] is None
                        and fields.get("max_query_len") is None)):
                # Token-keyed prefill captures can be much larger than max_num_seqs.
                # num_reqs is an upper bound, not a requirement to issue that many.
                count = (tokens + max_prompt - 1) // max_prompt
                if reqs is not None and count > reqs:
                    raise ValueError("prefill descriptor exceeds the available context")
                waves.add((count, tokens))
            else:
                # In particular, MTP can use several tokens per sequence.
                waves.add((reqs, 0))
        return cls(tuple(sorted(waves)), expected, _signature(graph.get("descriptors")))

    def check(self, graph):
        return (self.inventory == _signature(graph.get("descriptors"))
                and self.expected == evidence_keys(graph))


def owners(runner):
    """Find active target, draft and encoder managers, deduplicating shared pools' owners."""
    roots = [("target", runner)]
    runner_fields = _storage(runner)
    for path, field in (("draft", "speculator"), ("encoder", "encoder_runner"), ("state", "model_state")):
        obj = runner_fields.get(field)
        if obj is not None:
            roots.append((path, obj))
            if field == "model_state":
                encoder = _storage(obj).get("encoder_runner")
                if encoder is not None:
                    roots.append(("encoder", encoder))
    seen = set()
    for role, obj in roots:
        fields = runner_fields if obj is runner else _storage(obj)
        suffixes = ("cudagraph_manager", "aclgraph_manager")
        for key in sorted(k for k in fields if type(k) is str and k.endswith(suffixes)):
            manager = fields[key]
            if manager is None or id(manager) in seen:
                continue
            seen.add(id(manager))
            path = role if key == "cudagraph_manager" else role + "." + key
            yield path, manager


def segments(manager):
    if getattr(manager, "use_breakable_cg", False):
        return getattr(manager, "breakable_cg_runner", None)


def _model_members(root, wanted):
    """Walk registered layers, checking direct plan fields without following their contents."""
    seen, hits, todo, edges = set(), set(), [root], 0
    while todo:
        obj = todo.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        fields = _storage(obj)
        children = fields.get("_modules", {})
        if type(children) not in (dict, OrderedDict):
            return None
        edges += len(children) + len(fields)
        if len(seen) > _MAX_OBJECTS or edges > _MAX_ENTRIES:
            return None
        hits.update(wanted.intersection(map(id, fields.values())))
        todo.extend(child for child in children.values() if child is not None)
    return hits | (seen & wanted)


class GraphInventory:
    """Keep graph descriptions only, so the old device programs can die before recapture."""
    def __init__(self, runner):
        self.runner = runner
        self.owners = dict(owners(runner))
        self.wrappers = {key: segments(m) for key, m in self.owners.items()}
        self.programs = {}
        self.rows = self.scan(self.programs)
        self.schedule = self.capture_schedule()
        self.pools = self.pool_tokens()
        counts = Counter(row["num_tokens"] for row in self.rows.values())
        self.labels = {k: _label(row, counts) for k, row in self.rows.items()}
        self.descriptors = {self.labels[k]: row for k, row in self.rows.items()}
        if len(self.descriptors) != len(self.rows):
            raise ValueError("graph descriptor label collision")

    def _pool_slots(self):
        for name in self.active():
            for obj, attr in ((self.owners[name], "pool"), (self.wrappers[name], "graph_pool")):
                if obj is not None and attr in _storage(obj):
                    yield (name, attr), obj

    def pool_tokens(self):
        # Device handles are usually integer pairs. Never retain the pool
        # object or call an arbitrary implementation of equality on it.
        result = {}
        for key, obj in self._pool_slots():
            value = _storage(obj)[key[1]]
            if value is None:
                continue
            if type(value) is int or type(value) is tuple and all(type(n) is int for n in value):
                result[key] = ("handle", value)
            else:
                result[key] = ("object", id(value))
        return result

    def prepare_pool_renewal(self, renew):
        """Resolve independent pool allocation before releasing any program."""
        allocate = None
        if len(set(self.pools.values())) > 1:
            npu = getattr(sys.modules.get("torch"), "npu", None)
            allocate = getattr(npu, "graph_pool_handle", None)
            if not callable(allocate) or ("target", "pool") not in self.pools:
                raise ValueError("cannot renew independent graph pools")
        return partial(self.renew_pools, renew, allocate)

    def renew_pools(self, renew, allocate=None):
        """Preserve observed sharing. Never merge two independent graph pools."""
        retired = set(self.pools.values()) | set(self.pool_tokens().values())
        renew()
        target = ("target", "pool")
        if target in self.pools:
            replacements = {self.pools[target]: self.owners["target"].pool}
            for key, obj in self._pool_slots():
                if key == target or key not in self.pools:
                    continue
                old = self.pools[key]
                if old not in replacements and allocate is not None:
                    replacements[old] = allocate()
                if old in replacements:
                    setattr(obj, key[1], replacements[old])
        current = self.pool_tokens()
        if current.keys() != self.pools.keys() or retired.intersection(current.values()):
            raise RuntimeError("graph pool missing or retired handle reused")
        remap = {old: current[k] for k, old in self.pools.items()}
        if (len(set(remap.values())) != len(remap)
                or any(remap[old] != current[k] for k, old in self.pools.items())):
            raise RuntimeError("graph pool sharing changed")
        self.pools = current

    def capture_schedule(self):
        # The manager may still replay exactly the old graph even though the
        # next capture would already use a different descriptor sequence.
        schedule = {}
        for name in self.active():
            table = _storage(self.owners[name]).get("_capture_descs")
            if isinstance(table, dict):
                schedule[name] = _signature([(_data(mode), [descriptor(d) for d in descs])
                                             for mode, descs in table.items()])
        return schedule

    def scan(self, programs=None):
        current = dict(owners(self.runner))
        if (current.keys() != self.owners.keys() or any(
                current[k] is not m or segments(m) is not self.wrappers[k]
                for k, m in self.owners.items())):
            raise RuntimeError("graph manager changed")
        rows = {}
        for name, manager in current.items():
            for desc, program in getattr(manager, "graphs", {}).items():
                # Multimodal encoder managers can key their programs by a
                # different type of budget. Never treat those as decoder tokens.
                if not hasattr(desc, "num_tokens"):
                    continue
                key = self._add(rows, name, "full", desc)
                if programs is not None:
                    programs[key] = _identity(program)
            wrapper = self.wrappers[name]
            if wrapper is not None:
                for key, entry in wrapper.entries.items():
                    if entry.capture is not None:
                        label = self._add(rows, name, "segmented", entry.batch_descriptor, dispatch=key)
                        if programs is not None:
                            _capture_programs(programs, label, entry.capture)
        return rows

    def same_programs(self, current):
        """Never transfer replay counts to a new program with the same dispatch key."""
        if current.keys() != self.programs.keys():
            return False
        for key, old in self.programs.items():
            now = current[key]
            if type(old) is int:
                if type(now) is not int or old != now:
                    return False
            elif type(now) is int or old() is None or old() is not now():
                return False
        return True

    @staticmethod
    def _fields(desc, dispatch=None):
        data = descriptor(desc)
        if type(data.get("num_tokens")) is not int or data["num_tokens"] <= 0:
            raise ValueError("missing graph token count")
        if dispatch is not None and dispatch != desc:
            # V2 uses (BatchDescriptor, key_fn(...)) to distinguish MTP branches.
            if type(dispatch) is not tuple or len(dispatch) != 2 or dispatch[0] != desc:
                raise ValueError("unknown segmented graph dispatch key")
            data["dispatch_key"] = _data(dispatch[1])
        return data

    def _add(self, rows, name, kind, desc, dispatch=None):
        data = self._fields(desc, dispatch)
        row = {"owner": name, "kind": kind, "num_tokens": data["num_tokens"], "fields": data}
        key = name, kind, _signature(data)
        if key in rows:
            raise ValueError("distinct graph programs have an identical execution descriptor")
        rows[key] = row
        return key

    def key(self, owner, kind, entry):
        if kind == "segmented":
            # Look up the live entry, never keep a reference to an old capture.
            entries = self.wrappers[owner].entries
            dispatch = next((k for k, value in entries.items() if value is entry), None)
            if dispatch is None:
                raise RuntimeError("unknown segmented graph entry")
            data = self._fields(entry.batch_descriptor, dispatch)
        else:
            data = self._fields(entry)
        key = owner, kind, _signature(data)
        if key not in self.labels:
            raise RuntimeError("unexpected graph descriptor at " + owner)
        return self.labels[key]

    def active(self):
        return {row["owner"] for row in self.rows.values()}

    def entries(self):
        """Bind replay to the actual program in each manager, without pinning old graphs."""
        result = {}
        for name, manager in self.owners.items():
            for desc, program in getattr(manager, "graphs", {}).items():
                if hasattr(desc, "num_tokens"):
                    result[self.key(name, "full", desc)] = id(program)
            wrapper = self.wrappers[name]
            if wrapper is not None:
                for entry in wrapper.entries.values():
                    if entry.capture is not None:
                        result[self.key(name, "segmented", entry)] = id(entry.capture)
        return result

    def capture_owners(self, receivers):
        """Narrow only a group wholly owned by one of two separate model trees."""
        active = self.active()
        draft = {name for name in active if name.partition(".")[0] == "draft"}
        if not draft or active != draft | {"target"}:
            return ()
        fields = _storage(self.runner)
        models = (fields.get("model"), _storage(fields.get("speculator")).get("model"))
        if any(m is None for m in models) or models[0] is models[1]:
            return ()
        wanted = {id(obj) for obj in receivers}
        if not wanted:
            return ()
        for name in active:
            wrapper = self.wrappers[name]
            model = models[1] if name in draft else models[0]
            if wrapper is not None and _storage(wrapper).get("runnable") is not model:
                return ()
        target_hits, draft_hits = (_model_members(m, wanted) for m in models)
        if target_hits == wanted and draft_hits == set():
            return ("target",)
        if draft_hits == wanted and target_hits == set():
            return tuple(sorted(draft))
        return ()

    def unverified(self):
        """An enabled encoder may have no graphs yet, or use non-token budgets."""
        active = self.active()
        unknown = []
        for name, manager in self.owners.items():
            fields = _storage(manager)
            if ("budget_graphs" in fields and (fields["budget_graphs"] or fields.get("graph_pool") is not None)
                    or any(not hasattr(d, "num_tokens") for d in getattr(manager, "graphs", {}))
                    or name not in active and getattr(manager, "_graphs_captured", False)):
                unknown.append(name)
        # release_graphs() and sleep() can clear process-wide weak registries.
        # A live unrelated capture must never be erased by this transaction.
        known = {id(w) for w in self.wrappers.values() if w is not None}
        for package, cls in (("vllm.compilation.breakable_cudagraph", "BreakableCUDAGraphWrapper"),
                             ("vllm_ascend.compilation.breakable_aclgraph", "BreakableACLGraphWrapper")):
            wrapper = getattr(sys.modules.get(package), cls, None)
            group = getattr(wrapper, "_all_instances", ())
            if any(id(w) not in known and any(_storage(e).get("capture") is not None
                                             for e in _storage(w).get("entries", {}).values()) for w in group):
                unknown.append("untracked_breakable")
                break
        acl = sys.modules.get("vllm_ascend.compilation.acl_graph")
        if any(_storage(e).get("aclgraph") is not None
               for w in getattr(acl, "_acl_graph_wrappers", ())
               for e in _storage(w).get("concrete_aclgraph_entries", {}).values()):
            unknown.append("untracked_aclgraph")
        return sorted(unknown)

    def require_known_scope(self):
        missing = self.unverified()
        if missing:
            raise ValueError("cannot verify graph lifecycle for " + ", ".join(missing))

    def hooks(self, recording):
        paths = {(row["owner"], row["kind"]) for row in self.rows.values()}
        for role, kind in sorted(paths):
            if kind == "full":
                yield role, kind, self.owners[role], "_capture_stream" if recording else "run_fullgraph"
            else:
                yield role, kind, self.wrappers[role], "_capture" if recording else "_replay"


def _standalone_npu_pool(runner, manager, segmented):
    """Ascend V2 without the GPU fault-tolerance package (openEuler 0.34).

    Use the same global pool slot as Platform.get_global_graph_pool. Do not
    attempt to recycle ACL graph state for other backends or partial graphs.
    """
    import torch
    from vllm.platforms import current_platform

    cls = type(current_platform)
    handle = getattr(torch.npu, "graph_pool_handle", None)
    previous = getattr(cls, "_global_graph_pool", None)
    if (segmented or type(manager).__module__ != "vllm_ascend.worker.v2.aclgraph_utils"
            or type(manager).__name__ != "ModelAclGraphManager"
            or getattr(runner, "cudagraph_manager", None) is not manager
            or getattr(manager, "model_runner", None) is not runner
            or getattr(manager, "breakable_cg_runner", None) is not None
            or not callable(handle) or previous is None or getattr(manager, "pool", None) is not previous
            or any(obj is not manager and getattr(obj, "graphs", None) for _, obj in owners(runner))):
        raise ValueError("unsupported standalone Ascend V2 graph pool ownership")

    def renew(owner):
        if (owner is not runner or owner.cudagraph_manager is not manager or manager.graphs
                or manager._graphs_captured or manager.pool is not previous or cls._global_graph_pool is not previous):
            raise RuntimeError("graph ownership changed before pool renewal")
        fresh = handle()
        if fresh is None or fresh == previous:
            raise RuntimeError("graph pool handle was not renewed")
        cls._global_graph_pool = manager.pool = fresh
        if current_platform.get_global_graph_pool() is not fresh:
            raise RuntimeError("platform did not retain the new graph pool")

    return renew


def _capture_programs(programs, label, capture):
    # Breakable captures alternate graph.replay and eager callbacks. Track
    # both the ordered dispatch and the graph owners behind bound methods.
    # Callback lifetimes are independent of graph pool retirement.
    parts = _storage(capture).get("segments")
    if type(parts) not in (list, tuple):
        programs[label] = _identity(capture)
        return
    # A complete capture ends with a graph segment. An unknown callback
    # still has an identity for drift detection, but cannot prove retirement.
    programs[label + (tuple(map(id, parts)),)] = _identity(capture) if len(parts) % 2 else id(capture)
    for index in range(0, len(parts), 2):
        replay = parts[index]
        owner = replay.__self__ if inspect.ismethod(replay) or inspect.isbuiltin(replay) else None
        programs[label + (index,)] = _identity(owner) if owner is not None else id(replay)


def _identity(program):
    try:
        return weakref.ref(program)
    except TypeError:
        # Some backends expose opaque, non-weakrefable programs. Identity is
        # a drift hint only and cannot prove the old program was released.
        return id(program)


def lifecycle(runner, manager, *, segmented=False):
    """Select a complete capability set before releasing anything. Never run HBM fault recovery."""
    try:
        from vllm_ascend.worker.sentinel import graph_recovery
    except ModuleNotFoundError as exc:
        if exc.name != "vllm_ascend.worker.sentinel":
            raise
        graph_recovery = None
        renew = _standalone_npu_pool(runner, manager, segmented)
    else:
        renew = getattr(graph_recovery, "_renew_graph_pool", None)
    release = getattr(manager, "release_graphs", None)
    capture = getattr(runner, "capture_model", None)
    if not callable(release) or not callable(capture):
        if segmented:
            raise ValueError("segmented graphs need release_graphs and capture_model")
        legacy = getattr(graph_recovery, "_recapture_model", None)
        capture = partial(legacy, runner) if callable(legacy) else None
        release = None
    if not callable(renew) or not callable(capture):
        raise ValueError("missing graph pool renewal or capture capability")
    inspect.signature(renew).bind(runner)
    inspect.signature(capture).bind()
    if release is not None:
        inspect.signature(release).bind()
    return release, partial(renew, runner), capture
