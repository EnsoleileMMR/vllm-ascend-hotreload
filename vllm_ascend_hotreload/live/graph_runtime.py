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
from . import piecewise


# The lifecycle adapter invokes this Runner method once around the whole plan.
# It is not a model body recorded on every device stream.
CAPTURE_DRIVER = "runner.capture_model"


def capture_only(sites, runner):
    """The V2 capture orchestrator remains Python outside the compiled model."""
    graph = {key: t for key, t in sites.items() if t.in_model and not t.dispatch}
    return (set(graph) == {CAPTURE_DRIVER} and graph[CAPTURE_DRIVER].owner is runner
            and graph[CAPTURE_DRIVER].name == "capture_model")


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
    if "capture_queue" in graph:
        queue = graph["capture_queue"]
        if (not isinstance(queue, dict) or queue.get("restored") is not True
                or any(type(queue.get(k)) is not int for k in ("before", "during", "after"))
                or queue["during"] != 0 or queue["before"] not in (0, 1, 2)
                or queue["before"] != queue["after"]):
            raise ValueError("unverified NPU task queue restoration")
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


def member_coverage(proof, descriptors, generation, sites, recorded, captures, calls, *, observed=False):
    """Account for every stream hit, including each owner of a shared receiver.

    An exclusive receiver can never execute on the other model's stream.
    Within one manager only a separately observed descriptor warmup can
    justify a conditional absence. Eager warmup may run additional instances
    of a method that the stream bypasses for every bucket. These extra calls
    never count as stream hits.
    """
    if (not isinstance(proof, dict) or not sites or len(set(sites)) != len(sites)
            or len(captures) != len(sites) or len(calls) != len(sites)
            or any(type(n) is not int or n < 0 for n in (*calls, *captures))
            or not isinstance(descriptors, dict)
            or type(generation) is not int or generation <= 0
            or type(proof.get("generation")) is not int or proof["generation"] != generation
            or proof.get("inventory") != _signature(descriptors) or proof.get("sites") != sites):
        return False
    roles, matrix, warmup = proof.get("roles"), proof.get("capture"), proof.get("warmup", {})
    if (not isinstance(roles, dict) or not roles.keys() <= set(sites)
            or any(role not in ("target", "draft") for role in roles.values())
            or not isinstance(matrix, dict) or matrix.keys() != recorded.keys()
            or not matrix.keys() <= descriptors.keys() or not isinstance(warmup, dict)
            or warmup and warmup.keys() != matrix.keys()):
        return False
    owners = {descriptors[k]["owner"] for k in matrix}
    inactive = proof.get("inactive", {})
    # Unmodified launchers can be idle or choose a different terminal.
    # Keep their real (possibly zero) counts. Only the separate per-program
    # launch and replay checks can prove execution of the changed code.
    if observed and (inactive or roles or not warmup or len(owners) != 1
                     or any(descriptors[k]["kind"] != "full" for k in matrix)):
        return False
    missing = {s for s, n in zip(sites, captures) if n == 0}
    # Sharing the actual function object does not grant an execution hit.
    # Require a separate full forward at every descriptor and an active
    # peer on the same model. Never transfer credit between graph owners.
    if (not isinstance(inactive, dict)
            or not observed and set(inactive) != missing
            or inactive and (not warmup or len(owners) != 1 or roles
                             or any(descriptors[k]["kind"] != "full" for k in matrix)
                             or any(type(peer) is not str or peer not in sites or peer in inactive
                                    for peer in inactive.values()))):
        return False
    if roles and ("target" not in owners or len(owners) < 2
                  or any(name != "target" and name.partition(".")[0] != "draft" for name in owners)):
        return False
    warm_only = proof.get("warmup_only", [])
    if (type(warm_only) is not list or any(type(s) is not str for s in warm_only)
            or len(set(warm_only)) != len(warm_only) or not set(warm_only) <= inactive.keys()
            or "warmup_only" in proof and not warm_only):
        return False
    indices = {s: i for i, s in enumerate(sites)}
    isolated = proof.get("capture_only")
    if "capture_only" in proof and (not isinstance(isolated, str) or isolated not in indices
            or not warmup or isolated in inactive or observed or roles or len(owners) != 1
            or any(descriptors[k]["kind"] != "full" for k in matrix)):
        return False
    peers = {indices[s]: indices[inactive[s]] for s in warm_only}
    expected = [{owner for owner in owners if s not in roles or roles[s] == owner.partition(".")[0]}
                for s in sites]
    seen = [set() for _ in sites]
    totals = [0] * len(sites)
    warmed = [0] * len(sites)
    for key, row in matrix.items():
        owner = descriptors[key]["owner"]
        if (type(row) is not list or len(row) != len(sites)
                or any(type(n) is not int or n < 0 for n in row)
                or type(recorded[key]) is not int or sum(row) != recorded[key]):
            return False
        if warmup and ({"dispatch_key", "acl_piece"} & descriptors[key]["fields"].keys()
                       or type(warmup[key]) is not list or len(warmup[key]) != len(sites)
                       or any(type(n) is not int or n < 0 for n in warmup[key])):
            return False
        for i, count in enumerate(row):
            if warmup:
                prior = warmup[key][i]
                if sites[i] == isolated:
                    if prior or count <= 0:
                        return False
                elif i in peers:
                    if count != 0 or prior == 0 or row[peers[i]] == 0:
                        return False
                elif prior != count and not observed:
                    return False
                warmed[i] += prior
            if count:
                totals[i] += count
                seen[i].add(owner)
            elif owner in expected[i] and not warmup:
                return False
    return (all(got == (set() if site in missing else want)
                for site, got, want in zip(sites, seen, expected)) and totals == captures
            and all(n + w <= bound for n, w, bound in zip(totals, warmed, calls)))


def capture_ok(worker, targets, shapes, capture, *, aot=False):
    """Validate the same evidence before publishing and in offline receipts."""
    stats = worker["active"]["stats"]
    by_site = stats["member_captures"]
    recorded = worker["recordings"]
    scoped = "member_recordings" in stats
    marker = worker.get("graph", {}).get("member_stamp")
    if scoped != (marker is not None) or scoped and marker != _signature(stats["member_recordings"]):
        return False
    if aot:
        from .aot_shapes import valid_routes
        # The Python members run inside Dynamo while tracing. What runs on
        # each stream is the new executable; never substitute the former for
        # the latter, or give credit for an ordinary eager warmup.
        proof = stats.get("aot")
        hits = stats["member_calls"]
        helpers = stats.get("joint", {}).get("helpers", {})
        graph = worker["graph"]
        pieces = sorted(k for k, row in graph.get("descriptors", {}).items() if "acl_piece" in row["fields"])
        return bool(not scoped and isinstance(proof, dict) and proof.get("kind") == "vllm_aot"
                    and valid_routes(proof, graph, shapes)
                    and proof.get("helpers", {}) == helpers
                    and all(type(n) is int and n > 0 for n in helpers.values())
                    and worker.get("compiled") is True and proof.get("pieces", []) == pieces
                    and ((graph["kind"] == "full" and not pieces) or
                         (graph["kind"] in ("mixed", "segmented") and pieces and
                          all(r["kind"] == "full" or "acl_piece" in r["fields"]
                              for r in graph["descriptors"].values())))
                    and proof.get("variant") == worker["active"]["digest"]
                    and proof.get("fresh") is True and proof.get("bound") is True
                    and type(proof.get("warmups")) is int and proof["warmups"] > 0
                    and capture == set(targets) and targets and shapes
                    and len(hits) == len(targets) and hits == proof.get("traced")
                    and all(type(n) is int and n > 0 for n in hits) and sum(hits) == stats["calls"]
                    and by_site == [0] * len(hits) and stats["capture_calls"] == 0
                    and isinstance(recorded, dict) and set(recorded) == shapes
                    and proof.get("recordings") == recorded
                    and all(type(n) is int and n > 0 for n in recorded.values())
                    and type(worker["capture_hits"]) is int and sum(recorded.values()) == worker["capture_hits"])
    if "aot" in stats:
        return False
    driver = CAPTURE_DRIVER in capture
    body = capture - {CAPTURE_DRIVER}
    if driver:
        if (type(stats.get("driver_calls")) is not int or stats["driver_calls"] != 1
                or CAPTURE_DRIVER not in targets or len(stats["member_calls"]) != len(targets)
                or stats["member_calls"][targets.index(CAPTURE_DRIVER)] != 1):
            return False
    elif stats.get("driver_calls"):
        return False
    observed = False
    if scoped:
        graph = worker.get("graph", {})
        sites = [k for k in targets if k in body]
        isolated = stats["member_recordings"].get("capture_only")
        if isolated:
            joint = stats.get("joint") or {}
            paths = joint.get("paths") or {}
            names = set(joint.get("in_graph", ()))
            if (driver or not names or not names <= joint.get("branch_reads", {}).keys()
                    or paths.get("generation") != graph.get("rebuilds") or paths.get("capture_baseline")
                    or any(paths.get(k) != dict.fromkeys(shapes, {}) for k in ("capture", "warmup"))):
                return False
        if stats["member_recordings"].get("warmup_only") and not isolated:
            # A fused-away Python receiver cannot certify any kernel.
            # Require the joint terminals themselves on every descriptor.
            joint = stats.get("joint") or {}
            records = joint.get("recordings", {})
            if any(type(records.get(label, {}).get(name)) is not int or records[label][name] <= 0
                   for label in shapes for name in joint.get("in_graph", ())):
                return False
        if stats.get("jit_observers") and not driver and set(sites) == set(targets):
            from .jit_scope import verified_observers
            observed = verified_observers(stats, sites)
            if observed:
                joint = stats["joint"]
                paths = joint.get("paths", {})
                if (set(joint["in_graph"]) != joint["launches"].keys()
                        or set(joint["recordings"]) != shapes or set(paths.get("capture", {})) != shapes
                        or paths.get("generation") != graph["rebuilds"]):
                    return False
        if (not isinstance(graph, dict) or not isinstance(recorded, dict) or len(sites) != len(body)
                or len(by_site) != len(targets) or len(stats["member_calls"]) != len(targets)
                or not member_coverage(stats["member_recordings"], graph.get("descriptors"),
                                       graph.get("rebuilds"), sites, recorded,
                                       [n for k, n in zip(targets, by_site) if k in body],
                                       [n for k, n in zip(targets, stats["member_calls"]) if k in body],
                                       observed=observed)
                or type(worker["capture_hits"]) is not int
                or stats["member_recordings"].get("warmup_only") and driver
                or worker["capture_hits"] < (sum(recorded.values()) + int(driver) +
                                             sum(sum(r) for r in stats["member_recordings"].get("warmup", {}).values()))):
            return False
    active_body = body - stats["member_recordings"].get("inactive", {}).keys() if scoped else body
    if observed:
        active_body = {key for key, n in zip(targets, by_site) if n}
    return bool(shapes and capture and capture <= set(targets) and len(by_site) == len(targets)
                and len(stats["member_calls"]) == len(targets)
                and all(type(n) is int and type(calls) is int and 0 <= n <= calls
                        and (n >= (1 if scoped else len(shapes)) if key in active_body else n == 0)
                        for n, key, calls in zip(by_site, targets, stats["member_calls"]))
                and type(worker["capture_hits"]) is int and (worker["capture_hits"] > 0 or observed)
                and type(stats["capture_calls"]) is int and isinstance(recorded, dict)
                and set(recorded) == shapes
                and all(type(n) is int and (scoped or (n > 0 if body else n == 0)) for n in recorded.values())
                and sum(recorded.values()) <= min(worker["capture_hits"] - int(driver), stats["capture_calls"])
                and sum(by_site) == stats["capture_calls"])


def _label(row, counts):
    size = row["num_tokens"]
    if counts[size] == 1:
        return str(size)
    return f"{size}-{_signature(row)}"


def prefill_keyed(row):
    """Does replay require a token budget instead of a uniform request count?"""
    fields = row["fields"]
    return (row["kind"] == "segmented" or fields.get("num_reqs", row["num_tokens"]) is None
            or ("uniform_token_count" in fields and fields["uniform_token_count"] is None
                and fields.get("max_query_len") is None))


def dispatch_summary(graphs):
    """Summarize the resident programs, independent of the requested CLI mode."""
    rows = [row for g in graphs for row in g.get("descriptors", {}).values()]
    if not rows or not all("fields" in row and "kind" in row and "num_tokens" in row for row in rows):
        return {}
    token = sum(prefill_keyed(row) for row in rows)
    result = {"token_keyed": token, "uniform_requests": len(rows) - token}
    modes = {g.get("effective_mode") for g in graphs}
    if None not in modes:
        result["effective_modes"] = sorted(modes)
    return result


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
            if prefill_keyed(row):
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

    def including(self, waves):
        """Use identical requests on two inventories without transferring replay credit."""
        return Verification(tuple(sorted(set(self.waves).union(waves))), self.expected, self.inventory)

    def preview(self, prepared):
        """Try new intermediate decode buckets inside the existing request budget."""
        from .activation import FIRST_WAVE_ROWS
        sizes = prepared[0].get("capture_requests")
        if (type(sizes) is not list or not 0 < len(sizes) <= FIRST_WAVE_ROWS
                or any(r.get("capture_requests") != sizes for r in prepared)
                or any(tokens for _, tokens in self.waves)):
            return None
        upper = max(n for n, _ in self.waves)
        extra = {(n, 0) for n in sizes if type(n) is int and 1 < n < upper} - set(self.waves)
        if extra and sum(n for n, _ in extra) <= upper * 2:
            return self.including(extra)
        return None


def plan_transition(before, after):
    """Return a portable identity for a verified driver-initiated FULL graph transition."""
    marker = after.get("plan_change")
    if (not isinstance(marker, dict) or before.get("kind") != "full" or after.get("kind") != "full"
            or not after.get("ready") or after.get("unverified_owners") or after.get("retained_baseline")
            or not before.get("descriptors") or not after.get("descriptors")
            or before.get("owners") != after.get("owners")
            or {r["owner"] for r in before["descriptors"].values()}
            != {r["owner"] for r in after["descriptors"].values()}
            or marker.get("generation") != after["rebuilds"] or after["rebuilds"] != before["rebuilds"] + 1
            or marker.get("before") != _signature(before["descriptors"])
            or marker.get("after") != _signature(after["descriptors"])
            or marker.get("dispatch") == marker.get("prior_dispatch")
            or any(type(marker.get(k)) is not str or len(marker[k]) != 24
                   or any(ch not in "0123456789abcdef" for ch in marker[k])
                   for k in ("dispatch", "prior_dispatch"))):
        return None
    return marker["before"], marker["after"], marker["dispatch"], marker["prior_dispatch"]


def verified_transition(result, runtime, parent=None):
    """Bind a driver's old inventory, retry and new graph to each worker receipt."""
    steps = ("before", "after", "dispatch", "prior_dispatch")
    info, retry = result.get("graph_transition"), result.get("graph_expansion")
    workers = result["workers"]
    prior = parent.get("graph_transition") if parent else None
    if info is None:
        return not (prior or retry or any(w["graph"].get("plan_change") for w in workers))
    if (CAPTURE_DRIVER not in runtime.get("capture_targets", ()) or runtime.get("capture_owners")
            or len(info["generations"]) != len(workers) or len(result["before"]["replay"]) != len(workers)):
        return False
    key = tuple(info[k] for k in steps)
    if parent and (not prior or tuple(prior[k] for k in steps) != (key[1], key[0], key[3], key[2])):
        return False
    old_labels = evidence_keys(info["previous"])
    for rank, worker in enumerate(workers):
        previous = {**info["previous"], "rebuilds": info["generations"][rank]}
        replay = result["before"]["replay"][rank]
        if (type(previous["rebuilds"]) is not int or previous["rebuilds"] < 0
                or plan_transition(previous, worker["graph"]) != key or set(replay) != old_labels
                or any(type(n) is not int or n < 1 for n in replay.values())):
            return False
    waves, initial = info["waves"], info["initial_waves"]
    if (not initial or any(type(n) is not int or n < 1 or type(length) is not int or length < 0
                           for n, length in waves)
            or list(map(tuple, waves)) != sorted(set(map(tuple, waves)))
            or not set(map(tuple, initial)) <= set(map(tuple, waves))
            or any(len(result[phase]["waves"]) != len(waves) for phase in ("before", "after"))):
        return False
    if retry is None:
        return initial == waves
    aborted = retry["aborted"]["worker"]
    return bool(not parent and len(initial) < len(waves) and retry["attempt"] in (1, 2)
                and retry["before"] == retry["restored"] and retry["before"]["output"] and retry["before"]["logits"]
                and len(aborted) == len(workers) and all(
                    a["stage"] == "clean" and a["rank"] == w["rank"] and a["pid"] == w["pid"]
                    and a["epoch"] + 1 == w["epoch"] for a, w in zip(aborted, workers)))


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
    # Match AclGraphSleepWakeupManager.reset_graph_manager: a speculator
    # can own a CudaGraphManager under *any* direct attribute. Resolve only
    # the already loaded base class, without invoking a lazy import.
    module = sys.modules.get("vllm.v1.worker.gpu.cudagraph_utils")
    base = vars(module).get("CudaGraphManager") if module is not None else None
    seen, paths = set(), set()
    for role, obj in roots:
        fields = runner_fields if obj is runner else _storage(obj)
        suffixes = ("cudagraph_manager", "aclgraph_manager")
        keys = sorted(k for k in fields if type(k) is str and k.endswith(suffixes))
        if role == "draft" and isinstance(base, type):
            # Prefer known names over aliases to keep receipt labels stable.
            keys.extend(sorted(k for k, value in fields.items()
                               if type(k) is str and not k.endswith(suffixes)
                               and any(c is base for c in type.__getattribute__(type(value), "__mro__"))))
        for key in keys:
            manager = fields[key]
            if manager is None or id(manager) in seen:
                continue
            seen.add(id(manager))
            path = role if key == "cudagraph_manager" else role + "." + key
            if path in paths:
                raise ValueError("ambiguous graph manager path " + path)
            paths.add(path)
            yield path, manager


def segments(manager):
    if getattr(manager, "use_breakable_cg", False):
        return getattr(manager, "breakable_cg_runner", None)


def model_root(owner):
    fields = _storage(owner)
    if "model" in fields:
        return fields["model"]
    children = fields.get("_modules")
    if type(children) in (dict, OrderedDict):
        return children.get("model")


def registered_layers(root):
    """Read PyTorch registrations, including ModuleList, without running model code."""
    seen, todo, edges = set(), [("", root)], 0
    while todo:
        label, obj = todo.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        fields = _storage(obj)
        children = fields.get("_modules", {})
        if type(children) not in (dict, OrderedDict):
            raise ValueError("unknown model registration table")
        edges += len(children) + len(fields)
        if len(seen) > _MAX_OBJECTS or edges > _MAX_ENTRIES:
            raise ValueError("model graph exceeds discovery budget")
        yield label, obj, fields
        for key, child in children.items():
            if type(key) is not str or not key or "." in key:
                raise ValueError("ambiguous registered layer")
            if child is not None and id(child) not in seen:
                todo.append((label + "." + key, child))


def _model_members(root, wanted):
    """Also check direct plan fields without following their contents."""
    hits = set()
    for _, obj, storage in registered_layers(root):
        if id(obj) in wanted:
            hits.add(id(obj))
        hits.update(wanted.intersection(map(id, storage.values())))
    return hits


class GraphInventory:
    """Keep graph descriptions only, so the old device programs can die before recapture."""
    def __init__(self, runner):
        self.runner = runner
        self.owners = dict(owners(runner))
        self.wrappers = {key: segments(m) for key, m in self.owners.items()}
        self.pieces = piecewise.discover(runner, self.owners.get("target"))
        self.programs = {}
        self.rows = self.scan(self.programs)
        self.piece_keys = frozenset(k for k, row in self.rows.items() if "acl_piece" in row["fields"])
        self.schedule = self.capture_schedule()
        self.pools = self.pool_tokens()
        counts = Counter(row["num_tokens"] for row in self.rows.values())
        self.labels = {k: _label(row, counts) for k, row in self.rows.items()}
        self.descriptors = {self.labels[k]: row for k, row in self.rows.items()}
        if len(self.descriptors) != len(self.rows):
            raise ValueError("graph descriptor label collision")
        # V2 builds a PIECEWISE BatchDescriptor from exactly the token budget
        # and active adapter count. An MTP branch or partition needs more data.
        self._breakable = {}
        for label, row in self.descriptors.items():
            data = row["fields"]
            if row["kind"] == "segmented" and type(data.get("num_active_loras")) is int:
                selector = row["owner"], row["num_tokens"], data["num_active_loras"]
                ambiguous = selector in self._breakable or "dispatch_key" in data or "acl_piece" in data
                self._breakable[selector] = None if ambiguous else label

    def _pool_slots(self):
        for index, wrapper in piecewise.owners(self.runner, self.pieces):
            yield (f"target.piece.{index}", "graph_pool"), wrapper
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
        for index, desc, program in piecewise.entries(self.runner, self.pieces):
            key = self._add(rows, "target", "segmented", desc, piece=index)
            if programs is not None:
                programs[key] = _identity(program)
        return rows

    def same_programs(self, current, baseline=None):
        """Never transfer replay counts to a new program with the same dispatch key."""
        baseline = self.programs if baseline is None else baseline
        if current.keys() != baseline.keys():
            return False
        for key, old in baseline.items():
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

    def _add(self, rows, name, kind, desc, dispatch=None, *, piece=None):
        data = self._fields(desc, dispatch)
        if "acl_piece" in data:
            raise ValueError("ambiguous ACL program identity")
        if piece is not None:
            data["acl_piece"] = piece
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

    def warmup_key(self, owner, desc):
        """Match V2's execution descriptor to a unique Breakable batch descriptor."""
        if getattr(getattr(desc, "cg_mode", None), "name", None) != "PIECEWISE":
            return self.key(owner, "full", desc)
        fields = self._fields(desc)
        return self._breakable.get((owner, fields["num_tokens"], fields.get("num_active_loras")))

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

    def receiver_roles(self, receivers):
        """Classify only exclusive receivers. A shared or unknown one still owes both trees."""
        active = self.active()
        draft = {name for name in active if name.partition(".")[0] == "draft"}
        if not draft or active != draft | {"target"}:
            return {}
        fields = _storage(self.runner)
        models = (model_root(self.runner), model_root(fields.get("speculator")))
        if any(m is None for m in models) or models[0] is models[1]:
            return {}
        wanted = {id(obj) for obj in receivers}
        if not wanted:
            return {}
        for name in active:
            wrapper = self.wrappers[name]
            model = models[1] if name in draft else models[0]
            if wrapper is not None and _storage(wrapper).get("runnable") is not model:
                return {}
        try:
            target_hits, draft_hits = (_model_members(m, wanted) for m in models)
        except ValueError:
            return {}
        return {key: "target" if key in target_hits else "draft" for key in target_hits ^ draft_hits}

    def capture_owners(self, receivers):
        """Narrow the entire recording plan only for a single exclusive model tree."""
        receivers = tuple(receivers)
        roles = self.receiver_roles(receivers)
        selected = {roles.get(id(obj)) for obj in receivers}
        if selected == {"target"}:
            return ("target",)
        if selected == {"draft"}:
            return tuple(sorted(self.active() - {"target"}))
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
        known_acl = {id(w) for _, w in piecewise.owners(self.runner, self.pieces)}
        if any(_storage(e).get("aclgraph") is not None
               for w in piecewise.registry() if id(w) not in known_acl
               for e in _storage(w).get("concrete_aclgraph_entries", {}).values()):
            unknown.append("untracked_aclgraph")
        return sorted(unknown)

    def require_known_scope(self):
        missing = self.unverified()
        if missing:
            raise ValueError("cannot verify graph lifecycle for " + ", ".join(missing))

    def hooks(self, recording):
        paths = {(row["owner"], row["kind"]) for k, row in self.rows.items() if k not in self.piece_keys}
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


def _adaptive_recapture(driver, runner):
    # The native sentinel temporarily masks profiling. Do not let a leaked
    # instance override silently disable adaptive verification after a trial.
    key = "profile_adaptive_verification"
    missing = object()
    original = vars(runner).get(key, missing)
    try:
        return driver(runner)
    finally:
        if vars(runner).get(key, missing) is not original:
            if original is missing:
                vars(runner).pop(key, None)
            else:
                vars(runner)[key] = original
            raise RuntimeError("native recapture did not restore adaptive profiling")


def recovery_module():
    """A coordinated fault-recovery package is optional for native V2 graphs."""
    try:
        from vllm_ascend.worker.sentinel import graph_recovery
    except ImportError as exc:
        if exc.name not in ("vllm_ascend.worker.sentinel", "vllm_ascend.worker.sentinel.graph_recovery"):
            raise
        return None
    return graph_recovery


def _native_pool_renewal(runner, manager, release, capture):
    """Use the standalone pool allocation protocol from vLLM graph profiling.

    Only a fully accounted target can use this path. The ordinary graph
    transaction retires all programs and invokes the native sleep cleanup
    before this callback. Never bootstrap profile KV or call sleep on a Worker.
    """
    from vllm.platforms import current_platform as platform
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
    from vllm_ascend.device_allocator.sleep_mem_optimized import AclGraphSleepWakeupManager, acl_graph
    from vllm_ascend.compilation.breakable_aclgraph import BreakableACLGraphWrapper

    cls = type(platform)
    previous = getattr(cls, "_global_graph_pool", None)
    allocate = getattr(platform, "graph_pool_handle", None)
    if (CudaGraphManager not in type(manager).__mro__ or getattr(manager, "model_runner", None) is not runner
            or getattr(runner, "cudagraph_manager", None) is not manager
            or len(list(owners(runner))) != 1 or getattr(runner, "speculator", None) is not None
            or getattr(release, "__self__", None) is not manager or getattr(capture, "__self__", None) is not runner
            or previous is None or previous is not getattr(manager, "pool", None)
            or not callable(allocate) or platform.device_type != "npu"
            or getattr(acl_graph, "_acl_graph_wrappers", None) is None or list(acl_graph._acl_graph_wrappers)
            or list(getattr(BreakableACLGraphWrapper, "_all_instances", ()))
            or getattr(manager, "breakable_cg_runner", None) is not None):
        raise ValueError("unverified standalone graph pool ownership")
    # This native protocol stores attention tasks and workspace in global
    # tables. Clearing manager.graphs alone would leave stale task handles.
    for name in ("clear_all_attention_workspaces", "reset_all_graph_params", "sleep"):
        method = getattr(AclGraphSleepWakeupManager, name, None)
        if not callable(method):
            raise ValueError("missing native attention cleanup: " + name)
        inspect.signature(method).bind(*([None] if name == "sleep" else []))

    def renew(owner):
        if (owner is not runner or manager.pool is not previous or cls._global_graph_pool is not previous
                or manager.graphs or manager._graphs_captured):
            raise RuntimeError("native pool changed or graph programs remain")
        fresh = allocate()
        if fresh is None or fresh is previous:
            raise RuntimeError("native graph pool did not renew")
        cls._global_graph_pool = manager.pool = fresh

    return renew


def lifecycle(runner, manager, *, segmented=False):
    """Select a complete capability set before releasing anything. Never run HBM fault recovery."""
    graph_recovery = recovery_module()
    renew = getattr(graph_recovery, "_renew_graph_pool", None)
    release = getattr(manager, "release_graphs", None)
    capture = getattr(runner, "capture_model", None)
    if not callable(release) or not callable(capture):
        if segmented:
            raise ValueError("segmented graphs need release_graphs and capture_model")
        legacy = getattr(graph_recovery, "_recapture_model", None)
        capture = partial(legacy, runner) if callable(legacy) else None
        # A full-graph manager may expose its release API before the runner
        # exposes capture_model. Keep it for all-owner retirement.
        if not callable(release):
            release = None
    if renew is None and not segmented and callable(release) and callable(capture):
        renew = _native_pool_renewal(runner, manager, release, capture)
    if not callable(renew) or not callable(capture):
        raise ValueError("missing graph pool renewal or capture capability")
    inspect.signature(renew).bind(runner)
    inspect.signature(capture).bind()
    if _storage(runner).get("adaptive_verification") is not None:
        # A normal capture_model() would re-profile against committed KV
        # and overwrite live cost curves. Reuse the framework retry driver.
        driver = getattr(graph_recovery, "_recapture_model", None)
        if not callable(driver) or not callable(getattr(runner, "profile_adaptive_verification", None)):
            raise ValueError("missing safe adaptive graph recapture capability")
        inspect.signature(driver).bind(runner)
        capture = partial(_adaptive_recapture, driver, runner)
    if release is not None:
        inspect.signature(release).bind()
    return release, partial(renew, runner), capture
