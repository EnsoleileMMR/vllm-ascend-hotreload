"""Revision-local evidence for captured programs. Never owns device objects."""
from collections import Counter
from contextlib import contextmanager
from functools import wraps
import re
import sys
from threading import local
from types import FunctionType
from weakref import ref

from .bindings import Slots


def _positive(n):
    return type(n) is int and n > 0


def _programs(row):
    return (isinstance(row, dict) and bool(row) and all(
        type(h) is str and re.fullmatch("[a-f0-9]{64}", h) and _positive(n) for h, n in row.items()))


def boundary_kernels(recipe, launcher=None):
    """Only compare a pre-existing JIT branch of an unchanged launcher."""
    from ..managed.changes import _closure
    changes = {d["symbol"]: d for d in recipe["changes"]}
    eligible = {d["symbol"] for d in changes.values() if d["kind"] == "triton"
                and d["operation"] in ("modify", "rebuild") and not d.get("previous_kind")}
    allowed = set()
    for name, entry in changes.items():
        if (launcher and name != launcher or entry["operation"] != "observe" or entry["kind"] != "python"):
            continue
        deps = _closure(recipe.get("dependencies", {}), [name]) - {name}
        # A simultaneous edit to another dispatcher is irrelevant. An edit
        # inside this dispatcher's comparison chain invalidates the control.
        if any(key not in eligible and changes.get(key, {}).get("kind") != "constant" for key in deps):
            continue
        group = eligible.intersection(deps, recipe["launches"])
        if len(group) >= 2:
            allowed.update(group)
    return sorted(allowed)


def boundary_counts(joint):
    """Additional device runs are never counted as graph executions."""
    paths = joint.get("paths") or {}
    rows = paths.get("boundaries", {})
    counts, programs = Counter(), Counter()
    if rows:
        if (paths.get("basis") != "operator" or not isinstance(rows, dict)
                or len(rows) not in (2, 4) or not all(
                    isinstance(k, str) and k.isdecimal() and 0 < int(k) <= 4096 for k in rows)):
            raise ValueError("invalid operator boundary evidence")
        ordered = sorted(map(int, rows))
        if any(y != x + 1 for x, y in zip(ordered[::2], ordered[1::2])):
            raise ValueError("missing operator boundary pair")
        for sample in rows.values():
            old, new = sample["before"], sample["after"]
            if (sample["equal"] is not True or not new or old.keys() != new.keys()
                    or not new.keys() <= set(joint.get("boundary_kernels", joint.get("parameters", {})))):
                raise ValueError("unverified operator boundary")
            for key, calls in new.items():
                if not _programs(calls) or not _programs(old[key]):
                    raise ValueError("missing boundary program")
                counts[key] += sum(calls.values())
                programs.update(calls)
    return counts, programs


def dispatched_program(compiled):
    """Resolve the variant *after* launch, before the next call on this thread.

    Triton-Ascend BatchKernel.hash and .function describe its primary variant.
    Its thread-local dispatch report identifies which variant actually ran.
    Empty grids and compile-only runs do not provide execution evidence.
    """
    attrs = getattr(compiled, "__dict__", {})
    if not {"baseline", "candidate", "block_batching"} <= attrs.keys():
        return compiled
    report = getattr(compiled, "last_launch", None)
    if not isinstance(report, dict) or report.get("plan_id") != getattr(compiled, "hash", None):
        return None
    choice = (report.get("runtime_status"), report.get("owner"))
    if choice == ("BASELINE_SELECTED", "baseline"):
        return attrs["baseline"]
    if choice == ("APPLIED", "block_batching"):
        return attrs["candidate"]


def _matches(reference, capture, fallbacks=None, *, full=False):
    """A partial operator replay may omit only symbols present in every graph."""
    if not capture or not isinstance(reference, dict) or reference.keys() != capture.keys():
        return False
    dense = set.intersection(*(set(row) for row in capture.values()))
    fallbacks = {} if fallbacks is None else fallbacks
    if not isinstance(fallbacks, dict) or not fallbacks.keys() <= capture.keys():
        return False
    observed, normalized = set(), {}
    for label, row in reference.items():
        if not isinstance(row, dict) or not all(_programs(p) for p in row.values()):
            return False
        observed.update(row)
        normalized[label] = row.copy()
        changes = fallbacks.get(label, {})
        if not isinstance(changes, dict) or not changes.keys() <= row.keys():
            return False
        for name, pairs in changes.items():
            if not isinstance(pairs, dict) or not pairs or not pairs.keys() <= row[name].keys():
                return False
            actual = Counter()
            for digest, count in row[name].items():
                target = pairs.get(digest, digest)
                if digest in pairs and (target == digest or target not in capture[label].get(name, {})):
                    return False
                actual[target] += count
            normalized[label][name] = dict(actual)
    if full:
        return normalized == capture
    return all(row == {name: p for name, p in capture[label].items() if name in observed or name not in dense}
               for label, row in normalized.items())


def recording_scope(joint, labels, generation, *, skipped=()):
    """Recompute the obligations before publication and when checking a receipt.

    Conditional coverage requires a selected JIT program, an authenticated
    extension entry or a pinned helper body. Opaque executors stay strict.
    """
    names = set(joint["in_graph"])
    records = joint["recordings"]
    if not names:
        return {}
    if not labels or set(records) != labels:
        raise ValueError("incomplete descriptor coverage")
    paths = joint.get("paths")
    scope = {name: set(labels) for name in names}
    kernels = set()
    native = dict(joint.get("native", {}))
    for name in set(skipped).intersection(joint.get("host_images", {})):
        native.setdefault(name, joint["host_images"][name]["host_sha256"])
    helpers = joint.get("helper_digests", {})
    if (not isinstance(helpers, dict) or not helpers.keys() <= joint.get("helpers", {}).keys()
            or helpers.keys() & (native.keys() | joint["launches"].keys())
            or any(type(s) is not str or not re.fullmatch("[0-9a-f]{64}", s) for s in helpers.values())):
        raise ValueError("invalid pinned helper")
    identities = {**native, **helpers}
    reference = {}
    if paths is not None:
        if (type(paths) is not dict or type(paths.get("generation")) is not int
                or not _positive(generation) or paths["generation"] != generation
                or not isinstance(paths.get("capture"), dict) or set(paths["capture"]) != labels
                or not all(isinstance(row, dict) for row in paths["capture"].values())):
            raise ValueError("stale or inconsistent graph path evidence")
        mode = paths.get("basis", "warmup")
        fallbacks = paths.get("capture_baseline", {})
        if (not isinstance(fallbacks, dict) or fallbacks and (mode not in ("operator", "warmup") or any(
                not isinstance(row, dict) or not row.keys() <= joint["launches"].keys()
                for row in fallbacks.values()))):
            raise ValueError("invalid capture baseline evidence")
        if mode != "complete":
            reference = paths.get(mode)
            if (mode not in ("warmup", "operator")
                    or not _matches(reference, paths["capture"], fallbacks, full=mode == "warmup")):
                raise ValueError("stale or inconsistent graph path evidence")
        kernels = names.intersection(joint["launches"].keys() | identities.keys())
        for key in kernels:
            scope[key] = set()
    totals, needed = Counter(), Counter()
    for label, row in records.items():
        if set(row) != names:
            raise ValueError("missing symbol in capture evidence")
        actual = paths["capture"][label] if paths is not None else {}
        if not actual.keys() <= kernels:
            raise ValueError("unknown kernel in graph path")
        for name, count in row.items():
            if type(count) is not int or count < 0 or (name not in kernels or not reference) and not count:
                raise ValueError("missing joint capture: " + name)
            if name not in kernels:
                continue
            programs = actual.get(name, {})
            if (name in actual and not _programs(programs) or count != sum(programs.values())):
                raise ValueError("on-stream launches differ from capture counts: " + name)
            if count:
                scope[name].add(label)
                factor = 1 + int(name in reference.get(label, {}))
                needed[name] += factor * count
                if name in identities:
                    if programs != {identities[name]: count}:
                        identity = "native image" if name in native else "helper body"
                        raise ValueError(identity + " differs from graph evidence: " + name)
                else:
                    totals.update(programs)
                    totals.update(reference.get(label, {}).get(name, {}))
    outside, additional = boundary_counts(joint)
    if outside and (not outside.keys() <= kernels or not any(scope[k] for k in outside)):
        raise ValueError("operator boundary lacks an active graph path")
    for name in kernels:
        captured = sum(row[name] for row in records.values())
        eager = joint.get("eager_launches", {}).get(name, 0)
        calls = joint["helpers" if name in identities else "launches"][name]
        if (name in skipped and (name in joint["launches"] or name in identities) and reference and not calls
                and not (captured or eager or outside[name] or needed[name])
                and joint["captures"].get(name) == 0):
            # Both control and on-stream recordings omitted this branch. The
            # caller and every descriptor still require separate replay proof.
            continue
        if (not _positive(calls) or type(joint["captures"].get(name)) is not int
                or joint["captures"][name] != captured
                or type(eager) is not int or eager < 0 or not (captured or eager or outside[name])
                or needed[name] + eager + outside[name] > calls):
            raise ValueError("unverified runtime path: " + name)
    if any(not _positive(joint["binaries"].get(h)) or joint["binaries"][h] < totals[h] + additional[h]
           for h in totals.keys() | additional.keys()):
        raise ValueError("missing compiled specialization evidence")
    return scope


def launch_data(metadata):
    # LazyDict.get() may execute user callbacks. The base mapping is enough.
    data = metadata if type(metadata) is dict else getattr(metadata, "data", None)
    return data if type(data) is dict else {}


def _chain():
    # Do not import Triton just for observation, or replace an existing callback.
    knobs = getattr(sys.modules.get("triton"), "knobs", None)
    hooks = getattr(getattr(knobs, "runtime", None), "launch_enter_hook", None)
    if callable(getattr(hooks, "add", None)) and callable(getattr(hooks, "remove", None)):
        return hooks


class CapturePaths:
    """Join one real warmup and its capture by the complete manager descriptor.

    A process-wide HookChain sees unrelated launches too. Match only the
    current thread's observed JIT.run, then verify its returned function
    handle. Keep only per-program digests and counts after each call.
    """

    def __init__(self, symbols, labels, members):
        self.symbols, self.labels, self.members = symbols, labels, members
        self.warmup, self.capture = {}, {}
        self._pending_programs = {}
        self.member_warmup = None
        self.operator, self.boundaries = {}, {}
        self.batches, self.fallbacks = {}, {}
        self.warm_plans, self.warm_fallbacks = {}, {}
        self.reference = None
        self.current = None
        self.warm_piece = None
        self.thread = local()
        self.error = None
        self.events = 0

    def _enter(self, metadata=None, *args, **kwargs):
        frame = getattr(self.thread, "frame", None)
        if frame is not None:
            frame.append(launch_data(metadata).get("function"))

    @contextmanager
    def launch(self):
        old = getattr(self.thread, "frame", None)
        frame = self.thread.frame = []
        try:
            yield frame
        finally:
            self.thread.frame = old

    def note(self, symbol, compiled, binary, on_stream, frame, plan=None, kernel=None):
        if not self.current or symbol not in self.symbols:
            return
        if self.current[0] != bool(on_stream):
            return
        handle = getattr(compiled, "function", None)
        if (len(frame) != 1 or handle is None or not binary or
                not (frame[0] is handle or type(handle) is int and type(frame[0]) is int and handle == frame[0])):
            self.error = "unverified Triton launch: " + symbol
            return
        if plan is not None and self.current[1] is not None:
            self._batch(symbol, plan, compiled, binary, on_stream, kernel)
        self.record(symbol, binary, on_stream)

    def _batch(self, symbol, plan, selected, digest, capture, kernel):
        # Ascend stores BatchKernel AND its plain baseline in the same device
        # cache. Capture can bypass the dynamic dispatcher entirely. Require
        # object identity with the selected plan's baseline and a live cache
        # binding, never infer a link from shape or kernel name.
        label = self.current[1]
        if capture:
            try:
                self.batches[label, symbol, id(selected)] = ref(selected), digest
            except TypeError:
                pass  # Opaque wrappers have to match the actual binary.
            # Warmup precedes capture. Join the weak plan with the
            # program seen on stream, checking the *current* device cache.
            prior = self.warm_plans.get((label, symbol, id(selected)))
            if prior:
                batch = prior[0]()
                if (batch is not None and batch.baseline is selected and batch.candidate is prior[1]()
                        and prior[2] != digest):
                    self._link(self.warm_fallbacks, symbol, kernel, batch, prior[2], digest)
            return
        if plan is selected or selected is not plan.candidate:
            return
        if self.reference is None:
            try:
                key = label, symbol, id(plan.baseline)
                self.warm_plans[key] = ref(plan), ref(selected), digest
            except TypeError:
                pass
            return
        prior = self.batches.get((label, symbol, id(plan.baseline)))
        if not prior or prior[0]() is not plan.baseline or prior[1] == digest:
            return
        self._link(self.fallbacks, symbol, kernel, plan, digest, prior[1])

    def _link(self, links, symbol, kernel, plan, digest, baseline):
        label = self.current[1]
        caches = getattr(kernel, "device_caches", None)
        if not isinstance(caches, dict):
            return
        for row in caches.values():
            if not isinstance(row, tuple) or not row or not isinstance(row[0], dict):
                continue
            programs = row[0].values()
            if any(p is plan for p in programs) and any(p is plan.baseline for p in programs):
                pairs = links.setdefault(label, {}).setdefault(symbol, {})
                if pairs.setdefault(digest, baseline) != baseline:
                    self.error = "inconsistent block batching variants"
                return

    def record(self, symbol, binary, on_stream):
        if not self.current or symbol not in self.symbols:
            return
        capture, label = self.current
        if capture != bool(on_stream):
            return
        row = self.reference if self.reference is not None else (self.capture if capture else self.warmup)[label]
        programs = row.setdefault(symbol, {})
        if binary not in programs:
            self.events += 1
            if self.events > 8192:
                self.error = "capture evidence budget exceeded"
                return
        programs[binary] = programs.get(binary, 0) + 1

    def begin(self, label):
        self.current = None
        if self.labels is None or label in self.labels:
            if label in self.capture:
                self.error = "duplicate capture descriptor"
            self.capture[label] = {}
            self.current = True, label

    def defer_program(self, counts, key):
        """Hold scalar observations only, without pinning a program or its owner."""
        if id(counts) not in self._pending_programs:
            self._pending_programs[id(counts)] = counts, Counter()
        self._pending_programs[id(counts)][1][key] += 1

    def bind_descriptors(self, labels):
        """Resolve a pending FULL plan only after all graph programs are visible."""
        for data in (self.capture, self.warmup, self.member_warmup, self.operator,
                     self.fallbacks, self.warm_fallbacks):
            if data:
                if not data.keys() <= labels.keys():
                    raise ValueError("operator evidence for an unknown graph descriptor")
                bound = {labels[key]: row for key, row in data.items()}
                data.clear()
                data.update(bound)
        for counts, pending in self._pending_programs.values():
            if not pending.keys() <= labels.keys():
                raise ValueError("device program for an unknown graph descriptor")
            counts.update({labels[key]: hits for key, hits in pending.items()})
        self._pending_programs.clear()
        self.labels = set(labels.values())

    def _wrap(self, original, inventory, role):
        def observe(forward_fn, *args, **kwargs):
            self.current = None
            # V2 prepares fresh inputs twice. Bind the *warmup's* descriptor
            # independently rather than guessing from capture order or size.
            label = None
            if type(forward_fn) is FunctionType and forward_fn.__closure__:
                cells = dict(zip(forward_fn.__code__.co_freevars, forward_fn.__closure__))
                if "desc" in cells:
                    desc = None
                    try:
                        desc = cells["desc"].cell_contents
                        label = (inventory._add({}, role, "full", desc) if self.labels is None
                                 else inventory.warmup_key(role, desc))
                    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
                        pass
                    if (inventory.piece_keys and
                            getattr(getattr(desc, "cg_mode", None), "name", None) == "PIECEWISE"):
                        self.warm_piece = desc
                        try:
                            return original(forward_fn, *args, **kwargs)
                        finally:
                            self.warm_piece = None
            if label is None or (self.labels is not None and label not in self.labels):
                return original(forward_fn, *args, **kwargs)
            if label in self.warmup or label in self.capture:
                self.error = "ambiguous warmup descriptor"
            self.warmup[label] = {}
            self.current = False, label
            before = [m.calls for m in self.members]
            warming = self.member_warmup is not None
            if warming:
                # A descriptor whose branch calls none of the edited methods
                # still needs proof that its forward actually ran. Do not
                # infer that from the manager entering the warmup hook.
                streams = [m.capture_calls for m in self.members]
                completed = 0

                @wraps(forward_fn)
                def measured(*a, **kw):
                    nonlocal completed
                    result = forward_fn(*a, **kw)
                    completed += 1
                    return result
            try:
                result = original(measured if warming else forward_fn, *args, **kwargs)
                if warming and completed == 1 and streams == [m.capture_calls for m in self.members]:
                    self.member_warmup[label] = [m.calls - n for m, n in zip(self.members, before)]
                return result
            finally:
                self.current = None
                if (not (warming and label in self.member_warmup)
                        and any(m.calls <= n for m, n in zip(self.members, before))):
                    self.warmup.pop(label, None)
        return observe

    def complete(self):
        return self.capture.keys() == self.labels and all(
            row.keys() == self.symbols for row in self.capture.values())

    @contextmanager
    def direct(self, row, *, label=None, previous=False):
        self.current = False, label
        self.reference = row
        self.thread.previous = previous
        try:
            yield
        finally:
            self.thread.previous = False
            self.reference = self.current = None

    def finish(self, generation):
        if self.error:
            raise ValueError(self.error)
        # Eager prefill and capture may use different decompositions. When
        # every kernel has positive on-stream evidence, retain strict checks
        # without inferring graph multiplicity from the eager path.
        if self.complete():
            return {"generation": generation, "basis": "complete", "capture": self.capture}
        if self.operator:
            if not _matches(self.operator, self.capture, self.fallbacks):
                raise ValueError("operator path changed between direct call and capture")
            return {"generation": generation, "basis": "operator", "operator": self.operator,
                    **({"capture_baseline": self.fallbacks} if self.fallbacks else {}),
                    "capture": self.capture, **({"boundaries": self.boundaries} if self.boundaries else {})}
        if self.warmup.keys() != self.labels or self.capture.keys() != self.labels:
            return None
        if not _matches(self.warmup, self.capture, self.warm_fallbacks, full=True):
            for label, row in self.warmup.items():
                for symbol in sorted(row.keys() | self.capture[label].keys()):
                    lhs, rhs = row.get(symbol, {}), self.capture[label].get(symbol, {})
                    if lhs != rhs:
                        counts = (sum(lhs.values()), sum(rhs.values()))
                        raise ValueError("operator path changed between warmup and capture: "
                                         f"{symbol} at {label} hits={counts} "
                                         f"variants={len(lhs)}/{len(rhs)}")
            raise ValueError("inconsistent variant proof for warmup")
        return {"generation": generation, "warmup": self.warmup, "capture": self.capture,
                **({"capture_baseline": self.warm_fallbacks} if self.warm_fallbacks else {})}


@contextmanager
def observe_paths(joint, inventory, labels, members, candidate=None, *, piece_spans=None):
    """Temporary observation only while admission is closed. Unknown layouts stay strict."""
    names = set(joint.in_graph) if joint else set()
    kernels = names.intersection(joint.launches) if names else set()
    symbols = kernels | names.intersection(getattr(joint, "entries", ()))
    symbols |= names.intersection(getattr(joint, "helper_digests", ()))
    hooks = _chain() if kernels else None
    conditional = (piece_spans is None and getattr(candidate, "capture_members", None)
                   and (len(labels) > 1 or len(members) > 1 or getattr(candidate, "jit_observers", None))
                   and all(hasattr(m, "capture_calls") for m in members))
    if (not (symbols or conditional) or (kernels and hooks is None) or not inventory or not members or not labels
            or any(inventory.descriptors[k]["kind"] != "full" and
                   (piece_spans is not None) != ("acl_piece" in inventory.descriptors[k]["fields"]) for k in labels)
            or getattr(joint, "executors", None)):
        yield None
        return
    trace = CapturePaths(symbols, labels, members)
    if conditional:
        trace.member_warmup = {}
    slots = Slots()
    if piece_spans is not None:
        from .piecewise import observe_launches
        observe_launches(slots, inventory, trace, joint, piece_spans)
    for role in {inventory.descriptors[k]["owner"] for k in labels}:
        manager = inventory.owners[role]
        warmup = getattr(manager, "_warmup_for_capture", None)
        if not callable(warmup):
            yield None
            return
        slots.add(manager, "_warmup_for_capture", trace._wrap(warmup, inventory, role))
    listener = trace._enter
    from .operator_probe import OperatorProbe
    probes = [p for m in members if symbols and (p := OperatorProbe.create(candidate, trace, m))]
    if hooks is not None:
        hooks.add(listener)
    try:
        slots.write(True)
        if symbols:
            joint.trace = trace
        for probe in probes:
            probe.member.observe_args = probe.observe
        yield trace
        if (not trace.error and trace.capture.keys() == trace.labels
                and not trace.complete() and trace.warmup != trace.capture):
            for probe in probes:
                probe.check(joint)
    finally:
        for probe in probes:
            probe.member.observe_args = None
        if symbols:
            joint.trace = None
        try:
            slots.write(False)
        finally:
            if hooks is not None:
                hooks.remove(listener)
