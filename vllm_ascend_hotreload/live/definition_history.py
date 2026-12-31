"""Rebase a sealed publication on its direct parent after the commit barrier.

A complete snapshot replaces an entire definition set. Independent owners, in
contrast, remain live until explicitly replaced and are never garbage-collected
just because another slot changed. No hot-path hooks or delayed destructors.
"""

from collections import ChainMap
import inspect
import linecache
import marshal
import os
import weakref

from .definitions import Definitions


def configured():
    policy = os.getenv("ASCEND_HOTRELOAD_HISTORY", "single")
    if policy not in ("single", "multi"):
        raise ValueError("ASCEND_HOTRELOAD_HISTORY must be single or multi")
    return policy


def _require(condition, reason):
    if not condition:
        raise RuntimeError("publication retention: " + reason)


def whole(spec):
    return str(spec.get("site", "")).startswith("definitions.")


def target(c):
    if not c or not c.history or getattr(c, "rollback_consumed", False):
        return None
    return c.history[-1][0]


def snapshot(c):
    """The running revision can be resolvable even after consuming its undo."""
    status = {"rollback_target": target(c)}
    if c and getattr(c, "history_policy", None) == "single":
        status["history_policy"] = "single"
        status["rollback_depth"] = int(status["rollback_target"] is not None)
        if c.history and whole(c.history[-1][1]):
            from .family import source_owner

            entry, spec = c.history[-1]
            program = c.engine_code if source_owner(spec) == "engine" else c
            status.update(active_definition=entry, active_lineage=list(program.code_stack))
    return status


def protect(c):
    """Check the existing recovery right using only local state, before staging."""
    if getattr(c, "history_policy", None) != "single" or not c.history or not whole(c.history[-1][1]):
        return
    from .family import source_owner
    from ..verifier.model import digest
    from ..verifier.workloads import model_key

    rid, spec = c.history[-1]
    owner = source_owner(spec)
    parent = c.snapshot_parent[1]["variant"] if c.snapshot_parent else "base"
    chain = ([parent] if c.snapshot_parent else []) + [spec["variant"]]
    programs = [c, c.engine_code] if owner == "mixed" else [c.engine_code if owner == "engine" else c]
    _require(
        len(c.history) == 1 and all(p.active_digest == chain[-1] and p.code_stack == chain for p in programs),
        "running definition or its parent has drifted",
    )
    book = getattr(c, "light_references", None)
    pins = book.pins if book is not None else {}
    if c.rollback_consumed:
        _require(not c.snapshot_parent and not pins and not c.light_points, "expired recovery right")
        return
    entry = c.receipts.get(rid)
    _require(
        entry and entry[1] == 200 and entry[2].get("code") == "COMMITTED" and entry[2].get("request_id") == rid,
        "missing stable publication receipt",
    )
    receipt = entry[2]
    if receipt.get("verification", {}).get("mode") != "LIGHT":
        _require(not pins and not c.light_points, "inconsistent verification mode")
        return
    key = digest(spec)
    _require(c.light_points.keys() == pins.keys() == {key}, "incomplete protected reference")
    point = book.parent(spec, chain[-1], parent, model_key(c))
    _require(
        point.tx == receipt["verification"]["plan"]["tx"]
        and point.spec == key
        and point.record()["id"] == c.light_points[key] == receipt["light"]["reference_id"],
        "invalid protected reference",
    )


def _valid(patch):
    return (
        isinstance(patch, Definitions)
        and patch.installed
        and patch.sealed
        and not patch.observed
        and not patch.probes
        and patch.entry_window is None
        and patch.written == patch.changes.keys()
        and all(not m.installed for m in patch.members)
    )


def _direct_guards(joint, withdrawn):
    # The successor owns the complete recipe. Keep all effective alias slots
    # (including inherited module entries). JIT body guards, however, are
    # rebuilt by seal for every definition; inherited guards for the old,
    # displaced JIT functions are no longer live module bindings.
    fresh = joint.guards.maps[0]
    return ChainMap({k: joint.guards[k] for k in joint.guards
                     if k in fresh or k not in withdrawn and k[1] != "__code__"})


def _freeze_base(parent, child):
    """Forget the grandparent without touching active functions or aliases."""
    _require(
        _valid(parent) and _valid(child) and child.covers(parent) and child._owned(),
        "cannot prove complete successor ownership",
    )
    if parent.joint:
        old, new = parent.joint, child.joint
        _require(
            new
            and new.prior is old
            and not (old.mirrors or new.mirrors)
            and old.sealed
            and old.installed
            and not old.probes.entries
            and not new.probes.entries
            and old.slots.written == old.slots.entries.keys(),
            "ambiguous shared dependencies",
        )
        # Keep the parent's actual guards and all current slot values, but no
        # inverse writes into its own predecessor. The child still owns its
        # normal undo log, including aliases introduced after preparation.
        # The dev linker also guards the hidden JIT launcher and its body.
        # Forget only inverse-only pins of the displaced grandparent. A slot
        # guarded anew by the successor must survive, even on a shared alias.
        withdrawn = old.undo_guards - old.slots.entries.keys()
        new.guards = _direct_guards(new, withdrawn)
        for key in withdrawn:
            old.startup_guards.pop(key, None)
            old.guards.maps[0].pop(key, None)
        old.guards = _direct_guards(old, withdrawn)
        old.undo_guards.clear()
        old.slots.entries = {k: (owner, name, now, now) for k, (owner, name, _, now) in old.slots.entries.items()}
        # Once anchored, a compiled holder must not pin the grandparent's
        # inverse specialization table. The child still owns its own undo log.
        for route in old.executors.sites.values():
            route.previous = {}
        old.replacements.clear()
        old.prior = None
        old.leaves.clear()
        if old.recording_specs:
            from .joint import Joint

            old.recording_specs = [
                (watch, args)
                for watch, args in old.recording_specs
                if watch is not Joint._watch_kernel or len(args) < 3 or not args[2]
            ]
    parent.changes = {fn: (now, now) for fn, (_, now) in parent.changes.items()}
    parent.anchored = True
    _require(child.covers(parent) and child._owned(), "dependency drift after compaction")


def _pins(patch):
    # v0.2 shares one immutable source document across the entire revision.
    yield patch.sources.pin


def _track(worker, removed, retained):
    """Optional weak witnesses; keep no retired value or unbounded history."""
    if os.getenv("ASCEND_HOTRELOAD_LIGHT_AUDIT") != "1":
        return
    live = {id(code) for p in retained for _, code in p.changes.values()}
    live.update(id(pin) for p in retained for pin in _pins(p))
    tracked = []
    for p in removed:
        tracked.append(("patch", weakref.ref(p)))
        tracked.extend(("code", weakref.ref(code)) for _, code in p.changes.values() if id(code) not in live)
        tracked.extend(("pin", weakref.ref(pin)) for pin in _pins(p) if id(pin) not in live)
        if p.joint:
            tracked.append(("joint", weakref.ref(p.joint)))
    worker.released_count = getattr(worker, "released_count", 0) + len(removed)
    worker.release_refs = tracked


def retire(worker, data):
    """Executed only after all participants acknowledged the same commit."""
    _require(
        worker.managed
        and worker.stage == "clean"
        and not worker.tx
        and not worker.recovery_tx
        and worker.epoch == data["epoch"]
        and worker.commit_tx == data["tx"]
        and data["tx"],
        "invalid finalization barrier",
    )
    child = worker.active
    layers = worker.layers
    _require(
        1 <= len(layers) <= 2
        and [p.digest for p, *_ in layers] + [child.digest] == data["lineage"]
        and worker._code_status()["lineage"] == data["lineage"],
        "stale ownership or lineage",
    )
    parent = layers[-1][0]
    if len(layers) > 1:
        _require(getattr(layers[0][0], "anchored", False), "older layer still holds a recovery right")
    if len(layers) > 1:
        _require(parent.covers(layers[0][0]), "incomplete ancestor ownership")
    _freeze_base(parent, child)
    if len(layers) > 1 and getattr(worker, "programs", None) is not None:
        worker.programs.retire_anchor(layers[0][0], parent, child)
    _track(worker, [p for p, *_ in layers[:-1]], [parent, child])
    # The parent's direct code and pins are retained. No graph is kept for
    # rollback: the normal rebuild path produces fresh evidence on demand.
    worker.layers = layers[-1:]
    worker._jit_standby.clear()
    worker.commit_tx = None
    status = worker._code_status()
    return {k: status[k] for k in ("pid", "role", "epoch", "stage", "lineage", "probe_active")} | {
        "tx": data["tx"],
        "retired": len(layers) - 1,
        "depth": 1,
        "active_digest": status["active"]["digest"],
        "current": status["active"]["stats"]["current"],
    }


def check_retirement(out, lineage, roles):
    proof = out["retention"]
    _require(
        proof["policy"] == "single"
        and proof["lineage"] == lineage[-2:]
        and set(proof["owners"]) == set(roles)
        and len(lineage) in (2, 3),
        "invalid finalization receipt",
    )
    for role in roles:
        rows = proof["owners"][role]
        source = out[role + "s"]
        _require(len(rows) == len(source) > 0, "missing participant")
        for i, (a, b) in enumerate(zip(source, rows)):
            _require(
                a["lineage"] == lineage
                and b["lineage"] == lineage[-2:]
                and b["tx"] == proof["tx"]
                and b["ok"] is True
                and b["depth"] == 1
                and b["probe_active"] is False
                and b["stage"] == "clean"
                and b["role"] == role
                and b["rank"] == i
                and b["current"] is True
                and b["retired"] == len(lineage) - 2
                and b["active_digest"] == lineage[-1]
                and all(a[k] == b[k] for k in ("rank", "pid", "role", "epoch", "stage")),
                "mixed finalization acknowledgements",
            )
    report = out.get("verification", {})
    if report.get("mode") == "LIGHT":
        _require(proof["tx"] == report["plan"]["tx"], "different transaction")


async def finalize(c, spec, out):
    """Inside the closed gate, after verification, external gates and commit."""
    from .family import source_owner
    from .transaction import _participants, Uncertain

    if getattr(c, "history_policy", None) != "single" or not whole(spec) or not c.history:
        return
    dispatch = _participants(source_owner(spec))
    programs = {role: c.engine_code if role == "engine" else c for role in dispatch}
    lineage = list(next(iter(programs.values())).code_stack)
    try:
        _require(
            len(lineage) in (2, 3)
            and lineage[-2] == c.history[-1][1]["variant"]
            and lineage[-1] == spec["variant"]
            and all(p.code_stack == lineage for p in programs.values()),
            "unconfirmed commit",
        )
        proof = out["retention"] = dict(tx=c.committed_tx, policy="single", lineage=lineage[-2:], owners={})
        for role, call in dispatch.items():
            payload = dict(tx=proof["tx"], epoch=programs[role].code_epoch, lineage=lineage)
            proof["owners"][role] = await call(c, "retire", payload)
        check_retirement(out, lineage, dispatch)
        for p in programs.values():
            p.code_stack[:] = lineage[-2:]
    except Exception as exc:
        raise Uncertain("unconfirmed publication finalization") from exc


def publish(c, spec, out, undo):
    """Advance the public recovery right only for a completed official update."""
    single = getattr(c, "history_policy", None) == "single"
    if undo:
        c.history.pop()
        if single:
            if whole(spec) and c.snapshot_parent:
                c.history.append(c.snapshot_parent)
            c.snapshot_parent = None
            c.rollback_consumed = True
    else:
        if single:
            if whole(spec):
                c.snapshot_parent = c.history[-1] if c.history else None
                c.history.clear()
            c.rollback_consumed = False
        c.history.append((out["request_id"], spec))
    c.committed_tx = None
    if not single:
        return
    from ..managed.desired import unpack
    from ..verifier.model import digest

    allowed = set() if undo else {digest(item) for item in unpack(spec)}
    book = getattr(c, "light_references", None)
    if book is not None:
        _require(book.pins.keys() == c.light_points.keys(), "broken rollback reference pair")
        for key in set(book.pins) - allowed:
            book.pins.pop(key)
            c.light_points.pop(key)
        # Ticket entries are physical-epoch specific. Keep the current
        # reverified baseline after an undo, never an old recovery credential.
        if not undo:
            book.cache.clear()
            book.expected.clear()
    if c.full_points:
        keep = set() if undo else {item.get("variant") for item in unpack(spec)}
        for key in set(c.full_points) - keep:
            c.full_points.pop(key)


def inspect_chain(worker):
    """Management audit for complete Python and joint Triton publications."""
    chain = [row[0] for row in worker.layers] + ([worker.active] if worker.active else [])
    wrappers, code_bytes, source_bytes = 0, 0, 0
    versions = []
    _require(not worker._jit_standby, "detached trial program")
    for i, patch in enumerate(chain):
        _require(_valid(patch), "audit requires sealed definitions")
        joint = patch.joint
        if joint:
            _require(
                joint.installed
                and joint.sealed
                and not joint.probes.entries
                and not joint.probes.written
                and len(joint.guards.maps) == 1
                and (i or not joint.prior),
                "stale joint observer or history",
            )
            _require(not joint.leaves, "stale JIT lease")
        if i:
            _require(patch.covers(chain[i - 1]), "lost predecessor")
        anchored = getattr(patch, "anchored", False)
        if anchored:
            _require(i == 0 and all(old is new for old, new in patch.changes.values()), "hidden ancestor")
        for fn, (_, code) in patch.changes.items():
            code_bytes += len(marshal.dumps(code))
            seen = set()
            while inspect.getattr_static(fn, "__wrapped__", None) is not None:
                _require(id(fn) not in seen and len(seen) < 128, "cyclic wrappers")
                seen.add(id(fn))
                fn = inspect.getattr_static(fn, "__wrapped__")
            wrappers = max(wrappers, len(seen))
        for pin in _pins(patch):
            _require(linecache.cache.get(pin.entry[3]) is pin.entry, "lost pinned source")
            source_bytes += len(pin.text.encode())
        versions.append(patch.digest)
    depth = sum(not getattr(p, "anchored", False) for p in chain)
    _require(len(chain) <= 2 and depth <= 1, "unbounded history")
    refs = getattr(worker, "release_refs", ())
    from .packages import _sources

    names = {x for x in linecache.cache if x.startswith(("<ascend-hr-", "<rsi_"))}
    retained = {pin.entry[3] for patch in chain for pin in _pins(patch)}
    return dict(
        depth=depth,
        live=len(chain),
        versions=versions,
        wrappers=wrappers,
        joint=sum(p.joint is not None for p in chain),
        code_bytes=code_bytes,
        source_bytes=source_bytes,
        retired=getattr(worker, "released_count", 0),
        retired_objects=len(refs),
        pinned_sources=len(retained),
        extra_linecache=len(names - retained),
        extra_sources=len(set(_sources) - retained),
        reachable=[label for label, ref in refs if ref() is not None],
    )
