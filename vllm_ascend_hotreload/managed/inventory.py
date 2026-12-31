"""Batch read-only discovery within one frozen module, preserving every guard."""

from .ipc import MAX_IN, encode
from .planner import Rejected, digest

_MAX_BATCH = 64


def _member(identity):
    # The file digest is already part of the frozen group envelope. Do
    # not pay for a second SHA-256 string for every launcher in a layer.
    return {k: v for k, v in identity.items() if k != "file_hash"}


def _batches(identities, checkout):
    # Leave room for the enclosing endpoint and multi-frontend RPC envelopes.
    space = MAX_IN - 2048 - len(encode(checkout))
    group, used = [], 0
    for identity in identities:
        size = len(encode(_member(identity)))
        if group and (used + size > space or len(group) >= _MAX_BATCH
                      or identity["module"] != group[0]["module"]
                      or identity["file_hash"] != group[0]["file_hash"]):
            yield group
            group, used = [], 0
        group.append(identity)
        used += size
    if group:
        yield group


def observe(identity, role, read):
    """Use an ephemeral per-process inventory. Never cache across two requests."""
    items = identity["items"]
    if identity.get("shared_file") is True:
        if (type(items) is not list or not 1 <= len(items) <= _MAX_BATCH
                or any(type(item) is not dict or "file_hash" in item for item in items)):
            raise ValueError("invalid module inventory")
        # Reconstruct the original item before computing guards or receipt
        # digests. Grouped and individual observations must be identical.
        items = [dict(item, file_hash=identity["file_hash"]) for item in items]
    if (type(items) is not list or not 1 <= len(items) <= _MAX_BATCH or any(
            type(item) is not dict or item.get("kind") != "python"
            or item.get("module") != identity["module"] or item.get("file_hash") != identity["file_hash"]
            for item in items)):
        raise ValueError("invalid module inventory")
    rows = {digest(item): read(item) for item in items}
    if len(rows) != len(items):
        raise ValueError("duplicate module inventory entry")
    return {"role": role, "by_definition": rows}


def _validate(processes, expected):
    ids = {"worker": set(), "engine": set(), "api": set()}
    for entry in processes:
        role = entry.get("role") if isinstance(entry, dict) else None
        if role not in ("worker", "engine", "api"):
            raise Rejected("OWNER_MISMATCH", "invalid module inventory role")
        field = {"worker": "rank", "engine": "dp", "api": "index"}[role]
        index = entry.get(field, None if role == "worker" else 0)
        if type(index) is not int or index < 0 or index in ids[role]:
            raise Rejected("OWNER_MISMATCH", "invalid module inventory participant")
        ids[role].add(index)
        rows = entry.get("by_definition")
        if not isinstance(rows, dict) or rows.keys() != expected:
            raise Rejected("OWNER_MISMATCH", "incomplete or stale module inventory")
        pid = None
        for row in rows.values():
            if not isinstance(row, dict) or role == "worker" and not isinstance(row.get("matches"), list):
                raise Rejected("OWNER_MISMATCH", "invalid module inventory row")
            info = row.get("process") if role == "worker" else row
            if (not isinstance(info, dict) or info.get("role") != role
                    or type(info.get("pid")) is not int or info["pid"] <= 0
                    or pid is not None and info["pid"] != pid):
                raise Rejected("OWNER_MISMATCH", "mixed module inventory process")
            pid = info["pid"]
    if not ids["worker"] or any(values != set(range(len(values))) for values in ids.values()):
        raise Rejected("OWNER_MISMATCH", "incomplete module inventory participant set")


def _unpack(result, items):
    from .source import joined_targets, worker_targets
    if result.get("code") != "OK":
        raise Rejected(result.get("code", "UNAVAILABLE"), result.get("reason") or "inventory failed")
    keys = [digest(item) for item in items]
    processes = result.get("processes", ())
    expected = set(keys)
    if not isinstance(processes, list) or len(expected) != len(keys):
        raise Rejected("OWNER_MISMATCH", "incomplete or stale module inventory")
    _validate(processes, expected)
    rows = []
    for key in keys:
        workers, hosts = [], []
        for p in processes:
            row = p["by_definition"][key]
            # A truncated process inventory applies to every member of the
            # group, including rows that appear to have no local consumer.
            flags = {"incomplete": True, "diagnostics": p.get("diagnostics", [])} if p.get("incomplete") else {}
            if p["role"] == "worker":
                workers.append({**row, "rank": p["rank"], "process": {**row["process"], **flags}})
            else:
                hosts.append({**row, **flags, **{field: p[field] for field in ("index", "dp") if field in p}})
        rows.append(joined_targets({"matches": [], "processes": hosts}, worker_targets(workers)))
    return rows


async def lookup_many(lookup, checkout, identities, *, grouped):
    """Keep single-query callbacks for local adapters. Ship batches over the managed RPC."""
    if not grouped:
        return [await lookup({"identity": item, "checkout": checkout}) for item in identities]
    rows = []
    pending = list(_batches(identities, checkout))
    pending.reverse()
    while pending:
        items = pending.pop()
        first = items[0]
        if len(items) == 1:
            rows.append(await lookup({"identity": first, "checkout": checkout}))
            continue
        identity = {"kind": "definition_group", "module": first["module"], "shared_file": True,
                    "file_hash": first["file_hash"], "items": [_member(item) for item in items]}
        result = await lookup({"identity": identity, "checkout": checkout})
        if result.get("code") == "RESPONSE_TOO_LARGE":
            # The result size depends on the live rank and layer inventory.
            # Retry only a read, preserving order and the single update scope.
            mid = len(items) // 2
            pending.extend((items[mid:], items[:mid]))
            continue
        rows.extend(_unpack(result, items))
    return rows
