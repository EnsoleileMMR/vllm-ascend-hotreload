"""Find local named controllers on demand. No device import or network endpoint."""
import asyncio
import os
import stat

from .ipc import CONTROL, call, directory, home


def _candidates(after):
    try:
        root = home()
    except FileNotFoundError:
        return []
    ready = []
    for child in root.iterdir():
        if child.name <= after:
            continue
        try:
            path = directory(child.name) / CONTROL
            meta = path.lstat()
        except (OSError, ValueError):
            continue
        if stat.S_ISSOCK(meta.st_mode) and meta.st_uid == os.geteuid() and not meta.st_mode & 0o077:
            ready.append(path)
    return sorted(ready, key=lambda p: p.parent.name)


async def _inspect(path, slots, timeout):
    key = path.parent.name
    async with slots:
        try:
            reply = await call(path, {"action": "status"}, timeout=timeout)
            members = reply.get("frontends", [])
            if type(members) is not list or not all(type(m) is dict for m in members):
                raise ValueError("invalid controller membership")
            row = {"target": key, "code": reply["code"], "api_count": len(members)}
            for field in ("revision", "session", "pending_recovery", "workspace", "operation", "policy", "native_pid", "runtime"):
                if field in reply:
                    row[field] = reply[field]
            for field in ("topology", "serving_port"):
                if members and all(m.get(field) == members[0].get(field) for m in members):
                    row[field] = members[0].get(field)
            if row["code"] in ("READY", "GROUP_READY"):
                settings = (reply.get("spec") or {}).get("settings") or {}
                limits = {k: settings[k] for k in ("max_num_active_reqs", "max_num_scheduled_tokens",
                                                   "long_prefill_token_threshold", "kv_allocatable_blocks")
                          if type(settings.get(k)) is int}
                if limits:
                    row["limits"] = limits
            return row
        except (OSError, ValueError, RecursionError, asyncio.TimeoutError, asyncio.IncompleteReadError,
                asyncio.LimitOverrunError):
            return {"target": key, "code": "UNAVAILABLE"}


async def discover(*, after="", timeout=3, limit=32):
    """Report reachable and stale sockets. Do not mutate, lock or select a deployment."""
    if type(limit) is not int or not 1 <= limit <= 64 or not 0 < timeout <= 60:
        raise ValueError("limit must be 1-64, timeout must be positive and at most 60 seconds")
    paths = _candidates(after)
    slots = asyncio.Semaphore(8)
    rows = await asyncio.gather(*(_inspect(p, slots, timeout) for p in paths[:limit]))
    return {"code": "DEPLOYMENTS", "deployments": rows,
            "next_after": rows[-1]["target"] if len(paths) > limit else None}
