"""Admission checks at the existing drained Worker barrier, never on inference."""

import os
from pathlib import Path

MIB = 1024 * 1024


def _memory_groups(root):
    """Include visible ancestors when the Worker is below the mounted root."""
    try:
        groups = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        groups = []
    for base, limit, used, controller in (
        (root, "memory.max", "memory.current", ""),
        (root / "memory", "memory.limit_in_bytes", "memory.usage_in_bytes", "memory"),
    ):
        yield base / limit, base / used
        for group in groups:
            fields = group.split(":", 2)
            if len(fields) != 3 or controller not in fields[1].split(","):
                continue
            parts = Path(fields[2].lstrip("/")).parts
            if ".." in parts:
                continue  # An ancestor outside this mount is not observable.
            path = base
            for part in parts:
                path = path / part
                yield path / limit, path / used


def _host_headroom():
    """Linux Worker RAM, bounded by the visible container limit when present."""
    available = None
    for row in Path("/proc/meminfo").read_text().splitlines():
        if row.startswith("MemAvailable:"):
            available = int(row.split()[1]) * 1024
            break
    if available is None:
        raise ValueError("missing MemAvailable")
    for limit, used in _memory_groups(Path("/sys/fs/cgroup")):
        if limit.is_file():
            ceiling = limit.read_text().strip()
            if ceiling != "max":
                available = min(available, int(ceiling) - int(used.read_text()))
    return max(available, 0)


def native_headroom(incoming):
    """Allow more small images only with measured RAM and HBM headroom.

    Called at the Worker barrier for fresh images, never from a launch. The
    byte charge is an admission reserve, not an estimate of ELF residency.
    """
    import torch
    try:
        host = _host_headroom()
        reserve = int(os.getenv("RSI_LIVE_MIN_FREE_MIB", "256"))
        if reserve < 0:
            raise ValueError
    except (OSError, IndexError, ValueError) as exc:
        raise ValueError("native residency budget: unknown RAM or invalid reserve") from exc
    npu = getattr(torch, "npu", None)
    free = _free_hbm(npu)
    required = max(256, reserve) * MIB + incoming
    # A previous high-water mark is a conservative signal for warmup or
    # graph recapture. Do not charge already reserved allocator pages twice.
    peak = 0
    try:
        high, held = npu.max_memory_allocated(), npu.memory_reserved()
        if type(high) is int and type(held) is int:
            peak = max(0, high - held)
    except (AttributeError, RuntimeError, OSError, TypeError, ValueError):
        pass
    for name, available, floor in (("RAM", host, required), ("HBM", free, required + peak)):
        if available is None or available < floor:
            raise ValueError(f"native residency budget: {name} headroom {available}, need {floor} bytes")
    return {"host_available_bytes": host, "hbm_free_bytes": free, "required_bytes": required,
            "hbm_peak_margin_bytes": peak}


def _free_hbm(npu):
    try:
        free, total = npu.mem_get_info()
    except (AttributeError, RuntimeError, TypeError, ValueError, OSError):
        return None
    if type(free) is int and type(total) is int and 0 <= free <= total and total > 0:
        return free
    return None


def inspect_budget(programs, memory, rss_limit, npu, *, previous=None):
    """The driver reports headroom, including pressure outside our own allocator.

    A code length is not a physical allocation. Bound the number of unresolved
    private loads independently, even when CANN could not report their sizes.
    """
    pending = sum(programs["pending"].values())
    rss = memory.get("rss_kb")
    blocked = []
    try:
        capacity = int(os.getenv("RSI_LIVE_MAX_PENDING_PROGRAMS", "256"))
        # Avoid adding a device query or a new deployment requirement to
        # clean trials. An explicit reserve applies even before the first.
        uncertain = pending or programs.get("framework_managed")
        reserve = os.getenv("RSI_LIVE_MIN_FREE_MIB")
        floor = int(reserve) if reserve is not None else (256 if uncertain else 0)
        if capacity < 0 or floor < 0:
            raise ValueError
    except ValueError:
        return {"blocked": ["invalid_budget"]}
    # Delayed destruction is allowed. An unconfirmed device fence is not
    # evidence that the previous work stopped executing.
    if programs["pending"].get("queue_not_drained"):
        blocked.append("queue_not_drained")
    if pending and pending >= capacity:
        blocked.append("pending_programs")
    if rss_limit and (rss is None or rss >= rss_limit):
        blocked.append("host_rss")
    free = _free_hbm(npu) if floor else None
    if floor:
        if free is None:
            blocked.append("hbm_unknown")
        elif free < floor * MIB:
            blocked.append("free_hbm")
    # Sample only at candidate admission. A drop in RAM or a higher RSS alone
    # is not evidence of a leak. Never keep references to programs or tensors.
    host = None
    retained = uncertain or memory.get("resident_extensions")
    ram_floor = (floor if reserve is not None else 256) if retained else 0
    if retained:
        try:
            host = _host_headroom()
        except (OSError, ValueError, IndexError):
            pass  # Fresh native loads still require known headroom.
        if host is not None and host < ram_floor * MIB:
            blocked.append("free_ram")
    usage = {k: memory[k] for k in ("rss_kb", "allocated", "reserved", "resident_image_bytes")
             if type(memory.get(k)) is int}
    # smaps_rollup can walk a large page table. Use it for diagnostics
    # only after a host veto; PSS is not a safe admission limit.
    if "free_ram" in blocked or "host_rss" in blocked:
        try:
            for line in Path("/proc/self/smaps_rollup").read_text().splitlines():
                if line.startswith("Pss:"):
                    usage["pss_kb"] = int(line.split()[1])
                    break
        except (OSError, ValueError, IndexError):
            pass
    if host is not None:
        usage["host_available_bytes"] = host
    if free is not None:
        usage["free_hbm_bytes"] = free
    delta = {k: v - previous[k] for k, v in usage.items() if previous and k in previous}
    return {"blocked": blocked, "free_hbm_bytes": free, "min_free_mib": floor,
            "host_available_bytes": host, "min_ram_mib": ram_floor,
            "usage": usage, "change_since_admission": delta,
            "pending": pending, "max_pending": capacity,
            "pending_code_bytes": programs["pending_code_bytes"],
            "pending_unknown": programs["pending_unknown"],
            "rss_kb": rss, "rss_limit_kb": rss_limit,
            "extension_slots_free": memory["extension_slots_free"]}


def summarize(workers):
    """One constrained Worker vetoes the transaction, including across DP groups."""
    rows = [{"rank": w["rank"], **w["budget"]} for w in workers]
    blocked = [row for row in rows if row["blocked"]]
    free = [row.get("free_hbm_bytes") for row in rows]
    host = [row.get("host_available_bytes") for row in rows]
    changes = [row["change_since_admission"] for row in rows if row.get("change_since_admission")]
    # Report extremes rather than summing RAM across ranks sharing a host.
    extremes = {}
    for change in changes:
        for key, value in change.items():
            worst = min if key in ("host_available_bytes", "free_hbm_bytes") else max
            extremes[key] = worst(extremes.get(key, value), value)
    return {"workers": len(rows), "blocked": blocked,
            "min_host_available_bytes": min(host) if None not in host else None,
            "worst_change_since_admission": extremes,
            "min_free_hbm_bytes": min(free) if None not in free else None,
            "pending": sum(row.get("pending", 0) for row in rows)}
