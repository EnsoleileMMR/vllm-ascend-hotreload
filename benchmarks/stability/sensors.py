"""Read management and Linux process information at transaction boundaries only."""

from pathlib import Path
import os
import time

from .policy import CFG, LIMITS, check, hash_json
from vllm_ascend_hotreload.verifier.full import deploy, idle, runner


def admission(status, session, revision):
    check(
        status["code"] == "READY"
        and status["session"] == session
        and status["revision"] == revision
        and not status["pending_recovery"],
        "unconfirmed publication state",
    )
    (frontend,) = status["frontends"]
    gate = frontend["admission"]
    check(
        gate["open"] and not any(gate[k] for k in ("expired", "waiting", "rejected", "quarantined")),
        "lost or isolated request",
    )
    return frontend


def off_state(target, mode, revision, versions, rebuilds):
    state = deploy.state(target)
    distinct = []
    for rank in state["workers"]:
        distinct.append(rank.pop("resource_sample"))
    view = {"state": state, "devices": distinct, "utc_ns": time.time_ns()}
    verify_state(view, mode, revision, versions, rebuilds)
    return view


def verify_state(view, mode, revision, versions, rebuilds):
    state, devices = view["state"], view["devices"]
    idle.evaluate(state, tp=CFG["tp"], revision=revision, mode=mode)
    check(len(devices) == CFG["tp"], "wrong device count")
    window = state["reply_window"]
    check(
        0 <= window["packed"] <= window["entries"] <= 256
        and (window["packed"] == 0) == (window["packed_bytes"] == 0),
        "unbounded or inconsistent in-memory receipts",
    )
    depth = int(bool(state["target"]))
    check(
        state["policy"] == CFG["history_policy"]
        and depth == state["protected"] == state["recovery_points"] <= CFG["history"],
        "wrong rollback policy or stale credentials",
    )
    for rank, m in zip(state["workers"], devices):
        h = rank["history"]
        check(
            rank["lineage"] == versions == h["versions"]
            and h["depth"] == depth
            and len(versions) == h["live"] <= CFG["executable_versions"],
            "history gap",
        )
        attachments = rank["attachments"]
        check(
            set(attachments)
            == {"pending", "active", "tools", "graph", "kernel", "members", "temporary_globals", "python", "joint"}
            and all(n == 0 for n in attachments.values()),
            "residual validation probes",
        )
        check(
            not h["wrappers"]
            and not rank["problems"]
            and not h["reachable"]
            and not h["extra_sources"]
            and not h["extra_linecache"]
            and len(versions) <= h["pinned_sources"] <= (32 if h["joint"] else len(versions))
            and h["source_bytes"] <= LIMITS["source_bytes"]
            and h["code_bytes"] <= LIMITS["code_bytes"],
            "invalid protected history or retained executable object",
        )
        graph = m["graph"]
        expected = CFG["shapes"] if mode == "graph" else []
        check(
            graph["ready"]
            and graph["shapes"] == expected
            and graph["rebuilds"] == rebuilds
            and len(graph["entries"]) == m["programs"] == len(expected)
            and graph["destroyed_full_graphs"] == rebuilds * len(expected),
            "graph lifecycle divergence",
        )
        check(
            0 < m["allocated"] <= m["reserved"] <= m["total_bytes"]
            and 0 < m["device_bytes"] <= m["total_bytes"]
            and m["resident_sources"] <= 32,
            "invalid NPU memory or resident source counts",
        )
        check(m["rss_kb"] < LIMITS["max_worker_rss_mib"] * 1024, "worker RSS budget exhausted")


def compare_off(before, after, mode, revision):
    return idle.compare(before["state"], after["state"], tp=CFG["tp"], mode=mode, revision=revision)


def participants(view):
    return [(x["rank"], x["pid"], x["resources"], x["layout"]) for x in view["state"]["workers"]]


def _proc_record(pid):
    raw = Path(f"/proc/{pid}/stat").read_text()
    name = raw[raw.index("(") + 1 : raw.rindex(")")]
    fields = raw[raw.rindex(")") + 2 :].split()
    if fields[0] in ("Z", "X"):
        return None
    return dict(pid=pid, name=name, parent=int(fields[1]), born=int(fields[19]))


def processes(service, api, workers):
    # Service tree only. Ignore the test runner, AISBench sidecar and host.
    tree = {}
    for folder in Path("/proc").iterdir():
        if folder.name.isdecimal():
            try:
                item = _proc_record(int(folder.name))
                if item:
                    tree[item["pid"]] = item
            except (FileNotFoundError, ProcessLookupError):
                continue
    roots = {service, api, *workers}
    check(roots <= set(tree), "service process exited")
    owned = {service}
    while True:
        more = {pid for pid, p in tree.items() if p["parent"] in owned} - owned
        if not more:
            break
        owned.update(more)
    check(roots <= owned, "detached service or rank")
    out = {}
    for pid in sorted(owned):
        folder = Path("/proc") / str(pid)
        try:
            table = dict(
                line.split(":", 1)
                for line in (folder / "smaps_rollup").read_text().splitlines()
                if line.startswith(("Pss:", "Rss:"))
            )
            mem = {key.lower(): int(value.split()[0]) * 1024 for key, value in table.items()}
            if not mem and pid not in roots:
                continue
            check({"rss", "pss"} == set(mem) and 0 < mem["pss"] <= mem["rss"], "cannot read private memory")
            check(_proc_record(pid) == tree[pid], "service identity changed while measuring")
            role = (
                "rank" + str(workers.index(pid))
                if pid in workers
                else ("controller" if pid == service else "api" if pid == api else tree[pid]["name"])
            )
            out[str(pid)] = dict(**tree[pid], role=role, fds=len(os.listdir(folder / "fd")), **mem)
        except (FileNotFoundError, ProcessLookupError):
            if pid in roots:
                raise
    return out


def directory_stats(root):
    path = Path(root)
    check(path.is_dir() and not path.is_symlink(), "missing cache or receipts directory")
    rows = [
        (str(p.relative_to(path)), p.stat().st_size)
        for p in sorted(path.rglob("*"))
        if p.is_file() and not p.is_symlink()
    ]
    return dict(files=len(rows), bytes=sum(v for _, v in rows), inventory=hash_json(rows))


class Sensors:
    def __init__(self, target, proc, mode, env, session, cache):
        self.target, self.proc, self.mode = target, proc, mode
        self.session = session
        self.cache = Path(cache)
        self.receipts = Path(env["ASCEND_HOTRELOAD_HOME"]) / target / session / "transactions"
        self.identity = None

    def check(self, revision, versions, rebuilds):
        check(self.proc.poll() is None, "server stopped")
        s = runner._request(self.target, "status")
        api = admission(s, self.session, revision)
        v = off_state(self.target, self.mode, revision, versions, rebuilds)
        check(
            api["instance"] == v["state"]["instance"]
            and api["history_policy"] == "single"
            and api.get("active_lineage", []) == versions
            and api["rollback_target"] == v["state"]["target"]
            and api["rollback_depth"] == int(bool(v["state"]["target"]))
            and len(api["publications"]) == int(bool(versions)),
            "stale controller or rollback metadata",
        )
        ids = (v["state"]["instance"], api["pid"], participants(v))
        if self.identity is None:
            self.identity = ids
        check(ids == self.identity, "service, worker, graph topology or parameter identity changed")
        return api, v

    def sample(self, revision, versions, rebuilds):
        api, view = self.check(revision, versions, rebuilds)
        workers = [x["pid"] for x in view["state"]["workers"]]
        view.update(
            processes=processes(self.proc.pid, api["pid"], workers),
            receipts=directory_stats(self.receipts),
            cache=directory_stats(self.cache),
            approved=directory_stats(self.receipts.parent / "approved"),
            admission=api["admission"],
            controller={
                k: api.get(k)
                for k in (
                    "pid",
                    "instance",
                    "history_policy",
                    "active_lineage",
                    "publications",
                    "revision",
                    "rollback_depth",
                    "rollback_target",
                    "active_definition",
                )
            },
        )
        check(view["approved"]["files"] == 0, "stale signed source transfer")
        return view
