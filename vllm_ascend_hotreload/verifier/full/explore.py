"""One FULL-only, fenced discovery wave. No user traffic, files or model edits are observed."""
import asyncio
from contextlib import ExitStack
from dataclasses import asdict
import inspect
import time
import uuid

from .inventory import terminals
from ..model import digest
from ..planning import mode
from ..workloads import Wave, export_index, model_key


class Discovery:
    def __init__(self, worker, data):
        from ...live.entry_window import EntryWindow
        from ...live.kernel_window import KernelWindow
        self.worker = worker
        self.tx = data["tx"]
        self.stack = ExitStack()
        self.entries = EntryWindow()
        self.launch = KernelWindow(None)
        self.calls = {}
        self.inventory = {}
        self.sites = data["sites"]

    def start(self):
        available, self.inventory = terminals(self.worker)
        self.stack.callback(self.launch.close)
        for name, kernel in available.items():
            self.launch.add(name, kernel)
        self.launch.start()
        if self.worker.graphs.plan:
            self.stack.enter_context(self.worker.graphs.replay_probe())
        self.stack.callback(self.entries.close)
        lookup = {}
        if self.sites and self.entries.claim():
            for name in self.sites:
                site = self.worker.sites.get(name)
                if site is None:
                    continue
                method = site.method
                fn = getattr(method, "__func__", method)
                if not inspect.isfunction(fn):
                    continue
                who = method.__self__ if inspect.ismethod(method) else None
                self.calls[name] = 0
                group = lookup.setdefault(id(fn.__code__), (fn, {}))
                if group[0] is not fn or id(who) in group[1]:
                    raise ValueError("ambiguous request-to-site attribution")
                group[1][id(who)] = name
            for fn, receivers in lookup.values():
                def hit(owner, group=receivers):
                    key = group.get(id(owner))
                    if key is not None:
                        self.calls[key] += 1
                self.entries.add(fn, fn.__code__, id(None) not in receivers, hit)
        self.inventory["python"] = sorted(self.calls)

    def finish(self):
        self.stack.close()
        evidence = self.launch.export()
        if self.entries.errors or evidence["unidentified"] or evidence["probes"]:
            raise ValueError("incomplete discovery or cleanup")
        calls = {**self.calls, **self.launch.counts}
        return {"tx": self.tx, "inventory": self.inventory, "calls": calls, "observations": evidence["observations"],
                "hits": sorted(k for k, v in calls.items() if v > 0), "closed": True,
                "graph": self.worker.graphs.snapshot()}


def worker_phase(worker, action, data):
    if not worker.managed or mode() != "FULL" or worker.tx or worker.active:
        raise ValueError("requires an isolated FULL service at its parent")
    current = getattr(worker, "_explore", None)
    if action == "explore-start":
        if current is not None:
            raise ValueError("overlapping exploration")
        window = Discovery(worker, data)
        try:
            window.start()
        except BaseException:
            window.stack.close()
            raise
        worker._explore = window
        return {"tx": window.tx}
    if current is None or current.tx != data["tx"]:
        raise ValueError("wrong discovery transaction")
    result = current.finish()
    worker._explore = None
    return result


async def run(c, body):
    from ...live import transaction as tx
    if mode() != "FULL" or c.group or c.history or c.epoch or c.quarantined or c.lock.locked() or c.gate.requests:
        return {"code": "UNAVAILABLE", "reason": "exploration requires an idle dedicated FULL deployment"}
    try:
        sites = body["sites"]
        sample = body["wave"]
        wave = Wave(tuple(map(tuple, sample["prompts"])), sample["count"], sample["scores"])
        if (not isinstance(sites, list) or len(sites) > 128 or any(not isinstance(s, str) or len(s) > 512 for s in sites)
                or len(set(sites)) != len(sites)):
            raise ValueError("bad site list")
        cfg = c.client.vllm_config.model_config
        settings = await tx.sched(c)
        wave.validate(cfg.max_model_len, cfg.get_vocab_size(), settings["max_num_active_reqs"],
                      settings["max_num_scheduled_tokens"])
    except (TypeError, IndexError, KeyError, ValueError, tx.Refused) as exc:
        return {"code": "INVALID_INPUT", "reason": str(exc)[:200]}
    async with c.lock:
        data = {"tx": uuid.uuid4().hex, "sites": sites}
        try:
            await tx._drain(c)
            before = await tx.ranks(c, "status")
            tx._healthy(c, before)
            entered = await tx.ranks(c, "explore-start", data)
            tick = time.perf_counter_ns()
            try:
                if any(r["tx"] != data["tx"] for r in entered):
                    raise tx.Uncertain("discovery window mismatch")
                await tx.resume(c)
                answers = await asyncio.wait_for(tx._batch(c, [list(p) for p in wave.prompts], wave.count,
                                                            light=True, scores=wave.scores), timeout=180)
            finally:
                await tx.pause(c)
                duration = time.perf_counter_ns() - tick
                rows = await tx.ranks(c, "explore-close", data)
            after = await tx.ranks(c, "status")
            tx._healthy(c, after)
            if any(row["tx"] != data["tx"] or not row["closed"] or current["probe_active"]
                   or current["graph"]["entries"] != start["graph"]["entries"] or
                   current["graph"]["rebuilds"] != start["graph"]["rebuilds"]
                   for row, start, current in zip(rows, before, after)):
                raise tx.Uncertain("unconfirmed discovery cleanup")
            await tx._confirm_drain(c)
            await tx._release(c)
            c.gate.open = True
            graph = before[0]["graph"]
            return {"code": "OK", "id": wave.key, "wave": asdict(wave), "answer": digest(answers),
                    "instance": c.instance, "tx": data["tx"], "model": model_key(c),
                    "layout": digest(graph.get("descriptors", graph["shapes"])), "world": c.tp,
                    "cost_us": max(duration//1000, 1), "ranks": rows}
        except (Exception, asyncio.CancelledError) as exc:
            if c.gate.open and isinstance(exc, tx.Refused):
                return {"code": "BUSY", "reason": str(exc)}
            c.gate.quarantine()
            c.quarantined = ("FULL exploration: " + str(exc))[:320]
            return {"code": "RECOVERY_REQUIRED", "reason": c.quarantined}


def index(windows):
    """No preflight/recording hits or cross-model results can enter a coverage hint."""
    records = []
    if not windows or len({(w["instance"], w["model"], w["layout"]) for w in windows}) != 1:
        raise ValueError("inconsistent exploration contexts")
    if len({w["tx"] for w in windows}) != len(windows):
        raise ValueError("replayed exploration window")
    for window in windows:
        ranks = window["ranks"]
        if ([r["rank"] for r in ranks] != list(range(window["world"]))
                or window["id"] != Wave(**window["wave"]).key or not window["answer"]):
            raise ValueError("missing ranks or request evidence")
        coverage = []
        for row in ranks:
            hits = set(row["hits"])
            if (not row["closed"] or row["tx"] != window["tx"] or not row["graph"]["ready"]
                    or {k for k, n in row["calls"].items() if n > 0} != hits):
                raise ValueError("incomplete exploration result")
            for symbol in hits.intersection(row["inventory"]["loaded"]):
                events = [e for e in row["observations"] if e["symbol"] == symbol]
                if (sum(e["count"] for e in events) != row["calls"][symbol]
                        or any(e["capture"] or e["warmup"] or not e["binary"] for e in events)):
                    raise ValueError("unattributed launch")
                # A verified launch stack is also a workload hint for the
                # Python module function. It never replaces a new entry event.
                module = symbol.rpartition(".")[0]
                for event in events:
                    caller, sep, line = event["site"].rpartition(":")
                    if sep and line.isdigit() and caller.rpartition(".")[0] == module:
                        hits.add("runner.function." + caller)
            for name in row["inventory"]["adapters"]:
                from ...triton_variants import catalog
                recipe = catalog()[name]
                if all(recipe.module+"."+k in hits for k in recipe.kernels):
                    hits.add(name)
            coverage.append(sorted(hits))
        records.append({**window, "verified": window["code"] == "OK", "rank_hits": coverage})
    return export_index(records)
