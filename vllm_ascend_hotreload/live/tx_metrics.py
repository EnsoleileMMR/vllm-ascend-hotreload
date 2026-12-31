"""Control-plane wall clocks. Nothing is installed on a serving model."""
from functools import wraps
from time import perf_counter_ns


def clock():
    return perf_counter_ns()


def scope(change):
    @wraps(change)
    async def measured(c, spec, undo, reject_rank, out, **options):
        if not _enabled():
            return await change(c, spec, undo, reject_rank, out, **options)
        spans = []
        c.transaction_events = spans
        start = clock()
        try:
            return await change(c, spec, undo, reject_rank, out, **options)
        finally:
            out["tx_profile"] = {"elapsed_ns": clock() - start, "events": spans}
            c.transaction_events = None
    return measured


def event(kind):
    def instrument(fn):
        @wraps(fn)
        async def measured(c, *args, **kwargs):
            events = getattr(c, "transaction_events", None)
            if events is None:
                return await fn(c, *args, **kwargs)
            item = {"kind": kind}
            op = getattr(c, "activity", None)
            if op is not None:
                item.update(phase=op.phase, step=op.step)
            if kind == "rpc":
                item["action"] = args[0]
            if kind == "wave":
                item.update(requests=len(args[0]) * getattr(getattr(c, "group", None), "dp", 1),
                            tokens=args[1], input_tokens=sum(map(len, args[0])) * getattr(getattr(c, "group", None), "dp", 1))
            result = None
            start = clock()
            try:
                result = await fn(c, *args, **kwargs)
                return result
            finally:
                item["ns"] = clock() - start
                if kind == "rpc" and result:
                    if _enabled():
                        import json
                        item["reply_bytes"] = len(json.dumps(result, separators=(",", ":")).encode())
                    item["worker_ms"] = [r.get("ms") for r in result]
                    if any(r.get("local_spans") for r in result):
                        item["local_spans"] = [r.get("local_spans", {}) for r in result]
                events.append(item)
        return measured
    return instrument


def controller(fn):
    """Request to final fsync and decision. Retries never inherit a timing."""
    @wraps(fn)
    async def call(self, message, **options):
        if not _enabled() or message.get("action") not in (
            "apply", "rollback", "trial", "v2.diff", "v2.resolve", "v2.baseline", "v2.apply",
            "v2.collect", "v2.commit", "v2.abort", "v2.rollback.execute", "v2.rollback.info",
        ):
            return await fn(self, message, **options)
        start = clock()
        reply = await fn(self, message, **options)
        if reply.get("replayed"):
            return reply
        return {**reply, "controller_ns": clock() - start}
    return call


def _enabled():
    import os
    return os.getenv("ASCEND_HOTRELOAD_TIMINGS") == "1"


class CompileWindow:
    """Benchmark opt-in only. Chain neither foreign callbacks nor model operators."""

    def __init__(self):
        self.knob = None
        self.calls = []
        self.enabled = False
        try:
            from triton import knobs
            config = knobs.compilation
            if config.listener is not None:
                return
            self.knob = config
            self.listener = self.record
            self.previous = vars(config).copy().get("listener")
            self.owned = "listener" in vars(config)
            config.listener = self.listener
            self.enabled = config.listener is self.listener
        except (ImportError, AttributeError, TypeError):
            self.enabled = False

    def record(self, **info):
        try:
            times = info["times"]
            self.calls.append({"name": str(info["src"].name)[:150],
                               "hit": bool(info["cache_hit"]), "ns": int(times.total * 1000),
                               "lowering_ns": int(times.total_lowering * 1000)})
        except Exception:
            self.enabled = False

    def close(self):
        if self.knob is not None:
            if self.knob.listener is not self.listener:
                raise RuntimeError("compiler timing listener changed")
            if self.owned:
                self.knob.listener = self.previous
            else:
                del self.knob.listener
            if self.knob.listener is not None:
                raise RuntimeError("compiler listener still installed")
            self.knob = None


def compilation(run):
    @wraps(run)
    def instrument(self, action, data):
        if action == "prepare" and _enabled():
            if getattr(self, "_compile_timer", None) is not None:
                raise RuntimeError("compiler counter still in use")
            self._compile_timer = CompileWindow()
            if data.get("atomic") and data.get("tx"):
                # Per-RPC event lists are drained even on status and tool-close.
                # Keep only scalar counters through the existing listener's life.
                self._compile_timer.atomic = dict(tx=data["tx"], hits=0, misses=0, miss_ns=0, hit_ns=0)
        timer = getattr(self, "_compile_timer", None)
        if timer is None:
            return run(self, action, data)
        result = None
        try:
            result = run(self, action, data)
            spans = result.setdefault("local_spans", {})
            spans.update(compiler_available=timer.enabled, compiler_events=timer.calls)
            summary = getattr(timer, "atomic", None)
            if summary is not None:
                for event in timer.calls:
                    if (not isinstance(event, dict) or type(event.get("ns")) is not int
                            or event["ns"] < 0 or type(event.get("hit")) is not bool):
                        timer.enabled = False
                        continue
                    summary["hits" if event["hit"] else "misses"] += 1
                    summary["hit_ns" if event["hit"] else "miss_ns"] += event["ns"]
                if (action in ("rebuild", "commit", "abort")
                        and data.get("atomic") and data.get("tx") == summary["tx"]):
                    spans["atomic_compiler"] = dict(summary, available=timer.enabled)
            timer.calls = []
            return result
        finally:
            if action in ("commit", "abort") or result is None and action == "prepare":
                timer.close()
                self._compile_timer = None
    return instrument
