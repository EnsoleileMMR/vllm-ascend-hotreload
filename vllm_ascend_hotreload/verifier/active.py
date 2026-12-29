"""Active LIGHT checks of the current process. Never read an edit or rebuild a graph."""

import asyncio
from dataclasses import asdict
import time
from uuid import uuid4

from . import archive, light, recovery, workloads
from .archive import Missing, Record, require, version
from .model import FAIL, INCONCLUSIVE, PASS, VERSION, digest
from .planning import configured
from ..live import definition_history, transaction as tx, tx_metrics
from ..managed import progress


class Failed(Exception):
    """Positive evidence of incorrect execution or output."""


def _view(report, detail):
    return {k: v for k, v in report.items() if detail or k != "evidence"}


def last(c, *, detail=False):
    registry = getattr(c, "light_archive", None)
    if registry is None:
        return {"code": "UNSUPPORTED", "reason": "no independent LIGHT registry"}
    if registry.recent is None:
        return {"code": "NO_REPORT", "instance": c.instance, "revision": c.epoch}
    try:
        report = registry.recent.read()
    except (ValueError, AttributeError, TypeError):
        return {"code": INCONCLUSIVE, "reason": "unreadable last report"}
    if not isinstance(report, dict) or not all(k in report for k in ("active", "tested", "decision")):
        return {"code": INCONCLUSIVE, "reason": "invalid last report"}
    current = None if c.lock.locked() or c.quarantined else version(c)
    stable = current is not None and report["active"] == current
    return dict(code="LAST_REPORT", report=_view(report, detail), current=current,
                active_matches=stable if current else None,
                tested_matches=bool(stable and report["tested"] in (current["worker"], current["engine"])
                                    and report["decision"] not in ("REJECTED", "TRIAL_RESTORED")) if current else None)


class Inference(light.Run):
    """Use the transaction's short-request driver, budget and exact ID policy."""

    def __init__(self, c):
        self.c = c
        self.dp = 1
        self.undo = False
        self.detail = {"waves": []}
        self.started = time.monotonic()
        self.budget = configured()[1]

    async def sample(self, waves):
        self._budget(waves)
        self.detail["requests"] = self.detail.get("requests", 0) + sum(len(w.prompts) for w in waves)
        return light.sample(waves, await self.infer(waves, "active"))


def _waves(c, doc, settings):
    cases = archive.requests(doc)
    config = c.client.vllm_config.model_config
    waves = []
    for key, row in cases.items():
        recipe = row["wave"]
        w = workloads.Wave(tuple(map(tuple, recipe["prompts"])), recipe["count"], recipe["scores"], recipe.get("seed"))
        require(w.key == key, "wrong recipe identity")
        waves.append(w.validate(config.max_model_len, int(getattr(config, "get_vocab_size", lambda: 32000)()),
                                settings["max_num_active_reqs"], settings.get("max_num_scheduled_tokens", 2048)))
    return tuple(waves), cases


def _tokens(result, cases):
    if result["waves"] != list(cases):
        raise Missing("sample does not match the recorded requests")
    for i, row in enumerate(cases.values()):
        if digest([result["ids"][i], result["selected_ranks"][i]]) != digest([row["ids"], row["ranks"]]):
            raise Failed("short token IDs or selected ranks differ from the trusted reference")


def _capture(slot, saved, fact, row):
    if not slot["replay"]:
        return []
    capture, graph = saved.get("capture"), row["graph"]
    keys = set(fact["keys"])
    require(capture and capture["graph"] == fact["graph"] and set(capture["programs"]) == keys
            and keys and fact["kind"] == "full", "missing graph provenance")
    for key, item in capture["programs"].items():
        require(item["program"] == digest(graph["entries"][key]) and
                all(item["calls"].get(name, 0) > 0 for name in archive.capture_sites(slot)),
                "incomplete per-program recording")
    if graph["replays"].get("unexpected") or graph["terminal_replays"] != graph["replays"]:
        raise Failed("unexpected or non-terminal graph replay")
    require(set(graph["replays"]) == keys and all(v > 0 for v in graph["replays"].values()),
            "missing replay of a required program")
    return sorted(keys)


def evaluate(doc, groups, key):
    """Reuse LIGHT's restored-target rules without crediting stored observations as fresh hits."""
    reports = []
    for fact in doc["facts"]:
        role, rank = fact["role"], fact["rank"]
        row = groups[role][rank]
        require(row["observed_tx"] == key and row["synced"] is True and not row["probe_active"]
                and len(row["live_proofs"]) == len(fact["slots"]), "incomplete observation window")
        for slot, proof in zip(fact["slots"], row["live_proofs"]):
            part = slot["scope"]
            saved = doc["evidence"][archive._key(fact)][archive._bind(slot)]
            require(sorted(proof["required"]) == part["required"] and sorted(proof["in_graph"]) == part["graphs"],
                    "changed receiver obligations")
            if (proof["parameter_misses"] or proof["expected_parameters"] != part["parameters"]
                    or proof["retired_calls"]):
                raise Failed("wrong launch parameters or execution of a retired kernel")
            if any(proof["captures"].values()):
                raise Failed("unexpected capture during an active check")
            require(all(proof["calls"].get(name, 0) > 0 for name in saved["direct"]),
                    "required direct execution missing from the current request")
            for event in proof["observations"]:
                symbol = event["symbol"]
                expected = part["parameters"].get(symbol)
                require(expected is not None and event.get("binary") and event.get("count", 0) > 0
                        and event.get("warmup") is False, "missing launch evidence")
                if any(type(event["parameters"].get(k)) is not int or event["parameters"][k] != v
                       for k, v in expected.items()):
                    raise Failed("observed parameter does not match the published recipe")
                if archive.specialization(event) not in saved["kernels"][symbol]:
                    raise Failed("kernel binary, grid or specialization mismatch")
            shapes = _capture(slot, saved, fact, row)
            sample = dict(role=role, rank=rank, pid=row["pid"], epoch=row["epoch"], tx=key,
                          required=part["required"], start=dict.fromkeys(part["required"], 0), proof=proof,
                          graphs=shapes, replays=row["graph"]["replays"] if shapes else {}, rebuilt=False)
            try:
                recovery.validate(dict(kind="parent", version=VERSION, rows=[sample], status=PASS), key)
            except (ValueError, TypeError, KeyError) as exc:
                raise Missing(str(exc)) from exc
            reports.append(dict(role=role, rank=rank, site=slot["site"], digest=slot["digest"],
                                identities=slot["identities"], observed=proof, source_tx=saved["source_tx"],
                                required_direct=saved["direct"], recorded_kernels=saved["recorded_kernels"],
                                recorded=saved["capture"], replays=sample["replays"],
                                replay_only=[name for name, n in proof["calls"].items() if not n]))
    require(reports or all(not f["slots"] for f in doc["facts"]), "no evidence")
    return reports


def _fixed(c, doc, snapshot):
    require(doc is None or doc["version"] == snapshot, "wrong active version")
    definition_history.protect(c)


def _same(c, snapshot, before, after):
    definition_history.protect(c)
    if version(c) != snapshot or digest(archive.physical(before)) != digest(archive.physical(after)):
        raise tx.Uncertain("version, graph, bindings or rollback right changed during verification")
    tx._healthy(c, after["worker"])
    if "engine" in after:
        engine = c.engine_code
        tx._check_version(after["engine"], engine.code_epoch, "clean", engine.active_digest)
        if len(after["engine"]) != 1 or after["engine"][0]["lineage"] != engine.code_stack:
            raise tx.Uncertain("scheduler publication lineage changed during verification")


async def _initial(c, driver, settings, state, evidence):
    rows = await tx.ranks(c, "status")
    tx._healthy(c, rows)
    require(not any(r["active"] for r in rows), "initial state has active publications")
    spec = {"site": "boot"}
    waves, _ = workloads.make(c, spec, False, rows[0]["graph"], settings, [])
    wave, = waves
    # No trusted external baseline at boot. Do not assert native equivalence.
    initial = await driver.sample(waves)
    repeated = await driver.sample(waves)
    evidence.update(first=initial, second=repeated)
    end = {"worker": await tx.ranks(c, "status")}
    _same(c, state, {"worker": rows}, end)
    if initial != repeated:
        raise Failed("startup requests are not repeatable")
    c.light_archive.bootstrap(c, end, settings, asdict(wave), initial)
    return "BASELINE_ESTABLISHED"


async def _check(c, doc, driver, settings, state, key, evidence):
    require(archive.settings_id(settings) == doc["settings"], "scheduler settings changed")
    try:
        waves, expected = _waves(c, doc, settings)
        driver._budget(waves)
    except (TypeError, KeyError, ValueError) as exc:
        raise Missing("invalid or unsupported archived workload") from exc
    require(len([f for f in doc["facts"] if f["role"] == "worker"]) == c.tp, "missing rank evidence")
    calls = {"worker": tx.ranks}
    if any(f["role"] == "engine" for f in doc["facts"]):
        calls["engine"] = tx._cores
    opening, closing, started = {}, {}, []
    evidence['cleanup'] = 'installing'
    try:
        for role, call in calls.items():
            started.append(role)
            opening[role] = await call(c, "active-open", {"tx": key})
        tx._healthy(c, opening["worker"])
        if any(r["observed_tx"] != key or not r["entered"] for group in opening.values() for r in group):
            raise tx.Uncertain("unknown observer ownership")
        live = archive.physical(opening)
        if digest(live) != digest(doc["facts"]):
            raise tx.Uncertain("archive does not match deployed ranks, physical bindings or graph programs")
        result = await driver.sample(waves)
        evidence.update(expected=expected, observed=result)
    finally:
        # Even a partial installation must receive a cleanup attempt on all
        # participating roles. Any missing acknowledgement keeps the gate shut.
        failures = []
        for role in reversed(started):
            try:
                closing[role] = await calls[role](c, "active-close", {"tx": key})
            except BaseException as exc:
                failures.append(exc)
        if failures or len(opening) != len(calls):
            raise tx.Uncertain("incomplete temporary observer cleanup") from (failures[0] if failures else None)
        _same(c, state, opening, closing)
        if any(r["observed_tx"] != key or not r["synced"] or r["probe_active"] or
               any(p["probes"] or p["errors"] for p in r["live_proofs"]) for rows in closing.values() for r in rows):
            raise tx.Uncertain("stale cleanup acknowledgement")
        evidence["cleanup"] = "identity_verified"
    _tokens(result, expected)
    evidence["execution"] = evaluate(doc, closing, key)
    if any(r["recheck"] for group in closing.values() for r in group):
        repeat = await driver.sample(waves)
        _tokens(repeat, expected)
        evidence.update(cleanup="rechecked", unwrapped=repeat)
    return PASS if doc["basis"] != "repeatability" else "BASELINE_ESTABLISHED"


def _reply(code, report, detail):
    return dict(code=code, report=_view(report, detail))


async def verify(c, *, detail=False):
    """One fenced read of the running version. Never invoke prepare/commit/rollback."""
    if not hasattr(c, "light_archive"):
        return {"code": "UNSUPPORTED", "reason": "requires single history and one managed API"}
    if c.lock.locked() or c.pending_publication:
        return {"code": "BUSY"}
    if c.quarantined or not c.gate.open:
        return {"code": "RECOVERY_REQUIRED"}
    async with c.lock:
        key = uuid4().hex
        state = version(c)
        started = tx_metrics.clock()
        reason = None
        code = INCONCLUSIVE
        record = True
        clean, closed = True, 0
        evidence = {"waves": [], "cleanup": "not_installed"}
        report = dict(version=VERSION, id=key, instance=c.instance, action="verify", mode="LIGHT",
                      tested=state["worker"] if state["worker"] != "base" else state["engine"],
                      tested_version=state, recovery=None, evidence=evidence, native_equivalence=False)
        progress.begin(c, key, "verify")
        try:
            try:
                doc = c.light_archive.read(c)
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                raise Missing(str(exc)) from exc
            _fixed(c, doc, state)
            pair = c.light_archive.pair
            try:
                settings = await tx._drain(c)
            except tx.Refused as exc:
                if not c.gate.open:
                    raise tx.Uncertain("unconfirmed initial drain") from exc
                record = False
                return {"code": "BUSY", "reason": str(exc)}
            driver = Inference(c)
            driver.detail = evidence
            clean = False
            try:
                if doc is None:
                    code = await _initial(c, driver, settings, state, evidence)
                    evidence["cleanup"] = "no_hooks"
                else:
                    report["reference"] = c.light_archive.pair[0].checksum
                    report["basis"] = doc["basis"]
                    code = await _check(c, doc, driver, settings, state, key, evidence)
            except (Missing, tx.Refused) as exc:
                if isinstance(exc, tx.Refused):
                    if exc.outcome == "ACCURACY_FAILED":
                        raise Failed(str(exc)) from exc
                    # A missed target with an otherwise healthy result differs
                    # from an exception while driving the live model. Even a
                    # successful observer close cannot certify device health.
                    if driver.detail.get("requests"):
                        raise tx.Uncertain("active inference could not be confirmed: " + str(exc)) from exc
                reason = str(exc)
            finally:
                clean = evidence["cleanup"] in ("identity_verified", "rechecked", "no_hooks", "not_installed")
            await tx._confirm_drain(c)
            if state != version(c) or doc is not None and c.light_archive.pair != pair:
                raise tx.Uncertain("stable revision or verification archive changed")
            definition_history.protect(c)
            await tx._release(c)
            c.gate.open = True
            closed = tx_metrics.clock() - c.gate_closed_ns
        except Missing as exc:
            reason = str(exc)
        except (Exception, asyncio.CancelledError) as exc:
            code = FAIL if isinstance(exc, Failed) else INCONCLUSIVE
            reason = (type(exc).__name__ + ": " + str(exc))[:300]
            c.quarantined = reason
            c.gate.quarantine()
            clean = clean and evidence["cleanup"] != "installing"
            if isinstance(exc, asyncio.CancelledError):
                raise
        finally:
            report.update(status=code, decision=code, reason=reason, clean=clean, cleanup=evidence["cleanup"],
                          requested_prompts=evidence.get("requests", 0),
                          active=None if c.quarantined else version(c), isolated=bool(c.quarantined),
                          admission_closed_ns=closed if c.gate.open else None,
                          elapsed_ns=tx_metrics.clock() - started,
                          inference_waves=sum(len(row["keys"]) for row in evidence["waves"]))
            progress.finish(c, report)
            if record:
                c.light_archive.recent = Record.seal(report)
        return _reply(code, report, detail)
