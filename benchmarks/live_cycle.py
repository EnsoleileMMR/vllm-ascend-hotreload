"""Strict live A→B→A trials against a real loopback OpenAI API and all participating ranks."""

import argparse
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import sys
import time
import uuid

from vllm_ascend_hotreload.live_cli import _Client
from . import live_load, live_metrics, teacher_check


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def same_owner(a, b):
    def signature(s):
        return (s["instance"], [(w["rank"], w["resources"], w["graph"]["shapes"])
                                for w in s["workers"]])
    require(signature(a) == signature(b), "participant or storage identity drift")
    require(all(w["stage"] == "clean" and w["graph"]["ready"] for w in b["workers"]),
            "dirty participant")


def check_active(before, applied, serving, spec):
    """A wrapper visited during capture is not sufficient evidence of a real serving request."""
    same_owner(before, serving)
    require(applied["epoch"] == serving["epoch"] == before["epoch"]+1, "bad epoch")
    require(serving["rollback_target"] == applied["request_id"], "wrong active transaction")
    if spec.get("site") == "engine.scheduler.schedule":
        a, b, state = before["scheduler"], applied["scheduler"], serving["scheduler"]
        patch = state["schedule_patch"]
        prior = b["schedule_patch"]
        require(state["schedule_generation"] == b["schedule_generation"] == a["schedule_generation"] + 1
                and a["epoch"] == b["epoch"] == state["epoch"]
                and not serving.get("host") and before["code_epoch"] == serving["code_epoch"]
                and not any(w["active"] for w in serving["workers"]), "unexpected scheduler transition")
        require(patch["site"] == spec["site"] and patch["variant"] == spec["variant"]
                and patch["digest"] == prior["digest"] and patch["stats"]["current"]
                and not patch["stats"]["errors"]
                and patch["stats"]["calls"] > prior["stats"]["calls"], "no scheduler serving call")
        return
    if spec.get("site", "").startswith("api."):
        patch = serving["host"]
        require(patch["site"] == spec["site"] and patch["variant"] == spec["variant"]
                and patch["digest"] == applied["host"]["digest"] and patch["stats"]["current"]
                and patch["stats"]["calls"] > applied["host"]["stats"]["calls"], "no API serving call")
        require(before["code_epoch"] == serving["code_epoch"]
                and not any(w["active"] for w in serving["workers"]), "unexpected Worker mutation")
        return
    if spec["kind"] == "scheduler":
        if "kv_allocatable_blocks" in spec["limits"]:
            quota = serving["quota"]
            require(quota["kv_allocatable_blocks"] == spec["limits"]["kv_allocatable_blocks"]
                    and quota["held_blocks"] > 0 and quota["observing"]
                    and quota["metrics"]["issued_blocks"] > applied["quota"]["metrics"]["issued_blocks"]
                    and not quota["metrics"]["violations"], "no serving allocation under quota")
            return
        state = serving["scheduler"]
        require(all(state[k] == value for k, value in spec["limits"].items()), "wrong limits")
        require(state["metrics"]["steps"] > 0 and not state["metrics"]["limit_violations"]
                and not state["metrics"]["observation_errors"], "missing scheduler execution")
        return
    require(len(before["workers"]) == len(applied["workers"]) and before["workers"], "missing worker")
    recapture = bool(applied["plan"]["recapture"])
    digests = set()
    for a, b, w in zip(before["workers"], applied["workers"], serving["workers"]):
        require(b["rank"] == w["rank"] and b["epoch"] == w["epoch"] == a["epoch"]+1,
                "rank epoch disagreement")
        current = w["active"]
        require(current and current["site"] == spec["site"] and current["variant"] == spec["variant"],
                "wrong candidate")
        digests.add(current["digest"])
        require(current["digest"] == b["active"]["digest"] and current["stats"]["current"],
                "binding drift")
        require(w["graph"]["rebuilds"]-a["graph"]["rebuilds"] == int(recapture),
                "wrong graph rebuild count")
        if current["stats"].get("sealed") and applied.get("verification"):
            from vllm_ascend_hotreload.verifier.session import confirm
            require(confirm(applied) and not w["probe_active"] and current["stats"] == b["active"]["stats"],
                    "invalid execution proof or persistent verification callback")
            continue
        if recapture:
            require(w["capture_hits"] > 0, "capture did not visit new target")
            if w["graph"].get("kind") == "full":
                proof = w.get("recordings") or {}
                require(set(proof) == set(map(str, w["graph"]["shapes"]))
                        and all(type(v) is int and v > 0 for v in proof.values())
                        and sum(proof.values()) <= min(w["capture_hits"], current["stats"]["capture_calls"]),
                        "missing actual per-bucket stream recording")
            require(sum(w["graph"]["replays"].values()) > sum(b["graph"]["replays"].values()),
                    "no new replay after verification")
        else:
            require(current["stats"]["calls"] > b["active"]["stats"]["calls"],
                    "no calls outside of preflight")
    require(len(digests) == 1, "different rank digests")


def check_restored(before, applied, restored):
    same_owner(before, restored)
    require(not restored.get("host"), "API patch remained active")
    sch = restored["scheduler"]
    scheduled = applied["plan"].get("site") == "engine.scheduler.schedule"
    require(not sch.get("schedule_patch") and sch.get("schedule_generation", 0)
            == before["scheduler"].get("schedule_generation", 0) + 2*int(scheduled),
            "scheduler patch or generation drift")
    require(not (restored.get("quota") or {}).get("held_blocks"), "KV blocks still held")
    require(restored["epoch"] == applied["epoch"]+1 and restored["rollback_target"] is None,
            "wrong rollback")
    for a, b in zip(before["workers"], restored["workers"]):
        require(not b["active"] and b["graph"]["rebuilds"]-a["graph"]["rebuilds"] ==
                2*int(applied["plan"]["recapture"]), "failed to unbind or restore graph")
    for field in ("max_num_active_reqs", "max_num_scheduled_tokens", "long_prefill_token_threshold"):
        require(before["scheduler"].get(field) == restored["scheduler"].get(field), "limit drift")


def _write(path, value):
    with path.open("x", encoding="utf8") as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def _totals(state):
    return [{"rank": w["rank"], **w["memory"], "captures": w["graph"]["rebuilds"]}
            for w in state["workers"]]


class Suite:
    def __init__(self, args):
        self.args = args
        self.client = _Client(args)
        self.root = args.output
        self.root.mkdir(mode=0o700, parents=True, exist_ok=False)
        self.records = self.root / "cycles.jsonl"

    def get(self):
        status, reply = self.client.call("status")
        require(status == 200 and reply["code"] == "READY", "unavailable engine")
        return reply

    def record(self, event):
        with self.records.open("a", encoding="utf8") as f:
            f.write(json.dumps(event, separators=(",", ":"), allow_nan=False)+"\n")
            f.flush()
            os.fsync(f.fileno())

    def load(self):
        return live_load.run(self.args.url, self.args.model, lengths=tuple(self.args.length),
                             max_tokens=self.args.tokens, batch_size=self.args.batch,
                             stream=self.args.stream, timeout=self.args.timeout)

    def _confirmed_write(self, action, body):
        """After a transport failure, never apply a different update to recover."""
        try:
            return self.client.call(action, body)
        except (HTTPException, OSError, ValueError) as failure:
            deadline = time.monotonic() + self.args.timeout
            while time.monotonic() < deadline:
                try:
                    status, result = self.client.call("receipt", {"request_id": body["request_id"]})
                except (HTTPException, OSError, ValueError):
                    time.sleep(0.2)
                    continue
                if status == 409 and result.get("code") == "BUSY":
                    time.sleep(0.2)
                    continue
                if status == 404 and result.get("code") == "UNKNOWN_REQUEST":
                    if action == "rollback":
                        # Retrying the exact guards is safe even if the first
                        # rollback was queued just before the receipt lookup.
                        return self.client.call(action, body)
                    break
                return status, result
            raise RuntimeError("unconfirmed write, reconcile the last request in requests.jsonl") from failure

    def write(self, action, state, args):
        body = dict(instance=state["instance"], expected_epoch=state["epoch"],
                    request_id=uuid.uuid4().hex, **args)
        with (self.root / "requests.jsonl").open("a", encoding="utf8") as pending:
            pending.write(json.dumps({"action": action, "body": body}, allow_nan=False) + "\n")
            pending.flush()
            os.fsync(pending.fileno())
        started = time.monotonic()
        status, action_result = self._confirmed_write(action, body)
        elapsed = time.monotonic()-started
        self.record({"event": action, "status": status, "receipt": action_result, "wall_s": elapsed})
        require(status == 200 and action_result["epoch"] == state["epoch"]+1
                and action_result["instance"] == state["instance"]
                and action_result["request_id"] == body["request_id"]
                and action_result["expected_epoch"] == body["expected_epoch"]
                and action_result["code"] == ("ROLLED_BACK" if action == "rollback" else "COMMITTED")
                and (action != "rollback" or action_result["target_request_id"] == body["target_request_id"]),
                f"{action} did not commit")
        return action_result

    def run(self, specs):
        start = self.get()
        require(start["rollback_target"] is None, "run from a clean instance")
        _write(self.root / "run.json", {"rounds": self.args.rounds, "teacher": self.args.teacher})
        _write(self.root / "initial.json", start)
        _write(self.root / "specs.json", specs)
        self.a = self.load()
        _write(self.root / "a.json", self.a)
        repeat = self.load()
        _write(self.root / "repeat.json", repeat)
        require(live_metrics.compare(self.a, repeat)["ok"], "A/A drift; no mutation attempted")
        forced = None
        if self.args.teacher:
            forced = teacher_check.run(self.args.url, self.a)
            _write(self.root / "forced_a.json", forced)
            require(forced["ok"], "failed fixed-prefix reference")
        for i in range(self.args.rounds):
            spec = specs[i % len(specs)]
            before = self.get()
            same_owner(start, before)
            require(before["rollback_target"] is None, "unrelated change")
            applied = self.write("apply", before, spec)
            try:
                hot = self.load()
                running = self.get()
                check_active(before, applied, running, spec)
                delta = live_metrics.compare(self.a, hot)
                if i < len(specs) or not delta["ok"]:
                    _write(self.root / f"hot-{i}.json", hot)
                require(delta["ok"], f"hot drift {delta['errors']}")
                if forced is not None and i < len(specs):
                    score = teacher_check.run(self.args.url, self.a, baseline=forced)
                    _write(self.root / f"forced_b-{i}.json", score)
                    require(score["ok"], "teacher-forced mismatch")
            finally:
                undo = self.write("rollback", applied, {"target_request_id": applied["request_id"]})
            recovered = self.load()
            after = self.get()
            check_restored(before, applied, after)
            diff = live_metrics.compare(self.a, recovered)
            if i < len(specs) or not diff["ok"]:
                _write(self.root / f"restored-{i}.json", recovered)
            require(diff["ok"], "restoration drift")
            record = dict(event="cycle", index=i, spec=spec, epoch=after["epoch"],
                          installed_s=applied["elapsed_s"], restored_s=undo["elapsed_s"],
                          hot=delta, recovery=diff, memory=_totals(after),
                          serving=running, restored_status=after,
                          samples=hot["summary"], owner=hashlib.sha256(
                              json.dumps([w["resources"] for w in after["workers"]],
                                         sort_keys=True).encode()).hexdigest())
            self.record(record)
            for first, last in zip(start["workers"], after["workers"]):
                for key, metric, scale in (("max_rss_growth_mib", "rss_kb", 1024),
                                           ("max_fd_growth", "fds", 1)):
                    cap = getattr(self.args, key, None)
                    if cap is not None:
                        require(last["memory"][metric] - first["memory"][metric] <= cap*scale,
                                f"{metric} growth exceeded the trial limit after rollback")
            print(i, after["epoch"], spec["kind"], round(applied["elapsed_s"], 3),
                  round(undo["elapsed_s"], 3), flush=True)
        _write(self.root / "final.json", self.get())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", required=True)
    p.add_argument("--token-file", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--specs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--length", type=int, nargs="+", default=[11, 31, 127])
    p.add_argument("--tokens", type=int, default=8)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--rounds", type=int)
    p.add_argument("--max-rss-growth-mib", type=int)
    p.add_argument("--max-fd-growth", type=int)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--stream", action="store_true")
    p.add_argument("--teacher", action="store_true")
    args = p.parse_args(argv)
    require(all(n is None or n >= 0 for n in (args.max_rss_growth_mib, args.max_fd_growth)),
            "limits must be nonnegative")
    specs = json.loads(args.specs.read_text(encoding="utf8"))
    require(isinstance(specs, list) and specs, "nonempty spec list required")
    for spec in specs:
        require(isinstance(spec, dict) and set(spec) == (
            {"kind", "limits"} if spec.get("kind") == "scheduler" else {"kind", "site", "variant"}
        ), "supply only a change description")
    if args.rounds is None:
        args.rounds = len(specs)
    require(args.rounds >= len(specs), "every declared candidate must run")
    Suite(args).run(specs)


if __name__ == "__main__":
    main()
