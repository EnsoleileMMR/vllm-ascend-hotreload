"""Replay one service lifetime using only receipts, OFF snapshots and raw measurements."""

from collections import Counter
from math import ceil
from statistics import mean

from .. import a5_matrix as lab
from . import audit_perf, proof, resources, sensors, traffic
from .policy import CFG, LIMITS, check, hash_json, lines, load
from vllm_ascend_hotreload.verifier.full import idle
from vllm_ascend_hotreload.verifier.model import digest


def clocks(records):
    result = {}
    for key in ("closed_ns", "controller_ns", "call_ns", "operation_ns"):
        times = [r[key] / 1e6 for r in records]
        result[key[:-3] + "_ms"] = dict(
            mean=mean(times), p95=sorted(times)[ceil(0.95 * len(times)) - 1], maximum=max(times)
        )
    return result


def plan(kind, pilot, growth=None):
    if kind == "control":
        return []
    count = 4 if pilot else CFG["iterations"]
    expected = [(f"v{n:03d}", kind, n) for n in range(1, count + 1)]
    if pilot and kind == "publish":
        expected.insert(2, ("preview", "try", 9000))
    expected.append(("fault", "fault", count + 1))
    if not pilot and growth and growth["rising"]:
        expected.extend((f"extend{k:02d}", "try", 8000 + k) for k in range(1, LIMITS["extra_trials"] + 1))
    if kind == "publish":
        expected.append(("rollback", "rollback", count))
    return expected


class Replay:
    def __init__(self, base, key, pilot):
        self.base, self.key, self.pilot = base, key, pilot
        self.mode, self.kind = key.split("-")
        self.folder = base / key
        self.start = load(self.folder / "startup.json")
        self.session = self.start["session"]
        self.front = sensors.admission(self.start, self.session, 0)
        self.service = load(self.folder / "service.json")
        self.closed = load(self.folder / "closed.json")
        argv = [s.replace("\\", "/") for s in lab.command(self.mode)]
        check(
            self.service["argv"] == argv
            and self.start["transactions_started"] == 0
            and self.start["auto_resolve"]
            and self.front["history_policy"] == "single"
            and self.closed["exited"] is not None,
            "incorrect launch",
        )
        self.revision = self.generation = self.epoch = self.retired = 0
        self.chain = []
        self.identity = self.tokens = self.current = self.answer = self.weights = None
        self.requests, self.sources, self.transactions = set(), set(), set()
        self.steps, self.extra, self.views, self.actions = [], [], [], []
        self.weight_times, self.traffic, self.stages = {}, {}, {}
        self.releases = Counter()
        self.checks = 0
        self.snapshots = []

    def state(self):
        return self.revision, self.chain.copy(), self.generation

    def view(self, snap):
        sensors.verify_state(snap, self.mode, *self.state())
        s = snap["state"]
        now = sensors.participants(snap)
        if self.identity is None:
            self.identity = now
        check(self.identity == now and s["instance"] == self.front["instance"], "participant change")
        for r in s["workers"]:
            check(
                not r["history"]["joint"]
                and r["epoch"] == self.epoch
                and r["generation"] == self.generation
                and r["history"]["retired"] == self.retired,
                "hidden mutation or retention error",
            )
            if self.retired and r["history"]["retired_objects"] > 0:
                check(not r["history"]["reachable"], "old code still held")
        expected = self.current["request_id"] if self.current else None
        check(s["target"] == expected, "recovery point not rolled correctly")
        if "controller" in snap:
            api = snap["controller"]
            check(snap["approved"]["files"] == snap["approved"]["bytes"] == 0, "stale transfer")
            check(
                api["rollback_target"] == expected
                and api["history_policy"] == "single"
                and api["rollback_depth"] == int(bool(expected))
                and (api["active_lineage"] or []) == self.chain
                and api["pid"] == self.front["pid"]
                and len(api["publications"]) == int(bool(self.chain)),
                "controller publication mismatch",
            )
            gate = snap["admission"]
            check(
                gate["open"] and not any(gate[k] for k in ("expired", "waiting", "rejected", "quarantined")),
                "unavailable frontend",
            )
            root = snap["processes"][str(self.closed["pid"])]
            check(root["role"] == "controller" and root["pid"] == self.closed["pid"], "different process tree")
        return snap

    def sample(self, name, snap=None):
        point = self.view(snap if snap is not None else load(self.folder / (name + ".json")))
        if self.snapshots:
            check(self.snapshots[-1][1]["utc_ns"] < point["utc_ns"], "out-of-order resource observations")
        self.snapshots.append((name, point))
        return point

    def couple(self, row):
        a, b = self.view(row["before"]), self.view(row["after"])
        sensors.compare_off(a, b, self.mode, self.revision)
        self.checks += 1

    def weight(self, name):
        row = load(self.folder / ("weight-" + name + ".json"))
        self.couple(row)
        weights = idle.weight_signature(row["audit"], row["before"]["state"])
        if self.weights is None:
            self.weights = weights
        check(
            self.weights == weights and sum(w["bytes"] for w in weights) == 60179925640,
            "parameter bytes changed or incomplete",
        )
        self.weight_times[name] = row["audit"]["elapsed_s"]

    def business(self, name):
        row = load(self.folder / ("business-" + name + ".json"))
        self.couple(row)
        if self.answer is None:
            self.answer = row["answer"]["choice"]
        check(
            self.answer == row["answer"]["choice"] and len(self.answer["token_ids"]) == CFG["http"]["queued"],
            "customer tokens/log probabilities changed",
        )

    def step(self, row):
        name, action, n, rid = (row[k] for k in ("name", "action", "number", "request_id"))
        folder = self.folder / name
        request, reply, sample = [load(folder / (k + ".json")) for k in ("request", "receipt", "resources")]
        state = self.state()
        check(
            rid not in self.requests
            and request["request_id"] == rid
            and request["start_state"] == list(state)
            and request["number"] == n
            and request["action"] == action
            and request["session"] == self.session
            and row["resources"] == hash_json(sample)
            and row["receipt"] == hash_json(reply),
            "edited request",
        )
        check(
            row["start_ns"] == request["start_ns"] <= sample["utc_ns"] <= row["end_ns"]
            and row["controller_ns"] == reply["controller_ns"]
            and row["closed_ns"] == reply["evidence"]["admission_closed_ns"]
            and 0 < row["closed_ns"] <= row["controller_ns"] <= row["call_ns"] <= row["operation_ns"],
            "invalid time boundaries",
        )
        self.requests.add(rid)
        e = reply["evidence"]
        check(
            e["instance"] == self.front["instance"]
            and e["expected_epoch"] == self.revision
            and e["epoch"] == reply["revision"]
            and row["counters"] == proof.counters(e["tx_profile"]["events"]),
            "wrong service epoch or counters",
        )
        if action != "rollback":
            src = reply["plan"]["source"]
            (file,) = src["files"]
            check(
                request["changes"] == {file["path"]: dict(before=file["base"], after=file["target"])}
                and src["snapshot"] not in self.sources
                and file["target"] != file["base"],
                "NOOP, replay or unrelated change",
            )
            self.sources.add(src["snapshot"])
        if action in ("fault", "rollback"):
            data = load(folder / "traffic.json")
            outcome = traffic.evaluate(data, "apply" if action == "fault" else "rollback", self.session, self.revision)
            check(
                data["reply"] == reply
                and data["outcome"] == outcome
                and outcome["inflight"] == CFG["http"][self.mode]
                and outcome["queued"] == CFG["http"]["queued"]
                and data["short_reference"]["choice"] == self.answer,
                "unconfirmed traffic protection",
            )
            self.traffic[name] = outcome
        if action == "fault":
            self.generation = proof.fault_proof(reply, self.mode, rid, self.session, *state)
            answer = hash_json(e["restored"]["ids"])
            self.retired += 1
        else:
            self.chain, self.generation, answer = proof.transition(
                reply, action, n, self.mode, rid, self.session, *state, published=self.current
            )
            self.revision = reply["revision"]
            self.epoch += 2 if action == "try" else 1
            if action == "publish":
                self.current = reply
                self.retired += int(len(state[1]) > 1)
            else:
                self.retired += 1
                if action == "rollback":
                    self.current = None
        check(list(self.state()) == row["state"], "incorrect state transition")
        for side in [e] + ([e["restoration"]] if action == "try" else []):
            proof_id = side["verification"]["plan"]["tx"]
            check(proof_id and proof_id not in self.transactions, "reused transaction identity")
            self.transactions.add(proof_id)
            workers = side["recovered_participants"]["worker"] if action == "fault" else side["workers"]
            for r, identity in zip(workers, self.identity):
                check(
                    r["rank"] == identity[0]
                    and r["pid"] == identity[1]
                    and digest(r["resources"]) == identity[2]
                    and r["resources"]["device"] == r["rank"]
                    and r["resources"]["world"] == CFG["tp"],
                    "process or live parameter identity changed",
                )
        if self.tokens is None:
            self.tokens = answer
        check(row["light_hash"] == self.tokens == answer, "token drift")
        snap = self.sample(name, sample)
        if self.retired > (self.releases["observed"] + self.releases["missing"]):
            witnessed = all(r["history"]["retired_objects"] >= 3 for r in snap["state"]["workers"])
            self.releases["observed" if witnessed else "missing"] += 1
        if name.startswith("v"):
            self.views.append(snap)
            self.steps.append(row)
        elif name.startswith("extend"):
            self.extra.append(snap)
        self.actions.append(row)

    def verify(self):
        control = self.kind == "control"
        count = 4 if self.pilot else CFG["iterations"]
        first = self.sample("initial")
        self.weight("initial")
        self.business("initial")
        self.stages["0"] = self.state()
        self.views.append(self.sample("warm"))
        if control:
            rows = []
            growth = None
        else:
            growth = load(self.folder / "growth.json")
            rows = lines(self.folder / "steps.jsonl")
            check(
                [(r["name"], r["action"], r["number"]) for r in rows] == plan(self.kind, self.pilot, growth),
                "missing, reordered or extra action",
            )
            for row in rows:
                if row["action"] == "fault":
                    break
                self.step(row)
                if self.kind == "publish" and row["number"] == count - 1:
                    self.weight("parent")
            check(len(self.steps) == count and growth == resources.evaluate(self.views), "growth or depth mismatch")
        self.stages["100"] = self.state()
        self.weight("end")
        self.business("end")
        self.sample("end")
        for row in rows[len(self.actions) :]:
            self.step(row)
            if row["action"] == "fault":
                self.business("recovered")
                self.weight("recovered")
                if not self.pilot:
                    self.stages["fault"] = self.state()
                self.sample("recovered")
            if row["action"] == "rollback":
                self.business("rolled")
                self.weight("rolled")
                check(load(self.folder / "consumed.json")["code"] == "NO_HISTORY", "extra rollback was possible")
                self.business("consumed")
        extension = None
        if self.extra:
            extension = resources.evaluate(self.views + self.extra)
            check(extension == load(self.folder / "extension.json"), "missed rising tail")
        last = self.sample("finish")
        # Enforce the same absolute growth ceilings on every sample after
        # warm-up, including the failed update and any explicit rollback.
        full_limits = resources.evaluate([snap for name, snap in self.snapshots if name != "initial"])["limits"]
        if control:
            sensors.compare_off(first, last, self.mode, 0)
        end = load(self.folder / "final.json")
        sensors.admission(end, self.session, self.revision)
        complete = load(self.folder / "complete.json")
        check(
            complete["key"] == self.key
            and complete["pilot"] is self.pilot
            and complete["session"] == self.session
            and complete["effective"] == len(self.steps)
            and complete["revision"] == self.revision
            and complete["generation"] == self.generation
            and complete["transactions"] == len(self.requests) == end["transactions_started"],
            "run coverage mismatch",
        )
        points, records, ready = audit_perf.examine(
            self.base, self.folder, self.key, self.stages, self.identity, pilot=self.pilot
        )
        check(
            self.service["requested_ns"]
            < records[0]["start_ns"]
            < records[-1]["end_ns"]
            < complete["time_ns"]
            <= self.closed["time_ns"],
            "measurements outside service lifetime",
        )
        if not control:
            phases = {k: [r for r in records if r["phase"] == k] for k in self.stages}
            check(
                phases["0"][-1]["end_ns"] < rows[0]["start_ns"]
                and self.steps[-1]["end_ns"] < phases["100"][0]["start_ns"]
                and phases["100"][-1]["end_ns"] < next(r["start_ns"] for r in rows if r["name"] == "fault"),
                "measurement overlaps hot load",
            )
            if "fault" in phases:
                fault = next(r for r in rows if r["name"] == "fault")
                check(
                    fault["end_ns"] < phases["fault"][0]["start_ns"]
                    and all(
                        phases["fault"][-1]["end_ns"] < r["start_ns"]
                        for r in rows
                        if r["action"] == "rollback" or r["name"].startswith("extend")
                    ),
                    "recovery measured on wrong service",
                )
        check(not self.releases["missing"], "incomplete weak-reference release witnesses")
        summary = dict(
            identity=self.identity,
            source_versions=len(self.sources),
            verification_transactions=len(self.transactions),
            **complete,
            timings=clocks(self.steps) if self.steps else None,
            growth=growth,
            extension=extension,
            initial=resources.flatten(first),
            final=resources.flatten(last),
            restored=self.chain,
            weights=self.weights,
            weight_times=self.weight_times,
            traffic=self.traffic,
            weak=dict(self.releases),
            token_hash=self.tokens,
            recovery=len(self.traffic),
            off_pairs=self.checks + len(records),
            lifecycle_limits=full_limits,
            counter_totals=dict(sum((Counter(r["counters"]) for r in self.steps), Counter())),
            measurements=audit_perf.centers(points),
            start_ns=self.service["requested_ns"],
            end_ns=self.closed["time_ns"],
            rounds=len(records),
            tests="DIAGNOSTIC" if self.pilot else "PASS",
        )
        return summary, points, records, ready
