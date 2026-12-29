"""One disposable server lifetime. Only management commands run between AISBench jobs."""

import asyncio
import time
from uuid import uuid4

from .. import a5_matrix as lab
from ..agent_loop import FILES
from ..verify_traffic import query
from . import proof, resources, sensors, traffic
from .policy import CFG, LIMITS, append, check, hash_json, load, save
from .rounds import Suite
from vllm_ascend_hotreload.managed.cli import request
from vllm_ascend_hotreload.verifier.full import idle, runner, variants


def change(number):
    path, old, _ = FILES["model"]
    line = "        return output"
    new = proof.candidate_text(number) if number else line + " * 0.0"
    return dict(path=path, old=old, new=old.replace(line, new))


def cli(folder, action, rid, service, revision, env):
    op = "try" if action == "try" else "reload"
    args = [
        op,
        "--target",
        lab.EDITOR,
        "--session",
        service,
        "--request-id",
        rid,
        "--expected-revision",
        str(revision),
        "--full",
    ]
    return variants.invoke(folder / "receipt.json", *args, env=env, cwd=lab.WORKSPACE)


class Exercise:
    def __init__(self, base, key, env, process, cache, campaign):
        self.base, self.key = base, key
        self.mode, self.action = key.split("-")
        self.env = env
        status = runner._request(lab.EDITOR, "status")
        check(
            status["auto_resolve"]
            and status["workspace"] == str(lab.WORKSPACE)
            and status["transactions_started"] == 0,
            "need a fresh service",
        )
        save(base / "startup.json", status)
        self.session = status["session"]
        self.monitor = sensors.Sensors(lab.EDITOR, process, self.mode, env, self.session, cache)
        self.revision = self.generation = 0
        self.chain = []
        self.latest = self.weights = self.answer = self.tokens = None
        self.recorded, self.identities, self.snapshots = [], set(), set()
        self.suite = Suite(campaign, self)

    def state(self):
        return self.revision, self.chain.copy(), self.generation

    def off(self):
        return self.monitor.check(*self.state())[1]

    def sample(self, name):
        snap = self.monitor.sample(*self.state())
        save(self.base / (name + ".json"), snap)
        return snap

    def weight(self, stage):
        view = self.off()
        audit = idle.audit_weights(lab.EDITOR)
        signature = idle.weight_signature(audit, view["state"])
        clean = self.off()
        save(self.base / ("weight-" + stage + ".json"), dict(before=view, audit=audit, after=clean))
        sensors.compare_off(view, clean, self.mode, self.revision)
        check(sum(w["bytes"] for w in signature) == 60179925640, "unexpected byte coverage")
        if self.weights is None:
            self.weights = signature
        check(signature == self.weights, "weight bytes changed: " + stage)

    def business(self, stage):
        start = self.off()
        result = query(CFG["http"]["queued"])
        end = self.off()
        save(self.base / ("business-" + stage + ".json"), dict(before=start, answer=result, after=end))
        sensors.compare_off(start, end, self.mode, self.revision)
        if self.answer is None:
            self.answer = result["choice"]
        check(result["choice"] == self.answer, "normal serving output drift: " + stage)

    def step(self, name, action, n):
        folder = self.base / name
        folder.mkdir()
        rid = self.key + "-" + name + "-" + uuid4().hex
        undo, fault = action == "rollback", action == "fault"
        edits = [] if undo else [change(None if fault else n)]
        old = self.state()
        start = time.time_ns()
        timer = time.perf_counter_ns()
        with variants.edited(lab.WORKSPACE, edits) as scope:
            req = dict(
                request_id=rid,
                action=action,
                number=n,
                session=self.session,
                changes=scope,
                start_state=old,
                start_ns=start,
            )
            save(folder / "request.json", req)
            call = time.perf_counter_ns()
            if fault or undo:
                response = asyncio.run(
                    traffic.execute(
                        folder, self.mode, "rollback" if undo else "apply", rid, self.session, self.revision
                    )
                )
                save(folder / "receipt.json", response)
            else:
                response = cli(folder, action, rid, self.session, self.revision, self.env)
            call_ns = time.perf_counter_ns() - call
        operation_ns = time.perf_counter_ns() - timer
        check(not self.identities.intersection({rid}), "reused id")
        self.identities.add(rid)
        if not undo:
            src = response.get("plan", {}).get("source", {})
            check(
                src.get("files") and src["snapshot"] not in self.snapshots,
                "missing or repeated snapshot: " + str((response.get("code"), response.get("reason"))),
            )
            self.snapshots.add(src["snapshot"])
            (source,) = src["files"]
            check(
                scope == {source["path"]: dict(before=source["base"], after=source["target"])},
                "receipt did not match the edit",
            )
        if fault:
            self.generation = proof.fault_proof(response, self.mode, rid, self.session, *old)
            token = hash_json(response["evidence"]["restored"]["ids"])
        else:
            self.chain, self.generation, token = proof.transition(
                response, action, n, self.mode, rid, self.session, *old, published=self.latest
            )
            if action == "publish":
                self.latest = response
            self.revision = response["revision"]
        if self.tokens is None:
            self.tokens = token
        check(token == self.tokens, "LIGHT token drift across revisions")
        snap = self.monitor.sample(*self.state())
        save(folder / "resources.json", snap)
        if fault or undo:
            data = load(folder / "traffic.json")
            check(data["short_reference"]["choice"] == self.answer, "normal output changed during mutation")
        if action == "publish":
            check(snap["state"]["target"] == rid, "wrong protected publication")
        if action == "try" or fault:
            expected = self.latest["request_id"] if self.latest else None
            check(self.chain == old[1] and snap["state"]["target"] == expected, "changed stable version")
        if undo:
            check(not snap["state"]["target"], "stale rollback credentials")
        end = time.time_ns()
        e = response["evidence"]
        row = dict(
            name=name,
            action=action,
            number=n,
            request_id=rid,
            state=self.state(),
            start_ns=start,
            end_ns=end,
            controller_ns=response["controller_ns"],
            closed_ns=e["admission_closed_ns"],
            operation_ns=operation_ns,
            call_ns=call_ns,
            light_hash=token,
            receipt=hash_json(response),
            resources=hash_json(snap),
            counters=proof.counters(e["tx_profile"]["events"]),
        )
        append(self.base / "steps.jsonl", row)
        if n <= 3 or n % 10 == 0 or fault or undo:
            print(
                "step",
                self.key,
                name,
                response["code"],
                self.revision,
                self.generation,
                round(row["closed_ns"] / 1e6, 2),
                "ms",
                end,
                flush=True,
            )
        return snap

    def group(self, *, pilot=False):
        count = 4 if pilot else CFG["iterations"]
        control = self.action == "control"
        check(
            self.mode != "graph" or CFG["graph_budget"] >= 2 * count + 2 * LIMITS["extra_trials"] + 6,
            "insufficient recovery budget",
        )
        self.sample("initial")
        self.business("initial")
        self.weight("initial")
        self.suite.evaluate("0", pilot=pilot)
        start = self.sample("warm")
        self.recorded.append(start)
        if control:
            check(self.revision == self.generation == 0, "intervening mutation")
        else:
            for n in range(1, count + 1):
                if pilot and self.action == "publish" and n == 3:
                    self.step("preview", "try", 9000)
                view = self.step(f"v{n:03d}", self.action, n)
                self.recorded.append(view)
                for rank in view["state"]["workers"]:
                    expected = n if self.action == "try" else max(0, n - 2)
                    expected += int(pilot and self.action == "publish" and n >= 3)
                    check(rank["history"]["retired"] == expected, "wrong executable retirement count")
                if self.action == "publish" and n == count - 1:
                    self.weight("parent")
            screen = resources.evaluate(self.recorded)
            save(self.base / "growth.json", screen)
            print("growth", self.key, screen["status"], screen["limits"], screen["rising"], flush=True)
        self.weight("end")
        self.business("end")
        self.suite.evaluate("100", pilot=pilot)
        self.sample("end")
        if not control:
            self.step("fault", "fault", count + 1)
            self.business("recovered")
            self.weight("recovered")
            if not pilot:
                self.suite.evaluate("fault")
            self.sample("recovered")
            if not pilot and screen["rising"]:
                extra = []
                for k in range(1, LIMITS["extra_trials"] + 1):
                    extra.append(self.step(f"extend{k:02d}", "try", 8000 + k))
                save(self.base / "extension.json", resources.evaluate(self.recorded + extra))
            if self.action == "publish":
                self.step("rollback", "rollback", count)
                self.business("rolled")
                self.weight("rolled")
                again = asyncio.run(
                    request(
                        lab.EDITOR,
                        "rollback",
                        session=self.session,
                        expected_revision=self.revision,
                        request_id="consumed-" + uuid4().hex,
                    )
                )
                save(self.base / "consumed.json", again)
                check(again.get("code") == "NO_HISTORY", "consumed rollback still accessible")
                self.business("consumed")
        finish = self.sample("finish")
        if control:
            sensors.compare_off(start, finish, self.mode, self.revision)
        status = runner._request(lab.EDITOR, "status")
        check(status["transactions_started"] == len(self.identities), "extra or missing update")
        save(self.base / "final.json", status)
        result = dict(
            key=self.key,
            session=self.session,
            pilot=pilot,
            revision=self.revision,
            generation=self.generation,
            effective=0 if control else count,
            transactions=len(self.identities),
            responses=len(self.suite.points),
            time_ns=time.time_ns(),
        )
        save(self.base / "complete.json", result)
        return result
