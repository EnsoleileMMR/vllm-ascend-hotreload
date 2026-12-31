"""Independent A5 acceptance for refusal, explicit rollback, OFF and isolation.

Use only the dedicated TP2 lab. Fault stages run in separate service lifetimes.
They never feed the performance measurements. A failed stage stops the series.
"""
from __future__ import annotations

import argparse
import asyncio
from copy import deepcopy
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
import urllib.error
import uuid

if __package__:
    from .a5_matrix import EDITOR, RUNS, WORKSPACE, environment, launch, stop
    from . import verify_traffic
else:
    from a5_matrix import EDITOR, RUNS, WORKSPACE, environment, launch, stop
    import verify_traffic

from vllm_ascend_hotreload.verifier import application, recovery
from vllm_ascend_hotreload.verifier.full import deploy, idle, runner, variants
from vllm_ascend_hotreload.verifier.model import digest


def insist(condition, name):
    if not condition:
        raise ValueError(name)


def restored(reply, *, rollback=False):
    evidence = reply["evidence"]
    report = evidence["verification"]
    proof = report["recovery_execution"]
    insist(reply["code"] == "REJECTED" and evidence["code"] == "REJECTED", "unexpected rejection")
    insist(report["status"] == "FAIL" and report["recovery"] == "PASS" and report["clean"]
           and report["first_failure"] and proof["kind"] == "parent", "incomplete negative proof")
    insist(rollback or evidence["baseline_restored"], "recovery missing")
    insist(evidence["before"] == evidence["restored"], "short outputs were not restored")
    if not rollback:
        insist(evidence["light"]["parent_id"] == evidence["light"]["recovered_id"],
               "restored a different binding")
    insist(application.confirm_recovery(evidence), "recovery receipt failed independent audit")
    recovery.validate(proof, report["plan"]["tx"])
    insist([(r["role"],r["rank"]) for r in proof["rows"]] == [("worker",0),("worker",1)],
           "incomplete recovery participants")
    return evidence


def consistent(before, after):
    if before["instance"] != after["instance"]:
        return False
    keys = ("pid", "rank", "resources", "layout", "kind", "shapes", "active", "lineage")
    return (len(before["workers"]) == len(after["workers"]) == 2
            and all(all(a[k] == b[k] for k in keys) for a,b in zip(before["workers"], after["workers"])))


class Run:
    def __init__(self, base, cfg, env, mode, label, stage):
        self.base = base
        self.cfg = cfg
        self.env = env
        self.mode = mode
        self.label = label
        self.stage = stage
        self.hooks = base/"test-hooks"
        if stage != "clean":
            self.hooks.mkdir(mode=0o700, parents=True, exist_ok=False)
            fixture = Path(__file__).with_name("a5_faults.py").read_bytes()
            (self.hooks/"sitecustomize.py").write_bytes(fixture)
            deploy.store(base/"fixture.json", {"sha256":variants.sha(fixture)})
            env.update(HR_A5_DISPOSABLE_FAULT_DIR=str(self.hooks),
                       PYTHONPATH=str(self.hooks)+":"+env["PYTHONPATH"])
        self.revision = 0
        self.actions = []
        self.prior = None
        self.answer = None
        self.reports = {}

    def state(self, name, *, active="base", match=None):
        status = runner._request(EDITOR, "status")
        deploy.store(self.base/(name+"-status.json"), status)
        insist(status["code"] == "READY" and status["session"] == self.session and
               status["revision"] == self.revision and not status["pending_recovery"], "bad status at "+name)
        gate = status["frontends"][0]["admission"]
        insist(gate["open"] and not any(gate[k] for k in ("expired","waiting","rejected","quarantined")),
               "lost admission at "+name)
        before = deploy.state(EDITOR)
        result = verify_traffic.query(6)
        after = deploy.state(EDITOR)
        audit = idle.compare(before, after, tp=self.cfg["tp"], revision=self.revision, mode=self.mode)
        deploy.store(self.base/(name+"-off.json"), {"before":before,"after":after,"answer":result,"audit":audit})
        if self.answer is None:
            self.answer = result["choice"]
        insist(result["choice"] == self.answer, "business output drifted at "+name)
        insist(all(r["active"] == active for r in before["workers"]), "wrong version at "+name)
        if match is not None:
            insist(consistent(match, after), "resource, lineage or binding drift at "+name)
        return before

    def submit(self, name, case, *, expected, fault="none", duplicate=None, edits=None):
        folder = self.base/name
        folder.mkdir(parents=True, exist_ok=False)
        if self.hooks.is_dir():
            (self.hooks/"selection").write_text(fault)
        rid = duplicate or (name + "-" + uuid.uuid4().hex)
        action = "reload" if case else "rollback"
        cmd = [action, "--target", EDITOR, "--session", self.session, "--request-id", rid, "--full"]
        fixture = self.cfg["fixtures"][case] if case else {}
        if fixture.get("spec"):
            deploy.store(folder/"spec.json", fixture["spec"])
            cmd.extend(["--spec", str(folder/"spec.json")])
        print(self.label, name, case, fault, flush=True)
        try:
            with variants.edited(WORKSPACE, edits if edits is not None else fixture.get("edits", [])) as changes:
                deploy.store(folder/"request.json", dict(id=rid, action=action, expected=expected,
                                                       fault=fault, changes=changes, revision=self.revision))
                reply = variants.invoke(folder/"receipt.json", *cmd, env=self.env, cwd=WORKSPACE)
        finally:
            if self.hooks.is_dir():
                (self.hooks/"selection").write_text("none")
        self.actions.append({"name":name,"op":action,"fault":fault,"expected":expected,"code":reply.get("code"),
                             "request_id":rid,"receipt":digest(reply)})
        insist(reply["code"] == expected and reply["request_id"] == rid and reply["session"] == self.session,
               f"{name} expected {expected}, got {reply.get('code')}")
        if expected == "RECOVERY_REQUIRED":
            e = reply["evidence"]
            insist(e["code"] == "QUARANTINED" and e["verification"]["status"] == "INCONCLUSIVE"
                   and e["verification"]["active_version"] is None and not e.get("baseline_restored"),
                   "uncertain state presented as restored")
        if duplicate:
            insist(reply.get("replayed") and reply["evidence"] == self.reports[duplicate]["evidence"],
                   "duplicate repeated the write")
        elif expected == "REJECTED":
            restored(reply, rollback=not case)
        elif expected in ("ROLLED_BACK", "COMMITTED"):
            self.revision += 1
            current = reply["evidence"]
            if case:
                contract = reply["plan"]["verification"]
            else:
                original = self.reports[current["target_request_id"]]
                contract = original["plan"]["verification"]
                insist(application.reverses(current, original["evidence"]), "not the exact prior publication")
            insist(application.confirm(current, contract=contract), "unverified publication")
        if not duplicate:
            self.reports[rid] = reply
        return reply

    def isolated(self):
        status = runner._request(EDITOR, "status")
        try:
            verify_traffic.query(2)
        except urllib.error.HTTPError as exc:
            http = exc.code
            exc.close()
        else:
            http = 200
        deploy.store(self.base/"isolation.json", {"status":status,"http":http})
        gate = status["frontends"][0]["admission"]
        insist(http == 503 and status["code"] == "RECOVERY_REQUIRED" and not gate["open"]
               and gate["quarantined"], "unconfirmed engine must not accept work")

    def active(self, reply):
        return reply["evidence"]["verification"]["active_version"]

    def audit(self, name):
        snapshot = deploy.state(EDITOR)
        idle.evaluate(snapshot, tp=self.cfg["tp"], revision=self.revision, mode=self.mode)
        report = idle.audit_weights(EDITOR)
        deploy.store(self.base/(name+"-weights.json"), {"source":snapshot,"result":report})
        value = idle.weight_signature(report, snapshot)
        print("byte audit", self.label, name, sum(x["bytes"] for x in value), flush=True)
        return value

    def clean(self):
        args = SimpleNamespace(output=self.base/"traffic", target=EDITOR, workspace=WORKSPACE,
                               label=self.label+"-traffic")
        asyncio.run(verify_traffic.run(args))
        traffic = deploy.load(args.output/"traffic.json")
        result = restored(traffic["trial"])
        insist(result["after"] != result["before"], "negative input did not change tokens")
        self.state("after-traffic", match=self.prior)
        # All scoped targets are real publications, not no-op plans.
        for case in ("sample", "rank", "hc", "logprob", "gdn"):
            if case not in self.cfg["fixtures"]:
                continue
            first = self.submit(case, case, expected="COMMITTED")
            self.state(case+"-active", active=self.active(first))
            self.submit(case+"-duplicate", case, duplicate=first["request_id"], expected="COMMITTED")
            back = self.submit(case+"-undo", None, expected="ROLLED_BACK")
            self.submit(case+"-undo-duplicate", None, duplicate=back["request_id"], expected="ROLLED_BACK")
            self.state(case+"-restored", match=self.prior)
        # Combine a Python receiver, a launch wrapper and its terminal JIT.
        # They must share one set of verification requests.
        change = [item for key in ("model", "hc") for item in self.cfg["fixtures"][key]["edits"]]
        joint = self.submit("joint", "model", expected="COMMITTED", edits=change)
        self.state("joint-active", active=self.active(joint))
        self.submit("joint-undo", None, expected="ROLLED_BACK")
        self.state("joint-restored", match=self.prior)
        # Two successive versions occupy the same original model receiver.
        v2 = self.submit("v2", "model", expected="COMMITTED")
        active = self.state("v2-active", active=self.active(v2))
        edits = deepcopy(self.cfg["fixtures"]["model"]["edits"])
        edits[0]["new"] = edits[0]["new"].replace("verifier_output","nested_output")
        v3 = self.submit("v3", "model", expected="COMMITTED", edits=edits)
        insist(self.active(v2) != self.active(v3), "nested update was deduplicated")
        other = self.state("v3-active", active=self.active(v3))
        bad = deepcopy(edits)
        bad[0]["new"] = bad[0]["old"].replace("return output", "return output * 0.0")
        answer = self.submit("nested-reject", "model", expected="REJECTED", edits=bad)
        insist(answer["evidence"]["outcome"] == "ACCURACY_FAILED", "nested error not detected")
        self.state("nested-recovered", active=self.active(v3), match=other)
        self.submit("v3-undo", None, expected="ROLLED_BACK")
        self.state("v2-restored", active=self.active(v2), match=active)
        self.submit("v2-undo", None, expected="ROLLED_BACK")
        self.state("base-restored", match=self.prior)

    def events(self):
        return [json.loads(line) for line in (self.hooks/"observed.jsonl").read_text().splitlines()]

    def faults(self):
        if (self.base/"retry-index.json").exists():
            extra = self.submit("supplement", "sample", fault="first-miss", expected="COMMITTED")
            light = extra["evidence"]["light"]
            insist(light["supplementary"] == 1 and len(light["recipes"]) == 2
                   and len([r for r in light["waves"] if r["phase"] == "supplementary"]) == 1,
                   "expected one targeted supplementary wave")
            self.state("supplement-active", active=self.active(extra))
            self.submit("supplement-undo", None, expected="ROLLED_BACK")
            self.state("supplement-restored", match=self.prior)
        tests = [("install","sample"), ("missing","sample"), ("tile","rank")]
        if self.mode == "graph":
            tests.extend([("rebuild","model"), ("stale","model"), ("graph","model"), ("fusion","gdn")])
        for fault,case in tests:
            reply = self.submit("reject-"+fault, case, fault=fault, expected="REJECTED")
            self.state("restored-"+fault, match=self.prior)
            if fault not in ("install","rebuild"):
                insist(reply["evidence"]["before"] == reply["evidence"]["after"], "wrong failure cause")
            events = [e for e in self.events() if e["tx"] == reply["evidence"]["verification"]["plan"]["tx"]]
            insist(any(e["point"] == fault for e in events), "fault was never exercised")
            if fault == "tile":
                launch, = [e for e in events if e["point"] == "launch"]
                insist(launch["misses"] > 0 and launch["observations"] and
                       all(t["parameters"]["TILE"] == 2048 and t["binary"] for t in launch["observations"]),
                       "wrong tile was not physically submitted")
        original = self.submit("keep", "model", expected="COMMITTED")
        active = self.state("keep-active", active=self.active(original))
        refused = self.submit("broken-rollback", None, fault="install", expected="REJECTED")
        insist(refused["evidence"]["verification"]["active_version"] == self.active(original),
               "a failed undo must keep the published version")
        self.state("kept-after-failure", active=self.active(original), match=active)
        self.submit("retry-rollback", None, expected="ROLLED_BACK")
        self.state("after-retry", match=self.prior)
        insist(self.audit("restored") == self.weights, "weight bytes after rollback failures")
        self.submit("unknown-parent", "sample", expected="RECOVERY_REQUIRED", fault="uncertain")
        insist(self.events()[-1]["point"] == "uncertain", "recovery proof fault was not injected")
        self.isolated()

    def go(self):
        status = runner._request(EDITOR, "status")
        self.session = status["session"]
        self.prior = self.state("initial")
        if self.stage != "commit":
            self.weights = self.audit("initial")
        if self.stage == "clean":
            self.clean()
            insist(self.audit("restored") == self.weights, "weight bytes after explicit or nested rollback")
        elif self.stage == "faults":
            self.faults()
        else:
            self.submit("missing-commit", "sample", expected="RECOVERY_REQUIRED", fault="commit")
            insist(self.events()[-1]["point"] == "commit", "commit fault was not injected")
            self.isolated()
        deploy.store(self.base/"summary.json", {"mode":self.mode, "status":"PASS", "stage":self.stage,
                                             "config":digest(self.cfg), "actions":self.actions,
                                             "revision":self.revision, "session":self.session,
                                             "quarantined":self.stage!="clean"})
        print("PASS", self.label, self.revision, self.stage, flush=True)


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--pkg", type=Path, required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--config", type=Path)
    p.add_argument("--index", type=Path)
    p.add_argument("--modes", nargs="+", default=["graph","eager"], choices=["graph","eager"])
    p.add_argument("--stages", nargs="+", default=["clean","faults","commit"], choices=["clean","faults","commit"])
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z][a-zA-Z0-9_-]{0,22}",args.label):
        p.error("expected a unique name for this run")
    cfg, _ = runner.configuration(args.config or args.pkg/"benchmarks/acceptance/a5.json")
    for mode in args.modes:
        for stage in args.stages:
            label = f"{args.label}-{mode[0]}-{stage}"
            env = environment(args.pkg, "B1")
            if stage == "clean":
                # This legacy safety matrix undoes both V3 and V2. The default
                # single-parent contract is exercised by benchmarks.stability.
                env["ASCEND_HOTRELOAD_HISTORY"] = "multi"
            env["RSI_LIVE_AUDIT_WEIGHTS"] = "1"
            if args.index:
                env["ASCEND_HOTRELOAD_LIGHT_INDEX"] = str((args.index/mode/"functions/index.json").resolve(strict=True))
            base = RUNS/args.label/mode/stage
            base.mkdir(parents=True, exist_ok=False)
            if "HR_A5_DISPOSABLE_FAULT_DIR" in os.environ:
                raise RuntimeError("test hook must not be present in the parent")
            anchor = base.parent/"clean/sample/receipt.json"
            if stage == "faults" and anchor.is_file():
                # Reuse a real successful LIGHT request and reserve exactly
                # one alternate shape for this failure lab. No cached tokens
                # or claims of execution carry over to the fresh instance.
                prior = deploy.load(anchor)
                e = prior["evidence"]
                insist(application.confirm(e, contract=prior["plan"]["verification"]), "invalid LIGHT anchor")
                light = e["light"]
                recipe, = light["recipes"]
                binding = dict(layout=light["layout"],hits=["runner.sample_tokens"])
                hints = [{**recipe, **binding, "count":n, "cost_us":n*1000, "reserve":n==2} for n in (1,2)]
                store = base/"retry-index.json"
                deploy.store(store, dict(version=1, model=light["model"], waves=hints))
                env["ASCEND_HOTRELOAD_LIGHT_INDEX"] = str(store)
            run = Run(base,cfg,env,mode,label,stage)
            service = launch(label, mode, args.pkg, env)
            try:
                run.go()
            finally:
                if service.poll() is None:
                    stop(service)


if __name__ == "__main__":
    main()
