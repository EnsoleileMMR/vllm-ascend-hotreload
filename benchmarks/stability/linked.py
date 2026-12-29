"""Separate functional check of a shared L0/L1 update and the direct parent.

This short run never contributes to the 400 stability updates or AISBench totals.
"""

import argparse
from pathlib import Path
import time
from uuid import uuid4

from .. import a5_matrix as lab
from ..a5_recovery import restored
from ..verify_traffic import query
from . import exercise, proof, sensors
from .policy import CFG, POLICY, check, hash_json, label_dir, load, save
from .run import ROOT, environment, identity
from vllm_ascend_hotreload.live.definition_history import check_retirement
from vllm_ascend_hotreload.verifier import application
from vllm_ascend_hotreload.verifier.full import runner, variants

KERNEL = "vllm_ascend.ops.triton.qwen4_exp.hc._hc_combine_final_kernel"
STEPS = [
    ("v1", "reload", None),
    ("v2", "reload", 512),
    ("v3", "reload", 256),
    ("preview", "try", 512),
    ("v4", "reload", 512),
    ("bad", "fault", 256),
    ("undo", "rollback", 256),
]


def edits(i, operation, block):
    if operation == "rollback":
        return []
    changes = [exercise.change(None if operation == "fault" else 7000 + i)]
    if block:
        path, old, new = exercise.FILES["hc"]
        changes.append(dict(path=path, old=old, new=new.format(block=block)))
    return changes


def launches(rows, mode, block, *, parent):
    check(len(rows) == 2, "both ranks required")
    result = []
    for rank, row in enumerate(rows):
        item = row["proof"] if parent else row["active"]["stats"]["joint"]
        check(
            rank == row["rank"]
            and not any(item[k] for k in ("retired_calls", "unidentified", "parameter_misses", "probes")),
            "joint execution or cleanup failure",
        )
        check(item["expected_parameters"] == {KERNEL: {"BLOCK_SIZE": block}}, "wrong launch plan")
        calls = item["kernel_calls" if parent else "launches"]
        observations = item["observations"]
        check(
            observations and list(calls) == [KERNEL] and calls[KERNEL] == sum(obs["count"] for obs in observations),
            "unattributed launch",
        )
        binaries = set()
        for obs in observations:
            params = obs["parameters"]
            check(
                obs["symbol"] == KERNEL
                and not obs["warmup"]
                and obs["count"] > 0
                and obs["binary"]
                and params["BLOCK_SIZE"] == block
                and obs["grid"][-1] == (params["GROUP_DIM"] + block - 1) // block,
                "wrong specialization",
            )
            binaries.add(obs["binary"])
        check(any(obs["capture"] for obs in observations) == (mode == "graph"), "wrong capture path")
        if mode == "graph":
            check(item["captures"][KERNEL] >= len(CFG["shapes"]), "insufficient captures")
        result.append(dict(rank=rank, block=block, launches=calls[KERNEL], binaries=sorted(binaries)))
    return result


class Check:
    def __init__(self, mode, first):
        self.mode = mode
        self.revision = self.generation = 0
        self.chain = []
        self.current = self.block = self.token = self.answer = None
        self.session = first["session"]
        self.instance = sensors.admission(first, self.session, 0)["instance"]
        self.participants = None
        self.ids = set()

    def state(self):
        return self.revision, self.chain.copy(), self.generation

    def ordinary(self, sample):
        for snap in (sample["before"], sample["after"]):
            sensors.verify_state(snap, self.mode, *self.state())
            if self.participants is None:
                self.participants = sensors.participants(snap)
            check(
                self.participants == sensors.participants(snap)
                and snap["state"]["instance"] == self.instance
                and snap["state"]["target"] == (self.current["request_id"] if self.current else None),
                "service identity, weight storage or undo drift",
            )
        sensors.compare_off(sample["before"], sample["after"], self.mode, self.revision)
        if self.answer is None:
            self.answer = sample["answer"]["choice"]
        check(self.answer == sample["answer"]["choice"], "ordinary inference changed")

    def action(self, req, reply):
        name, operation, block = STEPS[len(self.ids)]
        check("base_revision" in reply, (name, reply.get("code"), reply.get("reason")))
        check(
            name == req["name"]
            and req["id"] == reply["request_id"]
            and req["id"] not in self.ids
            and req["revision"] == self.revision
            and reply["base_revision"] == self.revision
            and reply["session"] == self.session
            and not reply.get("replayed"),
            "wrong request",
        )
        self.ids.add(req["id"])
        want = {"reload": "COMMITTED", "try": "TRIAL_RESTORED", "rollback": "ROLLED_BACK", "fault": "REJECTED"}[
            operation
        ]
        check(reply["code"] == want, (name, reply["code"], reply.get("reason")))
        data = reply["evidence"]
        graph = self.mode == "graph"
        check(
            data["instance"] == self.instance
            and data["verification"]["mode"] == "LIGHT"
            and data["request_id"] == req["id"]
            and "benchmark" not in data,
            "different mode or service",
        )
        if self.token is None:
            self.token = data["before"]
        check(self.token == data["before"], "baseline drift")
        stats = {}
        if operation != "rollback":
            source = reply["plan"]["source"]
            check(
                req["changes"] == {s["path"]: dict(before=s["base"], after=s["target"]) for s in source["files"]}
                and source.get("parent_lineage", []) == self.chain
                and source["strategy"] == ("joint_update" if block else "swap_definition"),
                "source mismatch",
            )
        if operation == "fault":
            restored(reply)
            check(
                data["after"] != self.token == data["restored"] and data["outcome"] == "ACCURACY_FAILED",
                "not the intended rejection",
            )
            self.generation += 2 * int(graph)
            proof._observed_workers(
                data["recovered_participants"]["worker"], graph, self.chain, self.generation, recovery=True
            )
            rows = data["verification"]["recovery_execution"]["rows"]
            stats["recovery"] = launches(rows, self.mode, self.block, parent=True)
        elif operation == "rollback":
            check(
                data["target_request_id"] == self.current["request_id"]
                and self.current["base_revision"] == reply["restored_revision"]
                and application.reverses(data, self.current["evidence"])
                and application.confirm(data, contract=self.current["plan"]["verification"]),
                "wrong explicit rollback",
            )
            self.generation += int(graph)
            self.chain = self.chain[:-1]
            self.current = None
            stats["parent"] = launches(data["verification"]["execution"]["rows"], self.mode, block, parent=True)
            proof._observed_workers(data["workers"], graph, self.chain, self.generation)
            self.revision += 1
        else:
            self.generation += int(graph)
            plan = reply["plan"]
            testing = operation == "try"
            check(application.confirm(data, trial=testing, contract=plan["verification"]), "candidate failed")
            sequence = self.chain + [plan["spec"]["variant"]]
            proof._observed_workers(data["workers"], graph, sequence, self.generation)
            if block:
                stats["candidate"] = launches(data["workers"], self.mode, block, parent=False)
            if testing:
                self.generation += int(graph)
                r = data["restoration"]
                check(r["after"] == self.token and data["baseline_restored"], "trial did not restore")
                proof._observed_workers(r["workers"], graph, self.chain, self.generation)
                stats["parent"] = launches(r["verification"]["execution"]["rows"], self.mode, self.block, parent=True)
            else:
                if self.chain:
                    check_retirement(data, sequence, ["worker"])
                self.block, self.chain, self.current = block, sequence[-2:], reply
                self.revision += 1
        check(
            reply["revision"] == self.revision and (operation == "fault" or data["after"] == self.token),
            "wrong published revision or tokens",
        )
        return dict(
            name=name,
            code=want,
            revision=self.revision,
            generation=self.generation,
            lineage=self.chain.copy(),
            launches=stats,
            receipt=hash_json(reply),
        )


def run_group(folder, mode, env, proc, cache):
    status = runner._request(lab.EDITOR, "status")
    save(folder / "start.json", status)
    ck = Check(mode, status)
    monitor = sensors.Sensors(lab.EDITOR, proc, mode, env, ck.session, cache)

    def ordinary(name):
        sample = {
            "before": monitor.sample(*ck.state()),
            "answer": query(CFG["http"]["queued"]),
            "after": monitor.sample(*ck.state()),
        }
        save(folder / (name + "-off.json"), sample)
        ck.ordinary(sample)

    ordinary("baseline")
    for i, (name, op, block) in enumerate(STEPS):
        rid = "linked-" + name + "-" + uuid4().hex
        cmd = [
            "reload" if op == "fault" else op,
            "--target",
            lab.EDITOR,
            "--request-id",
            rid,
            "--expected-revision",
            str(ck.revision),
            "--session",
            ck.session,
            "--full",
        ]
        with variants.edited(lab.WORKSPACE, edits(i, op, block)) as manifest:
            info = dict(id=rid, name=name, operation=op, changes=manifest, revision=ck.revision)
            save(folder / (name + "-request.json"), info)
            reply = variants.invoke(folder / (name + "-receipt.json"), *cmd, env=env, cwd=lab.WORKSPACE)
        print(mode, name, reply.get("code"), flush=True)
        ck.action(info, reply)
        ordinary(name)
    denied = variants.invoke(
        folder / "consumed.json",
        "rollback",
        "--target",
        lab.EDITOR,
        "--session",
        ck.session,
        "--request-id",
        "used-" + uuid4().hex,
        "--full",
        env=env,
        cwd=lab.WORKSPACE,
    )
    check(denied["code"] == "NO_HISTORY", "rollback succeeded twice")
    ordinary("consumed")


def replay(folder):
    ck = Check(folder.name, load(folder / "start.json"))
    ck.ordinary(load(folder / "baseline-off.json"))
    steps = []
    for name, _, _ in STEPS:
        steps.append(ck.action(load(folder / (name + "-request.json")), load(folder / (name + "-receipt.json"))))
        ck.ordinary(load(folder / (name + "-off.json")))
    check(load(folder / "consumed.json")["code"] == "NO_HISTORY", "expired credential")
    ck.ordinary(load(folder / "consumed-off.json"))
    return dict(status="PASS", session=ck.session, steps=steps, answer=hash_json(ck.answer))


def main():
    arg = argparse.ArgumentParser(allow_abbrev=False)
    arg.add_argument("label")
    arg.add_argument("--modes", nargs="+", choices=CFG["modes"], default=CFG["modes"])
    arg.add_argument("--verify", type=Path)
    args = arg.parse_args()
    if args.verify:
        for mode in args.modes:
            report = replay(args.verify / mode)
            check(report == load(args.verify / (mode + ".json")), "changed joint report")
            print(mode, report["status"])
        return
    env, cache = environment()
    base = label_dir(args.label)
    base.mkdir(mode=0o700)
    save(base / "lab.json", dict(policy=POLICY, lab=identity(env, cache), start_ns=time.time_ns()))
    for mode in args.modes:
        folder = base / mode
        folder.mkdir()
        service = lab.launch("sl" + args.label + mode[0], mode, ROOT, env)
        try:
            run_group(folder, mode, env, service, cache)
        finally:
            if service.poll() is None:
                lab.stop(service)
        save(base / (mode + ".json"), replay(folder))
        print(mode, "PASS", flush=True)


if __name__ == "__main__":
    main()
