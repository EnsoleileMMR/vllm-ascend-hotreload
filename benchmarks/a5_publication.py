"""Measure live reload and the following user-initiated rollback separately.

Run the parent orchestration with the candidate package on PYTHONPATH. Both
versions use their own production CLI, engine and Workers. No candidate
audit code is injected in an older CLI, service or agent decision window.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

if __package__:
    from . import a5_matrix as lab, agent_loop as policy
    from .compare_light import check, measure, read, require, summarize
else:
    import a5_matrix as lab
    import agent_loop as policy
    from compare_light import check, measure, read, require, summarize

from vllm_ascend_hotreload.verifier import application

NS = time.perf_counter_ns
ARMS = ("A1", "B0", "B1")


def transact(dest, env, action, rid, session, revision, extra):
    cmd = ["hr", action, "--target", lab.EDITOR, "--session", session, "--expected-revision", str(revision),
           "--request-id", rid, "--full", *extra]
    start = NS()
    result = subprocess.run(cmd, cwd=lab.WORKSPACE, env=env, timeout=1200, capture_output=True)
    stop = NS()
    (dest/(rid+".json")).write_bytes(result.stdout)
    if result.stderr:
        (dest/(rid+".err")).write_bytes(result.stderr)
    receipt = json.loads(result.stdout)
    expected = "COMMITTED" if action == "reload" else "ROLLED_BACK"
    require(not result.returncode and receipt["code"] == expected, rid+": "+str(receipt.get("code")))
    require(not receipt.get("replayed") and receipt["revision"] == revision+1
            and receipt["request_id"] == rid and receipt["session"] == session, "invalid publication lineage")
    return receipt, start, stop


def status(env):
    from importlib.util import find_spec
    if not find_spec("vllm_ascend_hotreload"):
        raise RuntimeError("missing installed plugin")
    out = subprocess.run(["hr", "--json"], cwd=lab.WORKSPACE, env=env, check=True, capture_output=True)
    rows = json.loads(out.stdout)["deployments"]
    result, = [item for item in rows if item["target"] == lab.EDITOR]
    require(result["code"] == "READY" and result["topology"]["tp"] == 2, "wrong topology")
    return result


def clocks(rid, op, receipt, meta, start, decided, t1, t2, t3):
    return dict(**meta, id=rid, action=op, planner_ns=decided-start, edit_ns=t1-decided, cli_ns=t2-t1,
                controller_ns=receipt["controller_ns"], gate_ns=receipt["evidence"]["admission_closed_ns"],
                loop_ns=t3-start, review_ns=t3-t2, patch_loop_ns=t3-decided, wall_ns=time.time_ns())


def run(args, label, mode, arm, block):
    pkg = args.reference if arm == "A1" else args.candidate
    folder = lab.RUNS / label
    folder.mkdir(mode=0o700, exist_ok=False)
    env = lab.environment(pkg, arm)
    if args.cold:
        cache = folder/"jit-cache"
        cache.mkdir(mode=0o700)
        env["TRITON_CACHE_DIR"] = str(cache)
    base = {name:subprocess.check_output(["git","-C",str(lab.WORKSPACE),"show","HEAD:"+name])
            for name,_,_ in policy.FILES.values()}
    require(all((lab.WORKSPACE/k).read_bytes()==v for k,v in base.items()), "nonpristine edit tree")
    service = lab.launch("sv"+label, mode, pkg, env)
    try:
        state = status(env)
        session = state["session"]
        require(state["revision"] == 0, "nonempty state")
        stamp = dict(mode=mode, arm=arm, block=block, rounds=args.rounds, session=session, plugin=str(pkg),
                     policy=hashlib.sha256(Path(policy.__file__).read_bytes()).hexdigest(),
                     cold=args.cold, cases=args.cases)
        (folder/"publication.json").write_text(json.dumps(stamp,indent=2))
        spec = SimpleNamespace(block=block, rounds=args.rounds, policy="qwen", cases=args.cases, series=True, warmups=1)
        previous, revision = {}, 0
        for i, _, case in policy.schedule(spec):
            start = NS()
            rid = f"{label}-{case}-v{revision}"
            idx, agent = policy.choose(folder,case,arm,i,previous,spec)
            decided = NS()
            extra, fingerprint, changed = policy.propose(case,idx,base,lab.WORKSPACE,folder)
            try:
                primary, t1, t2 = transact(folder,env,"reload",rid,session,revision,extra)
                e = primary["evidence"]
                require(primary["plan"]["runtime"]["recapture"] == (mode == "graph" and case in ("hc","model")),
                        "wrong graph dependency")
                require("benchmark" not in e and len(e["workers"]) == 2 and all(
                        w["active"] and w["stage"] == "clean" and w["active"]["stats"]["current"]
                        and w["active"]["stats"]["calls"] > 0 for w in e["workers"]), "candidate gate")
                if arm == "A1":
                    # The old reference predates probe_active. Its Python
                    # owners prove cleanup with sealed + an unwrapped request.
                    if case != "rank":
                        require(all(w["active"]["stats"]["sealed"] for w in e["workers"])
                                and e["unwrapped"]["output"] == e["before"]["output"], "old owner cleanup")
                else:
                    require(all(w["probe_active"] is False for w in e["workers"]), "probe still installed")
                    require(e["verification"]["status"] == "PASS", "incorrect release")
                    require(arm != "B1" or i < 0 or e["before_source"] == "cache", "expected explicit-undo cache")
                previous[arm,case] = dict(choice=agent["choice"], verified=True, restored=False, verdict="committed")
                end = NS()
                meta = dict(mode=mode,case=case,block=block,arm=arm,actual_index=idx,index=i,
                            warmup=i<0,variant=fingerprint,agent=agent,decision="committed")
                commit = clocks(rid,"reload",primary,meta,start,decided,t1,t2,end)
                reverse = rid+"-undo"
                begin = NS()
                back, u1, u2 = transact(folder,env,"rollback",reverse,session,revision+1,[])
                result = back["evidence"]
                require(result["target_request_id"] == rid and result["after"]["output"] == e["before"]["output"]
                        and all(not w["active"] and not w["lineage"] and w["stage"] == "clean"
                                for w in result["workers"]), "not restored")
                previous[arm,case].update(restored=True,verdict="rolled_back")
                undo = clocks(reverse,"rollback",back,{**meta,"decision":"rolled_back","agent":{"policy":"explicit"}},
                              begin,begin,u1,u2,NS())
            finally:
                if changed:
                    path, original, update = changed
                    require(path.read_bytes() == update, "concurrent workspace update")
                    path.write_bytes(original)
            revision += 2
            with (folder/"actions.jsonl").open("a") as handle:
                for row in (commit,undo):
                    handle.write(json.dumps(row, separators=(",",":"))+"\n")
            print(rid, *(round(row[k]/1e6,2) for row in (commit,undo) for k in ("gate_ns","loop_ns")), flush=True)
        final = status(env)
        require(final["session"] == session and final["revision"] == revision, "session or revision drift")
        (folder/"complete.json").write_text(json.dumps(final,indent=2))
        print("complete", label, revision, flush=True)
    finally:
        if service.poll() is None:
            lab.stop(service)


def metric(row, receipt, label, publication_plan):
    # Both sides use the plan frozen for this publication. Each action has
    # its own actual transaction events and independent gate and CLI clocks.
    ans = measure(label,row,{**receipt,"plan":publication_plan})
    ans.update(action=row["action"])
    return ans


def audit(root, labels, complete=False):
    groups = {"reload":[],"rollback":[]}
    sessions = set()
    for label in labels:
        folder = root/label
        meta = read(folder/"publication.json")
        session = meta["session"]
        require(session not in sessions, "publication session reused")
        sessions.add(session)
        rows = [json.loads(line) for line in (folder/"actions.jsonl").read_text().splitlines()]
        final = read(folder/"complete.json")
        require(final["code"] == "READY" and final["revision"] == len(rows) == 2*len(meta["cases"])*(meta["rounds"]+1)
                and final["session"] == session, "missing action or service completion")
        for i in range(0,len(rows),2):
            a,b = rows[i:i+2]
            apply,back = (read(folder/(r["id"]+".json")) for r in (a,b))
            left,right = apply["evidence"],back["evidence"]
            require((a["action"],b["action"])==("reload","rollback") and left["request_id"]==right["target_request_id"]
                    and apply["code"]=="COMMITTED" and back["code"]=="ROLLED_BACK"
                    and apply["revision"]==i+1 and back["revision"]==i+2 and a["variant"]==b["variant"],
                    "wrong publication or rollback")
            require(left["before"]["output"] == left["after"]["output"] == right["after"]["output"],
                    "version or restoration differences")
            for r,receipt in ((a,apply),(b,back)):
                require(receipt["session"]==session and not receipt.get("replayed") and r["id"]==receipt["request_id"]
                        and r["arm"] == meta["arm"] and r["mode"]==meta["mode"]
                        and 0 < r["gate_ns"] == receipt["evidence"]["admission_closed_ns"] < r["loop_ns"]
                        and sum(r[k] for k in ("planner_ns","edit_ns","cli_ns","review_ns"))==r["loop_ns"],
                        "action identity or timing mismatch")
                check(receipt["evidence"],r,r is b)
            for old,restored in zip(left["workers"],right["workers"]):
                require(old["pid"]==restored["pid"] and old["resources"]==restored["resources"] and
                        old["epoch"]+1==restored["epoch"], "parent resources changed")
            if meta["arm"] == "A1":
                require(left["before"]["logits"] == left["after"]["logits"] == right["after"]["logits"], "old logits")
            else:
                require(application.reverses(right,left) and
                        all(application.confirm(x, contract=apply["plan"]["verification"]) for x in (left,right)),
                        "invalid LIGHT publication or recovery")
            groups["reload"].append(metric(a,apply,label,apply["plan"]))
            groups["rollback"].append(metric(b,back,label,apply["plan"]))
    results = {}
    for action, rows in groups.items():
        # compare_light's --complete also requires A0. Reload has no such arm.
        out = summarize(rows)
        if complete:
            require(len(out["groups"]) == 2*4*3 and len(out["comparisons"]) == 2*4*2, "incomplete reload pairing")
            for report in out["groups"].values():
                require(report["blocks"] == Counter({i:20 for i in range(5)}), "incomplete publication block")
        out["total"] = len(rows)
        out["warmup"] = sum(r["warmup"] for r in rows)
        results[action] = out
    return results, [*groups["reload"],*groups["rollback"]]


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--reference", type=Path)
    p.add_argument("--candidate", type=Path)
    p.add_argument("--batch", action="append", default=[], help="label/mode/A1-or-B0-or-B1/block")
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--cases", nargs="+", choices=policy.CASES, default=policy.CASES)
    p.add_argument("--cold",action="store_true")
    p.add_argument("--audit", type=Path)
    p.add_argument("--labels", nargs="+")
    p.add_argument("--output", type=Path)
    p.add_argument("--complete",action="store_true")
    args=p.parse_args()
    if args.audit:
        if not args.labels or not args.output:
            p.error("--labels and --output are required for audit")
        report,rows = audit(args.audit,args.labels,args.complete)
        args.output.mkdir(parents=True,exist_ok=True)
        (args.output/"publication.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        with (args.output/"actions.csv").open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        print("audited",len(rows),"actions",flush=True)
        return
    if not args.batch or not 2<=args.rounds<=20 or args.rounds%2:
        p.error("use one or more batches with 2..20 paired rounds")
    for item in args.batch:
        import re
        label, mode, arm, index = item.split("/")
        if not (re.fullmatch("[a-zA-Z][a-zA-Z_0-9-]{0,22}",label) and arm in ARMS and mode in ("graph","eager")):
            p.error("invalid label, mode or arm")
        print("begin",label,mode,arm,index,flush=True)
        run(args,label,mode,arm,int(index))


if __name__ == "__main__":
    main()
