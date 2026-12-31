"""Paired optimization loop for a disposable Git edit tree and isolated A5 service.

All commands operate on a named target. The CLI receives a new request ID for
each candidate. A deterministic search policy makes runs replayable across arms.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

CLOCK = time.perf_counter_ns
FILES = {
    "sample": ("vllm_ascend/worker/v2/model_runner.py",
               "        output = super().sample_tokens(grammar_output)",
               "        result_{k} = super().sample_tokens(grammar_output)\n        output = result_{k}"),
    "model": ("vllm_ascend/models/qwen4_exp/model.py",
              "        return output\n\n\n# Qwen4ExpForCausalLM",
              "        activated_{k} = output\n        return activated_{k}\n\n\n# Qwen4ExpForCausalLM"),
    "hc": ("vllm_ascend/ops/triton/qwen4_exp/hc.py",
           "_HC_COMBINE_FINAL_BLOCK_SIZE = 1024", "_HC_COMBINE_FINAL_BLOCK_SIZE = {block}"),
}
CASES = ("sample", "rank", "model", "hc")


def validate(action, case, response, light):
    if response["code"] != "TRIAL_RESTORED" or response.get("replayed") or response["revision"] != 0:
        raise ValueError("trial did not restore base: " + str(response)[:460])
    e = response["evidence"]
    if not e["baseline_restored"] or "admission_closed_ns" not in e or "tx_profile" not in e:
        raise ValueError("missing timing/rollback: " + str(list(e)))
    if response["plan"]["runtime"]["kind"] != ("triton" if case == "rank" else "python"):
        raise ValueError("unexpected change path")
    if ("benchmark" in e) != (action == "A0"):
        raise ValueError("wrong performance policy")
    for side in (e, e["restoration"]):
        if [r["rank"] for r in side["workers"]] != [0,1]:
            raise ValueError("incomplete TP group")
        if any(w["stage"]!="clean" or not w["graph"]["ready"] for w in side["workers"]):
            raise ValueError("unconfirmed clean graph")
        if light and (side["verification"]["mode"] != "LIGHT" or side["verification"]["status"] != "PASS"):
            raise ValueError("not a successful LIGHT transition")
    for a,b in zip(e["workers"],e["restoration"]["workers"]):
        if b["active"] is not None or b["lineage"] or a["pid"]!=b["pid"] or b["epoch"]!=a["epoch"]+1:
            raise ValueError("parent identity or lineage mismatch")
        if case=="hc" and not a["active"]["stats"].get("joint",{}).get("parameters"):
            raise ValueError("missing actual parameter")
    return e


def propose(key, index, base, workspace, dest):
    slot = index % 2
    if key == "rank":
        variant = ("tile4096","tile2048")[slot]
        payload={"code":[{"kind":"triton","target":"sample.token_ranks","source":variant}]}
        path=dest/"candidate.json"
        path.write_text(json.dumps(payload))
        return ["--spec",str(path)],hashlib.sha256(path.read_bytes()).hexdigest(),None
    name, old, new=FILES[key]
    source=base[name]
    if (workspace/name).read_bytes()!=source or source.count(old.encode())!=1:
        raise RuntimeError("edit directory changed or source template no longer matches")
    change=new.format(k="v"+str(index+1000),block=(512,256)[slot]).encode()
    candidate=source.replace(old.encode(),change)
    (workspace/name).write_bytes(candidate)
    return [],hashlib.sha256(candidate).hexdigest(),(workspace/name,source,candidate)


def current(args):
    r=subprocess.run(["hr","--json"],check=True,capture_output=True)
    rows=json.loads(r.stdout)["deployments"]
    return next(x for x in rows if x["target"]==args.target)


def choose(work, case, arm, i, previous, args):
    """A constrained two-choice Agent. The next cycle consumes the actual prior verdict.

    Every pair explores both variants. Restrict the second draw to the remaining
    untested variant so different policies still have identical candidate sets.
    The model is the local service outside the reload gate. No remote calls.
    """
    index=args.block*args.rounds+i if i>=0 else 10000+args.block*8+i
    info=previous.get((arm,case),{})
    if args.policy=="fixed":
        return index,{"policy":"fixed"}
    import urllib.request
    choices={
        "rank": ("TILE=4096","TILE=2048"), "hc": ("BLOCK_SIZE=512","BLOCK_SIZE=256"),
        "model": ("alias-a","alias-b"), "sample": ("alias-a","alias-b"),
    }[case]
    pool=[0,1] if i<0 or i%2==0 else [1-info["choice"]]
    feedback="none" if not info else ("candidate="+choices[info["choice"]]+
        " verified="+str(info["verified"])+" restored="+str(info["restored"])+" verdict="+info["verdict"])
    prompt=("Select the next hot reload experiment on Ascend A5, for "+case+
            ". Previous feedback: "+feedback+". Options: 0="+choices[0]+", 1="+choices[1]+
            ". Allowed options this round: "+",".join(map(str,pool))+
            ". Choose a safe optimization experiment. Answer with one digit. Choice:")
    payload=dict(model="qwen4",prompt=prompt,temperature=0,seed=17,max_tokens=1,ignore_eos=True,
                 allowed_token_ids=[15+x for x in pool],return_token_ids=True)
    req=urllib.request.Request("http://127.0.0.1:18205/v1/completions",json.dumps(payload).encode(),
                                {"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=90) as response:
        result=json.load(response)
    ids=result["choices"][0]["token_ids"]
    digit=result["choices"][0]["text"].strip()
    if len(ids)!=1 or ids[0]-15 not in pool or digit!=str(ids[0]-15):
        raise ValueError("agent decision not in allowed alternatives "+str(ids))
    slot=ids[0]-15
    if i>=0:
        index=index-i%2+slot
    return index,dict(policy="qwen",choice=slot,options=pool,feedback=feedback,token_ids=ids,
                      tokens=result["usage"],prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())


def schedule(args):
    cases=list(args.cases)
    if args.series:
        off=args.block%len(cases)
        for j,case in enumerate(cases[off:]+cases[:off]):
            for i in range(-args.warmups,args.rounds):
                yield i,j,case
        return
    for i in range(-args.warmups,args.rounds):
        off=(args.block+i)%len(cases)
        for j,case in enumerate(cases[off:]+cases[:off]):
            yield i,j,case


def run(args):
    dest=args.output.resolve()/args.label
    tree=args.workspace.resolve()
    if not (tree/".git").exists() or not re.fullmatch(r"[a-zA-Z0-9_-]{1,25}",args.label):
        raise ValueError("expected dedicated registered Git root and short run name")
    state=current(args)
    if (state["code"]!="READY" or state["revision"]!=0 or Path(state["workspace"]).resolve()!=tree
            or state["topology"]["tp"]!=2):
        raise RuntimeError("expected a fresh TP2 deployment on that edit tree")
    src=Path(__import__("vllm_ascend_hotreload").__file__).resolve()
    if not src.is_relative_to(args.plugin.resolve()):
        raise RuntimeError("wrong CLI checkout "+str(src))
    dest.mkdir(parents=True,exist_ok=False)
    base={name:subprocess.check_output(["git","-C",str(tree),"show","HEAD:"+name]) for name,_,_ in FILES.values()}
    if any((tree/k).read_bytes()!=v for k,v in base.items()):
        raise RuntimeError("benchmarks must start with pristine controlled files")
    (dest/"session.json").write_text(json.dumps({"plugin":str(src),"deployment":state,
        "args":vars(args),"script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},default=str,indent=2))
    n=0
    previous={}
    for i,j,case in schedule(args):
        arms=args.arms if (i+j+args.block)%2==0 else args.arms[::-1]
        for arm in arms:
            t0=CLOCK()
            rid=f"{args.label}-{arm}-{case}-r{n}"
            idx,agent=choose(dest,case,arm,i,previous,args)
            decided=CLOCK()
            fields,fingerprint,edited=propose(case,idx,base,tree,dest)
            cmd=["hr","try","--target",args.target,"--session",state["session"],"--expected-revision","0",
                 "--request-id",rid,"--full",*fields]
            if arm=="A1":
                cmd.extend(["--benchmark","0"])
            t1=CLOCK()
            try:
                reply=subprocess.run(cmd,cwd=tree,capture_output=True,timeout=720)
                t2=CLOCK()
                (dest/(rid+".json")).write_bytes(reply.stdout)
                if reply.stderr:
                    (dest/(rid+".err")).write_bytes(reply.stderr)
                record=json.loads(reply.stdout)
                e=validate(arm,case,record,arm.startswith("B"))
                if reply.returncode or record["request_id"]!=rid or record["session"]!=state["session"]:
                    raise ValueError("wrong CLI status, receipt or session")
                if bool(record["plan"]["runtime"]["recapture"])!=(args.mode=="graph" and case in ("model","hc")):
                    raise RuntimeError("wrong graph path")
                decision="validation_passed"
                if arm=="A0":
                    decision=record.get("performance",{}).get("verdict","no_verdict")
                previous[arm,case]=dict(choice=agent.get("choice",idx%2),verified=True,
                                          restored=e["baseline_restored"],verdict=decision)
            finally:
                if edited:
                    path,source,candidate=edited
                    if path.read_bytes()!=candidate:
                        raise RuntimeError("new edit discovered, refusing to overwrite it")
                    path.write_bytes(source)
            t3=CLOCK()
            row=dict(id=rid,mode=args.mode,case=case,arm=arm,index=i,block=args.block,warmup=i<0,
                     variant=fingerprint,edit_ns=t1-decided,cli_ns=t2-t1,review_ns=t3-t2,loop_ns=t3-t0,
                     planner_ns=decided-t0,agent=agent,actual_index=idx,patch_loop_ns=t3-decided,
                     controller_ns=record.get("controller_ns"),
                     gate_ns=e["admission_closed_ns"],decision=decision,wall_ns=time.time_ns())
            with (dest/"iterations.jsonl").open("a") as log:
                log.write(json.dumps(row,separators=(",",":"))+"\n")
            n+=1
            print(rid,round(row["loop_ns"]/1e6,2),round(row["gate_ns"]/1e6,2),decision,flush=True)
    end=current(args)
    if end["session"]!=state["session"] or end["revision"]!=0 or end["code"]!="READY":
        raise RuntimeError("deployment changed or unrecovered")
    (dest/"complete.json").write_text(json.dumps({"count":n,"end":end},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--target",required=True)
    p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--plugin",type=Path,required=True)
    p.add_argument("--label",required=True)
    p.add_argument("--mode",choices=["graph","eager"],required=True)
    p.add_argument("--arms",nargs="+",choices=["A0","A1","B0","B1"],required=True)
    p.add_argument("--cases",nargs="+",choices=CASES,default=CASES)
    p.add_argument("--block",type=int,default=0)
    p.add_argument("--rounds",type=int,default=20)
    p.add_argument("--warmups",type=int,default=1)
    p.add_argument("--series",action="store_true",help="contiguous trials for each operator")
    p.add_argument("--policy",choices=("fixed","qwen"),default="fixed")
    arguments=p.parse_args()
    if arguments.policy=="qwen" and (arguments.rounds%2 or not arguments.series):
        p.error("model decisions require --series and complete two-variant pairs")
    run(arguments)
