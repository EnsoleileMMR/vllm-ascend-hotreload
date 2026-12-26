"""Generate a small, human-auditable release report directly from raw test records."""
from benchmarks.check_http import check,require
from benchmarks.audit_results import inspect
from pathlib import Path
import json,hashlib,sys

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def inspect_physical(p):
    rows=[json.loads(x) for x in p.read_text().splitlines()]
    results=[x for x in rows if "scores" in x]
    require(rows[-1].get("complete") and len(results)==4 and all(x==results[0] for x in results),"integrity")
    require([x["site"] for x in rows if "site" in x]==["L0","L1","L2","L3"],"sites")
    require([x["undo"] for x in rows if "undo" in x]==list(range(4)),"undo")
    initial=next(x["initial"] for x in rows if "initial" in x)
    recover=next(x["recovered"] for x in rows if "recovered" in x)
    end=next(x["grow"][1] for x in rows if "grow" in x)
    for i,a in enumerate(initial):
        require(a["blocks"]==end[i]["blocks"]>recover[i]["blocks"]==128,"blocks")
        require(a["kv_bytes"]==end[i]["kv_bytes"]>recover[i]["kv_bytes"],"storage")
    return dict(**results[0],original=initial,recovered=recover,restored=end)

def report(p):
    rows=[json.loads(x) for x in p.read_text().splitlines()]
    a=check(p.parent,len(next(r["workers"] for op,d,h,r in rows if op=="status" and h==200)))
    a["sequence"]=[[d["request_id"],r["epoch"],r["code"],r["elapsed_ms"]] for op,d,h,r in rows
        if op in ("apply","rollback") and r.get("replayed")==False]
    a["checkpoints"]=[dict(epoch=e,sites=sorted(r["bindings"]),hits=[w["hits"] for w in r["workers"]],
        allocated=[k["allocated"] for k in r["kv"]],blocks=r["blocks"],limit=r["active_limit"],held=r["reserved_blocks"])
        for e,r in {z["epoch"]:z for op,d,h,z in rows if op=="status" and h==200}.items()
        if e in (0,22,23,24,26,29,30,34)]
    return a

if __name__=="__main__":
    for raw in sys.argv[1:]:
        p=Path(raw)
        fn={"http.jsonl":report,"physical.jsonl":inspect_physical}.get(p.name,inspect)
        print(json.dumps(dict(file=str(p),sha256=digest(p),result=fn(p))))
