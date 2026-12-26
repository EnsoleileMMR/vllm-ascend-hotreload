"""Read V3 records without torch. Emit compact, comparable results or fail closed."""
import json
import hashlib
from pathlib import Path
import sys
from benchmarks.check_http import require


def read(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]


def dtype(rows):
    require(rows[-1].get("complete"),"incomplete")
    phases=[r for r in rows if "weights" in r]
    require([r["mode"] for r in phases]==["bf16","fp32","bf16","e4m3","bf16"],"storage sequence")
    require([r["epoch"] for r in phases]==list(range(5)),"epochs")
    a=phases[0]
    require(a["weights"] and all(t["count"]==291 and t["bytes"]>0 for t in a["weights"]),"empty parameters")
    for r in phases:
        require(r["weights"]==a["weights"] and len(r["info"])==len(a["weights"]),"weight drift")
        if r["mode"]!="e4m3":require(r["sha"]==a["sha"],"lossless drift")
        for i,t in enumerate(r["info"]):
            ref=a["info"][i]
            require(t["rank"]==i and t["blocks"]==ref["blocks"] and t["storage"]==r["mode"],"rank")
            require(2*t["kv_bytes"]==ref["kv_bytes"]*{"bf16":2,"fp32":4,"e4m3":1}[r["mode"]],"bytes")
            if r["mode"]=="e4m3":
                require(0<t["scratch_bytes"]<t["kv_bytes"] and t["allocated"]<ref["allocated"],"no memory gain")
    require(any(r.get("result",{}).get("code")=="REJECTED" and r["result"]["request_id"]=="badref"
                and r["result"]["epoch"]==2 for r in rows),"wrong reference accepted")
    require(any(r.get("status")==403 and r["result"]["error"]["code"]=="PRECISION_APPROVAL_REQUIRED"
                for r in rows),"approval bypass")
    return dict(weights=a["weights"],samples=[dict(epoch=r["epoch"],format=r["mode"],sha=r["sha"],
        token_matches=r.get("token_matches"),exact=r.get("exact"),seconds=r["seconds"],
        kv_per_rank=r["info"][0]["kv_bytes"],scratch_per_rank=r["info"][0]["scratch_bytes"],
        allocated=[i["allocated"] for i in r["info"]]) for r in phases])


def recovery(rows):
    require(rows[-1].get("complete") and rows[-1]["answer_equal"],"no recovery")
    first,last=[r["initial"] for r in rows if "initial" in r]
    require(first["instance"]!=last["instance"] and first["epoch"]==0,"new instance")
    require(last["epoch"]==4 and last["restored_depth"]==4 and last["interrupted"]==1,"restore depth")
    require([r["epoch"] for r in rows if "before_durable_write" in r]==[5],"crash site")
    require([r["old_receipt"]["code"] for r in rows if "old_receipt" in r]==["INTERRUPTED","COMMITTED"],"receipts")
    end=rows[-1]["restored"]
    require(end["epoch"]==8 and end["blocks"]==first["blocks"] and not end["bindings"],"undo after restart")
    return dict(old=first["instance"],new=last["instance"],restored=last["epoch"],interrupted=last["interrupted"],
                final=end["epoch"],answer_equal=True)


def joint(rows):
    statuses=[v for op,d,h,v in rows if op=="status"]
    require(len({s["instance"] for s in statuses})==1,"server restarted")
    commits=[v for op,d,h,v in rows if op in ("apply","rollback") and h==200]
    require([r["epoch"] for r in commits]==list(range(1,23)),"history")
    require([d["request_id"] for op,d,h,r in rows if op=="apply" and r.get("code")=="REJECTED"]
            ==["corrupted","helper2"],"negative controls")
    require([h for op,d,h,r in rows if op=="approvals/refresh"][:5]==[403,403,200,403,409],"approvals")
    by_epoch={s["epoch"]:s for s in statuses}
    require(by_epoch[1]["bindings"]!=by_epoch[2]["bindings"] and
            by_epoch[3]["bindings"]==by_epoch[1]["bindings"],"native")
    require(by_epoch[5]["bindings"]!=by_epoch[6]["bindings"],"linked helper")
    require(by_epoch[22]["storage"]=="bf16" and not by_epoch[22]["bindings"],"not restored")
    require(all(s["storage"]=="bf16" and s["blocks"]==statuses[0]["blocks"] and
                [k["kv_bytes"] for k in s["kv"]]==[k["kv_bytes"] for k in statuses[0]["kv"]]
                for s in statuses),"physical change")
    require(by_epoch[14]["active_limit"]==2 and by_epoch[22]["active_limit"]==8 and
            by_epoch[22]["tokens"]==2048,"scheduler")
    require([w["rebuilds"] for w in by_epoch[14]["workers"]]==
            [w["rebuilds"] for w in by_epoch[13]["workers"]],"scheduler capture")
    for e,levels in [(13,["L0","L1","L2","L3"]),(16,["L0","L2","L3"])]:
        s=by_epoch[e]
        require(s["tokens"]==128 and sorted(s["bindings"])==levels,"mixed state")
        for w in s["workers"]:
            require(w["ready"] and w["replays"].get("1",0)>0 and
                    all(w["hits"].get(k,0)>0 and (k=="L0" or w["capture_hits"].get(k,0)>0)
                        for k in levels),"binding not executed")
    return dict(instance=statuses[0]["instance"],requests=len(rows),committed=len(commits),
        before_removal=by_epoch[13]["bindings"],after_removal=by_epoch[16]["bindings"],
        workers=by_epoch[13]["workers"],restored=by_epoch[22]["storage"])


if __name__=="__main__":
    for arg in sys.argv[1:]:
        path=Path(arg)
        fn={"verify.jsonl":dtype,"recovery.jsonl":recovery,"signed.jsonl":joint}[path.name]
        print(json.dumps(dict(file=str(path),digest=hashlib.sha256(path.read_bytes()).hexdigest(),
                              result=fn(read(path)))))
