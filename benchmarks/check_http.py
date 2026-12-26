"""Validate HTTP evidence independently, including failed writes and mixed rollback."""
import json,sys
from pathlib import Path
from collections import Counter

def require(value,why):
    if not value:raise ValueError(why)

def check(folder,tp):
    rows=[json.loads(x) for x in (folder/"http.jsonl").read_text(encoding="utf8").splitlines()]
    states=[r for op,d,h,r in rows if op=="status" and h==200]
    first=states[0]
    require(first["epoch"]==0 and first["state"]=="READY","fresh")
    baseline=None
    writes={}
    versions={}
    errors=Counter()
    chats=0
    for op,d,h,r in rows:
        if "error" in r:
            errors[r["error"]["code"]]+=1
            require(h>=400,"error status")
        elif op=="chat":
            if baseline is None:baseline=r["choices"]
            require(r["choices"]==baseline and h==200,"answer drift")
            chats+=1
        elif op=="status":
            require(len(r["workers"])==tp and r["instance"]==first["instance"],"instance")
            require(sorted(w["rank"] for w in r["workers"])==list(range(tp)),"rank")
            require(len({(w["epoch"],w["key"]) for w in r["workers"]})==1,"mixed state")
            require(all(w["ready"] and w["graphs"]==[1,2,4,8] for w in r["workers"]),"graph")
            versions[r["epoch"]]=r
        elif op in ("apply","rollback"):
            key=d["request_id"]
            if r["replayed"]:
                require((d,dict(r,replayed=False))==writes[key],"bad replay")
                continue
            require(key not in writes and r["request_id"]==key,"duplicate")
            writes[key]=(d,r)
            if key in ("change7","corrupt"):
                require(h==409 and r["code"]=="REJECTED" and r["epoch"]==d["expected_epoch"],"wrong MLP")
            else:
                require(h==200 and r["code"]=="COMMITTED" and r["epoch"]==d["expected_epoch"]+1,"write")
    require(set(versions)==set(range(35)) and len(writes)==36 and chats>=34,"coverage")
    require(set(["STALE","UNAUTHORIZED","NOT_APPROVED","INVALID_REQUEST","CAPACITY","NOT_LATEST",
                 "ID_CONFLICT","NOT_ACTIVE","RESTORE_BUDGET","RESTORE_ADMISSION","INSTANCE_MISMATCH"])<=errors.keys(),"missing controls")
    for i in range(7):
        d,r=writes["change"+str(i)]
        s=versions[r["epoch"]]
        for w in s["workers"]:
            if "sha256" in d:
                require(d["sha256"] in s["bindings"].values() and w["calls"]>0 and w["replays"].get("1",0)>0,"inactive")
                prev=versions[r["epoch"]-1]["workers"][w["rank"]]
                require(w["rebuilds"]-prev["rebuilds"]==(0 if i==0 else 1),"recapture")
            else:
                require(all(s[k]==d[k] for k in ("tokens","reserved_blocks","active_limit") if k in d),"budget")
    require(versions[4]["active"]==versions[5]["active"]==versions[3]["active"] and
            versions[4]["reserved_blocks"]==64 and versions[5]["reserved_blocks"]==0,"nested rollback")
    require(all(states[-1][k]==first[k] for k in ("active","tokens","reserved_blocks","active_limit","state","rollback_target")),"restore")
    require((folder/"passed").read_text()=="34","incomplete")
    require(versions[22]["bindings"]==versions[23]["bindings"]==versions[29]["bindings"]==versions[30]["bindings"],"manifest")
    for epoch in (22,23,29,30):
        state=versions[epoch]
        require(set(state["bindings"])=={"L0","L1","L2","L3"} and
                all(all(w["hits"].get(k,0)>0 for k in state["bindings"]) for w in state["workers"]),"composition")
    require(versions[25]["reserved_blocks"]==63 and versions[26]["active_limit"]==2,"limits")
    for epoch in range(24,29):
        require(set(versions[epoch]["bindings"])=={"L0","L2","L3"},"remove")
    for i in range(tp):
        original=first["kv"][i]
        small=versions[23]["kv"][i]
        restored=versions[30]["kv"][i]
        require(small["blocks"]==128 and small["kv_bytes"]<original["kv_bytes"]==restored["kv_bytes"]
                and small["allocated"]<original["allocated"],"physical")
    return dict(blocks=first["blocks"],bytes_per_rank=first["kv"][0]["kv_bytes"],reduced=versions[23]["kv"][0]["kv_bytes"],http=len(rows),chats=chats,errors=errors,ms={k:v["elapsed_ms"] for k,(d,v) in writes.items() if k.startswith("change")})

if __name__=="__main__":
    for name,tp in [("solo",1),("dual",2)]:
        print(name,json.dumps(check(Path(sys.argv[1])/name,tp)))
