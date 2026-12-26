"""Recheck the archived records without any accelerator or third party dependencies."""
from pathlib import Path
import json,hashlib,sys
from vllm_ascend_hotreload.rsi_sites import HOST,KEYS,SITES
from vllm_ascend_hotreload.topology import verify
if not __debug__:raise SystemExit("assertions required, run without -O")
root=Path(__file__).resolve().parent/"benchmarks"/"evidence4"
hashes={}
def read(name):
    data=(root/name).read_bytes()
    hashes[name]=hashlib.sha256(data).hexdigest()
    return [json.loads(x) for x in data.decode("utf8").splitlines() if x.startswith(("{","["))]

def sweep(name):
    rows=read(name+"-sweep.jsonl")
    assert rows[-1]=={"passed":True,"epoch":12,"sites":len(KEYS)}
    weights=[r["weights"] for r in rows if "weights" in r]
    assert len(weights)==2 and weights[0]==weights[1]
    active=next(r for r in rows if "active" in r)
    assert set(active["active"])==set(KEYS.values())
    ranks=active["ranks"]
    assert [v["rank"] for v in ranks]==list(range(len(weights[0])))
    for w in ranks:
        assert w["ready"] and set(w["hits"])==set(KEYS) and min(w["hits"].values())>0
        assert set(w["capture_hits"])=={k for k in KEYS if not k.startswith("L0")}
        assert w["graphs"]==[1,2,4,8] and min(w["capture_hits"].values())>0
        assert w["replays"]["1"]>0
    ok=[v["result"] for v in rows if "plan" in v]
    assert [r["epoch"] for r in ok if r["code"]=="COMMITTED"]==list(range(1,13))
    neg=[v for v in rows if "decode_negative" in v]
    if name.startswith(("neg","noqueue")):
        assert [r["decode_negative"] for r in neg]==[1,2,4,8]
        assert all(v["result"]["code"]=="REJECTED" and v["result"]["epoch"]==6
                   and v["reason"]=="canary mismatch" for v in neg)
    return dict(ranks=len(ranks),worker_bindings=len(KEYS),capture_bindings=255,epochs=len(ok),
                segments=ranks[0].get("segments"),weight_check=weights[0],decode_rejections=len(neg))

def coverage(name):
    rows=read(name+"-coverage.jsonl")
    assert rows[-1]["passed"] and rows[-1]["final"]==rows[0]["initial"]
    ok=[v for v in rows if "result" in v and v["result"]["code"]=="COMMITTED"]
    assert [r["result"]["epoch"] for r in ok]==list(range(1,49))
    rejects=[r["result"]["site"] for r in rows if "result" in r and r["result"]["code"]=="REJECTED"]
    assert rejects==(["scheduler.prefill","scheduler.schedule"] if name=="final2" else ["scheduler.schedule"])
    assert any(set(v["host"])==set(HOST) and min(v["host"].values())>0 for v in ok)
    long=[r for r in rows if "counts" in r]
    assert all(v["tokens"]==long[0]["tokens"] for v in long)
    assert long[0]==long[-1] and long[0]["counts"][0]==[130,130]
    changed=next(v for v in long if v["threshold"]==64)
    assert changed["counts"][:3]==[[64,64],[64,64],[2,2]]
    delta=max(abs(a-b) for one,two in zip(long[0]["logprobs"],changed["logprobs"]) for a,b in zip(one,two))
    return dict(tp=rows[0]["tp"],mode=rows[0]["mode"],host_bindings=len(HOST),epochs=len(ok),
                rejected=rejects,max_abs_selected_logprob_delta=delta,restored=True)

def warm():
    rows=read("warm3-warm.jsonl")
    assert rows[-1]["passed"]
    weights=[v["weights"] for v in rows if "weights" in v]
    assert len(weights)==3 and weights[0]==weights[1]==weights[2]
    updates=[v for v in rows if "generation" in v]
    assert [v["length"] for v in updates]==[512,1024]
    assert all(v["reattached"]==weights[0]["count"] and v["bytes"]==weights[0]["bytes"] for v in updates)
    return dict(transitions=updates,weights=weights[0])

def topology(name):
    rows=read(name+"-topology.jsonl")
    assert rows[-1]["passed"]
    refs={tuple(v["reference"]):v["digest"] for v in rows if "reference" in v}
    initial=rows[2]["initial"]
    assert initial["digest"]==refs[(1,1)]
    out=[]
    for v in rows[3:5]:
        layout=tuple(v["target"])
        info=v["info"]
        verify(info,layout)
        assert info["digest"]==refs[layout] and info["probe"][-2:]==v["sample"]
        out.append(dict(tp=layout[0],pp=layout[1],elapsed=info["elapsed"],token_change=v["token_change"],
                        target_digest=info["digest"],last_probe=v["sample"][-1][0]))
    assert rows[4]["sample"]==rows[2]["sample"]
    return out
def api(name="api1"):
    rows=read(name+"-signed.jsonl")
    last=rows[-1][-1]
    assert len(rows)==88 and last["epoch"]==26 and last["state"]=="READY" and not last["bindings"] and not last["host"]
    chats=[v["choices"] for op,d,c,v in rows if op=="chat" and c==200]
    assert len(chats)==24 and all(v==chats[0] for v in chats)
    return dict(requests=len(rows),chats=len(chats),epoch=last["epoch"],negative_http=sum(c>=400 for _,_,c,_ in rows))
def main():
    builds=read("build4.log")
    assert [v["hit"] for v in builds]==[False,True,False,True]
    assert builds[0]["sha"]==builds[1]["sha"]!=builds[2]["sha"]==builds[3]["sha"]
    failed={}
    for name in ("negfull","diagfull","fence"):
        records=read(name+"-sweep.jsonl")
        assert not any(x.get("passed") for x in records)
        failed[name]=[r["result"]["code"] for r in records if "result" in r]
    assert failed["diagfull"][-1]=="QUARANTINED"
    stalled=read("api2-signed.jsonl")
    assert len(stalled)==49 and stalled[-1][3]["rsi_epoch"]==11
    failed["api2"]=dict(requests_with_reply=len(stalled),last_epoch=11)
    result=dict(incomplete_runs=failed,image="aa3c8b28c555",registered_code_sites=len(SITES),http={n:api(n) for n in ('api1','api2q')},native_build=builds,
        runs={v:coverage(v) for v in ("graph1b","eager2b","final2")},
        sweeps={v:sweep(v) for v in ("all1","all2","piece1","negpw","noqueue","noqueue2")},
        resident=warm(),tensor=topology("tp6"),pipeline=topology("ppchange"),sha256=hashes)
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
