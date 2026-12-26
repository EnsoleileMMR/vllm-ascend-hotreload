"""Atomically update all worker slots in grouped changes, require execution per rank."""
import json,sys,os
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from vllm_ascend_hotreload.api.release import Source,publish
from vllm_ascend_hotreload.api.serving import Service
from vllm_ascend_hotreload.api.protocol import Binding,Batch,Rollback
from vllm_ascend_hotreload.rsi_sites import KEYS,SITES
from vllm_ascend_hotreload.product import create
from vllm_ascend_hotreload.runtime import Runtime
from benchmarks.integrity import inspect_weights

def run(root,tp):
    def note(**x):
        with (root/"sweep.jsonl").open("a") as f:print(json.dumps(x),file=f)
    files={"L0":"candidates/host.py","L1":"candidates/linked","L2":"candidates/forward.py","L3":"native/rsi_gain1_alt.so"}
    signer=Ed25519PrivateKey.generate()
    table=[(s,"candidates/mlp.py" if s.endswith(".mlp") else files[SITES[s]]) for s in KEYS.values()]
    negatives=[]
    for n in (1,2,4,8):
        path=root/f"negative_{n}.py"
        path.write_text('ABI,LEVEL=1,"L2"\ndef invoke(previous,*a,**kw):\n    h=previous(*a,**kw)\n    return h*0.0 if h.shape[0]=='+str(n)+' else h\n')
        negatives.append(("model.forward",path))
    approved=publish(root,1,tp,table+negatives,signer)
    negatives=approved[-4:]
    approved=approved[:-4]
    keys=dict(approved)
    source=Source(root,signer.public_key().public_bytes_raw())
    llm=create(tp,graph=os.getenv("TEST_MODE","FULL_DECODE_ONLY"))
    try:
        rt=Runtime(llm)
        svc=Service(rt,"Qwen3-8B",[],root/"db",source)
        if os.getenv("TEST_MODE")=="PIECEWISE":
            assert all(w["segments"] and min(w["segments"])>=1 for w in svc.status()["workers"])
        start=svc.durable_state()
        def weights():
            data=llm.collective_rpc(inspect_weights,timeout=120)
            for v in data:v.pop("tensors")
            note(weights=data)
            return data
        before=weights()
        def act(cls,**kw):
            d=cls(model=svc.model,instance=svc.instance,expected_epoch=svc.epoch,request_id="m"+str(svc.epoch),**kw)
            plan=svc.plan(d)
            result=svc.mutate(d)
            states=svc.status()["workers"]
            note(plan=plan,result=result,counts=[len(x["hits"]) for x in states],
                 captures=[len(x["capture_hits"]) for x in states],reason=rt.trace[-1].get("reason","")[:720])
            assert result["code"]=="COMMITTED",result
        for level in ("L0","L1","L2","L3"):
            names=[s for s in keys if SITES[s]==level]
            for i in range(0,len(names),90):
                act(Batch,site="bindings.apply",changes=[Binding(site=s,sha256=keys[s]) for s in names[i:i+90]])
        states=svc.status()["workers"]
        for w in states:
            assert set(w["hits"])==set(KEYS) and min(w["hits"].values())>0
            if w["graphs"]:
                assert set(w["capture_hits"])=={k for k in KEYS if not k.startswith("L0")}
        note(active=list(keys),ranks=states)
        for n,(site,key) in zip((1,2,4,8),negatives):
            d=Batch(model=svc.model,instance=svc.instance,expected_epoch=svc.epoch,request_id=f"negative{n}",
                    site="bindings.apply",changes=[Binding(site=site,sha256=key)])
            current=svc.durable_state()
            result=svc.mutate(d)
            reason=rt.trace[-1].get("reason","")
            note(decode_negative=n,result=result,reason=reason[:350])
            assert result["code"]=="REJECTED" and reason=="canary mismatch"
            assert current==svc.durable_state()
        while svc.stack:act(Rollback,target_request_id=svc.stack[-1][0])
        assert svc.durable_state()==start and weights()==before
        note(passed=True,epoch=svc.epoch,sites=len(keys))
        svc.db.close()
    finally:llm.llm_engine.engine_core.shutdown()
if __name__=="__main__":run(Path(sys.argv[1]),int(sys.argv[2]))
