"""Test-only clients and instrumentation for signed storage changes. Keep off serving systems."""
import json
import sys
import threading
import traceback
from pathlib import Path
import secrets
import hashlib
import time

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import httpx

from vllm_ascend_hotreload.api.release import Source, publish
from vllm_ascend_hotreload.api.journal import exclusive
import vllm_ascend_hotreload.api.server as server
from vllm_ascend_hotreload.product import open_runtime
from benchmarks.integrity import inspect_weights
from benchmarks.dtype_test import corpus


def run(out,tp):
    profile_dir=Path("format" if tp==1 else "double")
    reference=[json.loads(x) for x in (profile_dir/"dtype.jsonl").read_text().splitlines()]
    assert reference[-1]["complete"]
    calibrated=next(x for x in reference if x.get("mode")=="e4m3")
    profile=dict(bf16=calibrated["source"],e4m3=calibrated["target"])
    root=out/"private"
    root.mkdir(mode=0o700)
    signer=Ed25519PrivateKey.generate()
    source=Source(root,signer.public_key().public_bytes_raw())
    publish(root,1,tp,[],signer)
    rt=open_runtime(tp)
    admin,user=secrets.token_hex(32),secrets.token_hex(32)
    def log(**data):
        with (out/"verify.jsonl").open("a") as f:print(json.dumps(data),file=f)
    def weights():
        return [{k:r[k] for k in ("count","bytes","hash")} for r in rt._llm.collective_rpc(inspect_weights)]
    def sample():
        t=time.monotonic()
        x=corpus(rt)
        return json.loads(json.dumps(x)),round(time.monotonic()-t,3)

    class Measured(server.Service):
        def execute(self,d,site):
            super().execute(d,site)
            w=weights()
            scores,elapsed=sample()
            assert w==initial
            expected=base if self.storage!="e4m3" else json.loads((profile_dir/"e4m3.json").read_text())
            assert scores==expected
            info=rt.rpc("kv_info")
            log(epoch=self.epoch,mode=self.storage,weights=w,info=info,seconds=elapsed,
                token_matches=sum(a[0]==b[0] for a,b in zip(base,scores)),exact=base==scores,
                sha=hashlib.sha256(json.dumps(scores).encode()).hexdigest())

    def client(path,stop):
        try:
            with httpx.Client(transport=httpx.HTTPTransport(uds=str(path)),base_url="http://localhost",timeout=250) as c:
                def req(route,d=None,status=200):
                    r=c.request("GET" if d is None else "POST","/v1/rsi/"+route,json=d,
                                headers={"Authorization":"Bearer "+admin})
                    assert r.status_code==status,(route,r.text)
                    if d:log(route=route,status=status,result=r.json())
                    return r.json()
                s=req("status")
                def body(rid,epoch,**kw):
                    return dict(model=s["model"],instance=s["instance"],request_id=rid,expected_epoch=epoch,**kw)
                def refresh(revision,p):
                    publish(root,revision,tp,[],signer,p)
                    req("approvals/refresh",dict(revision=revision,instance=s["instance"]))
                def check(epoch,fmt):
                    data=req("status")
                    assert data["epoch"]==epoch and data["storage"]==fmt and data["state"]=="READY"
                    assert len(data["workers"])==tp and all(i["storage"]==fmt for i in data["kv"])
                def apply(rid,epoch,mode,expect=200,digest=None):
                    d=body(rid,epoch,site="kv.storage",storage=mode,profile=digest)
                    req("plan",d,403 if expect==403 else 200)
                    return req("apply",d,expect)
                apply("unauthorized",0,"e4m3",403,profile["e4m3"])
                apply("wide",0,"fp32")
                check(1,"fp32")
                req("apply",body("unsupported",1,site="kv.resize",blocks=128),409)
                req("rollback",body("rewind",1,target_request_id="wide"))
                check(2,"bf16")
                wrong="0"*64
                refresh(2,dict(profile,e4m3=wrong))
                assert apply("badref",2,"e4m3",409,wrong)["code"]=="REJECTED"
                check(2,"bf16")
                refresh(3,profile)
                apply("compact",2,"e4m3",200,profile["e4m3"])
                check(3,"e4m3")
                req("rollback",body("unpack",3,target_request_id="compact"))
                check(4,"bf16")
                log(complete=True)
        except BaseException:
            (out/"error").write_text(traceback.format_exc())
        finally:stop()
    try:
        initial=weights()
        base,elapsed=sample()
        log(epoch=0,mode="bf16",weights=initial,info=rt.rpc("kv_info"),seconds=elapsed,
            sha=hashlib.sha256(json.dumps(base).encode()).hexdigest())
        server.Service=Measured
        with exclusive(root):
            server._serve(rt,root,"Qwen3-8B",[],admin,user,
                lambda path,stop:threading.Thread(target=client,args=(path,stop)).start(),source)
    finally:rt._llm.llm_engine.engine_core.shutdown()
    assert not (out/"error").exists()

if __name__=="__main__":run(Path(sys.argv[1]),int(sys.argv[2]))
