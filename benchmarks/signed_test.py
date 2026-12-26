"""End-to-end production entry point, disposable local signing key and private HTTP."""
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import httpx
from vllm_ascend_hotreload.api.release import atomic, publish, artifact_path


def main(out,tp):
    root=(out/"private").resolve()
    root.mkdir(mode=0o700)
    admin,user=secrets.token_hex(32),secrets.token_hex(32)
    for name,token in [("admin",admin),("user",user)]:
        atomic(root/(name+".key"),token.encode())
    signer=Ed25519PrivateKey.generate()
    public=(out/"pinned.pub").resolve()
    atomic(public,signer.public_key().public_bytes_raw())
    site="output.native_gain"
    files=[(site,"native/rsi_gain1.so")]
    first=publish(root,1,tp,files,signer)[0][1]
    p=subprocess.Popen(["bash","serve_local.sh",str(root),os.environ["ASCEND_RT_VISIBLE_DEVICES"],str(public)])
    try:
        path=root/"admin.sock"
        deadline=time.monotonic()+480
        while not path.exists():
            if p.poll()!=None or time.monotonic()>deadline:raise RuntimeError("startup")
            time.sleep(.2)
        with httpx.Client(transport=httpx.HTTPTransport(uds=str(path)),base_url="http://localhost",
                          timeout=180,trust_env=False) as c,(out/"signed.jsonl").open("w",buffering=1) as log:
            def req(route,body=None,expect=200):
                chat=route=="chat"
                r=c.request("GET" if body is None else "POST",
                    "/v1/chat/completions" if chat else "/v1/rsi/"+route,
                    headers={"Authorization":"Bearer "+(user if chat else admin)},json=body)
                print(json.dumps([route,body,r.status_code,r.json()]),file=log)
                assert r.status_code==expect,(r.status_code,r.text)
                return r.json()
            def chat():
                return req("chat",dict(model="Qwen3-8B",messages=[dict(role="user",content="What is 2+3?")],
                                       max_tokens=12))["choices"]
            s=req("status")
            assert s["approval_revision"]==1
            instance=s["instance"]
            base=chat()
            def body(rid,epoch,**params):
                return dict(request_id=rid,expected_epoch=epoch,instance=instance,model=s["model"],**params)
            def refresh(rev,status=200):
                return req("approvals/refresh",dict(instance=instance,revision=rev),status)
            def verify(epoch,key):
                assert chat()==base
                state=req("status")
                assert state["instance"]==instance and state["epoch"]==epoch and len(state["workers"])==tp
                assert state["bindings"]==({"L3":key} if key else {})
                assert all(w["ready"] and (not key or w["hits"].get("L3")) for w in state["workers"])
            req("apply",body("first",0,site=site,sha256=first))
            verify(1,first)
            old=(root/"release.json").read_bytes()
            files.append((site,"native/rsi_gain1_alt.so"))
            second=publish(root,2,tp,files,Ed25519PrivateKey.generate())[1][1]
            assert first!=second
            req("apply",body("early",1,site=site,sha256=second),403)
            refresh(2,403)
            publish(root,2,tp,files,signer)
            f=artifact_path(root,site,second)
            original=f.read_bytes()
            atomic(f,original+b"x")
            refresh(2,403)
            atomic(f,original)
            refresh(2)
            fresh=(root/"release.json").read_bytes()
            atomic(root/"release.json",old)
            refresh(1,403)
            atomic(root/"release.json",fresh)
            atomic(f,original+b"x")
            bad=req("apply",body("corrupted",1,site=site,sha256=second),409)
            assert bad["code"]=="REJECTED"
            verify(1,first)
            atomic(f,original)
            req("apply",body("second",1,site=site,sha256=second))
            verify(2,second)
            publish(root,3,tp,files[1:],signer)
            assert refresh(3,409)["error"]["code"]=="REQUIRED_FOR_ROLLBACK"
            atomic(root/"release.json",fresh)
            req("rollback",body("undo_second",2,target_request_id="second"))
            verify(3,first)
            req("rollback",body("undo_first",3,target_request_id="first"))
            verify(4,None)
            assert req("status")["approval_revision"]==2
            # Change only a local Triton helper, preserving the calling source bytes.
            import shutil
            linked=out/"linked"
            shutil.copytree("candidates/linked",linked)
            helper=linked/"helper.py"
            original=helper.read_text()
            before=(linked/"entry.py").read_bytes()
            references=[]
            for i,expression in enumerate(["a*tl.sigmoid(a)","tl.sigmoid(a)*a","a*0.0"]):
                helper.write_text(original.replace("a*tl.sigmoid(a)",expression))
                key=publish(root,3+i,tp,[("layer0.activation",linked)],signer)[0][1]
                references.append(["layer0.activation",key])
                # Include older immutable packages that are still needed for undo.
                publish(root,3+i,tp,[(s,artifact_path(root,s,k)) for s,k in references],signer)
                refresh(3+i)
                response=req("apply",body("helper"+str(i),4+i,site="layer0.activation",sha256=key),
                             409 if i==2 else 200)
                assert (linked/"entry.py").read_bytes()==before
                state=req("status")
                assert state["bindings"]==dict(L1=references[min(i,1)][1])
                assert all(w["capture_hits"]["L1"]>0 and w["hits"]["L1"]>0 for w in state["workers"])
                assert chat()==base
                if i==2:assert response["code"]=="REJECTED"
            assert len(set(k for _,k in references))==3
            req("rollback",body("helper_undo_1",6,target_request_id="helper1"))
            req("rollback",body("helper_undo_0",7,target_request_id="helper0"))
            verify(8,None)
            assert "kv.storage" not in req("sites")["data"]
            assert req("apply",body("disabled",8,site="kv.storage",storage="e4m3"),403)["error"]["code"]=="EXPERIMENT_DISABLED"
            if os.environ.get("RSI_COMPOSE","1")=="1":
                refs=publish(root,6,tp,[("runner.sample","candidates/sampler.py"),
                    ("layer0.activation","candidates/linked"),("layer0.mlp","candidates/mlp.py"),files[1]],
                    signer)
                refresh(6)
                for i,(binding,key) in enumerate(refs):
                    req("apply",body("stack"+str(i),8+i,site=binding,sha256=key))
                    assert chat()==base
                req("apply",body("stack4",12,site="scheduler.budget",tokens=128,reserved_blocks=0))
                assert chat()==base
                state=req("status")
                assert state["epoch"]==13 and state["storage"]=="bf16" and state["tokens"]==128
                assert state["bindings"]=={"L"+str(i):k for i,(_,k) in enumerate(refs)}
                for w in state["workers"]:
                    assert all(w["hits"].get(x,0)>0 for x in state["bindings"])
                    assert all(w["capture_hits"].get(x,0)>0 for x in ("L1","L2","L3"))
                req("apply",body("limit",13,site="scheduler.admission",active_limit=2))
                lower=req("status")
                assert lower["active_limit"]==2 and lower["bindings"]==state["bindings"]
                assert [w["rebuilds"] for w in lower["workers"]]==[w["rebuilds"] for w in state["workers"]]
                assert chat()==base
                req("rollback",body("restore_limit",14,target_request_id="limit"))
                req("apply",body("only_triton",15,site="bindings.remove",binding="layer0.activation"))
                state=req("status")
                assert state["storage"]=="bf16" and state["tokens"]==128 and set(state["bindings"])=={"L0","L2","L3"}
                req("rollback",body("restore_triton",16,target_request_id="only_triton"))
                for i in range(5):
                    req("rollback",body("undo_stack"+str(i),17+i,target_request_id="stack"+str(4-i)))
                    assert chat()==base
                verify(22,None)
                if os.getenv("RSI_EXTENDED")=="1":
                    extra=publish(root,7,tp,[("scheduler.schedule","candidates/host.py"),
                         ("layer35.activation","candidates/linked"),("layer17.mlp","candidates/mlp.py"),
                         ("layer17.native_gain","native/rsi_gain1_alt.so")],signer)
                    refresh(7)
                    req("apply",body("host",22,site=extra[0][0],sha256=extra[0][1]))
                    changes=[dict(site=k,sha256=v) for k,v in extra[1:]]
                    batch=body("multi",23,site="bindings.apply",changes=changes)
                    assert req("plan",batch)["graph_rebuild_possible"]
                    req("apply",batch)
                    assert req("apply",batch)["replayed"]
                    assert chat()==base
                    current=req("status")
                    assert current["host_hits"]["scheduler.schedule"] and len(current["bindings"])==3
                    publish(root,8,tp,[("scheduler.schedule","candidates/host.py")],signer)
                    assert refresh(8,409)["error"]["code"]=="REQUIRED_FOR_ROLLBACK"
                    assert req("apply",body("precision",24,site="scheduler.prefill",threshold=64),409)["code"]=="REJECTED"
                    req("rollback",body("undo_multi",24,target_request_id="multi"))
                    req("rollback",body("undo_host",25,target_request_id="host"))
                    verify(26,None)
                    assert req("status")["host"]=={}
                assert req("status")["storage"]=="bf16"
    finally:
        if p.poll() is None:p.terminate()
        p.wait(timeout=55)
    assert p.returncode==0
    (out/"passed").write_text("ok")


if __name__=="__main__":main(Path(sys.argv[1]),int(sys.argv[2]))
