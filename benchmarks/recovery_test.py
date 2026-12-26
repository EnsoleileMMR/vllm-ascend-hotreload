"""Disposable TP1 fixture, never deploy. Terminate only the dedicated child process."""
import json
import os
import secrets
import subprocess
import sys
import threading
import traceback
from pathlib import Path


def scenario(out, phase):
    import httpx
    from vllm_ascend_hotreload.catalog import publish
    from vllm_ascend_hotreload.product import open_runtime
    from vllm_ascend_hotreload.api.server import serve
    from vllm_ascend_hotreload.api.journal import Journal

    root = out / "private"
    tokens = secrets.token_hex(32), secrets.token_hex(32)
    model = "Qwen3-8B"
    allowed = [("runner.sample",publish("L0","candidates/sampler.py")),
               ("layer0.activation",publish("L1","candidates/fused.py"))]
    log = out / "recovery.jsonl"

    def emit(**data):
        with log.open("a") as f:
            print(json.dumps(data),file=f,flush=True)
            os.fsync(f.fileno())

    if phase == "before":
        normal = Journal.finish
        def interrupt(self, d, result, state):
            if d.request_id == "interrupted":
                assert result.code == "COMMITTED" and state["active_limit"] == 2
                emit(phase=phase, before_durable_write=state, epoch=result.epoch)
                os._exit(71)
            return normal(self,d,result,state)
        Journal.finish = interrupt

    def client(path,stop):
        try:
            with httpx.Client(transport=httpx.HTTPTransport(uds=str(path)),base_url="http://localhost",
                              timeout=180,trust_env=False) as c:
                def req(route, body=None, expected=200):
                    chat = route=="chat"
                    r=c.request("GET" if body is None else "POST",
                        "/v1/chat/completions" if chat else "/v1/rsi/"+route,
                        headers={"Authorization":"Bearer "+tokens[int(chat)]},json=body)
                    assert r.status_code==expected,(r.status_code,r.text)
                    return r.json()
                def answer():
                    return req("chat",dict(model=model,messages=[dict(role="user",content="2 plus 3?")],max_tokens=12))["choices"]
                state=req("status")
                emit(phase=phase, initial=state)
                common=dict(model=model,instance=state["instance"])
                if phase=="before":
                    base=answer()
                    (out/"initial.json").write_text(json.dumps([common,base]))
                    changes=[dict(site=s,sha256=k) for s,k in allowed]+[
                        dict(site="kv.resize",blocks=128),
                        dict(site="scheduler.budget",tokens=128,reserved_blocks=24)]
                    for i,params in enumerate(changes):
                        r=req("apply",dict(common,expected_epoch=i,request_id="a"+str(i),**params))
                        assert r["epoch"]==i+1
                        emit(phase=phase,commit=r)
                    assert answer()==base
                    req("apply",dict(common,expected_epoch=4,request_id="interrupted",
                                    site="scheduler.admission",active_limit=2))
                    raise AssertionError("test process did not exit")
                old,base=json.loads((out/"initial.json").read_text())
                assert old!=common and state["epoch"]==4
                assert state["restored_depth"]==4 and state["interrupted"]==1
                assert state["bindings"]==dict(L0=allowed[0][1],L1=allowed[1][1])
                assert (state["tokens"],state["active_limit"],state["reserved_blocks"],state["blocks"])==(128,8,24,128)
                assert answer()==base
                for rid,code in (("interrupted","INTERRUPTED"),("a3","COMMITTED")):
                    r=req("jobs/"+rid+"?instance="+old["instance"])
                    assert r["code"]==code
                    emit(phase=phase,old_receipt=r)
                stale=req("apply",dict(old,expected_epoch=4,request_id="late",
                          site="scheduler.admission",active_limit=2),409)
                assert stale["error"]["code"]=="INSTANCE_MISMATCH"
                for i in range(4):
                    r=req("rollback",dict(common,expected_epoch=4+i,request_id="u"+str(i),
                                         target_request_id="a"+str(3-i)))
                    assert r["epoch"]==5+i
                    emit(phase=phase,rollback=r)
                last=req("status")
                assert not last["bindings"] and last["active_limit"]==8 and last["tokens"]==2048
                assert last["blocks"]==last["max_blocks"] and last["reserved_blocks"]==0 and answer()==base
                emit(complete=True,restored=last,answer_equal=True)
        except BaseException:
            (out/"error").write_text(traceback.format_exc())
        finally:
            stop()

    def ready(path,stop):
        threading.Thread(target=client,args=(path,stop)).start()
    rt=open_runtime(1)
    try:serve(rt,root,model,allowed,*tokens,ready)
    finally:rt._llm.llm_engine.engine_core.shutdown()
    assert not (out/"error").exists()


if __name__=="__main__":
    out=Path(sys.argv[1])
    assert sys.argv[2]=="1"
    if len(sys.argv)==4:
        scenario(out,sys.argv[3])
    else:
        for phase,code in [("before",71),("after",0)]:
            p=subprocess.run([sys.executable,"-u","-m","benchmarks.recovery_test",*sys.argv[1:],phase],timeout=600)
            assert p.returncode==code,(phase,p.returncode)
        assert json.loads((out/"recovery.jsonl").read_text().splitlines()[-1])["complete"]
        (out/"passed").write_text("ok")
