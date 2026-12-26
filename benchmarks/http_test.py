"""Real HTTP client against a disposable engine. Never use test approvals in deployment."""
import concurrent.futures,hashlib,json,secrets,sys,threading,traceback
from pathlib import Path
from vllm_ascend_hotreload.api.server import serve
from vllm_ascend_hotreload.catalog import publish
from vllm_ascend_hotreload.product import open_runtime
import httpx

def test(out,path,admin,user,allowed):
    with httpx.Client(transport=httpx.HTTPTransport(uds=str(path)),base_url="http://localhost",
                      timeout=180,trust_env=False) as c, (out/"http.jsonl").open("w",buffering=1) as log:
        def send(route,d=None,status=200,key=admin):
            url="/v1/"+("chat/completions" if route=="chat" else "rsi/"+route)
            r=c.request("GET" if d is None else "POST",url,json=d,headers={"Authorization":"Bearer "+key})
            print(json.dumps([route,d,r.status_code,r.json()],ensure_ascii=False),file=log)
            if status:assert r.status_code==status,r.text
            return r.json()
        send("status",key=user,status=401)
        send("sites")
        s=send("status")
        common=dict(model=s["model"],instance=s["instance"])
        def body(name,**kwargs):
            return dict(common,request_id=name,expected_epoch=send("status")["epoch"],**kwargs)
        q=dict(model=s["model"],messages=[dict(role="user",content="What is 2 + 3?")],max_tokens=8)
        send("chat",q,401)
        def chat():return send("chat",q,key=user)["choices"]
        first=chat()
        configs=[dict(site=site,sha256=k) for site,k in allowed]
        bad,fused=configs[-2:]
        budget=dict(site="scheduler.budget",tokens=128,reserved_blocks=64)
        limit=dict(site="scheduler.admission",active_limit=2)
        d=body("invalid",**configs[0])
        for extra,status in [(dict(skip_graph=True),422),(dict(sha256="a"*64),403),
                (dict(expected_epoch=99),409),(dict(instance="a"*32),409),(dict(model="wrong"),404)]:
            send("apply",dict(d,**extra),status)
        send("apply",body("large",**dict(budget,reserved_blocks=10**8)),422)
        def undo(name):
            send("rollback",body("undo_"+name,target_request_id=name))
            assert chat()==first
        for i,config in enumerate(configs[:4]+[limit,budget,fused,bad]):
            name="change"+str(i)
            d=body(name,**config)
            plan=send("plan",d)
            if i in (1,6):assert plan["effective_level"]=="L2"
            x=send("apply",d,None if i==6 else 409 if i==7 else 200)
            assert x["code"] in (("COMMITTED","REJECTED") if i==6 else ("REJECTED",) if i==7 else ("COMMITTED",))
            assert send("jobs/"+name)==x
            assert send("apply",d,409 if x["code"]=="REJECTED" else 200)["replayed"]
            send("apply",dict(d,expected_epoch=99),409)
            assert chat()==first
            state=send("status")
            assert len(state["workers"])==int(sys.argv[2])
            if x["code"]=="COMMITTED":
                if "sha256" in config:
                    assert config["sha256"] in state["bindings"].values() and all(w["calls"]>0 and w["ready"] for w in state["workers"])
                else:
                    assert all(state[k]==v for k,v in config.items() if k!="site")
            if x["code"]=="COMMITTED":
                if i==1:
                    send("apply",body("absent",site="bindings.remove",binding="layer0.mlp"),409)
                    send("apply",body("nested",**budget))
                    send("rollback",body("wrong",target_request_id=name),409)
                    undo("nested")
                undo(name)
        both=[body("race"+str(i),**limit) for i in range(2)]
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            results=list(pool.map(lambda d:send("apply",d,None),both))
        assert sorted(r.get("code") or r["error"]["code"] for r in results)==["COMMITTED","STALE"]
        undo(next(r["request_id"] for r in results if "request_id" in r))
        def install(name,params):
            d=body(name,**params)
            plan=send("plan",d)
            result=send("apply",d)
            assert result["epoch"]==plan["epoch"]+1
            assert chat()==first
            state=send("status")
            assert all(w["ready"] and set(w["hits"])>=set(state["bindings"]) for w in state["workers"])
            return state
        send("apply",body("unbounded",site="kv.resize",blocks=s["blocks"]+1),422)
        send("apply",body("dtype",site="kv.resize",blocks=128,dtype="fp8"),422)
        for i,params in enumerate([configs[0],fused,configs[2],configs[3]]):
            stacked=install("add"+str(i),params)
            assert len(stacked["bindings"])==i+1
        send("apply",body("corrupt",**bad),409)
        assert send("status")["bindings"]==stacked["bindings"]
        smaller=install("shrink",dict(site="kv.resize",blocks=128))
        assert smaller["blocks"]==128 and all(z["kv_bytes"]<a["kv_bytes"] for a,z in zip(s["kv"],smaller["kv"]))
        single=install("remove",dict(site="bindings.remove",binding="layer0.activation"))
        assert set(single["bindings"])=={"L0","L2","L3"}
        send("plan",body("boundary",**budget),422)
        install("token",dict(budget,reserved_blocks=63))
        send("apply",body("while_held",site="kv.resize",blocks=150),409)
        install("admit",limit)
        send("apply",body("low",**fused),409)
        for name in ("admit","token","remove","shrink","add3","add2","add1","add0"):
            undo(name)
            state=send("status")
            if name=="remove":assert state["bindings"]==stacked["bindings"]
            if name=="shrink":assert state["blocks"]==s["blocks"]
        end=send("status")
        assert all(end[k]==s[k] for k in ("active","active_limit","tokens","reserved_blocks","rollback_target","state"))
        (out/"passed").write_text(str(end["epoch"]))

if __name__=="__main__":
    out=Path(sys.argv[1])
    allowed=[(site,publish(level,"candidates/"+name+".py")) for site,level,name in [
        ("runner.sample","L0","sampler"),("layer0.activation","L1","triton"),("layer0.mlp","L2","mlp"),
        ("layer0.mlp","L2","bad_forward"),("layer0.activation","L1","fused")]]
    allowed.insert(3,("output.native_gain",hashlib.sha256(Path("native/rsi_gain1.so").read_bytes()).hexdigest()))
    admin,user=secrets.token_hex(32),secrets.token_hex(32)
    def ready(path,stop):
        def run():
            try:test(out,path,admin,user,allowed)
            except Exception:(out/"error").write_text(traceback.format_exc())
            finally:stop()
        threading.Thread(target=run).start()
    rt=open_runtime(int(sys.argv[2]))
    try:serve(rt,out/"private","Qwen3-8B",allowed,admin,user,ready)
    finally:rt._llm.llm_engine.engine_core.shutdown()
    assert (out/"passed").exists()
