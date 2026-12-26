"""Signed multi-site integration. Run exclusively inside the test image."""
from pathlib import Path
import json,os,sys
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from vllm_ascend_hotreload.api.release import Source,publish
from vllm_ascend_hotreload.api.serving import Service
from vllm_ascend_hotreload.api.protocol import Code,Prefill,Rollback,Remove,Resize
from vllm_ascend_hotreload.rsi_sites import HOST,SITES
from vllm_ascend_hotreload.product import create
from vllm_ascend_hotreload.runtime import Runtime

def run(root,tp):
    from vllm import SamplingParams
    mode=os.environ.get("TEST_MODE","FULL_DECODE_ONLY")
    log=root/"coverage.jsonl"
    def note(**x):
        with log.open("a") as f:print(json.dumps(x),file=f)
    names=[*HOST,"runner.sample","runner.sample_tokens","model.forward","backbone.forward",
           "layer0.decoder","layer17.attention","layer35.input_norm","layer35.post_norm",
           "layer17.mlp","layer35.activation","layer17.native_gain","output.native_gain"]
    files={"L0":"candidates/host.py","L1":"candidates/linked","L2":"candidates/forward.py","L3":"native/rsi_gain1.so"}
    signer=Ed25519PrivateKey.generate()
    table=[(s,files[SITES[s]]) for s in names]+[("scheduler.schedule","candidates/wrong_host.py")]
    approved=publish(root,1,tp,table,signer)
    keys=dict(approved[:-1])
    source=Source(root,signer.public_key().public_bytes_raw())
    llm=create(tp,graph=mode)
    try:
        rt=Runtime(llm)
        svc=Service(rt,"Qwen3-8B",[],root/"db",source)
        initial=svc.durable_state()
        note(initial=initial,mode=mode,tp=tp)
        step=0
        def act(cls,expect="COMMITTED",**kw):
            nonlocal step
            step+=1
            d=cls(model=svc.model,instance=svc.instance,expected_epoch=svc.epoch,request_id="r"+str(step),**kw)
            plan=svc.plan(d)
            result=svc.mutate(d)
            state=svc.status()
            note(op=cls.__name__,plan=plan,result=result,workers=state["workers"],host=state["host_hits"],
                 reason=rt.trace[-1].get("reason","")[:500] if rt.trace else "")
            assert result["code"]==expect,(d,result)
            assert svc.mutate(d)["replayed"]
        def undo():act(Rollback,target_request_id=svc.stack[-1][0])
        def observe():
            sched=rt.s
            old=sched.schedule
            had="schedule" in vars(sched)
            counts=[]
            def wrapper(*a,**k):
                out=old(*a,**k)
                counts.append(sorted(out.num_scheduled_tokens.values()))
                return out
            sched.schedule=wrapper
            try:
                results=rt.generate([{"prompt_token_ids":[101,202,303]*43+[n]} for n in (501,502)],
                    SamplingParams(max_tokens=3,temperature=0,ignore_eos=True,logprobs=3),use_tqdm=False)
            finally:
                if had:sched.schedule=old
                else:del sched.schedule
            out=[list(r.outputs[0].token_ids) for r in results]
            note(threshold=svc.threshold,counts=counts,tokens=out,
                logprobs=[[l[t].logprob for l,t in zip(r.outputs[0].logprobs,r.outputs[0].token_ids)] for r in results])
            return counts[0],out
        start,tokens=observe()
        from vllm_ascend_hotreload.host_sites import long_probe
        act(Prefill,"REJECTED",site="scheduler.prefill",threshold=64)
        assert observe()==(start,tokens)
        # Isolated calibration only. A service never signs its own references.
        try:
            rt.s.scheduler_config.long_prefill_token_threshold=64
            _,profile=long_probe(rt)
        finally:rt.s.scheduler_config.long_prefill_token_threshold=0
        publish(root,2,tp,table,signer,prefill={"64":profile})
        svc.load_approvals(source.read())
        act(Prefill,site="scheduler.prefill",threshold=64,profile=profile)
        cut,after=observe()
        assert start==[130,130] and cut==[64,64] and tokens==after
        undo()
        assert observe()==(start,tokens)
        act(Code,"REJECTED",site="scheduler.schedule",sha256=approved[-1][1])
        for name in names:act(Code,site=name,sha256=keys[name])
        for name in ("scheduler.schedule","layer17.mlp"):
            act(Remove,site="bindings.remove",binding=name)
            undo()
        act(Resize,site="kv.resize",blocks=initial["blocks"]-8)
        undo()
        while svc.stack:undo()
        assert initial==svc.durable_state()
        note(passed=True,epoch=svc.epoch,final=svc.durable_state())
        svc.db.close()
    finally:llm.llm_engine.engine_core.shutdown()

if __name__=="__main__":run(Path(sys.argv[1]),int(sys.argv[2]))
