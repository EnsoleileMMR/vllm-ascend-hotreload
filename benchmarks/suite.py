"""End-to-end external oracle. Raw records are written before assertions."""
import time,json,hashlib,threading,os
from pathlib import Path
from vllm_ascend_hotreload.runtime import Runtime,Rejected,BASE
def tap(self,op):
    # This benchmark hook reads full logits on the host. Not used for latency.
    r=self.model_runner
    m=r.model
    if op=="on":
        if hasattr(r,"_bench_saved"):raise RuntimeError("duplicate tap")
        r._bench_saved=m.compute_logits
        r._bench_rows=[]
        def collect(*a,**kw):
            x=r._bench_saved(*a,**kw)
            if x is not None:
                t=x.detach().float().cpu()
                r._bench_rows.append([list(t.shape),hashlib.sha256(t.numpy().tobytes()).hexdigest(),
                    bool(t.isfinite().all()),float(t.abs().max())])
            return x
        m.compute_logits=collect
    elif op=="off":
        if hasattr(r,"_bench_saved"):
            del m.compute_logits,r._bench_saved,r._bench_rows
    else:
        a=r._bench_rows
        r._bench_rows=[]
        return a
def verify_guard(self,unused):
    from vllm_ascend_hotreload.artifacts import guarded,package
    import torch
    results=[]
    for k in ("L1","L3"):
        for g in (1,0,2):
            for n in (1,2,3,4,7,8,17,127,128,129,1024,2048):
                results.append((k,g,n,guarded(k,g,n)))
        run=package(k,1)[1]
        a=torch.ones(2,4096,device='npu')
        for x,y in [(a,a),(a,a[:1]),(a,a.bfloat16()),(a[:,:-1],a),(a.cpu(),a),(a.t(),a),(a[:0],a[:0])]:
            try:run(x,y)
            except ValueError:pass
            else:raise AssertionError("invalid ABI accepted")
    return len(results)
def test(llm,out):
    from vllm import SamplingParams
    file=out/"bench.jsonl"
    def emit(event,**kw):
        with file.open("a") as f:print(json.dumps(dict(event=event,**kw)),file=f)
    rt=Runtime(llm,lab=True)
    core=rt.core
    emit("initial",stats=rt.initial,cap=rt.capacity)
    def call(fn,op):return llm.collective_rpc(fn,args=(op,))
    call(tap,"on")
    def batch(n=1):
        return [{"prompt_token_ids":[101,201,301,401,501,601,701,801,901,1001,1101+j]} for j in range(n)]
    params=SamplingParams(temperature=0,ignore_eos=True,logprobs=5,max_tokens=6)
    def sample(name,n=1):
        call(tap,"clear")
        rt.rpc("clear")
        t=time.perf_counter()
        a=rt.generate(batch(n),params,use_tqdm=False)
        wall=time.perf_counter()-t
        scores=call(tap,"read")
        tokens=[list(x.outputs[0].token_ids) for x in a]
        top=[[[[k,v.logprob] for k,v in sorted(row.items())] for row in x.outputs[0].logprobs] for x in a]
        emit("sample",name=name,n=n,tokens=tokens,top=top,logits=scores,stats=rt.status(),wall=wall)
        assert len(tokens)==n and all(len(x)==6 for x in tokens)
        assert any(scores) and all(x[2] for group in scores for x in group)
        return tokens,top,scores
    def tx(spec=None,fail=None,reject=False,limit=None,undo=False):
        previous=rt.version
        try:
            rt._tx(rt.version,spec,limit,20,undo=undo,inject=fail)
        except Rejected as e:
            emit("rejection",why=str(e),version=rt.version)
            if not reject:raise
            assert previous==rt.version
        else:assert not reject
        finally:emit("transaction",record=rt.trace[-1],stats=rt.status())
    try:
        base=sample("base")
        assert sample("repeat")==base
        for k in ("L0","L1","L2","L3"):
            tx((k,1))
            assert sample(k)==base
            tx(undo=True)
            assert sample(k+"_undo")==base
            tx((k,0),reject=True)
            assert sample(k+"_after_reject")==base
        if rt.tp==1 and rt.initial[0]["graphs"]:
            tx(("L2",1),{"fault":"capture"},reject=True)
            assert sample("capture_restore")==base
        for fault in ("reject","reject_install"):
            tx(("L2",1),{fault:rt.tp-1},reject=True)
            assert sample(fault+"_restore")==base
        count=[]
        old=rt.s.schedule
        def schedule(*args,**kw):
            y=old(*args,**kw)
            count.append(len(rt.s.running))
            return y
        rt.s.schedule=schedule
        try:
            for label in ("initial","reduced","undo"):
                if label=="reduced":tx(limit=2)
                if label=="undo":tx(undo=True)
                count.clear()
                sample("admission_"+label,6)
                emit("admission",label=label,counts=list(count))
                assert max(count)==(2 if label=="reduced" else 6)
            for bad in (0,9,-1,2.5,True):
                try:rt.update(expected=rt.version,active_limit=bad)
                except ValueError:pass
                else:raise AssertionError("bad limit")
            try:rt.update(expected=rt.version,active_limit=2,bad_key=1)
            except TypeError:pass
            else:raise AssertionError("unrecognized field")
            assert rt.s.max_num_active_reqs==8
            emit("invalid_rejected",total=6)
        finally:del rt.s.schedule
        emit("guards",checks=call(verify_guard,None))
        emit("complete",version=rt.version)
    finally:
        if not rt.quarantined:call(tap,"off")
