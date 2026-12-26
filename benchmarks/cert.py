"""Bench the production extension (no lab dispatcher)."""
from vllm_ascend_hotreload.runtime import Runtime,Rejected
from vllm_ascend_hotreload.budget import Budget
from benchmarks.suite import tap
import time,json
def test(llm,out):
    from vllm import SamplingParams
    rt=Runtime(llm)
    def event(e,**kw):
        with (out/"cert.jsonl").open("a") as f:print(json.dumps(dict(event=e,**kw)),file=f)
    event("ready",stats=rt.initial)
    def run(n,width=11):
        params=SamplingParams(temperature=0,max_tokens=8,ignore_eos=True,logprobs=3)
        p=[{"prompt_token_ids":[101+j]+[201]*(width-1)} for j in range(n)]
        return rt.generate(p,params,use_tqdm=False)
    b=Budget(rt)
    counts=[]
    old=rt.s.schedule
    def observe(*a,**kw):
        y=old(*a,**kw)
        counts.append(y.total_num_scheduled_tokens)
        return y
    rt.s.schedule=observe
    try:
        for action in ("before","limit","restore"):
            if action=="limit":b.change(expected=0,tokens=128,reserved=64)
            if action=="restore":b.change(expected=1,undo=True)
            counts.clear()
            tokens=[list(x.outputs[0].token_ids) for x in run(3,137)]
            b._verify()
            event("budget",label=action,limits=b.current,free=b.pool.get_num_free_blocks(),counts=counts,tokens=tokens)
            assert max(counts)<=128 if action=="limit" else max(counts)>128
        for t,r in [(128,-1),(0,0),(128,b.free),(128,False)]:
            try:b.change(expected=2,tokens=t,reserved=r)
            except ValueError:pass
            else:raise AssertionError("bad setting accepted")
        assert b.current==(b.max_tokens,0)
        b._verify()
        event("invalid_budget_rejected",cases=4)
    finally:del rt.s.schedule
    def rpc(op):return llm.collective_rpc(tap,args=(op,))
    def observed(name,n):
        rpc("reset")
        rt.rpc("clear")
        answers=run(n)
        logits=rpc("read")
        seq=[list(a.outputs[0].token_ids) for a in answers]
        rows=rt.status()
        event("matrix",name=name,n=n,stats=rows,tokens=seq,logits=logits)
        assert all(s[2] for rank in logits for s in rank) and any(logits)
        assert all(len(s)==8 for s in seq)
        return seq,logits
    rpc("on")
    try:
        dims=(1,2,4,8)
        base={n:observed("baseline",n) for n in dims}
        for k in ["L0","L1","L2","L3"]:
            rt.update(expected=rt.version,spec=(k,1))
            for n in dims:
                assert observed(k,n)==base[n],(k,n)
            rt.undo(expected=rt.version)
            assert observed(k+"_undo",1)==base[1]
        for k in ["L0","L1","L2","L3"]:
            try:rt.update(expected=rt.version,spec=(k,0))
            except Rejected:pass
            else:raise AssertionError("canary-only probe approved")
    finally:
        if not rt.quarantined:rpc("off")
    for kind in ["base","L0","L1","L2","L3","base"]:
        if rt.spec[0]!=kind:rt.update(expected=rt.version,spec=(kind,1))
        elapsed=[]
        for i in range(11):
            t=time.perf_counter()
            run(1)
            elapsed.append(time.perf_counter()-t)
        event("latency",name=kind,seconds=elapsed)
    event("complete",history=rt.trace,stats=rt.status())
