import json,sys
from pathlib import Path
from vllm_ascend_hotreload.budget import Budget
from vllm_ascend_hotreload.product import open_runtime
from vllm_ascend_hotreload.physical import change
from vllm_ascend_hotreload.runtime import Rejected
from vllm_ascend_hotreload.revision import encode
from vllm_ascend_hotreload.catalog import publish
import hashlib
if __name__=="__main__":
    out=Path(sys.argv[1])/"physical.jsonl"
    def emit(**d):
        with out.open("a") as f:print(json.dumps(d),file=f)
    rt=open_runtime(int(sys.argv[2]))
    try:
        from benchmarks.integrity import inspect_weights
        from vllm import SamplingParams
        def verify():
            a=rt._llm.collective_rpc(inspect_weights)
            scores=[]
            for n in (1,7,31,127,128,129,511,1000):
                o=rt.generate([{"prompt_token_ids":[101]+[201]*(n-1)}],
                    SamplingParams(temperature=0,max_tokens=8,ignore_eos=True,logprobs=5),use_tqdm=False)[0].outputs[0]
                scores.append((list(o.token_ids),[sorted((k,v.logprob) for k,v in row.items()) for row in o.logprobs]))
            result=([dict(count=q["count"],size=q["bytes"],sha=q["hash"]) for q in a],hashlib.sha256(json.dumps(scores).encode()).hexdigest())
            emit(weights=result[0],scores=result[1])
            return result
        baseline=verify()
        b=Budget(rt)
        emit(initial=rt.rpc("kv_info"),free=b.free)
        change0=change(rt,b,128)
        emit(shrink=change0)
        try:change(rt,b,160,fail=True)
        except Rejected as e:
            assert str(e)=="test rollback",str(e)
            emit(recovered=rt.rpc("kv_info"))
        else:raise AssertionError()
        items={}
        for k,name in [("L0","sampler"),("L1","fused"),("L2","mlp"),("L3",None)]:
            items[k]=publish(k,"candidates/"+name+".py") if name else hashlib.sha256(Path("native/rsi_gain1.so").read_bytes()).hexdigest()
            rt.update(expected=rt.version,spec=encode(items))
            emit(site=k,workers=rt.status())
        assert verify()==baseline
        emit(grow=change(rt,b,b.ceiling))
        assert verify()==baseline
        for i in range(4):
            rt.undo(expected=rt.version)
            emit(undo=i,workers=rt.status())
        assert verify()==baseline
        emit(complete=True)
    finally:rt._llm.llm_engine.engine_core.shutdown()
