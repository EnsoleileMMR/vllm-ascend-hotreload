"""Isolated profile calibration. No live approval is issued by this script."""
from pathlib import Path
import json
import sys
import hashlib
from vllm_ascend_hotreload.budget import Budget
from vllm_ascend_hotreload.product import open_runtime
from vllm_ascend_hotreload.storage import change
from vllm_ascend_hotreload.runtime import Rejected

def corpus(rt):
    from vllm import SamplingParams
    rows=[]
    for n in (1,7,31,127,128,129,511,1000):
        o=rt.generate([{"prompt_token_ids":[101]+[201]*(n-1)}],
                      SamplingParams(temperature=0,max_tokens=8,ignore_eos=True,logprobs=5),
                      use_tqdm=False)[0].outputs[0]
        rows.append([list(o.token_ids),[sorted((k,v.logprob) for k,v in row.items()) for row in o.logprobs]])
    return rows

def main(out,tp):
    rt=open_runtime(tp)
    try:
        b=Budget(rt)
        def emit(**d):
            with (out/"dtype.jsonl").open("a") as f:
                print(json.dumps(dict(**d,info=rt.rpc("kv_info"))),file=f)
        base=corpus(rt)
        emit(initial=True)
        for mode in ("fp32","e4m3"):
            try:
                old,new=change(rt,b,mode,calibration=True)
                actual=corpus(rt)
                equal=sum(a[0]==v[0] for a,v in zip(base,actual))
                emit(mode=mode,source=old,target=new,token_sequences_equal=equal,exact=base==actual)
                (out/(mode+".json")).write_text(json.dumps(actual))
                if mode=="fp32":assert actual==base
                change(rt,b,"bf16",golden=old)
                assert corpus(rt)==base
                emit(restored=mode)
            except Rejected as e:
                emit(rejected=mode,reason=str(e)[:750])
                if rt.rpc("kv_info")[0]["storage"]!="bf16":raise
        emit(complete=True)
    finally:rt._llm.llm_engine.engine_core.shutdown()

if __name__=="__main__":main(Path(sys.argv[1]),int(sys.argv[2]))
