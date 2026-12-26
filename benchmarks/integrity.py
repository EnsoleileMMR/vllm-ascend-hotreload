"""Read every parameter via bounded host transfers. Separate from latency tests."""
import hashlib,json,sys
from pathlib import Path
def inspect_weights(self):
    import torch
    r=self.model_runner
    h=hashlib.sha256()
    tensors={}
    total=0
    torch.npu.synchronize()
    for name,p in r.get_model().named_parameters():
        a=p.detach().contiguous().view(torch.uint8).reshape(-1)
        d=hashlib.sha256()
        for chunk in a.split(32*1024*1024):
            d.update(memoryview(chunk.cpu().numpy()))
        tensors[name]=d.hexdigest()
        h.update((name+str(p.shape)+str(p.dtype)+d.hexdigest()).encode())
        total+=a.numel()
    return dict(bytes=total,count=len(tensors),hash=h.hexdigest(),tensors=tensors)
def main():
    from vllm_ascend_hotreload.product import open_runtime
    from vllm_ascend_hotreload.catalog import publish
    from vllm_ascend_hotreload.budget import Budget
    from vllm import SamplingParams
    rt=open_runtime()
    out=Path(sys.argv[1])/"integrity.jsonl"
    def write(**row):
        with out.open("a") as f:print(json.dumps(row),file=f)
    def digest(label):
        r=rt._llm.collective_rpc(inspect_weights)[0]
        write(event=label,weights=r,stats=rt.status())
        return r
    def run():
        lengths=[1,7,31,127,128,129,511,1000]
        params=SamplingParams(temperature=0,max_tokens=8,ignore_eos=True,logprobs=5)
        tokens=[];probs=[]
        for n in lengths:
            a=rt.generate([{"prompt_token_ids":[101]+[201]*(n-1)}],params,use_tqdm=False)[0].outputs[0]
            tokens.append(list(a.token_ids))
            probs.append([sorted((i,v.logprob) for i,v in row.items()) for row in a.logprobs])
        write(event="lengths",epoch=rt.version,spec=rt.spec,tokens=tokens,logprobs=probs)
        return tokens,probs
    try:
        start=digest("start")
        base=run()
        b=Budget(rt)
        for kind,file in [("L0","sampler"),("L2","mlp"),("L1","fused"),("L3",None)]:
            key=publish(kind,Path("candidates")/(file+".py")) if file else 1
            rt.update(expected=rt.version,spec=(kind,key))
            values=run()
            write(event="equal",kind=kind,tokens=values[0]==base[0],top=values[1]==base[1])
            rt.undo(expected=rt.version)
        rt.update(expected=rt.version,active_limit=3)
        b.change(expected=0,reserved=64)
        b.change(expected=1,undo=True)
        rt.undo(expected=rt.version)
        restored=run()
        end=digest("end")
        write(event="complete",weights=start==end,restored=restored==base)
        assert start==end and restored==base
    finally:rt._llm.llm_engine.engine_core.shutdown()
if __name__=="__main__":main()
