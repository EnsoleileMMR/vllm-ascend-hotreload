"""Publish new, immutable implementations after generation has begun."""
from pathlib import Path
from vllm_ascend_hotreload.product import create
from vllm_ascend_hotreload.runtime import Runtime,Rejected
from vllm_ascend_hotreload.catalog import publish,ROOT
import sys,time,json
def test(llm,out):
    from vllm import SamplingParams
    rt=Runtime(llm)
    def save(event,**kw):
        with (out/"dynamic.jsonl").open("a") as f:print(json.dumps(dict(event=event,**kw)),file=f)
    def probe():
        return [list(q.outputs[0].token_ids) for q in rt.generate(
            ["Describe the moon.","请简述昇腾芯片的用途。","2 + 2 =","A numbered list of primes:"],
            SamplingParams(temperature=0,max_tokens=12,ignore_eos=True),use_tqdm=False)]
    before=probe()
    save("reference",tokens=before,stats=rt.status())
    def cycle(kind,name,must=True):
        key=publish(kind,Path("candidates")/(name+".py"))
        v=rt.version
        try:rt.update(expected=v,spec=(kind,key))
        except Rejected as e:
            save("reject",name=name,reason=str(e),stats=rt.status())
            assert not must and rt.version==v
        else:
            after=probe()
            save("candidate",name=name,stats=rt.status(),tokens=after)
            assert before==after and must is not False
            rt.undo(expected=rt.version)
        assert before==probe()
        save("restored",name=name,stats=rt.status())
    cycle("L0","sampler")
    cycle("L2","mlp")
    cycle("L1","triton")
    cycle("L1","fused",None)
    cycle("L1","bad_helper",False)
    cycle("L2","bad_forward",False)
    cycle("L1","triton")
    try:rt.update(expected=rt.version,spec=("L0","a"*64))
    except Rejected:pass
    else:raise AssertionError("unpublished digest accepted")
    assert before==probe()
    save("complete",trace=rt.trace)
if __name__=="__main__":
    llm=create(int(sys.argv[2]))
    try:test(llm,Path(sys.argv[1]))
    finally:llm.llm_engine.engine_core.shutdown()
