"""Real Unix socket + live NPU instance, executed on the owner thread."""
from pathlib import Path
import json,threading,sys,hashlib
from vllm_ascend_hotreload.control import server,send,Control,SITES
from vllm_ascend_hotreload.catalog import publish
from vllm_ascend_hotreload.product import open_runtime

def test(rt,out):
    from vllm import SamplingParams
    def generate():
        return [list(r.outputs[0].token_ids) for r in rt.generate(["hello world","What is 3 + 4?"],SamplingParams(temperature=0,max_tokens=8,ignore_eos=True),use_tqdm=False)]
    gold=generate()
    files=["sampler","fused","mlp"]
    keys=[publish("L"+str(i),"candidates/"+s+".py") for i,s in enumerate(files)]
    keys.append(hashlib.sha256(Path("native/rsi_gain1.so").read_bytes()).hexdigest())
    approved=list(zip(SITES,keys))
    ctrl=Control(rt,approved)
    path=out/"private"/"rsi.sock"
    with server(ctrl,path) as srv:
        def ask(d,expected):
            result=[]
            t=threading.Thread(target=lambda:result.append(send(path,d)))
            t.start()
            srv.handle_request()
            t.join(125)
            reply=result[0]
            with (out/"wire.jsonl").open("a") as f:print(json.dumps(dict(request=d,response=reply)),file=f)
            assert reply["code"]==expected,reply
            return reply
        status=ask(dict(api="rsi/1",op="status"),"STATUS")
        for i,(site,k) in enumerate(approved):
            d=dict(api="rsi/1",instance=status["instance"],id="apply"+str(i),expected_epoch=2*i,wait_ms=0,op="apply",site=site,sha256=k)
            ask(dict(d,skip_graph=True),"INVALID_MESSAGE")
            ask(dict(d,sha256="f"*64),"NOT_APPROVED")
            a=ask(d,"COMMITTED")
            assert a["epoch"]==2*i+1 and generate()==gold
            assert ask(d,"COMMITTED")["replayed"]
            ask(dict(d,wait_ms=9),"ID_CONFLICT")
            ask(dict(d,id="stale"+str(i)),"STALE")
            d.pop("site");d.pop("sha256")
            ask(dict(d,id="undo"+str(i),op="undo",expected_epoch=2*i+1),"COMMITTED")
            assert generate()==gold
        (out/"done.json").write_text(json.dumps(dict(gold=gold,trace=rt.trace,stats=rt.status())))
if __name__=="__main__":
    rt=open_runtime()
    try:test(rt,Path(sys.argv[1]))
    finally:rt._llm.llm_engine.engine_core.shutdown()
