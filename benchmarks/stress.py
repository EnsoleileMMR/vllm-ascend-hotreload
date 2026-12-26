"""Use an exclusive embedded runtime. Reattach only to the completed lab fixture."""
from vllm_ascend_hotreload.runtime import Runtime,BASE,Rejected
import json,time,threading
def test(llm,out):
    # One lab process may run more than one suite. Reuse the exact old slot state.
    rt=object.__new__(Runtime)
    rt._llm=llm
    rt.timeout=120
    rt.tp=llm.llm_engine.engine_core.engine_core.vllm_config.parallel_config.tensor_parallel_size
    rt.lab=True
    rt.lock=threading.Lock()
    rt.trace=[];rt.history=[]
    rt.quarantined=False
    rt.state="READY"
    rt.initial=rt.rpc("status")
    rt.version=rt.initial[0]["epoch"]
    rt.spec=BASE
    rt.active_key="base"
    rt.core=llm.llm_engine.engine_core.engine_core
    rt.s=rt.core.scheduler
    rt.capacity=rt.limit=rt.s.max_num_active_reqs
    assert all(not r["dirty"] and tuple(r["active"])==BASE for r in rt.initial)
    def emit(**row):
        with (out/"stress.jsonl").open("a") as f:print(json.dumps(row),file=f)
    from vllm import SamplingParams
    p=SamplingParams(max_tokens=128,ignore_eos=True,temperature=0)
    def generate():return list(rt.generate(["For a typical serving workload"],p,use_tqdm=False)[0].outputs[0].token_ids)
    expected=generate()
    started=threading.Event()
    caught=[]
    old=rt.s.schedule
    def observe(*a,**kw):
        x=old(*a,**kw)
        if len(rt.s.running):started.set()
        return x
    def writer():
        assert started.wait(30)
        try:rt.update(expected=rt.version,spec=("L2",1),wait=0)
        except TimeoutError:caught.append(True)
    rt.s.schedule=observe
    th=threading.Thread(target=writer)
    th.start()
    actual=generate()
    th.join()
    del rt.s.schedule
    assert expected==actual and caught==[True]
    emit(inflight="blocked",tokens=actual)
    n=50 if rt.tp==1 else 5
    for i in range(n):
        k=("L1","L2","L3","L0","L2")[i%5]
        v=rt.version
        rt.update(expected=v,spec=(k,1))
        try:rt.undo(expected=v)
        except Rejected:pass
        else:raise AssertionError("stale epoch")
        rt.undo(expected=v+1)
        emit(cycle=i,kind=k,times=rt.trace[-2:],stats=rt.status())
    emit(complete=True)
