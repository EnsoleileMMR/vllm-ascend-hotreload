"""CPU-only control-plane failure tests. These never claim NPU coverage."""
import unittest
from types import SimpleNamespace as N
from vllm_ascend_hotreload.runtime import Runtime,Rejected,Quarantined,validate,BASE
class Fake:
    def __init__(self):
        self.bad=set()
        self.spec=BASE
        self.pending=None
        self.gen=0
        self.s=N(max_num_active_reqs=8)
        cfg=N(parallel_config=N(tensor_parallel_size=1,pipeline_parallel_size=1,data_parallel_size=1),
            scheduler_config=N(async_scheduling=False),lora_config=None,speculative_config=None)
        self.llm_engine=N(engine_core=N(engine_core=N(scheduler=self.s,vllm_config=cfg)),
                          has_unfinished_requests=lambda:False)
    def collective_rpc(self,cmd,args,timeout):
        action,d=args
        if action in self.bad:
            if action=="commit":raise TimeoutError()
            return [dict(ok=False,rank=0)]
        if action=="prepare":
            self.pending=self.spec
            return [dict(ok=True,rank=0,key="base" if d["spec"]==BASE else "key")]
        if action=="install":self.spec=d["spec"]
        if action=="abort":self.spec=self.pending or self.spec
        if action=="commit":self.gen+=1
        if action in ("commit","abort"):self.pending=None
        return [dict(ok=True,rank=0,key=("base" if self.spec==BASE else "key"),pid=1,weights=[1],kv=[1],group=1,graphs=[],
            ready=True,dirty=bool(self.pending),active=self.spec,epoch=self.gen,calls=1)]
class Protocol(unittest.TestCase):
    def setUp(self):
        self.llm=Fake()
        self.rt=Runtime(self.llm)
        self.rt._canary=lambda:"same"
    def test_stale_and_input(self):
        for v in [False,-1,0,9,"1",[],{}]:
            with self.assertRaises(ValueError):validate(BASE,v,8)
        with self.assertRaises(Rejected):self.rt.update(expected=4)
        with self.assertRaises(Rejected):self.rt.update(expected=0,spec=("L2",0))
        with self.assertRaises(ValueError):self.rt.update(expected=0,spec=("L0","../path"))
    def test_rollback_config(self):
        self.rt._canary=lambda:self.llm.s.max_num_active_reqs
        with self.assertRaises(Rejected):self.rt.update(expected=0,active_limit=4)
        self.assertEqual(self.llm.s.max_num_active_reqs,8)
        self.assertEqual(self.rt.version,0)
    def test_commit_ambiguous(self):
        self.llm.bad.add("commit")
        with self.assertRaises(Quarantined):self.rt.update(expected=0,spec=("L1",1))
        with self.assertRaises(Quarantined):self.rt.generate("query")
    def test_failing_recovery(self):
        self.llm.bad.update(("rebuild","abort"))
        with self.assertRaises(Quarantined):self.rt.update(expected=0,spec=("L0",1))
        with self.assertRaises(Quarantined):self.rt.update(expected=0)
    def test_history_and_busy(self):
        self.rt.update(expected=0,spec=("L0",1),active_limit=3)
        self.rt.update(expected=1,spec=("L3",1))
        self.rt.undo(expected=2)
        self.assertEqual((self.rt.spec,self.rt.limit),(("L0",1),3))
        self.rt.undo(expected=3)
        self.assertEqual((self.rt.spec,self.rt.limit),(BASE,8))
        with self.rt.lock:
            with self.assertRaises(TimeoutError):self.rt.update(expected=4,wait=0)
if __name__=="__main__":unittest.main(verbosity=2)
