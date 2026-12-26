"""Control-plane and failure-path regression tests. CPU only."""
import os,unittest,tempfile,threading
from types import SimpleNamespace as Obj
from unittest.mock import patch
from pathlib import Path
from pydantic import TypeAdapter,ValidationError
from vllm_ascend_hotreload.api.protocol import Apply
from vllm_ascend_hotreload.api.serving import Service,Problem
from vllm_ascend_hotreload.rsi_sites import HOST,KEYS,SITES,key_for
from vllm_ascend_hotreload.revision import encode,affects_graph,decode
from tools.inspect_change import inspect_change,bindings
from vllm_ascend_hotreload.host_sites import Host
from vllm_ascend_hotreload.runtime import Rejected
from vllm_ascend_hotreload.topology import Topology,check_layout
from vllm_ascend_hotreload.api.release import publish,Source
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

class Levels(unittest.TestCase):
    def setUp(self):
        self.a=TypeAdapter(Apply)
        self.base=dict(model="Qwen3-8B",request_id="test",expected_epoch=0,instance="0"*32)
        self.s=Service.__new__(Service)
        self.s.instance="0"*32
        self.s.epoch=0
        self.s.stack=[]
        self.s.model="Qwen3-8B"
        self.s.rt=Obj(quarantined=False,initial=[{"graphs":[1,2,4,8]}],limit=8,spec=("base",1))
        self.s.allowed={(s,"a"*64) for s in SITES}
    def batch(self,*names):
        return self.a.validate_python(dict(self.base,site="bindings.apply",changes=[dict(site=s,sha256="a"*64) for s in names]))
    def test_registry(self):
        self.assertEqual((len(HOST),len(KEYS),len(SITES)),(8,257,265))
        self.assertEqual({key_for(v):v for v in KEYS.values()},KEYS)
        for s in SITES:self.a.validate_python(dict(self.base,site=s,sha256="b"*64))
    def test_bad_batch(self):
        for names in [(),("scheduler.schedule",),("layer36.mlp",),("kv.resize",),("runner.sample",)*97]:
            with self.assertRaises(ValidationError):self.batch(*names)
        with self.assertRaises(Problem):self.s.plan(self.batch("layer1.mlp","layer1.mlp"))
        self.s.allowed=set()
        with self.assertRaises(Problem):self.s.plan(self.batch("layer1.mlp"))
    def test_graph_plan(self):
        for target,level,graph in [("runner.sample_tokens","L0",False),("layer1.activation","L2",True),("layer35.native_gain","L3",True)]:
            p=self.s.plan(self.batch(target))
            self.assertEqual((p["effective_level"],p["graph_rebuild_possible"]),(level,graph))
    def test_composition(self):
        s=self.s
        a=self.batch("layer1.mlp","layer2.mlp","layer1.native_gain","runner.sample_tokens")
        s.rt.spec=s.next_spec(a,a.site)
        self.assertEqual(len(decode(s.rt.spec)),4)
        remove=self.a.validate_python(dict(self.base,site="bindings.remove",binding="layer1.mlp"))
        self.assertEqual(set(decode(s.next_spec(remove,remove.binding))),{"L2:layer2.mlp","L3:layer1.native_gain","L0:runner.sample_tokens"})
        self.assertFalse(affects_graph(("base",1),encode({"L0:runner.sample_tokens":"c"*64})))
    def test_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            signer=Ed25519PrivateKey.generate()
            files=[(f"layer{i}.mlp","candidates/forward.py") for i in range(36)]
            publish(root,1,1,files,signer,prefill={"64":"a"*64})
            source=Source(root,signer.public_key().public_bytes_raw())
            self.assertEqual(len(source.read().approved),36)
            self.assertEqual(source.read().prefill["64"],"a"*64)
            with self.assertRaises(ValueError):publish(root,2,1,[],signer,prefill={"64":"bogus"})
    def test_hook(self):
        calls=[]
        class Scheduler:
            def schedule(self,*a,**k):
                calls.append(1)
                return object()
        h=Host(Obj(s=Scheduler(),_llm=Obj(llm_engine=None)))
        def broken(previous,*a,**k):
            previous(*a,**k)
            return previous(*a,**k)
        with patch("vllm_ascend_hotreload.catalog.resolve",return_value=("x",broken)):
            h.bind("scheduler.schedule","x")
            h.rt.s.schedule()
            self.assertTrue(h.errors)
            self.assertEqual(calls,[1])
            h.bind("scheduler.schedule",None)
            self.assertNotIn("schedule",vars(h.rt.s))
    def test_layout(self):
        for bad in [(0,1),(3,1),(True,1),(2,2),(1,),None]:
            with self.assertRaises(ValueError):check_layout(bad,2)
    def test_restore_topology(self):
        class Fake:
            def __init__(self,layout,devices):
                self.info=dict(digest=str(layout),probe=[[[layout[0]],[]]])
            def close(self):pass
        with patch("vllm_ascend_hotreload.topology.Child",Fake),patch.dict(os.environ,ASCEND_RT_VISIBLE_DEVICES="0,1"):
            t=Topology((1,1),{p:str(p) for p in ((1,1),(2,1))})
            with self.assertRaises(RuntimeError):t.change(0,(2,1))
            self.assertEqual((t.generation,t.layout,t.state),(0,(1,1),"READY"))
            t.approved[(2,1)]="wrong"
            with self.assertRaises(RuntimeError):t.change(0,(2,1))
            self.assertEqual(t.state,"READY")
    def test_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"old.py"
            q=Path(tmp)/"new.py"
            p.write_text("class Qwen3MLP:\n def forward(self,x):return x")
            q.write_text("class Qwen3MLP:\n def forward(self,x):return x+1")
            def diff():return inspect_change(p,q,"vllm/model_executor/models/qwen3.py",bindings())
            self.assertFalse(diff()["structural"])
            self.assertEqual(diff()["changes"][0]["level"],"L2")
            q.write_text("class Qwen3MLP:\n def forward(self,x,y):return x+y")
            self.assertTrue(diff()["structural"])
    def test_attach(self):
        import torch
        from vllm_ascend_hotreload.warm import attach
        mod=torch.nn.Linear(4,3)
        old={k:v.detach().clone() for k,v in mod.named_parameters()}
        with self.assertRaises(ValueError):attach(mod,dict(old,bias=torch.zeros(4)))
        attach(mod,old)
        for k,p in mod.named_parameters():self.assertEqual(p.data_ptr(),old[k].data_ptr())
