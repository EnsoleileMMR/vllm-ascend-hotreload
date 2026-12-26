import json,unittest
from tests.test_protocol import Fake
from vllm_ascend_hotreload.runtime import Runtime,Rejected,Quarantined
from vllm_ascend_hotreload.control import Control

class Reliability(unittest.TestCase):
    def setUp(self):
        self.w=Fake()
        self.r=Runtime(self.w)
        self.r._canary=lambda:"same"
        self.key="a"*64
        self.c=Control(self.r,[("runner.sample",self.key)])
        self.d=dict(api="rsi/1",instance=self.c.instance,op="apply",expected_epoch=0,
                    wait_ms=0,id="a",site="runner.sample",sha256=self.key)
    def post(self,**kw):return self.c.handle(json.dumps(dict(self.d,**kw)).encode())["code"]
    def test_divergence(self):
        self.w.gen=7
        with self.assertRaises(Quarantined):self.r.update(expected=0)
        with self.assertRaises(Quarantined):self.r.generate()
    def test_read_health(self):
        self.w.gen=7
        with self.assertRaises(Quarantined):self.r.generate()
    def test_invalid_request(self):
        def invalid():raise ValueError("invalid")
        self.w.generate=invalid
        with self.assertRaises(ValueError):self.r.generate()
        self.w.generate=lambda:123
        self.assertEqual(self.r.generate(),123)
    def test_bad_and_active(self):
        def invalid():raise ValueError("invalid")
        self.w.generate=invalid
        self.w.llm_engine.has_unfinished_requests=lambda:True
        with self.assertRaises(Quarantined):self.r.generate()
    def test_refuse_different_bytes(self):
        self.assertEqual(self.post(),"REJECTED")
        self.assertEqual(self.r.version,0)
    def test_bad_messages(self):
        for kw in [dict(force=True),dict(level="L0"),dict(site="arbitrary"),dict(expected_epoch=True),
                   dict(wait_ms=-1),dict(id=""),dict(sha256="../local"),dict(op="load")]:
            self.assertEqual(self.post(**kw),"INVALID_MESSAGE")
        for raw in [b"[",b"[]",b'{"api":"rsi/1","api":"rsi/1","op":"status"}',b" "*5000]:
            self.assertEqual(self.c.handle(raw)["code"],"INVALID_MESSAGE")
        self.assertEqual(self.post(instance="old"),"INSTANCE_MISMATCH")
        self.assertEqual(self.post(sha256="b"*64),"NOT_APPROVED")
        self.assertEqual(self.post(expected_epoch=1),"STALE")
        self.assertEqual(self.post(),"ID_CONFLICT")
    def test_busy_idempotent(self):
        with self.r.lock:self.assertEqual(self.post(),"BUSY")
        self.assertEqual(self.post(),"REJECTED")
        self.assertTrue(self.c.handle(json.dumps(self.d).encode())["replayed"])
        self.assertEqual(len(self.r.trace),1)
    def test_partial_graph_evidence(self):
        self.r.initial[0]["graphs"]=[1,2,4,8]
        snap=dict(self.r.initial[0],replays={})
        with self.assertRaises(Rejected):self.r._check([snap],("base",1),0,False)
if __name__=="__main__":unittest.main(verbosity=2)
