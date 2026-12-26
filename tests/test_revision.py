import unittest
from vllm_ascend_hotreload.revision import encode,decode,affects_graph,identity
from vllm_ascend_hotreload.runtime import validate
from vllm_ascend_hotreload.physical import resized
from dataclasses import dataclass

@dataclass
class Tensor:
    layer_stride:int=256
    size:int=512
    offset:int=0
    host_resident:bool=False
    block_stride:int=32
    layers:tuple=("a","b")
@dataclass
class Config:
    kv_cache_tensors:list
    num_blocks:int=8
    kv_cache_groups:tuple=("dense",)

class Revision(unittest.TestCase):
    def test_canonical(self):
        d={"L2":"1"*64,"L0":"2"*64}
        a=encode(d)
        validate(a,8,8)
        self.assertEqual(decode(a),d)
        self.assertEqual(identity(a),identity(encode(dict(reversed(list(d.items()))))))
        self.assertEqual(encode({}),("base",1))
    def test_invalid(self):
        for d in [{"L5":"1"*64},{"L1":"f"*65},{"L2":"../path"},{"L3":4}]:
            with self.assertRaises(ValueError):encode(d)
        for raw in ['{}','{"L1":"a"}','{"L1":"bad","L1":"'+"f"*64+'"}']:
            with self.assertRaises(ValueError):decode(("set",raw))
    def test_graph(self):
        d={"L2":"1"*64}
        self.assertFalse(affects_graph(encode(d),encode(dict(d,L0="2"*64))))
        for k in ("L1","L2","L3"):
            self.assertTrue(affects_graph(encode(d),encode({**d,k:"2"*64})))
    def test_resize(self):
        old=Config([Tensor()])
        x=resized(old,4)
        self.assertEqual((x.num_blocks,x.kv_cache_tensors[0].size,x.kv_cache_tensors[0].layer_stride),(4,256,128))
        self.assertEqual(old,Config([Tensor()]))
        self.assertEqual(resized(x,8),old)
    def test_unsupported(self):
        for t in (Tensor(layer_stride=0),Tensor(offset=32),Tensor(host_resident=True),Tensor(size=7)):
            with self.assertRaises(ValueError):resized(Config([t]),4)

if __name__=="__main__":unittest.main()
