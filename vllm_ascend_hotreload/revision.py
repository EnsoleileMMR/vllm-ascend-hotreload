"""Single, canonical revision of all approved bindings."""
from vllm_ascend_hotreload.rsi_sites import KEYS
import hashlib,json,re

def encode(items):
    if not items:return ("base",1)
    if not isinstance(items,dict) or not set(items)<=set(KEYS):
        raise ValueError("bad site")
    if not all(isinstance(v,str) and re.fullmatch("[0-9a-f]{64}",v) for v in items.values()):
        raise ValueError("bad artifact")
    return ("set",json.dumps(items,sort_keys=True,separators=(",",":")))

def decode(spec):
    if spec[0]=="base":return {}
    if spec[0]!="set":return {spec[0]:spec[1]}
    items=json.loads(spec[1])
    if encode(items)!=tuple(spec):raise ValueError("noncanonical")
    return items

def identity(spec):
    if spec[0]!="set":raise ValueError("not a set")
    decode(spec)
    return hashlib.sha256(spec[1].encode()).hexdigest()

def affects_graph(before,after):
    def graph(spec):return {k:v for k,v in decode(spec).items() if k.split(":")[0]!="L0"}
    return graph(before)!=graph(after)
