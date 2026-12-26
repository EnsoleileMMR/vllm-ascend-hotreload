"""Versioned native projections for one ABI. Only load approved, immutable local bytes."""
import hashlib
import os
from pathlib import Path
import re
import tempfile

import torch
from vllm_ascend_hotreload.artifacts import check, load

_loaded = {}
_budget = set()


def resolve(key):
    if not re.fullmatch("[a-f0-9]{64}",key):
        raise ValueError("bad native id")
    if key in _loaded:
        return key,_loaded[key]
    if key in _budget or len(_budget)>=8:
        raise ValueError("native package unavailable; restart")
    root=Path(os.environ.get("RSI_STORE","/lab/approved"))
    source=root/(key+".so")
    if not source.exists() and os.environ.get("RSI_SIGNED_ONLY")!="1":
        source=Path(__file__).resolve().parents[1]/"native"/"rsi_gain1.so"
    if source.is_symlink() or not source.is_file():
        raise ValueError("missing native image")
    with source.open("rb") as f:
        data=f.read(64*1024*1024+1)
    if len(data)>64*1024*1024 or hashlib.sha256(data).hexdigest()!=key:
        raise ValueError("native digest")
    # dlopen only the exact verified bytes. Do not evict a potentially captured kernel.
    _budget.add(key)
    with tempfile.TemporaryDirectory(prefix="rsi_native_") as tmp:
        image=Path(tmp)/"rsi_gain1.so"
        image.write_bytes(data)
        image.chmod(0o500)
        module=load("rsi_"+key+".rsi_gain1",image)
    if (module.abi,module.gain)!=(1,1) or not callable(module.apply_into):
        raise ValueError("wrong operator ABI")

    def run(x,y):
        check(x,y)
        module.apply_into(x,y)

    for n in (1,3,8,129,2048):
        x=torch.arange(n*4096+128,dtype=torch.float32,device="npu")
        y=torch.full_like(x,-91.)
        src=x[64:-64].view(n,4096)
        dst=y[64:-64].view(n,4096)
        before=x.clone()
        run(src,dst)
        torch.npu.synchronize()
        if not (x.equal(before) and dst.equal(src) and y[:64].eq(-91).all().item()
                and y[-64:].eq(-91).all().item()):
            raise ValueError("unsafe output")

    def project(h):
        if h.dtype!=torch.bfloat16:raise ValueError("expected BF16")
        x=h.float().contiguous()
        y=torch.empty_like(x)
        run(x,y)
        return y.to(h.dtype)
    _loaded[key]=project
    return key,project
