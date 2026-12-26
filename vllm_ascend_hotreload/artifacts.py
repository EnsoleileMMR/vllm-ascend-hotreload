"""Closed catalog. One trusted model-output ABI: [tokens,4096] BF16."""
import hashlib, importlib.util, sys, os, tempfile, functools
from pathlib import Path
import torch

# Each version owns new decorated objects (including users of the inline helper).
# Changing source never clears unrelated Triton caches. Bounded allowlist.
SOURCE = """import triton
import triton.language as tl

@triton.jit
def gain_op(x):
    return x * {factor}.0

@triton.autotune(configs=[triton.Config({{'BLOCK': 1024}}),triton.Config({{'BLOCK': 2048}})],key=['WIDTH'])
@triton.jit
def apply(x, y, n, WIDTH:tl.constexpr, BLOCK:tl.constexpr):
    idx = tl.program_id(0)*BLOCK + tl.arange(0,BLOCK)
    a = tl.load(x+idx,mask=idx<n,other=0.).to(tl.float32)
    tl.store(y+idx,gain_op(a),mask=idx<n)
"""
def check(x,y):
    if not (x.device.type=='npu' and x.device==y.device and x.device.index==torch.npu.current_device()
        and x.dtype==y.dtype==torch.float32 and x.shape==y.shape and x.ndim==2 and x.shape[1]==4096
        and 0<x.shape[0]<=2048 and x.is_contiguous() and y.is_contiguous()
        and x.data_ptr()%32==y.data_ptr()%32==0 and x.untyped_storage().data_ptr()!=y.untyped_storage().data_ptr()):
        raise ValueError("invalid buffer/alias/device")
def load(name,file):
    spec=importlib.util.spec_from_file_location(name,file)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    try:spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name,None)
        raise
    return mod

@functools.lru_cache(maxsize=6)
def package(level,factor):
    if type(factor)!=int or factor not in (0,1,2):raise ValueError("factor")
    if level=='L1':
        src=SOURCE.format(factor=factor)
        key=hashlib.sha256(src.encode()).hexdigest()
        file=Path(tempfile.mkdtemp(prefix="rsi_jit_"))/("op_"+key+".py")
        file.write_text(src)
        mod=load("rsi_"+key,file)
        def into(x,y):
            check(x,y)
            mod.apply[lambda m: ((x.numel()+m["BLOCK"]-1)//m["BLOCK"],)](x,y,x.numel(),WIDTH=4096)
    elif level=='L3':
        file=Path(__file__).resolve().parents[1]/"native"/f"rsi_gain{factor}.so"
        key=hashlib.sha256(file.read_bytes()).hexdigest()
        if file.with_suffix(".sha256").read_text().split()[0]!=key:raise ValueError("package checksum mismatch")
        mod=load(file.stem,file)
        if (mod.abi,mod.gain)!=(1,factor):raise ValueError("ABI")
        def into(x,y):
            check(x,y)
            mod.apply_into(x,y)
    else:raise ValueError("unsupported provider")
    return key,into,mod

def guarded(level,factor,n):
    key,run,mod=package(level,factor)
    a=torch.arange(n*4096+128,dtype=torch.float32,device='npu')
    b=torch.full_like(a,-91.)
    src=a[64:-64].view(n,4096)
    dst=b[64:-64].view(n,4096)
    before=a.clone()
    run(src,dst)
    torch.npu.synchronize()
    if not (a.equal(before) and dst.equal(src*factor) and b[:64].eq(-91).all().item() and b[-64:].eq(-91).all().item()):
        raise RuntimeError("bounds or arithmetic mismatch")
    return key

def build(level,factor):
    if isinstance(factor,str):
        from vllm_ascend_hotreload.catalog import resolve
        return resolve(level,factor)
    if level in ("L1","L3"):
        key=guarded(level,factor,3)
        _,run,_=package(level,factor)
        def project(h):
            if h.dtype!=torch.bfloat16:raise ValueError("expected BF16")
            x=h.float().contiguous()
            y=torch.empty_like(x)
            run(x,y)
            return y.to(h.dtype)
    else:
        def project(h):return h*float(factor)
        key=level+str(factor)
    return key,project
