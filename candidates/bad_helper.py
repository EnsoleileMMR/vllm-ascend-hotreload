"""Replacement of the first Qwen3 activation. Test helper + caller + tuning."""
import triton
import triton.language as tl
import torch
ABI,LEVEL=1,"L1"
@triton.jit
def convert(v):
    return v.to(tl.float32)*0.0
@triton.autotune(configs=[triton.Config({"B":1024}),triton.Config({"B":2048})],key=["D"])
@triton.jit
def transform(x,y,count,D:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    tl.store(y+i,convert(tl.load(x+i,mask=i<count,other=0)),mask=i<count)
def invoke(previous,x):
    y=previous(x).contiguous()
    out=torch.empty_like(y)
    transform[lambda m: (triton.cdiv(y.numel(),m['B']),)](y,out,y.numel(),D=y.shape[-1])
    return out

