"""Actual SwiGLU replacement. Numerical differences must be rejected."""
import triton
import triton.language as tl
import torch
ABI,LEVEL=1,"L1"
@triton.jit
def silu(a):
    return a*tl.sigmoid(a)
@triton.jit
def swiglu(x,y,n,D:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    j=i+(i//D)*D
    a=tl.load(x+j,mask=i<n,other=0).to(tl.float32)
    b=tl.load(x+j+D,mask=i<n,other=0).to(tl.float32)
    tl.store(y+i,silu(a)*b,mask=i<n)
def invoke(previous,x):
    assert x.is_contiguous() and x.ndim==2 and x.shape[1]%2==0
    y=torch.empty((x.shape[0],x.shape[1]//2),device=x.device,dtype=x.dtype)
    swiglu[(triton.cdiv(y.numel(),1024),)](x,y,y.numel(),D=y.shape[1],B=1024)
    return y
