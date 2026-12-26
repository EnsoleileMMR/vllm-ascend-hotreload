import triton
import triton.language as tl
@triton.jit
def silu(a):
    return a*tl.sigmoid(a)
