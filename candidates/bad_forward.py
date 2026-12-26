ABI,LEVEL=1,"L2"
def invoke(previous,x):
    # Replace the first actual Qwen3 MLP, using its already loaded projections.
    m=previous.__self__
    gate_up,_=m.gate_up_proj(x)
    h=m.act_fn(gate_up)
    out,_=m.down_proj(h)
    return out*0.0

