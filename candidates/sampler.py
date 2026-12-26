ABI,LEVEL=1,"L0"
def invoke(previous,hidden_states,*args,**kw):
    if hidden_states.ndim!=2: raise ValueError("expected packed inputs")
    return previous(hidden_states,*args,**kw)
