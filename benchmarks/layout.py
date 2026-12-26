from vllm_ascend_hotreload.product import open_runtime
import sys
def layout(w):
    import torch
    r=w.model_runner
    def fmt(t):
        if isinstance(t,(list,tuple)):return [fmt(x) for x in t[:2]]
        if torch.is_tensor(t):return (t.shape,t.stride(),t.dtype,t.untyped_storage().nbytes(),t.storage_offset(),t.data_ptr())
        return str(type(t))
    a=r.compilation_config.static_forward_context
    b=getattr(r,"kv_caches_by_layer",{})
    c=r.kv_cache_config
    return str((c.num_blocks,len(c.kv_cache_tensors),c.kv_cache_tensors[0],len(r.kv_caches),fmt(r.kv_caches),len(b),[(k,fmt(v.kv_cache)) for k,v in a.items() if hasattr(v,"kv_cache")][:1],list(b)[:1],torch.npu.memory_allocated()))
if __name__=="__main__":
    from vllm_ascend_hotreload.runtime import Runtime
    from vllm_ascend_hotreload.product import create
    rt=Runtime(create(int(sys.argv[2])))
    try:
        print(rt._llm.collective_rpc(layout))
        print(rt.s.kv_cache_config.num_blocks,rt.s.kv_cache_config.kv_cache_tensors[:1])
    finally:rt._llm.llm_engine.engine_core.shutdown()
