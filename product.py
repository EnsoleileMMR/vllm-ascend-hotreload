"""Reference launch profile. Use a private LLM instance and only publish Runtime.generate."""
from pathlib import Path
import sys
def create(tp=1,model="/model",*,graph="FULL_DECODE_ONLY",length=1024,pp=1):
    if graph not in ("FULL_DECODE_ONLY","EAGER","FULL","PIECEWISE"):raise ValueError("unknown graph mode")
    if type(length)!=int or not 256<=length<=2048:raise ValueError("model length")
    if graph=="PIECEWISE" and __import__("os").environ.get("VLLM_USE_BREAKABLE_CUDAGRAPH")!="1":
        raise ValueError("PIECEWISE needs VLLM_USE_BREAKABLE_CUDAGRAPH=1")
    from vllm import LLM
    return LLM(model=model,kv_cache_memory_bytes=4*1024**3,max_model_len=length,max_num_seqs=8,max_num_batched_tokens=2048,
        enable_prefix_caching=False,tensor_parallel_size=tp,pipeline_parallel_size=pp,gpu_memory_utilization=0.65,
        worker_extension_cls="worker.AscendExtension",async_scheduling=False,disable_log_stats=True,
        enforce_eager=graph=="EAGER",
        compilation_config=dict(mode=0,cudagraph_mode="NONE" if graph=="EAGER" else graph,
                                cudagraph_capture_sizes=[] if graph=="EAGER" else [1,2,4,8]))
def open_runtime(tp=1,model="/model"):
    from runtime import Runtime
    import os
    graph=os.getenv("RSI_GRAPH_MODE","FULL_DECODE_ONLY")
    llm=create(tp,model,graph=graph)
    try:
        rt=Runtime(llm)
        expected="NONE" if graph=="EAGER" else graph
        if rt.core.vllm_config.compilation_config.cudagraph_mode.name!=expected:
            raise ValueError("runtime graph mode changed")
        if any(bool(w["graphs"])!=(graph!="EAGER") or bool(w["segments"])!=(graph=="PIECEWISE") for w in rt.initial):
            raise ValueError("graph plan does not match launch profile")
        return rt
    except BaseException:
        llm.llm_engine.engine_core.shutdown()
        raise
if __name__=="__main__":
    import cert
    llm=create(int(sys.argv[2]))
    try:cert.test(llm,Path(sys.argv[1]))
    finally:llm.llm_engine.engine_core.shutdown()
