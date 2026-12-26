"""Reference launch profile. Use a private LLM instance and only publish Runtime.generate."""
from pathlib import Path
import sys
def create(tp=1,model="/model"):
    from vllm import LLM
    return LLM(model=model,kv_cache_memory_bytes=4*1024**3,max_model_len=1024,max_num_seqs=8,max_num_batched_tokens=2048,
        enable_prefix_caching=False,tensor_parallel_size=tp,gpu_memory_utilization=0.65,
        worker_extension_cls="worker.AscendExtension",async_scheduling=False,disable_log_stats=True,
        compilation_config=dict(mode=0,cudagraph_mode="FULL_DECODE_ONLY",cudagraph_capture_sizes=[1,2,4,8]))
def open_runtime(tp=1,model="/model"):
    from runtime import Runtime
    return Runtime(create(tp,model))
if __name__=="__main__":
    import cert
    llm=create(int(sys.argv[2]))
    try:cert.test(llm,Path(sys.argv[1]))
    finally:llm.llm_engine.engine_core.shutdown()
