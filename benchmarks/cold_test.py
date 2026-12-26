"""Isolated vLLM process, stock worker, no extension and no RSI runtime."""
import hashlib,json,sys
from pathlib import Path
if __name__=="__main__":
    from vllm import LLM,SamplingParams
    llm=LLM(model="/model",kv_cache_memory_bytes=4*1024**3,max_model_len=1024,
        max_num_seqs=8,max_num_batched_tokens=2048,enable_prefix_caching=False,
        tensor_parallel_size=int(sys.argv[2]),gpu_memory_utilization=0.65,
        async_scheduling=False,disable_log_stats=True,
        compilation_config=dict(mode=0,cudagraph_mode="FULL_DECODE_ONLY",cudagraph_capture_sizes=[1,2,4,8]))
    try:
        scores=[]
        for n in (1,7,31,127,128,129,511,1000):
            o=llm.generate([{"prompt_token_ids":[101]+[201]*(n-1)}],
                SamplingParams(temperature=0,max_tokens=8,ignore_eos=True,logprobs=5),use_tqdm=False)[0].outputs[0]
            scores.append((list(o.token_ids),[sorted((k,v.logprob) for k,v in row.items()) for row in o.logprobs]))
        (Path(sys.argv[1])/"cold.json").write_text(json.dumps(dict(scores=hashlib.sha256(json.dumps(scores).encode()).hexdigest(),samples=scores)))
    finally:llm.llm_engine.engine_core.shutdown()
