"""Run inside the pinned image. Do not import the two source trees."""
import ast,json,hashlib
from pathlib import Path
files=["vllm/v1/core/sched/scheduler.py","vllm/v1/engine/llm_engine.py","vllm/v1/engine/input_processor.py",
       "vllm/v1/engine/output_processor.py","vllm/model_executor/models/qwen3.py",
       "vllm_ascend/worker/v2/model_runner.py","vllm_ascend/ops/activation.py","vllm_ascend/ops/layernorm.py",
       "vllm_ascend/worker/sentinel/graph_recovery.py","vllm/v1/worker/gpu/model_runner.py",
       "vllm_ascend/worker/worker.py","vllm/config/scheduler.py"]
def scan():
    result={}
    for filename in files:
        root=Path("/vllm-workspace")/("vllm" if filename.startswith("vllm/") else "vllm-ascend")
        data=(root/filename).read_bytes()
        result[filename]=hashlib.sha256(data).hexdigest()
    return result
if __name__=="__main__":print(json.dumps(scan()))
