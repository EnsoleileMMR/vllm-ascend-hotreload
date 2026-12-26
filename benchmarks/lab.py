"""Private persistent test fixture. Only run inside a trusted isolated lab."""
import os,sys,time,traceback,importlib,json
from pathlib import Path

class LabWorker:
    def lab_action(self, version, action, data):
        # Local test fixture only. No path, source or pickle in requests.
        if version not in ("worker","trial","retry","finalworker"):raise ValueError(version)
        return importlib.import_module("vllm_ascend_hotreload.worker" if version == "worker" else version).dispatch(self,action,data)

def main():
    from vllm import LLM
    name,tp=sys.argv[1:]
    out=Path(name)
    opts=dict(model="/model",served_model_name="lab",max_model_len=1024,
              max_num_seqs=8,max_num_batched_tokens=2048,enable_prefix_caching=False,
              tensor_parallel_size=int(tp),gpu_memory_utilization=0.65,
              worker_extension_cls="benchmarks.lab.LabWorker",async_scheduling=False,
              disable_log_stats=True)
    if name.startswith("eager"):opts.update(enforce_eager=True)
    else:opts.update(compilation_config=dict(mode=0,cudagraph_mode="FULL_DECODE_ONLY",cudagraph_capture_sizes=[1,2,4,8]))
    llm=LLM(**opts)
    core=llm.llm_engine.engine_core.engine_core
    print("READY",type(core.scheduler),core.scheduler.max_num_active_reqs,flush=True)
    (out/"ready").touch()
    for i in range(3600):
        if (out/"stop").exists():break
        cmd=out/"go"
        if not cmd.exists():time.sleep(1);continue
        run=cmd.read_text().strip()
        cmd.rename(out/(run+".start"))
        if run not in ("probe","smoke","suite","suite2","suite3","verify","stress","audit","audit2","lifecycle","sweep","cert"):break
        try:
            importlib.invalidate_caches()
            importlib.import_module("benchmarks." + run).test(llm,out)
            (out/(run+".done")).touch()
        except BaseException:
            (out/(run+".error")).write_text(traceback.format_exc())
            traceback.print_exc()
            if getattr(llm,"_quarantined",False):break
    llm.llm_engine.engine_core.shutdown()
if __name__=="__main__":main()
