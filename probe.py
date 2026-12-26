from pathlib import Path
def inspect_one(self):
    r=self.model_runner
    m=r.cudagraph_manager
    return str((type(r.model),type(r.get_model()),r.model is r.get_model(),type(m),[k.num_tokens for k in m.graphs],r.vllm_config.compilation_config.mode,len(r.kv_caches),r.model.forward.__name__,hasattr(r.model,"compute_logits"),self.rank))
def test(llm,out):
    (out/"types").write_text(str(llm.collective_rpc(inspect_one)))
