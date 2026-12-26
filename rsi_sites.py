"""One registry for the signer, HTTP protocol, coordinator and each rank."""
LEGACY={"runner.sample":"L0","layer0.activation":"L1","layer0.mlp":"L2","output.native_gain":"L3"}
HOST={"scheduler.schedule":"scheduler","scheduler.add_request":"scheduler",
      "scheduler.update_from_output":"scheduler","engine.step":"engine",
      "engine.add_request":"engine","input.process_inputs":"input_processor",
      "output.process_outputs":"output_processor","output.add_request":"output_processor"}
LAYER={"activation":("L1","mlp.act_fn"),"mlp":("L2","mlp"),
       "attention":("L2","self_attn"),"decoder":("L2",""),
       "input_norm":("L2","input_layernorm"),"post_norm":("L2","post_attention_layernorm"),
       "native_gain":("L3","mlp")}
SITES={**LEGACY,**dict.fromkeys(HOST,"L0"),"model.forward":"L2","backbone.forward":"L2",
       "runner.sample_tokens":"L0",
       **{f"layer{i}.{suffix}":level for i in range(36) for suffix,(level,_) in LAYER.items()}}
def key_for(site):
    if site in HOST:raise ValueError("coordinator site")
    return LEGACY.get(site) or SITES[site]+":"+site
KEYS={key_for(s):s for s in SITES if s not in HOST}
def resolve_target(r,key):
    site=KEYS[key]
    if site.startswith("runner."):return r,site.split(".")[1]
    model=r.get_model()
    if site in ("output.native_gain","model.forward"):return model,"forward"
    if site=="backbone.forward":return model.model,"forward"
    layer,suffix=site.split(".")
    obj=model.model.layers[int(layer[5:])]
    for part in filter(None,LAYER[suffix][1].split(".")):obj=getattr(obj,part)
    return obj,"forward"
