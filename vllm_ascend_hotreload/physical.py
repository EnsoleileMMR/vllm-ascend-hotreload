"""Quiescent cold KV data replacement for single-group Qwen3 LBNHC only."""
from dataclasses import replace
import gc,uuid
from vllm_ascend_hotreload import storage
from vllm_ascend_hotreload.runtime import Rejected,Quarantined

def resized(c,n):
    if len(c.kv_cache_groups)!=1 or not c.kv_cache_tensors:raise ValueError("only dense")
    plans=[]
    for t in c.kv_cache_tensors:
        if (t.host_resident or t.offset or t.layer_stride!=c.num_blocks*t.block_stride
            or t.size!=len(t.layers)*t.layer_stride):raise ValueError("unsupported backing")
        plans.append(replace(t,size=n*t.block_stride*len(t.layers),layer_stride=n*t.block_stride))
    return replace(c,num_blocks=n,kv_cache_tensors=plans)

def measure(r):
    import torch
    for name,(k,v) in r.kv_caches_by_layer.items():
        layer=r.compilation_config.static_forward_context[name]
        storage.check_layer(r,layer,k,v)
    stores={t.untyped_storage().data_ptr():t.untyped_storage().nbytes() for t in r.kv_caches}
    return dict(storage=storage.representation(r),scratch_bytes=storage.scratch_bytes(r),blocks=r.kv_cache_config.num_blocks,kv_bytes=sum(stores.values()),
        allocated=torch.npu.memory_allocated(),reserved=torch.npu.memory_reserved())

def swap(r,state):
    c,views,arrays,mode,scratch=state
    r.kv_cache_config=c
    r.vllm_config.cache_config.num_gpu_blocks=c.num_blocks
    r.kv_caches_by_layer=views
    r.kv_caches=arrays
    storage.bind_storage(r,mode,scratch)

def stage(r,n):
    import torch
    c=resized(r.kv_cache_config,n)
    old=r.kv_caches_by_layer
    if len(old)!=36 or len(r.kv_caches)!=72:raise ValueError("layout")
    wanted=sum(t.size for t in c.kv_cache_tensors)
    available=torch.npu.mem_get_info()[0]+torch.npu.memory_reserved()-torch.npu.memory_allocated()
    if available<wanted+4*1024**3:raise ValueError("insufficient shadow capacity")
    new={}
    for name,(k,v) in old.items():
        layer=r.compilation_config.static_forward_context[name]
        width=k[0].numel()
        if (k.dtype!=torch.bfloat16 or k.shape!=v.shape or k.dtype!=v.dtype or k.ndim!=4
            or k.shape[0]!=r.kv_cache_config.num_blocks or k.shape[1]!=128 or k.shape[-1]!=128
            or k.stride()!=v.stride() or k.stride(0)!=width*2 or not k[0].is_contiguous()
            or k.storage_offset()!=0 or v.storage_offset()!=width
            or k.untyped_storage().data_ptr()!=v.untyped_storage().data_ptr()
            or k.untyped_storage().nbytes()!=4*width*k.shape[0]
            or layer.kv_cache[0] is not k or layer.kv_cache[1] is not v
            or getattr(layer,"kv_cache_adapter",None) is not None
            or not hasattr(layer.impl,"key_cache") or not hasattr(layer.impl,"value_cache")):
            raise ValueError("unsupported view")
        block=torch.zeros((n,2,*k.shape[1:]),dtype=k.dtype,device=k.device)
        new[name]=(block[:,0],block[:,1])
    arrays=[x for pair in new.values() for x in pair]
    if sum(t.numel()*t.element_size() for t in arrays)!=wanted:raise ValueError("layout size")
    torch.npu.synchronize()
    return c,new,arrays,"bf16",None

def act(slot,action,d):
    import torch
    r=slot.r
    if action=="kv_info":return measure(r)
    if action=="kv_prepare":
        if slot.tx or getattr(slot,"physical",None) or slot.epoch!=d["epoch"]:raise RuntimeError("busy")
        new=storage.prepare(r,d["storage"]) if "storage" in d else stage(r,d["blocks"])
        slot.physical=dict(tx=d["tx"],new=new,old=(r.kv_cache_config,r.kv_caches_by_layer,r.kv_caches,
            storage.representation(r),getattr(r,"_rsi_scratch",None)),installed=False)
        return measure(r)
    p=getattr(slot,"physical",None)
    if action=="kv_abort" and not p:return measure(r)
    if not p or d["tx"]!=p["tx"]:raise RuntimeError("wrong transaction")
    if action=="kv_install":
        p["installed"]=True
        swap(r,p["new"])
        return measure(r)
    if action=="kv_rebuild":
        if slot.plan:slot.recapture()
        return measure(r)
    if action=="kv_abort":
        if p["installed"]:
            swap(r,p["old"])
            if d.get("rebuilding") and slot.plan:slot.recapture()
    elif action!="kv_commit" or not p["installed"]:raise RuntimeError("bad phase")
    import weakref
    watch=[weakref.ref(t) for t in p["old" if action=="kv_commit" else "new"][2]]
    if p["old" if action=="kv_commit" else "new"][4] is not None:
        watch.append(weakref.ref(p["old" if action=="kv_commit" else "new"][4]))
    slot.physical=None
    p.clear()
    torch.npu.synchronize()
    gc.collect()
    torch.npu.empty_cache()
    alive=sum(x() is not None for x in watch)
    if alive:raise RuntimeError(f"stale KV references: {alive}")
    return measure(r)

def manager(rt,c):
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    s=rt.s
    return KVCacheManager(kv_cache_config=c,max_model_len=s.max_model_len,
        max_in_flight_tokens=rt.core.vllm_config.max_in_flight_tokens,enable_caching=False,
        num_hash_lookahead_tokens=s.num_hash_lookahead_tokens,collect_stats=s.collect_stats,
        enable_kv_cache_events=s.enable_kv_cache_events,dcp_world_size=s.dcp_world_size,
        scheduler_block_size=s.block_size,hash_block_size=s.hash_block_size,
        metrics_collector=s.kv_metrics_collector,watermark=s.scheduler_config.watermark,
        enable_mamba_shared_prefix_checkpoint=s.cache_config.enable_mamba_shared_prefix_checkpoint)

def change(rt,b,n,*,fail=False):
    with rt.lock:
        rt.ensure()
        s=rt.s
        old=s.kv_cache_config,s.kv_cache_manager
        if (b.held or rt._llm.llm_engine.has_unfinished_requests() or rt.limit!=rt.capacity
            or type(n)!=int or not b.minimum+1<=n<=b.ceiling or n==old[0].num_blocks):
            raise Rejected("invalid resize or not drained")
        rt._health()
        b._verify()
        data=dict(tx=uuid.uuid4().hex,epoch=rt.version,blocks=n)
        before=rt.rpc("kv_info")
        saved=rt.initial
        baseline=rt._canary()
        def bind(c,m):
            s.kv_cache_config=c
            s.cache_config.num_gpu_blocks=c.num_blocks
            s.kv_cache_manager=m
            b.pool=m.block_pool
            b.free=b.pool.get_num_free_blocks()
            if b.free!=c.num_blocks-1:raise RuntimeError("free list")
        try:
            c=resized(old[0],n)
            m=manager(rt,c)
            rt.rpc("kv_prepare",data)
            rt.rpc("kv_install",data)
            data["rebuilding"]=True
            rt.rpc("kv_rebuild",data)
            bind(c,m)
            snap=rt.rpc("status")
            if any(a["kv"]==v["kv"] for a,v in zip(saved,snap)):raise Rejected("storage unchanged")
            rt.initial=[dict(a,kv=v["kv"]) for a,v in zip(saved,snap)]
            rt._health()
            if baseline!=rt._canary():raise Rejected("precision")
            b._verify()
            if fail:raise Rejected("test rollback")
        except Quarantined:raise
        except Exception as e:
            try:
                rt.rpc("kv_abort",data)
                bind(*old)
                rt.initial=saved
                rt._health()
                if baseline!=rt._canary():raise RuntimeError("restore mismatch")
                b._verify()
            except Exception as exc:rt.poison(exc)
            raise Rejected(str(e)) from e
        try:
            after=rt.rpc("kv_commit",data)
            rt._health()
            b._verify()
            for a,z in zip(before,after):
                if (z["blocks"]!=n or z["kv_bytes"]*a["blocks"]!=n*a["kv_bytes"] or
                    abs((z["allocated"]-a["allocated"])-(z["kv_bytes"]-a["kv_bytes"]))>128*1024**2):
                    raise RuntimeError(f"unaccounted KV storage {a} -> {z}")
            return before,after
        except Exception as e:rt.poison(e)
