"""Dense Qwen3 KV storage adapters. BF16 attention, no ModelSlim/MXFP assumptions."""
import hashlib
import json

from vllm_ascend_hotreload.runtime import Rejected


def signature(samples):
    return hashlib.sha256(json.dumps(samples,sort_keys=True,allow_nan=False,
                                     separators=(",",":")).encode()).hexdigest()


def representation(r):
    return getattr(r,"_rsi_format","bf16")


def scratch_bytes(r):
    block=getattr(r,"_rsi_scratch",None)
    return 0 if block is None else block.numel()*block.element_size()


def tensor_union(k):
    # The pair must be interleaved with no padding; checked at preparation.
    return k.as_strided((k.size(0),2,*k.shape[1:]),(k.stride(0),k.stride(0)//2,*k.stride()[1:]))


def adapter(impl, original, packed, scratch, mode):
    import torch
    whole=tensor_union(packed[0])
    pair=(scratch[:,0],scratch[:,1])
    impl.key_cache,impl.value_cache=pair
    def forward(layer, query, key, value, kv_cache, attn_metadata, *args,**kwargs):
        if attn_metadata is None:
            return original(layer,query,key,value,pair,attn_metadata,*args,**kwargs)
        if kv_cache[0] is not packed[0] or kv_cache[1] is not packed[1]:
            raise RuntimeError("KV alias drift")
        scratch.copy_(whole)
        result=original(layer,query,key,value,pair,attn_metadata,*args,**kwargs)
        # Qwen3 has sequential, unshared self-attention layers on one execution stream.
        whole.copy_(scratch.clamp(-448,448) if mode=="e4m3" else scratch)
        return result
    return forward


def bind_storage(r,mode,scratch):
    for name,pair in r.kv_caches_by_layer.items():
        layer=r.compilation_config.static_forward_context[name]
        impl=layer.impl
        if getattr(impl,"_rsi_managed",False):
            del impl.forward
            del impl._rsi_managed
        layer.kv_cache=pair
        if mode=="bf16":
            impl.key_cache,impl.value_cache=pair
        else:
            if "forward" in vars(impl):
                raise ValueError("conflicting attention patch")
            impl.forward=adapter(impl,impl.forward,pair,scratch,mode)
            impl._rsi_managed=True
    r._rsi_format=mode
    r._rsi_scratch=scratch


def check_layer(r,layer,k,v):
    if layer.kv_cache[0] is not k or layer.kv_cache[1] is not v:
        raise RuntimeError("layer KV binding")
    a,b=layer.impl.key_cache,layer.impl.value_cache
    if representation(r)=="bf16":
        if (a is not None and a is not k) or (b is not None and b is not v):
            raise RuntimeError("stale attention binding")
    else:
        if not getattr(layer.impl,"_rsi_managed",False):
            raise RuntimeError("missing KV adapter")
        w=r._rsi_scratch
        if a.data_ptr()!=w[:,0].data_ptr() or b.data_ptr()!=w[:,1].data_ptr():
            raise RuntimeError("stale staging buffer")


def prepare(r,mode):
    import torch
    modes={"fp32":torch.float32,"e4m3":torch.float8_e4m3fn,"bf16":torch.bfloat16}
    previous=representation(r)
    if mode not in modes or mode==previous:raise ValueError("storage format")
    old=r.kv_caches_by_layer
    n=r.kv_cache_config.num_blocks
    if len(old)!=36 or len(r.kv_caches)!=72 or not 65<=n<=512:raise ValueError("layout")
    first=next(iter(old.values()))[0]
    shape=(n,2,*first.shape[1:])
    size=first.numel()*2
    need=size*(36*modes[mode].itemsize+(0 if mode=="bf16" else 2))
    if torch.npu.mem_get_info()[0]<need+4*1024**3:raise ValueError("shadow pool headroom")
    new={}
    for name,(k,v) in old.items():
        layer=r.compilation_config.static_forward_context[name]
        impl=layer.impl
        check_layer(r,layer,k,v)
        if (type(impl).__name__!="AscendAttentionBackendImpl" or getattr(impl,"use_bnsd_kv_cache",False)
            or getattr(impl,"kv_sharing_target_layer_name",None) is not None
            or getattr(layer,"kv_cache_adapter",None) is not None
            or ("forward" in vars(impl) and not getattr(impl,"_rsi_managed",False))
            or k.ndim!=4 or k.shape[1]!=128 or k.shape[-1]!=128 or k.shape!=first.shape
            or k.shape!=v.shape or k.dtype!=modes[previous] or k.dtype!=v.dtype
            or k.stride()!=v.stride() or k.stride(0)!=2*k[0].numel() or not k[0].is_contiguous()
            or k.storage_offset()!=0 or v.storage_offset()!=k[0].numel()
            or k.untyped_storage().data_ptr()!=v.untyped_storage().data_ptr()
            or k.untyped_storage().nbytes()!=size*k.element_size()):
            raise ValueError("unsupported attention storage")
        block=torch.empty(shape,dtype=modes[mode],device=k.device)
        block.view(torch.uint8).zero_()
        new[name]=(block[:,0],block[:,1])
    scratch=None if mode=="bf16" else torch.empty(shape,dtype=torch.bfloat16,device=first.device)
    torch.npu.synchronize()
    return r.kv_cache_config,new,[t for pair in new.values() for t in pair],mode,scratch


def change(rt,b,mode,*,golden=None,source_hash=None,calibration=False):
    """Quiescent replacement. Lossy mode requires an exact, approved reference hash."""
    with rt.lock:
        rt.ensure()
        rt._health()
        b._verify()
        if (b.held or rt._llm.llm_engine.has_unfinished_requests() or
            rt.limit!=rt.capacity or b.current!=(b.max_tokens,0)):
            raise Rejected("restore admission and budget")
        before=rt.rpc("kv_info")
        old=before[0]["storage"]
        if mode not in ("bf16","e4m3","fp32") or mode==old or any(a["storage"]!=old for a in before):
            raise Rejected("bad transition")
        if (old=="e4m3" or mode=="e4m3") and not (golden or calibration):
            raise Rejected("missing precision reference")
        import uuid
        data=dict(tx=uuid.uuid4().hex,epoch=rt.version,storage=mode)
        saved=rt.initial
        base=rt._canary()
        if source_hash and signature(base)!=source_hash:raise Rejected("wrong source reference")
        try:
            rt.rpc("kv_prepare",data)
            rt.rpc("kv_install",data)
            data["rebuilding"]=True
            rt.rpc("kv_rebuild",data)
            snap=rt.rpc("status")
            if any(a["kv"]==v["kv"] for a,v in zip(saved,snap)):raise Rejected("same storage")
            rt.initial=[dict(a,kv=v["kv"]) for a,v in zip(saved,snap)]
            rt._health()
            candidate=rt._canary()
            if golden and signature(candidate)!=golden:raise Rejected("cold reference mismatch")
            if "e4m3" not in (mode,old) and candidate!=base:raise Rejected("lossless mismatch")
            if calibration and candidate!=rt._canary():raise Rejected("nondeterministic reference")
            b._verify()
            pending=rt.rpc("kv_info")
            width={"bf16":2,"fp32":4,"e4m3":1}
            for a,z in zip(before,pending):
                if (z["storage"]!=mode or a["blocks"]!=z["blocks"] or
                    a["kv_bytes"]*width[mode]!=z["kv_bytes"]*width[old]):
                    raise Rejected("storage accounting")
        except Exception as e:
            try:
                rt.rpc("kv_abort",data)
                rt.initial=saved
                rt._health()
                if rt._canary()!=base:raise RuntimeError("precision after abort")
                b._verify()
            except BaseException as fail:rt.poison(fail)
            raise Rejected(str(e)) from e
        try:
            after=rt.rpc("kv_commit",data)
            rt._health()
            for a,z in zip(before,after):
                delta=lambda t:t["allocated"]-t["kv_bytes"]-t["scratch_bytes"]
                if abs(delta(z)-delta(a))>256*1024**2:raise RuntimeError("leaked KV storage")
            return signature(base),signature(candidate)
        except BaseException as e:rt.poison(e)
