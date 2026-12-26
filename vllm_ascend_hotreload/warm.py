"""Single-owner TP1 restart, resident parameter storage, no concurrent engine construction."""
import gc,weakref,threading,time,os
from unittest.mock import patch
from vllm_ascend_hotreload.product import create
from vllm_ascend_hotreload.runtime import Runtime,Rejected,Quarantined

def driver(rt):
    if rt.tp!=1:raise Rejected("resident path requires a local single rank")
    return rt.core.model_executor.driver_worker.worker.model_runner

def schema(p):
    return tuple(p.shape),tuple(p.stride()),str(p.dtype),str(p.device),p.storage_offset()

def attach(new,old):
    current=dict(new.named_parameters())
    if not current or set(current)!=set(old):raise ValueError("parameter names")
    for k,p in current.items():
        if schema(p)!=schema(old[k]):raise ValueError("layout mismatch: "+k)
    for k,p in current.items():p.data=old[k]
    if any(p.data_ptr()!=old[k].data_ptr() for k,p in current.items()):
        raise RuntimeError("failed to reattach all parameters")

class ResidentEngine:
    """Own a closed, stock Qwen3-8B engine. No Service object may alias it."""
    def __init__(self,length=1024,mode="EAGER"):
        self.lock=threading.Lock()
        self.rt=Runtime(create(1,graph=mode,length=length))
        self.length=length
        self.mode=mode
        self.generation=0
        self.state="READY"
    def generate(self,*a,**kw):
        if not self.lock.acquire(blocking=False):raise Rejected("draining")
        try:
            if self.state!="READY":raise Quarantined(self.state)
            return self.rt.generate(*a,**kw)
        finally:self.lock.release()
    def close(self):
        with self.lock:
            self.state="CLOSED"
            if self.rt:
                self.rt._llm.llm_engine.engine_core.shutdown()
                self.rt=None
    def _detach(self):
        import torch
        rt=self.rt
        if (rt.spec!=("base",1) or rt.version or hasattr(rt,"_budget") or rt.tp!=1 or
            rt._llm.llm_engine.has_unfinished_requests() or rt.core.vllm_config.model_config.quantization):
            raise Rejected("requires drained stock BF16 TP1")
        rt._health()
        reference=rt._canary()
        r=driver(rt)
        model=r.get_model()
        if type(model).__name__!="Qwen3ForCausalLM":raise Rejected("architecture")
        values={k:p.detach() for k,p in model.named_parameters()}
        if not values or any(p.device.type!="npu" or p.dtype!=torch.bfloat16 for p in values.values()):
            raise Rejected("expected all BF16 NPU tensors")
        torch.npu.synchronize()
        refs=[weakref.ref(x) for x in (rt.core,r,model,*r.kv_caches)]
        self.state="DETACHING"
        # Drop the instrumentation closure before retiring the worker.
        w=rt.core.model_executor.driver_worker.worker
        slot=w._rsi_slot
        if "run_fullgraph" in vars(slot.m):del slot.m.run_fullgraph
        del w._rsi_slot
        r.runtime_guard.shutdown()
        rt._llm.llm_engine.engine_core.shutdown()
        self.rt=None
        return values,reference,refs
    def restart(self,expected,length):
        import torch
        import vllm.v1.worker.gpu.model_runner as runner
        from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader
        with self.lock:
            if self.state!="READY":raise Quarantined(self.state)
            if type(expected)!=int or expected!=self.generation:raise Rejected("stale generation")
            if type(length)!=int or not 256<=length<=2048 or length==self.length:raise Rejected("invalid length")
            start=time.monotonic()
            try:
                values,reference,refs=self._detach()
                gc.unfreeze()
                for _ in range(3):gc.collect()
                torch.npu.empty_cache()
                alive=[i for i,x in enumerate(refs) if x() is not None]
                # The Ascend guard keeps the retired runner until its documented bind()
                # re-points the singleton on the next constructor. Nothing else may survive.
                if alive and (alive!=[1] or refs[1]().runtime_guard.runner is not refs[1]()):
                    raise RuntimeError("retained engine, model or KV: "+str(alive[:12]))
                self.state="ATTACHING"
                attached=[]
                class LocalLoader(DummyModelLoader):
                    def load_model(loader,*a,**kw):
                        # Build the new module structure, including backend-specific layout.
                        # No safetensors reads on this path. Temporary tensors require headroom.
                        model=super().load_model(*a,**kw)
                        attach(model,values)
                        attached.append(True)
                        return model
                with patch.object(runner,"get_model_loader",LocalLoader):
                    llm=create(1,graph=self.mode,length=length)
                self.rt=Runtime(llm)
                gc.unfreeze()
                gc.collect()
                if driver(self.rt).runtime_guard.runner is not driver(self.rt) or any(x() is not None for x in refs):
                    raise RuntimeError("old generation retained after guard rebind")
                current=dict(driver(self.rt).get_model().named_parameters())
                if attached!=[True] or set(current)!=set(values) or any(
                    v.data_ptr()!=current[k].data_ptr() or schema(v)!=schema(current[k]) for k,v in values.items()):
                    raise RuntimeError("activation replaced resident tensors")
                if self.rt.core.vllm_config.model_config.max_model_len!=length:raise RuntimeError("length")
                if reference!=self.rt._canary():raise RuntimeError("warm restart precision")
                self.rt._health()
                self.generation+=1
                self.state="READY"
                self.length=length
                return dict(generation=self.generation,length=length,pid=os.getpid(),reattached=len(values),
                            bytes=sum(x.numel()*x.element_size() for x in values.values()),
                            released_objects=len(refs),seconds=time.monotonic()-start)
            except BaseException:
                if self.state!="READY" or (self.rt and self.rt.quarantined):self.state="QUARANTINED"
                raise
