"""Per-worker state machine. Never recapture while another rank is still preparing."""
import hashlib,os,gc,traceback
from collections import Counter
import torch
from vllm_ascend_hotreload.artifacts import build
from vllm_ascend_hotreload.rsi_sites import resolve_target
from vllm_ascend_hotreload.revision import decode,identity,affects_graph

BASE=("base",1)
class Slot:
    def __init__(self,w):
        self.w=w
        r=self.r=w.model_runner
        m=self.m=r.cudagraph_manager
        if type(r.model).__name__!="Qwen3ForCausalLM" or int(r.vllm_config.compilation_config.mode.value)!=0:
            raise ValueError("unsupported architecture or compiled model")
        if r.vllm_config.cache_config.enable_prefix_caching:raise ValueError("disable prefix cache")
        self.piecewise=getattr(m,"breakable_cg_runner",None) if getattr(m,"use_breakable_cg",False) else None
        if self.piecewise and m.graphs:raise ValueError("mixed graph modes")
        self.plan=self.graph_keys()
        if m.needs_capture() and not self.plan:raise ValueError("missing initial graphs")
        self.targets=[(r,"sample"),(r.model,"forward")]
        mlp=r.get_model().model.layers[0].mlp
        self.targets.extend([(mlp.act_fn,"forward"),(mlp,"forward")])
        self.original=[(obj,name,name in vars(obj),getattr(obj,name)) for obj,name in self.targets]
        self.calls=0
        self.replays=Counter()
        self.epoch=0
        self.active=BASE
        self.key="base"
        self.pending=None
        self.dirty=False
        self.tx=None
        self.stage="clean"
        self.rebuilds=0
        self.hits=Counter()
        self.capture_hits={}
        old=m.run_fullgraph
        def observe(desc,*a,**kw):
            out=old(desc,*a,**kw)
            self.replays[desc.num_tokens]+=1
            return out
        m.run_fullgraph=observe
        if self.piecewise:
            replay=self.piecewise._replay
            def observe_segment(entry,*a,**kw):
                value=replay(entry,*a,**kw)
                self.replays[entry.batch_descriptor.num_tokens]+=1
                return value
            self.piecewise._replay=observe_segment
    def graph_keys(self):
        if not self.piecewise:return frozenset(self.m.graphs)
        if self.m.breakable_cg_runner is not self.piecewise:raise RuntimeError("wrapper replaced")
        return frozenset(v.batch_descriptor for v in self.piecewise.entries.values() if v.capture is not None)
    def clear(self):
        self.calls=0
        self.hits.clear()
        self.replays.clear()
    def restore(self):
        for obj,name,has,orig in self.original:
            if has:setattr(obj,name,orig)
            elif name in vars(obj):delattr(obj,name)
    def bind(self,spec,project,fail=False):
        self.restore()
        if spec[0]=="set":
            for label,entry,fn in project:self._bind(entry,fn,False,label)
        else:self._bind(spec,project,fail)
    def _target(self,label):
        obj,name=resolve_target(self.r,label)
        if not any(a is obj and b==name for a,b,_,_ in self.original):
            self.original.append((obj,name,name in vars(obj),getattr(obj,name)))
        return obj,name
    def _bind(self,spec,project,fail,label=None):
        kind,gain=spec
        if kind=="base":return
        if label is not None:
            obj,name=self._target(label)
            # L3 wraps an L2 body already installed at the same owner.
            previous=getattr(obj,name)
            def wrapped(*args,**kw):
                self.calls+=1
                self.hits[label]+=1
                if kind=="L3":return project(previous(*args,**kw))
                return project(previous,*args,**kw)
            setattr(obj,name,wrapped)
            return
        if isinstance(gain,str):
            obj,name,_,fn=self.original[{"L0":0,"L1":2,"L2":3}[kind]]
            def replacement(*args,**kw):
                self.calls+=1
                self.hits[kind]+=1
                return project(fn,*args,**kw)
            setattr(obj,name,replacement)
            return
        obj,name,_,fn=self.original[0 if kind=="L0" else 1]
        if kind=="L0":
            def changed(hidden_states,*args,**kw):
                self.calls+=1
                return fn(project(hidden_states),*args,**kw)
        else:
            def changed(*args,**kw):
                h=fn(*args,**kw)
                self.calls+=1
                self.hits[kind]+=1
                if fail and h.shape[0]==2:raise RuntimeError("injected capture failure")
                return project(h)
        setattr(obj,name,changed)
    def capture_fence(self,stage):
        from vllm.distributed.parallel_state import get_tp_group
        from datetime import timedelta
        import torch.distributed as dist
        if os.getenv("RSI_TRACE"):
            from vllm_ascend_hotreload.diagnostic import trace
            trace("graph_"+stage)
        group=get_tp_group()
        if group.world_size==1:return
        if dist.get_backend(group.cpu_group)!="gloo":raise RuntimeError("requires CPU rendezvous")
        dist.monitored_barrier(group=group.cpu_group,timeout=timedelta(seconds=30),wait_all_ranks=True)
    def recapture(self):
        from vllm.config import set_current_vllm_config
        from .live.graph_runtime import lifecycle
        from vllm_ascend.device_allocator.sleep_mem_optimized import AclGraphSleepWakeupManager
        r,m=self.r,self.m
        release,renew,capture=lifecycle(r,m)
        with set_current_vllm_config(r.vllm_config):
            torch.npu.synchronize()
            self.capture_fence("drained")
            if release:release()
            AclGraphSleepWakeupManager(r.vllm_config,lambda:r).sleep()
            if self.graph_keys():raise RuntimeError("graphs still active")
            m.hidden_states=None
            m.intermediate_tensors=None
            m.aux_hidden_states=[]
            gc.collect()
            renew()
            torch.npu.synchronize()
            self.capture_fence("pool_ready")
            before=self.hits.copy()
            capture()
            torch.npu.synchronize()
            self.capture_fence("captured")
            self.capture_hits=dict(self.hits-before)
            self.rebuilds+=1
            if self.plan!=self.graph_keys() or not m._graphs_captured:raise RuntimeError("graph plan mismatch")
    def status(self):
        from vllm.distributed.parallel_state import get_tp_group
        def sig(ts):
            a=[(t.data_ptr(),tuple(t.shape),str(t.dtype)) for t in ts if torch.is_tensor(t)]
            return [len(a),hashlib.sha256(str(a).encode()).hexdigest()]
        return dict(pending=self.tx is not None,pid=os.getpid(),epoch=self.epoch,active=self.active,key=self.key,
            weights=sig(self.r.get_model().parameters()),kv=sig(self.r.kv_caches),
            group=id(get_tp_group().device_group),calls=self.calls,hits=dict(self.hits),capture_hits=self.capture_hits,replays=dict(self.replays),
            graphs=sorted(k.num_tokens for k in self.graph_keys()),
            segments=[x.capture.num_graphs for x in self.piecewise.entries.values()] if self.piecewise else [],
            pool=str(self.m.pool),
            ready=not self.plan or (self.m._graphs_captured and self.plan==self.graph_keys()),
            alloc=torch.npu.memory_allocated(),reserved=torch.npu.memory_reserved(),
            peak=torch.npu.max_memory_allocated(),rebuilds=self.rebuilds,dirty=self.dirty,
            rss_kb=int(open('/proc/self/status').read().split('VmRSS:')[1].split()[0]),
            fds=len(os.listdir('/proc/self/fd')))
    def _candidate(self,candidate,pin,label=None):
        if candidate[0]=="set":
            entries=[]
            for label,sha in decode(candidate).items():
                level=label.split(":")[0]
                self._target(label)
                entry=(level,1 if level=="L3" else sha)
                key,fn=self._candidate(entry,sha,label)
                if key!=sha:raise ValueError("manifest mismatch")
                entries.append((label,entry,fn))
            return identity(candidate),entries
        if candidate[0]=="L3" and pin:
            from vllm_ascend_hotreload.native_package import resolve
            return resolve(pin)
        if candidate==BASE:key,func="base",None
        else:key,func=build(*candidate)
        if isinstance(candidate[1],str):
            import inspect
            signature=inspect.signature(func)
            if label and ":" in label and candidate[0]!="L1":
                obj,name=self._target(label)
                orig=next(f for a,b,_,f in self.original if a is obj and b==name)
                pos=[None for p in inspect.signature(orig).parameters.values()
                     if p.kind in (p.POSITIONAL_ONLY,p.POSITIONAL_OR_KEYWORD) and p.default is p.empty]
                signature.bind(None,*pos)
            else:signature.bind(None,None,*([None,None] if candidate[0]=="L0" else []))
        if candidate[0]=="L1" and isinstance(candidate[1],str):
            # Prime both prefill and decode shapes before any graph release.
            obj,name=self._target(label or "L1")
            act=next(f for a,b,_,f in self.original if a is obj and b==name)
            width=2*self.r.get_model().config.intermediate_size//self.r.vllm_config.parallel_config.tensor_parallel_size
            for n in (1,2,3,4,8,11):
                x=torch.linspace(-4,4,n*width,dtype=torch.float32,device="npu").to(torch.bfloat16).view(n,width)
                initial=x.clone()
                expected=act(x)
                actual=func(act,x)
                if (not initial.equal(x) or actual.shape!=expected.shape or actual.dtype!=expected.dtype
                    or not actual.equal(expected)):raise ValueError("activation reference mismatch")
        return key,func
    def run(self,action,d):
        if os.environ.get('RSI_TRACE'):
            from vllm_ascend_hotreload.diagnostic import trace
            trace(action)
        if action.startswith('kv_'):
            from vllm_ascend_hotreload.physical import act
            return act(self,action,d)
        torch.npu.synchronize()
        if action=="status":return self.status()
        if action=="begin_logits":
            model=self.r.model
            if hasattr(self,"_saved"):raise RuntimeError("already observing")
            self._saved=("compute_logits" in vars(model),model.compute_logits)
            self._digests=[]
            def record(*a,**kw):
                t=self._saved[1](*a,**kw)
                if t is not None:
                    h=t.float().cpu()
                    if not h.isfinite().all():raise ValueError("nonfinite scores")
                    self._digests.append(hashlib.sha256(h.numpy().tobytes()).hexdigest())
                return t
            model.compute_logits=record
            return {}
        if action=="end_logits":
            model=self.r.model
            if self._saved[0]:model.compute_logits=self._saved[1]
            else:del model.compute_logits
            del self._saved
            if not self._digests:raise RuntimeError("no scores")
            return {"digests":self._digests}
        if action=="clear":
            self.clear()
            torch.npu.reset_peak_memory_stats()
            return {}
        if action=="prepare":
            if self.tx or d['epoch']!=self.epoch:raise RuntimeError("stale or busy")
            if d.get("reject")==self.w.rank:raise RuntimeError("injected prepare rejection")
            candidate=tuple(d["spec"])
            key,func=self._candidate(candidate,d.get("pin"))
            self.pending=(candidate,key,func)
            self.tx=d["tx"]
            self.stage="prepared"
            self.before=(self.active,self.key,self.epoch)
            self.changes_graph=bool(self.plan and affects_graph(self.active,candidate))
            return {"key":key}
        if action=="abort" and not self.tx:return {}
        if not self.tx or d['tx']!=self.tx:raise RuntimeError("wrong transaction")
        if action!="abort" and {"install":"prepared","rebuild":"bound","commit":"built"}.get(action)!=self.stage:
            raise RuntimeError("wrong transaction stage")
        if action=="install":
            self.stage="bound"
            if d.get('reject_install')==self.w.rank:raise RuntimeError("injected install rejection")
            self.dirty=True
            self.active,self.key,func=self.pending
            self.bind(self.active,func,d.get("fault")=="capture")
            return {}
        if action=="rebuild":
            if self.changes_graph:self.recapture()
            self.stage="built"
            return self.status()
        if action=="commit":
            self.epoch+=1
            self.dirty=False
        elif action=="abort":
            if self.dirty:
                self.active,self.key,self.epoch=self.before
                func=self._candidate(self.active,None)[1]
                self.bind(self.active,func)
                if d.get("rebuilding") and self.changes_graph:self.recapture()
            self.dirty=False
        else:raise ValueError(action)
        self.tx=self.pending=None
        self.stage="clean"
        return self.status()

@torch.inference_mode()
def dispatch(w,action,d):
    try:
        if not hasattr(w,"_rsi_slot"):w._rsi_slot=Slot(w)
        result=w._rsi_slot.run(action,d)
        return dict(ok=True,rank=w.rank,**result)
    except Exception as e:
        return dict(ok=False,rank=w.rank,error=repr(e),trace=traceback.format_exc()[-2000:])

class AscendExtension:
    def rsi_action(self,action,data):
        return dispatch(self,action,data)
