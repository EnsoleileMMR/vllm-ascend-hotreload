"""Reversible owner-side wrapper slots. Reviewed Python only. No global class edits."""
from functools import wraps
import inspect
from vllm_ascend_hotreload.rsi_sites import HOST
from vllm_ascend_hotreload.runtime import Rejected

class Host:
    def __init__(self,rt):
        self.rt=rt
        self.saved={}
        self.active={}
        self.hits={}
        self.errors={}
        self.installed={}
    def check(self):
        for key,fn in self.installed.items():
            obj,name,_,_=self.saved[key]
            if getattr(obj,name) is not fn:self.rt.poison("host binding drift")
        if self.errors:self.rt.poison("host hook violated its contract")
    def bind(self,key,sha):
        from vllm_ascend_hotreload.catalog import resolve
        if key not in self.saved:
            engine=self.rt._llm.llm_engine
            owner=HOST[key]
            obj=self.rt.s if owner=="scheduler" else engine if owner=="engine" else getattr(engine,owner)
            name=key.split(".")[1]
            self.saved[key]=obj,name,name in vars(obj),getattr(obj,name)
        obj,name,has,original=self.saved[key]
        if sha is None:
            if has:setattr(obj,name,original)
            elif name in vars(obj):delattr(obj,name)
            self.active.pop(key,None)
            self.installed.pop(key,None)
            self.hits.pop(key,None)
            self.errors.pop(key,None)
            return
        invoke=resolve("L0",sha)[1]
        if any(f(invoke) for f in (inspect.iscoroutinefunction,inspect.isgeneratorfunction,inspect.isasyncgenfunction)):
            raise ValueError("requires synchronous hook")
        sig=inspect.signature(invoke)
        if not {inspect.Parameter.VAR_POSITIONAL,inspect.Parameter.VAR_KEYWORD} <= {p.kind for p in sig.parameters.values()}:
            raise ValueError("host hook requires *args, **kwargs")
        sig.bind(None)
        @wraps(original)
        def guarded(*args,**kwargs):
            self.hits[key]+=1
            called=False
            result=[]
            def once(*a,**kw):
                nonlocal called
                if (called or len(a)!=len(args) or kw.keys()!=kwargs.keys()
                    or any(x is not y for x,y in zip(a,args)) or any(kw[k] is not v for k,v in kwargs.items())):
                    self.errors[key]="call contract"
                    raise Rejected("altered or repeated host call")
                called=True
                result.append(original(*args,**kwargs))
                return result[0]
            try:
                value=invoke(once,*args,**kwargs)
                if not result or value is not result[0]:self.errors[key]="return contract"
            except Exception:
                if called and not result:raise
                self.errors[key]="hook failed"
            # Never retry the original after a stateful call.
            return result[0] if result else once(*args,**kwargs)
        self.hits[key]=0
        self.errors.pop(key,None)
        self.installed[key]=guarded
        self.active[key]=sha
        setattr(obj,name,guarded)
    def change(self,key,sha):
        rt=self.rt
        with rt.lock:
            rt.ensure()
            if rt._llm.llm_engine.has_unfinished_requests():raise Rejected("not drained")
            self.check()
            rt._health()
            old=self.active.get(key)
            before=rt._canary()
            try:
                self.bind(key,sha)
                after=rt._canary()
                if self.errors or (sha and self.hits[key]==0) or before!=after:raise Rejected("host gate")
                rt._health()
                rt._budget._verify()
            except Exception as e:
                if rt.quarantined:raise
                try:
                    self.bind(key,old)
                    if rt._canary()!=before:raise Rejected("host rollback mismatch")
                    self.check()
                    rt._health()
                    rt._budget._verify()
                except BaseException as error:rt.poison(error)
                raise Rejected(str(e)) from e

def long_probe(rt):
    """Two requests are required for this scheduler to enforce the threshold."""
    import hashlib,json
    from vllm import SamplingParams
    try:
        outputs=rt._llm.generate([{"prompt_token_ids":[101,202,303]*43+[n]} for n in (501,502)],
            SamplingParams(max_tokens=3,temperature=0,ignore_eos=True,logprobs=3),use_tqdm=False)
        data=[(list(r.outputs[0].token_ids),[sorted((k,v.logprob) for k,v in lp.items())
            for lp in r.outputs[0].logprobs]) for r in outputs]
        if len(data)!=2 or any(len(tokens)!=3 or len(probs)!=3 for tokens,probs in data):
            raise RuntimeError("incomplete long probe")
        return [x[0] for x in data],hashlib.sha256(json.dumps(data,allow_nan=False,separators=(",",":")).encode()).hexdigest()
    except BaseException as e:rt.poison(e)

def prefill(rt,threshold,golden=None):
    with rt.lock:
        rt.ensure()
        s=rt.s
        cfg=s.scheduler_config
        if (rt._llm.llm_engine.has_unfinished_requests() or not cfg.enable_chunked_prefill
            or s.adaptive_long_prefill_threshold or type(threshold)!=int
            or (threshold!=0 and not 16<=threshold<=rt.core.vllm_config.model_config.max_model_len)):
            raise Rejected("unsupported prefill policy")
        old=cfg.long_prefill_token_threshold
        rt._health()
        if rt.limit<2 or rt.s.max_num_scheduled_tokens<260:raise Rejected("restore prefill budget")
        before=rt._canary()
        tokens,old_hash=long_probe(rt)
        try:
            cfg.long_prefill_token_threshold=threshold
            if rt._canary()!=before:raise Rejected("prefill precision")
            new_tokens,new_hash=long_probe(rt)
            if new_tokens!=tokens or new_hash!=(golden or old_hash):raise Rejected("long prefill precision")
            rt._health()
            rt._budget._verify()
            return old_hash
        except Exception as e:
            try:
                cfg.long_prefill_token_threshold=old
                if rt._canary()!=before or long_probe(rt)!=(tokens,old_hash):raise Rejected("prefill rollback")
                rt._health()
            except BaseException as error:rt.poison(error)
            raise Rejected(str(e)) from e
