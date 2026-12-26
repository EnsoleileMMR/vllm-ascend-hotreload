"""Embedded vLLM coordinator. Own the LLM exclusively. No source-code RPC."""
import threading,time,uuid
from vllm_ascend_hotreload.revision import decode,identity

BASE=("base",1)
class Rejected(RuntimeError):pass
class Quarantined(RuntimeError):pass

def validate(spec,limit,capacity):
    if type(spec)==tuple and len(spec)==2 and spec[0]=="set":
        identity(spec)
        if type(limit)!=int or not 1<=limit<=capacity:raise ValueError("capacity")
        return
    if not (type(spec) is tuple and len(spec)==2 and type(spec[0])==str and
        ((spec[0] in ("L0","L1","L2") and isinstance(spec[1],str) and
          len(spec[1])==64 and all(c in "0123456789abcdef" for c in spec[1])) or
        type(spec[1])==int and (spec==BASE or
        (spec[0] in ("L0","L1","L2","L3") and spec[1] in (0,1,2))))):
        raise ValueError("unregistered version")
    if type(limit)!=int or not 1<=limit<=capacity:raise ValueError("outside reserved capacity")

def same_state(a,b):
    keys=("rank","pid","weights","kv","group","graphs")
    return len(a)==len(b) and all(y["ready"] and all(x[k]==y[k] for k in keys) for x,y in zip(a,b))

class Runtime:
    """Serial admission for synchronous LLM.generate; one code slot plus L4."""
    def __init__(self,llm,lab=False,timeout=120):
        self._llm=llm
        self.lab=lab
        self.lock=threading.Lock()
        self.timeout=timeout
        self.quarantined=False
        self.state="READY"
        self.version=0
        self.spec=BASE
        self.history=[]
        self.trace=[]
        self.core=llm.llm_engine.engine_core.engine_core
        self.s=self.core.scheduler
        c=self.core.vllm_config
        self.tp=c.parallel_config.tensor_parallel_size
        if c.parallel_config.pipeline_parallel_size!=1 or c.parallel_config.data_parallel_size!=1 or self.tp not in (1,2,4):
            raise ValueError("only single node pure TP")
        if c.lora_config or c.speculative_config or c.scheduler_config.async_scheduling:
            raise ValueError("disable LoRA, speculation and async scheduling")
        self.limit=self.capacity=self.s.max_num_active_reqs
        self.initial=self.rpc("status")
        self.active_key="base"
        self._health()
        if not all(v["epoch"]==0 and v["ready"] and not v["dirty"] and v["weights"][0] and v["kv"][0] for v in self.initial):
            raise Rejected("requires clean engine")
    def ensure(self):
        if self.quarantined or getattr(self._llm,"_quarantined",False):raise Quarantined("restart engine")
    def poison(self,reason):
        self.quarantined=self._llm._quarantined=True
        self.state="QUARANTINED"
        raise Quarantined(str(reason))
    def rpc(self,action,d=None):
        self.ensure()
        if __import__('os').environ.get('RSI_TRACE'):
            from vllm_ascend_hotreload.diagnostic import trace
            trace(action)
        cmd,args=("lab_action",("worker",action,d or {})) if self.lab else ("rsi_action",(action,d or {}))
        try:
            results=sorted(self._llm.collective_rpc(cmd,timeout=self.timeout,args=args),key=lambda x:x["rank"])
            if [x["rank"] for x in results]!=list(range(self.tp)):raise RuntimeError("missing rank")
        except BaseException as e:self.poison(e)
        if any(not x["ok"] for x in results):raise Rejected(str(results))
        return results
    def _health(self):
        try:
            snap=self.rpc("status")
            if not same_state(self.initial,snap) or self.s.max_num_active_reqs!=self.limit:
                raise Rejected("resource drift")
            if any(s["dirty"] or s.get("pending") or s["epoch"]!=self.version or
                   s["key"]!=self.active_key or tuple(s["active"])!=self.spec for s in snap):
                raise Rejected("worker divergence")
            return snap
        except BaseException as e:self.poison(e)
    def generate(self,*a,**kw):
        with self.lock:
            self.ensure()
            self._health()
            try:return self._llm.generate(*a,**kw)
            except ValueError as e:
                if self._llm.llm_engine.has_unfinished_requests():self.poison(e)
                self._health()
                raise
            except BaseException as e:self.poison(e)
    def status(self):
        with self.lock:return self._health()
    def _canary(self):
        sizes=sorted(set([1,2,4,8]+list(self.initial[0]["graphs"])))
        # When a reduced admission budget precludes a shape, do not claim that coverage.
        return tuple((n,self._probe(n)) for n in reversed(sizes) if n<=min(self.limit,getattr(self,"probe_limit",self.limit)))
    def _probe(self,n):
        from vllm import SamplingParams
        self.rpc("clear")
        try:self.rpc("begin_logits")
        except BaseException as e:self.poison(e)
        try:
            if __import__('os').environ.get('RSI_TRACE'):
                from vllm_ascend_hotreload.diagnostic import trace
                trace(f'generate {n}')
            results=self._llm.generate([{"prompt_token_ids":[101,201,301,401,501,601,701,801,901,1001,1101+i]} for i in range(n)],
                SamplingParams(max_tokens=5,temperature=0,ignore_eos=True,logprobs=3),use_tqdm=False)
        except BaseException as e:self.poison(e)
        try:digests=tuple(tuple(s["digests"]) for s in self.rpc("end_logits"))
        except BaseException as e:self.poison(e)
        stats=self.rpc("status")
        if any(s["graphs"] and not s["replays"].get(n) for s in stats):raise Rejected("missing replay")
        if any(tuple(s["active"])!=BASE and not s["calls"] for s in stats):raise Rejected("site not executed")
        for s in stats:
            if s["active"][0]=="set" and any(not s["hits"].get(k) for k in decode(s["active"])):
                raise Rejected("a binding did not execute")
            if s["graphs"] and s["active"][0]=="set" and any(
                    k.split(":")[0]!="L0" and not s["capture_hits"].get(k) for k in decode(s["active"])):
                raise Rejected("a graph binding did not run during recapture")
        if len(results)!=n or any(len(r.outputs[0].token_ids)!=5 for r in results):raise Rejected("incomplete canary")
        return digests,tuple(tuple((t,tuple(sorted((k,v.logprob) for k,v in lp.items()))) for t,lp in zip(o.token_ids,o.logprobs)) for o in (r.outputs[0] for r in results))
    def _check(self,snap,spec,epoch,dirty):
        if not same_state(self.initial,snap) or self.s.max_num_active_reqs!=self.limit:raise Rejected("resource drift")
        if len({r['key'] for r in snap})!=1:raise Rejected("mixed code")
        for r in snap:
            if tuple(r["active"])!=spec or r["epoch"]!=epoch or r["dirty"]!=dirty:raise Rejected("mixed state")
            if r["graphs"] and not r["replays"].get(1):raise Rejected("graph not replayed")
            if spec!=BASE and not r["calls"]:raise Rejected("no live calls")
    def update(self,*,expected,spec=None,active_limit=None,wait=30):
        return self._tx(expected,spec,active_limit,wait)
    def undo(self,*,expected,wait=30):
        return self._tx(expected,None,None,wait,undo=True)
    def _tx(self,expected,spec,limit,wait,undo=False,inject=None,oracle=None,pin=None):
        if (inject or oracle) and not self.lab:raise ValueError("test only")
        start=time.monotonic()
        if not self.lock.acquire(timeout=wait):raise TimeoutError("busy, no mutation")
        try:
            self.ensure()
            if type(expected)!=int or expected!=self.version:raise Rejected("stale epoch")
            if undo:
                if not self.history:raise Rejected("no prior revision")
                spec,limit,oracle=self.history[-1]
                oracle=None
            if spec is None:spec=self.spec
            if limit is None:limit=self.limit
            validate(spec,limit,self.capacity)
            if spec!=BASE and isinstance(spec[1],int) and spec[1]!=1 and not self.lab:raise Rejected("unapproved non-equivalent gain")
            if self._llm.llm_engine.has_unfinished_requests():
                raise Rejected("external mutation or active work")
            self._health()
            self.probe_limit=min(self.limit,limit)
            if spec!=self.spec and self.initial[0]["graphs"] and self.probe_limit<max(self.initial[0]["graphs"]):
                raise Rejected("restore admission capacity before changing graph code")
            old=self.spec,self.limit
            self.state="CHECKPOINT"
            try:
                baseline=self._canary()
                self._check(self.rpc("status"),self.spec,self.version,False)
            except BaseException as e:self.poison(e)
            data=dict(tx=uuid.uuid4().hex,epoch=self.version,spec=spec,pin=pin,**(inject or {}))
            ev=dict(tx=data["tx"],old=old,new=(spec,limit),epoch=self.version,stages={})
            self.trace.append(ev)
            del self.trace[:-256]
            def phase(action):
                self.state=action.upper()
                t=time.monotonic()
                try:return self.rpc(action,data)
                finally:ev['stages'][action]=time.monotonic()-t
            try:
                prepared=phase("prepare")
                if len({v["key"] for v in prepared})!=1:raise Rejected("different artifact hashes")
                proposed=prepared[0]["key"]
                if isinstance(spec[1],str) and proposed!=(identity(spec) if spec[0]=="set" else spec[1]):raise Rejected("digest mismatch")
                if pin and pin!=proposed:raise Rejected("different native artifact")
                phase("install")
                data["rebuilding"]=True
                phase("rebuild")
                self.limit=self.s.max_num_active_reqs=limit
                self.state="VALIDATE"
                candidate=self._canary()
                snapshot=self.rpc("status")
                self._check(snapshot,spec,self.version,True)
                if any(x["key"]!=proposed for x in snapshot):raise Rejected("unexpected binding")
                if candidate!=(baseline if oracle is None else oracle):raise Rejected("canary mismatch")
            except Quarantined:raise
            except BaseException as e:
                self.limit=self.s.max_num_active_reqs=old[1]
                try:
                    phase("abort")
                    self._health()
                    restored=self._canary()
                    self._check(self.rpc("status"),old[0],self.version,False)
                    if restored!=baseline:raise Rejected("rollback precision mismatch")
                except BaseException as failure:self.poison(failure)
                ev.update(result="rolled_back",reason=str(e),elapsed=time.monotonic()-start)
                raise Rejected(str(e)) from e
            try:
                committed=phase("commit")
                self._check(committed,spec,self.version+1,False)
                if any(x["key"]!=proposed or x.get("pending") for x in committed):raise Rejected("commit divergence")
                self.active_key=proposed
            except BaseException as e:self.poison(e)
            self.version+=1
            self.spec=spec
            if undo:self.history.pop()
            else:
                self.history.append((*old,baseline if self.lab else None))
                self.history=self.history[-32:]
            ev.update(result="committed",elapsed=time.monotonic()-start)
            return self.version
        finally:
            self.__dict__.pop("probe_limit",None)
            if not self.quarantined:self.state="READY"
            self.lock.release()
