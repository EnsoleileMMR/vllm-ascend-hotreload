"""Embedded vLLM coordinator. Own the LLM exclusively. No source-code RPC."""
import threading,time,uuid

BASE=("base",1)
class Rejected(RuntimeError):pass
class Quarantined(RuntimeError):pass

def validate(spec,limit,capacity):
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
        cmd,args=("lab_action",("worker",action,d or {})) if self.lab else ("rsi_action",(action,d or {}))
        try:
            results=sorted(self._llm.collective_rpc(cmd,timeout=self.timeout,args=args),key=lambda x:x["rank"])
            if [x["rank"] for x in results]!=list(range(self.tp)):raise RuntimeError("missing rank")
        except BaseException as e:self.poison(e)
        if any(not x["ok"] for x in results):raise Rejected(str(results))
        return results
    def generate(self,*a,**kw):
        with self.lock:
            self.ensure()
            try:return self._llm.generate(*a,**kw)
            except BaseException as e:self.poison(e)
    def status(self):
        with self.lock:return self.rpc("status")
    def _canary(self):
        from vllm import SamplingParams
        self.rpc("clear")
        try:self.rpc("begin_logits")
        except BaseException as e:self.poison(e)
        try:
            results=self._llm.generate([{"prompt_token_ids":[101,201,301,401,501,601,701,801,901,1001,1101]}],
                SamplingParams(max_tokens=5,temperature=0,ignore_eos=True,logprobs=3),use_tqdm=False)
        except BaseException as e:self.poison(e)
        try:digests=tuple(tuple(s["digests"]) for s in self.rpc("end_logits"))
        except BaseException as e:self.poison(e)
        out=results[0].outputs[0]
        if len(out.token_ids)!=5:raise Rejected("incomplete canary")
        return digests,tuple((t,tuple(sorted((k,v.logprob) for k,v in lp.items()))) for t,lp in zip(out.token_ids,out.logprobs))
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
    def _tx(self,expected,spec,limit,wait,undo=False,inject=None,oracle=None):
        if (inject or oracle) and not self.lab:raise ValueError("test only")
        start=time.monotonic()
        if not self.lock.acquire(timeout=wait):raise TimeoutError("busy, no mutation")
        try:
            self.ensure()
            if type(expected)!=int or expected!=self.version:raise Rejected("stale epoch")
            if undo:
                if not self.history:raise Rejected("no prior revision")
                spec,limit,oracle=self.history[-1]
            if spec is None:spec=self.spec
            if limit is None:limit=self.limit
            validate(spec,limit,self.capacity)
            if spec!=BASE and isinstance(spec[1],int) and spec[1]!=1 and not self.lab:raise Rejected("unapproved non-equivalent gain")
            if self.s.max_num_active_reqs!=self.limit or self._llm.llm_engine.has_unfinished_requests():
                raise Rejected("external mutation or active work")
            old=self.spec,self.limit
            self.state="CHECKPOINT"
            baseline=self._canary()
            self._check(self.rpc("status"),self.spec,self.version,False)
            data=dict(tx=uuid.uuid4().hex,epoch=self.version,spec=spec,**(inject or {}))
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
                phase("install")
                data["rebuilding"]=True
                phase("rebuild")
                self.limit=self.s.max_num_active_reqs=limit
                self.state="VALIDATE"
                candidate=self._canary()
                self._check(self.rpc("status"),spec,self.version,True)
                if candidate!=(baseline if oracle is None else oracle):raise Rejected("canary mismatch")
            except Quarantined:raise
            except BaseException as e:
                self.limit=self.s.max_num_active_reqs=old[1]
                try:
                    phase("abort")
                    restored=self._canary()
                    self._check(self.rpc("status"),old[0],self.version,False)
                    if restored!=baseline:raise Rejected("rollback precision mismatch")
                except BaseException as failure:self.poison(failure)
                ev.update(result="rolled_back",reason=str(e),elapsed=time.monotonic()-start)
                raise Rejected(str(e)) from e
            try:
                self._check(phase("commit"),spec,self.version+1,False)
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
            if not self.quarantined:self.state="READY"
            self.lock.release()
