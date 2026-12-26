import json,time,uuid,os
from .journal import Journal, canonical
from pathlib import Path
from vllm_ascend_hotreload.budget import Budget
from vllm_ascend_hotreload.runtime import Quarantined,Rejected
from .protocol import Code,Batch,Admission,BudgetChange,Rollback,Receipt,Resize,Remove
from vllm_ascend_hotreload.revision import encode,decode,affects_graph
from vllm_ascend_hotreload.physical import change
from vllm_ascend_hotreload import storage

from vllm_ascend_hotreload.rsi_sites import SITES,HOST,key_for
from vllm_ascend_hotreload.host_sites import Host,prefill
LEVEL={**SITES,"scheduler.prefill":"L4","scheduler.budget":"L4","scheduler.admission":"L4","kv.resize":"L4","kv.storage":"L4"}

def available_sites():
    return {k:v for k,v in LEVEL.items() if k!="kv.storage" or os.getenv("RSI_EXPERIMENTAL_STORAGE")=="1"}

def pairs(d):
    if isinstance(d,Code):return [(d.site,d.sha256)]
    if isinstance(d,Batch):return [(b.site,b.sha256) for b in d.changes]
    return []

class Problem(Exception):
    def __init__(self,http,code):
        self.http=http
        self.code=code

class Service:
    """Only the single engine owner may call this object."""
    def __init__(self,rt,model,approved,journal,source=None):
        self.rt=rt
        self.budget=Budget(rt)
        self.host=Host(rt)
        self.threshold=rt.s.scheduler_config.long_prefill_token_threshold
        self.model=model
        self.instance=uuid.uuid4().hex
        self.epoch=0
        self.stack=[]
        self.storage='bf16'
        self.allowed=frozenset(approved)
        self.source=source
        self.release=None
        self.graph_mode=rt.core.vllm_config.compilation_config.cudagraph_mode.name
        profile=dict(model=model,tp=rt.tp,graph_mode=self.graph_mode,graphs=list(rt.initial[0]["graphs"]),
                     blocks=self.budget.ceiling,tokens=self.budget.max_tokens,
                     max_len=rt.core.vllm_config.model_config.max_model_len,
                     block_size=rt.core.vllm_config.cache_config.block_size,
                     capacity=rt.capacity)
        self.journal=Journal(journal,profile,self.instance)
        self.db=self.journal.db
        try:
            if source:
                self.load_approvals(source.read())
            else:
                self.journal.accept_release(None)
            self.recover()
        except BaseException:
            self.db.close()
            raise

    def load_approvals(self, release):
        if release.model!=self.model or release.tp!=self.rt.tp:
            raise ValueError("wrong profile")
        for instance,rid,_ in self.journal.refs:
            op=json.loads(self.journal.get(rid,instance)[0])
            if op.get("site")=="scheduler.prefill" and op.get("profile") and (
                    not release.prefill or release.prefill.get(str(op["threshold"]))!=op["profile"]):
                raise Problem(409,"REQUIRED_FOR_ROLLBACK")
            if op.get("storage")=="e4m3" and (not release.precision or op.get("profile")!=release.precision["e4m3"]):
                raise Problem(409,"REQUIRED_FOR_ROLLBACK")
            if any((e["site"],e["sha256"]) not in release.approved for e in op.get("changes",[])):
                raise Problem(409,"REQUIRED_FOR_ROLLBACK")
            if "sha256" in op and (op["site"],op["sha256"]) not in release.approved:
                raise Problem(409,"REQUIRED_FOR_ROLLBACK")
        self.journal.accept_release(release)
        self.release=release
        self.allowed=release.approved

    def refresh(self,d):
        from cryptography.exceptions import InvalidSignature
        if d.instance!=self.instance:raise Problem(409,"INSTANCE_MISMATCH")
        if self.rt.quarantined:raise Problem(503,"QUARANTINED")
        if not self.source:raise Problem(403,"NO_TRUST_ROOT")
        try:
            release=self.source.read()
            if release.revision!=d.revision:raise Problem(409,"REVISION_MISMATCH")
            self.load_approvals(release)
        except (InvalidSignature,OSError,ValueError,TypeError,KeyError,RecursionError,SyntaxError,OverflowError):
            raise Problem(403,"INVALID_RELEASE")
        return dict(revision=release.revision,approved=len(self.allowed),epoch=self.epoch)

    def durable_state(self):
        return dict(storage=self.storage,host=dict(self.host.active),threshold=self.threshold,bindings=decode(self.rt.spec),active_limit=self.rt.limit,
                    tokens=self.budget.current[0],reserved_blocks=self.budget.current[1],
                    blocks=self.budget.s.kv_cache_config.num_blocks)

    def recover(self):
        # Recover from a pristine engine. Never send an interrupted request to a worker.
        j=self.journal
        if self.rt.version or self.rt.spec!=("base",1):
            raise RuntimeError("recovery requires a fresh engine")
        for d in j.active:
            if any(item not in self.allowed for item in pairs(d)):
                raise RuntimeError("required approval missing")
        for d in j.active:
            restored=d.model_copy(update={"instance":self.instance,"expected_epoch":self.epoch})
            site=self.plan(restored)["site"]
            self.execute(restored,site)
        if j.expected is not None and self.durable_state()!=j.expected:
            raise RuntimeError("restart state mismatch")
        self.epoch=j.epoch
        self.status()
        j.recovered()

    def status(self):
        workers=[]
        if not self.rt.quarantined:
            self.host.check()
            if self.threshold!=self.rt.s.scheduler_config.long_prefill_token_threshold:self.rt.poison("prefill drift")
        if not self.rt.quarantined:
            workers=[{k:v[k] for k in ("rank","epoch","key","calls","replays","graphs","rebuilds","ready","hits","capture_hits","segments")}
                     for v in self.rt.status()]
            try:self.budget._verify()
            except Exception as e:self.rt.poison(e)
        kv=[] if self.rt.quarantined else self.rt.rpc("kv_info")
        if any(x["storage"]!=self.storage for x in kv):self.rt.poison("storage drift")
        return dict(model=self.model,instance=self.instance,epoch=self.epoch,state=self.rt.state,graph_mode=self.graph_mode,
            storage=self.storage,e4m3_profile=self.release.precision["e4m3"] if "kv.storage" in available_sites() and self.release and self.release.precision else None,
            approval_revision=self.release.revision if self.release else None,
            restored_depth=len(self.journal.active),interrupted=self.journal.interrupted,
            workers=workers,host=dict(self.host.active),host_hits=dict(self.host.hits),threshold=self.threshold,bindings=decode(self.rt.spec),active=self.rt.spec,
            blocks=self.budget.s.kv_cache_config.num_blocks,max_blocks=self.budget.ceiling,
            kv=kv,active_limit=self.rt.limit,tokens=self.budget.current[0],
            reserved_blocks=self.budget.current[1],rollback_target=self.stack[-1][0] if self.stack else None)
    def lookup(self,rid,instance=None):
        row=self.journal.get(rid,instance)
        if not row:raise Problem(404,"UNKNOWN_REQUEST")
        return json.loads(row[1]) if row[1] else dict(code="UNKNOWN_OUTCOME")
    def plan(self,d):
        if d.model!=self.model:raise Problem(404,"UNKNOWN_MODEL")
        if d.instance!=self.instance:raise Problem(409,"INSTANCE_MISMATCH")
        if d.expected_epoch!=self.epoch:raise Problem(409,"STALE")
        if self.rt.quarantined:raise Problem(503,"QUARANTINED")
        if isinstance(d,Rollback):
            if not self.stack or d.target_request_id!=self.stack[-1][0]:raise Problem(409,"NOT_LATEST")
            site=self.stack[-1][1]
        elif isinstance(d,Remove):site=d.binding
        else:site=d.site
        if not isinstance(d,Rollback) and len(self.stack)>=32:raise Problem(409,"HISTORY_FULL")
        if any(item not in self.allowed for item in pairs(d)):raise Problem(403,"NOT_APPROVED")
        if isinstance(d,Batch) and len({v.site for v in d.changes})!=len(d.changes):
            raise Problem(422,"DUPLICATE_BINDING")
        if site=="bindings.apply":
            desired=self.next_spec(d,site)
            a,b=decode(self.rt.spec),decode(desired)
            changed={k.split(":")[0] for k in a.keys()|b.keys() if a.get(k)!=b.get(k)}
            if not changed and not isinstance(d,Rollback):raise Problem(409,"UNCHANGED")
            level=max(changed,default="L0")
        else:level=LEVEL[site]
        if isinstance(d,BudgetChange):
            b=self.budget
            low= self.rt.capacity if b.s.scheduler_config.enable_chunked_prefill else self.rt.core.vllm_config.model_config.max_model_len
            if d.reserved_blocks>min(b.free-b.minimum,b.free//2) or not low<=d.tokens<=b.max_tokens:
                raise Problem(422,"CAPACITY")
        graphs=self.rt.initial[0]["graphs"]
        if level!="L4" and graphs and self.rt.limit<max(graphs):
            raise Problem(409,"RESTORE_ADMISSION")
        if site=="kv.storage":
            if site not in available_sites():raise Problem(403,"EXPERIMENT_DISABLED")
            b=self.budget
            target=self.stack[-1][5] if isinstance(d,Rollback) else d.storage
            if target==self.storage:raise Problem(409,"UNCHANGED")
            if b.current!=(b.max_tokens,0) or self.rt.limit!=self.rt.capacity:
                raise Problem(409,"RESTORE_BUDGET")
            if target=="e4m3" and not isinstance(d,Rollback):
                if not self.release or not self.release.precision or d.profile!=self.release.precision["e4m3"]:
                    raise Problem(403,"PRECISION_APPROVAL_REQUIRED")
            elif not isinstance(d,Rollback) and d.profile is not None:
                raise Problem(422,"UNEXPECTED_PROFILE")
        if site=="kv.resize":
            if self.storage!="bf16":raise Problem(409,"RESTORE_BF16")
            b=self.budget
            n=self.stack[-1][3] if isinstance(d,Rollback) else d.blocks
            if b.held or self.rt.limit!=self.rt.capacity:raise Problem(409,"RESTORE_BUDGET")
            if not b.minimum+1<=n<=b.ceiling or n==b.s.kv_cache_config.num_blocks:
                raise Problem(422,"CAPACITY")
        if site in HOST and isinstance(d,Remove) and site not in self.host.active:
            raise Problem(409,"NOT_ACTIVE")
        if site not in HOST and isinstance(d,Remove):self.next_spec(d,site)
        if site=="scheduler.prefill" and not isinstance(d,Rollback):
            if d.profile and (not self.release or not self.release.prefill or self.release.prefill.get(str(d.threshold))!=d.profile):
                raise Problem(403,"PRECISION_APPROVAL_REQUIRED")
            if d.threshold and not 16<=d.threshold<=self.rt.core.vllm_config.model_config.max_model_len:
                raise Problem(422,"CAPACITY")
        graph=bool(site not in HOST and graphs and (site in ("kv.resize","kv.storage") or (level!="L4" and
            affects_graph(self.rt.spec,self.next_spec(d,site)))))
        effective="L2" if graph and level=="L1" else level
        return dict(site=site,level=level,effective_level=effective,
                    graph_rebuild_possible=graph,epoch=self.epoch)
    def next_spec(self,d,site):
        if isinstance(d,Rollback):return self.stack[-1][2]
        items=decode(self.rt.spec)
        if isinstance(d,Batch):
            items.update({key_for(x.site):x.sha256 for x in d.changes})
            return encode(items)
        kind=key_for(site)
        if isinstance(d,Remove):
            if kind not in items:raise Problem(409,"NOT_ACTIVE")
            del items[kind]
        else:items[kind]=d.sha256
        return encode(items)
    def execute(self,d,site):
        rt=self.rt
        before=rt.spec
        blocks=self.budget.s.kv_cache_config.num_blocks
        prior_limit=rt.limit
        prior_storage=self.storage
        prior_signature=None
        prior_host=self.host.active.get(site)
        prior_threshold=self.threshold
        if site=="kv.storage":
            target=self.stack[-1][5] if isinstance(d,Rollback) else d.storage
            golden=source_hash=None
            if "e4m3" in (self.storage,target):
                profile=self.release.precision
                source_hash=profile["e4m3" if self.storage=="e4m3" else "bf16"]
                golden=profile["e4m3" if target=="e4m3" else "bf16"]
            if isinstance(d,Rollback):golden=self.stack[-1][6]
            prior_signature,_=storage.change(rt,self.budget,target,golden=golden,source_hash=source_hash)
            self.storage=target
        elif site in HOST:
            target=self.stack[-1][7] if isinstance(d,Rollback) else None if isinstance(d,Remove) else d.sha256
            self.host.change(site,target)
        elif site=="scheduler.prefill":
            target=self.stack[-1][8] if isinstance(d,Rollback) else d.threshold
            prior_signature=prefill(rt,target,self.stack[-1][6] if isinstance(d,Rollback) else d.profile)
            self.threshold=target
        elif site=="kv.resize":
            change(rt,self.budget,self.stack[-1][3] if isinstance(d,Rollback) else d.blocks)
        elif site=="scheduler.budget":
            if isinstance(d,Rollback):self.budget.change(expected=self.budget.epoch,undo=True)
            else:self.budget.change(expected=self.budget.epoch,tokens=d.tokens,reserved=d.reserved_blocks)
        elif site=="scheduler.admission":
            self.budget.admission(self.stack[-1][4] if isinstance(d,Rollback) else d.active_limit)
        elif isinstance(d,Rollback):rt.undo(expected=rt.version)
        else:
            rt.update(expected=rt.version,spec=self.next_spec(d,site))
        if isinstance(d,Rollback):self.stack.pop()
        else:self.stack=(self.stack+[(d.request_id,site,before,blocks,prior_limit,prior_storage,prior_signature,prior_host,prior_threshold)])[-32:]
        self.epoch+=1

    def mutate(self,d):
        row=self.journal.get(d.request_id)
        if row:
            if canonical(d.model_dump())!=row[0]:raise Problem(409,"ID_CONFLICT")
            if not row[1]:raise Problem(503,"UNKNOWN_OUTCOME")
            return dict(json.loads(row[1]),replayed=True)
        site=self.plan(d)["site"]
        if any(ref[1]==d.request_id for ref in self.journal.refs):
            raise Problem(409,"ID_CONFLICT")
        self.status()
        try:self.journal.begin(d)
        except Exception as e:self.rt.poison(e)
        start=time.monotonic()
        try:
            self.execute(d,site)
            code="COMMITTED"
        except Rejected:
            code="REJECTED"
        except Quarantined:
            code="QUARANTINED"
        except Exception as e:self.rt.poison(e)
        result=Receipt(code=code,request_id=d.request_id,instance=self.instance,
            site=site,epoch=self.epoch,elapsed_ms=round(1000*(time.monotonic()-start),2))
        try:
            if code!="QUARANTINED":self.status()
            self.journal.finish(d,result,self.durable_state())
        except Exception as e:self.rt.poison(e)
        return result.model_dump()
    def chat(self,d):
        if d.model!=self.model:raise Problem(404,"UNKNOWN_MODEL")
        from vllm import SamplingParams
        rt=self.rt
        if rt.quarantined:raise Problem(503,"QUARANTINED")
        ids=rt._llm.get_tokenizer().apply_chat_template(
            [m.model_dump() for m in d.messages],tokenize=True,add_generation_prompt=True,
            enable_thinking=False,return_dict=False)
        if hasattr(ids,"input_ids"):ids=ids.input_ids
        if len(ids)+d.max_tokens>rt.core.vllm_config.model_config.max_model_len:raise Problem(422,"CONTEXT_LENGTH")
        p=SamplingParams(max_tokens=d.max_tokens,temperature=d.temperature)
        try:self.budget._verify()
        except Exception as e:rt.poison(e)
        ans=rt.generate([{"prompt_token_ids":ids}],p,use_tqdm=False)[0].outputs[0]
        try:self.budget._verify()
        except Exception as e:rt.poison(e)
        self.host.check()
        return dict(id="chatcmpl-"+uuid.uuid4().hex,object="chat.completion",model=self.model,
            created=int(time.time()),rsi_epoch=self.epoch,
            choices=[dict(index=0,message=dict(role="assistant",content=ans.text),finish_reason=ans.finish_reason)],
            usage=dict(prompt_tokens=len(ids),completion_tokens=len(ans.token_ids),total_tokens=len(ids)+len(ans.token_ids)))
