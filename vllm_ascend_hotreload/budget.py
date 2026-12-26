"""In-place L4: scheduler token budget and reversible logical KV reservations.
Does not release HBM, change cache dtype, clear prefixes, or mutate model capacity.
"""
from vllm_ascend_hotreload.runtime import Rejected
import math

class Budget:
    def __init__(self,rt):
        self.rt=rt
        self.s=rt.s
        self.pool=self.s.kv_cache_manager.block_pool
        self.ceiling=self.s.kv_cache_config.num_blocks
        self.max_tokens=self.s.max_num_scheduled_tokens
        self.free=self.pool.get_num_free_blocks()
        self.held=[]
        self.stack=[]
        self.epoch=0
        c=rt.core.vllm_config
        if c.cache_config.enable_prefix_caching or c.kv_transfer_config or self.pool.enable_caching:
            raise ValueError("needs a private unshared KV pool without prefix caching")
        self.minimum=math.ceil(c.model_config.max_model_len/c.cache_config.block_size)*rt.capacity
        self.current=(self.max_tokens,0)
        if getattr(rt,"_budget",None) is not None:raise ValueError("one owner")
        rt._budget=self
    def _set(self,tokens,reserved):
        delta=reserved-len(self.held)
        if delta>0:self.held.extend(self.pool.get_new_blocks(delta))
        if delta<0:
            self.pool.free_blocks(reversed(self.held[reserved:]))
            del self.held[reserved:]
        self.s.max_num_scheduled_tokens=tokens
        self.current=(tokens,reserved)
        self._verify()
    def _verify(self):
        if (self.pool.get_num_free_blocks()+len(self.held)!=self.free or
            self.s.max_num_scheduled_tokens!=self.current[0] or
            len(self.held)!=self.current[1] or any(x.ref_cnt!=1 for x in self.held)):
            raise Rejected("KV accounting drift")
    def change(self,*,expected,tokens=None,reserved=None,undo=False,wait=30):
        rt=self.rt
        if not rt.lock.acquire(timeout=wait):raise TimeoutError("busy")
        try:
            rt.ensure()
            if type(expected)!=int or expected!=self.epoch:raise Rejected("stale budget epoch")
            if rt._llm.llm_engine.has_unfinished_requests():raise Rejected("not drained")
            old=self.current
            if undo:
                if not self.stack or tokens!=None or reserved!=None:raise ValueError("invalid undo")
                tokens,reserved=self.stack[-1]
            if tokens is None:tokens=old[0]
            if reserved is None:reserved=old[1]
            min_tokens=rt.capacity if self.s.scheduler_config.enable_chunked_prefill else rt.core.vllm_config.model_config.max_model_len
            if type(tokens)!=int or not min_tokens<=tokens<=self.max_tokens:raise ValueError("token budget")
            if type(reserved)!=int or not 0<=reserved<=min(self.free-self.minimum,self.free//2):raise ValueError("KV reservation")
            self._verify()
            a=rt._canary()
            try:
                self._set(tokens,reserved)
                b=rt._canary()
                self._verify()
                if a!=b:raise Rejected("changed model answer")
                rt._check(rt.rpc("status"),rt.spec,rt.version,False)
            except BaseException:
                try:
                    self._set(*old)
                    if rt._canary()!=a:raise Rejected("rollback failed")
                    self._verify()
                except BaseException as e:rt.poison(e)
                raise
            if undo:self.stack.pop()
            else:self.stack=(self.stack+[old])[-32:]
            self.epoch+=1
            return self.epoch
        finally:rt.lock.release()

    def admission(self, limit):
        """Change only the owner-side scheduler; never rebind worker code for a limit."""
        rt=self.rt
        with rt.lock:
            rt.ensure()
            if (type(limit)!=int or not 1<=limit<=rt.capacity or
                    rt._llm.llm_engine.has_unfinished_requests()):
                raise Rejected("invalid admission or not drained")
            rt._health()
            self._verify()
            old=rt.limit
            rt.probe_limit=min(old,limit)
            try:
                before=rt._canary()
                try:
                    rt.limit=rt.s.max_num_active_reqs=limit
                    if rt._canary()!=before:raise Rejected("admission precision")
                    rt._health()
                    self._verify()
                except BaseException:
                    rt.limit=rt.s.max_num_active_reqs=old
                    try:
                        rt._health()
                        if rt._canary()!=before:raise Rejected("admission rollback")
                        self._verify()
                    except BaseException as e:rt.poison(e)
                    raise
            finally:
                rt.__dict__.pop("probe_limit",None)
