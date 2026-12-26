"""Cold TP / PP replacement on a dedicated local device set. Standalone process owner."""
import hashlib,json,os,socket,subprocess,sys,threading,time,signal
from pathlib import Path

def fingerprint(x):
    return hashlib.sha256(json.dumps(x,separators=(",",":"),sort_keys=True,allow_nan=False).encode()).hexdigest()

def rank_info(worker):
    from vllm.distributed import get_pp_group,get_tp_group
    import torch.distributed as dist
    return [dist.get_rank(),dist.get_world_size(),get_tp_group().world_size,get_pp_group().world_size]

def send(s,obj):
    s.sendall(json.dumps(obj,allow_nan=False).encode()+b"\n")

def receive(f):
    line=f.readline(1024*1024)
    if not line.endswith(b"\n"):raise RuntimeError("lost child or malformed reply")
    return json.loads(line)

def child(fd,tp,pp):
    from vllm_ascend_hotreload.product import create
    from vllm import SamplingParams
    sock=socket.socket(fileno=fd)
    inp=sock.makefile("rb")
    llm=create(tp,graph="EAGER",pp=pp)
    try:
        def generate(prompts,tokens):
            outputs=llm.generate([{"prompt_token_ids":p} for p in prompts],
                    SamplingParams(max_tokens=tokens,temperature=0,ignore_eos=True,logprobs=3),use_tqdm=False)
            result=[]
            for response in outputs:
                o=response.outputs[0]
                result.append([list(o.token_ids),[sorted((k,v.logprob) for k,v in row.items()) for row in o.logprobs]])
            return result
        ranks=sorted(llm.collective_rpc(rank_info,timeout=60))
        sample=generate([[101]+[201]*n+[301+n] for n in (1,13,126,511)],5)
        sample+=generate([[101,201,301],[111]*32],5)
        send(sock,dict(pid=os.getpid(),ranks=ranks,probe=sample,digest=fingerprint(sample)))
        while True:
            msg=receive(inp)
            if msg=={"stop":True}:break
            send(sock,generate(msg["prompts"],msg["tokens"]))
    finally:
        llm.llm_engine.engine_core.shutdown()
        inp.close()
        sock.close()

def check_layout(layout,count):
    if (type(layout)!=tuple or len(layout)!=2 or any(type(x)!=int or x not in (1,2,4) for x in layout)
        or layout[0]*layout[1]>count):raise ValueError("outside device set")

def verify(info,layout):
    tp,pp=layout
    if info["ranks"]!=[[i,tp*pp,tp,pp] for i in range(tp*pp)]:raise RuntimeError("rank mismatch")
    if (fingerprint(info["probe"])!=info["digest"] or len(info["probe"])!=6
        or any(len(ids)!=5 or len(scores)!=5 for ids,scores in info["probe"])):
        raise RuntimeError("incomplete or invalid precision probe")

class Child:
    def __init__(self,layout,devices,timeout=210):
        check_layout(layout,len(devices))
        tp,pp=layout
        self.sock,peer=socket.socketpair()
        self.sock.settimeout(timeout)
        self.reader=self.sock.makefile("rb")
        env={**os.environ,"ASCEND_RT_VISIBLE_DEVICES":",".join(devices[:tp*pp])}
        try:
            self.p=subprocess.Popen([sys.executable,"-B","-m","vllm_ascend_hotreload.topology",str(peer.fileno()),str(tp),str(pp)],
                env=env,pass_fds=[peer.fileno()],start_new_session=True)
        finally:peer.close()
        try:
            self.info=receive(self.reader)
            verify(self.info,layout)
            if self.info["pid"]!=self.p.pid:raise RuntimeError("unexpected child")
        except BaseException:
            self.close()
            raise
    def close(self):
        try:
            if self.p.poll() is None:
                try:send(self.sock,{"stop":True})
                except OSError:pass
                try:self.p.wait(timeout=35)
                except subprocess.TimeoutExpired:
                    os.killpg(self.p.pid,signal.SIGTERM)
                    try:self.p.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(self.p.pid,signal.SIGKILL)
                        self.p.wait(timeout=10)
        finally:
            self.reader.close()
            self.sock.close()

class Topology:
    """Caller provides independent, reviewed per-layout reference digests."""
    def __init__(self,layout,approved,*,allow_token_changes=False):
        self.devices=os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
        if not all(v.isdigit() for v in self.devices) or len(set(self.devices))!=len(self.devices):
            raise ValueError("invalid visible device list")
        self.approved=dict(approved)
        self.allow_token_changes=allow_token_changes is True
        self.generation=0
        self.lock=threading.Lock()
        self.layout=layout
        self.worker=self._boot(layout)
        self.state="READY"
    def _boot(self,layout):
        if layout not in self.approved:raise ValueError("no target baseline")
        worker=Child(layout,self.devices)
        if worker.info["digest"]!=self.approved[layout]:
            worker.close()
            raise RuntimeError("target precision mismatch")
        return worker
    def generate(self,prompts,tokens=5):
        if (not isinstance(prompts,list) or not 1<=len(prompts)<=8 or type(tokens)!=int or not 1<=tokens<=128
            or any(not isinstance(p,list) or not 1<=len(p)<=1024-tokens
                   or any(type(x)!=int or not 0<=x<151936 for x in p) for p in prompts)):
            raise ValueError("prompt contract")
        if not self.lock.acquire(blocking=False):raise RuntimeError("draining")
        try:
            if self.state!="READY":raise RuntimeError(self.state)
            try:
                send(self.worker.sock,dict(prompts=prompts,tokens=tokens))
                return receive(self.worker.reader)
            except BaseException:
                self.state="QUARANTINED"
                raise
        finally:self.lock.release()
    def change(self,expected,target):
        check_layout(target,len(self.devices))
        with self.lock:
            if self.state!="READY" or type(expected)!=int or expected!=self.generation:raise ValueError("stale or unhealthy")
            if target==self.layout or target not in self.approved:raise ValueError("unchanged or no baseline")
            start=time.monotonic()
            self.state="DRAINING"
            try:
                self.worker.close()
                previous=self.worker.info
                self.worker=self._boot(target)
                if not self.allow_token_changes and [v[0] for v in previous["probe"]]!=[v[0] for v in self.worker.info["probe"]]:
                    self.worker.close()
                    raise RuntimeError("changed greedy tokens, restored original topology required")
            except BaseException:
                self.state="QUARANTINED"
                self.worker=self._boot(self.layout)
                self.state="READY"
                raise
            self.layout=target
            self.generation+=1
            self.state="READY"
            return dict(generation=self.generation,elapsed=time.monotonic()-start,**self.worker.info)
    def close(self):
        with self.lock:
            self.state="CLOSED"
            self.worker.close()
if __name__=="__main__":child(*map(int,sys.argv[1:]))
