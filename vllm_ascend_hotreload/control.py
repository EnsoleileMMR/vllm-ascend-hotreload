"""Owner-only local management plane. One request per AF_UNIX connection."""
import json,os,re,socket,socketserver,threading,uuid,stat
from pathlib import Path
from vllm_ascend_hotreload.runtime import Rejected,Quarantined
SITES={"runner.sample":"L0","layer0.activation":"L1","layer0.mlp":"L2","output.native_gain":"L3"}
LIMIT=4096

def unique(items):
    result={}
    for k,v in items:
        if k in result:raise ValueError("duplicate field")
        result[k]=v
    return result

class Control:
    def __init__(self,rt,approved):
        self.rt=rt
        self.instance=uuid.uuid4().hex
        self.approved=frozenset(approved)
        self.receipts={}
        self.lock=threading.Lock()
    def handle(self,raw):
        try:
            if len(raw)>LIMIT:raise ValueError
            d=json.loads(raw,object_pairs_hook=unique)
            if type(d)!=dict or d.get("api")!="rsi/1":raise ValueError
            with self.lock:return self.process(d)
        except (TypeError,ValueError,KeyError,RecursionError):
            return {"code":"INVALID_MESSAGE"}
    def process(self,d):
        r=self.rt
        if d=={"api":"rsi/1","op":"status"}:
            return dict(code="STATUS",instance=self.instance,epoch=r.version,
                        state=r.state,active=r.spec)
        keys={"api","instance","op","id","expected_epoch","wait_ms"}
        op=d["op"]
        if op=="apply":keys.update(("site","sha256"))
        elif op!="undo":raise ValueError
        if set(d)!=keys or not re.fullmatch("[a-zA-Z0-9_-]{1,64}",d["id"]):raise ValueError
        if type(d["expected_epoch"])!=int or d["expected_epoch"]<0:raise ValueError
        if type(d["wait_ms"])!=int or not 0<=d["wait_ms"]<=30000:raise ValueError
        if d["instance"]!=self.instance:return {"code":"INSTANCE_MISMATCH"}
        rid=d["id"]
        if rid in self.receipts:
            request,response=self.receipts[rid]
            if request!=d:return {"code":"ID_CONFLICT"}
            return dict(response,replayed=True)
        spec=None
        pin=None
        if op=="apply":
            k=d["site"]
            level=SITES[k]
            pin=d["sha256"]
            if not re.fullmatch("[0-9a-f]{64}",pin):raise ValueError
            if (k,pin) not in self.approved:return {"code":"NOT_APPROVED"}
            spec=(level,1 if level=="L3" else pin)
        ans=dict(id=rid,instance=self.instance,op=op,replayed=False)
        try:
            v=r._tx(d["expected_epoch"],spec,None,d["wait_ms"]/1000,undo=op=="undo",pin=pin)
            ans.update(code="COMMITTED",epoch=v,active=r.spec)
        except TimeoutError:return dict(ans,code="BUSY")
        except Quarantined:ans.update(code="QUARANTINED")
        except Rejected:
            ans.update(code="STALE" if d["expected_epoch"]!=r.version else "REJECTED",epoch=r.version)
        if len(self.receipts)>=1024:self.receipts.pop(next(iter(self.receipts)))
        self.receipts[rid]=(d,ans)
        return ans

def server(control,path):
    """Run serve_forever from the engine owner thread, or bind the correct device in a dedicated thread."""
    path=Path(path)
    p=path.parent
    p.mkdir(mode=0o700,parents=True,exist_ok=True)
    info=p.stat()
    if p.is_symlink() or info.st_uid!=os.getuid() or stat.S_IMODE(info.st_mode)!=0o700:
        raise PermissionError("private socket directory required")
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            self.connection.settimeout(5)
            msg=self.rfile.readline(LIMIT+1)
            result=control.handle(msg) if msg.endswith(b"\n") else {"code":"INVALID_MESSAGE"}
            self.wfile.write(json.dumps(result).encode()+b"\n")
    class Server(socketserver.UnixStreamServer):
        def server_close(self):
            super().server_close()
            if getattr(self,"owned",False):
                self.owned=False
                path.unlink(missing_ok=True)
    srv=Server(str(path),Handler)
    srv.owned=True
    os.chmod(path,0o600)
    return srv

def send(path,msg,timeout=120):
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(str(path))
        s.sendall(json.dumps(msg).encode()+b"\n")
        return json.loads(s.makefile("rb").readline(8192))
