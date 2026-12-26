import asyncio,os,queue,threading,concurrent.futures,socket,stat,json,sys
from pathlib import Path
from .api_router import create_app
from .journal import exclusive
from .supervisor import Progress
from .serving import Service,Problem
from vllm_ascend_hotreload.runtime import Quarantined

class Owner:
    def __init__(self,service,progress=None):
        self.progress=progress or Progress()
        self.service=service
        self.jobs=queue.Queue(16)
    async def call(self,op,*args):
        f=concurrent.futures.Future()
        try:self.jobs.put_nowait((f,op,args))
        except queue.Full:raise Problem(429,"BUSY")
        return await asyncio.shield(asyncio.wrap_future(f))
    def pump(self):
        try:f,op,args=self.jobs.get(timeout=.1)
        except queue.Empty:
            self.progress.mark('idle')
            return
        self.progress.mark(op)
        try:f.set_result(getattr(self.service,op)(*args))
        except Problem as e:f.set_exception(e)
        except Quarantined:f.set_exception(Problem(503,"QUARANTINED"))
        except ValueError as e:
            if op=="chat":f.set_exception(Problem(422,"INVALID_INPUT"))
            else:self.fail(f,e)
        except Exception as e:self.fail(f,e)
    def fail(self,f,e):
        try:self.service.rt.poison(e)
        except Quarantined:f.set_exception(Problem(503,"QUARANTINED"))

def private_root(root):
    meta=root.stat()
    if not root.is_dir() or root.is_symlink() or meta.st_uid!=os.getuid() or stat.S_IMODE(meta.st_mode)!=0o700:
        raise PermissionError("require private directory 0700")
    for name in ("config.json","admin.key","user.key","audit.db"):
        p=root/name
        if p.is_symlink() or (p.exists() and (not p.is_file() or p.stat().st_uid!=os.getuid()
            or (name.endswith(".key") and p.stat().st_mode & 0o077))):
            raise PermissionError(name)

def serve(rt,root,model,allowed,admin,user,ready=None):
    root.mkdir(mode=0o700,parents=True,exist_ok=True)
    private_root(root)
    with exclusive(root):
        _serve(rt,root,model,allowed,admin,user,ready)

def _serve(rt,root,model,allowed,admin,user,ready=None,source=None,progress=None):
    import uvicorn,signal
    path=root/"admin.sock"
    s=Service(rt,model,allowed,root/"audit.db",source)
    owner=Owner(s,progress)
    app=create_app(owner,admin,user)
    http=uvicorn.Server(uvicorn.Config(app,access_log=False,log_level="warning",
        proxy_headers=False,limit_concurrency=40,timeout_keep_alive=3,timeout_graceful_shutdown=30))
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as sock:
        sock.bind(str(path))
        os.chmod(path,0o600)
        sock.listen(32)
        t=threading.Thread(target=http.run,kwargs=dict(sockets=[sock]),daemon=True)
        def stop(*args):http.should_exit=True
        signal.signal(signal.SIGTERM,stop)
        signal.signal(signal.SIGINT,stop)
        t.start()
        announced=False
        try:
            while t.is_alive():
                if http.started and not announced:
                    announced=True
                    if ready:ready(path,stop)
                owner.pump()
                if rt.quarantined and source:
                    raise RuntimeError("quarantined engine requires replacement")
            if not announced:raise RuntimeError("server failed")
        finally:
            stop()
            t.join(5)
            s.db.close()
            path.unlink(missing_ok=True)
if __name__=="__main__":
    progress=Progress()
    from vllm_ascend_hotreload.product import open_runtime
    root=Path(sys.argv[1])
    private_root(root)
    from .release import Source,bounded
    public=Path(sys.argv[2])
    if public.resolve().is_relative_to(root.resolve()):
        raise PermissionError("trust key must be outside mutable deployment")
    source=Source(root,bounded(public,32))
    manifest=source.read()
    os.environ["RSI_SIGNED_ONLY"]="1"
    os.environ["RSI_STORE"]=str(root.resolve()/"approved")
    admin=(root/"admin.key").read_text().strip()
    user=(root/"user.key").read_text().strip()
    with exclusive(root):
        rt=open_runtime(tp=manifest.tp)
        try:_serve(rt,root,manifest.model,manifest.approved,admin,user,source=source,progress=progress)
        finally:rt._llm.llm_engine.engine_core.shutdown()
