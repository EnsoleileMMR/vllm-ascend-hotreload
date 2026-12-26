"""Trusted local publisher. The process owner is responsible for reviewing code.
No network endpoints, no eval from control requests. Checksums are NOT signatures.
"""
import functools,hashlib,json,os,re,tempfile
from pathlib import Path
ROOT=Path(os.environ.get("RSI_STORE","/lab/approved"))
def digest(b):return hashlib.sha256(b).hexdigest()
def check_id(key):
    return type(key)==str and re.fullmatch(r"[0-9a-f]{64}",key) is not None

def publish(kind,path):
    if kind not in ("L0","L1","L2"):raise ValueError("not a Python package")
    data=Path(path).read_bytes()
    if not 1<=len(data)<=256*1024:raise ValueError("invalid length")
    compile(data,"candidate","exec")
    k=digest(kind.encode()+data)
    ROOT.mkdir(mode=0o700,parents=True,exist_ok=True)
    final=ROOT/(k+".py")
    with tempfile.NamedTemporaryFile(dir=ROOT,delete=False) as f:
        f.write(data);f.flush();os.fsync(f.fileno())
    os.chmod(f.name,0o400)
    os.replace(f.name,final)
    return k

@functools.lru_cache(maxsize=16)
def _resolve(kind,key):
    if not check_id(key):raise ValueError("bad digest")
    path=ROOT/(key+".py")
    if path.is_symlink() or not path.is_file():raise ValueError("unpublished")
    data=path.read_bytes()
    if digest(kind.encode()+data)!=key:raise ValueError("changed artifact")
    # Compile an immutable private copy so code and its inspectable source agree.
    temp=Path(tempfile.mkdtemp(prefix="rsi_approved_"))/(key+".py")
    temp.write_bytes(data)
    from vllm_ascend_hotreload.artifacts import load
    mod=load("rsi_mod_"+key,temp)
    if mod.ABI!=1 or mod.LEVEL!=kind or not callable(mod.invoke):raise ValueError("wrong site")
    return mod.invoke

def resolve(kind,key):
    if _resolve.cache_info().currsize>=16 and key not in _seen:raise RuntimeError("version cap reached; restart")
    impl=_resolve(kind,key)
    _seen.add(key)
    return key,impl
_seen=set()

if __name__=="__main__":
    import sys
    print(publish(*sys.argv[1:]))
