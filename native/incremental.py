"""Build only changed providers in a pinned image, never from a request."""
import fcntl,hashlib,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
from importlib.metadata import version
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def build(dst,variant):
    if variant not in ("1","alt"):raise ValueError("production provider")
    src=Path(__file__).resolve().parent
    files=["scale.asc","module.cpp","build.sh"]
    inputs={p:digest(src/p) for p in files}
    inputs.update(variant=variant,image="aa3c8b28c555",python=sys.version,torch=version("torch"),
                  npu=version("torch-npu"),cann=os.path.realpath(os.environ["ASCEND_HOME_PATH"]))
    for cmd in ("bisheng","g++"):
        inputs[cmd]=subprocess.check_output([cmd,"--version"],text=True)
    token=hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()
    dst.mkdir(exist_ok=True,parents=True,mode=0o700)
    final=dst/token
    name="rsi_gain1"+("_alt" if variant=="alt" else "")+".so"
    with (dst/"build.lock").open("a") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        hit=final.exists()
        if not hit:
            with tempfile.TemporaryDirectory(dir=dst) as tmp:
                stage=Path(tmp)/"stage"
                stage.mkdir()
                for f in files:
                    shutil.copyfile(src/f,stage/f)
                    if digest(stage/f)!=inputs[f]:raise ValueError("build input drift")
                subprocess.run(["bash","build.sh",variant],cwd=stage,check=True)
                meta=dict(inputs=inputs,sha256=digest(stage/name))
                (stage/"manifest.json").write_text(json.dumps(meta,sort_keys=True))
                os.rename(stage,final)
        m=json.loads((final/"manifest.json").read_text())
        if m["inputs"]!=inputs or m["sha256"]!=digest(final/name):raise ValueError("cache drift")
        return dict(hit=hit,file=str(final/name),sha=m["sha256"],build=token)
if __name__=="__main__":
    for variant in sys.argv[2:]:print(json.dumps(build(Path(sys.argv[1]),variant)),flush=True)
