"""Offline source index. Read both supplied snapshots, never import their code."""
from pathlib import Path
import ast,sys,csv,json,hashlib,collections,html,warnings
warnings.simplefilter("ignore",SyntaxWarning)
warnings.simplefilter("ignore",DeprecationWarning)
roots=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve()
out.mkdir(parents=True,exist_ok=True)
rows=[]
hashes={}
errors=[]
from tools.inspect_change import bindings
maps={(file,fn):("L2" if site.startswith(("layer","model.","backbone.")) else "L0",site)
      for file,fn,site in bindings()}
files={}
def classify(p,fn="",dec="",nested=False):
    root=p.split("/")[0]
    if root not in ("vllm","vllm_ascend","csrc","rust"):return "—","","仓外运行路径或辅助材料，单独检查构建与测试"
    if root in ("csrc","rust") or p.endswith((".cu",".c",".cpp",".hpp",".h",".cuh",".asc",".cc",".so",".rs")):
        return "L3","","原生代码候选，需独立 ABI 与构建，图内另计 L2"
    if (p,fn) in maps:
        level,site=maps[p,fn]
        return level,site,"接口映射，核对运行实例与实测表"
    if "triton.jit" in dec or "triton.autotune" in dec or "triton.heuristics" in dec:
        return "L1","","追踪内联调用者与调优，图内叠加 L2"
    if not p.endswith((".py",".pyi")):return "—","","资源或构建输入，检查引用方"
    name=fn.split(".")[-1]
    if name in ("__init__","__new__","__del__","__init_subclass__") or "/model_loader/" in p or "/preload/" in p or "/snapshot/" in p:
        return "L5","","初始化、状态或生命周期，需查重建依赖"
    if "/distributed/" in p or p.endswith("/config/parallel.py") or "/parallel_state" in p:
        return "L6","","拓扑或通信相关，普通工具改动须另判"
    if "/config/" in p or p.endswith(("/envs.py","/ascend_config.py","/platform.py")) or "/plugins/" in p:
        return "L5","","启动期读取，除已注册 L4 字段外禁止直接改配置对象"
    if "kv_cache" in p or "block_pool" in p:
        return "L4","","涉及缓存状态，检查分配器与图引用，改函数体另判"
    if "triton" in p and not fn:return "L1","","目录线索，需区分启动器与内核"
    if ("/compilation/" in p or "/attention/" in p or "/model_executor/" in p or "/models/" in p
        or "/ops/" in p or "/kernels/" in p or "/worker/" in p or name.startswith("forward")):
        return "L2","","潜在图内或编译代码，需运行时确认调用路径"
    if "/patch/" in p or "/platforms/" in p or name.startswith(("register","init_","load_")):
        return "L5","","注册、补丁或初始化，旧对象可能已保存引用"
    return "L0","","仅是 Python 候选，须排除图、编译、闭包、别名和状态变更"
def emit(repo,p,typ,line="",fn="",dec="",sig="",risk=""):
    lv,site,msg=classify(p,fn,dec)
    if risk and not site and lv=="L0":msg="普通 L0 入口不可直接覆盖，需专门适配"
    rows.append([repo,p,typ,line,fn,lv,site,sig,dec,risk,msg])
class Walk(ast.NodeVisitor):
    def __init__(self):self.stack=[]
    def visit_ClassDef(self,n):
        self.stack.append((n.name,"class"))
        self.generic_visit(n)
        self.stack.pop()
    def visit_FunctionDef(self,n):
        fn=".".join([v[0] for v in self.stack]+[n.name])
        ds=" ".join("@"+ast.unparse(d).split("(")[0] for d in n.decorator_list)
        risk=[]
        if isinstance(n,ast.AsyncFunctionDef):risk.append("async")
        if any(t=="fn" for _,t in self.stack):risk.append("嵌套")
        if ds:risk.append("装饰器")
        if n.name.startswith("__"):risk.append("特殊方法")
        flags={type(a) for a in ast.walk(n)}
        if {ast.Yield,ast.YieldFrom}&flags:risk.append("生成器")
        if {ast.Global,ast.Nonlocal}&flags:risk.append("外部绑定")
        if self.stack and not any(t=="fn" for _,t in self.stack):kind="方法"
        else:kind="函数"
        args=n.args
        params=[a.arg for a in args.posonlyargs+args.args]
        if args.posonlyargs:params.insert(len(args.posonlyargs),"/")
        if args.vararg or args.kwonlyargs:params.append("*"+(args.vararg.arg if args.vararg else ""))
        params.extend(a.arg for a in args.kwonlyargs)
        if args.kwarg:params.append("**"+args.kwarg.arg)
        emit(repo,path,kind,f"{n.lineno}-{n.end_lineno}",fn,ds,", ".join(params)," ".join(risk))
        self.stack.append((n.name,"fn"))
        self.generic_visit(n)
        self.stack.pop()
    visit_AsyncFunctionDef=visit_FunctionDef
urls={}
for base in sorted(roots.glob("vllm*")):
    if not base.is_dir() or not any((base/m).is_dir() for m in ("vllm","vllm_ascend")):continue
    repo=base.name
    urls[repo]=base.as_uri()
    for f in sorted(base.rglob("*")):
        path=f.relative_to(base).as_posix()
        if {".git","__pycache__"}&set(f.relative_to(base).parts):continue
        if f.is_dir():
            emit(repo,path,"目录")
            continue
        if not f.is_file():continue
        emit(repo,path,"文件")
        if f.suffix not in (".py",".pyi"):continue
        try:
            data=f.read_bytes()
            hashes[repo+"/"+path]=hashlib.sha256(data).hexdigest()
            Walk().visit(ast.parse(data))
        except (ValueError,SyntaxError,UnicodeError,OSError) as e:errors.append([repo,path,str(e)])
heads="仓库 路径 类型 行号 限定名 建议排查层 绑定名 参数名 装饰器 静态风险 判定说明".split()
with (out/"coverage.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.writer(f)
    w.writerow(heads)
    w.writerows(rows)
stats={r:dict(collections.Counter(x[2] for x in rows if x[0]==r)) for r in urls}
report=dict(stats=stats,errors=errors,indexed_python=len(hashes),mapped=[x[4:7] for x in rows if x[6]])
(out/"source-report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
(out/"source-sha256.json").write_text(json.dumps(hashes,indent=1),encoding="utf8")
print(stats,len(hashes),len(errors),len(report["mapped"]))
data=json.dumps([urls,rows],ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")
template=Path(__file__).with_name("map.html").read_text(encoding="utf8")
(out/"coverage.html").write_text(template.replace("/*INDEX*/",data),encoding="utf8")