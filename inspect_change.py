"""Static preflight. No source execution. Pass source path relative to one repository."""
import ast,copy,json,sys
from pathlib import Path

def read_map(file):
    names={}
    tree=ast.parse(Path(file).read_bytes())
    def take(scope,path=""):
        for n in scope:
            if isinstance(n,ast.ClassDef):
                take(n.body,path+n.name+".")
            if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)):
                key=path+n.name
                if key in names:names[key]=None
                else:names[key]=copy.deepcopy(n)
                n.body=[ast.Pass()]
    take(tree.body)
    return names,ast.dump(tree)

def inspect_change(before,after,relative,report):
    path=relative.replace(chr(92),"/")
    if Path(path).suffix not in (".py",".pyi"):
        if path.startswith("csrc/") or path.endswith((".asc",".cu",".cpp",".h",".cc")):
            return {"review":"L3","decision":"要求原生 ABI、重新构建和图检查"}
        return {"review":"manual","decision":"核实配置、制品与运行时依赖"}
    old,x=read_map(before)
    new,y=read_map(after)
    structural=x!=y
    mapped={(a,b):c for a,b,c in report}
    changes=[]
    for name in sorted(set(old)|set(new)):
        a,b=old.get(name),new.get(name)
        if a and b and ast.dump(a)==ast.dump(b):continue
        site=mapped.get((path,name))
        flags=[]
        if not a or not b:flags.append("新增、删除或同名覆盖")
        if structural:flags.append("文件中存在函数体以外的改动")
        if a and b:
            if ast.dump(a.args)!=ast.dump(b.args):flags.append("形参或默认值变化")
            if [ast.dump(v) for v in a.decorator_list]!=[ast.dump(v) for v in b.decorator_list]:flags.append("装饰器变化")
            if any(isinstance(v,(ast.AsyncFunctionDef,ast.Global,ast.Nonlocal,ast.Yield,ast.YieldFrom,ast.Await)) for v in ast.walk(b)):
                flags.append("异步、生成器或外部绑定")
            if any(isinstance(v,(ast.ClassDef,ast.FunctionDef,ast.Lambda)) and v is not b for v in ast.walk(b)):
                flags.append("局部类、嵌套函数或闭包")
        node=b or a
        dec=" ".join(ast.unparse(v) for v in node.decorator_list) if node else ""
        if site:level="L2" if site.startswith(("layer","backbone.","model.")) else "L0"
        elif "triton." in dec:level="L1 + 图内 L2"
        elif "/distributed/" in path or path.endswith("/config/parallel.py"):level="L6 需核实拓扑"
        elif "/config/" in path or name.endswith("__init__"):level="L4 已注册字段或 L5"
        elif any(v in path for v in ("/worker/","/models/","/ops/","/compilation/","/attention/")) or name.endswith("forward"):level="L2 风险"
        else:level="L0 待确认"
        if not site:flags.append("未注册直接入口")
        changes.append(dict(name=name,site=site,level=level,risks=flags,
                  decision="人工审查" if flags else "仅可转为受审包装包，须再经过签名与实测"))
    return dict(path=path,structural=structural,changes=changes,
                review="检查模块级或结构变更" if structural else "检查改动体与实际调用图" if changes else "未发现 AST 差异")

def bindings():
    for file,cls,group,methods in [
        ("vllm/v1/core/sched/scheduler.py","Scheduler","scheduler","schedule add_request update_from_output"),
        ("vllm/v1/engine/llm_engine.py","LLMEngine","engine","step add_request"),
        ("vllm/v1/engine/input_processor.py","InputProcessor","input","process_inputs"),
        ("vllm/v1/engine/output_processor.py","OutputProcessor","output","process_outputs add_request"),
        ("vllm_ascend/worker/v2/model_runner.py","NPUModelRunner","runner","sample sample_tokens")]:
        for fn in methods.split():yield file,cls+"."+fn,group+"."+fn
    for cls,site in [("Qwen3MLP","layerN.mlp"),("Qwen3DecoderLayer","layerN.decoder"),
                     ("Qwen3Attention","layerN.attention"),("Qwen3Model","backbone.forward"),
                     ("Qwen3ForCausalLM","model.forward")]:
        yield "vllm/model_executor/models/qwen3.py",cls+".forward",site

if __name__=="__main__":
    if len(sys.argv)!=4:sys.exit("python inspect_change.py BEFORE AFTER REPO_RELATIVE_PATH")
    print(json.dumps(inspect_change(*sys.argv[1:],bindings()),ensure_ascii=False,indent=2))