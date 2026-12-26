"""Export the release-site allowlist and its object path. No service imports."""
import csv
from pathlib import Path
from tools.inspect_change import bindings
from vllm_ascend_hotreload.rsi_sites import SITES,HOST,LAYER,key_for

def rows():
    direct={s:(p,f) for p,f,s in bindings()}
    for site,level in sorted(SITES.items(),key=lambda x:(x[1],x[0])):
        path,fn=direct.get(site,("",""))
        if site in HOST:
            actual=HOST[site]+"."+site.split(".")[1]
            kind="同步只读包装，原调用执行一次"
        elif site.startswith("runner."):
            actual=site
            kind="每个 Worker 独立采样绑定"
        elif site.startswith("layer"):
            layer,end=site.split(".")
            i=layer[5:]
            sub=LAYER[end][1]
            actual=f"model.model.layers[{i}]"+("."+sub if sub else "")+".forward"
            path,fn=direct.get("layerN."+end,("",""))
            kind="forward 替换或包装"
            if end=="activation":
                path="vllm_ascend/ops/activation.py"
                fn="AscendSiluAndMul（实例分派，具体以运行时为准）"
                kind="替换激活为 JIT 包，图内重捕"
            if end in ("input_norm","post_norm"):
                path="vllm_ascend/ops/layernorm.py"
                fn="AscendRMSNorm（实例分派，具体以运行时为准）"
            if end=="native_gain":
                actual+=" → output"
                path="native/module.cpp + native/scale.asc"
                fn="apply → enqueue_gain"
                kind="同一原生投影 ABI"
        else:
            actual="model.model.forward" if site=="backbone.forward" else "model.forward"
            kind="forward 替换或包装"
            if site=="output.native_gain":
                actual+=" → output"
                path="native/module.cpp + native/scale.asc"
                fn="apply → enqueue_gain"
                kind="同一原生投影 ABI"
        yield (level,site,path,fn,actual,site if site in HOST else key_for(site),kind,
               "final2 / host_hits" if site in HOST else "piece1、all1、all2 / hits")
    for name,field,scope in [
        ("scheduler.admission","max_num_active_reqs","1～8"),
        ("scheduler.budget","max_num_scheduled_tokens","8～2048，含可选逻辑块预留"),
        ("scheduler.prefill","long_prefill_token_threshold","0 或 16～1024，分块精度门禁"),
        ("kv.resize","num_blocks","私有 BF16 物理块池，启动上限内")]:
        yield ("L4",name,"vllm_ascend_hotreload/physical.py" if name=="kv.resize" else "vllm/v1/core/sched/scheduler.py",
               field,"Scheduler / Worker" if name=="kv.resize" else "Scheduler",name,scope,
               "final2" if name in ("kv.resize","scheduler.prefill") else "api1")
    yield ("L4","kv.storage","vllm_ascend_hotreload/storage.py","change","Worker","kv.storage","保留实验，默认关闭","本轮不验收")
    yield ("L5","ResidentEngine.restart","vllm_ascend_hotreload/warm.py","restart","独立引擎","无 HTTP 绑定","TP1 同进程驻卡重挂","warm3")
    yield ("L6","Topology.change","vllm_ascend_hotreload/topology.py","change","独立进程管理器","无 HTTP 绑定","单机 TP 或 PP 冷切换","tp6、ppchange")

if __name__=="__main__":
    with (Path(__file__).resolve().parents[1]/"docs"/"bindings.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["级别","站点或方法","源码定位","函数或对象","绑定对象","状态键","适用范围","示例证据"])
        w.writerows(rows())