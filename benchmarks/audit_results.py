"""Read the JSONL without importing torch/vLLM. Exit nonzero for missing evidence."""
import sys,json,statistics
from pathlib import Path
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def inspect(path):
    require(path.name in ('integrity.jsonl','bench.jsonl','stress.jsonl','cert.jsonl','dynamic.jsonl'),"unknown record type")
    rows=[json.loads(x) for x in path.read_text(encoding="utf8").splitlines()]
    def get(name):return [r for r in rows if r.get('event')==name]
    details={}
    if path.name=='stress.jsonl':
        cycles=[r for r in rows if 'cycle' in r]
        ranks=len(cycles[0]["stats"])
        n=50 if ranks==1 else 5
        require(rows[-1].get('complete') and rows[0]['inflight']=='blocked' and len(rows[0]['tokens'])==128,"inflight/completion")
        require([r["cycle"] for r in cycles]==list(range(n)),"cycles")
        for row in cycles:
            require(all(t["result"]=="committed" for t in row["times"]),"transaction")
            require(all(s["active"]==["base",1] for s in row["stats"]),"undo")
        details["cycles"]=n
        details["ms_median"]={k:[round(statistics.median(r["times"][j]["elapsed"] for r in cycles if r["kind"]==k)*1000,3) for j in (0,1)] for k in ["L0","L1","L2","L3"]}
        details["range"]=[{k:[min(a),max(a),a[-1]-a[0]] for k in ('rss_kb','fds','alloc','reserved','peak') for a in [[r["stats"][i][k] for r in cycles]]} for i in range(ranks)]
    else:
        require(rows[-1].get('event')=='complete',"incomplete")
    if path.name=='integrity.jsonl':
        a=get('start')[0]['weights']
        z=get('end')[0]['weights']
        require(a==z and a["bytes"]>0 and a["count"]==len(a["tensors"]),"weight drift")
        require(rows[-1]["restored"] and len(get("lengths"))==6,"length coverage")
        details["weights"]=[a["count"],a["bytes"],a["hash"]]
        details["equal"]=[r["kind"] for r in get("equal") if r["tokens"] and r["top"]]
        require(len(details["equal"])==4,"length precision mismatch")
    if path.name=='bench.jsonl':
        samples=get("sample")
        base=samples[0]
        require(base['name']=='base' and base['logits'] and any(base['logits']),"baseline")
        for row in samples:
            label=row["name"]
            if label in ("L0","L1","L2","L3"):
                require(all(s["active"]==[label,1] and s["calls"]>0 for s in row["stats"]),"wrong or inactive candidate")
            if row["n"]==1:
                require(all(row[k]==base[k] for k in ('logits','tokens','top')),row["name"])
        for level in ('L0','L1','L2','L3'):
            require({level,level+'_undo',level+'_after_reject'}<={r["name"] for r in samples},level)
        errors=get("rejection")
        require(sum(x['why']=='canary mismatch' for x in errors)==4,'negative controls')
        for e in ('prepare rejection','install rejection'):
            require(any(e in x["why"] for x in errors),e)
        if len(base["stats"])==1 and base["stats"][0]["graphs"]:
            require(any('injected capture failure' in x['why'] for x in errors),"interrupted capture")
        require([max(x["counts"]) for x in get("admission")]==[6,2,6],"L4")
        require(get("invalid_rejected")[0]["total"]==6,"validation")
        require(get("guards")[0]["checks"]==[72]*len(base["stats"]),"guard tests")
        details.update(rejections=len(errors),samples=len(samples),guards=get("guards")[0]["checks"])
    if path.name=="cert.jsonl":
        b=get("budget")
        require(len(b)==3 and b[0]["free"]==b[2]["free"]==b[1]["free"]+64,"KV")
        require(max(b[1]["counts"])<=128 and max(b[0]["counts"])>128,"token limit")
        details["budget_tokens_equal"]=all(x["tokens"]==b[0]["tokens"] for x in b)
        require(details["budget_tokens_equal"],"budget altered output")
        matrix=get("matrix")
        for n in [1,2,4,8]:
            group=[r for r in matrix if r['n']==n]
            require({r["name"] for r in group}>={"baseline","L0","L1","L2","L3"},"missing matrix cells")
            require(all(r["tokens"]==group[0]["tokens"] and r["logits"]==group[0]["logits"] and any(r["logits"]) for r in group),"precision drift")
            for row in group:
                label=row["name"]
                target=label if label in ("L0","L1","L2","L3") else "base"
                require(all(s["active"]==[target,1] and (target=="base" or s["calls"]>0) for s in row["stats"]),"wrong site or no calls")
                require(all(s["replays"].get(str(n),0)>0 for s in row["stats"]),"missed graph")
        require(len(get("latency"))==6,"latency coverage")
        details["matrix"]=len(matrix)
        details["warm_ms"]=[(r["name"],round(statistics.median(r["seconds"][1:])*1000,2)) for r in get("latency")]
    if path.name=="dynamic.jsonl":
        for row in get("candidate"):
            target={"sampler":"L0","mlp":"L2","triton":"L1","fused":"L1"}[row["name"]]
            require(all(s["active"]==[target,s["key"]] and s["calls"]>0 for s in row["stats"]),"inactive package")
        details['accepted']=[r["name"] for r in get("candidate")]
        details['rejected']=[r["name"] for r in get("reject")]
        require({'sampler','triton','mlp','fused'}<=set(details['accepted']),"dynamic")
        require({'bad_helper','bad_forward'}<=set(details['rejected']),"failed to reject")
        require(all(r['tokens']==get("reference")[0]["tokens"] for r in get("candidate")),"answer drift")
    snapshots=[r["stats"] for r in rows if "stats" in r]
    require(bool(snapshots),"missing observations")
    for row in snapshots:
        require([s["rank"] for s in row]==list(range(len(row))) and len({(s["key"],tuple(s["active"])) for s in row})==1,"inconsistent ranks")
        require(len(row)==len(snapshots[0]) and len({s["epoch"] for s in row})==1,"rank divergence")
        for x,y in zip(snapshots[0],row):
            require(y["ready"] and not y["dirty"] and all(x[k]==y[k] for k in ["pid","rank","weights","kv","group","graphs"]),"resource drift")
    return details
if __name__=="__main__":
    fail=False
    for arg in sys.argv[1:]:
        try:print(arg,json.dumps(inspect(Path(arg))))
        except Exception as e:print("FAIL",arg,repr(e));fail=True
    sys.exit(int(fail or len(sys.argv)<2))
