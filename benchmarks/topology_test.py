"""Independent cold reference first. Lab only, no external listener."""
import os,sys,json
from pathlib import Path
from vllm_ascend_hotreload.topology import Child,Topology
def run(root):
    def note(**row):
        with (root/"topology.jsonl").open("a") as f:print(json.dumps(row),file=f)
    devices=os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
    start=(1,1)
    target=(1,2) if os.getenv("TEST_PP")=="1" else (2,1)
    baselines={}
    for layout in (start,target):
        child=Child(layout,devices)
        try:
            note(reference=list(layout),**child.info)
            baselines[layout]=child.info["digest"]
        finally:child.close()
    engine=Topology(start,baselines,allow_token_changes=True)
    try:
        p=[[101,201,301],[111]*32]
        answer=engine.generate(p)
        note(initial=engine.worker.info,sample=answer)
        for i,layout in enumerate((target,start)):
            info=engine.change(i,layout)
            result=engine.generate(p)
            assert result==info["probe"][-2:]
            note(target=layout,info=info,sample=result,token_change=[v[0] for v in answer]!=[v[0] for v in result])
        assert result==answer
        note(passed=True)
    finally:engine.close()
if __name__=="__main__":run(Path(sys.argv[1]))
