from vllm_ascend_hotreload.warm import ResidentEngine
from vllm_ascend_hotreload.runtime import Rejected
from pathlib import Path
import sys,json
from benchmarks.integrity import inspect_weights
def run(path):
    engine=ResidentEngine()
    def note(**row):
        with (path/"warm.jsonl").open("a") as f:print(json.dumps(row),file=f)
    def weight():
        values=engine.rt._llm.collective_rpc(inspect_weights)[0]
        values.pop("tensors")
        note(weights=values)
        return values
    try:
        before=weight()
        for gen,n in ((1,512),(0,4096)):
            try:engine.restart(gen,n)
            except Rejected:note(rejected=[gen,n])
            else:raise AssertionError()
        for gen,n in enumerate((512,1024)):
            note(**engine.restart(gen,n))
            assert weight()==before
        note(passed=True)
    finally:engine.close()
if __name__=="__main__":run(Path(sys.argv[1]))
