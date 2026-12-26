"""Regression tests for false positive certification. Input: original cert.jsonl."""
import sys,tempfile,json
from pathlib import Path
from benchmarks.audit_results import inspect

def run(file):
    original=file.read_text(encoding="utf8")
    report=inspect(file)
    assert report["matrix"]==24
    print("original accepted",report["matrix"])
    with tempfile.TemporaryDirectory() as tmp:
        copy=Path(tmp)/"cert.jsonl"
        for field,val in [("active",["base",1]),("calls",0),("rank",7),("replays",{}),("dirty",True),("ready",False)]:
            data=[json.loads(s) for s in original.splitlines()]
            r=next(r for r in data if r.get("event")=="matrix" and r["name"]=="L1")
            r["stats"][0][field]=val
            copy.write_text("".join(json.dumps(x)+"\n" for x in data))
            try:inspect(copy)
            except RuntimeError as e:print("rejected",field,str(e))
            else:raise AssertionError("unnoticed mutation: "+field)
if __name__=="__main__":run(Path(sys.argv[1]))
