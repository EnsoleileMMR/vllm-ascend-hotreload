import json,sys
from pathlib import Path
p=Path(sys.argv[1])
rows=list(map(json.loads,(p/"wire.jsonl").read_text().splitlines()))
done=json.loads((p/"done.json").read_text())
def check(condition):
    if not condition:raise ValueError("incomplete or inconsistent wire evidence")
check(len(rows)==29 and rows[0]["response"]["epoch"]==0)
for i in range(4):
    group=rows[1+i*7:8+i*7]
    check([x["response"]["code"] for x in group]==["INVALID_MESSAGE","NOT_APPROVED","COMMITTED","COMMITTED","ID_CONFLICT","STALE","COMMITTED"])
    a,retry,undo=[group[j]["response"] for j in (2,3,6)]
    check(a["active"][0]=="L"+str(i) and a["epoch"]==i*2+1 and not a["replayed"])
    check(group[2]["request"]==group[3]["request"] and retry==dict(a,replayed=True))
    check(undo["active"]==["base",1] and undo["epoch"]==i*2+2)
check(len(done["trace"])==8 and all(t["result"]=="committed" for t in done["trace"]))
check(all(x["ready"] and x["epoch"]==8 and not x["dirty"] for x in done["stats"]))
print("29 messages, 8 commits, 4 idempotent replies, final epoch 8")
