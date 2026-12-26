"""Check each tensor parallel configuration against its own independent reference."""
from pathlib import Path
import sys,json,hashlib

def check(root):
    data=[]
    report={}
    for suffix in ("","2"):
        ref=root/("cold"+suffix)/"cold.json"
        hot=root/("phys"+suffix)/"physical.jsonl"
        c=json.loads(ref.read_text())
        d=hashlib.sha256(json.dumps(c["samples"]).encode()).hexdigest()
        if d!=c["scores"] or len(c["samples"])!=8 or any(len(t)!=8 or len(rows)!=8 for t,rows in c["samples"]):
            raise RuntimeError("reference corrupt")
        rows=[json.loads(x) for x in hot.read_text().splitlines()]
        if not rows[-1].get("complete") or [x["scores"] for x in rows if "scores" in x]!=[d]*4:
            raise RuntimeError("cold mismatch "+str(ref))
        data.append(c["samples"])
        report["tp"+(suffix or "1")]=dict(scores=d,file_sha256=hashlib.sha256(ref.read_bytes()).hexdigest())
    pairs=list(zip(*data))
    report["cross_tp_token_matches"]=sum(a[0]==b[0] for a,b in pairs)
    report["cross_tp_probability_matches"]=sum(a[1]==b[1] for a,b in pairs)
    return report

if __name__=="__main__":print(json.dumps(check(Path(sys.argv[1]))))
