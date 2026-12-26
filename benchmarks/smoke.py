import json
def test(llm,out):
    from vllm import SamplingParams
    def go(cmd):
        x=llm.collective_rpc("lab_action",args=("worker",cmd,d))
        with open(out/"smoke.jsonl","a") as f:print(json.dumps([cmd,x]),file=f)
        return all(r["ok"] for r in x)
    for i,k in enumerate(["L2","L3","L1","L0"]):
        d={"epoch":0,"tx":str(i),"spec":[k,1],"rebuilding":True}
        go("status")
        if go("prepare") and go("install") and go("rebuild"):
            llm.generate(['test'],SamplingParams(max_tokens=4,temperature=0),use_tqdm=False)
            go("status")
        if not go("abort"):raise RuntimeError("rollback failed")
