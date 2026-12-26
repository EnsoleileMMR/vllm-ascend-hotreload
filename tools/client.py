"""Local CLI. Pass a JSON request on stdin, one invocation per command."""
import json,sys
from vllm_ascend_hotreload.control import send,unique,LIMIT
if __name__=="__main__":
    data=sys.stdin.buffer.read(LIMIT+1)
    if len(data)>LIMIT:raise SystemExit("request too large")
    reply=send(sys.argv[1],json.loads(data,object_pairs_hook=unique))
    print(json.dumps(reply,ensure_ascii=False))
    raise SystemExit(0 if reply["code"] in ("STATUS","COMMITTED") else 1)
