import asyncio,hmac,json
from fastapi import FastAPI,Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from .protocol import Apply,Rollback,Chat,Receipt,Refresh
from .serving import Problem,available_sites
from vllm_ascend_hotreload.control import unique

def error(status,code):
    return JSONResponse({"error":{"code":code}},status_code=status)
def create_app(owner,admin,user):
    if min(len(user),len(admin))<32 or admin==user:raise ValueError("separate secrets required")
    app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None,redirect_slashes=False)
    @app.middleware("http")
    async def guard(req:Request,call_next):
        secret=user if req.url.path=="/v1/chat/completions" else admin
        auth=req.headers.getlist("authorization")
        if len(auth)!=1 or not hmac.compare_digest(auth[0].encode(),("Bearer "+secret).encode()):
            return error(401,"UNAUTHORIZED")
        if req.method=="POST":
            if req.headers.get("content-type","").split(";")[0].strip().lower()!="application/json":
                return error(415,"JSON_REQUIRED")
            if req.headers.get("transfer-encoding"):return error(400,"CONTENT_LENGTH_REQUIRED")
            length=req.headers.get("content-length","")
            if not length.isdecimal() or len(length)>5 or int(length)>16384:return error(413,"BODY_LIMIT")
            try:
                data=await asyncio.wait_for(req.body(),5)
                json.loads(data.decode(),object_pairs_hook=unique)
            except (ValueError,RecursionError,TimeoutError):return error(400,"INVALID_JSON")
        response=await call_next(req)
        response.headers["Cache-Control"]="no-store"
        return response
    @app.exception_handler(Problem)
    async def problem(req,exc):return error(exc.http,exc.code)
    @app.exception_handler(RequestValidationError)
    async def invalid(req,exc):return error(422,"INVALID_REQUEST")
    @app.get("/v1/rsi/status")
    async def status():return await owner.call("status")
    @app.get("/v1/rsi/sites")
    async def sites():return {"data":available_sites()}
    @app.get("/v1/rsi/jobs/{rid}")
    async def receipt(rid:str,instance:str|None=None):return await owner.call("lookup",rid,instance)
    @app.post("/v1/rsi/approvals/refresh")
    async def refresh(data:Refresh):return await owner.call("refresh",data)
    @app.post("/v1/rsi/plan")
    async def plan(data:Apply):return await owner.call("plan",data)
    async def action(d):
        r=await owner.call("mutate",d)
        return JSONResponse(r,status_code={"COMMITTED":200,"REJECTED":409,"QUARANTINED":503}[r["code"]])
    @app.post("/v1/rsi/apply",response_model=Receipt)
    async def apply(data:Apply):return await action(data)
    @app.post("/v1/rsi/rollback",response_model=Receipt)
    async def rollback(data:Rollback):return await action(data)
    @app.post("/v1/chat/completions")
    async def chat(data:Chat):return await owner.call("chat",data)
    return app
