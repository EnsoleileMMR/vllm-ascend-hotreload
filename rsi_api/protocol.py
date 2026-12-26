from typing import Annotated,Literal,Union
from pydantic import BaseModel,Field,ConfigDict
class Body(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True,frozen=True)
class Mutation(Body):
    model: str
    request_id: str=Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    instance: str=Field(pattern=r"^[a-f0-9]{32}$")
    expected_epoch: int=Field(ge=0)
class Code(Mutation):
    site: Literal["runner.sample","layer0.activation","layer0.mlp","output.native_gain"]
    sha256: str=Field(pattern=r"^[a-f0-9]{64}$")
class Admission(Mutation):
    site: Literal["scheduler.admission"]
    active_limit: int=Field(ge=1,le=8)
class BudgetChange(Mutation):
    site: Literal["scheduler.budget"]
    tokens: int=Field(ge=8,le=2048)
    reserved_blocks: int=Field(ge=0)
class Resize(Mutation):
    site: Literal["kv.resize"]
    blocks: int=Field(ge=1,le=100000)
class Remove(Mutation):
    site: Literal["bindings.remove"]
    binding: Literal["runner.sample","layer0.activation","layer0.mlp","output.native_gain"]
class Storage(Mutation):
    site: Literal["kv.storage"]
    storage: Literal["bf16","fp32","e4m3"]
    profile: str|None=Field(default=None,pattern=r"^[a-f0-9]{64}$")
Apply=Annotated[Union[Code,Admission,BudgetChange,Resize,Remove,Storage],Field(discriminator="site")]
class Rollback(Mutation):
    target_request_id: str=Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
class Message(Body):
    role: Literal["system","user","assistant"]
    content: str=Field(min_length=1,max_length=4096)
class Chat(Body):
    model: str
    messages: list[Message]=Field(min_length=1,max_length=16)
    max_tokens:int=Field(default=16,ge=1,le=128)
    temperature:float=Field(default=0.0,ge=0,le=2)
    stream:Literal[False]=False
class Receipt(Body):
    request_id:str
    instance:str
    code:str
    epoch:int
    replayed:bool=False
    site:str
    elapsed_ms:float

class Refresh(Body):
    instance: str=Field(pattern=r"^[a-f0-9]{32}$")
    revision: int=Field(ge=1,lt=2**63)
