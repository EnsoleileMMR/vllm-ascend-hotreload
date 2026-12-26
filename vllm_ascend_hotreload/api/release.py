"""Signed local deployments. Only a pinned verification key is needed on a server."""
import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from vllm_ascend_hotreload.rsi_sites import SITES
CONTRACT="ascend-rsi/1:qwen3-8b-bf16:dav-3510:gain-fp32-4096-v1"
DOMAIN=b"ascend-rsi/release/1\x00"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",",":"), allow_nan=False).encode()


def atomic(path, data):
    path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    if os.name=="posix":os.chmod(f.name,0o400)
    os.replace(f.name,path)
    if os.name=="posix":
        fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)


def bounded(path, limit):
    if path.is_symlink() or not path.is_file():
        raise ValueError("expected regular file")
    with path.open("rb") as f:
        data=f.read(limit+1)
    if not 1<=len(data)<=limit:
        raise ValueError("artifact size")
    return data


def package_id(site,data):
    kind=SITES[site]
    if kind=="L3":
        if data[:4]!=b"\x7fELF":raise ValueError("native package format")
        return hashlib.sha256(data).hexdigest()
    compile(data,"candidate","exec")
    return hashlib.sha256(kind.encode()+data).hexdigest()


def artifact_path(root,site,key):
    if not re.fullmatch("[0-9a-f]{64}",key):raise ValueError("artifact id")
    return root/"approved"/(key+(".so" if SITES[site]=="L3" else ".py"))


def limit(site):
    return 64*1024*1024 if SITES[site]=="L3" else 256*1024


def validate(doc):
    if set(doc)-{"precision","prefill"}!={"contract","model","tp","revision","approved"} or doc["contract"]!=CONTRACT:
        raise ValueError("release contract")
    if doc["model"]!="Qwen3-8B" or type(doc["tp"])!=int or doc["tp"] not in (1,2):
        raise ValueError("unvalidated profile")
    if type(doc["revision"])!=int or not 1<=doc["revision"]<2**63:
        raise ValueError("release number")
    if "precision" in doc:
        profile=doc["precision"]
        if (not isinstance(profile,dict) or set(profile)!={"bf16","e4m3"} or
            not all(re.fullmatch("[0-9a-f]{64}",x) for x in profile.values())):
            raise ValueError("precision profile")
    prefill=doc.get("prefill",{})
    if not isinstance(prefill,dict) or any(not isinstance(k,str) or k!=str(int(k)) or
        not 0<=int(k)<=1024 or not isinstance(v,str) or not re.fullmatch("[0-9a-f]{64}",v)
        for k,v in prefill.items()):raise ValueError("prefill reference")
    entries=doc["approved"]
    if not isinstance(entries,list) or len(entries)>384:raise ValueError("release size")
    native=set()
    python=set()
    seen=set()
    for item in entries:
        if type(item)!=list or len(item)!=2:raise ValueError("malformed approval")
        site,sha=item
        if site not in SITES or not re.fullmatch("[0-9a-f]{64}",sha) or (site,sha) in seen:
            raise ValueError("invalid approval")
        (native if SITES[site]=="L3" else python).add(sha)
        seen.add((site,sha))
    if len(native)>8 or len(python)>16:raise ValueError("version limit")


def publish(root, revision, tp, files, signer, precision=None, prefill=None):
    approved=[]
    for site,file in files:
        if SITES[site]=="L1" and Path(file).is_dir():
            from .link_triton import bundle
            data=bundle(file)
        else:
            data=bounded(Path(file),limit(site))
        key=package_id(site,data)
        atomic(artifact_path(root,site,key),data)
        approved.append([site,key])
    doc=dict(contract=CONTRACT,model="Qwen3-8B",revision=revision,tp=tp,approved=approved)
    if precision is not None:doc["precision"]=precision
    if prefill is not None:doc["prefill"]=prefill
    validate(doc)
    sig=signer.sign(DOMAIN+canonical(doc))
    atomic(root/"release.json",canonical({"manifest":doc,"signature":sig.hex()}))
    return approved


@dataclass(frozen=True)
class Release:
    revision:int
    model:str
    tp:int
    approved:frozenset
    digest:str
    precision:dict|None=None
    prefill:dict|None=None


class Source:
    def __init__(self,root,public):
        self.root=Path(root)
        self.key=Ed25519PublicKey.from_public_bytes(public)
    def read(self):
        raw=bounded(self.root/"release.json",64*1024)
        env=json.loads(raw)
        if set(env)!={"manifest","signature"} or canonical(env)!=raw:
            raise ValueError("noncanonical release")
        doc=env["manifest"]
        data=canonical(doc)
        self.key.verify(bytes.fromhex(env["signature"]),DOMAIN+data)
        validate(doc)
        for site,key in doc["approved"]:
            path=artifact_path(self.root,site,key)
            if package_id(site,bounded(path,limit(site)))!=key:
                raise ValueError("artifact digest")
        return Release(doc["revision"],doc["model"],doc["tp"],
                       frozenset(map(tuple,doc["approved"])),hashlib.sha256(data).hexdigest(),doc.get("precision"),doc.get("prefill"))


if __name__=="__main__":
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    cli=argparse.ArgumentParser(description="Build on a trusted offline signing machine")
    cli.add_argument("root",type=Path)
    cli.add_argument("--signing-key",required=True,type=Path)
    cli.add_argument("--revision",type=int,required=True)
    cli.add_argument("--tp",type=int,required=True)
    cli.add_argument("--file",nargs=2,action="append",default=[],metavar=("SITE","PATH"))
    cli.add_argument("--precision",type=Path,help="Reviewed BF16 and E4M3 canary hashes, for this deployment only")
    cli.add_argument("--prefill",type=Path,help="Reviewed threshold to long-probe hash map")
    args=cli.parse_args()
    if args.signing_key.resolve().is_relative_to(args.root.resolve()):
        cli.error("keep signing key outside release")
    signer=Ed25519PrivateKey.from_private_bytes(bounded(args.signing_key,32))
    print(json.dumps(publish(args.root,args.revision,args.tp,args.file,signer,
             json.loads(args.precision.read_text()) if args.precision else None,
             json.loads(args.prefill.read_text()) if args.prefill else None)))
