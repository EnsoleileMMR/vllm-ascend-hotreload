"""Offline source bundling for explicitly reviewed, single-directory Triton kernels.

Relative imports must be unaliased module-level 'from .module import symbol'.
Only plain functions, approved imports and the entry's constant ABI declaration
are allowed. This is dependency hygiene, not a sandbox for untrusted code.
"""
import ast
import hashlib
from pathlib import Path


def bundle(directory):
    root=Path(directory)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("bundle must be a directory")
    chunks=[]
    seen={}
    visiting=set()
    owners={}
    imports=set()
    total=0

    def read(name):
        nonlocal total
        if not name.isidentifier() or name.startswith("_"):
            raise ValueError("expected a simple local module")
        if name in visiting:raise ValueError("cyclic dependency")
        if name in seen:return seen[name]
        if len(visiting)+len(seen)>=16:raise ValueError("bundle module limit")
        visiting.add(name)
        path=root/(name+".py")
        if path.is_symlink() or not path.is_file() or path.stat().st_size>262144:
            raise ValueError("missing, linked or oversized dependency")
        raw=path.read_bytes()
        total+=len(raw)
        if total>262144:raise ValueError("bundle too large")
        tree=ast.parse(raw.decode("utf8"),filename=name+".py")
        functions=set()
        local=[]
        for node in tree.body:
            if isinstance(node,ast.Import):
                code=ast.unparse(node)
                if code not in ("import triton","import torch","import triton.language as tl","import math"):
                    raise ValueError("unsupported module import")
                imports.add(code)
            elif isinstance(node,ast.ImportFrom):
                if node.level!=1 or not node.module:raise ValueError("relative imports only")
                available=read(node.module)
                for item in node.names:
                    if item.asname or item.name not in available:
                        raise ValueError("missing or aliased function")
            elif isinstance(node,ast.FunctionDef):
                if node.name in owners or node.name in ("triton","torch","tl","math","ABI","LEVEL"):
                    raise ValueError("ambiguous global name")
                if any(isinstance(x,(ast.Import,ast.ImportFrom,ast.Global,ast.Nonlocal)) for x in ast.walk(node)):
                    raise ValueError("dynamic scope or local imports")
                owners[node.name]=name
                functions.add(node.name)
                local.append(ast.unparse(node))
            elif isinstance(node,ast.Assign) and name=="entry":
                names=[x.id for x in ast.walk(node) if isinstance(x,ast.Name)]
                if not names or not set(names)<={"ABI","LEVEL"}:raise ValueError("global assignment")
                ast.literal_eval(node.value)
                local.append(ast.unparse(node))
            elif not (isinstance(node,ast.Expr) and isinstance(node.value,ast.Constant)
                      and isinstance(node.value.value,str)):
                raise ValueError("unsupported top-level statement")
        chunks.append("# "+name+".py sha256="+hashlib.sha256(raw).hexdigest())
        chunks.extend(local)
        visiting.remove(name)
        seen[name]=functions
        return functions

    if "invoke" not in read("entry"):raise ValueError("entry.invoke missing")
    source=("\n\n".join(sorted(imports)+chunks)+"\n").encode()
    if len(source)>262144:raise ValueError("output too large")
    compile(source,"rsi_triton","exec")
    return source
