"""Immutable startup sources, effective publication overlays, and deployment locks."""
from hashlib import sha256
from pathlib import Path, PurePosixPath
import os
import platform
import stat
import sys

from .protocol import require
from ..rollback.store import checksum, LIMIT
from ..managed.checkout import PACKAGES, _locate
from ..managed.planner import digest
from ..managed.restart import File, Snapshot, _baseline

FLAGS = ("ASCEND_HOTRELOAD_IMAGE_DIGEST", "VLLM_ATTENTION_BACKEND", "VLLM_USE_V2_MODEL_RUNNER",
         "VLLM_ASCEND_ENABLE_FLASHCOMM1", "ASCEND_LAUNCH_BLOCKING", "HCCL_OP_EXPANSION_MODE",
         "ASCEND_HOTRELOAD_RUNTIME_PROFILE", "VLLM_ENABLE_V1_MULTIPROCESSING")


def package_roots():
    """Only an explicit checkpoint operation requests these Worker origins."""
    roots = {}
    for pkg in PACKAGES:
        module = sys.modules.get(pkg)
        path = vars(module).get("__file__") if module is not None else None
        if path:
            roots[pkg] = str(Path(path).resolve(strict=True).parent)
    return roots


def rank_environment():
    import torch
    device = getattr(getattr(torch, "npu", None), "get_device_name", None)
    try:
        product = str(device()) if callable(device) else None
    except (RuntimeError, TypeError):
        product = None
    return dict(packages=package_roots(), product=product)


def safe_name(path):
    rel = PurePosixPath(path.removeprefix("src/"))
    require(str(rel) == path.removeprefix("src/") and len(rel.parts) >= 2 and rel.parts[0] in PACKAGES
            and rel.suffix == ".py" and rel.stem.isidentifier() and all(p.isidentifier() for p in rel.parts[:-1]),
            "invalid package file", "UNTRUSTED_SOURCE")
    return rel


def runtime(c, graph):
    from ..contracts.deployment import model_key, _versions
    config = c.client.vllm_config
    model = config.model_config
    compilation = getattr(config, "compilation_config", None)
    options = ("mode", "cudagraph_mode", "cudagraph_capture_sizes", "max_cudagraph_capture_size",
               "cudagraph_num_of_warmups", "use_inductor", "use_cudagraph", "backend", "splitting_ops")
    model_fields = ("model", "tokenizer", "revision", "code_revision", "tokenizer_revision", "dtype",
                    "quantization", "max_model_len", "seed", "enforce_eager")
    return dict(model_key=model_key(c), model={k: str(getattr(model, k, None)) for k in model_fields},
                model_config=digest(str(getattr(model, "hf_config", None))), tp=c.tp, packages=_versions(),
                compilation={k: str(getattr(compilation, k, None)) for k in options},
                graph={k: graph.get(k) for k in ("kind", "shapes", "descriptors", "owners")},
                prefix_caching=bool(config.cache_config.enable_prefix_caching),
                flags={k: os.environ.get(k) for k in FLAGS}, python=list(sys.version_info[:3]),
                platform=platform.machine())


def _stat(file):
    s = file.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def _file_hash(file, cache):
    require(file.is_file() and stat.S_ISREG(file.stat().st_mode), "missing model file", "DEPENDENCY_UNAVAILABLE")
    before = _stat(file)
    if before in cache:
        return cache[before]
    h = sha256()
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4*1024**2), b""):
            h.update(chunk)
    require(before == _stat(file), "model changed during capture", "MODEL_IDENTITY_UNCONFIRMED")
    cache[before] = h.hexdigest()
    return cache[before]


def dependencies(model, cache, *, started_ns=None):
    """Read-only local assets only. Cache by immutable file identity, not by model name."""
    root = Path(model["model"])
    require(root.is_absolute() and root.is_dir(), "requires a local model directory", "MODEL_IDENTITY_UNCONFIRMED")
    roots = [root.resolve(strict=True)]
    extra = model.get("tokenizer")
    if extra not in (None, "None", "", model["model"]):
        other = Path(extra)
        require(other.is_absolute() and other.is_dir(), "missing tokenizer source", "MODEL_IDENTITY_UNCONFIRMED")
        roots.append(other.resolve(strict=True))
    weights = (".safetensors", ".bin", ".pt", ".pth", ".gguf")
    members = []
    for i, base in enumerate(roots):
        for path in sorted(base.rglob("*")):
            if path.suffix not in weights + (".json", ".py", ".txt", ".model", ".tiktoken", ".jinja", ".bpe"):
                continue
            if ".cache" in path.parts or not path.is_file():
                continue
            require(not started_ns or path.stat().st_ctime_ns <= started_ns,
                    "model files changed after process launch", "MODEL_IDENTITY_UNCONFIRMED")
            members.append([i, path.relative_to(base).as_posix(), path.stat().st_size, _file_hash(path, cache)])
    require(any(r[1].endswith(weights) for r in members) and any("tokenizer" in r[1] for r in members)
            and any(r[1] == "config.json" for r in members), "incomplete model tree", "MODEL_IDENTITY_UNCONFIRMED")
    plugin = Path(__file__).resolve().parents[1]
    code = [(f.relative_to(plugin).as_posix(), _file_hash(f, cache)) for f in sorted(plugin.rglob("*.py"))]
    stack = {str(p): _file_hash(p, cache) for p in map(Path, (
        "/usr/local/Ascend/driver/version.info", "/usr/local/Ascend/ascend-toolkit/latest/version.cfg",
        "/usr/local/Ascend/cann/latest/version.cfg")) if p.is_file()}
    return dict(model_manifest=digest(members), model_files=len(members), bytes=sum(r[2] for r in members),
                plugin=digest(code), stack=stack)


def tree(work):
    return work._git("rev-parse", "--verify", work.base + "^{tree}").decode().strip()


def current(ctl, state, layout):
    work = ctl.workspace
    require(work, "no managed source tree", "SOURCE_UNAVAILABLE")
    plan = ctl.atomic.source(state)
    if not plan:
        require(not ctl.atomic.current and layout["version"] == "base", "missing live source", "SOURCE_UNAVAILABLE")
        return Snapshot(tree(work), ()), {}
    current = ctl.atomic.current
    snapshot = current["snapshot"]
    source = plan["source"]
    require(snapshot and source["snapshot"] == snapshot.id and current["target"] == layout["version"]
            and source["base_commit"] == work.base and source["files"] == snapshot.report()["files"]
            and current["plan_id"] == digest(current["plan"]) and not source.get("trial_state"),
            "incomplete source or non-portable scratch state", "SOURCE_UNAVAILABLE")
    return snapshot, source


def chunks(work, snapshot, doc):
    """Stream the enrolled Git tree, verifying every managed file against its installed base."""
    raw = work._git("ls-tree", "-r", "--full-tree", "--name-only", "-z", work.base, "--",
                    *PACKAGES, *("src/" + p for p in PACKAGES))
    files = [os.fsdecode(n) for n in raw.split(b"\0") if n.endswith(b".py")]
    require(files and len(files) <= 30000 and tree(work) == snapshot.base_tree, "invalid startup tree",
            "SOURCE_UNAVAILABLE")
    roots, paths = {}, set()
    for offset in range(0, len(files), 48):
        names = files[offset:offset+48]
        batch = _baseline(work, names)
        require(set(batch) == set(names), "incomplete startup tree", "SOURCE_UNAVAILABLE")
        for name in names:
            data = batch[name]
            rel = safe_name(name)
            package = rel.parts[0]
            if package not in roots:
                cold = getattr(work, "checkpoint_root", None)
                roots[package] = cold / package if cold else _locate(package)
            src = roots[package].joinpath(*rel.parts[1:])
            require(all(v["packages"].get(package) == str(roots[package]) for v in doc["origins"]),
                    "different installed source on a Worker", "SOURCE_UNAVAILABLE")
            require(rel not in paths and src.is_file() and src.resolve() == src
                    and src.stat().st_ctime_ns <= getattr(work, "startup_ns", 2**63-1) and src.read_bytes() == data,
                    "installed base differs at " + name, "SOURCE_UNAVAILABLE")
            paths.add(rel)
            oid = doc["base"][name] = checksum(data)
            yield oid, data
    doc["effective"].update(doc["base"])
    for item in snapshot.files:
        if item.role == "support":
            continue
        require(item.role == "python", "not an independently restorable Python package", "SOURCE_UNAVAILABLE")
        safe_name(item.path)
        if item.operation == "add":
            require(item.path not in doc["base"], "added path is not new", "SOURCE_UNAVAILABLE")
        else:
            require(doc["base"].get(item.path) == checksum(item.before), "base digest mismatch", "SOURCE_UNAVAILABLE")
        if item.operation == "delete":
            del doc["effective"][item.path]
        else:
            key = doc["effective"][item.path] = checksum(item.after)
            yield key, item.after
    doc["content_id"] = digest(doc["effective"])
    doc["base_id"] = digest(doc["base"])


def read(store, db, doc, *, all_files=False):
    """Read and hash every referenced blob before any compiler or worker sees it."""
    base, target = doc["base"], doc["effective"]
    require(digest(target) == doc["content_id"] and digest(base) == doc["base_id"],
            "invalid tree", "CHECKPOINT_CORRUPT")
    size, seen, files = 0, set(), []
    for path in sorted(set(base) | set(target)):
        safe_name(path)
        if base.get(path) == target.get(path) and not all_files:
            ids = (base[path],)
        else:
            ids = (base.get(path), target.get(path))
        parts = []
        for oid in ids:
            data = store.blob(db, oid) if oid else b""
            if oid and oid not in seen:
                size += len(data)
                seen.add(oid)
            require(size <= LIMIT, "oversized snapshot", "CHECKPOINT_CORRUPT")
            parts.append(data)
        if len(parts) == 2:
            op = "add" if path not in base else "delete" if path not in target else "modify"
            files.append(File(path, *parts, operation=op))
    require(size == doc["logical_bytes"] and len(target) == doc["files"], "incomplete snapshot", "CHECKPOINT_CORRUPT")
    return Snapshot(doc["base_tree"], tuple(files))


def content(snapshot, base):
    effective = base.copy()
    for f in snapshot.files:
        if f.role == "support":
            continue
        require(f.role == "python", "not portable", "RESTART_REQUIRED")
        if f.operation == "delete":
            effective.pop(f.path, None)
        else:
            effective[f.path] = checksum(f.after)
    return digest(effective)
