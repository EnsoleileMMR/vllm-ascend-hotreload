"""Create an independent source-edit baseline from the serving Python environment."""
from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

PACKAGES = ("vllm_ascend", "vllm")


def _locate(name):
    if name not in PACKAGES:
        raise ValueError("expected vllm_ascend or vllm")
    # A top-level package spec requires no import of torch, vLLM or device drivers.
    spec = find_spec(name)
    locations = list(spec.submodule_search_locations or []) if spec else []
    if len(locations) != 1:
        raise ValueError(f"no unique installed source tree for {name}")
    path = Path(locations[0]).resolve(strict=True)
    if not path.is_dir() or not (path / "__init__.py").is_file():
        raise ValueError(f"no regular Python package for {name}")
    return path


def companion_source(checkout, names, roots):
    """Inspect an unchanged dependency in a package absent from the edit tree."""
    from .source import _MAX_SOURCE

    package = names[0].partition("/")[0]
    if package not in PACKAGES or any((checkout / prefix / package).exists() for prefix in ("", "src")):
        return
    if package not in roots:
        roots[package] = _locate(package)
    candidates = [(name, roots[package].parent / name) for name in names if name.startswith(package + "/")]
    files = [(name, path) for name, path in candidates if path.is_file()]
    if not files:
        return
    (name, path), = files
    if (not path.is_relative_to(roots[package]) or path.resolve(strict=True) != path
            or path.is_relative_to(checkout)):
        raise ValueError("ambiguous external source")
    with path.open("rb") as f:
        data = f.read(_MAX_SOURCE + 1)
    if len(data) > _MAX_SOURCE:
        raise ValueError("oversized external dependency")
    return name, data


def _snapshot(source, dest):
    count = 0
    skipped = 0
    for root, subdirs, files in os.walk(source, onerror=_raise_error):
        directory = Path(root)
        # Never traverse generated caches, virtual environments or linked trees.
        subdirs[:] = sorted(d for d in subdirs if d.isidentifier() and d != "__pycache__"
                            and not (directory / d).is_symlink())
        for item in files:
            if not item.endswith(".py"):
                continue
            src = directory / item
            if not src.stem.isidentifier() or src.is_symlink() or not src.is_file():
                skipped += 1
                continue
            target = dest / src.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(src.read_bytes())
            count += 1
    if not (dest / "__init__.py").is_file():
        raise ValueError(f"missing regular module source for {dest.name}")
    return {"source": str(source), "files": count, "skipped": skipped}


def _raise_error(exc):
    raise exc


def _git(root, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_TERMINAL_PROMPT="0")
    try:
        return subprocess.run(
            ["git", "-C", str(root), "-c", "user.name=ascend-hotreload",
             "-c", "user.email=local@localhost", "-c", "core.autocrlf=false",
             "-c", "core.hooksPath=" + str(root / ".git" / "no-hooks"), *args],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, timeout=90,
        ).stdout.decode().strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"git {args[0]} failed while preparing an isolated edit workspace") from exc


def initialize(destination, packages=None):
    path = Path(destination).expanduser()
    if path.exists() or path.is_symlink() or not path.name or path.name in (".", ".."):
        raise ValueError("choose a new, unused workspace directory")
    target = path.parent.resolve(strict=True) / path.name
    sources = {pkg: _locate(pkg) for pkg in packages or PACKAGES[:1]}
    if any(target.is_relative_to(src) for src in sources.values()):
        raise ValueError("place the workspace outside the installed packages")
    with TemporaryDirectory(prefix=".ascend-edit-", dir=target.parent) as tmp:
        tree = Path(tmp) / "source"
        tree.mkdir(mode=0o700)
        copied = {pkg: _snapshot(src, tree / pkg) for pkg, src in sources.items()}
        _git(tree, "init", "--quiet", "--template=")
        _git(tree, "add", "-f", "--", *sources)
        _git(tree, "commit", "--quiet", "--no-gpg-sign", "-m", "Snapshot installed Python sources")
        base = _git(tree, "rev-parse", "HEAD")
        # Never merge a snapshot with user edits or write through a symlink.
        if target.exists() or target.is_symlink():
            raise ValueError("workspace destination is no longer free")
        tree.rename(target)
    return {"code": "WORKSPACE_READY", "workspace": str(target), "base_commit": base, "packages": copied}
