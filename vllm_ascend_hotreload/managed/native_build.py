"""Build complete Ascend C source changes with a fixed toolchain recipe.

An enrolled launcher and its optional .patch (Python callers) and .inputs
(unchanged native dependencies) are frozen at service start. Only native
source bytes enter a build, never the checkout's scripts or Python callers.
The same reviewed extension checks apply to manual and built artifacts.
"""
import json
import os
import posixpath
import re
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path, PurePosixPath
from threading import Lock

from ..live import approved
from . import extensions
from .planner import Rejected, digest
from .restart import File, _baseline
from .source import _MAX_SOURCE


def _optional(script, suffix):
    try:
        return approved._read(script.with_name(script.name + suffix), 256 * 1024, secret=True)
    except FileNotFoundError:
        return b""


def _native_path(path):
    item = PurePosixPath(path)
    return (path and len(path) <= 1024 and path.isprintable() and "\\" not in path and ":" not in path
            and not item.is_absolute() and str(item) == path and not {".git", ".."}.intersection(item.parts)
            and item.suffix != ".so" and File(path, b"", b"").role == "native")


def _caller_path(path):
    return (len(path) <= 1024 and File(path, b"", b"").role == "python"
            and all(part.isidentifier() for part in path[:-3].split("/")))


_QUOTED = re.compile(rb'^[ \t]*#[ \t]*include[ \t]*"([^"\r\n]+)"', re.MULTILINE)


def _local_header(path):
    return path.startswith("csrc/") and path.endswith((".h", ".hpp")) and _native_path(path)


def _auto_target(files):
    from .ascend_build import target
    try:
        return target(files)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise Rejected("NATIVE_CALLER_REQUIRED", str(exc)[:256]) from exc


def _headers(workspace, files, *, edits=None):
    """Stage unedited Git headers using the installed recipe's quote search order."""
    present, missing = {f.path for f in files}, set()
    pending, extra = files, []
    while pending:
        refs = set()
        for f in pending:
            folder = posixpath.dirname(f.path)
            for match in _QUOTED.finditer(f.after):
                raw = match[1]
                if not raw.endswith((b".h", b".hpp")):
                    continue
                name = os.fsdecode(raw)
                sibling = posixpath.normpath(posixpath.join(folder, name))
                if not _local_header(sibling):
                    raise Rejected("NATIVE_PACKAGE_REQUIRED", "invalid local include in " + f.path)
                fallback = posixpath.normpath(posixpath.join("csrc", name))
                refs.add((sibling, fallback))
                if len(refs) > 256:
                    raise Rejected("DEPENDENCY_BUDGET", "too many local native includes")
        pending = []
        # Prefer the including file's directory. Only then consider -Icsrc.
        # Missing CANN and torch headers remain the compiler's responsibility.
        for index in (0, 1):
            wanted = {pair[index] for pair in refs if pair[0] not in present and _local_header(pair[index])}
            wanted -= present | missing
            if not wanted:
                continue
            if len(wanted | missing) > 512 or sum(map(len, wanted)) > 64000:
                raise Rejected("DEPENDENCY_BUDGET", "native include lookup exceeds the dependency budget")
            changed = {p: edits[p] for p in wanted if edits and p in edits}
            missing_paths = sorted(wanted - changed.keys())
            blobs = _baseline(workspace, missing_paths) if missing_paths else {}
            blobs.update(changed)
            missing.update(wanted - blobs.keys())
            present.update(blobs)
            pending.extend(File(path, data, data) for path, data in sorted(blobs.items()))
        extra.extend(pending)
        if len(extra) > 128 or sum(len(f.before) * 2 for f in extra) > 32 * 1024**2:
            raise Rejected("DEPENDENCY_BUDGET", "too many native header inputs")
    return tuple(sorted(extra, key=lambda f: f.path))


@lru_cache(maxsize=2)
def _project_sources(split):
    from . import ascend_build, ascend_project
    modules = (ascend_build, ascend_project)
    if split:
        from ..live import bundle
        from . import ascend_split
        modules += (ascend_split, bundle)
    return tuple((m.__name__, Path(m.__file__).read_bytes()) for m in modules)


@lru_cache(maxsize=2)
def _project_recipe(split=False):
    return digest({name: sha256(data).hexdigest() for name, data in _project_sources(split)})


def _project_caller(workspace, project):
    """Search the enrolled tree, not the mutable checkout or sys.path."""
    try:
        rows = workspace._git("grep", "--no-textconv", "-lzF", "-e", project.name, workspace.base, "--",
                              "vllm_ascend/*.py", "src/vllm_ascend/*.py", "vllm/*.py", "src/vllm/*.py")
    except Rejected as exc:
        if getattr(exc.__cause__, "returncode", None) != 1:
            raise
        rows = b""
    names = [os.fsdecode(p) for p in rows.split(b"\0") if p]
    prefix = workspace.base + ":"
    if len(names) != 1 or not names[0].startswith(prefix) or not _caller_path(names[0][len(prefix):]):
        raise ValueError("include one direct import from " + project.module + " in the intended Python caller")
    path = names[0][len(prefix):]
    raw = _baseline(workspace, [path]).get(path)
    if not raw:
        raise ValueError("missing enrolled Python caller")
    target = project.route(raw)
    if len(target) > _MAX_SOURCE:
        raise Rejected("DEPENDENCY_BUDGET", "oversized native caller")
    return File(path, raw, target)


def _project_build(workspace, snapshot, files, allow_callers):
    from . import ascend_build, ascend_project
    project = ascend_project.candidate(files)
    if not project or not workspace:
        return None
    edits = {f.path: f.after for f in files}
    added = all(f.operation == "add" for f in files)
    required = set(project.paths.values())
    frozen = _baseline(workspace, sorted(required - edits.keys())) if required - edits.keys() else {}
    if required - edits.keys() - frozen.keys():
        return None
    roots = {p: data for p, data in {**frozen, **edits}.items() if p in required}
    headers = _headers(workspace, [File(p, data, project.local_includes(p, data)) for p, data in roots.items()],
                       edits=edits)
    frozen.update({h.path: h.after for h in headers if h.path not in edits})
    if added and frozen:
        raise Rejected("NATIVE_PACKAGE_REQUIRED", "a new project must include all its local native sources")
    if edits.keys() - required - {h.path for h in headers}:
        raise Rejected("NATIVE_PACKAGE_REQUIRED", "unreferenced project source in this edit")
    extra = tuple(File(p, data, data) for p, data in sorted(frozen.items()))
    raw = {**frozen, **edits}
    if any(ascend_build._REGISTER.search(data) for data in raw.values()):
        raise Rejected("NATIVE_CALLER_REQUIRED", "use an independent module without process-wide registration")
    from . import ascend_split
    split = ascend_split.can_build()
    try:
        staged = project.render(raw, split=split)
    except (ValueError, RecursionError) as exc:
        raise Rejected("NATIVE_PACKAGE_REQUIRED", str(exc)[:256]) from exc
    callers = tuple(f for f in snapshot.files if f.role == "python")
    if not callers:
        if added:
            raise Rejected("NATIVE_CALLER_REQUIRED", "import the new native entry from its Python caller")
        if not allow_callers:
            raise Rejected("NATIVE_CALLER_REQUIRED", "include the caller in the cold reference snapshot")
        try:
            callers = (_project_caller(workspace, project),)
        except (SyntaxError, ValueError, RecursionError) as exc:
            raise Rejected("NATIVE_CALLER_REQUIRED", str(exc)[:256]) from exc
        extra += callers
    generated = tuple(File(p, raw[p], data) for p, data in sorted(staged.items()))
    module = _auto_target((*generated, *callers))
    # A newly introduced module follows the same ordinary Python import
    # convention as a standalone pybind11 project. Existing registrations
    # still require a distinct private module, derived from the frozen ABI.
    if not module or (not added and module != project.module):
        raise Rejected("NATIVE_CALLER_REQUIRED", "expected direct import from " + project.module)
    return project, extra, generated, module, split


def _caller(workspace, path, lines, original):
    """Apply a reviewed, same-file Git text diff in memory, never with hunk relocation."""
    # Only accept ordinary edits to a known baseline blob. In particular, no
    # path from the patch is opened, and no mode/rename/create is interpreted.
    index = re.fullmatch(rb"index ([0-9a-f]{7,64})\.\.([0-9a-f]{7,64}) 100(?:644|755)\n", lines[0])
    if not index or lines[1:3] != [b"--- a/" + path.encode() + b"\n", b"+++ b/" + path.encode() + b"\n"]:
        raise ValueError("expected a same-file git diff with blob IDs: " + path)
    source = original.splitlines(keepends=True)
    result, pos, i = [], 0, 3
    while i < len(lines):
        hunk = re.fullmatch(rb"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@[^\n]*\n", lines[i])
        if not hunk:
            raise ValueError("expected a text hunk in " + path)
        old, removed, new, added = map(int, hunk.groups(default=b"1"))
        start = old - int(removed > 0)
        if not pos <= start <= len(source):
            raise ValueError("overlapping or invalid native caller hunk: " + path)
        result.extend(source[pos:start])
        pos = start
        if len(result) != new - int(added > 0):
            raise ValueError("native caller hunk offset changed: " + path)
        i += 1
        while removed or added:
            if i >= len(lines) or lines[i][:1] not in (b" ", b"+", b"-"):
                raise ValueError("truncated native caller hunk: " + path)
            marker, line = lines[i][:1], lines[i][1:]
            i += 1
            if marker != b"+":
                if not removed or pos >= len(source) or source[pos] != line:
                    raise ValueError("native caller does not match the enrolled source: " + path)
                removed -= 1
                pos += 1
            if marker != b"-":
                if not added:
                    raise ValueError("invalid native caller hunk size: " + path)
                added -= 1
                result.append(line)
    result.extend(source[pos:])
    edited = b"".join(result)
    if len(edited) > _MAX_SOURCE or edited == original or any(
            not workspace._git("hash-object", "--stdin", stdin=data).startswith(oid)
            for data, oid in zip((original, edited), index.groups(), strict=True)):
        raise ValueError("native caller patch identity mismatch: " + path)
    try:
        compile(edited, path, "exec", dont_inherit=True)
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("invalid Python in native caller patch: " + path) from exc
    return File(path, original, edited)


def _enroll(workspace, script):
    """Pin optional unchanged build inputs and caller adaptations to this service's Git tree."""
    paths = _optional(script, ".inputs").decode().splitlines()
    if len(set(paths)) != len(paths) or not all(_native_path(p) for p in paths):
        raise ValueError("expected unique native source paths in the recipe's .inputs file")
    callers = {}
    patch = _optional(script, ".patch")
    if patch:
        prefix, *sections = re.split(rb"(?m)^diff --git ", patch)
        if prefix or not sections or b"\0" in patch:
            raise ValueError("expected an ordinary Git text diff for native callers")
        for section in sections:
            header, *lines = section.splitlines(keepends=True)
            match = re.fullmatch(rb"a/([A-Za-z0-9_/]+\.py) b/\1\n", header)
            path = match[1].decode() if match else ""
            if not lines or path in callers or not _caller_path(path):
                raise ValueError("expected an existing vLLM or vLLM-Ascend caller in the recipe's .patch file")
            callers[path] = lines
    if not paths and not callers:
        return ()
    if len(paths) + len(callers) > 128 or sum(map(len, (*paths, *callers))) > 64000:
        raise ValueError("native recipe exceeds the dependency budget")
    try:
        blobs = _baseline(workspace, [*paths, *callers])
        if len(blobs) != len(paths) + len(callers):
            raise ValueError("missing native recipe dependency in the enrolled Git tree")
        rows = [File(p, blobs[p], blobs[p]) for p in paths]
        rows.extend(_caller(workspace, p, lines, blobs[p]) for p, lines in callers.items())
        return tuple(rows)
    except Rejected as exc:
        raise ValueError("cannot read enrolled native dependencies: " + str(exc)) from exc


def _key(recipe, inputs, linked, module=None, project=None, edits=()):
    additions = sorted(row["path"] for row in edits if project and row.get("role") == "native"
                       and row.get("operation") == "add")
    return digest({"builder": recipe, "inputs": inputs, **({"linked": linked} if linked else {}),
                   **({"added": additions} if additions else {}),
                   **({"module": module} if module else {}), **({"project": project} if project else {})})


def _project_image(row, target, symbol, split):
    if not split:
        return (row.get("binding") == "pybind11" and row.get("entries") == [target.name]
                and row.get("entry", target.name) == target.name and "program" not in row)
    from ..live import bundle
    try:
        bundle.validate(row)
    except ValueError:
        return False
    return (row.get("binding") == "ascend-split" and row.get("kind") == "ascend_split"
            and type(row.get("abi")) is int and row["abi"] == 1 and row.get("entry") == target.name
            and row["program"]["symbol"] == symbol and row["program"]["blocks"] == 1)


def verified_build(source):
    """Verify the recipe, complete native input list and per-entry receipt."""
    build = source.get("native_build")
    if isinstance(build, dict) and "units" in build:
        from .native_group import verified
        return verified(source, build)
    if (not isinstance(build, dict) or not extensions._sha(build.get("recipe_sha256"))
            or build.keys() - {"recipe_sha256", "key", "linked", "module", "project", "device_symbol"}
            or ("project" in build) != ("device_symbol" in build)):
        return False
    files = source.get("files", [])
    inputs = {f["path"]: f["target"] for f in files if f.get("role") == "native"}
    if not inputs:
        return False
    linked = build.get("linked", [])
    if not isinstance(linked, list) or len(linked) > 128:
        return False
    paths = {f["path"] for f in files}
    for row in linked:
        if (not isinstance(row, dict) or not isinstance(row.get("path"), str) or row["path"] in paths
                or not all(extensions._sha(row.get(key)) for key in ("base", "target"))):
            return False
        path = row["path"]
        paths.add(path)
        if (row.keys() == {"path", "base", "target", "role"} and row["role"] == "native"
                and _native_path(path) and row["base"] == row["target"]):
            inputs[path] = row["target"]
        elif row.keys() != {"path", "base", "target"} or not _caller_path(path) or row["base"] == row["target"]:
            return False
    images = source.get("artifacts")
    if not isinstance(images, dict) or not images or not all(isinstance(row, dict) for row in images.values()):
        return False
    split = any(row.get("binding") == "ascend-split" for row in images.values())
    if split and "project" not in build:
        return False
    module = build.get("module")
    project = build.get("project")
    if "project" in build:
        from .ascend_project import Project
        try:
            target = Project(project)
        except ValueError:
            return False
        native = [row for row in files if row.get("role") == "native"]
        if target.paths["definition"] in {f["path"] for f in linked}:
            if (module != target.module or not any("operation" not in row for row in native)
                    or any("operation" in row and (
                        row["operation"] != "add" or row.get("base", "") is not None
                        or row["path"] in target.paths.values() or not _local_header(row["path"]))
                           for row in native)):
                return False
        elif (linked or not extensions._name(module) or len(native) != len(inputs)
              or any(row.get("operation") != "add" or row.get("base", "") is not None for row in native)
              or not any("role" not in row and _caller_path(row["path"]) and row.get("target") for row in files)):
            return False
        if (build["recipe_sha256"] != _project_recipe(split)
                or not set(target.paths.values()) <= inputs.keys()
                or not all(target.matches(p) and _native_path(p) and extensions._sha(v) for p, v in inputs.items())
                or build["device_symbol"] != target.device_symbol(inputs)
                or sum("role" not in f for f in linked) > 1
                or not all(_project_image(row, target, build["device_symbol"], split) for row in images.values())):
            return False
    elif "module" in build and (not extensions._name(module)
                               or any(f.get("role") != "native" or not _local_header(f["path"]) for f in linked)):
        return False
    return bool(inputs and all(extensions._sha(v) for v in inputs.values())
                and build.get("key") == _key(build["recipe_sha256"], inputs, linked, module, project, files)
                and all(row.get("inputs") == inputs and extensions._sha(row.get("sha256"))
                        and (row.get("module") if "binding" in row else None) == module
                        for row in images.values()))


class NativeBuilder:
    @classmethod
    def builtin(cls, workspace):
        """Trust only the installed package recipe, never a build file from Git."""
        from . import ascend_build
        builder = cls.__new__(cls)
        builder._setup(workspace, Path(ascend_build.__file__).read_bytes(), (), builtin=True)
        builder.project_recipe = _project_recipe(False)
        builder.split_recipe = _project_recipe(True)
        return builder

    def __init__(self, workspace, name):
        if (os.name != "posix" or workspace.native_root is None or not name
                or name in (".", "..") or Path(name).name != name):
            raise ValueError("--native-builder requires a private executable name under --native-dir on Linux")
        script = approved._private(workspace.native_root) / name
        self.script = approved._read(script, 256 * 1024, secret=True)
        if not self.script.startswith(b"#!") or not os.access(script, os.X_OK):
            raise ValueError("use a private executable script with a shebang")
        self._setup(workspace, self.script, _enroll(workspace, script))

    def _setup(self, workspace, script, enrolled, *, builtin=False):
        from ..live import bundle
        self.script = script
        self.automatic = builtin
        self.workspace = workspace if builtin and hasattr(workspace, "_git") else None
        self.packer = Path(bundle.__file__).read_bytes()
        self.recipe = sha256(script).hexdigest()
        self.enrolled = enrolled
        if self.enrolled or self.workspace is not None:
            self.tree = workspace._git("rev-parse", "--verify", workspace.base + "^{tree}").decode().strip()
        self.cache = approved._private(workspace.store.parent / "native-build", create=True)
        self.lock = Lock()

    def prepare(self, snapshot, *, allow_callers=True, measurements=None):
        files = [f for f in snapshot.files if f.role == "native"]
        if not files or any(f.role == "extension" for f in snapshot.files):
            return snapshot, None
        module, project, generated, split = None, None, None, False
        if self.automatic:
            from .native_group import prepare
            grouped = prepare(self, snapshot, files, allow_callers=allow_callers, measurements=measurements)
            if grouped is not None:
                return grouped
            module = _auto_target(snapshot.files)
            if module is None:
                if self.workspace is not None and snapshot.base_tree != self.tree:
                    raise Rejected("STALE_WORKSPACE", "native recipe and source snapshot have different Git baselines")
                built = _project_build(self.workspace, snapshot, files, allow_callers)
                if not built:
                    return snapshot, None
                project, project_inputs, generated, module, split = built
        # Explicit edits always take precedence. Never patch a user-edited
        # file again, silently resurrect a deleted input, or write to checkout.
        changed = {f.path for f in snapshot.files}
        extra = tuple(f for f in self.enrolled if f.path not in changed)
        if (extra or self.workspace is not None) and snapshot.base_tree != self.tree:
            raise Rejected("STALE_WORKSPACE", "native recipe and source snapshot have different Git baselines")
        if project:
            extra = project_inputs
        elif self.workspace is not None:
            extra = _headers(self.workspace, files)
        if not allow_callers and any(f.role == "python" for f in extra):
            raise Rejected("NATIVE_CALLER_REQUIRED", "include the enrolled caller in the cold reference snapshot")
        linked = replace(snapshot, files=(*snapshot.files, *extra))
        if extra and (len(extra) > 128 or len(linked.files) > 256 or sum(
                len(f.before) + len(f.after) for f in linked.files) > 32 * 1024**2):
            raise Rejected("DEPENDENCY_BUDGET", "native recipe and edits exceed the source snapshot budget")
        # Linked headers must pass the same registration checks as explicit edits.
        if extra and self.automatic and not project and _auto_target(linked.files) != module:
            raise Rejected("NATIVE_CALLER_REQUIRED", "linked headers changed the native module")
        if not any(f.role == "python" for f in linked.files):
            raise Rejected("NATIVE_CALLER_REQUIRED", "include the Python caller or enroll a matching .patch")
        files.extend(f for f in extra if f.role == "native")
        inputs = {}
        for f in files:
            if not _native_path(f.path) or f.operation == "delete" or f.path in inputs:
                raise Rejected("NATIVE_PACKAGE_REQUIRED", f.path)
            inputs[f.path] = sha256(f.after).hexdigest()
        recipe = self.split_recipe if split else self.project_recipe if project else self.recipe
        key = _key(recipe, inputs, [f.manifest() for f in extra], module, project.root if project else None,
                   (f.manifest() for f in snapshot.files) if project else ())
        root = self.cache / key
        try:
            with self.lock:
                started = time.perf_counter()
                reused = root.exists()
                if not reused:
                    with tempfile.TemporaryDirectory(dir=self.cache, prefix="job-") as td:
                        options = {"module": module} if module else {}
                        if project:
                            options["project"] = True
                        if split:
                            options["split_symbol"] = project.device_symbol(inputs)
                        self._compile(Path(td), generated or files, inputs, root, **options)
                built = time.perf_counter()
                rows = self._read_images(approved._private(root), inputs, module=module)
                if project and not all(_project_image(row, project, project.device_symbol(inputs), split)
                                       for row in rows):
                    raise Rejected("ARTIFACT_MISMATCH", "project entry or Device program disagrees with its inputs")
        except (OSError, ValueError) as error:
            raise Rejected("NATIVE_BUILD_FAILED", "invalid private build output: " + str(error)[:256]) from error
        virtual = tuple(File("hr-ops/" + row["module"] + ".json", b"",
                             json.dumps(row, sort_keys=True).encode(), "add") for row in rows)
        linked = replace(linked, files=(*linked.files, *virtual))
        extensions.manifests(linked)
        if measurements is not None:
            measurements.append({"modules": sorted({row["module"] for row in rows}), "key": key,
                                 "cache_hit": reused, "compile_s": 0.0 if reused else round(built - started, 6),
                                 "read_and_verify_s": round(time.perf_counter() - built, 6)})
        return linked, root

    def receipt(self, snapshot, linked, root):
        if isinstance(root, dict):
            from .native_group import receipt
            return receipt(self, snapshot, linked, root)
        extra = [f.manifest() for f in linked.files[len(snapshot.files):] if f.role != "extension"]
        receipt = {"recipe_sha256": self.recipe, "key": root.name, **({"linked": extra} if extra else {})}
        if not self.automatic:
            return receipt
        module, row = next(iter(extensions.manifests(linked).items()))
        receipt.update(module=module)
        # Include both a frozen definition from an existing project and an
        # explicitly added full project. The key distinguishes regular pybind
        # builds with similar paths from actual project compilations.
        from .ascend_project import candidate
        project = candidate([f for f in snapshot.files if f.role == "native"])
        recipe = self.split_recipe if row.get("binding") == "ascend-split" else self.project_recipe
        if project and root.name == _key(recipe, row["inputs"], extra, module, project.root,
                                         (f.manifest() for f in snapshot.files)):
            receipt.update(recipe_sha256=recipe, project=project.root,
                           device_symbol=project.device_symbol(row["inputs"]))
        return receipt

    def _compile(self, stage, files, inputs, root, *, module=None, project=False, split_symbol=None):
        # The recipe receives no checkout path, controller sockets or signing
        # keys. Trusting it authorizes native code execution, not a sandbox.
        script, source, output = stage / "builder", stage / "src", stage / "out"
        source.mkdir(mode=0o700)
        output.mkdir(mode=0o700)
        script.write_bytes(self.script)
        script.chmod(0o700)
        for f in files:
            path = source / f.path
            path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            path.write_bytes(f.after)
        env = {k: v for k, v in os.environ.items()
               if k in ("PATH", "HOME", "LANG", "LD_LIBRARY_PATH", "LIBRARY_PATH", "CPATH", "VIRTUAL_ENV",
                        "RSI_NPU_ARCH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH", "SOC_VERSION", "ASCEND_SOC_VERSION")
               or k.startswith(("ASCEND_HOME", "ASCEND_TOOLKIT", "CANN_", "LC_"))}
        env["HR_NATIVE_PYTHON"] = sys.executable
        # Let trusted split recipes package ELF and device bytes when the
        # runtime was installed via --target. Do not pass through PYTHONPATH.
        packer = stage / "pack.py"
        packer.write_bytes(self.packer)
        env["HR_NATIVE_PACKER"] = str(packer)
        command = [str(script), str(source), str(output)]
        if module:
            for package in ("torch", "torch_npu"):
                spec = find_spec(package)
                paths = list(spec.submodule_search_locations or ()) if spec else []
                if len(paths) != 1:
                    raise ValueError("cannot locate headers for " + package)
                env["HR_NATIVE_" + package.upper()] = str(Path(paths[0]).resolve(strict=True))
            command = [sys.executable, "-I", "-B", *command, module]
            if split_symbol is not None:
                # Materialize the exact installed scripts hashed by the recipe. No
                # project-owned CMake files, checkout imports or runtime sys.path.
                for name, data in _project_sources(True):
                    path = stage.joinpath(*name.split(".")[-2:]).with_suffix(".py")
                    path.parent.mkdir(exist_ok=True, mode=0o700)
                    path.write_bytes(data)
                command = [sys.executable, "-I", "-B", str(stage / "managed/ascend_split.py"),
                           str(source), str(output), module, split_symbol]
            elif project:
                command.append("--project")
        # Only the enrolled recipe sees this session-private directory. It
        # may reuse intermediates. Final outputs still require a fresh receipt
        # covering every input, verified below and again by each Worker.
        env["HR_NATIVE_INTERMEDIATES"] = str(approved._private(
            self.cache.parent / "native-intermediates" / self.recipe, create=True))
        with subprocess.Popen(command, cwd=stage, env=env,
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, start_new_session=True,
                              umask=0o077) as proc:
            try:
                status = proc.wait(timeout=300)
            except subprocess.TimeoutExpired as exc:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                raise Rejected("NATIVE_BUILD_TIMEOUT", "private build exceeded 300 seconds") from exc
        if status:
            raise Rejected("NATIVE_BUILD_FAILED", f"builder returned {status}, check the service log")
        # Normalize and validate the build *before* making a complete cache
        # entry visible. Subsequent plans read and authenticate the same bytes.
        target = approved._private(stage / "verified", create=True)
        self._read_images(approved._private(output), inputs, target, module=module)
        target.rename(root)

    @staticmethod
    def _read_images(directory, inputs, target=None, *, module=None):
        files = sorted(p for p in directory.glob("*.json") if extensions._sha(p.stem))
        if not 1 <= len(files) <= 8:
            raise ValueError("expected 1 to 8 SHA256-named extension receipts")
        rows, modules, size = [], set(), 0
        for path in files:
            row = extensions.parse(approved._read(path, extensions._LIMIT, secret=True))
            if (row["sha256"] != path.stem or row["module"] in modules
                    or (row["module"] if "binding" in row else None) != module
                    or row.get("inputs", inputs if target else None) != inputs):
                raise Rejected("ARTIFACT_MISMATCH", "compiled module or input hashes disagree")
            image = path.with_suffix(extensions.suffix(row))
            payload = approved._read(image, approved._LIMIT["native"], secret=True)
            size += len(payload)
            if sha256(payload).hexdigest() != path.stem or size > approved._LIMIT["native"]:
                raise Rejected("ARTIFACT_MISMATCH", "unverified native build payload")
            extensions.check_payload(payload, row)
            row["inputs"] = inputs
            if target:
                receipt = json.dumps(row, sort_keys=True).encode()
                extensions.parse(receipt)
                approved._create(target / path.name, receipt)
                approved._create(target / image.name, payload)
            modules.add(row["module"])
            rows.append(row)
        return rows
