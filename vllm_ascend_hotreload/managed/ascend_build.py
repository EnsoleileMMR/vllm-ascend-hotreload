"""Distribution-owned recipe for pybind11 and optional Ascend C translation units.

Only ordinary native files are staged. Python imports determine the module
name, never a command line. Build without importing torch, an edited Python
module, a setup script, or the resulting shared library in the controller.
"""
import ast
import json
import os
import re
import subprocess
import sys
import sysconfig
from hashlib import sha256
from pathlib import Path

_MODULE = re.compile(rb"\bPYBIND11_MODULE\s*\(\s*([A-Za-z]\w*)\s*,")
_EXPORT = re.compile(rb"""\.\s*def\s*\(\s*"([A-Za-z]\w{0,95})"\s*,""")
_KERNEL = re.compile(rb"\b(?:__global__\s+__aicore__|__aicore__\s+__global__)\b")
_REGISTER = re.compile(rb"\b(?:TORCH_LIBRARY\w*|STABLE_TORCH_LIBRARY\w*|REGISTER_CUSTOM_OP|RegisterOperators)\b")


def _device(path, data):
    return path.endswith(".asc") or (path.endswith((".cpp", ".cc"))
                                    and _KERNEL.search(data) is not None and not _MODULE.search(data))


def names(files):
    """Recognize one extension. A declaration is not evidence of a live binding."""
    modules, entries = [], set()
    for data in files:
        modules.extend(item.decode() for item in _MODULE.findall(data))
        entries.update(item.decode() for item in _EXPORT.findall(data))
    if len(modules) != 1 or not 1 <= len(entries) <= 128:
        raise ValueError("expected one PYBIND11_MODULE with named function exports")
    return modules[0], sorted(entries)


def target(files):
    native = [f for f in files if f.role == "native"]
    if not all(f.path.startswith("csrc/") and f.operation != "delete"
               and f.path.endswith((".cpp", ".cc", ".h", ".hpp", ".asc")) for f in native):
        return None
    hosts = [f.after for f in native if f.path.endswith((".cpp", ".cc")) and not _device(f.path, f.after)]
    if not any(_MODULE.search(data) for data in hosts):
        return None
    if any(_REGISTER.search(f.after) for f in native):
        raise ValueError("use an independent module without process-wide operator registration")
    declared, exports = names(hosts)
    imports = set()
    for f in files:
        if f.role != "python" or f.operation == "delete":
            continue
        for node in ast.parse(f.after, filename=f.path).body:
            if (isinstance(node, ast.ImportFrom) and not node.level and node.module
                    and re.fullmatch("[A-Za-z][A-Za-z0-9_]{0,95}", node.module)
                    and (declared == "TORCH_EXTENSION_NAME" or node.module == declared)
                    and any(item.name in exports for item in node.names)):
                imports.add(node.module)
    if len(imports) != 1:
        raise ValueError("expected one unambiguous Python import from the new Ascend C extension")
    return imports.pop()


def architecture(cann, env):
    """Use the CANN platform database belonging to this compiler installation."""
    override = env.get("RSI_NPU_ARCH")
    if override and re.fullmatch(r"dav-[A-Za-z0-9-]+", override):
        return override
    soc = (env.get("SOC_VERSION") or env.get("ASCEND_SOC_VERSION") or "").lower()
    if soc:
        for path in cann.glob("*/data/platform_config/*.ini"):
            if path.stem.lower() != soc:
                continue
            match = re.search(r"(?im)^\s*NpuArch\s*=\s*(\d{4})\s*$", path.read_text(encoding="utf-8"))
            if match:
                return "dav-" + match[1]
    raise ValueError("no NPU architecture found in the CANN platform configuration for SOC_VERSION")


def _run(argv, **options):
    # This process contains only the installed build recipe. Do not copy
    # environment variables, Python sources or arguments from inference.
    print("HR_NATIVE_COMMAND " + json.dumps(argv), file=sys.stderr, flush=True)
    return subprocess.run(argv, **options)


def _host_object(src, out, source, flags):
    """Reuse only a matching, preprocessed host translation unit in this session."""
    # Relative input paths keep line markers stable across private build jobs.
    # Hash and compile the same bytes, including macros and transitive headers.
    unit = out / "host.ii"
    compile_flags = ["g++", "-std=c++17", "-fPIC", "-O2", "-fvisibility=hidden"]
    _run([*compile_flags, *flags, "-E", source.relative_to(src).as_posix(),
                    "-o", str(unit)], cwd=src, check=True)
    key = sha256(subprocess.check_output(["g++", "-dumpfullversion", "-dumpversion"]))
    key.update(subprocess.check_output(["g++", "-dumpmachine"]))
    key.update(json.dumps(compile_flags).encode())
    with unit.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            key.update(block)
    folder = os.environ.get("HR_NATIVE_INTERMEDIATES")
    cached = Path(folder or out) / (key.hexdigest() + ".o")
    check = cached.with_suffix(".sha256")
    if (cached.is_file() and check.is_file() and not cached.is_symlink() and not check.is_symlink()
            and sha256(cached.read_bytes()).hexdigest() == check.read_text("ascii")):
        print("HR_NATIVE_HOST_HIT " + key.hexdigest(), file=sys.stderr, flush=True)
        return str(cached)
    obj = out / (key.hexdigest() + ".o")
    _run([*compile_flags, "-c", str(unit), "-o", str(obj)], check=True)
    if folder and len(list(cached.parent.glob("*.o"))) < 32:
        # The parent holds the session build lock. Incomplete entries after
        # cancellation will fail the digest check and be rebuilt.
        checksum = obj.with_suffix(".sha256")
        checksum.write_text(sha256(obj.read_bytes()).hexdigest(), encoding="ascii")
        obj.replace(cached)
        checksum.replace(check)
        return str(cached)
    return str(obj)


def build(src, out, name, *, project=False, host_only=False):
    if host_only and not project:
        raise ValueError("Host-only builds require an independently packaged project Device")
    hosts, kernels = [], []
    for p in sorted(src.rglob("*")):
        if p.suffix in (".cpp", ".cc", ".asc"):
            (kernels if _device(p.name, p.read_bytes()) else hosts).append(p)
    declared, exports = names(p.read_bytes() for p in hosts)
    if (not re.fullmatch("[A-Za-z][A-Za-z0-9_]{0,95}", name)
            or declared not in (name, "TORCH_EXTENSION_NAME")):
        raise ValueError("module does not match the selected Python import")
    cann = Path(os.environ["ASCEND_HOME_PATH"])
    torch, npu = Path(os.environ["HR_NATIVE_TORCH"]), Path(os.environ["HR_NATIVE_TORCH_NPU"])
    arch = architecture(cann, os.environ) if kernels else None
    visibility = []
    if project:
        if arch != "dav-3510" or len(kernels) != 1 or len(hosts) != 1:
            raise ValueError("a direct project requires one Ascend 950 vector kernel and one Host")
        exports_map = out / "project.exports"
        exports_map.write_text("{ global: PyInit_" + name + "; local: *; };\n", encoding="ascii")
        visibility = ["-Wl,--version-script=" + str(exports_map)]
        if host_only:
            kernels = []  # The split recipe packages this validated Device separately.
    common = ["-O2", "-fPIC", f"-ffile-prefix-map={src}=.", f"-I{src / 'csrc'}", f"-I{cann / 'include'}"]
    def device_objects():
        objects = []
        for i, source in enumerate(kernels):
            obj = out / f"kernel{i}.o"
            _run(["bisheng", "-x", "asc", "--npu-arch=" + arch, *common, f"-I{cann / 'asc/include'}",
                  "-c", str(source), "-o", str(obj)], check=True)
            objects.append(str(obj))
        return objects
    image = out / "module.so"
    flags = [f"-ffile-prefix-map={src}=.", "-Icsrc", f"-I{cann / 'include'}",
             "-DTORCH_EXTENSION_NAME=" + name, "-I" + sysconfig.get_path("include"),
             f"-I{torch / 'include'}", f"-I{torch / 'include/torch/csrc/api/include'}", f"-I{npu / 'include'}"]
    # Frozen units have no build-time dependency. Keep a single writer for
    # host.ii and the intermediate cache, and wait for both before linking.
    if kernels and hosts:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(device_objects)
            host_objects = [_host_object(src, out, source, flags) for source in hosts]
            objects = pending.result()
    else:
        objects = device_objects()
        host_objects = [_host_object(src, out, source, flags) for source in hosts]
    _run(["g++", "-shared", *visibility, *host_objects, *objects,
                    f"-L{torch / 'lib'}", f"-L{npu / 'lib'}", f"-L{cann / 'lib64'}",
                    "-ltorch_python", "-ltorch", "-ltorch_cpu", "-lc10", "-ltorch_npu",
                    *(["-lascendc_runtime"] if kernels else []),
                    "-lascendcl", "-lruntime", "-lprofapi", "-lascendalog", "-lmmpa", "-lc_sec", "-Wl,-Bsymbolic",
                    "-o", str(image)], check=True)
    key = sha256(image.read_bytes()).hexdigest()
    row = {"module": name, "entries": exports, "sha256": key, "binding": "pybind11", "kind": "pybind11", "abi": 1}
    image.rename(out / (key + ".so"))
    (out / (key + ".json")).write_text(json.dumps(row, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], project=sys.argv[4:] == ["--project"])
