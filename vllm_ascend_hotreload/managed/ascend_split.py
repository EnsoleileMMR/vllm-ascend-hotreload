"""Static Host and independently owned Device for flat Ascend C projects.

Only our generated interface is rewritten. CANN builds a linked fatbin in a
private directory. An ordinary pre-link .o is not a runnable Device program.
"""
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_CMAKE = 'compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake'


def can_build():
    """Opt in only on the generation of the compiler and runtime we exercise."""
    if not sys.platform.startswith("linux") or not os.environ.get("ASCEND_HOME_PATH"):
        return False
    home = Path(os.environ["ASCEND_HOME_PATH"])
    soc = os.environ.get("SOC_VERSION") or os.environ.get("ASCEND_SOC_VERSION", "")
    return (re.fullmatch(r"ascend950[a-z0-9_]*", soc.lower()) is not None
            and (home / _CMAKE).is_file() and (home / "include/acl/acl_rt.h").is_file()
            and all(shutil.which(cmd) for cmd in ("cmake", "readelf", "bisheng", "g++")))


# The original adapter retains its typed signature and all Tensor checks.
# Only the submitter has a call scope. The command captures a handle by value
# before it can be moved to a queue thread. The Worker owns the handle.
_SCOPE = r"""
namespace hr_private {
struct Call {
    inline static thread_local Call* current = nullptr;
    aclrtFuncHandle fn;
    bool fired = false;
    Call(uintptr_t address, uint32_t minimum) : fn(reinterpret_cast<aclrtFuncHandle>(address)) {
        TORCH_CHECK(fn && minimum == 1 && !current, "invalid split program scope");
        current = this;
    }
    ~Call() { current = nullptr; }
};
template<typename R, typename... A>
auto wrap(R (*adapter)(A...)) {
    return [adapter](uintptr_t fn, uint32_t minimum, A... args) -> R {
        Call call(fn, minimum);
        auto result = adapter(std::forward<A>(args)...);
        TORCH_CHECK(call.fired, "the adapter did not submit the split program");
        return result;
    };
}
}
"""


def transform(name, device, host, tensors, fields, scratch):
    """Replace the two ends of the generated launch only, never user launch code."""
    bridge = 'extern "C" void hr_run_' + name + '('
    if device.count(bridge) != 1 or host.count(bridge) != 1:
        raise ValueError("expected one generated direct launch")
    device = device.split(bridge)[0]
    slots = list(range(len(tensors) + int(scratch)))
    members = [*(("void*", f"p{i}") for i in slots), ("uint32_t", "key"), *fields]
    values = [*(f"p{i}" for i in slots), "key", *(f"data.{k}" for _, k in fields)]
    # The compiler appends a hidden status pointer. Verify the generated
    # ABI before packaging. No hidden scratch address is shared across calls.
    members.append(("void*", "status"))
    decl = " ".join(f"{t} a{i};" for i, (t, _) in enumerate(members))
    size = _size([t for t, _ in members])
    submission = f"""    auto call = Call::current;
    TORCH_CHECK(call && !call->fired, "missing or repeated split launch");
    call->fired = true;
    const auto function = call->fn;
    auto status = at::empty({{8}}, t0.options().dtype(at::kByte));
    c10_npu::NPUCachingAllocator::recordStream(status.storage().data_ptr(), current);
    struct Packed {{ {decl} }};
    static_assert(sizeof(Packed) == {size});
    Packed args{{{", ".join(values)}, status.data_ptr()}};
    command.SetCustomHandler([function, blocks, stream, args]() mutable {{
        return static_cast<int>(aclrtLaunchKernelWithHostArgs(
            function, blocks, stream, nullptr, &args, sizeof(args), nullptr, 0));
    }});"""
    before, tail = host.split(bridge)
    _, tail = tail.split(";\n", 1)
    start = tail.index("    command.SetCustomHandler(")
    end = tail.index("\n    command.Run();", start)
    tail = tail[:start] + submission + tail[end:]
    hook = '    m.def("' + name + '", &vllm_ascend::'
    if tail.count(hook) != 1:
        raise ValueError("expected one generated binding")
    left, right = tail.split(hook)
    entry, guard = right.split(",", 1)
    meta = '    m.attr("program_abi") = 1;\n    m.attr("abi") = 1;\n    m.attr("kind") = "ascend_split";\n'
    return device, (before + _SCOPE + left + meta + '    m.def("' + name +
                    '", hr_private::wrap(&vllm_ascend::' + entry + '),' + guard)


def _size(types):
    # The supported direct ABI consists solely of 64-bit pointers and
    # flat 32-bit scalar fields. The C++ compiler checks the layout too.
    size = 0
    for t in types:
        if t not in ("void*", "int32_t", "uint32_t", "float"):
            raise ValueError("unsupported split parameter type")
        width = 8 if t == "void*" else 4
        size += (-size) % width + width
    return size


def _attest(kernel, symbol, stub, data, report):
    """The installed compiler, not the input file alone, identifies the ABI."""
    if (data[:7] != b"\x7fELF\x02\x01\x01" or data[16:20] != b"\x02\x00\x29\x10"
            or not re.search(r"\bFUNC\s+GLOBAL\s+\w+\s+\d+\s+" + re.escape(symbol) + "$", report, re.M)
            or "There are no relocations in this file." not in report):
        raise ValueError("expected a linked, single-entry AIV fatbin")
    params, = re.findall(r'extern "C" __global__ __aicore__ void ' + re.escape(symbol) + r"\(([^()]*)\)", kernel)
    abi = []
    for item in params.split(","):
        t, field = item.split()
        abi.append(("void*" if t == "GM_ADDR" else t, field))
    abi.append(("void*", "__ascendc_overflow"))
    actual = re.findall(r"^\s*alignas.*?\)\s+(\S+)\s+(\w+);\s*$", stub, re.M)
    if (abi != actual or stub.count("alignas(") != len(actual)
            or "__ascendc_overflow_status_size = 8;" not in stub
            or "aclrtlaunch_" + symbol + "(" not in stub):
        raise ValueError("unexpected generated CANN launch ABI")
    size = _size([t for t, _ in abi])
    words = re.findall(r"^\s*0x00000000\s+(\w{8})\b", report, re.M)
    if words != [size.to_bytes(4, "little").hex()]:
        raise ValueError("device parameter bytes disagree with the Host")


def _fatbin(src, out, kernel, symbol):
    build, project = out / "cmake", out / "fatbin-source"
    project.mkdir(mode=0o700)
    rel = kernel.relative_to(src).as_posix()
    if not re.fullmatch(r"csrc/[\w/]+\.cpp", rel):
        raise ValueError("unexpected project input path")
    # No checkout CMake files or callbacks. The release image supplies all
    # generation, kernel compilation and final Device linking.
    cmake = f"""cmake_minimum_required(VERSION 3.18)
project(hr_fatbin LANGUAGES CXX C)
set(ASCEND_CANN_PACKAGE_PATH "$ENV{{ASCEND_HOME_PATH}}")
set(SOC_VERSION "$ENV{{SOC_VERSION}}")
include("${{ASCEND_CANN_PACKAGE_PATH}}/{_CMAKE}")
ascendc_fatbin_library(device "${{HR_SOURCE}}/{rel}")
"""
    (project / "CMakeLists.txt").write_text(cmake, encoding="utf-8")
    env = dict(os.environ, LC_ALL="C", SOC_VERSION=os.environ.get("SOC_VERSION") or os.environ.get("ASCEND_SOC_VERSION", ""))
    for argv in (["cmake", "-S", str(project), "-B", str(build), "-DHR_SOURCE=" + str(src),
                  "-DCMAKE_INSTALL_PREFIX=" + str(out), "-DCMAKE_BUILD_TYPE=Release"],
                 ["cmake", "--build", str(build), "-j2"]):
        print("HR_NATIVE_COMMAND " + json.dumps(argv), file=sys.stderr, flush=True)
        subprocess.run(argv, check=True, env=env)
    stub = (build / "auto_gen/device/host_stub.cpp").read_text(encoding="utf-8")
    obj = out / "fatbin/device/device.o"
    data = obj.read_bytes()
    info = subprocess.check_output(["readelf", "-r", "-s", "-W", "-x", "__CCE_KernelArgSize", str(obj)],
                                   text=True, env=env)
    _attest(kernel.read_text(encoding="utf-8"), symbol, stub, data, info)
    return data


def split_build(src, out, module, symbol):
    """Run with -I using only distribution recipe files, never workspace modules."""
    if not can_build():
        raise ValueError("missing split build tools or unsupported CANN target")
    managed = Path(__file__).resolve().parent
    recipe = runpy.run_path(str(managed / "ascend_build.py"))
    bundle = runpy.run_path(str(managed.parent / "live/bundle.py"))
    if recipe["architecture"](Path(os.environ["ASCEND_HOME_PATH"]), os.environ) != "dav-3510":
        raise ValueError("standalone AIV kernels require dav-3510")
    kernel, = [p for p in src.rglob("*.cpp") if recipe["_device"](p.name, p.read_bytes())]
    if not re.fullmatch(r"hr_" + re.escape(kernel.stem) + r"_[a-f0-9]{20}", symbol):
        raise ValueError("private symbol differs from its frozen project")
    folder = out / "host"
    folder.mkdir(mode=0o700)
    # The generated Host has no reference to a statically linked Device.
    # Build independent outputs concurrently, then package both or neither.
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(_fatbin, src, out, kernel, symbol)
        recipe["build"](src, folder, module, project=True, host_only=True)
        device = pending.result()
    image, = folder.glob("*.so")
    row, payload = bundle["pack"](image.read_bytes(), device, symbol=symbol, blocks=1, module=module,
                                  entry=kernel.stem, binding="ascend-split", kind="ascend_split", abi=1)
    (out / (row["sha256"] + ".hrp")).write_bytes(payload)
    (out / (row["sha256"] + ".json")).write_text(json.dumps(row, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    split_build(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4])
