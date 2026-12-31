"""Private direct launches for flat Ascend C projects with optional per-call scratch.

Read only frozen source bytes. Keep the project's shape checks, Torch adapter,
tiling function and device implementation. Replace the registration boundary,
never load the original op library in the controller or run its build scripts.
"""
import ast
import re
from dataclasses import dataclass
from hashlib import sha256

_ROOT = re.compile(r"csrc/[a-z][a-z0-9_]*/([a-z][a-z0-9_]{0,63})")
_PROJECT = re.compile(r"(csrc/[a-z][a-z0-9_]*/[a-z][a-z0-9_]{0,63})/(?:op_host/|op_kernel/)?\w+\.(?:cpp|h|hpp)")
_SCALAR = r"int32_t|uint32_t|float"
_NAME = r"[A-Za-z_]\w*"
_INCLUDE = '#include "../../aclnn_torch_adapter/op_api_common.h"'
_REGISTER = re.compile(r"\b(?:OP_ADD|IMPL_OP\w*|REGISTER_\w+|PYBIND11_MODULE)\s*\(")
_REGISTRY = re.compile(r'(?m)^\s*#include "(?:register/op_impl_registry|tiling/platform/platform_ascendc)\.h"\s*$')


def _require(test, message):
    if not test:
        raise ValueError(message)


def _once(pattern, data):
    result = re.findall(pattern, data)
    _require(len(result) == 1, "expected exactly one " + pattern[:100])
    return result[0]


def _clean(data):
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", data, flags=re.DOTALL)


@dataclass(frozen=True)
class Project:
    root: str

    def __post_init__(self):
        _require(type(self.root) is str and _ROOT.fullmatch(self.root), "invalid Ascend C project")

    @property
    def name(self):
        return self.root.rsplit("/", 1)[1]

    @property
    def module(self):
        return "hr_ascend_" + self.name

    @property
    def paths(self):
        prefix = self.root + "/"
        host, kernel = prefix + "op_host/" + self.name, prefix + "op_kernel/" + self.name
        return {"adapter": prefix + self.name + "_torch_adpt.h", "definition": host + "_def.cpp",
                "shape": host + "_shape.h", "tiling": host + "_tiling.cpp", "schema": host + "_tiling.h",
                "kernel": kernel + ".cpp", "layout": kernel + "_tiling_data.h"}

    def matches(self, path):
        return path in self.paths.values() or (
            path.startswith(self.root + "/") and re.fullmatch(r"(?:op_kernel/|op_host/)?\w+\.h(?:pp)?",
                                                             path[len(self.root) + 1:]))

    def local_includes(self, path, data):
        # The stock ACLNN adapter is replaced, not compiled. All remaining
        # project includes go through the same frozen header resolver.
        return data.replace(_INCLUDE.encode(), b"") if path == self.paths["adapter"] else data

    def route(self, source):
        """Redirect a unique positional call. Leave feature and fallback checks in place."""
        tree = ast.parse(source)
        imports = [n for n in tree.body if isinstance(n, ast.Import)
                   if any(a.name == "torch" and not a.asname for a in n.names)]
        alias = "_hr_" + self.name
        _require(len(imports) == 1 and alias.encode() not in source, "ambiguous native import")
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        refs = []
        for node, parent in parents.items():
            if isinstance(node, ast.Attribute) and node.attr == self.name:
                _require(ast.unparse(node.value) == "torch.ops._C_ascend", "ambiguous native receiver")
                refs.append(node)
            elif isinstance(node, ast.Constant) and node.value == self.name:
                refs.append(node)
            elif ((isinstance(node, ast.Name) and node.id == "torch" and not isinstance(node.ctx, ast.Load))
                  or isinstance(node, ast.arg) and node.arg == "torch"
                  or isinstance(node, ast.alias) and (node.asname == "torch" or (
                      node.name == "torch" and not node.asname and parent is not imports[0]))):
                raise ValueError("ambiguous torch binding")
        _require(len(refs) == 1, "expected one original native reference")
        target = refs[0]
        if isinstance(target, ast.Constant):
            target = _getter_call(target, parents)
        call = parents[target]
        _require(isinstance(call, ast.Call) and call.func is target and not call.keywords
                 and not any(isinstance(a, ast.Starred) for a in call.args), "expected a single positional call")
        owner = _owner(call, parents)
        _require(isinstance(owner, ast.FunctionDef) and target.lineno > imports[0].end_lineno,
                 "expected a runtime native caller after import torch")
        # AST column offsets are UTF-8 byte offsets. Change only the call token
        # and the new import, retaining the original feature guards and comments.
        source.decode("utf-8")
        lines = source.splitlines(keepends=True)
        start = sum(map(len, lines[:target.lineno - 1])) + target.col_offset
        end = sum(map(len, lines[:target.end_lineno - 1])) + target.end_col_offset
        offset = sum(map(len, lines[:imports[0].end_lineno]))
        added = f"from {self.module} import {self.name} as {alias}\n".encode()
        result = source[:offset] + added + source[offset:start] + alias.encode() + source[end:]
        compile(result, "<native-caller>", "exec", dont_inherit=True)
        return result

    def render(self, blobs, *, split=False):
        """Return the staged build tree. The signed inputs remain the originals."""
        paths = self.paths
        _require(set(paths.values()) <= blobs.keys() and all(self.matches(k) for k in blobs),
                 "incomplete or mixed native project")
        spec = {k: blobs[p].decode("utf-8") for k, p in paths.items()}
        definition = _clean(spec["definition"])
        op = _once(r"\bOP_ADD\((\w+)\)\s*;", definition)
        _require(op == "".join(part.capitalize() for part in self.name.split("_"))
                 and 'AddConfig("ascend950")' in definition, "expected an Ascend 950 family")
        tensors, attrs = _signature(definition)
        layout = op + "TilingData"
        fields = _layout(op, layout, spec["schema"], spec["layout"])
        symbol = self.device_symbol({p: sha256(data).hexdigest() for p, data in blobs.items()})
        device, keys, scratch = _device(self.name, layout, fields, tensors, spec["kernel"], symbol)
        adapter = spec["adapter"]
        _require(adapter.count(_INCLUDE) == 1 and adapter.count("EXEC_NPU_CMD") == 1,
                 "expected one Torch adapter with one ACLNN dispatch")
        actual = _once(r"\bEXEC_NPU_CMD\(aclnn" + op + r"\s*,\s*([\w,\s]+)\)\s*;", adapter)
        args = [arg.strip() for arg in actual.split(",")]
        _require(len(args) == len(tensors) + len(attrs) and all(re.fullmatch(_NAME, arg) for arg in args),
                 "unexpected ACLNN dispatch argument list")
        entry = op[0].lower() + op[1:]
        _require(re.search(r"\binline\s+(?:at::)?Tensor\s+" + entry + r"\(", adapter),
                 "expected a matching Tensor entry in the adapter")
        adapter = re.sub(r"\bEXEC_NPU_CMD\(aclnn" + op + r"\s*,", "hr_private::dispatch(",
                         adapter.replace(_INCLUDE, ""))
        tiling = _REGISTRY.sub("", spec["tiling"])
        registration = r"IMPL_OP_OPTILING\(" + op + r"\)\.Tiling\((\w+)\)\s*;"
        tile = _once(registration, tiling)
        tiling = re.sub(registration, "", tiling)
        # The private context has one size_t slot. Validate the index before
        # calling any tiler, including when it takes a local pointer first.
        clean = _clean(tiling)
        slot = r"\bGetWorkspaceSizes\s*\(\s*1\s*\)"
        access = rf"(?:{slot}|\bworkspace)\s*\["
        workspace = re.findall(access + r"\s*0\s*\]\s*=\s*([^;]+);", clean)
        _require(len(workspace) == 1 and (workspace[0].strip() != "0") == scratch
                 and re.search(slot, clean)
                 and not re.search(r"\bGetWorkspaceSizes\b", re.sub(slot, "", clean))
                 and not re.search(access + r"(?!\s*0\s*\])", clean),
                 "expected one workspace size matching the raw scratch argument")
        for suffix in ("shape", "tiling"):
            _require(tiling.count(f'#include "{self.name}_{suffix}.h"') == 1, "missing host tiling input")
        _require(device.count(f'#include "{self.name}_tiling_data.h"') == 1,
                 "missing device tiling layout")
        host = _host(self.name, entry, layout, tile, tiling, tensors, attrs, fields, keys, scratch)
        if split:
            from .ascend_split import transform
            device, host = transform(self.name, device, host, tensors, fields, scratch)
        staged = dict(blobs)
        del staged[paths["definition"]]  # Read for schema only. Never link OP_ADD.
        staged.update({paths["adapter"]: adapter.encode(), paths["shape"]: _REGISTRY.sub("", spec["shape"]).encode(),
                       paths["schema"]: _schema(layout, fields).encode(), paths["tiling"]: host.encode(),
                       paths["kernel"]: device.encode()})
        for path, data in staged.items():
            # Only the generated module may declare a Python binding.
            text = data.decode().replace("PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)", "", 1) if (
                path == paths["tiling"]) else data.decode()
            _require(not _REGISTER.search(_clean(text)), "unexpected native registration in " + path)
        return staged

    def device_symbol(self, inputs):
        # Distinct Host/tiler revisions can coexist with identical Device
        # logic. Even these copies need different registered stub names.
        h = sha256()
        for path, value in sorted(inputs.items()):
            h.update(sha256(path.encode()).digest() + bytes.fromhex(value))
        return "hr_" + self.name + "_" + h.hexdigest()[:20]


def candidate(files):
    roots = {m[1] if (m := _PROJECT.fullmatch(f.path)) else None for f in files}
    if len(roots) != 1 or None in roots:
        return None
    project = Project(roots.pop())
    if any(not project.matches(f.path) or f.path.endswith("_a3.h") for f in files):
        return None
    operations = {f.operation for f in files}
    paths = {f.path for f in files}
    if operations == {"add"}:
        # A new project declares its full ABI. Never complete a partial new
        # project with the old project's registration or a missing host TU.
        if (len(paths) != len(files) or not set(project.paths.values()) <= paths
                or any(f.before or not f.after for f in files)):
            return None
    elif operations == {"add", "modify"}:
        # An existing kernel can extract helpers into a new project header.
        # _headers walks quoted includes and rejects unreachable additions.
        if (project.paths["definition"] in paths
                or any(f.operation == "add" and (f.path in project.paths.values() or f.before or not f.after)
                       for f in files)):
            return None
    elif operations != {"modify"} or project.paths["definition"] in paths:
        return None
    return project


def _owner(node, parents):
    while node in parents:
        node = parents[node]
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return node


def _getter_call(literal, parents):
    getter = parents[literal]
    _require(isinstance(getter, ast.Call) and ast.unparse(getter.func) == "getattr" and not getter.keywords
             and len(getter.args) == 3 and getter.args[1] is literal
             and ast.unparse(getter.args[0]) == "torch.ops._C_ascend" and ast.unparse(getter.args[2]) == "None",
             "expected getattr(torch.ops._C_ascend, name, None)")
    assign = parents[getter]
    _require(isinstance(assign, ast.Assign) and len(assign.targets) == 1
             and isinstance(assign.targets[0], ast.Name), "expected a local native binding")
    alias = assign.targets[0]
    fn = _owner(assign, parents)
    _require(isinstance(fn, ast.FunctionDef), "expected one local operator lookup")
    calls = []
    for node in ast.walk(fn):
        if node is alias or not isinstance(node, ast.Name) or node.id != alias.id:
            continue
        parent = parents[node]
        _require(_owner(node, parents) is fn and isinstance(node.ctx, ast.Load) and node.lineno > alias.lineno,
                 "ambiguous local native binding")
        if isinstance(parent, ast.Call) and parent.func is node:
            calls.append(node)
        elif not (isinstance(parent, ast.Compare) and parent.left is node and len(parent.ops) == 1
                  and isinstance(parent.ops[0], (ast.Is, ast.IsNot)) and ast.unparse(parent.comparators[0]) == "None"):
            raise ValueError("unsupported indirect native reference")
    _require(len(calls) == 1, "expected exactly one call through the local binding")
    return calls[0]


def _signature(source):
    """Only single-output ND inputs with a final runtime AIV budget are supported."""
    rows = re.findall(r'this->(Input|Output|Attr)\("(\w+)"\)([^;]+);', source)
    tensors, attrs, outputs = [], [], 0
    for kind, name, body in rows:
        if kind == "Attr":
            _require(outputs == 1 and ".AttrType(REQUIRED)" in body, "unsupported attribute")
            attrs.append((name, _once(r"\.(Int|Float)\(", body)))
        else:
            _require(not outputs and ".ParamType(REQUIRED)" in body and "ge::FORMAT_ND" in body,
                     "expected required ND tensors and a single output")
            types = set(re.findall(r"ge::DT_(\w+)", body))
            _require(types and types <= {"BF16", "FLOAT"}, "unsupported tensor dtype")
            tensors.append(types)
            outputs += kind == "Output"
    _require(2 <= len(tensors) <= 8 and 1 <= len(attrs) <= 16 and attrs[-1] == ("aiv_limit", "Int"),
             "expected a final AIV limit attribute")
    return tensors, attrs


def _layout(op, layout, header, device):
    """Reject new fields, packing or type changes unless both sides agree."""
    host = _clean(header)
    device = _clean(device)
    fields = re.findall(r"TILING_DATA_FIELD_DEF\((" + _SCALAR + r"),\s*(\w+)\)\s*;", host)
    _require(1 <= len(fields) <= 16 and len({k for _, k in fields}) == len(fields),
             "expected a flat tiling field list")
    expected = ("#pragma once\n#include \"register/tilingdata_base.h\"\nnamespace optiling {"
                + f"BEGIN_TILING_DATA_DEF({layout})"
                + "".join(f"TILING_DATA_FIELD_DEF({t},{k});" for t, k in fields)
                + f"END_TILING_DATA_DEF;REGISTER_TILING_DATA_CLASS({op},{layout})}}")
    flat = "#pragma once\n#include <cstdint>\nstruct " + layout + "{" + "".join(f"{t} {k};" for t, k in fields) + "};"
    _require(host.split() and re.sub(r"\s+", "", host) == re.sub(r"\s+", "", expected)
             and re.sub(r"\s+", "", device) == re.sub(r"\s+", "", flat),
             "host and device must use matching flat scalar tiling layouts")
    return fields


def _device(name, layout, fields, tensors, source, symbol):
    # All pointer arguments remain in original order. Pass each scalar by value
    # so neither an asynchronous tiling copy nor a temporary GM buffer is needed.
    signature = r'extern\s+"C"\s+__global__\s+__aicore__\s+void\s+' + name + r'\s*\(([^()]*)\)'
    params = [item.strip() for item in _once(signature, source).split(",")]
    _require(len(params) == len(tensors) + 2 and all(re.fullmatch(r"GM_ADDR\s+\w+", p) for p in params)
             and params[-2:] == ["GM_ADDR workspace", "GM_ADDR tiling"]
             and source.count("__global__") == 1 and "KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)" in source,
             "expected one vector kernel with trailing workspace and tiling")
    keys = sorted(set(re.findall(r"\bTILING_KEY_IS\((\d+)\)", _clean(source))))
    _require(1 <= len(keys) <= 32 and all(int(k) < 2**32 for k in keys), "unsupported tiling keys")
    scalars = ["uint32_t hr_key", *(f"{t} hr_{k}" for t, k in fields)]
    body = _clean(re.sub(signature, "", source))
    scratch = bool(re.search(r"\bworkspace\b", body))
    _require(not re.search(r"\b(?:GetUserWorkspace|SetSysWorkspace|GetSysWorkSpacePtr)\b", body),
             "system workspace requires the original runtime adapter")
    args = [*params[:len(tensors) + int(scratch)], *scalars]
    source = re.sub(signature, 'extern "C" __global__ __aicore__ void ' + symbol + "(" + ", ".join(args) + ")", source)
    registration = f"REGISTER_TILING_DEFAULT({layout});"
    _require(source.count(registration) == 1, "missing default tiling declaration")
    source = source.replace(registration, "")
    source = re.sub(r"\bTILING_KEY_IS\((\d+)\)", r"(hr_key == \1u)", source)
    source = re.sub(r"\bGET_TILING_DATA\((\w+),\s*tiling\)",
                    layout + r" \1{" + ", ".join("hr_" + k for _, k in fields) + "}", source)
    _require(not re.search(r"\b(?:tiling|GET_TILING_DATA|TILING_KEY_IS)\b", _clean(source)),
             "unsupported direct tiling or key access")
    slots = range(len(tensors) + int(scratch))
    wrapper = [*(f"void *p{i}" for i in slots), *scalars, "uint32_t blocks", "void *stream"]
    call = [*(f"(uint8_t *)p{i}" for i in slots), "hr_key", *("hr_" + k for _, k in fields)]
    return (source + '\nextern "C" void hr_run_' + name + "(" + ", ".join(wrapper) + ") {\n    "
            + symbol + "<<<blocks, nullptr, stream>>>(" + ", ".join(call) + ");\n}\n"), keys, scratch


def _schema(layout, fields):
    setters = "\n".join(f"    void set_{k}({t} v) {{ this->{k} = v; hr_fields |= {1 << i}u; }}"
                        for i, (t, k) in enumerate(fields))
    return f"""#pragma once
namespace optiling {{
struct {layout} : ::{layout} {{
    uint32_t hr_fields = 0;
{setters}
    size_t GetDataSize() const {{ return sizeof(::{layout}); }}
    void SaveToBuffer(::{layout}* dst, size_t cap) const {{
        TORCH_CHECK(dst && cap == GetDataSize() && hr_fields == {(1 << len(fields)) - 1}u,
                    "unexpected or incomplete private tiling data");
        *dst = *this;
    }}
}};
}}
"""


# These narrow, local types implement only the shape, scalar and grid queries
# used by flat tilers. They do not inherit, cast to or register CANN objects.
_CONTEXT = r"""
namespace ge {
enum graphStatus {GRAPH_SUCCESS, GRAPH_FAILED};
constexpr auto DT_FLOAT = at::kFloat;
}
namespace platform_ascendc {
enum class SocVersion {ASCEND950};
struct PlatformAscendC {
    explicit PlatformAscendC(const uint32_t* count) : cores(*count) {}
    uint32_t GetCoreNumAiv() const { return cores; }
    SocVersion GetSocVersion() const { return SocVersion::ASCEND950; }
    uint32_t cores;
};
}
namespace gert {
struct Shape {
    const at::Tensor* tensor;
    const Shape& GetStorageShape() const { return *this; }
    size_t GetDimNum() const { return tensor->dim(); }
    int64_t GetDim(size_t i) const { return tensor->size(i); }
    int64_t GetShapeSize() const { return tensor->numel(); }
    auto GetDataType() const { return tensor->scalar_type(); }
};
struct RuntimeAttrs {
    std::array<std::variant<int64_t, float>, kAttrs> items;
    template <typename T> const T* GetAttrPointer(size_t i) const {
        return i < items.size() ? std::get_if<T>(&items[i]) : nullptr;
    }
    const int64_t* GetInt(size_t i) const { return GetAttrPointer<int64_t>(i); }
};
struct TilingContext {
    std::array<Shape, kInputs> inputs;
    RuntimeAttrs attrs;
    uint32_t cores, blocks;
    uint64_t key = UINT64_MAX;
    size_t workspace = SIZE_MAX, bytes = 0;
    Layout data{};
    const Shape* GetInputShape(size_t i) const { return i < inputs.size() ? &inputs[i] : nullptr; }
    const Shape* GetInputDesc(size_t i) const { return GetInputShape(i); }
    const RuntimeAttrs* GetAttrs() const { return &attrs; }
    const uint32_t* GetPlatformInfo() const { return &cores; }
    void SetBlockDim(uint32_t n) { blocks = n; }
    void SetTilingKey(uint64_t k) { key = k; }
    size_t* GetWorkspaceSizes(size_t n) { return n == 1 ? &workspace : nullptr; }
    TilingContext* GetRawTilingData() { return this; }
    size_t GetCapacity() const { return sizeof(Layout); }
    Layout* GetData() { return &data; }
    void SetDataSize(size_t n) { bytes = n; }
};
}
"""


def _host(name, entry, layout, tile, tiling, tensors, attrs, fields, keys, scratch):
    indices = range(len(tensors))
    inputs = range(len(tensors) - 1)
    parameters = [*(f"const at::Tensor& t{i}" for i in inputs),
                  *(("int64_t" if kind == "Int" else "float") + f" a{i}" for i, (_, kind) in enumerate(attrs)),
                  f"const at::Tensor& t{len(inputs)}"]
    slots = range(len(tensors) + int(scratch))
    types = [*("void*" for _ in slots), "uint32_t", *(t for t, _ in fields), "uint32_t", "void*"]
    actual = [*(f"p{i}" for i in slots), "key", *(f"data.{k}" for _, k in fields), "blocks", "stream"]
    dtype = {"BF16": "at::kBFloat16", "FLOAT": "at::kFloat"}
    checks = []
    for i, allowed in enumerate(tensors):
        test = " || ".join(f"t{i}.scalar_type() == {dtype[k]}" for k in sorted(allowed))
        checks.append(f"""    TORCH_CHECK(t{i}.device() == t0.device() && t{i}.is_contiguous() && ({test}),
                "unexpected direct launch tensor {i}");
    c10_npu::NPUCachingAllocator::recordStream(t{i}.storage().data_ptr(), current);
    void* p{i} = t{i}.data_ptr();""")
    # Match the original ACLNN adapter: let Torch own storage, including during
    # capture. Never carry an address across calls, shapes or graph generations.
    if scratch:
        checks.append(f"""    TORCH_CHECK(context.workspace > 0 && context.workspace <= INT64_MAX,
                "invalid direct workspace size");
    auto scratch = at::empty({{static_cast<int64_t>(context.workspace)}}, t0.options().dtype(at::kByte));
    c10_npu::NPUCachingAllocator::recordStream(scratch.storage().data_ptr(), current);
    void* p{len(tensors)} = scratch.data_ptr();""")
    else:
        checks.append('    TORCH_CHECK(context.workspace == 0, "unexpected workspace");')
    init = [*(f"context.inputs[{i}].tensor = &t{i};" for i in inputs),
            *(f"context.attrs.items[{i}] = a{i};" for i in range(len(attrs)))]
    valid_keys = " || ".join(f"context.key == {k}u" for k in keys)
    return f"""#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/framework/utils/OpAdapter.h>
#include <acl/acl.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <variant>
#include "../op_kernel/{name}_tiling_data.h"
extern "C" void hr_run_{name}({", ".join(types)});
namespace hr_private {{
using Layout = ::{layout};
static_assert(sizeof(Layout) == {4 * len(fields)});
constexpr size_t kInputs = {len(inputs)}, kAttrs = {len(attrs)};
{_CONTEXT}
{tiling}
void dispatch({", ".join(parameters)}) {{
    const auto current = c10_npu::getCurrentNPUStream();
    TORCH_CHECK(t0.device().type() == c10::DeviceType::PrivateUse1 &&
                t0.device().index() == current.device_index(), "expected the current NPU");
    gert::TilingContext context{{}};
    {" ".join(init)}
    TORCH_CHECK(aclrtGetResInCurrentThread(ACL_RT_DEV_RES_VECTOR_CORE, &context.cores) == ACL_SUCCESS
                && context.cores > 0, "cannot query available vector cores");
    TORCH_CHECK(optiling::{tile}(&context) == ge::GRAPH_SUCCESS &&
                context.bytes == sizeof(Layout) && context.blocks > 0 && context.blocks <= context.cores &&
                ({valid_keys}), "invalid or unsupported private tiling");
{chr(10).join(checks)}
    const Layout data = context.data;
    const auto key = static_cast<uint32_t>(context.key);
    const auto blocks = context.blocks;
    auto stream = current.stream();
    at_npu::native::OpCommand command;
    command.Name("Hr{layout.removesuffix('TilingData')}");
    command.SetCustomHandler([=]() {{
        hr_run_{name}({", ".join(actual)});
        return 0;
    }});
    command.Run();
}}
}}
#include "../{name}_torch_adpt.h"
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {{
    m.def("{name}", &vllm_ascend::{entry}, pybind11::call_guard<pybind11::gil_scoped_release>());
}}
"""
