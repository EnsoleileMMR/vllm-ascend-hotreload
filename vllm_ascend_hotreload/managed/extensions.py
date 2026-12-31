"""Content-addressed Python extensions supplied by an enrolled build directory."""
import ast
import json
import re
from hashlib import sha256

from ..live import bundle
from .planner import Rejected

_LIMIT = 16384


def _object(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("duplicate key")
    return row


def _name(value):
    return type(value) is str and re.fullmatch("[a-zA-Z][a-zA-Z0-9_]{0,95}", value)


def _sha(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value)


def parse(data):
    try:
        if len(data) > _LIMIT:
            raise ValueError("oversized manifest")
        row = json.loads(data, object_pairs_hook=_object)
        fields = {"module", "entry", "entries", "kind", "abi", "tile", "sha256", "inputs", "program", "binding"}
        if (type(row) is not dict or row.keys() - fields
                or not all(_name(row.get(k)) for k in ("module", "kind"))
                or not _sha(row.get("sha256"))
                or type(row.get("abi")) is not int or row["abi"] != 1
                or "tile" in row and (type(row["tile"]) is not int or row["tile"] <= 0)
                or type(row.get("inputs", {})) is not dict
                or not all(_sha(value) for value in row.get("inputs", {}).values())):
            raise ValueError("invalid extension fields")
        if row.get("binding") == "ascend-split":
            if "program" not in row:
                raise ValueError("missing split program")
        elif "binding" in row:
            if (row["binding"] != "pybind11" or row["kind"] != "pybind11"
                    or {"tile", "program", "entry"} & row.keys()):
                raise ValueError("invalid standalone pybind11 extension")
        elif not re.fullmatch("rsi_[A-Za-z0-9_]+", row["module"]):
            raise ValueError("invalid extension module name")
        entries = row.get("entries", [row.get("entry")])
        if (("entries" in row) == ("entry" in row) or type(entries) is not list
                or not 1 <= len(entries) <= 128 or not all(map(_name, entries))
                or len(set(entries)) != len(entries)):
            raise ValueError("invalid extension entry list")
        if "program" in row:
            bundle.validate(row)
        return row
    except (RecursionError, ValueError) as exc:
        raise Rejected("INVALID_NATIVE_ARTIFACT", "expected one reviewed v1 extension manifest") from exc


def manifests(snapshot):
    """Require exact coverage of changed build inputs. Never run a build from a diff."""
    rows, inputs, covered = {}, {}, {}
    for f in snapshot.files:
        if f.role == "extension":
            row = parse(f.after)
            name = row["module"]
            if (f.operation != "add" or f.path != "hr-ops/" + name + ".json"
                    or name in rows or len(rows) >= 8):
                raise Rejected("INVALID_NATIVE_ARTIFACT", f.path)
            rows[name] = row
            for path, value in row.get("inputs", {}).items():
                if covered.setdefault(path, value) != value:
                    raise Rejected("ARTIFACT_MISMATCH", path)
        elif f.role == "native":
            if f.operation == "delete" or f.path.endswith(".so"):
                raise Rejected("NATIVE_PACKAGE_REQUIRED", f.path)
            inputs[f.path] = sha256(f.after).hexdigest()
    if inputs != covered:
        raise Rejected("NATIVE_PACKAGE_REQUIRED", "native source changes need matching reviewed build inputs")
    return rows


def bind(snapshot, modules, imports, reached):
    """Bind an added or redirected import to a verified direct native call."""
    images = manifests(snapshot)
    bound = {}
    if not images:
        return bound
    for module in modules.values():
        for key, (name, entry) in module.imports.items():
            if name not in images:
                continue
            symbol = module.name + "." + key
            image = images[name]
            allowed = image.get("entries", [image.get("entry")])
            if imports.get(symbol) not in ("add", "modify") or symbol not in reached or entry not in allowed:
                raise Rejected("UNRESOLVED_NATIVE_IMPORT", symbol)
            direct = {child.func for fn in module.defs.values() for child in ast.walk(fn)
                      if isinstance(child, ast.Call) and isinstance(child.func, ast.Name) and child.func.id == key}
            if not direct or any(isinstance(node, ast.Name) and node.id == key and node not in direct
                                 for node in ast.walk(module.tree)):
                raise Rejected("UNRESOLVED_NATIVE_IMPORT", "use a direct call to " + symbol)
            bound[symbol] = {**image, "entry": entry}
    unused = images.keys() - {row["module"] for row in bound.values()}
    if unused:
        raise Rejected("UNREACHED_ARTIFACT", min(unused))
    return dict(sorted(bound.items()))


def _receipt(row):
    # A single build receipt can approve several exported entry points. The
    # signed source bundle additionally selects one entry per Python binding.
    if "entries" not in row or "entry" not in row:
        return row
    if row["entry"] not in row["entries"]:
        raise Rejected("ARTIFACT_MISMATCH", "entry not covered by native build receipt")
    return {k: v for k, v in row.items() if k != "entry"}


def suffix(row):
    return ".hrp" if "program" in row else ".so"


def check_payload(payload, row):
    from ..live import approved
    if "program" in row:
        bundle.unpack(payload, row)
    else:
        approved._check_entry("native", payload)


def checked_image(workspace, row, *, build_root=None):
    """Authenticate against the operator's private build receipt, never data in Git alone."""
    from ..live import approved
    if isinstance(build_root, dict):
        build_root = build_root.get(row["module"])
        if build_root is None:
            raise Rejected("ARTIFACT_MISMATCH", "no build for native module " + row["module"])
    if workspace.native_root is None and build_root is None:
        raise Rejected("NATIVE_NOT_ENROLLED", "enroll a reviewed build directory with --native-dir")
    if "binding" in row and build_root is None:
        raise Rejected("NATIVE_PACKAGE_REQUIRED", "generated native imports require a verified source build")
    try:
        root = approved._private(build_root if build_root is not None else workspace.native_root)
        key = row["sha256"]
        receipt = parse(approved._read(root / (key + ".json"), _LIMIT, secret=True))
        payload = approved._read(root / (key + suffix(receipt)), approved._LIMIT["native"], secret=True)
        if receipt != _receipt(row) or sha256(payload).hexdigest() != key:
            raise Rejected("ARTIFACT_MISMATCH", "native build or its ABI changed")
        check_payload(payload, receipt)
        return payload
    except (OSError, ValueError) as exc:
        raise Rejected("INVALID_NATIVE_ARTIFACT", "need private digest-named .so or .hrp and .json files") from exc


def publish(workspace, artifacts, *, build_root=None):
    from ..live import approved
    images, size = {}, 0
    for symbol, row in artifacts.items():
        if len(symbol) > 500:
            raise Rejected("INVALID_NATIVE_ARTIFACT", "native binding path too long")
        digest = row["sha256"]
        if digest not in images:
            images[digest] = _receipt(row), checked_image(workspace, row, build_root=build_root)
        receipt, payload = images[digest]
        if receipt != _receipt(row):
            raise Rejected("ARTIFACT_MISMATCH", "conflicting declarations for the same native build")
        # Grants contain the bytes and are signed for each binding separately.
        size += len(payload)
        if size > approved._LIMIT["native"]:
            raise Rejected("PACKAGE_TOO_LARGE", "combined native grants exceed 64 MiB")
    for symbol, row in artifacts.items():
        _, payload = images[row["sha256"]]
        approved._publish_payload(workspace.store, workspace._signer, workspace.profile, "native",
                                  "extensions." + symbol, payload, bundle.image_abi(row))
