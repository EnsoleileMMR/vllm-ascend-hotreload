"""Read-only inspection of a new process launched with a private source snapshot."""
import hashlib
import os
from pathlib import Path
import sys
from types import ModuleType

from .ipc import MANAGED, decode, encode

MANIFEST = "ASCEND_HOTRELOAD_BOOT_MANIFEST"


def enroll(env, snapshot):
    files = []
    for item in snapshot.files:
        if item.role in ("support", "native"):
            continue
        if item.role == "extension":
            from .extensions import parse
            data = parse(item.after)
            name = data["module"]
            if "program" in data:
                from ..live.cold_program import stub
                files.append({"module": name, "path": name + ".py", "sha256": hashlib.sha256(stub(data)).hexdigest(),
                              "program": data["sha256"]})
            else:
                files.append({"module": name, "path": name + ".so", "sha256": data["sha256"]})
            continue
        path = item.path.removeprefix("src/")
        module = path[:-3].replace("/", ".").removesuffix(".__init__")
        files.append({"module": module, "path": path, "sha256": item.manifest()["target"]})
    if len({f["module"] for f in files}) != len(files):
        raise ValueError("more than one changed file maps to a module")
    payload = encode({"snapshot": snapshot.id, "files": files})
    if len(payload) > 65536:
        raise ValueError("cold source manifest exceeds 64 KiB")
    env[MANIFEST] = payload.decode()
    return files


def inspect_worker():
    """Do not import lazy modules, execute descriptors, read arbitrary paths or synchronize devices."""
    data = decode(os.environ[MANIFEST].encode())
    root = Path(os.environ[MANAGED]) / "cold"
    modules = {}
    for item in data["files"]:
        name = item["module"]
        loaded = sys.modules.get(name)
        if item["sha256"] is None:
            modules[name] = "removed" if loaded is None and not (root / item["path"]).exists() else "still_present"
            continue
        if loaded is None:
            modules[name] = "not_loaded"
            continue
        if not isinstance(loaded, ModuleType):
            modules[name] = "different_origin"
            continue
        location = ModuleType.__getattribute__(loaded, "__dict__").get("__file__")
        path = root / item["path"]
        try:
            if not location or not path.is_relative_to(root) or Path(location).resolve(strict=True) != path:
                modules[name] = "different_origin"
            elif path.resolve(strict=True) != path or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                modules[name] = "changed_file"
            elif "program" in item and (
                    path.with_suffix(".hrp").resolve(strict=True) != path.with_suffix(".hrp")
                    or hashlib.sha256(path.with_suffix(".hrp").read_bytes()).hexdigest() != item["program"]):
                modules[name] = "changed_file"
            else:
                modules[name] = "loaded"
        except (OSError, ValueError, RuntimeError, TypeError):
            modules[name] = "unreadable"
    return {"snapshot": data["snapshot"], "modules": modules}


async def check(control):
    from ..live.transaction import ranks, Refused, Uncertain
    from .profile import lifecycle_blocker
    if control.quarantined or control.lock.locked():
        return {"code": "RECOVERY_REQUIRED" if control.quarantined else "BUSY"}
    async with control.lock:
        blocker = await lifecycle_blocker(control.client)
        if blocker:
            return {"code": "BUSY", "reason": blocker}
        try:
            rows = await ranks(control, "boot_status")
        except (Refused, Uncertain):
            return {"code": "UNAVAILABLE", "reason": "incomplete Worker inventory"}
        return {"code": "OK", "workers": [{"rank": r["rank"], "snapshot": r["snapshot"],
                                            "modules": r["modules"]} for r in rows]}


def report(reply, policy, topology):
    if reply.get("code") != "OK":
        return reply
    names = {f["module"] for f in policy["_files"]}
    count = topology.get("dp", 1) * topology["tp"] * topology.get("pcp", 1)
    rows = reply.get("workers")
    if (not names or not isinstance(rows, list) or len(rows) != count
            or any(not isinstance(row, dict) or type(row.get("rank")) is not int or row["rank"] != i
                   or row.get("snapshot") != policy["snapshot"] or not isinstance(row.get("modules"), dict)
                   or set(row["modules"]) != names for i, row in enumerate(rows))):
        return {"code": "UNAVAILABLE", "reason": "inconsistent cold Worker manifests"}
    expected = {f["module"]: "removed" if f.get("sha256", "present") is None else "loaded"
                for f in policy["_files"]}
    values = ["loaded" if state == expected[name] else "not_loaded" if state == "not_loaded"
              and expected[name] == "loaded" else "mismatch"
              for row in rows for name, state in row["modules"].items()]
    if any(s not in ("loaded", "not_loaded") for s in values):
        code = "BOOT_MISMATCH"
    else:
        code = "BOOT_INCOMPLETE" if "not_loaded" in values else "OK"
    return {"code": code, "scope": "worker_module_origins", "snapshot": policy["snapshot"],
            "files": policy["_files"], "workers": rows}
