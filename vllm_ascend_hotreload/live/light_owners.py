"""Check already-resolved owners while a LIGHT transaction owns admission."""
from types import ModuleType
import sys

from .discovery import check_owners as inventory_check


def check(runner, worker, members):
    # Resolution already enumerated receivers, aliases and sharing at prepare.
    # Re-read actual roots. Never accept a cached object ID without its live path.
    other, modules = [], {}
    for member in members:
        obj = member.target.owner
        path = member.site.rpartition(".")[0]
        if type(obj) is ModuleType:
            current = sys.modules.get(obj.__name__)
        elif path == "runner":
            current = runner
            if getattr(worker, "model_runner", runner) is not runner:
                raise ValueError("model runner changed")
        elif path == "worker":
            current = worker
        elif path == "model" or path.startswith("model."):
            modules[path] = member
            continue
        else:
            other.append(member)
            continue
        if current is not obj:
            raise ValueError("discovered owner replaced or removed")
    if modules:
        # Preserve canonical torch module names and reject newly shared roots.
        by_id = {id(m.target.owner): path for path, m in modules.items()}
        seen = set()
        for key, obj in runner.get_model().named_modules(remove_duplicate=False):
            path = by_id.get(id(obj))
            if path is None:
                continue
            label = "model." + key if key else "model"
            if label != path or path in seen:
                raise ValueError("model receiver moved or shared")
            seen.add(path)
        other.extend(member for path, member in modules.items() if path not in seen)
    if other:
        # Arbitrary non-module fields still require the full bounded walk.
        inventory_check(runner, worker, other)
