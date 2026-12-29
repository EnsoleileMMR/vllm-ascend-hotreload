"""Offline Triton dependency census. Never import the package being inspected.

Run python -m tools.triton_coverage /path/to/vllm_ascend --check-plans > coverage.csv
The route is a source-level candidate only. Device execution still needs proof.
"""
import argparse
import ast
from collections import defaultdict, deque
import csv
from pathlib import Path
import sys

from vllm_ascend_hotreload.managed import changes, restart, source


def _kernels(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and any(
                ast.unparse(d.func if isinstance(d, ast.Call) else d) == "triton.jit"
                for d in node.decorator_list):
            yield node


def _plan(symbol, line, files, paths):
    """Probe the real joint resolver using an inert edit, entirely in memory."""
    module = symbol.rpartition(".")[0]
    row = files[module]
    tree = ast.parse(row.before)
    node = next(fn for fn in _kernels(tree) if fn.lineno == line)
    node.body.append(ast.Pass())
    probe = restart.File(row.path, row.before, ast.unparse(tree).encode())
    snapshot = restart.Snapshot("offline", (probe, *(files[n] for n in sorted(paths - {module}))))
    try:
        entries, bundle = changes.analyze_group(snapshot)
    except restart.NeedsRebuild as exc:
        item = exc.report["blockers"][0]
        return item["code"], item.get("reason", ""), "", ""
    return ("PLANNED", "", " | ".join(edit.module + "." + edit.qualname for edit, _ in entries),
            " | ".join(bundle["launches"]))


def _binding_sites(linked, universe, modules, files, *, startup):
    """Point at retained references for review. Never count them as observed launches."""
    sites = set()
    for symbol in linked & universe.keys():
        parent, key = universe[symbol]
        tree = modules[parent].tree
        nodes = restart._eager_expressions(tree.body) if startup else (tree,)
        for stmt in nodes:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Dict):
                    for label, value in zip(node.keys, node.values):
                        if isinstance(value, ast.Name) and value.id == key and label is not None:
                            sites.add(f"{files[parent].path}:{value.lineno} registry[{ast.unparse(label)}]")
                elif (isinstance(node, ast.Assign) and isinstance(node.value, ast.Name)
                      and node.value.id == key):
                    for target in node.targets:
                        sites.add(f"{files[parent].path}:{node.lineno} {ast.unparse(target)}")
                elif isinstance(node, ast.Call) and any(
                        isinstance(arg, ast.Name) and arg.id == key for arg in node.args):
                    sites.add(f"{files[parent].path}:{node.lineno} {ast.unparse(node.func)}(...)")
    return " | ".join(sorted(sites))


def census(root, *, check_plans=False):
    declarations, modules, problems, files = {}, {}, {}, {}
    # Collect the source once. Include Python-only importers of kernel helpers.
    for path in sorted(root.rglob("*.py")):
        data = path.read_bytes()
        name = path.relative_to(root.parent).as_posix()
        row = restart.File(name, data, data)
        tree = ast.parse(data, filename=name)
        functions = list(_kernels(tree))
        mod = name[:-3].replace("/", ".").removesuffix(".__init__")
        for fn in functions:
            declarations[name, fn.lineno] = (mod + "." + fn.name, fn, fn in tree.body)
        if not functions and b"triton" not in data and b"kernel" not in data:
            continue
        try:
            modules[mod] = changes._parse(row, data)
            files[mod] = row
        except (changes.Rejected, ValueError, ImportError) as exc:
            problems[mod] = getattr(exc, "code", "UNRESOLVED_IMPORT")
    universe = changes._owners(modules)
    edges, _, startup, _ = changes._edges(modules, universe)
    startup = changes._closure(edges, startup)
    reverse, launches = defaultdict(set), defaultdict(set)
    for name, deps in edges.items():
        for dep in deps:
            reverse[dep].add(name)
    for mod in modules.values():
        for key, fn in mod.defs.items():
            _, direct = changes._names(mod, key, fn.body, universe)
            for dep in direct:
                launches[dep].add(mod.name + "." + key)
    kernels = {symbol for symbol, _, _ in declarations.values()}

    def route(symbol):
        queue = deque([(symbol, [])])
        seen = {symbol}
        paths, first = set(), []
        while queue:
            item, path = queue.popleft()
            if launches[item] and not first:
                first = path + [min(launches[item])]
            for caller in sorted(reverse[item] - seen):
                owner, field = universe[caller]
                paths.add(owner)
                if caller in kernels or field in modules[owner].imports:
                    queue.append((caller, path + [caller]))
                    seen.add(caller)
        # Include the imported launcher's declaration when classifying passive
        # registrations. A bare import is insufficient to prove its constructor.
        paths.add(symbol.rpartition(".")[0])
        for name in tuple(paths):
            if name in modules:
                paths.update(parent for parent in changes.warmup_sources(modules[name], seen) if parent in modules)
        return first, paths, seen

    for (path, line), (symbol, fn, direct) in declarations.items():
        mod = symbol.rpartition(".")[0]
        chain, paths, linked = route(symbol)
        supported = source.joint_jit(fn)
        blocker = problems.get(mod, "")
        if not supported:
            blocker = "UNRECOGNIZED_DECORATOR"
        elif symbol not in universe and not blocker:
            blocker = "UNRESOLVED_OWNER"
        elif symbol in startup:
            blocker = "CHECK_STARTUP_BINDINGS"
        elif not chain and not blocker:
            blocker = "LOOKUP_LIVE_CONSUMERS"
        row = {"file": path, "line": line, "symbol": symbol, "scope": "module" if direct else "guarded",
               "recognized": int(supported), "route": " -> ".join(chain), "next_check": blocker or "VERIFY_LAUNCH"}
        if check_plans:
            result = (_plan(symbol, line, files, paths) if supported and mod in files and symbol in universe
                      else (blocker, "", "", ""))
            row.update(zip(("joint_plan", "reason", "python_entries", "planned_launchers"), result))
            row["binding_sites"] = ""
            if result[0] in ("INITIALIZER_DEPENDENCY", "UNOBSERVABLE_JIT"):
                early = result[0] == "INITIALIZER_DEPENDENCY"
                row["next_check"] = "CHECK_STARTUP_BINDINGS" if early else "CHECK_EXECUTOR_LAUNCH"
                row["binding_sites"] = _binding_sites(linked, universe, modules, files, startup=early)
            elif result[0] == "NO_LAUNCHER":
                # Backend registrations often point into a separate vLLM
                # installation. Report the handoff, never infer a live call.
                row["next_check"] = "LOOKUP_LIVE_CONSUMERS"
                row["binding_sites"] = _binding_sites(linked, universe, modules, files, startup=False)
            elif result[0] == "PLANNED":
                row["next_check"] = "VERIFY_LAUNCH"
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--check-plans", action="store_true",
                        help="run the source resolver for one synthetic edit per kernel")
    args = parser.parse_args()
    if not args.package.is_dir():
        parser.error("expected a Python package directory")
    rows = list(census(args.package.resolve(), check_plans=args.check_plans))
    if not rows:
        parser.error("no explicit Triton declarations found")
    output = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    output.writeheader()
    output.writerows(rows)


if __name__ == "__main__":
    main()
