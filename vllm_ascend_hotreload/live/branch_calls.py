"""Distinguish selecting a call site from actually entering a helper or kernel."""
import ast
import inspect
import sys
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from types import FunctionType, ModuleType

from .paths import _chain, launch_data

_NESTED = (ast.GeneratorExp, ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def peer_kernels(recipe):
    # An unchanged kernel rebuilt for one changed dispatcher can be dormant.
    # A changed kernel requires an active peer using the same edited helper.
    from .jit_scope import shared_terminals
    common = shared_terminals(recipe)
    if common:
        return {name: common for name in common}
    changes = recipe.get("changes", ())
    rebuilt = {c["symbol"] for c in changes if c["kind"] == "triton"
               and c["operation"] == "rebuild" and not c.get("previous_kind")}
    rebuilt.intersection_update(recipe.get("launches", ()))
    rebuilt.difference_update(recipe.get("inferred_launches", ()))
    groups = {}
    for row in changes:
        if row["kind"] == "python" and row["operation"] == "modify":
            peers = rebuilt.intersection(recipe.get("dependencies", {}).get(row["symbol"], ()))
            if len(peers) > 1:
                groups.update(dict.fromkeys(peers, peers))
    return groups


def peers_reached(groups, launches, skipped):
    """A zero on a known terminal is admissible only beside a proven live peer."""
    return all(any(k != name and type(launches.get(k)) is int and launches[k] > 0
                   for k in groups[name]) for name in groups.keys() & set(skipped))


def direct_branches(recipe, *, eager=False):
    """Select directly observable calls. Never infer inactivity from JIT cache state."""
    if not recipe or recipe.get("executors") or recipe.get("executor_sites"):
        return {}
    changes = recipe.get("changes", ())
    callers = {c["symbol"] for c in changes if c["kind"] == "python" and c["operation"] == "modify"}
    edges = recipe.get("dependencies", {})
    terminals = set(recipe.get("launches", ())).difference(
        recipe.get("parameters", {}), recipe.get("inferred_launches", ()))
    added = {c["symbol"]: c["kind"] for c in changes if c["operation"] == "add" and not c.get("previous_kind")
             and (c["kind"] == "triton" and c["symbol"] in terminals
                  or c["kind"] == "python" and not edges.get(c["symbol"]))}
    eligible = terminals.intersection(peer_kernels(recipe))
    observed = {c["symbol"] for c in changes if c["kind"] == "python" and c["operation"] == "observe"}
    # A dormant, unchanged Eager launcher can be attested by its direct
    # slot and the candidate's installed binding. Don't infer selection
    # inside a graph, through a helper, or from a missing cache entry.
    if eager and observed and all(c["symbol"] in observed or (
            c["kind"] == "triton" and c["operation"] in ("modify", "rebuild")
            and not c.get("previous_kind") and c["symbol"] in terminals) for c in changes):
        eligible.update(c["symbol"] for c in changes if c["operation"] == "modify")
    added.update(dict.fromkeys(eligible, "triton"))
    # A new, direct pybind import can be ready before the first Host call.
    # Separately loaded Device programs and displaced entries need their
    # own lifetime proof and are deliberately not covered by this shortcut.
    images = recipe.get("artifacts", {})
    added.update({c["symbol"]: "native" for c in changes
                  if c["kind"] == "native" and c["operation"] == "add" and not c.get("previous_kind")
                  and images.get(c["symbol"], {}).get("binding") == "pybind11"
                  and "program" not in images[c["symbol"]]})
    parents = {name: [] for name in added}
    for caller, deps in edges.items():
        for child in parents.keys() & set(deps):
            parents[child].append(caller)
    result = {name: (owners[0], added[name]) for name, owners in parents.items()
              if len(owners) == 1 and (owners[0] in callers or name in eligible and owners[0] in observed)}
    if "definitions" not in recipe:
        return result  # The worker verifies the module and AST in observe_selection.
    # The controller can independently check which callers received an entry probe.
    entries = {d["module"] + "." + d["qualname"]: d["module"] for d in recipe["definitions"]}
    pinned = recipe.get("helper_digests", {})
    return {name: site for name, site in result.items()
            if entries.get(site[0]) == name.rpartition(".")[0] and (site[1] != "python" or name in pinned)}


def observe_selection(node, identity, probe, branches):
    """Mark evaluation of kernel[grid](...) or helper(...) in the temporary entry probe.

    Use the candidate's own control flow, including returns and short circuits.
    A bare name used as a value or forwarded to another callable is ambiguous.
    """
    caller = identity["module"] + "." + identity["qualname"]
    local = {name.rpartition(".")[2]: (name, kind) for name, (owner, kind) in branches.items()
             if owner == caller and name.rpartition(".")[0] == identity["module"]}
    if not local:
        return {}
    body = [part for stmt in node.body for part in ast.walk(stmt)]
    calls = {}
    for part in body:
        if not isinstance(part, ast.Call):
            continue
        grid = isinstance(part.func, ast.Subscript)
        target = part.func.value if grid else part.func
        if (isinstance(target, ast.Name) and target.id in local
                and (local[target.id][1] == "triton") == grid):
            calls[target] = part
    # Do not instrument a shadowed or forwarded name, or a nested callable
    # that could retain the temporary probe beyond validation.
    other = {part.id for part in body if isinstance(part, ast.Name) and part not in calls}
    other.update(arg.arg for arg in ast.walk(node.args) if isinstance(arg, ast.arg))
    other.update(item.id for part in body if isinstance(part, _NESTED)
                 for item in ast.walk(part) if isinstance(item, ast.Name))
    reads = {}
    for target, call in calls.items():
        if target.id in other:
            continue
        symbol, kind = local[target.id]
        reads[symbol] = 0
        mark = ast.Attribute(ast.Name(probe, ast.Load()), "select", ast.Load())
        marked = ast.Call(mark, [ast.Constant(symbol), target], [])
        marked = ast.fix_missing_locations(ast.copy_location(marked, target))
        if kind == "triton":
            call.func.value = marked
        else:
            call.func = marked
    return reads


def observe_workspace(node, identity, probe, state):
    """Count value accesses in direct scratch uses, never shape, dtype or device guards.

    No tensor wrappers. Pass the exact field value through the temporary entry
    probe. An opaque alias may stay unverified rather than credit allocation.
    """
    caller = identity["module"] + "." + identity["qualname"]
    fields = {symbol.rpartition(".")[2]: symbol for symbol, spec in state.items()
              if spec["operation"] == "add" and caller in spec["callers"]}
    if not fields:
        return

    def value(expr):
        if isinstance(expr, ast.IfExp):
            # Track only the selected argument, never the shape predicate.
            expr.body, expr.orelse = value(expr.body), value(expr.orelse)
            return expr
        if (isinstance(expr, ast.Attribute) and isinstance(expr.ctx, ast.Load) and expr.attr in fields
                and isinstance(expr.value, ast.Name) and expr.value.id == "self"):
            mark = ast.Attribute(ast.Name(probe, ast.Load()), "workspace", ast.Load())
            args = [ast.Constant(fields[expr.attr]), ast.Name("self", ast.Load()), expr]
            return ast.fix_missing_locations(ast.copy_location(ast.Call(mark, args, []), expr))
        return expr

    def visit(part):
        if isinstance(part, _NESTED):
            return
        for child in ast.iter_child_nodes(part):
            visit(child)
        if isinstance(part, ast.Subscript):
            part.value = value(part.value)
        elif isinstance(part, ast.BinOp):
            part.left, part.right = value(part.left), value(part.right)
        elif isinstance(part, ast.Call):
            fn = part.func
            if isinstance(fn, ast.Attribute):
                if fn.attr.endswith("_like"):
                    return
                if fn.attr.endswith("_"):
                    fn.value = value(fn.value)
            elif isinstance(fn, ast.Name) and fn.id in {"len", "type", "isinstance", "hasattr", "getattr"}:
                return
            part.args = [value(arg) for arg in part.args]
            for kw in part.keywords:
                kw.value = value(kw.value)

    for stmt in node.body:
        visit(stmt)


def _operator_calls(joint, name, digest):
    # The direct graph control invokes the uninstrumented dispatcher and the
    # instrumented helper. It never provides a serving hit on its own.
    paths = joint.get("paths") or {}
    if paths.get("basis") != "operator" or name not in joint["in_graph"]:
        return 0
    return sum(row.get(name, {}).get(digest, 0) for row in paths["operator"].values())


def unselected(joint):
    """A zero launch count alone is never evidence that a branch was skipped."""
    reads = joint.get("branch_reads", {})
    launches = joint["launches"]
    pinned = joint.get("helper_digests", {})
    images = joint.get("host_images", {})
    if (not isinstance(reads, dict) or not isinstance(pinned, dict) or not isinstance(images, dict)
            or not reads.keys() <= launches.keys() | pinned.keys() | images.keys()
            or launches.keys() & pinned.keys() or images.keys() & (launches.keys() | pinned.keys())):
        raise ValueError("invalid branch observation")
    scratch = Counter()
    for row in joint.get("workspaces", ()):
        if row["operation"] == "add":
            if type(row.get("reads")) is not int or row["reads"] < 0:
                raise ValueError("missing workspace use evidence")
            scratch[row["symbol"]] += row["reads"]
    skipped = {symbol for symbol, count in scratch.items() if not count}
    # A launch can be real yet the tested width is below both caps. This
    # label cannot excuse a missing kernel or count as a different launch.
    for symbol, parameters in joint.get("parameters", {}).items():
        for name, observation in parameters.items():
            if isinstance(observation, dict) and observation.get("changed") is False:
                skipped.add(symbol + "@tile." + name)
    for name, count in reads.items():
        helper = name in pinned
        actual = joint["helpers"].get(name) if helper or name in images else launches[name]
        if type(count) is not int or count < 0 or type(actual) is not int:
            raise ValueError("invalid branch count")
        if helper and actual != count + _operator_calls(joint, name, pinned[name]):
            raise ValueError("helper entry count differs from observed selections: " + name)
        if name in images and (actual != count or (name in joint.get("native", {})) != bool(count)):
            raise ValueError("native entry differs from observed selections: " + name)
        # Autotuning can issue several launches per selection. A single
        # successful run cannot account for further missing selections.
        if actual < count:
            raise ValueError("selected JIT call site lacks matching device launches: " + name)
        if count == 0:
            counters = (actual, joint["captures"].get(name), joint.get("eager_launches", {}).get(name, 0))
            if any(type(value) is not int or value != 0 for value in counters):
                raise ValueError("execution bypassed its observed caller: " + name)
            skipped.add(name)
    return skipped


def dormant_entry(stats):
    """Every direct JIT slot must be observed, installed and still owned."""
    from .jit_scope import verified_observers
    watched = stats.get("jit_observers")
    item = stats.get("joint", {})
    return bool(watched and verified_observers(stats, watched)
                and stats.get("installed") is True and stats.get("current") is True
                and type(stats.get("calls")) is int and stats["calls"] == 0
                and item.get("branch_reads", {}).keys() == item["launches"].keys()
                and unselected(item) == item["launches"].keys())


def skipped_on_all(workers):
    """Only a uniform non-selection is eligible. No probe means no exemption."""
    result = None
    for worker in workers:
        stats = worker["active"]["stats"]
        joint = stats.get("joint", {})
        skipped = unselected(joint) if ("branch_reads" in joint or "workspaces" in joint
                                        or joint.get("parameters")) else set()
        if skipped and not (stats.get("installed") is True and stats.get("current") is True
                            and type(stats.get("calls")) is int and (stats["calls"] > 0 or dormant_entry(stats))):
            raise ValueError("unconfirmed dispatcher binding or entry")
        if result is not None and skipped != result:
            raise ValueError("branch selection differs across workers")
        result = skipped
    return sorted(result or ())


def consistent(execution, left, right):
    """Compare observed dispatch only for two runs of the *same* revision.

    An incomplete cache observation cannot establish a program identity.
    It also cannot authorize publication. The independent hit checks remain
    mandatory, including for native-only paths with no Triton event.
    """
    a, b = execution.get(left), execution.get(right)
    if not a and not b:
        return None
    if any(r.get("truncated") or r.get("unresolved") for group in (a, b) if group for r in group):
        return None
    return a == b


def summary(execution, *, missed=False):
    """Show only rows where dispatch changed, without exposing device handles."""
    out = {}
    if not execution:
        return out
    if "unwrapped" in execution or "after" in execution and "before" in execution:
        if "unwrapped" in execution:
            out["stable_after_unwrap"] = consistent(execution, "after", "unwrapped")
        old, new = execution.get("before"), execution.get("after")
        if old and new and len(old) == len(new):
            changed = set()
            for a, b in zip(old, new):
                x, y = a.get("rows", {}), b.get("rows", {})
                changed.update(int(n) for n in x.keys() | y.keys() if x.get(n) != y.get(n))
            out["changed_rows"] = sorted(changed)
    unresolved = sum(rank.get("unresolved", 0) for ranks in execution.values() for rank in ranks)
    if unresolved:
        out["unresolved"] = unresolved
    if any(rank.get("truncated") for ranks in execution.values() for rank in ranks):
        out["truncated"] = True
    if missed and execution.get("after") and not unresolved and not out.get("truncated"):
        # A failed experiment often took a competing early return. Report
        # only actual launches that all ranks observed. Do not infer causality.
        group = [w.get("rows", {}) for w in execution["after"]]
        shared = {}
        for n in sorted(set.intersection(*(set(r) for r in group)), key=int):
            for name in sorted(set.intersection(*(set(r[n]) for r in group))):
                if len(shared) >= 8 and name not in shared:
                    out["omitted_symbols"] = True
                    continue
                shared.setdefault(name, []).append(int(n))
        if shared:
            out["observed_on_all_ranks"] = shared
    return out


def _cache_entries(obj):
    """Walk existing JIT wrapper slots without calling a cache factory."""
    for _ in range(5):
        caches = inspect.getattr_static(obj, "device_caches", None)
        if isinstance(caches, dict):
            for entry in tuple(caches.values()):
                if isinstance(entry, tuple) and entry and isinstance(entry[0], dict):
                    for plan in tuple(entry[0].values()):
                        fields = getattr(plan, "__dict__", {})
                        if "baseline" in fields and "candidate" in fields:
                            yield fields["baseline"]
                            yield fields["candidate"]
                        else:
                            yield plan
            return
        obj = inspect.getattr_static(obj, "fn", None)
        if obj is None or type(obj) is FunctionType:
            return


def _program(obj, handle):
    matches = set()
    for program in _cache_entries(obj):
        data = getattr(program, "__dict__", {})
        if data.get("function") != handle:
            continue
        binary = data.get("hash")
        if isinstance(binary, (str, bytes)) and binary:
            matches.add(sha256(binary.encode() if type(binary) is str else binary).hexdigest())
    if len(matches) == 1:
        return matches.pop()


@contextmanager
def observe_branches(patch, rows, report):
    """Read only the registered entry's first tensor axis, never retain frames.

    Launch metadata alone has no call-site identity. Walk the active Python
    frames to the real launcher, then resolve the handle in that launcher's
    module. Ambiguous, unrelated and unobservable calls grant no coverage.
    """
    hooks = _chain()
    roots = {}
    for member in getattr(patch, "members", ()):
        target = member.target
        if type(target.owner) is ModuleType and target.dispatch and type(target.method) is FunctionType:
            code = target.method.__code__
            if code.co_argcount:
                roots[id(code)] = (target.owner, code.co_varnames[0])
    if hooks is None or not roots:
        yield
        return
    import torch
    events = Counter()
    overflow = False

    def observe(metadata=None, *args, **kwargs):
        nonlocal overflow
        data = launch_data(metadata)
        name, handle = data.get("name"), data.get("function")
        if overflow or type(handle) is not int or type(name) is not str:
            return
        frame = sys._getframe(1)
        for _ in range(24):
            if frame is None:
                return
            found = roots.get(id(frame.f_code))
            if found is not None:
                owner, arg = found
                tensor = frame.f_locals.get(arg)
                if type(tensor) is torch.Tensor and tensor.ndim and tensor.shape[0] in rows:
                    if len(events) >= 1024:
                        overflow = True
                        return
                    events[owner, tensor.shape[0], name, handle] += 1
                return
            frame = frame.f_back

    hooks.add(observe)
    try:
        yield
    finally:
        hooks.remove(observe)
    if overflow:
        report["truncated"] = True
        return
    for (module, n, name, handle), count in events.items():
        digest = _program(vars(module).get(name), handle)
        if digest:
            by_name = report.setdefault("rows", {}).setdefault(str(n), {})
            counts = by_name.setdefault(module.__name__ + "." + name, {})
            counts[digest] = counts.get(digest, 0) + count
        else:
            report["unresolved"] = report.get("unresolved", 0) + count
