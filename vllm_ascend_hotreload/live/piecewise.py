"""V2 compiled ACL pieces. Read backend-owned state only at transaction boundaries."""

import os
import sys
import weakref

from .discovery import stored_fields as fields


def registry():
    module = sys.modules.get("vllm_ascend.compilation.acl_graph")
    return tuple(getattr(module, "_acl_graph_wrappers", ()))


def _index(wrapper, config, total):
    w = fields(wrapper)
    backend = fields(w.get("runnable"))
    index = backend.get("piecewise_compile_index")
    if (config is None or w.get("vllm_config") is not config
            or getattr(w.get("runtime_mode"), "name", None) != "PIECEWISE"
            or type(w.get("concrete_aclgraph_entries")) is not dict or w.get("graph_pool") is None
            or type(index) is not int or not 0 <= index < total
            or backend.get("total_piecewise_compiles") != total
            or backend.get("is_encoder_compilation") is not False):
        return None
    return index


def discover(runner, manager, *, populated=False):
    """Only accept one complete non-encoder partition set, sorted by compile index."""
    if manager is None or os.environ.get("RSI_LIVE_EXPERIMENTAL_SEGMENTS") != "1":
        return ()
    group = registry()
    if populated:
        # A retained rollback callable can keep the old wrappers alive.
        # Its entries must have been cleared by the framework's sleep().
        group = tuple(w for w in group if fields(w).get("concrete_aclgraph_entries"))
    config = fields(runner).get("vllm_config")
    result = {}
    for w in group:
        index = _index(w, config, len(group))
        if index is None or index in result or not w.concrete_aclgraph_entries:
            return ()
        try:
            result[index] = weakref.ref(w), weakref.ref(w.runnable)
        except TypeError:
            return ()
    return tuple(result[i] for i in range(len(result)))


def created(inventory, previous):
    """Collect only programs created inside the candidate AOT invocation."""
    runner = inventory.runner
    refs = discover(runner, inventory.owners["target"], populated=True)
    seen = set()
    for index, desc, program in entries(runner, refs):
        key = inventory._add({}, "target", "segmented", desc, piece=index)
        if key not in previous:
            previous[key] = weakref.ref(program)
            if key in inventory.piece_keys:
                seen.add(inventory.labels[key])
    return seen


def refresh(inventory):
    """A fresh compilation may replace the wrappers, never the planned keys."""
    refs = discover(inventory.runner, inventory.owners["target"], populated=True)
    if not refs:
        return
    if len(refs) != len(inventory.pieces):
        raise RuntimeError("AOT compilation changed the number of graph partitions")
    inventory.pieces = refs


def owners(runner, refs):
    if not refs:
        return
    config = fields(runner).get("vllm_config")
    registered = {id(w) for w in registry()}
    for index, (ref, backend) in enumerate(refs):
        w = ref()
        if (w is None or id(w) not in registered or _index(w, config, len(refs)) != index
                or w.runnable is not backend()):
            raise RuntimeError("ACL piece owner changed")
        yield index, w


def entries(runner, refs):
    for index, wrapper in owners(runner, refs):
        for desc, entry in wrapper.concrete_aclgraph_entries.items():
            program = entry.aclgraph
            if program is None:
                continue
            if entry.batch_descriptor != desc or not callable(getattr(program, "replay", None)):
                raise ValueError("unknown ACL piece program")
            yield index, desc, program


def observe(hooks, inventory, counter):
    """Count a replay only after the actual device entry point returned successfully."""
    for key in inventory.piece_keys:
        ref = inventory.programs[key]
        program = ref() if type(ref) is not int else None
        if program is None:
            raise ValueError("ACL piece replay is not observable")

        def replay(*args, original=program.replay, label=inventory.labels[key], **kwargs):
            result = original(*args, **kwargs)
            counter[label] += 1
            return result

        hooks.add(program, "replay", replay)


def observe_launches(hooks, inventory, trace, joint, spans):
    """Join each V2 warmup to the exact wrapper and program that materialize it.

    A piece is not expected to execute every kernel in the whole model.
    Compare the actual warmup and stream launches *within* each partition.
    An enclosing FULL graph keeps its own observation around all pieces.
    """
    from vllm_ascend.compilation import acl_graph

    cls = acl_graph.ACLGraphWrapper
    original = cls.__call__
    config = fields(inventory.runner).get("vllm_config")
    owners = {}
    planned = {}
    for key in inventory.piece_keys:
        desc = inventory.rows[key]["fields"]
        selector = desc["acl_piece"], desc["num_tokens"], desc.get("num_active_loras", 0)
        if selector in planned:
            raise ValueError("ambiguous ACL piece warmup")
        planned[selector] = inventory.labels[key]

    def call(wrapper, *args, **kwargs):
        if trace.current is not None or not acl_graph.is_forward_context_available():
            return original(wrapper, *args, **kwargs)
        index = _index(wrapper, config, len(inventory.pieces))
        ctx = acl_graph.get_forward_context()
        if index is None:
            return original(wrapper, *args, **kwargs)
        if trace.warm_piece is not None:
            d = trace.warm_piece
            key = planned.get((index, d.num_tokens, d.num_active_loras))
            if key is None or key in owners or ctx.cudagraph_runtime_mode.name != "NONE":
                trace.error = "unexpected ACL piece warmup descriptor"
                return original(wrapper, *args, **kwargs)
            owners[key] = weakref.ref(wrapper)
            trace.warmup[key] = {}
            trace.current = False, key
            try:
                return original(wrapper, *args, **kwargs)
            finally:
                trace.current = None
        if ctx.cudagraph_runtime_mode != wrapper.runtime_mode:
            return original(wrapper, *args, **kwargs)
        d = ctx.batch_descriptor
        key = inventory.labels.get(inventory._add({}, "target", "segmented", d, piece=index))
        if key not in owners or owners[key]() is not wrapper or d in wrapper.concrete_aclgraph_entries:
            trace.error = "ACL piece owner changed or program was already cached"
            return original(wrapper, *args, **kwargs)
        trace.begin(key)
        before = joint.capture_vector()
        try:
            result = original(wrapper, *args, **kwargs)
        finally:
            trace.current = None
        entry = wrapper.concrete_aclgraph_entries.get(d)
        if entry is None or entry.aclgraph is None:
            trace.error = "ACL piece did not record a program"
        spans.append((key, before, joint.capture_vector()))
        return result

    hooks.add(cls, "__call__", call)
