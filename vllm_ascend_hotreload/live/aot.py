"""Experimental revision of a single vLLM AOT model in a V2 full-graph worker.

Keep the pre-edit callable for undo. Trace code and receiver identities during
compilation; count real invocations of the resulting callable on the capture
stream separately. No instrumented Python body goes through Dynamo.
"""

from collections import Counter
from contextlib import contextmanager
import os
import sys
import tempfile

from .aot_shapes import Split, decisions
from .discovery import stored_fields


def root_for(runner, sites):
    if os.environ.get("RSI_LIVE_EXPERIMENTAL_AOT") != "1" or not sites:
        return None
    wrapper = getattr(sys.modules.get("vllm.compilation.wrapper"), "TorchCompileWithNoGuardsWrapper", None)
    envs = sys.modules.get("vllm.envs")
    if wrapper is None or not getattr(envs, "VLLM_USE_AOT_COMPILE", False):
        return None
    model = stored_fields(runner).get("model")
    config = stored_fields(runner).get("vllm_config")
    if config is None or getattr(runner, "speculator", None) is not None:
        return None
    if not callable(getattr(model, "modules", None)):
        return None
    roots = [m for m in model.modules() if isinstance(m, wrapper) and not m.do_not_compile]
    if len(roots) != 1:
        return None
    root = roots[0]
    state = vars(root)
    if (not callable(state.get("aot_compiled_fn")) or state.get("_is_encoder") is not False
            or not state.get("_allow_aot_compile") or state.get("vllm_config") is not config
            or getattr(config, "lora_config", None) is not None
            or getattr(config.compilation_config.cudagraph_mode, "name", None)
            not in ("FULL", "FULL_DECODE_ONLY", "PIECEWISE", "FULL_AND_PIECEWISE")
            or "aot_compile" in state):
        return None
    children = {id(m) for m in root.modules() if m is not root}
    if any(not t.in_model or t.dispatch or id(t.owner) not in children
           or getattr(t.method, "__self__", None) is not t.owner for t in sites.values()):
        return None
    return root


_MISSING = object()


@contextmanager
def _isolated(root, scratch):
    """Do not reset global Dynamo caches, compilation counters or other models."""
    from vllm import envs
    from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper
    from vllm.config import set_current_vllm_config
    from .bindings import Slots

    config = root.compilation_config
    attrs = ("compiled", "aot_compiled_fn", "was_aot_compile_fn_loaded_from_disk",
             "_aot_compilation_path", "_aot_cache_dir", "_compiled_callable", "_compiled_bytecode",
             "first_compile", "evaluate_guards", "layerwise_nvtx_tracing_enabled", "_bytecode_hook_handle")
    state = {k: vars(root).get(k, _MISSING) for k in attrs}
    env = {k: os.environ.get(k) for k in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")}
    slots = Slots()
    slots.add(envs, "VLLM_DISABLE_COMPILE_CACHE", True)
    slots.add(envs, "VLLM_CACHE_ROOT", scratch)
    saved = (config.cache_dir, config.local_cache_dir, config.traced_files)
    try:
        slots.write(True)
        config.cache_dir = config.local_cache_dir = ""
        config.traced_files = set()
        root.aot_compiled_fn = None
        root.was_aot_compile_fn_loaded_from_disk = False
        with set_current_vllm_config(root.vllm_config):
            TorchCompileWithNoGuardsWrapper.__init__(root, compile_prefix=root._compile_prefix,
                                                     is_encoder=False)
        yield
    finally:
        for key, value in env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        config.cache_dir, config.local_cache_dir, config.traced_files = saved
        handle = vars(root).get("_bytecode_hook_handle")
        if handle is not None and state["_bytecode_hook_handle"] is not handle:
            handle.remove()
        for key, old in state.items():
            if old is _MISSING:
                vars(root).pop(key, None)
            else:
                vars(root)[key] = old
        slots.write(False)


class Revision:
    """One revision owns an AOT callable, never a second copy of the weights."""
    def __init__(self, root, patch):
        self.root, self.before = root, root.aot_compiled_fn
        self.program = None
        self.joint = getattr(patch, "joint", None)
        self.helpers = {}
        if self.joint is not None:
            self.helpers = {id(code): symbol for symbol, code in self.joint.compiler_codes.items()}
            if (set(self.helpers.values()) != set(self.joint.helpers)
                    or set(self.joint.in_graph) != set(self.joint.launches)
                    or self.joint.entries or self.joint.executors or self.joint.mirrors):
                raise ValueError("AOT dependencies include an unobservable resource")
        self.refs = {(id(patch.changes[fn][1]), id(member.target.owner)): member
                     for member, fn in zip(patch.members, patch.bodies)}
        if not self.refs or len(self.refs) != len(patch.members):
            raise ValueError("cannot identify every changed AOT receiver")
        self.scratch = None
        self.attached = False
        self.warmups = 0
        self.captured = Counter()
        self.routes = {}
        self.pieces = set()
        self.variant = patch.digest

    @property
    def calls(self):
        # The warmup observer must count the compiled program, not tracing.
        return self.warmups + sum(self.captured.values())

    def current(self):
        return self.root.aot_compiled_fn is (self.program if self.attached else self.before)

    def restore(self):
        if not self.current():
            raise RuntimeError("compiled artifact ownership lost")
        if self.attached:
            if isinstance(self.program, Split):
                self.program.detach(verify=False)
            self.root.aot_compiled_fn = self.before
            self.attached = False

    def rebind(self):
        """An undo can fail before graph retirement on another rank."""
        if not self.current() or self.attached or self.program is None:
            raise RuntimeError("cannot rebind the published AOT program")
        self.root.aot_compiled_fn = self.program
        self.attached = True

    def report(self):
        return {"kind": "vllm_aot", "variant": self.variant, "warmups": self.warmups,
                **({"split": {"input": self.program.name, "cuts": self.program.cuts, "table": self.program.table,
                              **({"tail": list(self.program.tail)} if self.program.tail else {}),
                              "observed": dict(self.routes)}} if isinstance(self.program, Split) else {}),
                **({"pieces": sorted(self.pieces)} if self.pieces else {}),
                **({"helpers": dict(self.joint.helpers)} if self.joint else {}),
                "recordings": dict(self.captured), "fresh": self.program is not None and self.program is not self.before,
                "bound": self.attached and self.current(),
                "traced": [m.calls for m in self.refs.values()]}

    def seal(self):
        if isinstance(self.program, Split):
            self.program.detach(verify=True)

    def capture(self, graphs, probe_rows=()):
        from torch import npu
        from torch._dynamo.symbolic_convert import InliningInstructionTranslator as Translator
        from .bindings import Slots
        if not self.current():
            raise RuntimeError("unexpected AOT candidate state")
        if self.attached:
            self.restore()
        self.warmups = 0
        self.captured.clear()
        self.routes.clear()
        key = None
        root = self.root
        inline = Translator.inline_call_
        compile_fn = root.aot_compile
        changed = {key[0] for key in self.refs}
        joint = self.joint
        spans = []
        inventory = getattr(graphs, "inventory", None)
        segmented = bool(inventory and inventory.piece_keys)
        born = {}
        self.pieces.clear()
        guards = set()
        building = self.program is None

        def record():
            if segmented:
                graphs.recapture(switch_pieces=True)
            else:
                graphs.recapture()

        def trace(frame, *args, **kwargs):
            code = frame.f_code
            symbol = self.helpers.get(id(code))
            if id(code) not in changed and not symbol:
                return inline(frame, *args, **kwargs)
            receiver = frame.symbolic_locals.get(code.co_varnames[0]) if code.co_argcount else None
            m = self.refs.get((id(code), id(getattr(receiver, "value", None))))
            env = frame.output.shape_env
            offset = len(env.guards)
            result = inline(frame, *args, **kwargs)
            guards.update(decisions(env, offset))
            if m is not None:
                m.calls += 1
            if symbol:
                joint.helpers[symbol] += 1
            return result

        def run(*args, **kwargs):
            active = npu.is_current_stream_capturing()
            program = self.program
            if isinstance(program, Split):
                rows, selected = program.lookup(args, kwargs)
                if selected is None:
                    if active or not building or not args or args[0] is not root:
                        raise ValueError("missing AOT variant before recording")
                    # Let vLLM mark *these* inputs dynamic. The first call under
                    # this fresh backend is the original warmup, never an extra
                    # forward on a live request. Dynamo must see pristine JITs.
                    if joint:
                        joint.probes.write(False)
                    alternate = os.path.join(self.scratch.name, f"alternate-{len(program.variants)}")
                    os.makedirs(alternate, exist_ok=False)
                    with _isolated(root, alternate), program.specialize(rows, args, kwargs):
                        return root(*args[1:], **kwargs)
                if active:
                    self.routes[key] = [rows, program.select(rows)]
                program = selected
            if joint and not joint.probes.written:
                # A real JIT.run is observable after the compiler has
                # returned. Do not instrument or count a fake-tensor trace.
                joint.probes.write(True)
            start = joint.capture_vector() if joint and active else ()
            if segmented and not active:
                from .piecewise import created
                created(inventory, born)
            output = program(*args, **kwargs)
            if active:
                self.captured[key or "unknown"] += 1
                if joint:
                    spans.append((key, start, joint.capture_vector()))
            elif segmented and (labels := created(inventory, born)):
                self.captured.update(labels)
                self.pieces.update(labels)
            else:
                self.warmups += 1
            return output

        def compile_variant(*args, **kwargs):
            if (npu.is_current_stream_capturing() or self.program is not None
                    and (not isinstance(self.program, Split) or len(self.program.variants) > len(graphs.labels))):
                raise ValueError("unexpected AOT compile during graph capture")
            guards.clear()
            program = compile_fn(*args, **kwargs)
            if program is self.before or not callable(program):
                raise ValueError("missing fresh AOT program")
            if not guards and self.program is None:
                self.program = program
            elif segmented or not guards:
                raise ValueError("AOT split requires verifiable FULL guards")
            elif self.program is None:
                self.program = Split(root, guards, program)
            else:
                self.program.add(guards, program)
            return run

        def stream(original, label, kind):
            def begin(entry, *args, **kwargs):
                nonlocal key
                key = label(entry)
                if paths:
                    paths.begin(key)
                return original(entry, *args, **kwargs)
            return begin

        from .paths import observe_paths
        with observe_paths(joint, inventory, graphs.labels, (self,),
                           piece_spans=spans if segmented else None) as paths, graphs._observe(True, stream):
            if segmented and joint and joint.launches and not paths:
                raise ValueError("cannot observe compiled ACL piece launches")
            if self.program is None:
                self.scratch = tempfile.TemporaryDirectory(prefix="ascend-hr-aot-")
                with _isolated(root, self.scratch.name):
                    hooks = Slots()
                    hooks.add(Translator, "inline_call_", trace)
                    hooks.add(root, "aot_compile", compile_variant)
                    try:
                        hooks.write(True)
                        record()
                        if isinstance(self.program, Split) and self.routes and joint and joint.launches:
                            rows = self.program.missing_tail(probe_rows, max(v[0] for v in self.routes.values()))
                            if rows is not None:
                                from .aot_shapes import warm_prefill
                                if paths:
                                    paths.current = None
                                warm_prefill(graphs, self.program, rows)
                        if root.aot_compiled_fn is not run or root.was_aot_compile_fn_loaded_from_disk:
                            raise RuntimeError("vLLM reused a cached executable")
                    finally:
                        hooks.write(False)
            else:
                # An interrupted undo must re-record the previously published
                # program, without invoking Dynamo against the wrong source.
                if joint:
                    joint.reprobe()
                root.aot_compiled_fn = run
                try:
                    record()
                finally:
                    root.aot_compiled_fn = self.before
                    if joint:
                        joint.seal()
        if isinstance(self.program, Split):
            selected = {v[1] for v in self.routes.values()}
            if self.program.tail:
                selected.add(self.program.tail[1])
            if (None in self.program.table or len(self.program.variants) < 2
                    or self.routes.keys() != graphs.labels or set(self.program.table) != selected):
                raise ValueError("missing AOT route coverage")
        if segmented and (born.keys() != inventory.piece_keys
                          or any(ref() is None or ref() is not inventory.programs[k]() for k, ref in born.items())):
            raise ValueError("AOT did not create the bound ACL programs")
        if joint:
            if paths:
                joint.paths = paths.finish(graphs.rebuilds)
            if any(v <= 0 for v in joint.helpers.values()):
                raise ValueError("changed helper did not enter the AOT trace")
            for label, begin, end in spans:
                joint.record(label, begin, end)
        if (not self.current() or self.program is None or self.program is self.before
                or self.warmups < 1 or set(self.captured) != graphs.labels
                or any(not m.calls for m in self.refs.values())):
            raise ValueError("missing AOT trace or recording evidence: " + str(self.report())[:400])
        self.rebind()
        return dict(self.captured)
