"""Keep the compiler's actual token-size decisions when vLLM drops guards.

Only disjoint intervals over one real model input are admitted.
An ordinary revision without shape decisions keeps its native
callable. No expression strings, source predicates or eval on the hot path.
"""
from bisect import bisect_right
from contextlib import contextmanager
import inspect


def decisions(env, start):
    if len(env.guards) < start:
        raise ValueError("Dynamo guard history was replaced")
    for guard in env.guards[start:]:
        from torch._dynamo.source import LocalSource, TensorProperty, TensorPropertySource
        expr = guard.expr
        op = getattr(expr, "rel_op", None)
        if (op not in ("<", "<=", ">", ">=", "==", "!=") or not expr.lhs.is_Symbol
                or not expr.rhs.is_Integer or getattr(guard, "size_oblivious", False)):
            raise ValueError("unsupported Dynamo specialization in the changed path")
        sources = env.var_to_sources.get(expr.lhs, ())
        if len(sources) != 1:
            raise ValueError("ambiguous dynamic dimension")
        src = sources[0]
        if (not isinstance(src, TensorPropertySource) or src.prop != TensorProperty.SIZE
                or src.idx != 0 or not isinstance(src.base, LocalSource) or not src.base.is_input):
            raise ValueError("Dynamo guard is not on a model row dimension")
        # Integer arithmetic makes <= k and < k+1 the very same boundary.
        test = op if op in ("==", "!=") else ">=" if op in (">", ">=") else "<"
        yield (src.base.local_name, int(expr.rhs) + int(op in (">", "<=")), test)


def _accepts(conditions, n):
    for _, k, op in conditions:
        if not {"<": n < k, ">=": n >= k, "==": n == k, "!=": n != k}[op]:
            return False
    return True


class Split:
    """Index disjoint programs once. Never compile or evaluate expressions on live requests."""

    def __init__(self, root, conditions, program):
        self.name = next(iter(conditions))[0]
        signature = inspect.signature(root.forward)
        if self.name not in signature.parameters:
            raise ValueError("unknown input to a specialized program")
        self.index = list(signature.parameters).index(self.name) + 1
        self.variants = []
        self.tail = None
        self._probe = None
        self.cuts, self.table = [], [None]
        self.add(conditions, program)

    def add(self, conditions, program):
        if (not conditions or any(name != self.name for name, _, _ in conditions)
                or any(program is prev for prev in self.variants)):
            raise ValueError("AOT specializations are not complementary")
        # A conjunction of integer comparisons is constant between consecutive
        # breakpoints. Check one representative of every interval, including
        # the unbounded tail. Equality introduces a one-element interval.
        bounds = {k + d for _, k, op in conditions
                  for d in ((0, 1) if op in ("==", "!=") else (0,)) if k + d > 1}
        cuts = sorted(set(self.cuts) | bounds)
        table = []
        for n in [1, *cuts]:
            index = self.select(n)
            if _accepts(conditions, n):
                if index is not None:
                    raise ValueError("AOT specializations are not complementary")
                index = len(self.variants)
            table.append(index)
        if len(self.variants) not in table:
            raise ValueError("unreachable AOT specialization")
        self.cuts, self.table = cuts, table
        self.variants.append(program)

    def select(self, rows):
        return self.table[bisect_right(self.cuts, rows)]

    def missing_tail(self, rows, largest):
        """A planned service canary may cover a branch beyond the last graph."""
        if (not self.cuts or self.table[-1] is not None or None in self.table[:-1]
                or self.cuts[-1] <= largest):
            return None
        return next((n for n in rows if self.select(n) is None), None)

    def observe_tail(self, rows):
        """Observe a real service invocation separately from the synthetic warmup."""
        index = self.select(rows)
        if (index is None or index in self.table[:-1] or None in self.table
                or self._probe is not None or self.tail is not None):
            raise ValueError("ambiguous out-of-graph program")
        original = self.variants[index]
        self.tail = [rows, index, 0]

        def observed(*args, **kwargs):
            actual = self._input(args, kwargs).shape[0]
            output = original(*args, **kwargs)
            if actual == rows:
                self.tail[2] += 1
            return output

        self._probe = index, original, observed
        self.variants[index] = observed

    def detach(self, *, verify):
        if self._probe is None:
            return
        index, original, probe = self._probe
        if self.variants[index] is not probe:
            raise RuntimeError("out-of-graph probe ownership lost")
        self.variants[index] = original
        self._probe = None
        if verify and not self.tail[2]:
            raise ValueError("compiled prefill was not reached by a service canary")

    def _input(self, args, kwargs):
        return args[self.index] if self.index < len(args) else kwargs.get(self.name)

    @contextmanager
    def specialize(self, rows, args, kwargs):
        """Permit a singleton only if a previous real guard isolated exactly one size."""
        if (self.select(rows) is not None or self.select(rows + 1) is None
                or rows > 1 and self.select(rows - 1) is None):
            yield
            return
        import torch._dynamo as dynamo
        from .bindings import Slots
        target = self._input(args, kwargs)
        original = dynamo.mark_dynamic
        state = vars(target)
        keys = ("_dynamo_weak_dynamic_indices", "_has_dynamo_dim_marking")
        saved = {k: state[k] for k in keys if k in state}
        if "_dynamo_weak_dynamic_indices" in saved:
            state["_dynamo_weak_dynamic_indices"] = set(saved["_dynamo_weak_dynamic_indices"])

        def mark(t, dims, *a, **kw):
            if t is target and dims in (0, [0], (0,)) and not a and not kw:
                # vLLM's hard mark forbids an equality in this one program.
                # Still require Dynamo to report the complementary guard.
                return dynamo.maybe_mark_dynamic(t, dims)
            return original(t, dims, *a, **kw)

        hooks = Slots()
        try:
            hooks.add(dynamo, "mark_dynamic", mark)
            hooks.write(True)
            yield
        finally:
            for k in keys:
                if k in saved:
                    state[k] = saved[k]
                else:
                    state.pop(k, None)
            hooks.write(False)

    def lookup(self, args, kwargs):
        tensor = self._input(args, kwargs)
        if tensor is None:
            raise ValueError("no guarded AOT input")
        rows = tensor.shape[0]
        if type(rows) is not int or rows < 1:
            raise ValueError("unknown AOT row dimension")
        i = self.select(rows)
        return rows, self.variants[i] if i is not None else None

    def __call__(self, *args, **kwargs):
        _, fn = self.lookup(args, kwargs)
        if fn is None:
            raise RuntimeError("missing validated AOT specialization")
        return fn(*args, **kwargs)


def valid_routes(proof, graph, shapes):
    if "split" not in proof:
        return True
    route = proof["split"]
    if not isinstance(route, dict) or graph.get("kind") != "full":
        return False
    pivot, observed, name = route.get("pivot"), route.get("observed"), route.get("input")
    desc = graph.get("descriptors", {})
    if (not isinstance(name, str) or not name.isidentifier()
            or not isinstance(observed, dict) or observed.keys() != shapes or not shapes <= desc.keys()):
        return False
    old = "pivot" in route
    if old:
        if type(pivot) is not int or pivot < 2 or "cuts" in route or "table" in route:
            return False
        cuts, table = [pivot], [False, True]
    else:
        cuts, table = route.get("cuts"), route.get("table")
        if (type(cuts) is not list or not cuts or not all(type(n) is int and n > 1 for n in cuts)
                or cuts != sorted(set(cuts)) or type(table) is not list or len(table) != len(cuts) + 1
                or not all(type(i) is int and 0 <= i < len(shapes) for i in table)
                or len(set(table)) < 2 or set(table) != set(range(len(set(table))))):
            return False
    sides = set()
    for key, value in observed.items():
        if (type(value) is not list or len(value) != 2 or type(value[0]) is not int
                or value[0] != desc[key].get("num_tokens") or type(value[1]) is not (bool if old else int)
                or value[1] != table[bisect_right(cuts, value[0])]):
            return False
        sides.add(value[1])
    if "tail" in route:
        tail = route["tail"]
        if (old or not isinstance(tail, list) or len(tail) != 3
                or not all(type(n) is int for n in tail)
                or tail[0] < cuts[-1] or tail[1] != table[-1] or tail[1] in table[:-1]
                or tail[2] <= 0 or any(row[0] >= cuts[-1] for row in observed.values())):
            return False
        sides.add(tail[1])
    return sides == set(table)


def consistent(workers, rows=()):
    """A rank-local first trace cannot decide a distributed branch."""
    if not workers:
        return False
    def routes(worker):
        stats = worker["active"]["stats"]
        split = stats["aot"].get("split")
        return split, stats.get("joint", {}).get("recordings") if split else None
    expected = routes(workers[0])
    if expected[0] and "tail" in expected[0]:
        tail = expected[0]["tail"]
        if not isinstance(tail, list) or not tail or tail[0] not in rows:
            return False
    return all(routes(w) == expected for w in workers[1:])


def warm_prefill(graphs, program, rows):
    """Use the runner's native eager warmup while drained, never live traffic.

    Limit this path to an idle V2 runner without KV transfer or pipeline
    state. Only a separately planned service probe can grant credit.
    """
    import torch
    from vllm.config import set_current_vllm_config
    from vllm.v1.worker.gpu.kv_connector import KVConnector

    runner = graphs.runner
    config = runner.vllm_config
    group = graphs.rendezvous()
    plan = (rows, program.name, program.cuts, program.table)
    if (type(runner.kv_connector) is not KVConnector or runner.execute_model_state is not None
            or not runner.is_first_pp_rank or not runner.is_last_pp_rank
            or runner.speculator is not None or not callable(getattr(runner, "_dummy_run", None))
            or rows > min(runner.max_num_tokens, runner.max_model_len)
            or group.world_size != config.parallel_config.tensor_parallel_size):
        raise ValueError("idle V2 prefill warmup is unavailable")
    graphs.fence()
    if group.world_size > 1:
        values = [None] * group.world_size
        torch.distributed.all_gather_object(values, plan, group=group.cpu_group)
        if any(v != plan for v in values):
            raise ValueError("prefill specialization differs across ranks")
    with torch.inference_mode(), set_current_vllm_config(config):
        try:
            runner._dummy_run(rows)
            torch.npu.synchronize()
            if runner.execute_model_state is not None:
                raise RuntimeError("prefill warmup did not drain")
        finally:
            # Only a synthetic execution slot may be present under this drain.
            runner.execute_model_state = None
    program.observe_tail(rows)
