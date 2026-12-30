"""Per-code entry events, restricted to the closed verification window."""
import os
import sys
from uuid import uuid4


class EntryWindow:
    """Own one unused PEP 669 tool. Never enable any global event."""

    def __init__(self):
        self.api = getattr(sys, "monitoring", None)
        self.tool = None
        self.name = "ascend.reload." + uuid4().hex
        self.hooks = {}
        self.argument_shapes = [] if os.getenv("ASCEND_HOTRELOAD_LIGHT_AUDIT") == "1" else None
        self.return_keys = [] if self.argument_shapes is not None else None
        self.errors = 0
        self.callback = self.return_callback = None
        self.selected = None
        self.local_callbacks = {}

    def claim(self):
        api = self.api
        if api is None or sys.implementation.name != "cpython":
            return False
        # Leave debugger, coverage, profiler and optimizer IDs alone.
        for number in (3, 4):
            try:
                api.use_tool_id(number, self.name)
            except ValueError:
                continue
            self.tool = number
            self.callback = self._enter
            api.register_callback(number, api.events.PY_START, self.callback)
            self.mask = api.events.PY_START
            if self.return_keys is not None:
                self.return_callback = self._returned
                api.register_callback(number, api.events.PY_RETURN, self.return_callback)
                self.mask |= api.events.PY_RETURN
            return True
        return False

    def add(self, fn, code, receiver, hit):
        if self.tool is None or id(code) in self.hooks:
            raise RuntimeError("ambiguous function or inactive observation window")
        self.hooks[id(code)] = (code, fn.__globals__, receiver, hit)
        self.api.set_local_events(self.tool, code, self._events(code))

    def _events(self, code):
        return self.mask | (self.selected.events.get(id(code), 0) if self.selected else 0)

    def select(self, probe, selection, names):
        """Configure direct observations before opening inference, also for shared tools."""
        args = [key[4:] for key in selection.get("parameters", ()) if key.startswith("arg.")]
        coverage = selection.get("execution") == "coverage"
        if not (args or coverage):
            return
        from .python_points import Selection
        if self.selected is None:
            self.selected = Selection()
        self.selected.add(probe, names, args, coverage, self.tool is not None)
        for key, events in self.selected.events.items():
            for event in (self.api.events.INSTRUCTION, self.api.events.BRANCH):
                if events & event and event not in self.local_callbacks:
                    cb = self._changed
                    self.api.register_callback(self.tool, event, cb)
                    self.local_callbacks[event] = cb
            # _Entries arms its code objects after all receivers have been added.
            if key in self.hooks:
                code = self.hooks[key][0]
                self.api.set_local_events(self.tool, code, self._events(code))

    def details(self, names, proof):
        return self.selected.details(names, proof)

    def _changed(self, code, offset, destination=None):
        try:
            key = id(code)
            if offset not in self.selected.offsets[key]:
                return
            expected, namespace, bound, _ = self.hooks[key]
            frame = sys._getframe(1)
            if expected is not code or frame.f_code is not code or frame.f_globals is not namespace:
                self.errors += 1
                return
            receiver = id(frame.f_locals[code.co_varnames[0]]) if bound else None
            self.selected.event(key, receiver, offset, destination)
        except Exception:
            self.errors += 1

    def _enter(self, code, offset):
        # Do not raise while another rank may be entering a collective.
        try:
            expected, namespace, bound, hit = self.hooks[id(code)]
            frame = sys._getframe(1)
            if expected is not code or frame.f_code is not code or frame.f_globals is not namespace:
                self.errors += 1
                return
            if self.argument_shapes is not None and len(self.argument_shapes) < 48:
                self._sample(frame, code, bound)
            owner = frame.f_locals[code.co_varnames[0]] if bound else None
            hit(owner)
            if self.selected:
                self.selected.enter(id(code), id(owner) if bound else None, frame)
        except Exception:
            self.errors += 1

    def _sample(self, frame, code, bound):
        # Dedicated experiment only. Do not read tensor contents or keep arguments.
        torch = sys.modules.get("torch")
        args = {}
        for key in code.co_varnames[int(bound):code.co_argcount + code.co_kwonlyargcount]:
            value = frame.f_locals.get(key)
            if torch is not None and isinstance(value, torch.Tensor):
                args[key] = {"dtype": str(value.dtype), "shape": list(value.shape)}
            elif type(value) in (bool, int, type(None)):
                args[key] = value
            else:
                args[key] = type(value).__name__
        # Only the disposable experiment opts into recording integer constants.
        values = [c for c in code.co_consts if type(c) is int and abs(c) < 2**63]
        self.argument_shapes.append({"function": code.co_qualname, "arguments": args,
                                     "integer_constants": values[:128]})

    def _returned(self, code, offset, result):
        # Optional experiment witness: a concrete integer-key lookup selected
        # the exact returned object. Never retain the object or examine its data.
        try:
            if len(self.return_keys) >= 48:
                return
            frame = sys._getframe(1)
            if self.hooks[id(code)][0] is not code or frame.f_code is not code:
                self.errors += 1
                return
            for name in code.co_varnames[:code.co_nlocals]:
                obj = frame.f_locals.get(name)
                if type(obj) is dict and len(obj) == 1:
                    key, value = next(iter(obj.items()))
                    if type(key) is int and abs(key) < 2**63 and value is result:
                        self.return_keys.append(key)
                        break
        except Exception:
            self.errors += 1

    def close(self):
        if self.tool is None:
            return
        api, number = self.api, self.tool
        if api.get_tool(number) != self.name or api.get_events(number):
            raise RuntimeError("entry listener ownership changed")
        for code, *_ in self.hooks.values():
            if api.get_local_events(number, code) != self._events(code):
                self.errors += 1
            api.set_local_events(number, code, 0)
            if api.get_local_events(number, code):
                raise RuntimeError("entry listener still active")
        prior = api.register_callback(number, api.events.PY_START, None)
        if prior is not self.callback:
            raise RuntimeError("entry callback ownership changed")
        if self.return_callback is not None:
            old = api.register_callback(number, api.events.PY_RETURN, None)
            if old is not self.return_callback:
                raise RuntimeError("return callback ownership changed")
            self.return_callback = None
        for event, callback in self.local_callbacks.items():
            if api.register_callback(number, event, None) is not callback:
                raise RuntimeError("coverage listener ownership changed")
        self.local_callbacks.clear()
        api.free_tool_id(number)
        self.tool = None
        self.hooks.clear()
        self.callback = None
