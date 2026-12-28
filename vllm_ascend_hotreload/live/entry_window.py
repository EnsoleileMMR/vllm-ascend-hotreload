"""Per-code entry events, restricted to the closed verification window."""
import sys
from uuid import uuid4


class EntryWindow:
    """Own one unused PEP 669 tool. Never enable any global event."""

    def __init__(self):
        self.api = getattr(sys, "monitoring", None)
        self.tool = None
        self.name = "ascend.reload." + uuid4().hex
        self.hooks = {}
        self.errors = 0
        self.callback = self._enter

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
            api.register_callback(number, api.events.PY_START, self.callback)
            return True
        return False

    def add(self, fn, code, receiver, hit):
        if self.tool is None or id(code) in self.hooks:
            raise RuntimeError("ambiguous function or inactive observation window")
        self.hooks[id(code)] = (code, fn.__globals__, receiver, hit)
        self.api.set_local_events(self.tool, code, self.api.events.PY_START)

    def _enter(self, code, offset):
        # Do not raise while another rank may be entering a collective.
        try:
            expected, namespace, bound, hit = self.hooks[id(code)]
            frame = sys._getframe(1)
            if expected is not code or frame.f_code is not code or frame.f_globals is not namespace:
                self.errors += 1
                return
            hit(frame.f_locals[code.co_varnames[0]] if bound else None)
        except Exception:
            self.errors += 1

    def close(self):
        if self.tool is None:
            return
        api, number = self.api, self.tool
        if api.get_tool(number) != self.name or api.get_events(number):
            raise RuntimeError("entry listener ownership changed")
        for code, *_ in self.hooks.values():
            if api.get_local_events(number, code) != api.events.PY_START:
                self.errors += 1
            api.set_local_events(number, code, 0)
            if api.get_local_events(number, code):
                raise RuntimeError("entry listener still active")
        prior = api.register_callback(number, api.events.PY_START, None)
        if prior is not self.callback:
            raise RuntimeError("entry callback ownership changed")
        api.free_tool_id(number)
        self.tool = None
        self.hooks.clear()
