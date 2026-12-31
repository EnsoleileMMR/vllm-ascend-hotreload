"""A sampler may also be used inside a registered graph layer."""
from types import ModuleType, SimpleNamespace
from unittest import TestCase

from vllm_ascend_hotreload.triton_live import _model_uses_owner


def module():
    mod = ModuleType("unknown")
    exec("kernel = object()\ndef launch(): return kernel\ndef outer(): return launch()", vars(mod))
    return mod


class RecipeGraph(TestCase):
    def test_live_owner(self):
        owner, other = module(), module()
        class Layer:
            @property
            def dangerous(self):
                raise AssertionError
        layer = Layer()
        runner = SimpleNamespace(model=SimpleNamespace(_modules={"child": layer}))
        layer.library = other
        self.assertFalse(_model_uses_owner(runner, owner, ("kernel",)))
        layer.library = owner
        self.assertTrue(_model_uses_owner(runner, owner, ("kernel",)))
        layer.library = owner.outer
        self.assertTrue(_model_uses_owner(runner, owner, ("kernel",)))

    def test_imported_wrapper(self):
        owner = module()
        scope = {"alias": owner.outer}
        exec("class Layer:\n    def forward(self): return alias()", scope)
        runner = SimpleNamespace(model=scope["Layer"]())
        self.assertTrue(_model_uses_owner(runner, owner, ("kernel",)))
        scope["alias"] = module().outer
        self.assertFalse(_model_uses_owner(runner, owner, ("kernel",)))
