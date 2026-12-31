"""Transfer a fresh private Ascend JIT load to a revision, on audited backends only.

The JIT still performs dependency hashing, compilation, specialization and
launch. Only cold compilation / initialization on this new object is wrapped.
Existing kernels, cache hits returned by a shared backend and external loader
callbacks do not confer ownership.
"""
import inspect
import weakref
from hashlib import sha256
from pathlib import Path

from .programs import _DRIVER_ERRORS, preparing


def _backend():
    # This particular loader creates a new CANN binary on every successful
    # load_binary call and has neither a finalizer nor an unload API. Other
    # backends retain full ownership until their contract has been audited.
    # Probe only at private JIT preparation. A package version describes
    # neither a vendor backport nor the currently active driver. Do not cache
    # failed discovery or retain an old driver across preparations.
    try:
        from triton.backends.ascend.block_batching import BatchKernel
        from triton.compiler import compile as compile_kernel
        from triton.compiler.compiler import CompiledKernel
        from triton.runtime import driver
        from triton.runtime.jit import JITFunction
        utils = driver.active.utils
        if (type(utils).__module__ != "triton.backends.ascend.driver" or hasattr(utils, "unload_module")
                or hasattr(CompiledKernel, "__del__") or "load_binary" in vars(utils)
                or not all(isinstance(cls, type) for cls in (JITFunction, CompiledKernel, BatchKernel))
                or not callable(compile_kernel) or not callable(type(utils).load_binary)):
            return None
        source = Path(inspect.getfile(type(utils))).with_name("npu_utils.cpp")
        init = CompiledKernel._init_handles_impl
        if (sha256(inspect.getsource(JITFunction.create_binder).encode()).hexdigest()
                != "8a8ee96ac783bebd1da296ccc6f90a45fffdd092f9eb48d4f118a1f55edb0800"
                or sha256(source.read_bytes()).hexdigest()
                != "8504b5c85366696aa2d7df62a156547c3f6af211e6ebed63752b0ab665406c95"
                or sha256(inspect.getsource(init).encode()).hexdigest()
                != "f8783a78046c77a4890456bb5f771ec5212388c5dd99fef6148e5fc909245048"):
            return None
        # The same source contains an old rtFunctionRegister branch. Require
        # the CANN binary API from the selected build, not just the version.
        symbols = Path(utils.get_so_path()).read_bytes()
        if b"aclrtBinaryLoadFromData\0" not in symbols or b"aclrtBinaryUnLoad\0" in symbols:
            return None
        return JITFunction, CompiledKernel, BatchKernel, compile_kernel, init, utils, type(utils).load_binary
    except Exception:
        # Import hooks and vendor utility discovery may also raise e.g.
        # LookupError or AssertionError. This optional ownership probe never
        # loads a kernel. Actual compiler and runtime errors still propagate.
        return None


def _expired(*args, **kwargs):
    raise RuntimeError("retired private Triton kernel")


def attach(value, *, launcher=None):
    """Called only by the fresh-source builders, before the first specialization."""
    revision = preparing()
    if revision is None:
        return False
    backend = _backend()
    if backend is None:
        revision.borrowed["unverified_backend"] += 1
        return False
    jit_type, kernel_type, batch_type, compiler, init, utils, load = backend
    jit = value
    for _ in range(5):
        if type(jit) is jit_type:
            break
        jit = getattr(jit, "fn", None)
    if (type(jit) is not jit_type or jit.device_caches or "compile" in vars(jit)
            or getattr(jit.device_caches, "default_factory", None) != jit.create_binder
            or not jit.fn.__code__.co_filename.startswith("<ascend-hr-")):
        revision.borrowed["shared_jit"] += 1
        return False
    original = jit.device_caches.default_factory
    owner = weakref.ref(jit)

    def reserve(result, variant):
        if type(result) is not kernel_type or getattr(result.src, "fn", None) is not owner():
            # A hit in a shared compiler cache may refer to a previous JIT.
            # Leave ownership with the backend, without authorizing that
            # object as proof that the new launcher executed.
            revision.borrowed["external_compilation"] += 1
            return
        if result.module is not None or result._initialization_started or "_init_handles_impl" in vars(result):
            revision.borrow_jit(launcher, result, "external_compilation")
            return
        ref = weakref.ref(result)

        def initialize():
            from triton.runtime import driver
            kernel = ref()
            if revision.retired or kernel is None:
                return _expired()
            # Triton's per-instance lock runs this at most once. Only a fresh,
            # exclusively initiated load on the original driver is eligible.
            del kernel._init_handles_impl
            if (kernel.module is not None or driver.active.utils is not utils
                    or type(utils).load_binary is not load or "load_binary" in vars(utils)
                    or hasattr(utils, "unload_module") or hasattr(kernel_type, "__del__")):
                revision.borrow_jit(launcher, kernel, "external_loader")
                return init(kernel)
            try:
                context = revision.registry.driver.context()
            except _DRIVER_ERRORS:
                revision.borrow_jit(launcher, kernel, "unverified_context")
                return init(kernel)
            try:
                return init(kernel)
            finally:
                if kernel._load_hook_started:
                    # A load hook receives untracked raw handles.
                    revision.borrow_jit(launcher, kernel, "external_load_hook")
                elif type(kernel.module) is int and kernel.module and kernel.function:
                    revision.take_jit(kernel, ref, context, variant, launcher)
                else:
                    revision.borrowed["incomplete_load"] += 1

        result._init_handles_impl = initialize

    def compile_one(*args, **kwargs):
        if revision.retired:
            return _expired()
        result = compiler(*args, **kwargs)
        # The backend can return two separately loaded executables, even
        # when the launch always selects the same one. A later grid can pick
        # the other program. Never count loading as dispatch evidence.
        if type(result) is batch_type:
            reserve(result.baseline, "baseline")
            if result.candidate is not None and result.candidate is not result.baseline:
                reserve(result.candidate, "candidate")
        else:
            reserve(result, "single")
        return result

    def binder():
        # Intercept the fresh compile before a FutureKernel or backend cache
        # can publish it. No change to JIT.run or the normal launch path.
        if revision.retired:
            return _expired()
        row = original()
        if jit.compile is compiler:
            jit.compile = compile_one
        else:
            revision.borrow_jit(launcher, None, "external_compiler")
        return row

    revision.kernels.append((jit, binder))
    revision.private_jit.add(launcher)
    jit.device_caches.default_factory = binder
    return True


def detach(revision):
    # Drop only the retired revision's private specialization cache. A shared
    # execution registry / outstanding launcher may still retain the actual
    # CompiledKernel. Its weakref gates unload at a later safe point.
    for jit, wrapper in revision.kernels:
        caches = getattr(jit, "device_caches", None)
        if getattr(caches, "default_factory", None) is not wrapper:
            revision.borrowed["external_cache"] += 1
            continue
        caches.default_factory = _expired
        jit.compile = _expired
        jit.run = _expired
        caches.clear()
    revision.kernels.clear()
