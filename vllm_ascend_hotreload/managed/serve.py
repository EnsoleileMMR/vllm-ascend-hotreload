"""Launch a native vLLM child with optional, local-only management."""

import asyncio
from contextlib import contextmanager, nullcontext
import os
import signal
import sys
import tempfile

from .controller import Controller
from .ipc import CONTROL, MANAGED, directory, listen
from .profile import EXTENSION
from .worker_rpc import WRAPPER_ENV


def invocation(native, session, environ):
    if len(native) < 2 or os.path.basename(native[0]) != "vllm" or native[1] != "serve":
        raise ValueError("expected -- vllm serve MODEL [native options]")
    cmd = list(native)
    # A config file can contain its own extension. Do not silently override it.
    flags = {arg.split("=", 1)[0].replace("_", "-") for arg in native[2:]}
    env = dict(environ)
    from ..live.agent_hook import ENV
    env.pop(ENV, None)
    env.pop(WRAPPER_ENV, None)
    if flags.intersection({"--worker-extension-cls", "--config", "-c"}) or "--" in native:
        env[WRAPPER_ENV] = "1"
    else:
        cmd.extend(["--worker-extension-cls", EXTENSION])
    if "VLLM_PLUGINS" in env:
        plugins = env["VLLM_PLUGINS"].split(",")
        if "ascend_hotreload" not in plugins:
            env["VLLM_PLUGINS"] = ",".join([x for x in plugins if x] + ["ascend_hotreload"])
    env.update({MANAGED: str(session), "RSI_LIVE_JOURNAL_DIR": str(session), "RSI_LIVE_SCHEDULER": "1"})
    return cmd, env


@contextmanager
def claim(root):
    import fcntl
    with (root / "owner.lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("a controller already owns this name") from exc
        yield


async def serve(name, native, workspace=None, enable_reconfigure=False, *, policy="strict", queue_capacity=256, queue_timeout=90,
                pd_peer=None, limits_profile=None, limits_pins=(), limits_ref=None, boot_worktree=None,
                restart_profile=None, restart_ref=None, auto_workspace=False, native_dir=None, native_builder=None,
                checkpoint_id=None, checkpoint_store=None):
    if not 0 <= queue_capacity <= 65536 or not 1 <= queue_timeout <= 3600:
        raise ValueError("queue capacity must be 0–65536 and timeout must be 1–3600 seconds")
    root = directory(name, create=True)
    with claim(root):
        from pathlib import Path
        session = Path(tempfile.mkdtemp(prefix="s-", dir=root))
        if len(os.fsencode(session / "api-2147483647.sock")) >= 108:
            raise ValueError("use a shorter ASCEND_HOTRELOAD_HOME or deployment name")
        cmd, env = invocation(native, session, os.environ)
        from ..atomic import startup
        env.pop(startup.BOOT, None)
        if checkpoint_store is not None:
            if not Path(checkpoint_store).is_absolute():
                raise ValueError("--store requires an absolute private directory")
            os.environ[startup.ENV] = env[startup.ENV] = str(checkpoint_store)
        if checkpoint_id is not None:
            if boot_worktree or restart_ref or pd_peer or native_dir:
                raise ValueError("checkpoint startup requires an independent managed instance")
            workspace = await asyncio.to_thread(startup.prepare, session, env, workspace, native, checkpoint_id)
        if policy == "agent":
            from ..live.agent_hook import ENV
            (session / "hooks").mkdir(mode=0o700)
            env[ENV] = str(session)
        if native_dir is not None and not (auto_workspace or workspace or boot_worktree):
            raise ValueError("--native-dir requires a private development workspace")
        if native_builder is not None and (not native_dir or not auto_workspace or boot_worktree):
            raise ValueError("--native-builder requires hr serve --native-dir and a running development workspace")
        if auto_workspace:
            from .checkout import initialize, PACKAGES
            edits = Path(workspace).expanduser().absolute() if workspace else session / "edit"
            if not edits.exists():
                initialize(edits, PACKAGES)
            workspace = str(edits.resolve(strict=True))
            if Path.cwd().resolve().is_relative_to(Path(workspace)):
                raise ValueError("launch from outside the editable workspace")
        from ..live.reference import configure
        configure(env, limits_profile, limits_pins, receipt=limits_ref, workspace=workspace or boot_worktree)
        from . import restart_reference
        restart = restart_reference.configure(env, session, native, boot_worktree, restart_profile,
                                              restart_ref, workspace, native_dir=native_dir)
        env.update(ASCEND_HOTRELOAD_QUEUE_CAPACITY=str(queue_capacity),
                   ASCEND_HOTRELOAD_QUEUE_TIMEOUT=str(queue_timeout))
        source = None
        if workspace:
            from .source import Workspace
            source = Workspace(workspace, session, env)
            from time import time_ns
            source.startup_ns = time_ns()
            if checkpoint_id:
                source.checkpoint_root = session / "cold"
            if native_dir is not None:
                source.enroll_native(native_dir)
            if native_builder is not None:
                from .native_build import NativeBuilder
                source.native_builder = NativeBuilder(source, native_builder)
            elif auto_workspace and not native_dir and not boot_worktree and os.name == "posix":
                from .native_build import NativeBuilder
                source.native_builder = NativeBuilder.builtin(source)
            if auto_workspace:
                print(f"hr target={name} session={session.name} workspace={source.root}", file=sys.stderr, flush=True)
        from .pd_transfer import PEER_ENV
        env.pop(PEER_ENV, None)
        if pd_peer:
            if pd_peer == name:
                raise ValueError("the P/D peer must be another deployment")
            env[PEER_ENV] = pd_peer
        control = Controller(session, source, pd_peer=pd_peer, restart=restart, policy=policy)
        control.startup_recipe = startup.recipe(native)
        admin = nullcontext()
        if enable_reconfigure:
            from .admin import listener
            admin = listener(root, control, env)
            print(f"Admin Unix socket {root / 'admin.sock'}", file=sys.stderr)
        server = await listen(root / CONTROL, control.handle)
        async with server, admin:
            proc = await asyncio.create_subprocess_exec(*cmd, env=env, start_new_session=True)
            control.native_pid = proc.pid
            print(f"Hot reload controller {name!r}, native pid {proc.pid}, receipts {session}",
                  file=sys.stderr, flush=True)

            def forward(sig):
                if proc.returncode is None:
                    try:
                        proc.send_signal(sig)
                    except ProcessLookupError:
                        pass

            loop = asyncio.get_running_loop()
            for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                loop.add_signal_handler(sig, forward, sig)
            try:
                code = await proc.wait()
                return 128 - code if code < 0 else code
            finally:
                for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                    loop.remove_signal_handler(sig)
                if proc.returncode is None:
                    forward(signal.SIGTERM)
                    await proc.wait()
