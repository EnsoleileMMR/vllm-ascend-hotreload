import asyncio
import os
from pathlib import Path
import sys
import tempfile
import unittest

from vllm_ascend_hotreload.managed.evaluation import measure


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux evaluator process groups")
class Foreground(unittest.IsolatedAsyncioTestCase):
    async def test_outcomes(self):
        self.assertEqual(await measure(["/no/such/executable"], {}), {"error": "spawn_failed"})
        self.assertEqual(await measure([sys.executable, "-c", "import os; os.kill(os.getpid(),9)"],
                                       {}), {"exit_code": -9})
        self.assertEqual(await measure([sys.executable, "-c", "import time; time.sleep(30)"],
                                       {}, timeout=.15), {"error": "timeout"})

    async def test_killed_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "started"
            code = ("import os,sys,time; child=os.fork(); "
                    "child and open(sys.argv[1],'w').write(f'{os.getpid()} {child}'); time.sleep(20)")
            script = ("import asyncio,sys; from vllm_ascend_hotreload.managed.evaluation import measure; "
                      "asyncio.run(measure(sys.argv[1:],{}))")
            proc = await asyncio.create_subprocess_exec(sys.executable, "-c", script, sys.executable,
                                                         "-c", code, str(path))
            try:
                for _ in range(250):
                    if path.exists() and path.read_text():
                        break
                    await asyncio.sleep(.02)
                ids = path.read_text().split()
                self.assertEqual(len(ids), 2)
            finally:
                if proc.returncode is None:
                    proc.kill()
                await proc.wait()

            def stopped(pid):
                try:
                    return Path("/proc", pid, "stat").read_text().split()[2] in ("Z", "X")
                except (FileNotFoundError, ProcessLookupError):
                    return True

            for _ in range(100):
                if all(map(stopped, ids)):
                    return
                await asyncio.sleep(.02)
            self.fail("evaluator or child still running")
