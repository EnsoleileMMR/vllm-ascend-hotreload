"""Linux tests with an isolated, CPU-only child. No device or serving process required."""
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import unittest

from vllm_ascend_hotreload.api.journal import exclusive
from vllm_ascend_hotreload.api.supervisor import supervise


@unittest.skipUnless(sys.platform=="linux","Linux process groups and flock")
class Isolation(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)

    def test_lock_and_stale_socket(self):
        path=self.root/"admin.sock"
        with exclusive(self.root):
            with socket.socket(socket.AF_UNIX) as s:
                s.bind(str(path))
                with self.assertRaises(BlockingIOError):
                    with exclusive(self.root):self.fail("second owner")
                self.assertTrue(path.is_socket())
        with exclusive(self.root):
            self.assertFalse(path.exists())
        path.write_bytes(b"other")
        with self.assertRaises(PermissionError):
            with exclusive(self.root):self.fail("unexpected file")
        self.assertEqual(path.read_bytes(),b"other")

    def test_recover_stall(self):
        marker=self.root/"starts"
        code="""
from pathlib import Path
from vllm_ascend_hotreload.api.supervisor import Progress
import os,signal,sys,time
p=Path(sys.argv[1])
first=not p.exists()
with p.open("a") as f:print(os.getpid(),file=f)
if first:
    signal.signal(signal.SIGTERM,signal.SIG_IGN)
    Progress().mark('mutate')
    time.sleep(60)
else:
    Progress().mark('idle')
"""
        ret=supervise([sys.executable,"-c",code,str(marker)],startup=8,operation=.5,grace=.4)
        self.assertEqual(ret,0)
        first,second=marker.read_text().splitlines()
        self.assertNotEqual(first,second)
        with self.assertRaises(ProcessLookupError):os.kill(int(first),0)

    def test_no_infinite_restart(self):
        marker=self.root/"starts"
        code="""
import sys,time
from vllm_ascend_hotreload.api.supervisor import Progress
with open(sys.argv[1],"a") as f:print("start",file=f)
Progress().mark("mutate")
time.sleep(60)
"""
        self.assertEqual(supervise([sys.executable,"-c",code,str(marker)],
            startup=8,operation=.4,grace=.5),124)
        self.assertEqual(len(marker.read_text().splitlines()),2)

    def test_start_failure_stops(self):
        self.assertEqual(supervise([sys.executable,"-c","raise SystemExit(2)"],startup=5),1)


if __name__=="__main__":unittest.main()
