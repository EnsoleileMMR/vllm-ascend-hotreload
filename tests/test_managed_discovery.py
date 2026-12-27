"""Agent entry points: CLI help, stdin and read-only local target discovery."""
import contextlib
import io
import json
import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from vllm_ascend_hotreload import live_cli
from vllm_ascend_hotreload.managed import cli, discovery, ipc


class EntryPoints(unittest.TestCase):
    def test_help_names_both_protocols(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(live_cli.main(["--help"]), 0)
        for word in ("serve", "list", "--target", "trial", "rollback", "--url", "--token-file"):
            self.assertIn(word, out.getvalue())

    def test_invalid_arguments_json_does_not_echo_command(self):
        for command in (["--target", "abc", "plan", "--kind", "private"], ["list", "--limit", "private"]):
            with contextlib.redirect_stderr(io.StringIO()) as out, self.assertRaises(SystemExit) as exc:
                live_cli.main(command + ["--json"])
            self.assertEqual(exc.exception.code, 2)
            self.assertEqual(json.loads(out.getvalue())["code"], "INVALID_ARGUMENTS")
            self.assertNotIn("private", out.getvalue())

    def test_stdin_matches_file_guards(self):
        def read(data):
            stream = io.TextIOWrapper(io.BytesIO(data))
            with stream, patch.object(cli.sys, "stdin", stream):
                return cli.message(cli.parse(["--target", "dev", "plan", "--spec", "-", "--json"]))

        self.assertEqual(read(b'{"settings":{"max_num_seqs":4}}')["desired"], {"settings": {"max_num_seqs": 4}})
        for invalid in (b'{"settings":{},"settings":{}}', b'{"x":NaN}', b'{}' + b' '*16383, b''):
            with self.assertRaises(ValueError):
                read(invalid)


@unittest.skipUnless(os.name == "posix", "requires Unix-domain sockets and POSIX ownership")
class Discovery(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.base = Path(root.name) / "hr"
        env = patch.dict(os.environ, ASCEND_HOTRELOAD_HOME=str(self.base))
        env.start()
        self.addCleanup(env.stop)
        self.commands = []

    async def attach(self, name):
        async def snapshot(msg):
            self.commands.append(msg)
            member = {"topology": {"dp": 2}, "serving_port": 8123, "instance": "private"}
            return {"code": "GROUP_READY", "frontends": [member, member], "revision": 3,
                    "session": "s-1", "spec": {"settings": {"model": "private", "max_num_active_reqs": 7,
                                                             "long_prefill_token_threshold": 0, "secret": 10}}}

        server = await ipc.listen(ipc.directory(name, create=True) / ipc.CONTROL, snapshot)
        self.addAsyncCleanup(server.wait_closed)
        self.addCleanup(server.close)

    async def test_empty_does_not_create_paths(self):
        self.assertEqual((await discovery.discover())["deployments"], [])
        self.assertFalse(self.base.exists())
        for invalid in (0, 65, False):
            with self.assertRaises(ValueError):
                await discovery.discover(limit=invalid)
        self.base.mkdir(mode=0o700)
        self.base.chmod(0o755)
        with self.assertRaises(ValueError):
            await discovery.discover()

    async def test_list_only_owned_sockets_and_paginate(self):
        await self.attach("zulu")
        await self.attach("alpha")
        ipc.directory("archived", create=True)
        (ipc.directory("fake", create=True) / ipc.CONTROL).write_text("not a socket")
        (self.base / "alias").symlink_to(self.base / "alpha", target_is_directory=True)
        (ipc.directory("link", create=True) / ipc.CONTROL).symlink_to(self.base / "alpha" / ipc.CONTROL)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            stale = ipc.directory("old", create=True) / ipc.CONTROL
            sock.bind(str(stale))
            stale.chmod(0o600)
        response = await discovery.discover(limit=1)
        self.assertEqual(response["next_after"], "alpha")
        self.assertEqual(response["deployments"], [{"target": "alpha", "code": "GROUP_READY", "session": "s-1",
                                                   "api_count": 2, "revision": 3, "topology": {"dp": 2},
                                                   "serving_port": 8123,
                                                   "limits": {"max_num_active_reqs": 7,
                                                              "long_prefill_token_threshold": 0}}])
        tail = await discovery.discover(after=response["next_after"])
        self.assertIsNone(tail["next_after"])
        self.assertEqual(tail["deployments"][0], {"target": "old", "code": "UNAVAILABLE"})
        self.assertEqual(tail["deployments"][1]["target"], "zulu")
        self.assertEqual(self.commands, [{"action": "status"}] * 2)
        self.assertTrue(stale.is_socket())
