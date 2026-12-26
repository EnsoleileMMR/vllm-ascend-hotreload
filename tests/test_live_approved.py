"""Offline signing, exact-scope verification and revocation without an NPU."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import FrozenInstanceError
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from vllm_ascend_hotreload.live import approved


EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "live"


class Approvals(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.store = self.base / "store"
        self.key = self.base / "signing-key"
        self.pub = approved.keygen(self.key)
        self.scope = dict(kind="python", site="model.layers.1.forward", profile="test-engine.1")
        self.settings = dict(store=self.store, key=self.key, **self.scope)
        self.script = EXAMPLES / "observe.py"
        settings = patch.dict(os.environ, {
            "RSI_LIVE_STORE": str(self.store), "RSI_LIVE_PROFILE": self.scope["profile"],
            "RSI_LIVE_PUBKEY_HEX": self.pub,
        })
        settings.start()
        self.addCleanup(settings.stop)

    def publish(self, file=None, **changes):
        return approved.publish(**{**self.settings, "file": file or self.script, **changes})

    def resolve(self, variant, **changes):
        return approved.resolve(**{"kind": self.scope["kind"], "site": self.scope["site"],
                                   "variant": variant, **changes})

    def test_no_code_execution_and_snapshot_is_immutable(self):
        file = self.base / "probe.py"
        data = b"raise RuntimeError('never run')\ndef replace(original,*a,**k): return original(*a,**k)\n"
        file.write_bytes(data)
        digest = self.publish(file)
        self.assertEqual(sha256(data).hexdigest(), digest)
        file.unlink()
        with patch("builtins.compile", side_effect=AssertionError("verification must not compile")):
            candidate = self.resolve(digest)
        self.assertEqual(candidate.digest, digest)
        self.assertEqual(candidate.payload, data)
        self.assertNotIn("never run", repr(candidate))
        self.assertEqual(candidate.abi, "python-v1")
        with self.assertRaises(FrozenInstanceError):
            candidate.abi = "copy"

    def test_examples_and_native_never_need_an_import(self):
        for filename, kind, site, abi in (
            ("observe.py", "python", "runner.sample", "python-v1"),
            ("scale.py", "python", "model.forward", "python-v1"),
            ("retile.py", "triton", "qwen4.hc_combine_final", "triton-v1"),
            ("rank_kernel.py", "triton", "sample.token_ranks", "triton-v1"),
            ("gdn_linked.py", "triton", "gdn.fused_gating", "triton-v1"),
        ):
            digest = self.publish(EXAMPLES / filename, kind=kind, site=site)
            self.assertEqual(approved.resolve(kind, site, digest).abi, abi)

        # A header-only fixture covers envelope transport, not dynamic loading.
        binary = self.base / "module.so"
        binary.write_bytes(b"\x7fELF\x02\x01\x01" + bytes(9) + b"\x03\x00" + bytes(46))
        with self.assertRaisesRegex(ValueError, "ABI"):
            self.publish(binary, kind="native")
        digest = self.publish(binary, kind="native", abi="copy")
        self.assertEqual(self.resolve(digest, kind="native").abi, "copy")
        with self.assertRaisesRegex(ValueError, "conflicting"):
            self.publish(binary, kind="native", abi="copy_small")
        with self.assertRaisesRegex(ValueError, "ELF"):
            self.publish(kind="native", abi="copy")

    def test_missing_configuration_wrong_profile_and_wrong_key(self):
        digest = self.publish()
        for name in ("RSI_LIVE_STORE", "RSI_LIVE_PUBKEY_HEX", "RSI_LIVE_PROFILE"):
            with patch.dict(os.environ, {name: ""}), self.assertRaisesRegex(ValueError, "disabled"):
                self.resolve(digest)
        for name, other in (
            ("RSI_LIVE_STORE", "relative/store"),
            ("RSI_LIVE_PROFILE", "other-engine"),
            ("RSI_LIVE_PUBKEY_HEX", "not-a-key"),
            ("RSI_LIVE_PUBKEY_HEX", approved.keygen(self.base / "other-key")),
        ):
            with patch.dict(os.environ, {name: other}), self.assertRaises(ValueError):
                self.resolve(digest)

    def test_untrusted_strings_never_form_paths(self):
        digest = self.publish()
        for bad in ("../private", "F" * 64, "1" * 63, "0" * 65, 1, [], b"q"):
            with self.assertRaises(ValueError):
                self.resolve(bad)
        for site in ("", "../other", "model.*", "model.\x00", "model..forward", "x" * 513, None):
            with self.assertRaises(ValueError):
                self.resolve(digest, site=site)
        for kind in ("triton", "native", "custom", "../python", []):
            with self.assertRaises(ValueError):
                self.resolve(digest, kind=kind)

    def test_exact_scope_even_if_grant_is_copied(self):
        first = self.publish()
        original = next(self.store.glob("*.grant")).read_bytes()
        second = self.publish(site="model.forward")
        self.assertEqual(first, second)
        for path in self.store.glob("*.grant"):
            path.write_bytes(original)
        with self.assertRaisesRegex(ValueError, "scope"):
            self.resolve(second, site="model.forward")
        self.assertEqual(self.resolve(first).site, self.scope["site"])

    def test_any_tampering_is_rejected(self):
        digest = self.publish()
        path = next(self.store.glob("*.grant"))
        data = path.read_bytes()
        for pos in (0, 63, 64, -1):
            tampered = bytearray(data)
            tampered[pos] ^= 1
            path.write_bytes(tampered)
            with self.assertRaisesRegex(ValueError, "signature"):
                self.resolve(digest)
        for invalid in (b"", b"x", data[:64], data + b"\n"):
            path.write_bytes(invalid)
            with self.assertRaises(ValueError):
                self.resolve(digest)

    def test_wrongly_signed_content_digest_fails_closed(self):
        digest = self.publish()
        path = next(self.store.glob("*.grant"))
        _, signer = approved._publisher(self.store, self.key)
        header = approved._metadata(self.scope, digest, "python-v1", "grant")
        path.write_bytes(approved._sign(signer, header, b"other payload"))
        with self.assertRaisesRegex(ValueError, "digest"):
            self.resolve(digest)

    def test_revocation_does_not_break_snapshot_or_another_site(self):
        digest = self.publish()
        self.publish(site="runner.sample")
        active = self.resolve(digest)
        for _ in range(2):
            approved.revoke(**self.settings, variant=digest)
        with self.assertRaisesRegex(ValueError, "revoked"):
            self.resolve(digest)
        with self.assertRaisesRegex(ValueError, "revoked"):
            self.publish()
        self.assertEqual(active.payload, self.script.read_bytes())
        self.assertEqual(self.resolve(digest, site="runner.sample").payload, active.payload)
        new = self.publish(EXAMPLES / "scale.py")
        self.assertEqual(self.resolve(new).digest, new)
        next(self.store.glob("*.revoked")).write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            self.resolve(digest)

    def test_private_key_cannot_be_served_or_replaced(self):
        private_bytes = self.key.read_bytes()
        with self.assertRaises(FileExistsError):
            approved.keygen(self.key)
        self.assertEqual(self.key.read_bytes(), private_bytes)
        with self.assertRaisesRegex(ValueError, "outside"):
            approved.keygen(self.store / "key")
        with self.assertRaises(ValueError):
            self.publish(self.key)
        inside = self.store / "mistaken-key"
        inside.write_bytes(private_bytes)
        with self.assertRaisesRegex(ValueError, "outside"):
            self.publish(key=inside)

    def test_invalid_sources_fail_before_publication(self):
        path = self.base / "input.py"
        for data in (
            b"", b"pass", b"return None", b"def replace(): pass", b"def build(): pass",
            b"def replace(o,*a,**k): pass\ndef replace(o,*a,**k): pass",
            b"async def replace(o,*a,**k): pass",
            b"# coding:latin-1\ndef replace(o,*a,**k): pass",
            b"z" * (256 * 1024 + 1),
        ):
            path.write_bytes(data)
            with self.assertRaises((ValueError, SyntaxError)):
                self.publish(path)
        with self.assertRaisesRegex(ValueError, "ABI"):
            self.publish(abi="triton-v1")
        self.assertFalse(list(self.store.glob("*.grant")))

    @unittest.skipUnless(os.name == "posix", "POSIX ownership and special files")
    def test_permissions_links_and_special_files(self):
        digest = self.publish()
        self.key.chmod(0o640)
        with self.assertRaisesRegex(ValueError, "owner-only"):
            self.publish()
        self.store.chmod(0o750)
        with self.assertRaisesRegex(ValueError, "private"):
            self.resolve(digest)
        self.store.chmod(0o700)
        path = next(self.store.glob("*.grant"))
        other = path.rename(self.base / "moved")
        path.symlink_to(other)
        with self.assertRaisesRegex(ValueError, "links"):
            self.resolve(digest)
        path.unlink()
        os.mkfifo(path)
        with self.assertRaisesRegex(ValueError, "regular"):
            self.resolve(digest)

    def test_concurrent_identical_publish_is_idempotent(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            digests = list(pool.map(lambda _: self.publish(), range(8)))
        self.assertEqual(len(set(digests)), 1)
        self.assertEqual(len(list(self.store.iterdir())), 1)
        self.assertEqual(self.resolve(digests[0]).payload, self.script.read_bytes())

    def test_cli_prints_public_data_and_exact_request(self):
        def call(*args):
            stdout, stderr = StringIO(), StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                approved.main(list(map(str, args)))
            self.assertFalse(stderr.getvalue())
            return json.loads(stdout.getvalue())

        key = self.base / "new-key"
        output = call("keygen", "--key", key)
        self.assertEqual(set(output), {"public_key_hex"})
        self.assertNotEqual(output["public_key_hex"], key.read_bytes().hex())
        common = ("--key", key, "--profile", self.scope["profile"], "--kind", "python",
                  "--site", self.scope["site"], "--store", self.store)
        with patch.dict(os.environ, {"RSI_LIVE_PUBKEY_HEX": output["public_key_hex"]}):
            req = call("publish", *common, "--file", self.script)
            self.assertEqual(set(req), {"kind", "site", "variant"})
            self.assertEqual(approved.resolve(**req).payload, self.script.read_bytes())
            call("revoke", *common, "--variant", req["variant"])
            with self.assertRaisesRegex(ValueError, "revoked"):
                approved.resolve(**req)
