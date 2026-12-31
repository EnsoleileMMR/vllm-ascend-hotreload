"""Offline Ed25519 approvals for a private, read-only Worker mount.

Use a trusted publisher with exclusive write access. The service only needs
RSI_LIVE_STORE, RSI_LIVE_PROFILE and RSI_LIVE_PUBKEY_HEX. Resolution verifies
the bytes on every load, without importing, compiling or executing a candidate.
Revocation blocks future loads. Previously resolved immutable snapshots remain
usable for rollback. Protect the store against deletion or filesystem rollback.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import stat
import tempfile
from tokenize import detect_encoding

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey


_DOMAIN = b"vllm-ascend-hotreload/live/approval/v1\0"
_ABIS = {"python": ("python-v1",), "triton": ("triton-v1",),
         "native": ("copy", "copy_small", "add", "hc256", "hc512", "extension-v1", "program-v1", "pybind11-v1")}
_LIMIT = {"python": 256 * 1024, "triton": 256 * 1024, "native": 64 * 1024**2}
_HEX = re.compile("[0-9a-f]{64}")
_SITE = re.compile(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*")
_PROFILE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,127}")


@dataclass(frozen=True, slots=True)
class Approved:
    digest: str
    payload: bytes = field(repr=False)
    abi: str
    kind: str
    site: str
    profile: str


def _canonical(fields):
    return json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _scope(profile, kind, site):
    if not isinstance(profile, str) or not _PROFILE.fullmatch(profile):
        raise ValueError("invalid deployment profile")
    if not isinstance(kind, str) or kind not in _ABIS:
        raise ValueError("unsupported candidate kind")
    if not isinstance(site, str) or len(site) > 512 or not _SITE.fullmatch(site):
        raise ValueError("invalid call site")
    return dict(profile=profile, kind=kind, site=site)


def _path(root, scope, digest, action):
    if not isinstance(digest, str) or not _HEX.fullmatch(digest):
        raise ValueError("expected lowercase SHA256 variant")
    return root / f"{digest}.{sha256(_canonical(scope)).hexdigest()}.{action}"


def _private(root, *, create=False):
    root = Path(root)
    if create:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not root.is_absolute() or root.resolve(strict=True) != root or not root.is_dir():
        raise ValueError("expected an absolute, real store directory")
    info = root.stat()
    if os.name == "posix" and (info.st_uid != os.geteuid() or info.st_mode & 0o077):
        raise ValueError("the store must be private and owned by its user")
    return root


def _read(path, limit, *, secret=False):
    if path.is_symlink():
        raise ValueError("links are not approved files")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
            raise ValueError("expected a bounded regular file")
        if secret and os.name == "posix" and (
            info.st_uid != os.geteuid() or info.st_mode & 0o077 or info.st_nlink != 1
        ):
            raise ValueError("private key must be owner-only with no links")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            data = stream.read(info.st_size + 1)
        if len(data) != info.st_size:
            raise ValueError("file changed while reading")
        return data
    finally:
        os.close(fd)


def _create(path, data):
    """Install a complete immutable file. A simultaneous publisher cannot overwrite it."""
    fd, temp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if os.name == "nt":
            # On Windows rename is a no-replace operation, unlike POSIX.
            os.rename(temp, path)
            temp = None
        else:
            os.link(temp, path)
    finally:
        if temp is not None:
            os.unlink(temp)
    if os.name == "posix":
        directory = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def _metadata(scope, digest, abi, action):
    if abi not in _ABIS[scope["kind"]]:
        raise ValueError("unsupported candidate ABI")
    return _canonical(dict(**scope, sha256=digest, abi=abi, action=action))


def _sign(signer, metadata, payload):
    body = metadata + b"\n" + payload
    return signer.sign(_DOMAIN + body) + body


def _verify(public, raw, scope, digest, action):
    # The first 64 bytes are the fixed length Ed25519 signature. No untrusted
    # filenames, import paths or type names are accepted from the envelope.
    signature, body = raw[:64], raw[64:]
    try:
        public.verify(signature, _DOMAIN + body)
    except InvalidSignature as exc:
        raise ValueError("approval signature mismatch") from exc
    header, separator, payload = body.partition(b"\n")
    if not separator or len(header) > 2048:
        raise ValueError("invalid approval envelope")
    fields = json.loads(header)
    abi = fields.get("abi") if isinstance(fields, dict) else None
    if header != _metadata(scope, digest, abi, action):
        raise ValueError("approval scope mismatch")
    if action == "grant":
        if not 0 < len(payload) <= _LIMIT[scope["kind"]] or sha256(payload).hexdigest() != digest:
            raise ValueError("candidate digest mismatch")
    elif payload:
        raise ValueError("unexpected revocation payload")
    return Approved(digest, payload, abi, **scope)


def _grant(root, public, scope, digest):
    path = _path(root, scope, digest, "grant")
    try:
        raw = _read(path, _LIMIT[scope["kind"]] + 2113)
    except FileNotFoundError as exc:
        raise ValueError("candidate has no matching local approval") from exc
    return _verify(public, raw, scope, digest, "grant")


def _require_active(root, public, scope, digest):
    try:
        raw = _read(_path(root, scope, digest, "revoked"), 2113)
    except FileNotFoundError:
        return
    _verify(public, raw, scope, digest, "revoked")
    raise ValueError("approval revoked")


def resolve(kind: str, site: str, variant: str) -> Approved:
    """Return authenticated bytes. Never cache a positive authorization decision."""
    store = os.environ.get("RSI_LIVE_STORE")
    key = os.environ.get("RSI_LIVE_PUBKEY_HEX", "")
    profile = os.environ.get("RSI_LIVE_PROFILE")
    if not store or not profile or not _HEX.fullmatch(key):
        raise ValueError("signed candidates are disabled or incompletely configured")
    scope = _scope(profile, kind, site)
    public = Ed25519PublicKey.from_public_bytes(bytes.fromhex(key))
    try:
        root = _private(store)
        approved = _grant(root, public, scope, variant)
        _require_active(root, public, scope, variant)
    except OSError as exc:
        raise ValueError("cannot read the private approval store") from exc
    return approved


def _check_entry(kind, data, abi=None):
    """Publisher-side format check only. Signing still requires code review."""
    if kind == "native":
        if abi == "program-v1":
            from .bundle import unpack
            unpack(data)
            return
        from .bundle import check_host
        check_host(data)
        return
    if detect_encoding(BytesIO(data).readline)[0] != "utf-8":
        raise ValueError("candidate source must use UTF-8 without a BOM")
    text = data.decode("utf-8")
    module = ast.parse(text)
    compile(module, "<approved>", "exec", dont_inherit=True)
    name = "replace" if kind == "python" else "build"
    matches = [node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(matches) != 1 or matches[0].decorator_list:
        raise ValueError(f"expected one undecorated {name} entry")
    sig = matches[0].args
    positional = sig.posonlyargs + sig.args
    if sig.kwonlyargs or sig.defaults:
        raise ValueError("invalid candidate entry arguments")
    if kind == "python" and (len(positional) != 1 or not sig.vararg or not sig.kwarg):
        raise ValueError("expected replace(original, *args, **kwargs)")
    if kind == "triton" and (positional or sig.vararg or sig.kwarg):
        raise ValueError("expected build()")


def keygen(key):
    """Generate a new offline raw private key and return only its public key."""
    path = Path(key)
    deployment = os.environ.get("RSI_LIVE_STORE")
    if deployment and path.resolve().is_relative_to(Path(deployment).resolve()):
        raise ValueError("signing key must be outside the store")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    signer = Ed25519PrivateKey.generate()
    _create(path, signer.private_bytes_raw())
    return signer.public_key().public_bytes_raw().hex()


def _publisher(store, key):
    root = _private(Path(store).absolute(), create=True)
    key = Path(key)
    if key.resolve().is_relative_to(root):
        raise ValueError("signing key must be outside the store")
    signer = Ed25519PrivateKey.from_private_bytes(_read(key, 32, secret=True))
    return root, signer


def publish(*, store, key, profile, kind, site, file, abi=None):
    """Sign exactly one reviewed file for one deployment and one call site."""
    _scope(profile, kind, site)
    root, signer = _publisher(store, key)
    if abi is None and kind != "native":
        abi = _ABIS[kind][0]
    if Path(file).samefile(key):
        raise ValueError("the signing key is not a candidate")
    data = _read(Path(file), _LIMIT[kind])
    return _publish_payload(root, signer, profile, kind, site, data, abi)


def _publish_payload(root, signer, profile, kind, site, data, abi, *, on_create=None):
    scope = _scope(profile, kind, site)
    if not data or len(data) > _LIMIT[kind]:
        raise ValueError("candidate payload outside allowed size")
    _check_entry(kind, data, abi)
    digest = sha256(data).hexdigest()
    meta = _metadata(scope, digest, abi, "grant")
    path = _path(root, scope, digest, "grant")
    raw = _sign(signer, meta, data)
    try:
        _create(path, raw)
    except FileExistsError:
        if _read(path, len(raw)) != raw:
            raise ValueError("conflicting approval")
    else:
        if on_create is not None:
            on_create(path, raw)
    _require_active(root, signer.public_key(), scope, digest)
    return digest


def import_grant(env, kind, site, digest, raw):
    """Import only a grant signed for this exact profile, site and kind."""
    scope = _scope(env.get("RSI_LIVE_PROFILE"), kind, site)
    key, store = env.get("RSI_LIVE_PUBKEY_HEX", ""), env.get("RSI_LIVE_STORE")
    if not store or not _HEX.fullmatch(key) or not _HEX.fullmatch(digest):
        raise ValueError("signed approval configuration required")
    public = Ed25519PublicKey.from_public_bytes(bytes.fromhex(key))
    root = _private(store)
    grant = _verify(public, raw, scope, digest, "grant")
    _check_entry(kind, grant.payload, grant.abi)
    _require_active(root, public, scope, digest)
    path = _path(root, scope, digest, "grant")
    try:
        _create(path, raw)
    except FileExistsError:
        if _read(path, len(raw)) != raw:
            raise ValueError("conflicting approval")
    _require_active(root, public, scope, digest)


def revoke(*, store, key, profile, kind, site, variant):
    """Permanently revoke this digest in its current scope without erasing its grant."""
    scope = _scope(profile, kind, site)
    root, signer = _publisher(store, key)
    grant = _grant(root, signer.public_key(), scope, variant)
    raw = _sign(signer, _metadata(scope, variant, grant.abi, "revoked"), b"")
    path = _path(root, scope, variant, "revoked")
    try:
        _create(path, raw)
    except FileExistsError:
        if _read(path, len(raw)) != raw:
            raise ValueError("conflicting revocation")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for command, desc in (
        ("keygen", "create an owner-only signing key and print its public key"),
        ("publish", "sign one reviewed file without importing it"),
        ("revoke", "block future loads in a deployment without unloading running code"),
    ):
        sub = subs.add_parser(command, help=desc)
        sub.add_argument("--key", type=Path, required=True, help="offline private key file, outside --store")
        if command == "keygen":
            continue
        sub.add_argument("--store", type=Path, required=True, help="private publication directory (0700)")
        sub.add_argument("--profile", required=True, help="exact RSI_LIVE_PROFILE deployment ID")
        sub.add_argument("--kind", choices=tuple(_ABIS), required=True)
        sub.add_argument("--site", required=True, help="one exact registered site")
        if command == "publish":
            sub.add_argument("--file", type=Path, required=True)
            sub.add_argument("--abi", choices=sum(_ABIS.values(), ()), help="required for native code")
        else:
            sub.add_argument("--variant", required=True, help="lowercase SHA256 of the published file")
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    try:
        if command == "keygen":
            result = {"public_key_hex": keygen(**args)}
        elif command == "publish":
            result = dict(kind=args["kind"], site=args["site"], variant=publish(**args))
        else:
            revoke(**args)
            result = {"revoked": args["variant"]}
    except (UnicodeError, SyntaxError):
        parser.error("expected valid UTF-8 Python source")
    except OSError as exc:
        parser.error(exc.strerror or "cannot access the offline key or store")
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
