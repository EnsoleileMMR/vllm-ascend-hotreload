"""Authenticated split extension. Only the host segment is loaded by Python."""
import json
import re
import struct
from hashlib import sha256

ABI = "program-v1"
PYBIND_ABI = "pybind11-v1"
_MAGIC = b"HRNP\x01\0\0\0"
_HEADER = struct.Struct(">8sI32s")


def image_abi(row):
    if row.get("binding") == "pybind11":
        return PYBIND_ABI
    return ABI if "program" in row else "extension-v1"


def check_host(data):
    """Keep the packer usable in a clean compiler process without Worker imports."""
    if len(data) < 64 or data[:7] != b"\x7fELF\x02\x01\x01" or data[16:18] != b"\x03\x00":
        raise ValueError("expected an ELF64 little-endian shared object")


def validate(row):
    """A host implements program_abi=1: entry(function, blocks, *tensor_args)."""
    p = row.get("program")
    if (type(p) is not dict or p.keys() != {"symbol", "blocks", "host_sha256", "binary_sha256"}
            or "entries" in row or "entry" not in row
            or type(p["symbol"]) is not str or not re.fullmatch("[A-Za-z_][a-zA-Z0-9_]{0,127}", p["symbol"])
            or type(p["blocks"]) is not int or not 1 <= p["blocks"] <= 65535
            or not all(type(p[k]) is str and re.fullmatch("[0-9a-f]{64}", p[k])
                       for k in ("host_sha256", "binary_sha256"))):
        raise ValueError("invalid device program descriptor")
    if row.get("binding") == "ascend-split" and (
            row.get("kind") != "ascend_split" or "tile" in row
            or type(row.get("abi")) is not int or row["abi"] != 1 or p["blocks"] != 1
            or type(row["entry"]) is not str
            or not re.fullmatch("hr_" + re.escape(row["entry"]) + "_[a-f0-9]{20}", p["symbol"])):
        raise ValueError("invalid generated split ABI")


def _binding(row):
    # The builder adds the source receipts after packaging. The inner header
    # binds even the grid and symbol to the bytes approved for this import.
    spec = {k: v for k, v in row.items() if k not in ("inputs", "sha256")}
    return sha256(json.dumps(spec, separators=(",", ":"), sort_keys=True).encode()).digest()


def pack(host, binary, *, symbol, blocks, **fields):
    row = {**fields, "program": {"symbol": symbol, "blocks": blocks, "host_sha256": sha256(host).hexdigest(),
                                 "binary_sha256": sha256(binary).hexdigest()}}
    validate(row)
    payload = _HEADER.pack(_MAGIC, len(host), _binding(row)) + host + binary
    row["sha256"] = sha256(payload).hexdigest()
    unpack(payload, row)
    return row, payload


def unpack(payload, row=None):
    if len(payload) < _HEADER.size:
        raise ValueError("truncated device program header")
    magic, size, binding = _HEADER.unpack_from(payload)
    if magic != _MAGIC or _HEADER.size + size >= len(payload):
        raise ValueError("invalid host / device program boundary")
    host = payload[_HEADER.size:_HEADER.size + size]
    binary = payload[_HEADER.size + size:]
    check_host(host)
    if row is not None:
        validate(row)
        p = row["program"]
        if (binding != _binding(row) or sha256(host).hexdigest() != p["host_sha256"]
                or sha256(binary).hexdigest() != p["binary_sha256"]
                or sha256(payload).hexdigest() != row["sha256"]):
            raise ValueError("device program does not match its approved binding")
    return host, binary
