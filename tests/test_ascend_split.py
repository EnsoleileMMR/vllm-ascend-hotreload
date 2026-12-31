"""Checks for a linked AIV program, its packaged ABI and CANN ownership.

No real device is required. A successful stand-in load does not establish that
the candidate ran on an NPU.
"""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from tests.test_device_programs import Driver, HOST
from vllm_ascend_hotreload.live import bundle, programs
from vllm_ascend_hotreload.managed import ascend_split, extensions
from vllm_ascend_hotreload.managed.planner import Rejected

SYM = "hr_mix_" + "f" * 20
KERNEL = f'extern "C" __global__ __aicore__ void {SYM}(GM_ADDR x, uint32_t key, float scale)'
STUB = f"""aclrtlaunch_{SYM}(
alignas(8) void* x;
alignas(4) uint32_t key;
alignas(4) float scale;
alignas(8) void* __ascendc_overflow;
constexpr uint32_t __ascendc_overflow_status_size = 8;
"""
ELF = b"\x7fELF\x02\x01\x01" + bytes(9) + b"\x02\x00\x29\x10" + bytes(44)
READELF = f"""There are no relocations in this file.
 1: 0 88 FUNC GLOBAL DEFAULT 1 {SYM}
  0x00000000 18000000
"""


def package():
    return bundle.pack(HOST, ELF, symbol=SYM, blocks=1, module="mix_ext", entry="mix",
                       kind="ascend_split", abi=1, binding="ascend-split")


class Compilation(unittest.TestCase):
    def test_cross_check_compiler_output_instead_of_launching_a_relocatable_object(self):
        ascend_split._attest(KERNEL, SYM, STUB, ELF, READELF)
        for change in (
                {"symbol": SYM + "x"}, {"data": ELF[:16] + b"\x01\x00" + ELF[18:]},
                {"report": READELF.replace("18000000", "20000000")},
                {"report": READELF.replace("no relocations", "relocations")},
                {"stub": STUB.replace("alignas(8) void* x;", "alignas(4) float x;")},
                {"stub": STUB.replace("scale", "other")},
                {"stub": STUB.replace("= 8;", "= 16;")},
                {"stub": STUB + "alignas(8) void* scratch;\n"}):
            kwargs = dict(kernel=KERNEL, symbol=SYM, stub=STUB, data=ELF, report=READELF)
            kwargs.update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                ascend_split._attest(**kwargs)

    def test_split_is_one_typed_entry_and_a_frozen_binary(self):
        row, payload = package()
        self.assertEqual(row, extensions.parse(json.dumps(row)))
        self.assertEqual((HOST, ELF), bundle.unpack(payload, row))
        self.assertEqual("program-v1", bundle.image_abi(row))
        stripped = {k: v for k, v in row.items() if k != "program"}
        for wrong in (stripped, {**row, "kind": "pybind11"}, {**row, "entry": "run"},
                      {**row, "tile": 4}, {**row, "entries": ["mix"]},
                      {**row, "program": {**row["program"], "blocks": 2}},
                      {**row, "program": {**row["program"], "symbol": "hr_mix_wrong"}}):
            with self.subTest(row=wrong), self.assertRaises(Rejected):
                extensions.parse(json.dumps(wrong))
        with self.assertRaises(ValueError):
            bundle.unpack(payload[:-1] + b"X", row)


class Runtime(unittest.TestCase):
    def setUp(self):
        self.driver = Driver()
        self.registry = programs.Registry(self.driver)
        self.driver.attest_split = programs.Cann.attest_split.__get__(self.driver)
        self.driver.api = Mock()
        self.driver._call = self._call
        self.returned = {"owner": 41, "name": SYM.encode(), "addr": self.driver.address + 64,
                         "cube": None, "size": 256}

    def _call(self, name, function, *args):
        self.assertEqual(function, 82)
        result = self.returned
        if name == "aclrtGetFunctionName":
            self.assertEqual(args[0], 256)
            args[1].value = result["name"]
            return
        values = {"aclrtGetFunctionAddr": (result["cube"], result["addr"]),
                  "aclrtGetFunctionSize": (0, result["size"]),
                  "aclrtFunctionGetBinary": (result["owner"],)}
        for out, value in zip(args, values[name], strict=True):
            out._obj.value = value

    def test_split_receipt_correlates_active_and_retired_graph_without_exposing_handles(self):
        worker = SimpleNamespace(pending=None, tx=None)
        row, _ = package()
        with self.registry.prepare(worker):
            revision = programs.preparing()
            entry = revision.bind(lambda *a: a, row, ELF)
            self.assertEqual((82, 1, 17), entry(17))
            worker.tx = "trial"
            worker.pending = SimpleNamespace(installed=False)
        with self.registry.capture([worker.pending]):
            pass
        live, = self.registry.report(worker.pending, [], None)["bindings"]
        self.assertEqual((live["symbol"], live["function_bytes"]), (SYM, 256))
        self.assertEqual(live["host_sha256"], row["program"]["host_sha256"])
        self.assertFalse({"handle", "address", "context"} & live.keys())
        with self.assertRaises(RuntimeError):
            self.registry.retire(worker.pending, [])
        with self.registry.capture([]):
            pass
        self.registry.retire(worker.pending, [])
        with self.assertRaises(RuntimeError):
            entry(17)
        self.assertEqual(self.driver.events, [("load", 41), "drain", ("close", 41)])

    def test_wrong_returned_owner_name_or_function_range_never_becomes_callable(self):
        for failure in ({"owner": 55}, {"name": b"stale"}, {"cube": 2}, {"size": 0},
                        {"addr": 0x1000}, {"addr": 0x3000}, {"addr": None}):
            with self.subTest(failure=failure):
                self.driver.next = 40
                self.driver.events.clear()
                self.returned.update(failure)
                with self.assertRaisesRegex(RuntimeError, "owned AIV program"):
                    with self.registry.prepare(SimpleNamespace(pending=None, tx=None)):
                        programs.preparing().bind(None, package()[0], ELF)
                self.assertEqual(self.driver.events, [("load", 41), "drain", ("close", 41)])
                self.assertFalse(self.registry.pending)
                self.returned.update(owner=41, name=SYM.encode(), addr=self.driver.address + 64,
                                     cube=None, size=256)
