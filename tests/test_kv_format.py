"""Cross-machine P/D preflight, with independently sampled, heterogeneous topologies."""
import contextlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

from tests.test_collectives import Transport
from vllm_ascend_hotreload.live.worker import LiveExtension
from vllm_ascend_hotreload.managed.cli import main
from vllm_ascend_hotreload.managed.kv_format import compare, format_of, record, snapshot
from vllm_ascend_hotreload.managed.planner import digest
from vllm_ascend_hotreload.managed.profile import EXTENSION, profile


def side(prefill, **options):
    parallel = NS(tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1 if prefill else 4,
                  prefill_context_parallel_size=4 if prefill else 1, worker_extension_cls=EXTENSION)
    transfer = NS(kv_connector="MooncakeConnectorV1", kv_role="kv_producer" if prefill else "kv_consumer",
                  kv_connector_extra_config={"secret": "never-publish-this"}, engine_id="internal-id")
    model = NS(dtype="torch.bfloat16", hf_text_config=NS(hidden_size=4096, num_hidden_layers=40,
               num_attention_heads=32, num_key_value_heads=4, model_type="qwen"))
    config = NS(parallel_config=parallel, speculative_config=None, lora_config=None, kv_transfer_config=transfer,
                model_config=model, cache_config=NS(enable_prefix_caching=True, cache_dtype="auto", block_size=128))
    cache = NS(kv_cache_layout="HND", kv_cache_groups=[
        NS(kv_cache_spec=NS(dtype="torch.bfloat16", head_size=128, block_size=128), layer_names=["layer.0"])])
    runner = NS(vllm_config=config, kv_cache_config=cache, kernel_block_sizes=[128], kv_cache_dtype="torch.bfloat16",
                attn_groups=[[NS(backend="ASCEND")]], kv_caches=[123456789])
    client = NS(vllm_config=config)
    info = profile(client, NS(api_server_count=1, port=8000))
    meta = format_of(config, runner)
    meta.update(options)
    return client, runner, info, record(info, "p" if prefill else "d", meta, workers=4)


class Compare(unittest.TestCase):
    def test_pcp4_and_dp4_can_have_the_same_format(self):
        p, d = side(True)[3], side(False)[3]
        self.assertEqual(p["topology"]["pcp"], 4)
        self.assertEqual(d["topology"]["dp"], 4)
        result = compare(p, d)
        self.assertEqual(result["code"], "KV_MATCH", result)
        self.assertFalse(result["authorizes_update"])
        self.assertTrue(result["requires_pair_canary"])
        self.assertEqual(p["format"]["kv_dtype"], "bfloat16")
        for value in ("secret", "internal-id", "never-publish-this", "123456789", "layer.0"):
            self.assertNotIn(value, json.dumps([p, d]))

    def test_conflicts_and_unknown_connector_conversions_are_distinct(self):
        p, d = side(True)[3], side(False)[3]
        self.assertEqual(compare(d, p)["code"], "KV_MISMATCH")
        wrong = compare(p, side(False, kv_dtype="int8")[3])
        self.assertEqual((wrong["code"], wrong["conflicts"]), ("KV_MISMATCH", ["kv_dtype"]))
        change = compare(p, side(False, block_size=256, kernel_block_sizes=[64])[3])
        self.assertEqual(change["code"], "KV_UNVERIFIED")
        self.assertIn("kernel_block_sizes", change["unverified"])
        self.assertEqual(compare(p, side(False, layout=None)[3])["code"], "KV_UNVERIFIED")

    def test_malformed_or_partial_evidence(self):
        p, d = side(True)[3], side(False)[3]
        with self.assertRaises(ValueError):
            compare(p, p)
        d["format"]["kv_dtype"] = "int8"
        with self.assertRaises(ValueError):
            compare(p, d)
        d["workers_observed"] = 1
        d["fingerprint"] = digest({k: v for k, v in d.items() if k not in ("fingerprint", "code")})
        with self.assertRaises(ValueError):
            compare(p, d)

    def test_file_cli_does_not_need_a_running_controller(self):
        with TemporaryDirectory() as root:
            p, d = [Path(root) / name for name in ("p.json", "d.json")]
            p.write_text(json.dumps(side(True)[3]), encoding="utf8")
            d.write_text(json.dumps(side(False)[3]), encoding="utf8")
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = main(["pair", "--prefill", str(p), "--decode", str(d), "--json"])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(stdout.getvalue())["code"], "KV_MATCH")


class Discovery(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        for key, value in (("ASCEND_HOTRELOAD_SESSION", "/isolated"), ("RSI_LIVE_SCHEDULER", "1")):
            if key in os.environ:
                self.addCleanup(os.environ.__setitem__, key, os.environ[key])
            else:
                self.addCleanup(os.environ.pop, key, None)
            os.environ[key] = value

    async def test_real_metadata_handler_never_builds_a_worker_participant(self):
        client, runner, info, expected = side(True)
        transport = Transport()
        transport.members = [0]
        transport.cores = transport.cores[:1]
        core = transport.cores[0]
        core.vllm_config = client.vllm_config
        workers = [NS(rank=i, model_runner=runner) for i in range(4)]

        def format_rpc(action, data, ack):
            return [LiveExtension.live_reload_action(w, action, data, ack) for w in workers]

        core.adapter = format_rpc
        client.engine_core = transport
        value = await snapshot(client, info, "p")
        self.assertEqual(value, expected)
        self.assertTrue(all(not hasattr(w, "_live_participant") for w in workers))
        self.assertFalse(core.reject_new_requests)
        self.assertEqual([p["action"] for p in transport.calls], ["kv_format"])
        transport.inject = lambda payload, rows: rows[0]["result"].pop()
        fallback = await snapshot(client, info, "p")
        self.assertEqual(fallback["source"], "configuration")
        self.assertEqual(compare(fallback, side(False)[3])["code"], "KV_UNVERIFIED")
