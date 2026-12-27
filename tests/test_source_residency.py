"""Keep lazy source inspection working across long-running experiment loops."""

import gc
from hashlib import sha256
import inspect
import linecache
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

from vllm_ascend_hotreload.live import packages


def candidate(value):
    text = f"events = []\ndef replace(old):\n    events.append({value})\n    return old() + {value}\n"
    return SimpleNamespace(digest=sha256(text.encode()).hexdigest(), payload=text.encode())


class Residency(unittest.TestCase):
    def setUp(self):
        gc.collect()
        scope = patch.object(packages, "_sources", weakref.WeakValueDictionary())
        scope.start()
        self.addCleanup(scope.stop)
        self.addCleanup(gc.collect)

    def test_rejected_or_completed_trials_do_not_consume_a_permanent_slot(self):
        live = packages._module(candidate(0)).replace
        filename = live.__code__.co_filename
        with patch.object(packages.gc, "collect", wraps=gc.collect) as collect:
            with patch.object(packages, "_MAX_SOURCES", 8):
                for i in range(1, 100):
                    fn = packages._module(candidate(i)).replace
                    self.assertEqual(fn(lambda: 10), 10 + i)
                    self.assertLessEqual(len(packages._sources), 8)
            self.assertLess(collect.call_count, 25)
        gc.collect()
        self.assertEqual(len(packages._sources), 2)
        self.assertIn("events.append(0)", inspect.getsource(live))
        self.assertEqual(live(lambda: 1), 1)
        del live
        gc.collect()
        self.assertNotIn(filename, linecache.cache)

    def test_same_digest_keeps_text_but_never_shares_module_state(self):
        grant = candidate(22)
        a, b = (packages._module(grant).replace for _ in range(2))
        a(lambda: 3)
        self.assertEqual(b.__globals__["events"], [])
        self.assertEqual(len(packages._sources), 1)
        del a
        gc.collect()
        self.assertIn("events.append(22)", inspect.getsource(b))
        filename = b.__code__.co_filename
        linecache.cache.pop(filename)
        c = packages._module(grant)
        self.assertIn("events.append(22)", inspect.getsource(c.replace))
        self.assertIn("events.append(22)", inspect.getsource(b))

    def test_active_entries_cannot_be_evicted_or_overwritten(self):
        with patch.object(packages, "_MAX_SOURCES", 3):
            live = [packages._module(candidate(i)).replace for i in range(3)]
            with self.assertRaisesRegex(ValueError, "residency"):
                packages._module(candidate(3))
            other = candidate(4)
            other.digest = candidate(0).digest
            with self.assertRaisesRegex(ValueError, "differs"):
                packages._module(other)
            self.assertIn("events.append(0)", inspect.getsource(live[0]))
            live.pop()
            gc.collect()
            self.assertEqual(packages._module(candidate(3)).replace(lambda: 1), 4)

    def test_finalization_does_not_discard_another_writers_linecache_entry(self):
        f = packages._module(candidate(91)).replace
        filename = f.__code__.co_filename
        other = (1, None, ["x"], filename)
        linecache.cache[filename] = other
        self.addCleanup(linecache.cache.pop, filename, None)
        del f
        gc.collect()
        self.assertIs(linecache.cache[filename], other)
