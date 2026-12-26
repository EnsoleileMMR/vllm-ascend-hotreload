"""A reversible allocation ceiling on the EngineCore's existing KV block pool.

The owner serializes changes on the EngineCore utility loop. The quota excludes
the null block. It never changes a worker tensor, block ID or physical capacity.
"""

from itertools import islice
import os


def _require(condition, code):
    if not condition:
        raise ValueError(code)


def _metrics(free):
    return dict(allocations=0, issued_blocks=0, peak_in_use=0, min_free=free,
                max_block_id=0, violations=0, observation_errors=0)


class Quota:
    """One owner per EngineCore. Construction and planning are read-only."""

    def __init__(self, core):
        self.core = core
        self.reason = None
        self.quarantined = False
        self._observer = None
        self._held = []
        self._ids = set()
        self.physical = self.minimum = self.limit = 0
        self.groups = []
        self.metrics = _metrics(0)
        try:
            self.scheduler = s = core.scheduler
            self.manager = m = s.kv_cache_manager
            self.pool = p = m.block_pool
            self.config = s.kv_cache_config
            self.coordinator = m.coordinator
            self.parts = tuple(self.coordinator.single_type_managers)
            self._groups = tuple(self.config.kv_cache_groups)
            self.blocks, self.null, self.queue = p.blocks, p.null_block, p.free_block_queue
            self._take, self._give = p.get_new_blocks, p.free_blocks
            _require("get_new_blocks" not in vars(p) and "free_blocks" not in vars(p), "KV_OTHER_OWNER")
            _require(callable(self.queue.iter_blocks_after), "KV_UNSUPPORTED_QUEUE")
            _require(type(p.num_gpu_blocks) is int and p.num_gpu_blocks > 1, "KV_BAD_CAPACITY")
            self.physical = p.num_gpu_blocks
            self.limit = self.physical - 1
            self.groups, self.minimum = self._layout()
            _require(self.minimum < self.limit, "KV_NO_HEADROOM")
            self._pending()  # Require the drain metadata before advertising support.
            self.metrics = _metrics(self.limit)
        except ValueError as exc:
            self.reason = str(exc)
        except AttributeError as exc:
            self.reason = "KV_MISSING_" + (exc.name or "FIELD").upper()
        except Exception:
            self.reason = "KV_UNSUPPORTED_ENGINE"

    def _layout(self):
        s, m, p, config = self.scheduler, self.manager, self.pool, self.config
        cfg = self.core.vllm_config
        parallel = cfg.parallel_config
        _require(parallel.data_parallel_size == parallel.pipeline_parallel_size == 1
                 and getattr(parallel, "nnodes", 1) == 1
                 and parallel.decode_context_parallel_size == 1
                 and getattr(parallel, "prefill_context_parallel_size", 1) == 1
                 and getattr(parallel, "_api_process_count", 1) == 1, "KV_TOPOLOGY")
        # reset_prefix_cache expects ONLY the null block to be in use, even
        # with caching disabled. Exclude the public maintenance routes.
        _require(not cfg.model_config.enable_sleep_mode
                 and os.getenv("VLLM_SERVER_DEV_MODE", "0") == "0"
                 and not cfg.cache_config.enable_extensible_kv_cache, "KV_MAINTENANCE")
        _require(not cfg.cache_config.enable_prefix_caching and not m.enable_caching
                 and not p.enable_caching and not p.enable_kv_cache_events
                 and p.metrics_collector is None and not p._reuse_watchers, "KV_SHARED_POOL")
        scheduler_cls = getattr(cfg.scheduler_config, "scheduler_cls", None)
        if isinstance(scheduler_cls, type):
            scheduler_cls = f"{scheduler_cls.__module__}.{scheduler_cls.__qualname__}"
        _require(cfg.kv_transfer_config is None and cfg.speculative_config is None
                 and s.connector is s.ec_connector is s.aux_output_connector is None
                 and m.reclaim_blocks is None and not s.defer_block_free and not s.defer_async_loads
                 and not getattr(cfg.cache_config, "kv_offloading_size", None)
                 and scheduler_cls in (None, "vllm.v1.core.sched.scheduler.Scheduler")
                 and not cfg.scheduler_config.async_scheduling
                 and not getattr(s, "_balance_enabled", False), "KV_EXTERNAL_OWNER")
        _require(self.core.scheduler is s and s.kv_cache_manager is m and m.coordinator is self.coordinator
                 and s.kv_cache_config is m.kv_cache_config is config
                 and p is m.block_pool is m.coordinator.block_pool
                 and self.blocks is p.blocks and self.null is p.null_block is p.blocks[0]
                 and self.null.is_null and self.null.block_id == 0 and p.free_block_queue is self.queue
                 and config.num_blocks == p.num_gpu_blocks == len(p.blocks) == self.physical
                 and cfg.cache_config.num_gpu_blocks == self.physical, "KV_POOL_DRIFT")
        _require(config.hisparse_host_num_blocks is None and self.parts
                 and len(self.parts) == len(config.kv_cache_groups)
                 and len(self.parts) == len(m.coordinator.single_type_managers), "KV_MULTIPLE_POOLS")
        groups = []
        for i, (group, part) in enumerate(zip(config.kv_cache_groups, self.parts)):
            _require(group is self._groups[i] and part is m.coordinator.single_type_managers[i] and part.block_pool is p
                     and part._null_block is self.null and not group.host_resident
                     and not part.enable_caching and part.kv_cache_group_id == i, "KV_MULTIPLE_POOLS")
            # A QSA ring holds one block for the whole request. Neither the
            # scheduler LCM nor ceil(max_model_len / block_size) describes it.
            n = group.max_allocated_blocks_per_request(cfg)
            _require(type(n) is int and n > 0 and type(part.block_size) is int
                     and part.block_size > 0, "KV_UNSUPPORTED_GROUP")
            groups.append(dict(index=i, manager=type(part).__name__, block_size=part.block_size,
                               max_blocks_per_request=n))
        startup = cfg.scheduler_config
        active = startup.max_num_active_seqs if startup.max_num_active_seqs is not None else startup.max_num_seqs
        _require(type(active) is int and 1 <= s.max_num_active_reqs <= active
                 and cfg.model_config.max_model_len == s.max_model_len
                 and type(m.watermark_blocks) is int and m.watermark_blocks >= 0, "KV_BAD_CAPACITY")
        minimum = active * sum(g["max_blocks_per_request"] for g in groups) + m.watermark_blocks
        return groups, minimum

    def _fatal(self, code):
        self.reason = self.reason or code
        self.quarantined = True
        raise RuntimeError(self.reason)

    def _block_ids(self, blocks, refcount):
        ids = set()
        for block in blocks:
            i = block.block_id
            owner = getattr(block, "pool", None)
            _require(type(i) is int and 0 < i < self.physical and self.blocks[i] is block
                     and (owner is None or owner() is self.pool) and not block.is_null and i not in ids
                     and type(block.ref_cnt) is int and block.ref_cnt == refcount
                     and block.block_hash is None, "KV_INVALID_BLOCK")
            if refcount:
                _require(block.prev_free_block is None and block.next_free_block is None, "KV_LINKED_BLOCK")
            ids.add(i)
        return ids

    def _check(self):
        if self.quarantined:
            raise RuntimeError(self.reason)
        if self.reason:
            raise ValueError(self.reason)
        try:
            p = self.pool
            _require(self._layout() == (self.groups, self.minimum), "KV_LAYOUT_DRIFT")
            _require(p.free_blocks == self._give
                     and p.get_new_blocks == (self._observer or self._take), "KV_OTHER_OWNER")
            free = p.get_num_free_blocks()
            _require(type(free) is int and 0 <= free <= self.limit
                     and self.limit + len(self._held) == self.physical - 1
                     and self._block_ids(self._held, 1) == self._ids, "KV_ACCOUNTING_DRIFT")
            return free
        except Exception:
            self._fatal("KV_STATE_DRIFT")

    def _pending(self):
        s = self.scheduler
        waiting = any((self.core._kv_cache_reclaimable, s.sched_step_seq != s.processed_step_seq,
                       s.deferred_frees, s.deferred_loads, s._inflight_prefills, s._parked_reservations,
                       s._parked_reserved_blocks, s._kv_transfer_req_ids))
        owned = any(any((p.req_to_blocks, p.num_cached_block, p._partial_hit_reqs, p._pending_cow_copies,
                         p._pending_boundary_state_offloads)) for p in self.parts)
        return waiting, owned

    def _idle(self):
        from ..live_scheduler import _drained
        free = self._check()
        try:
            waiting, owned = self._pending()
            drained = _drained(self.core)
        except Exception:
            self._fatal("KV_DRAIN_UNCERTAIN")
        _require(drained and not waiting, "KV_NOT_DRAINED")
        try:
            _require(free == self.limit and not owned, "KV_OWNED_BLOCKS")
            # Bound the traversal so a corrupt cyclic free list cannot hang a utility call.
            queue = list(islice(self.queue.iter_blocks_after(None), self.physical))
            ids = self._block_ids(queue, 0)
            _require(len(ids) == free and not ids.intersection(self._ids), "KV_BAD_FREE_LIST")
            return [block.block_id for block in queue]
        except Exception:
            self._fatal("KV_DRAIN_ACCOUNTING")

    def status(self):
        from ..live_scheduler import _drained
        free = used = None
        if self.reason is None:
            try:
                free = self._check()
                used = self.limit - free
                if self._observer is not None and used and _drained(self.core):
                    self._fatal("KV_DRAIN_ACCOUNTING")
            except Exception:
                self.reason = self.reason or "KV_STATUS_UNCERTAIN"
                self.quarantined = True
        return dict(supported=self.reason is None, reason=self.reason, quarantined=self.quarantined,
                    physical_blocks=self.physical, null_blocks=int(self.physical > 0),
                    held_blocks=len(self._held), kv_allocatable_blocks=self.limit, minimum=self.minimum,
                    free_blocks=free, request_used_blocks=used, observing=self._observer is not None,
                    groups=[dict(g) for g in self.groups], metrics=dict(self.metrics))

    def plan(self, limit):
        self._check()
        _require(type(limit) is int and self.minimum <= limit < self.physical, "KV_RANGE")
        return limit

    def _start(self):
        if self._observer is not None:
            return

        def observe(num_blocks):
            if self.quarantined or self._observer is not observe:
                raise RuntimeError("KV_OBSERVER_INACTIVE")
            m = self.metrics
            try:
                free = self.pool.get_num_free_blocks()
                _require(type(num_blocks) is int and 0 <= num_blocks <= free <= self.limit, "KV_OVERFLOW")
                # Validate the free-list prefix *before* the pool changes its
                # refcounts. A block already returned to a different request
                # could otherwise look like another valid ref_cnt=1 block.
                available = self._block_ids(islice(self.queue.iter_blocks_after(None), num_blocks), 0)
                _require(len(available) == num_blocks and not self._ids.intersection(available), "KV_RESERVED_ID")
                blocks = self._take(num_blocks)
                remaining = self.pool.get_num_free_blocks()
                ids = self._block_ids(blocks, 1)
                _require(ids == available and remaining == free - num_blocks, "KV_ISSUE_VIOLATION")
                m["allocations"] += 1
                m["issued_blocks"] += num_blocks
                m["peak_in_use"] = max(m["peak_in_use"], self.limit - remaining)
                m["min_free"] = min(m["min_free"], remaining)
                m["max_block_id"] = max(m["max_block_id"], max(ids, default=0))
                return blocks
            except ValueError:
                m["violations"] += 1
                self._fatal("KV_INVALID_ALLOCATION")
            except Exception:
                m["observation_errors"] += 1
                self._fatal("KV_ALLOCATION_UNCERTAIN")

        self.pool.get_new_blocks = self._observer = observe

    def _stop_if_default(self):
        if not self._held and self._observer is not None:
            if self.pool.get_new_blocks is not self._observer:
                self._fatal("KV_OTHER_OWNER")
            del self.pool.get_new_blocks
            self._observer = None

    def reset_metrics(self):
        self._idle()
        self.metrics = _metrics(self.limit)
        self._start()
        return self.status()

    def finish_metrics(self):
        self._idle()
        self._stop_if_default()
        return self.status()

    def set_limit(self, limit):
        self.plan(limit)
        self._idle()
        try:
            delta = self.limit - limit
            if not delta:
                self._stop_if_default()
                return self.status()
            if delta > 0:
                self._start()
                self._held.extend(self._take(delta))
            elif delta < 0:
                # free_blocks prepends these noncached blocks in the supplied order.
                self._give(self._held[delta:])
                del self._held[delta:]
            self._ids = self._block_ids(self._held, 1)
            self.limit = limit
            self.metrics = _metrics(limit)
            self._idle()
            self._stop_if_default()
            return self.status()
        except Exception:
            # A pool method may have mutated the linked list before raising.
            # Releasing guessed block IDs here can double-free another owner.
            self._fatal("KV_WRITE_UNCERTAIN")

    def probe_capacity(self):
        """Exercise the original allocator under pause without counting synthetic traffic."""
        before = self._idle()
        try:
            try:
                self._take(self.limit + 1)
            except ValueError:
                _require(self._idle() == before, "KV_REJECTION_MUTATED_POOL")
            else:
                self._fatal("KV_OVERFLOW_ACCEPTED")
            blocks = self._take(self.limit)
            ids = self._block_ids(blocks, 1)
            _require(len(ids) == self.limit and not ids.intersection(self._ids)
                     and self.pool.get_num_free_blocks() == 0, "KV_BAD_CAPACITY")
            self._give(blocks)
            _require(self._idle() == before, "KV_PROBE_CHANGED_QUEUE")
            return dict(kv_allocatable_blocks=self.limit, overflow_rejected=True, issued_blocks=len(ids),
                        free_before=len(before), free_after=self.limit, held_blocks=len(self._held),
                        max_block_id=max(ids), disjoint=True)
        except Exception:
            self._fatal("KV_PROBE_UNCERTAIN")
