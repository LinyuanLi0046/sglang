"""WeLM Prompt graph KV publication and source-page ownership on Mooncake."""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass, field

import torch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.checksum import is_health_check_req
from sglang.srt.disaggregation.common.utils import TransferKVChunk
from sglang.srt.environ import envs
from sglang.srt.mem_cache.base_prefix_cache import window_sub_pool_of
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage, kv_storage_of
from sglang.srt.mem_cache.unified_cache.cache_action import (
    FreeDeviceKV,
    FreeDeviceKVFullOnly,
    RecoverSWAWithLockedFull,
)
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_memory,
    get_parallel,
    get_spec,
)
from sglang.srt.utils.device import async_d2h

logger = logging.getLogger(__name__)


def layer_group_size() -> int:
    width = envs.SGLANG_NPU_WELMV4_PD_LAYER_GROUP_SIZE.get()
    if width < 0:
        raise ValueError("SGLANG_NPU_WELMV4_PD_LAYER_GROUP_SIZE must be nonnegative")
    pd = get_disagg()
    if (
        pd.disaggregation_mode != "prefill"
        or pd.disaggregation_transfer_backend != "mooncake"
        or pd.disaggregation_decode_allocation_policy != "early"
        or pd.optimistic_prefill_attempts
        or not envs.SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE.get()
        or envs.SGLANG_DISAGG_STAGING_BUFFER.get()
        or envs.SGLANG_MOONCAKE_TRANSFER_ENGINE.get() != "te"
        or envs.MOONCAKE_PROTOCOL.get() != "rdma"
        or envs.ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE.get()
        or "MC_FORCE_TCP" in os.environ
        or get_exec().moe.elastic_ep_backend is not None
        or get_memory().enable_unified_memory
        or get_spec().speculative_algorithm is not None
        or get_parallel().pp_size != 1
        or get_parallel().attn_cp_size != 1
    ):
        return 0
    return width


def _entries(indices, count):
    # Both registered NPU pools place all keys before all values.
    return tuple(indices) + tuple(i + count for i in indices)


@dataclass(frozen=True)
class WelmLayout:
    storage: StaticKVStorage
    allocator: object
    entries_by_groups: dict
    window: str
    validated_peers: dict = field(default_factory=dict)

    @classmethod
    def create(cls, scheduler, manager):
        from sglang.srt.hardware_backend.npu.allocator_npu import (
            NPUPagedTokenToKVPoolAllocator,
        )
        from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        runner = scheduler.tp_worker.model_runner.prefill_cuda_graph_runner
        graph = getattr(runner, "welm_prefill_graph", None)
        if not graph or not graph.layer_groups:
            return None
        alloc = scheduler.token_to_kv_pool_allocator
        args = manager.kv_args
        if (
            not isinstance(scheduler.tree_cache, UnifiedRadixCache)
            or not isinstance(alloc, SWATokenToKVPoolAllocator)
            or alloc.page_size <= 1
            or alloc.swa_req_ring
            or not all(
                isinstance(a, NPUPagedTokenToKVPoolAllocator) and a.need_sort
                for a in (alloc.full_attn_allocator, alloc.swa_attn_allocator)
            )
            or not manager.enable_deferred_decode_kv_release
            or manager.is_mla_backend
            or manager.is_hybrid_mla_backend
            or manager.kv_shard_size != 1
            or manager.enable_all_cp_ranks_for_transfer
            or manager.is_dummy_cp_rank
            or args.main_kv_page_row
            or args.swa_kv_cache_layout != "nhd"
            or args.num_draft_entries
            or args.state_types != [StateType.SWA]
        ):
            return None
        storage = kv_storage_of(scheduler.req_to_token_pool, alloc)
        if not isinstance(storage, StaticKVStorage):
            return None
        pool = alloc.get_kvcache()
        if pool.dtype != torch.bfloat16 or pool.request_window is not None:
            return None
        pools = (pool.full_kv_pool, pool.swa_kv_pool)
        for sub, ptrs in zip(pools, (args.kv_data_ptrs, args.state_data_ptrs[0])):
            if (
                list(sub.get_contiguous_buf_infos()[0]) != list(ptrs)
                or len(ptrs) != 2 * sub.layer_num
            ):
                raise ValueError("WeLM KV entries do not match the registered NPU pool")
        # Buckets with the same captured writes share one physical entry map.
        entries_by_groups = {
            groups: cls._group_entries(pool, groups)
            for groups in set(graph.layer_groups.values())
        }
        return cls(storage, alloc, entries_by_groups, window_sub_pool_of(alloc))

    @staticmethod
    def _group_entries(pool, groups):
        router = pool.layer_router
        if tuple(sorted(i for g in groups for i in g)) != router.layer_ids():
            raise ValueError("Prompt KV groups must cover every WeLM layer exactly once")
        entries = []
        for group in groups:
            full, swa = [], []
            for layer in group:
                route = router.route(layer)
                target = swa if route.sub_pool == IdSpaceKind.SLIDING_WINDOW else full
                target.append(route.index)
            entries.append(
                (
                    _entries(full, pool.full_kv_pool.layer_num),
                    _entries(swa, pool.swa_kv_pool.layer_num),
                )
            )
        return tuple(entries)

    @staticmethod
    def _compatible(manager, info):
        args = manager.kv_args
        if (
            args.total_kv_head_num <= 0
            or info.dst_attn_tp_size <= 0
            or info.requires_dcp_relayout
            or info.num_draft_entries
            or info.dst_kv_layer_ids != args.kv_layer_ids
            or info.dst_state_layer_ids != args.state_layer_ids
            or len(info.dst_state_data_ptrs) != 1
            or len(info.dst_state_item_lens) != 1
            or len(info.dst_kv_ptrs) != len(args.kv_data_ptrs)
            or len(info.dst_state_data_ptrs[0]) != len(args.state_data_ptrs[0])
            or not info.dst_kv_item_lens
            or info.dst_kv_item_len != info.dst_kv_item_lens[0]
        ):
            return False
        heads = args.total_kv_head_num
        src_heads = max(1, heads // manager.attn_tp_size)
        dst_heads = max(1, heads // info.dst_attn_tp_size)
        for src, dst, ptrs in (
            (args.kv_item_lens, info.dst_kv_item_lens, args.kv_data_ptrs),
            (
                args.state_item_lens[0],
                info.dst_state_item_lens[0],
                args.state_data_ptrs[0],
            ),
        ):
            if not (len(src) == len(dst) == len(ptrs)) or any(
                a <= 0
                or a % (args.page_size * src_heads)
                or a * dst_heads != b * src_heads
                for a, b in zip(src, dst)
            ):
                return False
        return len(set(args.kv_item_lens)) == 1

    def bind(self, req, manager):
        """Bind before ordinary prefix sending, including on a graph miss."""
        sender = req.disagg_kv_sender
        if (
            req.pending_bootstrap
            or not hasattr(sender, "reserve_layerwise")
            or sender.kv_mgr is not manager
            or sender.conclude_state is not None
            or sender.layerwise is not None
            or is_health_check_req(req)
        ):
            return
        room = sender.bootstrap_room
        peers = {}
        whole_pages = True
        with manager.session_lock:
            destinations = manager.transfer_infos.get(room, {})
            for session, dst in destinations.items():
                if dst.is_dummy:
                    return
                info = manager.decode_kv_args_table.get(session)
                peer = manager._peers.get(session)
                if (
                    info is None
                    or peer is None
                    or session in manager.state_layout_rejections
                    or session in manager.failed_sessions
                    or (
                        manager.secondary_transport is not None
                        and peer.secondary_remote is None
                    )
                    or dst.dst_device_kv_indices is not None
                    or dst.required_dst_info_num != len(destinations)
                    or (dst.decode_prefix_len or 0) != req.disagg_decode_prefix_len
                    or len(dst.dst_kv_indices) != sender.num_kv_indices
                    or len(dst.dst_state_indices) != 1
                ):
                    return
                # A new REGISTER replaces the immutable peer. Check the layer
                # strides once per registration, never once per layer or request.
                if self.validated_peers.get(session) is not peer:
                    if not self._compatible(manager, info):
                        return
                    self.validated_peers[session] = peer
                peers[session] = (peer, dst)
                whole_pages &= (
                    manager.attn_tp_size == info.dst_attn_tp_size
                    or peer.welm_whole_pages
                )
        if not peers:
            return
        record = manager.send_record(room)
        # Never attach to an ordinary send already queued in a previous step.
        if (
            record.held
            or record.queued != record.finished
            or record.layerwise is not None
        ):
            return
        progress = RoomProgress(manager, room, peers, self.allocator, whole_pages)
        sender.layerwise = record.layerwise = progress
        sender.register_staged_reads = progress.register_staged_reads


@dataclass(eq=False)
class LayerWork:
    group_id: int
    full_entries: tuple
    swa_entries: tuple
    full_pages: tuple
    swa_pages: tuple
    page_ranges: dict | None
    safe: bool = False
    _done: threading.Event | None = None

    def guard(self):
        # Only an actual collision needs a host wait primitive. Called under
        # the room lock, before releasing the incoming slots to the allocator.
        if self._done is None:
            self._done = threading.Event()
        return self

    def wait_until_safe(self):
        self._done.wait()
        if not self.safe:
            raise RuntimeError("Mooncake may still read staged KV pages; cannot reuse")


def _page_span(value, part, size):
    # Python slices and Rust narrow() both preserve storage and element offsets.
    start = part.storage_offset() - value.storage_offset()
    end = start + part.numel()
    if (
        part.ndim == value.ndim == 1
        and part.is_contiguous()
        and value.is_contiguous()
        and part.dtype == value.dtype
        and part.device == value.device
        and 0 <= start < end <= value.numel()
        and part.untyped_storage().data_ptr() == value.untyped_storage().data_ptr()
    ):
        return start // size, (end + size - 1) // size
    return None  # Unknown provenance: guard every pending read of this pool.


def _overlaps(pages, spans):
    return pages and any(
        span is None or (span[0] < pages[1] and pages[0] < span[1]) for span in spans
    )


class RoomProgress:
    """Two data queues share one producer, one terminal chunk and one room."""

    def __init__(self, manager, room, peers, allocator, whole_pages):
        self.manager = manager
        self.room = room
        self.peers = peers
        self.batch_whole_pages = (
            whole_pages
            and manager.max_transfer_batch_indices <= 0
            and (
                not manager.enable_custom_mem_pool
                or manager.custom_mem_pool_type == "INTRA_NODE_NVLINK"
            )
        )
        self.allocator = allocator
        self.condition = threading.Condition()
        self.pending = {}
        self.pending_final = None
        self.layer_queue = None
        self.sealed = False
        self.closed = False
        self.unsettled = False
        self.sent_swa = False

    def _current(self):
        m = self.manager
        record = (m._send_records or {}).get(self.room)
        return (
            not self.closed
            and record is not None
            and record.layerwise is self
            and m.request_status.get(self.room, KVPoll.Failed) != KVPoll.Failed
        )

    def writable(self, *, max_pending=None):
        with self.condition:
            return self._current() and (
                max_pending is None
                or (not self.sealed and len(self.pending) <= max_pending)
            )

    def permits_peer(self, dst):
        with self.condition:
            if not self._current():
                return False
            session = dst.mooncake_session_id
            peer, target = self.peers.get(session, (None, None))
            destinations = self.manager.transfer_infos.get(self.room, {})
            return (
                target is dst
                and self.manager._peers.get(session) is peer
                and len(destinations) == len(self.peers)
                and destinations.get(session) is dst
            )

    def claim_conclusion(self):
        # Two workers may see independent failures of the same request.
        with self.condition:
            if self.closed:
                return False
            self.closed = True
            return True

    def _put(self, chunk, layer_batch=None):
        # Register before put(): a fast worker may finish before put returns.
        # Count both queues, including prefix chunks and the terminal write.
        m = self.manager
        self.pending[id(chunk)] = chunk.layer_work
        chunk.send_record.queued += 1
        m._add_staging_outstanding(self.room, 1)
        chunk.staging_counted = True
        try:
            if layer_batch is not None:
                layer_batch.append(chunk)
            elif chunk.layer_work is not None:
                self.layer_queue.put(chunk)
            else:
                m._queue_transfer_chunk(chunk)
        except BaseException:
            self._undo_put(chunk)
            raise

    def _undo_put(self, chunk):
        m = self.manager
        del self.pending[id(chunk)]
        chunk.send_record.queued -= 1
        if (m._send_records or {}).get(self.room) is chunk.send_record:
            if not m._add_staging_outstanding(self.room, -1, if_counted=True):
                m._pop_staging_outstanding(self.room)
        self.condition.notify_all()

    def cancel_unpublished(self, chunk):
        # An abort may have arrived between registration and the shared put.
        with self.condition:
            self._undo_put(chunk)
        if (self.manager._send_records or {}).get(self.room) is chunk.send_record:
            self.manager._maybe_ack_drained_abort(self.room)

    def submit(self, chunk, layer_batch=None):
        with self.condition:
            if not self._current():
                return
            if self.sealed:
                raise RuntimeError(f"Send after final WeLM chunk for room {self.room}")
            chunk.send_record = self.manager._send_records[self.room]
            if chunk.is_last_chunk:
                self.sealed = True
                if self.pending:
                    self.pending_final = chunk
                    return
            self._put(chunk, layer_batch)

    def finish(self, chunk):
        # Workers never wait for a sibling queue or for scheduler progress.
        if chunk.layer_work is not None:
            # Staged-read guards can outlive the transfer. Drop their cache
            # reference outside the room lock.
            chunk.layer_work.page_ranges = None
        m = self.manager
        failed = None
        with self.condition:
            work = self.pending.pop(id(chunk))
            current = (m._send_records or {}).get(self.room) is chunk.send_record
            if current:
                self.unsettled |= self.room in m._deferred_ack_poisoned_rooms
            if work is not None:
                work.safe = not self.unsettled
                if work._done is not None:
                    work._done.set()
            if not current:
                self.pending_final = None
                self.condition.notify_all()
                return
            m.note_send_finished(self.room, chunk.send_record)
            remaining = m._add_staging_outstanding(self.room, -1, if_counted=True)
            if not self.pending:
                self.condition.notify_all()
                final, self.pending_final = self.pending_final, None
                if final is not None and self._current() and not self.unsettled:
                    try:
                        self._put(final)
                        return
                    except Exception as exc:
                        failed = f"Cannot enqueue WeLM terminal chunk: {exc}"
                if not remaining:
                    m._pop_staging_outstanding(self.room)
        if failed is not None:
            m.conclude_failure(bootstrap_room=self.room, failure_reason=failed)
        if not remaining and (m._send_records or {}).get(self.room) is chunk.send_record:
            m._maybe_ack_drained_abort(self.room)

    def drain(self):
        # Called before clear/abort can remove the send record or free KV.
        with self.condition:
            self.closed = True
            self.pending_final = None
            self.condition.wait_for(lambda: not self.pending)
            if self.unsettled:
                raise RuntimeError(
                    f"Mooncake DMA for room {self.room} has not drained; "
                    "refusing to release KV or metadata"
                )

    def register_staged_reads(self, value, actions):
        full, swa = [], []
        for action in actions:
            if isinstance(action, FreeDeviceKV):
                parts = action.indices
            elif isinstance(action, FreeDeviceKVFullOnly) and not action.tree_owned:
                parts = action.indices
            elif isinstance(action, RecoverSWAWithLockedFull):
                parts = (action.incoming_full,)
            else:
                continue
            for part in parts:
                if part.numel():
                    span = _page_span(value, part, self.allocator.page_size)
                    full.append(span)
                    if isinstance(action, FreeDeviceKV):
                        swa.append(span)
        if not full:
            return
        with self.condition:
            if self.unsettled:
                raise RuntimeError("Cannot reclaim pages after an unsettled KV send")
            full_reads, swa_reads = [], []
            for work in self.pending.values():
                if work is None:
                    continue
                if _overlaps(work.full_pages, full):
                    full_reads.append(work.guard())
                if _overlaps(work.swa_pages, swa):
                    swa_reads.append(work.guard())
        if full_reads:
            self.allocator.full_attn_allocator.guard_staged_reads(full_reads)
        if swa_reads:
            self.allocator.swa_attn_allocator.guard_staged_reads(swa_reads)


@dataclass
class SendRange:
    sender: object
    indices: torch.Tensor
    index_slice: slice
    state: list | None
    indices_event: object
    full_pages: tuple
    swa_pages: tuple
    # Groups of this reservation share one transfer worker and fixed page maps.
    page_ranges: dict | None


class WelmKVStep:
    """One real forward. A graph miss leaves the ordinary send cursor intact."""

    def __init__(self, layout, manager, batch):
        self.layout = layout
        self.manager = manager
        self.candidates = []
        self.ranges = []
        self.entries = ()
        self.active_groups = {}
        self.prefix_ready = None
        for req in batch.reqs:
            layout.bind(req, manager)

    def collect_candidates(self, batch, load_pending):
        if load_pending or batch.forward_mode.is_idle():
            return
        size = self.layout.allocator.page_size
        for row, req in enumerate(batch.reqs):
            sender = req.disagg_kv_sender
            progress = getattr(sender, "layerwise", None)
            if (
                progress is None
                or req.pp_linker_verdict_pending
                or req.pending_bootstrap
            ):
                continue
            prefix, start = req.prefix_len, req.start_send_idx
            length = len(req.origin_input_ids)
            end = min(req.extend_end, length)
            if (
                end <= prefix
                or start < prefix // size * size
                or start % size
                or start < req.disagg_decode_prefix_len
                or start > end
                or (start - req.disagg_decode_prefix_len) != sender.curr_idx * size
            ):
                continue
            last = end == length
            stop = end if last else end // size * size
            if stop > start or last:
                self.candidates.append((row, req, start, stop, last))

    def prepare_replay(self, groups, batch):
        if not self.candidates:
            return
        if self.ranges:
            raise RuntimeError("Cannot replay an already reserved WeLM forward")
        layout = self.layout
        self.entries = layout.entries_by_groups.get(groups, ())
        if not self.entries:
            return  # An unseen recapture must not advance the ordinary cursor.
        size = layout.allocator.page_size
        storage = layout.storage
        # Build each peer's request list once, before Prompt replay. Ranges
        # with the same Full/SWA coverage activate the same set of groups.
        by_peer = (
            {} if len(self.candidates) > 1 and not self.manager.enable_trace else None
        )
        for row, req, start, stop, last in self.candidates:
            sender = req.disagg_kv_sender
            progress = sender.layerwise
            if (
                row >= len(batch.extend_seq_lens_cpu)
                or batch.extend_seq_lens_cpu[row] != req.extend_end - req.prefix_len
            ):
                continue
            # Bound outstanding grouped work per live request. Ordinary chunks
            # can still follow an older reservation on the primary queue.
            if not progress.writable(max_pending=len(groups)):
                continue
            full = storage.resume_units(
                storage.owner, req, token_start=start, token_boundary=stop
            )
            state = None
            swa_pages = ()
            if last:
                tail = storage.resume_units(
                    layout.window,
                    req,
                    token_start=req.disagg_decode_prefix_len,
                    token_boundary=stop,
                )
                if (
                    tail.unit_ids.numel()
                    and req.kv.get_evicted_seqlen(layout.window) <= tail.token_start
                ):
                    state = [async_d2h(tail.unit_ids).numpy()]
                    first = tail.token_start // size
                    swa_pages = (first, first + len(state[0]))
            if not full.unit_ids.numel() and state is None:
                continue
            indices = async_d2h(full.unit_ids)
            event = torch.npu.Event()
            event.record(torch.npu.current_stream())
            state = self.manager.prepare_send_state_indices(state)
            index_slice = sender.reserve_layerwise(indices, state, last=last)
            req.start_send_idx = stop
            progress.sent_swa = state is not None
            first = start // size
            segment = SendRange(
                sender,
                indices,
                index_slice,
                state,
                event,
                (first, first + len(indices)) if len(indices) else (),
                swa_pages,
                {} if progress.batch_whole_pages else None,
            )
            self.ranges.append(segment)
            if progress.layer_queue is None:
                progress.layer_queue = self.manager._transfer_queue(
                    progress.peers, layerwise=True
                )
            if (
                by_peer is not None
                and progress.batch_whole_pages
                and len(progress.peers) == 1
            ):
                session, (peer, _) = next(iter(progress.peers.items()))
                key = (session, id(peer), bool(segment.full_pages), bool(swa_pages))
                if key in by_peer:
                    by_peer[key].append(segment)
                    continue
                segments = by_peer[key] = [segment]
            else:
                segments = (segment,)
            for group_id, (full_entries, swa_entries) in enumerate(self.entries):
                if (full_entries and segment.full_pages) or (swa_entries and swa_pages):
                    self.active_groups.setdefault(group_id, []).append(segments)
        # Different requests may activate disjoint subsets of the static plan.
        self.active_groups = dict(sorted(self.active_groups.items()))

    def publish_once(self, group_id, ready):
        for segments in self.active_groups.pop(group_id):
            if len(segments) == 1:
                self._publish_segments(group_id, ready, segments, None)
                continue
            batch = []
            try:
                self._publish_segments(group_id, ready, segments, batch)
                if batch:
                    queue = batch[0].send_record.layerwise.layer_queue
                    queue.put(batch if len(batch) > 1 else batch[0])
            except BaseException:
                for chunk in batch:
                    chunk.send_record.layerwise.cancel_unpublished(chunk)
                raise

    def _publish_segments(self, group_id, ready, segments, batch):
        full, swa = self.entries[group_id]
        for segment in segments:
            sender = segment.sender
            use_full = bool(full and segment.full_pages)
            use_swa = bool(swa and segment.swa_pages)
            idx = segment.index_slice
            work = LayerWork(
                group_id,
                full if use_full else (),
                swa if use_swa else (),
                segment.full_pages if use_full else (),
                segment.swa_pages if use_swa else (),
                segment.page_ranges,
            )
            chunk = TransferKVChunk(
                room=sender.bootstrap_room,
                prefill_kv_indices=segment.indices if use_full else segment.indices[:0],
                index_slice=idx if use_full else slice(idx.stop, idx.stop),
                is_last_chunk=False,
                prefill_aux_index=None,
                state_indices=segment.state if use_swa else None,
                indices_event=segment.indices_event,
                wait_event=ready,
                trace_ctx=(
                    sender.trace_ctx.copy_for_thread()
                    if self.manager.enable_trace
                    else sender.trace_ctx
                ),
                layer_work=work,
            )
            # Submit against the bound record, never a later user of this room.
            sender.layerwise.submit(chunk, batch)

    def seal_launch(self):
        if self.active_groups:
            raise RuntimeError("WeLM replay left unpublished KV groups")

    def cancel(self, batch):
        # A prefix may already have been queued before replay preparation.
        for req in batch.reqs:
            sender = req.disagg_kv_sender
            if getattr(sender, "layerwise", None) is not None:
                try:
                    sender.abort()
                except Exception:
                    logger.exception(
                        "Failed to abort WeLM room %s", sender.bootstrap_room
                    )
