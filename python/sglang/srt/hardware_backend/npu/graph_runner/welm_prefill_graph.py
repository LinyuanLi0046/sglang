"""Two ordered WeLM transformer bodies on the existing NPU breakable graph backend."""

import ctypes
import logging
import weakref
from copy import copy
from dataclasses import replace

import torch
from sglang.kernels.welm_kernels_npu.prefill_metadata import (
    prepare_welm_prefill_metadata,
)
from sglang.kernels.welm_kernels_npu.welm_rope import welm_rope_tiles_from_lengths
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.modules.welm_attention_gqa_preprocess import (
    gather_sharded_tail,
    write_mirror_kv,
)
from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
from sglang.srt.model_executor.forward_batch_info import build_welm_layer_row_metadata
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend_utils.hicache_graph_events import (
    wait_for_layer_loads,
)
from sglang.srt.runtime_context import get_forward, get_schedule

logger = logging.getLogger(__name__)


def _submitted_stream(stream):
    # Reading npu_stream flushes torch_npu's host queue and can return a null
    # handle on submission failure. Never reuse a handle across queued calls.
    handle = stream.npu_stream
    if not handle:
        raise RuntimeError("Failed to submit WeLM KV event stream")
    return handle


class _ExternalEvent:
    """One Prompt graph record node visible to the notification stream."""

    # Separate CANN flags for creation and recording.
    ACL_EVENT_SYNC = 0x01
    ACL_EVENT_RECORD_EXTERNAL = 0x01

    @staticmethod
    def resolve():
        try:
            import acl

            rt = acl.rt
            if not all(
                hasattr(rt, name)
                for name in (
                    "create_event_ex_with_flag",
                    "stream_wait_event",
                    "destroy_event",
                )
            ):
                return None
            record = ctypes.CDLL("libascendcl.so").aclrtRecordEventWithFlag
        except (ImportError, AttributeError, OSError):
            return None
        record.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32)
        record.restype = ctypes.c_int
        return rt, record

    def __init__(self, api):
        self.rt, self._record = api
        self.handle, ret = self.rt.create_event_ex_with_flag(self.ACL_EVENT_SYNC)
        if ret:
            raise RuntimeError(f"Creating WeLM KV event failed: ACL error {ret}")

    def record(self):
        stream = _submitted_stream(torch.npu.current_stream())
        ret = self._record(self.handle, stream, self.ACL_EVENT_RECORD_EXTERNAL)
        if ret:
            raise RuntimeError(f"Recording WeLM KV event failed: ACL error {ret}")

    def wait(self, stream):
        ret = self.rt.stream_wait_event(_submitted_stream(stream), self.handle)
        if ret:
            raise RuntimeError(f"Waiting for WeLM KV event failed: ACL error {ret}")

    @staticmethod
    def release(device, events):
        # Only on graph retirement. Even a replay without sends records the
        # static events, so draining just the notify stream is insufficient.
        if not events:
            return
        with torch.npu.device(device):
            torch.npu.synchronize()
            for group_events in events.values():
                for event in group_events:
                    ret = event.rt.destroy_event(event.handle)
                    if ret:
                        logger.warning("Failed to destroy WeLM KV event: ACL %s", ret)
            events.clear()


def _mirror_buckets(configured, limit):
    if configured is None:
        configured = [1, 2, 4, 8]
    if (
        not isinstance(configured, list)
        or not configured
        or any(type(size) is not int or size <= 0 for size in configured)
    ):
        raise ValueError(
            "prefill.welm_mirror_bs must be a nonempty list of positive integers"
        )
    sizes = sorted({size for size in configured if size <= limit})
    if not sizes:
        raise ValueError(
            f"No prefill.welm_mirror_bs bucket fits the request/token capacity {limit}"
        )
    return sizes


class WelmPrefillGraphAdapter:
    def __init__(self, runner, mirror_bs):
        self.runner = runner
        self.model = runner.layer_model
        self.dp_size = self.model.parallel.attn_dp_size
        self.attn = runner.model_runner.attn_backend
        self.mixed_chunk = get_schedule().enable_mixed_chunk
        self.buckets = _mirror_buckets(
            mirror_bs, min(runner.max_bs, runner.max_num_tokens)
        )
        b, t = self.buckets[-1], runner.max_num_tokens
        self.context = min(
            runner.max_context_size or self.attn.req_to_token.shape[1],
            runner.model_runner.model_config.context_len,
        )
        self.storage = self.attn._new_flash_attn_metadata(b, self.context, t)
        with torch.device(runner.device):
            self.mirror_cu = torch.arange(b + 1, dtype=torch.int32)
            self.mirror_used = torch.zeros(b, dtype=torch.int32)
            self.tails = torch.zeros(b, dtype=torch.int64)
            self.positions = torch.zeros_like(self.tails)
            self.oe_ids = (
                torch.zeros((4, t), dtype=torch.int32)
                if self.model.oe_vocab_sizes
                else None
            )
        # The first Prompt warmup establishes the actual norm/residual dtypes.
        self.hidden = self.residual = self.tail_q = None
        # The largest Prompt warms up first. Keep its AG receive arenas alive
        # across all smaller captures and isolated from eager forwards.
        self.overlap_buffers = {}
        self.metadata = {}
        geometries = {False: set(), True: set()}
        for layer in self.model.layers:
            attn = layer.self_attn.attn
            mirror = layer.layer_id >= self.model.first_tail_layer
            geometries[mirror].add(
                (
                    mirror,
                    attn.tp_q_head_num,
                    attn.tp_k_head_num,
                    attn.qk_head_dim,
                    attn.sliding_window_size,
                )
            )
        self.geometries = {
            phase: sorted(values) for phase, values in geometries.items()
        }
        self.layer_groups = {}
        self._kv_group_width = 0
        self._capture_events = {}
        if envs.SGLANG_NPU_WELMV4_PD_LAYER_GROUP_SIZE.get():
            from sglang.srt.disaggregation.welm_layerwise import layer_group_size

            width = layer_group_size()
            if width:
                self._init_layer_groups(width)

    def _init_layer_groups(self, width):
        self._event_api = _ExternalEvent.resolve()
        if self._event_api is None or self.runner.backend._debug_eager:
            logger.warning("WeLM Prompt external events unavailable, using chunk sends")
            return

        # Ordinary event boundaries stay fixed even when a source also writes
        # its consumer. The actual direct writes can differ by Prompt bucket.
        self._kv_group_width = width
        ordinary = tuple(range(self.model.first_mirror))
        self._ordinary_groups = tuple(
            ordinary[i : i + width] for i in range(0, len(ordinary), width)
        )
        self._notify_stream = torch.npu.Stream()
        self._kv_events = {}
        self._event_device = torch.npu.current_device()
        finalizer = weakref.finalize(
            self, _ExternalEvent.release, self._event_device, self._kv_events
        )
        # CANN owns process-exit cleanup and can shut down before Python.
        finalizer.atexit = False

    @staticmethod
    def _real_bs(batch):
        return (
            batch.batch_size
            if batch._original_batch_size is None
            else batch._original_batch_size
        )

    def can_vote(self, batch, mirror_num_requests):
        """Fold request-dependent Mirror eligibility into the scheduler's DP vote."""
        if (
            batch is None
            or not 0 < batch.batch_size() <= self.buckets[-1]
            or batch.spec_info is not None
            or batch.return_hidden_states
            or (
                batch.is_prefill_only
                and any(
                    r.return_pooled_hidden_states or r.token_indices_to_pool is not None
                    for r in batch.reqs
                )
            )
        ):
            return False
        if batch.forward_mode.is_decode():
            # The common vote already checked decode-to-extend eligibility.
            return not envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.get()
        return (
            bool(mirror_num_requests)
            and (not batch.forward_mode.is_mixed() or self.mixed_chunk)
            and len(batch.extend_lens) == mirror_num_requests
            and min(batch.extend_lens) > 0
            and sum(batch.extend_lens) == batch.extend_num_tokens
        )

    def _keys(self, t, batch):
        b = (
            max(batch.welm_mirror_num_requests)
            if self.dp_size > 1
            else self._real_bs(batch)
        )
        return ShapeKey(t, "welm:prompt"), ShapeKey(
            self.runner._pad_to_bucket(b, self.buckets), "welm:mirror"
        )

    def can_run(self, batch):
        n = batch.input_ids.numel()
        if (
            n > self.runner.max_num_tokens
            or batch.capture_hidden_mode not in (None, CaptureHiddenMode.NULL)
            or batch.return_hidden_states_before_norm
        ):
            return False
        if self.dp_size > 1:
            # All request-dependent checks participated in the scheduler vote.
            # Only a common Prompt width can replay the captured collectives.
            rows = batch.global_num_tokens_cpu
            if (
                not batch.can_run_dp_prefill_cuda_graph
                or not batch.is_extend_in_batch
                or rows is None
                or len(rows) != self.dp_size
                or rows.count(rows[0]) != self.dp_size
            ):
                return False
        else:
            mode = (
                batch._original_forward_mode
                if batch._original_forward_mode is not None
                else batch.forward_mode
            )
            b = self._real_bs(batch)
            if (
                mode not in (ForwardMode.EXTEND, ForwardMode.MIXED)
                or (mode.is_mixed() and not self.mixed_chunk)
                or batch.spec_info is not None
                or batch.return_pooled_hidden_states
                or batch.welm_row_metadata is None
                or not batch.welm_row_metadata.can_trim
                or not 0 < b <= self.buckets[-1]
            ):
                return False
            lens = batch.extend_seq_lens_cpu[:b]
            real = sum(lens)
            if (
                len(lens) != b
                or min(lens) <= 0
                or real > n
                or batch._original_num_tokens not in (None, real)
            ):
                return False
        t = self.runner._pad_to_bucket(n, self.runner.capture_num_tokens)
        return all(
            self.runner.backend.can_run(batch, key) for key in self._keys(t, batch)
        )

    def oe_view(self, t):
        return None if self.oe_ids is None else self.oe_ids[:, :t]

    def record_kv(self, layer_id):
        event = self._capture_events.get(layer_id)
        if event is not None and torch.npu.is_current_stream_capturing():
            event.record()
            del self._capture_events[layer_id]

    def _group_mirror_kv(self, mirror_kv):
        # A None entry means the fused source already wrote the consumer's
        # own KV slots. Its ordinary group event therefore covers both layers.
        width = self._kv_group_width
        groups = [list(group) for group in self._ordinary_groups]
        pending = []
        for source, consumer in self.model.pairs.items():
            if mirror_kv[source] is None:
                groups[source // width].append(consumer)
            else:
                pending.append(consumer)

        events = self._kv_events[self._capture_key]
        for i in range(0, len(pending), width):
            group = pending[i : i + width]
            self._capture_events[group[-1]] = events[len(groups)]
            groups.append(group)
        self.layer_groups[self._capture_key] = tuple(map(tuple, groups))

    def finish_prompt(self, hidden, residual, positions, mirror_kv, q, sharded):
        """Finish any consumer KV not already written by a fused source."""
        model = self.model
        if self._kv_group_width and torch.npu.is_current_stream_capturing():
            self._group_mirror_kv(mirror_kv)
        if model.first_tail_layer < model.first_mirror:
            # prepare_prefill_tail wrote this layer without running self_attn.
            self.record_kv(model.first_tail_layer)
        for source, consumer in model.pairs.items():
            raw_kv = mirror_kv.pop(source)
            if raw_kv is not None:
                write_mirror_kv(model.layers[consumer].self_attn, positions, raw_kv)
                self.record_kv(consumer)
        self._store_tail_inputs(hidden, residual, positions, q, sharded)

    def _store_tail_inputs(self, hidden, residual, positions, q, sharded):
        if self.hidden is None:
            b = self.buckets[-1]
            self.hidden = hidden.new_empty((b, hidden.shape[-1]))
            self.residual = residual.new_empty((b, residual.shape[-1]))
            if q is not None:
                self.tail_q = q.new_empty((b, q.shape[-1]))
        dummy = self.mirror_used == 0
        if q is not None:
            # Q already has global token order and TP-local heads.
            torch.index_select(q, 0, self.tails, out=self.tail_q)
            self.tail_q.masked_fill_(dummy[:, None], 0)
        if sharded:
            reduced = gather_sharded_tail(hidden, residual, self.tails, dummy)
            self.hidden.copy_(reduced[0])
            self.residual.copy_(reduced[1])
        else:
            torch.index_select(hidden, 0, self.tails, out=self.hidden)
            torch.index_select(residual, 0, self.tails, out=self.residual)
            self.hidden.masked_fill_(dummy[:, None], 0)
            self.residual.masked_fill_(dummy[:, None], 0)
        torch.index_select(positions, 0, self.tails, out=self.positions)
        self.positions.masked_fill_(dummy, 0)

    def mirror_inputs(self, b):
        q = self.tail_q[:b] if self.tail_q is not None else None
        return self.hidden[:b], self.residual[:b], self.positions[:b], q

    def _view(self, size, mirror):
        s = self.storage
        if mirror:
            cu = self.mirror_cu[: size + 1]
            used = self.mirror_used[:size]
            return replace(
                s,
                cu_seqlens_q=cu,
                seqused_q=used,
                seq_lens=s.seq_lens[:size],
                block_tables=s.block_tables[:size],
                block_tables_swa=s.block_tables_swa[:size]
                if self.attn.is_hybrid_swa
                else None,
                mirror_q=(cu, used),
                max_q=1,
                real_tokens=size,
                schedule_buffers={},
            )
        return replace(
            s,
            full_out_cache_loc_int64=s.full_out_cache_loc_int64[:size],
            scatter_full=s.scatter_full[:size],
            swa_out_cache_loc=s.swa_out_cache_loc[:size]
            if self.attn.is_hybrid_swa
            else None,
            scatter_swa=s.scatter_swa[:size] if self.attn.is_hybrid_swa else None,
            max_q=-1,
            real_tokens=size,
            schedule_buffers={},
        )

    def capture(self):
        if self._kv_group_width:
            _ExternalEvent.release(self._event_device, self._kv_events)
            self.layer_groups.clear()
        # The backend shares its first tensor output across all keys. Prompt
        # returns None, then the largest Mirror reserves the output buffer.
        for t in reversed(self.runner.capture_num_tokens):
            self._capture_one(t, mirror=False)
        for b in reversed(self.buckets):
            self._capture_one(b, mirror=True)

    def _capture_one(self, size, *, mirror):
        runner = self.runner
        fb, _ = runner.capture_prepare(size)
        key = ShapeKey(size, "welm:mirror" if mirror else "welm:prompt")
        md = self.metadata[key] = self._view(size, mirror)
        b = size if mirror else self.buckets[-1]
        fb.batch_size = b
        # Valid dummy sequences read only reserved page zero and never write
        # KV. Bind the full request axis even when T is smaller than Bmax.
        n = min(size, b * self.context)
        lens = [(n + b - 1 - i) // b for i in range(b)]
        starts = [0]
        for length in lens[:-1]:
            starts.append(starts[-1] + length)
        buffers = runner._prefill_static_buffers
        for name in (
            "req_pool_indices",
            "seq_lens",
            "extend_seq_lens",
            "extend_prefix_lens",
            "extend_start_loc",
        ):
            setattr(fb, name, buffers[name][:b])
        fb.seq_lens_cpu = torch.tensor(lens, dtype=torch.int64, device="cpu")
        fb.extend_prefix_lens_cpu = [0] * b
        fb.extend_seq_lens_cpu = lens
        fb.seq_lens.copy_(fb.seq_lens_cpu)
        fb.extend_seq_lens.copy_(fb.seq_lens)
        fb.extend_prefix_lens.zero_()
        fb.extend_start_loc.copy_(torch.tensor(starts, device="cpu"))
        fb.req_pool_indices.fill_(-1)
        fb.out_cache_loc.fill_(-1)
        fb.input_ids.zero_()
        fb.positions.zero_()
        fb.welm_row_metadata = build_welm_layer_row_metadata(
            [size] * self.dp_size,
            mirror_full_rows=[b] * self.dp_size,
            mirror_trim=[not mirror] * self.dp_size,
        )
        if mirror:
            md.seq_lens.fill_(1)
            md.seqused_q.fill_(1)
        else:
            prepare_welm_prefill_metadata(
                self.attn,
                buffers,
                fb.out_cache_loc,
                min(size, b),
                n,
                md,
                self.mirror_used,
                self.tails,
                self.oe_ids,
            )
        self.attn._prepare_flash_attn_graph_schedules(md, self.geometries[mirror])

        def run_once():
            self.attn.forward_metadata = md
            if not mirror:
                # Compute request-local RoPE tile boundaries once inside Prompt;
                # all layers share this tensor and its final sentinel is real R.
                md.segment_tile_starts = welm_rope_tiles_from_lengths(
                    md.seqused_q, size
                )
            return runner._run_forward(
                fb, size, prefill_graph=self, mirror_phase=mirror
            )

        if self._kv_group_width and not mirror:
            self._capture_key = key
            events = self._kv_events[key] = []
            for group in self._ordinary_groups:
                event = _ExternalEvent(self._event_api)
                events.append(event)
                self._capture_events[group[-1]] = event
            # Allocate outside capture for the all-fallback case. Only groups
            # with actual tail writes record a node or enqueue a notify wait.
            for _ in range(0, len(self.model.pairs), self._kv_group_width):
                events.append(_ExternalEvent(self._event_api))
            md.welm_kv_ready = self.record_kv
        try:
            runner.backend.capture_one(key, run_once, capture_inputs=fb)
        finally:
            md.welm_kv_ready = None
        if self._kv_group_width and not mirror and key not in self.layer_groups:
            raise RuntimeError(f"WeLM Prompt {key} missed Mirror KV grouping")
        if self._capture_events:
            raise RuntimeError(
                f"WeLM Prompt {key} missed KV records for {list(self._capture_events)}"
            )

    def prepare_replay(self, batch, static_batch) -> SharedReadEnds:
        # Replay bypasses per-layer Python pool accessors. Order a pending
        # HiCache restore before reading either its mappings or KV contents.
        wait_for_layer_loads(self.runner.model_runner.token_to_kv_pool)
        t = static_batch.input_ids.numel()
        b = self._real_bs(batch)
        lens = batch.extend_seq_lens_cpu[:b]
        real = sum(lens)
        prompt_key, mirror_key = self._keys(t, batch)
        prompt = self.metadata[prompt_key]
        prepare_welm_prefill_metadata(
            self.attn,
            self.runner._prefill_static_buffers,
            static_batch.out_cache_loc,
            b,
            real,
            prompt,
            self.mirror_used,
            self.tails,
            self.oe_ids,
        )
        if self.oe_ids is not None:
            self.model.prefill_oe_ids(
                batch.input_ids[:real], batch, b, max(lens), self.oe_ids[:, :real]
            )
        # Flash tiling must run on this forward stream before either replay.
        # Both graphs read fixed-address schedules, with different Q geometry.
        for key, mirror in ((prompt_key, False), (mirror_key, True)):
            self.attn._prepare_flash_attn_graph_schedules(
                self.metadata[key], self.geometries[mirror]
            )
        if self.layer_groups:
            step = get_forward().welm_pd_step
            if step is not None:
                step.prepare_replay(self.layer_groups[prompt_key], batch)
        # Both replays now consume private page tables, slots and OE IDs.
        if (
            self.attn.welm_shared_read_enabled
            and envs.SGLANG_ENABLE_PREFILL_WAR_READ_DONE.get()
        ):
            return SharedReadEnds.PRE_REPLAY
        return SharedReadEnds.UNKNOWN

    def tail_batch(self, batch, static_batch):
        # Keep the serving mode and request order for the eager logits head.
        b = self._real_bs(batch)
        tokens = batch._original_num_tokens
        logits = static_batch.next_token_logits_buffer
        if (
            b == batch.batch_size
            and tokens in (None, batch.input_ids.numel())
            and logits is None
        ):
            return batch
        tail = copy(batch)
        if b != batch.batch_size:
            tail.batch_size = b
            for name in (
                "req_pool_indices",
                "seq_lens",
                "extend_seq_lens",
                "extend_seq_lens_cpu",
                "extend_prefix_lens_cpu",
                "extend_logprob_start_lens_cpu",
                "top_logprobs_nums",
                "token_ids_logprobs",
            ):
                value = getattr(batch, name)
                if value is not None:
                    setattr(tail, name, value[:b])
        if tokens is not None and tokens != batch.input_ids.numel():
            tail.input_ids = batch.input_ids[:tokens]
            tail.positions = batch.positions[:tokens]
        if logits is not None:
            tail.next_token_logits_buffer = logits[:b]
        return tail

    def replay(self, batch, static_batch):
        b = self._real_bs(batch)
        prompt, mirror = self._keys(static_batch.input_ids.numel(), batch)
        backend = self.runner.backend
        backend.replay(prompt, static_batch)
        if self.layer_groups:
            step = get_forward().welm_pd_step
            if step is not None and step.active_groups:
                self._notify_groups(prompt, step)
        hidden = backend.replay(mirror, static_batch)
        return hidden[:b], True

    def _notify_groups(self, prompt, step):
        # Submit the Prompt launch before binding ACL waits to this replay.
        # Only the notify stream waits, so Mirror can launch without a host sync.
        _submitted_stream(torch.npu.current_stream())
        events = self._kv_events[prompt]
        stream = self._notify_stream
        notifications = []
        for index in step.active_groups:
            events[index].wait(stream)
            ready = torch.npu.Event()
            ready.record(stream)
            notifications.append((index, ready))
        # Flush the final record before another thread can consume it. Workers
        # only see replay-local events, never the graph's reusable handles.
        _submitted_stream(stream)
        for index, ready in notifications:
            step.publish_once(index, ready)
