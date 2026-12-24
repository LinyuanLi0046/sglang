"""Attention-TP communication for the ordinary WeLM prefill layers."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.distributed as dist
import torch_npu
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator


@lru_cache(maxsize=64)
def _chunk_slices(local_rows, tp, min_tokens, max_chunks, tile_rows):
    """Cut the same local intervals on every rank. Only the tail may be ragged."""
    if max_chunks < 2:
        return ()
    min_rows = (max(1, min_tokens) + tp - 1) // tp
    min_tiles = (min_rows + tile_rows - 1) // tile_rows
    tiles = local_rows // tile_rows
    count = min(max_chunks, tiles // min_tiles)
    if count < 2:
        return ()
    cuts = [tile_rows * (tiles * i // count) for i in range(count)]
    cuts.append(local_rows)
    return tuple(zip(cuts, cuts[1:]))


class PrefillOverlapPlan(NamedTuple):
    group: GroupCoordinator
    rows: int
    buffers: dict[str, torch.Tensor]
    ag_slices: tuple
    gate_stream: torch.npu.Stream | None
    rs_slices: tuple
    hcom: str | None

    @property
    def gather_input(self):
        return self.gate_stream is not None or bool(self.ag_slices)

    @property
    def reduce_output(self):
        return bool(self.rs_slices or self.hcom)


class WelmPrefillOverlap:
    """Static policy and resources shared by the model's attention layers."""

    def __init__(self, parallel, layers):
        self.group = parallel.attn_tp_group
        tp = self.group.world_size
        self.chunk_qkv = tp == 4 and not parallel.attn_dp_enabled
        self.full = (
            envs.SGLANG_NPU_PREFILL_AG_FUSED_QKV_MIN_CHUNK_TOKENS.get(),
            envs.SGLANG_NPU_PREFILL_AG_FUSED_QKV_MAX_CHUNKS.get(),
        )
        swa_min = envs.SGLANG_NPU_PREFILL_AG_FUSED_QKV_SWA_MIN_CHUNK_TOKENS.get()
        swa_max = envs.SGLANG_NPU_PREFILL_AG_FUSED_QKV_SWA_MAX_CHUNKS.get()
        self.swa = (
            self.full[0] if swa_min is None else swa_min,
            self.full[1] if swa_max is None else swa_max,
        )
        self.rs = (
            envs.SGLANG_NPU_PREFILL_OPROJ_RS_PIPELINE_MIN_CHUNK_TOKENS.get(),
            envs.SGLANG_NPU_PREFILL_OPROJ_RS_PIPELINE_MAX_CHUNKS.get(),
        )
        has_mx = any(layer.self_attn.is_mx for layer in layers)
        self.gate_stream = torch.npu.Stream() if has_mx else None
        self.deterministic = envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
        self.hcom = None
        # WeLM has PP=CP=1. Each contiguous attention group must fit on one
        # node for 950 CCU, even when different DP replicas span nodes.
        if (
            not self.deterministic
            and tp in (2, 4, 8, 16, 32)
            and parallel.tp_size % (parallel.nnodes * tp) == 0
            and is_npu_arch35()
            and hasattr(torch_npu, "npu_mm_reduce_scatter_base")
        ):
            pg = self.group.device_group
            backend = pg._get_backend(torch.device("npu"))
            self.hcom = backend.get_hccl_comm_name(pg.rank(), init_comm=True)

    def plan(self, attn, hidden, rows, previous_sharded, buffers):
        if hidden.dtype != torch.bfloat16:
            return None

        tp = self.group.world_size
        local_rows, remainder = divmod(rows, tp)
        ag_slices = rs_slices = ()
        gate_stream = hcom = None
        if previous_sharded:
            if attn.is_mx and not getattr(attn.qkv_proj, "mxfp8_tp_padding", None):
                gate_stream = self.gate_stream
            if (
                self.chunk_qkv
                and attn.fused_qkv
                and not remainder
                and (not attn.is_mx or gate_stream is not None)
            ):
                limits = self.swa if attn.sliding_window_size > -1 else self.full
                ag_slices = _chunk_slices(local_rows, tp, *limits, tile_rows=256)

        proj = attn.o_proj
        if (
            not remainder
            and not self.deterministic
            and isinstance(proj.quant_method, UnquantizedLinearMethod)
            and proj.weight.dtype == torch.bfloat16
        ):
            rs_slices = _chunk_slices(local_rows, tp, *self.rs, tile_rows=1)
            if (
                not rs_slices
                and self.hcom
                and proj.bias is None
                and 256 <= attn.q_size < 65535
                and rows * attn.hidden_size * 2 <= 63 * 256 * 1024**2
            ):
                hcom = self.hcom

        if not (ag_slices or gate_stream is not None or rs_slices or hcom):
            return None
        return PrefillOverlapPlan(
            self.group, rows, buffers, ag_slices, gate_stream, rs_slices, hcom
        )


class GateInput(NamedTuple):
    hidden: torch.Tensor
    stream: torch.npu.Stream | None = None
    slices: tuple = ()
    work: dist.Work | None = None
    # Keep a possible contiguous send copy alive until the Gate stream joins.
    send: torch.Tensor | None = None

    def project(self, gate_proj):
        if self.stream is not None:
            # Join the forked submission stream and the HCCL completion event
            # only after Flash. The collective may run on a separate PG stream.
            torch.npu.current_stream().wait_stream(self.stream)
            self.work.wait()
        gate = gate_proj(self.hidden)[0].unsqueeze(-1)
        if not self.slices:
            return gate
        # BF16 AG is chunk-major. Restore only the small per-head gate values.
        local_rows = self.slices[-1][1]
        tp = gate.shape[0] // local_rows
        restored = torch.empty_like(gate)
        by_rank = restored.view(tp, local_rows, *gate.shape[1:])
        for start, end in self.slices:
            by_rank[:, start:end].copy_(
                gate[tp * start : tp * end].view(tp, end - start, *gate.shape[1:])
            )
        return restored


def _receive(plan, name, send):
    rows = send.shape[0] * plan.group.world_size
    # One arena per input, shared across layers. Graph captures are largest
    # first and own a separate dictionary, so storage is never replaced.
    if name not in plan.buffers:
        plan.buffers[name] = send.new_empty((rows, *send.shape[1:]))
    return plan.buffers[name][:rows]


def gather_qkv_inputs(plan: PrefillOverlapPlan, hidden):
    """Submit every QKV AG and then Gate before waiting for the first chunk."""
    group = plan.group.device_group
    tp = plan.group.world_size
    hidden = hidden.contiguous()
    gate = _receive(plan, "hidden", hidden)
    if plan.gate_stream is not None:
        qx, scale = torch.ops.npu.npu_dynamic_mx_quant(
            hidden, dst_type=torch.float8_e4m3fn
        )
        # HCCL need only move the raw bytes of FP8 activations and E8M0 scales.
        send = (qx.contiguous().view(torch.uint8), scale.contiguous().view(torch.uint8))
        recv = (_receive(plan, "qx", send[0]), _receive(plan, "scale", send[1]))
    else:
        send, recv = (hidden,), (gate,)

    pending = []
    for start, end in plan.ag_slices or ((0, hidden.shape[0]),):
        inputs = tuple(x[tp * start : tp * end] for x in recv)
        works = [
            dist.all_gather_into_tensor(
                dst, src[start:end], group=group, async_op=True
            )
            for dst, src in zip(inputs, send)
        ]
        pending.append((inputs, works))

    if plan.gate_stream is not None:
        plan.gate_stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(plan.gate_stream):
            gate_work = dist.all_gather_into_tensor(
                gate, hidden, group=group, async_op=True
            )
        gate_input = GateInput(
            gate[: plan.rows], plan.gate_stream, work=gate_work, send=hidden
        )
    else:
        gate_input = GateInput(gate, slices=plan.ag_slices)

    # The iterator keeps the send tensors alive until all AGs have joined.
    def ready_inputs():
        for inputs, works in pending:
            for work in works:
                work.wait()
            if len(send) == 2:
                yield inputs[0].view(torch.float8_e4m3fn), inputs[1]
            else:
                yield inputs

    return ready_inputs(), gate_input


def project_and_reduce_scatter(plan: PrefillOverlapPlan, proj, x):
    tp = plan.group.world_size
    if plan.hcom:
        # Avoid the TP2 PeerOnly path's synchronous D2H during graph capture.
        comm_mode = "ccu_graph" if tp == 2 and is_in_prefill_graph_scope() else "ccu"
        return torch_npu.npu_mm_reduce_scatter_base(
            x.contiguous(),
            proj.weight.transpose(0, 1),
            plan.hcom,
            tp,
            reduce_op="sum",
            bias=None,
            comm_turn=0,
            comm_mode=comm_mode,
        )

    # Each RS must see one equal interval per destination rank. Splitting
    # the flat token axis would pair the output with the wrong residual.
    local_rows = plan.rows // tp
    rank_major = x.view(tp, local_rows, -1)
    out = x.new_empty((local_rows, proj.weight.shape[0]))
    pending = []
    for start, end in plan.rs_slices:
        chunk = rank_major[:, start:end].contiguous().view(-1, x.shape[1])
        partial = proj(chunk, skip_all_reduce=True)[0]
        work = dist.reduce_scatter_tensor(
            out[start:end],
            partial,
            op=dist.ReduceOp.SUM,
            group=plan.group.device_group,
            async_op=True,
        )
        pending.append((work, partial))
    for work, _ in pending:
        work.wait()
    return out
