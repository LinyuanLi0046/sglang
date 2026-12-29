"""WeLMv4 GQA projection, norm, RoPE and KV-cache preparation on NPU."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any, Optional, Tuple

import torch
import torch.nn.functional as F
import torch_npu
from sglang.kernels.welm_kernels_npu.norm import mmq_style_k_rms_norm
from sglang.srt.hardware_backend.npu.modules.welm_prefill_overlap import (
    GateInput,
    PrefillOverlapPlan,
    gather_qkv_inputs,
)
from sglang.srt.layers.layer_boundary.adapters.attention import attn_tp_gather
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.models.welmv4 import WelmAttention


QkvResult = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]


@lru_cache(None)
def _get_welm_fused_qkv_program(
    device,
    is_mx,
    qkv_width,
    num_slots,
    max_pos,
    mirror_num_slots,
    positions_contiguous,
    rank_chunk=False,
):
    if is_mx:
        from sglang.kernels.welm_kernels_npu.fused_qkv_proj_norm_rope_cache_mx import (
            compile_aot_mx as compile_aot,
            compile_aot_mx_rank_chunk as compile_aot_rank_chunk,
        )
    else:
        from sglang.kernels.welm_kernels_npu.fused_qkv_proj_norm_rope_cache import (
            compile_aot,
            compile_aot_rank_chunk,
        )

    compile_program = compile_aot_rank_chunk if rank_chunk else compile_aot
    return compile_program(
        qkv_width,
        num_slots,
        max_pos,
        mirror_num_slots=mirror_num_slots,
        return_v=True,
        positions_contiguous=positions_contiguous,
    )


_WELMV4_FUSED_QKV_DECODE_PROGRAMS = {}


def _get_welm_fused_qkv_decode_program(
    device: Any,
    attn_tp_size: int,
    num_tokens: int,
    has_mirror: bool,
    num_slots: int,
    max_pos: int,
    *,
    mirror_input_strides: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None,
) -> Any:
    # M is the physical input size (B*D for Verify), not the live request count.
    # Programs share geometry across layers; weights and activations stay inputs.
    key = (
        device,
        attn_tp_size,
        num_tokens,
        has_mirror,
        num_slots,
        max_pos,
        mirror_input_strides,
    )
    program = _WELMV4_FUSED_QKV_DECODE_PROGRAMS.get(key)
    if program is None:
        if torch.npu.is_current_stream_capturing():
            # Ordinary graph warmup prepares/loads every captured shape.
            return None
        from cannbotdsl.ops.info import get_platform_info
        from sglang.kernels.welm_kernels_npu.decode_qkv import compile_qkv

        info = get_platform_info(stream=torch.npu.current_stream(device))
        if not info.available or info.cube_core_num < 1:
            raise RuntimeError("WeLM fused QKV requires the DSL NPU core budget")
        program = compile_qkv(
            num_slots,
            max_pos,
            tp_size=attn_tp_size,
            has_mirror=has_mirror,
            static_m=num_tokens,
            max_blocks=int(info.cube_core_num),
            mirror_consumer=mirror_input_strides is not None,
            mirror_k_stride=(
                None if mirror_input_strides is None else mirror_input_strides[0]
            ),
            mirror_v_stride=(
                None if mirror_input_strides is None else mirror_input_strides[1]
            ),
        )
        _WELMV4_FUSED_QKV_DECODE_PROGRAMS[key] = program
    return program


def _fused_qkv_supported(
    attention: "WelmAttention", hidden_states: torch.Tensor
) -> bool:
    tp = attention.fused_qkv_attn_tp_size
    return (
        attention.fused_qkv
        and tp in (1, 2, 4)
        and attention.hidden_size == 2048
        and attention.head_dim == 256
        and attention.qk_rope_head_dim == 64
        and attention.q_norm is None
        and attention.k_norm is not None
        and attention.q_size == (24 // tp) * 256
        and attention.kv_size == max(1, 2 // tp) * 256
        and attention.qkv_proj.bias is None
        and hidden_states.dtype == torch.bfloat16
        and attention.rotary_emb.cos_sin_cache.dtype == torch.float32
        and attention.k_norm.weight.dtype == torch.bfloat16
    )


def _static_decode_supported(attention: "WelmAttention") -> bool:
    return (
        isinstance(attention.qkv_proj.quant_method, UnquantizedLinearMethod)
        and attention.rotary_emb.is_neox_style
    )


def _get_kv_cache_and_slots(attention: "WelmAttention", forward_batch: "ForwardBatch"):
    buffers = get_attn_backend().get_fused_kv_write_buffers(
        attention.attn, forward_batch
    )
    # A missing slot mapping takes the existing unfused path for each kernel ABI.
    return buffers if buffers is not None else (None, None, None)


def _static_decode_abi_supported(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: Optional[torch.Tensor],
) -> bool:
    num_tokens = hidden_states.shape[0]
    if (
        hidden_states.shape != (num_tokens, 2048)
        or not hidden_states.is_contiguous()
        or torch_npu.get_npu_format(hidden_states) != 2
    ):
        return False
    return all(
        tensor is not None
        and tensor.shape == (num_tokens,)
        and tensor.device == hidden_states.device
        and tensor.dtype in (torch.int32, torch.int64)
        and tensor.is_contiguous()
        for tensor in (positions, slot_mapping)
    )


def _dynamic_abi_supported(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: Optional[torch.Tensor],
    full_rows: Optional[int] = None,
) -> bool:
    num_tokens = hidden_states.shape[0] if full_rows is None else full_rows
    return (
        hidden_states.shape[1:] == (2048,)
        and positions.shape == (num_tokens,)
        and slot_mapping is not None
        and slot_mapping.shape == (num_tokens,)
    )


def _mirror_projection(attention, hidden_states):
    if attention.is_mx:
        return attention.qkv_proj(hidden_states)[0]
    return F.linear(hidden_states, attention.qkv_proj_weight, attention.qkv_proj_bias)


def _rotate_mirror_operand(attention, positions, tensor, segment_tile_starts=None):
    from sglang.kernels.welm_kernels_npu.welm_rope import welmv4_inplace_rope_single_npu

    return welmv4_inplace_rope_single_npu(
        tensor.reshape(positions.numel(), -1),
        positions,
        attention.rotary_emb.cos_sin_cache,
        head_dim=attention.head_dim,
        rope_dim=attention.rotary_emb.rotary_dim,
        segment_tile_starts=segment_tile_starts,
    )


def prepare_mirror_query(attention, positions, hidden):
    q = _mirror_projection(attention, hidden)
    if attention.q_norm is not None:
        q = attention.q_norm(q.reshape(-1, attention.num_heads, attention.head_dim))[0]
    return _rotate_mirror_operand(attention, positions, q.contiguous())


def write_mirror_kv(attention, positions, raw_kv, draft_kv=None):
    k, v = raw_kv
    if attention.k_norm is not None:
        k = mmq_style_k_rms_norm(
            k.reshape(-1, attention.num_kv_heads, attention.head_dim).contiguous(),
            attention.k_norm.weight,
            attention.k_norm.eps,
        )
    backend = get_attn_backend()
    k = _rotate_mirror_operand(
        attention, positions, k, backend.forward_metadata.segment_tile_starts
    )
    if draft_kv is None:
        backend.write_welm_prefill_kv(attention.attn, k, v)
    else:
        # NextN uses its own cache with the target's physical SWA slots.
        backend._write_flash_kv(
            draft_kv, attention.attn, k, v, skip_negative_slots=True
        )


def _sharded_tail_indices(rows, tails, dummy):
    local = tails - get_parallel().attn_tp_rank * rows
    safe = local.clamp(0, rows - 1)
    drop = local != safe
    if dummy is not None:
        drop = drop | dummy
    return safe, drop


def select_sharded_residual(residual, tails, dummy=None, *, out=None):
    """Only the owner contributes this row to the first DP attention SUM."""
    safe, drop = _sharded_tail_indices(residual.shape[0], tails, dummy)
    return torch.index_select(residual, 0, safe, out=out).masked_fill_(drop[:, None], 0)


def gather_sharded_tail(hidden, residual, tails, dummy=None):
    # Each tail belongs to one contiguous RS shard. Restore only those rows
    # on every rank, with a single FP32 sum for gate and residual.
    safe, drop = _sharded_tail_indices(hidden.shape[0], tails, dummy)
    packed = torch.stack(
        (hidden.index_select(0, safe).float(), residual.index_select(0, safe).float())
    )
    packed.masked_fill_(drop[None, :, None], 0)
    return get_parallel().attn_tp_group.all_reduce(packed)


def prepare_prefill_tail(
    attention, hidden, residual, positions, batch, mirror_kv, *, plan, sharded, graph
):
    """Finish full-row work, then hand the tail to graph two or continue eagerly."""
    rows = positions.shape[0]
    q = None
    if attention.mirror_source is None:
        # Cutting at the last ordinary layer still requires full QKV. Keep
        # the local gate input since split AG packs chunks out of token order.
        qkv_input = hidden
        if sharded and (plan is None or not plan.gather_input):
            qkv_input = attn_tp_gather(hidden, owned=True)[:rows]
        (q, k, v, written), _ = attention.prepare_qkv(
            qkv_input, positions, batch, mirror_kv, tail=None, plan=plan
        )
        if not written:
            get_attn_backend().write_welm_prefill_kv(attention.attn, k, v)
        # Fused QKV returns [T, Hq], standalone RoPE returns [T, Nq, D].
        q = q.view(rows, -1)
    elif sharded:
        hidden = attn_tp_gather(hidden, owned=True)[:rows]
        residual = attn_tp_gather(residual, owned=True)[:rows]
        sharded = False

    if graph is not None:
        graph.finish_prompt(hidden, residual, positions, mirror_kv, q, sharded)
        return None

    # Keep full positions for consumers whose source produced raw KV.
    tails = batch.extend_seq_lens.cumsum(0) - 1
    if sharded:
        reduced = gather_sharded_tail(hidden, residual, tails)
        hidden = reduced[0].to(hidden.dtype)
        residual = reduced[1].to(residual.dtype)
    else:
        hidden = hidden[tails]
        residual = residual[tails]
    if q is not None:
        q = q.index_select(0, tails)
    return hidden, residual, tails, q


def _store_mirror_kv(attention, positions, mirror_kv, raw_kv):
    # NextN has no in-model consumer. Finish its write before the Prompt
    # graph can exit at prepare_prefill_tail, even on the unfused path.
    if attention.mtp_cache is None:
        mirror_kv[attention.layer_id] = raw_kv
    elif raw_kv is not None:
        draft, cache = attention.mtp_cache
        write_mirror_kv(draft, positions, raw_kv, cache)


def _forward_fallback_npu(
    attention: "WelmAttention",
    positions: torch.Tensor,
    hidden_states: torch.Tensor | Tuple[torch.Tensor, torch.Tensor],
    forward_batch: "ForwardBatch",
    mirror_kv,
    tail,
    mirror_input: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> QkvResult:
    if mirror_input is not None:
        k, v = mirror_input
        q = _mirror_projection(attention, hidden_states)
    elif attention.mirror_consumer is None:
        q, k, v = attention.qkv_proj(hidden_states)[0].split(
            [attention.q_size, attention.kv_size, attention.kv_size], -1
        )
    else:
        packed = _mirror_projection(attention, hidden_states)
        q, k, v, raw_k, raw_v = packed.split(
            [attention.q_size] + [attention.kv_size] * 4, -1
        )
        _store_mirror_kv(attention, positions, mirror_kv, (raw_k, raw_v))

    if attention.q_norm is not None:
        q = attention.q_norm(
            q.reshape(-1, attention.num_heads, attention.head_dim)
        )[0]
    q = q.contiguous()
    if attention.k_norm is not None:
        k = mmq_style_k_rms_norm(
            k.reshape(-1, attention.num_kv_heads, attention.head_dim).contiguous(),
            attention.k_norm.weight,
            attention.k_norm.eps,
        )
    forward_metadata = get_attn_backend().forward_metadata
    q, k = attention.rotary_emb.forward_npu(
        positions,
        q,
        k,
        last_index=tail,
        positions_are_contiguous=forward_batch.batch_size == 1
        and forward_batch.forward_mode.is_extend_without_speculative()
        and positions.numel() == forward_metadata.real_tokens
        and forward_metadata.schedule_buffers is None,
        segment_tile_starts=forward_metadata.segment_tile_starts,
    )
    return q, k, v, False


def _forward_static_decode_npu(
    attention: "WelmAttention",
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    forward_batch: "ForwardBatch",
    mirror_kv,
    tail,
) -> QkvResult:
    num_tokens = hidden_states.shape[0]
    has_mirror = attention.mirror_consumer is not None
    weight = (
        attention.qkv_proj_weight if has_mirror else attention.qkv_proj.weight
    ).data
    expected_weight_shape = (
        attention.q_size + (4 if has_mirror else 2) * attention.kv_size,
        2048,
    )
    k_cache, v_cache, slot_mapping = _get_kv_cache_and_slots(attention, forward_batch)
    if (
        weight.shape != expected_weight_shape
        or (has_mirror and attention.qkv_proj_bias is not None)
        or not _static_decode_abi_supported(hidden_states, positions, slot_mapping)
    ):
        return _forward_fallback_npu(
            attention, positions, hidden_states, forward_batch, mirror_kv, tail
        )

    gamma = attention.k_norm.weight.data.view(1, attention.head_dim)
    cos_sin_cache = attention.rotary_emb.cos_sin_cache
    # A TP1 physical slot contains both KV heads, never two token slots.
    k_cache = k_cache.view(-1, attention.kv_size)
    v_cache = v_cache.view(-1, attention.kv_size)
    program = _get_welm_fused_qkv_decode_program(
        hidden_states.device,
        attention.fused_qkv_attn_tp_size,
        num_tokens,
        has_mirror,
        k_cache.shape[0],
        cos_sin_cache.shape[0],
    )
    if program is None:
        return _forward_fallback_npu(
            attention, positions, hidden_states, forward_batch, mirror_kv, tail
        )

    q = hidden_states.new_empty((num_tokens, attention.q_size))
    k = hidden_states.new_empty((num_tokens, attention.kv_size))
    v = hidden_states.new_empty((num_tokens, attention.kv_size))
    mirror_rows = num_tokens if has_mirror else 1
    raw_k = hidden_states.new_empty((mirror_rows, attention.kv_size))
    raw_v = hidden_states.new_empty((mirror_rows, attention.kv_size))
    program(
        hidden_states,
        weight,
        gamma,
        positions.to(torch.int64),
        cos_sin_cache,
        slot_mapping.to(torch.int64),
        q,
        k,
        v,
        raw_k,
        raw_v,
        k_cache,
        v_cache,
        float(attention.k_norm.eps),
    )
    if has_mirror:
        _store_mirror_kv(attention, positions, mirror_kv, (raw_k, raw_v))
    return q, k, v, True


def _forward_mirror_decode_npu(
    attention: "WelmAttention",
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    forward_batch: "ForwardBatch",
    mirror_kv,
    tail,
    mirror_input: Tuple[torch.Tensor, torch.Tensor],
) -> QkvResult:
    raw_k, raw_v = mirror_input
    num_tokens = hidden_states.shape[0]
    weight = attention.qkv_proj_weight.data
    k_cache, v_cache, slot_mapping = _get_kv_cache_and_slots(attention, forward_batch)
    # Fused sources produce packed rows; unfused sources produce split views.
    # Specialize their actual row strides without copying either form.
    if (
        weight.shape != (attention.q_size, 2048)
        or not _static_decode_abi_supported(hidden_states, positions, slot_mapping)
        or any(
            tensor.shape != (num_tokens, attention.kv_size)
            or tensor.dtype != torch.bfloat16
            or tensor.device != hidden_states.device
            or tensor.stride(-1) != 1
            or tensor.stride(0) < attention.kv_size
            or torch_npu.get_npu_format(tensor) != 2
            for tensor in mirror_input
        )
    ):
        return _forward_fallback_npu(
            attention,
            positions,
            hidden_states,
            forward_batch,
            mirror_kv,
            tail,
            mirror_input,
        )

    gamma = attention.k_norm.weight.data.view(1, attention.head_dim)
    cos_sin_cache = attention.rotary_emb.cos_sin_cache
    k_cache = k_cache.view(-1, attention.kv_size)
    v_cache = v_cache.view(-1, attention.kv_size)
    program = _get_welm_fused_qkv_decode_program(
        hidden_states.device,
        attention.fused_qkv_attn_tp_size,
        num_tokens,
        False,
        k_cache.shape[0],
        cos_sin_cache.shape[0],
        mirror_input_strides=(tuple(raw_k.stride()), tuple(raw_v.stride())),
    )
    if program is None:
        return _forward_fallback_npu(
            attention,
            positions,
            hidden_states,
            forward_batch,
            mirror_kv,
            tail,
            mirror_input,
        )

    q = hidden_states.new_empty((num_tokens, attention.q_size))
    k = hidden_states.new_empty((num_tokens, attention.kv_size))
    v = hidden_states.new_empty((num_tokens, attention.kv_size))
    program(
        hidden_states,
        weight,
        gamma,
        positions.to(torch.int64),
        cos_sin_cache,
        slot_mapping.to(torch.int64),
        q,
        k,
        v,
        raw_k,
        raw_v,
        k_cache,
        v_cache,
        float(attention.k_norm.eps),
    )
    return q, k, v, True


def _mirror_write_target(source, batch, rows):
    if source.mirror_kv_target is None:
        return None
    layer, norm, draft_kv = source.mirror_kv_target
    # Ordinary consumers need raw K/V outside trimmed prefill. NextN always
    # reads its own cache, including for the full verification window.
    if draft_kv is None and (
        not batch.forward_mode.is_extend_without_speculative()
        or not batch.welm_row_metadata.can_trim
    ):
        return None
    buffers = get_attn_backend().get_fused_kv_write_buffers(
        layer, batch, kv_layer=draft_kv
    )
    if buffers is None:
        return None
    k, v, slots = buffers
    if slots.shape != (rows,) or k.dtype != torch.bfloat16:
        return None
    return (
        k.view(-1, source.head_dim),
        v.view(-1, source.head_dim),
        norm.weight.data.view(1, source.head_dim),
        slots.to(torch.int64),
    )


def _run_fused_qkv(attention, positions, hidden, batch, mirror_kv, buffers, plan=None):
    """Share the full-size outputs and KV addresses across all input layouts."""
    num_tokens = positions.shape[0]
    k_cache, v_cache, slots = buffers
    k_cache = k_cache.view(-1, attention.head_dim)
    v_cache = v_cache.view(-1, attention.head_dim)
    if attention.is_mx:
        has_mirror = getattr(attention, "_kv_mirror_mxfp8_source_projection", False)
        # Undo the loader's transpose views without copying the weights.
        weights = (
            attention.qkv_proj.weight.data.transpose(0, 1).view(torch.int8),
            attention.qkv_proj.weight_scale_inv.data.transpose(0, 1).view(torch.int8),
        )
    else:
        has_mirror = attention.mirror_consumer is not None
        weight = attention.qkv_proj_weight if has_mirror else attention.qkv_proj.weight
        weights = (weight.data,)

    target = _mirror_write_target(attention, batch, num_tokens) if has_mirror else None
    positions_contiguous = False
    if batch.forward_mode in (ForwardMode.EXTEND, ForwardMode.MIXED):
        if plan is None or plan.rows == get_attn_backend().forward_metadata.real_tokens:
            positions_contiguous = _contiguous_positions(attention, batch, num_tokens)
    cos_sin_cache = attention.rotary_emb.cos_sin_cache
    program_args = (
        hidden.device,
        attention.is_mx,
        weights[0].shape[0],
        k_cache.shape[0],
        cos_sin_cache.shape[0],
        target[0].shape[0] if target is not None else 0,
    )
    slices = plan.ag_slices if plan is not None else ()
    if slices:
        # A partial last tile must not bulk-load RoPE past its rank's end.
        # Resolve both AOT variants before any collective is in flight.
        programs = [
            _get_welm_fused_qkv_program(
                *program_args,
                positions_contiguous and (end - start) % 256 == 0,
                rank_chunk=True,
            )
            for start, end in slices
        ]
    else:
        program = _get_welm_fused_qkv_program(*program_args, positions_contiguous)

    q = hidden.new_empty((num_tokens, attention.q_size))
    k = hidden.new_empty((num_tokens, attention.kv_size))
    v = hidden.new_empty((num_tokens, attention.kv_size))
    gamma = attention.k_norm.weight.data.view(1, attention.head_dim)
    slots = slots.to(torch.int64)
    if target is not None:
        mirror_k, mirror_v, mirror_gamma, mirror_slots = target
    else:
        mirror_rows = num_tokens if has_mirror else 1
        mirror_k = hidden.new_empty((mirror_rows, attention.kv_size))
        mirror_v = hidden.new_empty((mirror_rows, attention.kv_size))
        # The non-writing specializations compile out both extra inputs.
        mirror_gamma, mirror_slots = gamma, slots
    args = (
        *weights,
        gamma,
        positions.to(torch.int64),
        cos_sin_cache,
        slots,
        q,
        k,
        v,
        mirror_k,
        mirror_v,
        k_cache,
        v_cache,
        mirror_gamma,
        mirror_slots,
        float(attention.k_norm.eps),
    )
    gate_input = None
    if plan is None:
        if attention.is_mx:
            qx, scale = torch.ops.npu.npu_dynamic_mx_quant(
                hidden, dst_type=torch.float8_e4m3fn
            )
            program(qx.view(torch.int8), scale.view(torch.int8), *args)
        else:
            program(hidden, *args)
    else:
        inputs, gate_input = gather_qkv_inputs(plan, hidden)
        if slices:
            for (start, end), run, chunk in zip(slices, programs, inputs):
                if attention.is_mx:
                    chunk = (chunk[0].view(torch.int8), chunk[1].view(torch.int8))
                run(*chunk, *args, hidden.shape[0], end - start, start)
        else:
            qx, scale = next(inputs)
            program(
                qx[:num_tokens].view(torch.int8),
                scale[:num_tokens].view(torch.int8),
                *args,
            )
    if has_mirror:
        # None marks a completed cache write for this pair only.
        raw_kv = (mirror_k, mirror_v) if target is None else None
        _store_mirror_kv(attention, positions, mirror_kv, raw_kv)
    return (q, k, v, True), gate_input


def _forward_dynamic_npu(
    attention,
    positions,
    hidden_states,
    forward_batch,
    mirror_kv,
    tail,
) -> QkvResult:
    buffers = _get_kv_cache_and_slots(attention, forward_batch)
    if not _dynamic_abi_supported(hidden_states, positions, buffers[2]):
        return _forward_fallback_npu(
            attention, positions, hidden_states, forward_batch, mirror_kv, tail
        )
    result, _ = _run_fused_qkv(
        attention, positions, hidden_states, forward_batch, mirror_kv, buffers
    )
    return result


def _forward_decode_npu(
    attention: "WelmAttention",
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    forward_batch: "ForwardBatch",
    mirror_kv,
    tail,
) -> QkvResult:
    tp = attention.fused_qkv_attn_tp_size
    if hidden_states.shape[0] == 0 or not _fused_qkv_supported(
        attention, hidden_states
    ):
        return _forward_fallback_npu(
            attention, positions, hidden_states, forward_batch, mirror_kv, tail
        )
    if attention.is_mx:
        if tp != 4:
            return _forward_fallback_npu(
                attention, positions, hidden_states, forward_batch, mirror_kv, tail
            )
    elif tp in (1, 2):
        if not _static_decode_supported(attention):
            return _forward_fallback_npu(
                attention, positions, hidden_states, forward_batch, mirror_kv, tail
            )
        return _forward_static_decode_npu(
            attention, positions, hidden_states, forward_batch, mirror_kv, tail
        )
    return _forward_dynamic_npu(
        attention,
        positions,
        hidden_states,
        forward_batch,
        mirror_kv,
        tail,
    )


def _forward_mirror_npu(
    attention: "WelmAttention",
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    forward_batch: "ForwardBatch",
    mirror_kv,
    tail,
) -> QkvResult:
    mirror_input = mirror_kv.pop(attention.mirror_source)
    if (
        hidden_states.shape[0] == 0
        or forward_batch.forward_mode
        not in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY)
        or attention.is_mx
        or not _fused_qkv_supported(attention, hidden_states)
        or not _static_decode_supported(attention)
        or attention.qkv_proj_bias is not None
    ):
        return _forward_fallback_npu(
            attention,
            positions,
            hidden_states,
            forward_batch,
            mirror_kv,
            tail,
            mirror_input,
        )
    return _forward_mirror_decode_npu(
        attention,
        positions,
        hidden_states,
        forward_batch,
        mirror_kv,
        tail,
        mirror_input,
    )


def _can_fuse_prefill(attention, hidden, batch):
    return (
        hidden.shape[0] > 0
        and attention.fused_qkv_attn_tp_size == 4
        and not get_parallel().attn_dp_enabled
        and batch.forward_mode in (ForwardMode.EXTEND, ForwardMode.MIXED)
        and _fused_qkv_supported(attention, hidden)
    )


def _contiguous_positions(attention, batch, rows):
    # EP padding may extrapolate past the RoPE table. Graph replay can also
    # change request boundaries without changing the captured bucket.
    return (
        batch.forward_mode == ForwardMode.EXTEND
        and batch.batch_size == 1
        and get_attn_backend().forward_metadata.schedule_buffers is None
        and batch.extend_prefix_lens_cpu[0] + rows
        <= attention.rotary_emb.cos_sin_cache.shape[0]
    )


def prepare_prefill_qkv_overlap(
    attention, positions, hidden, batch, mirror_kv, plan: PrefillOverlapPlan
) -> Tuple[QkvResult, GateInput]:
    if _can_fuse_prefill(attention, hidden, batch):
        buffers = _get_kv_cache_and_slots(attention, batch)
        # Slots and positions index the complete output, not the local input.
        if _dynamic_abi_supported(hidden, positions, buffers[2], plan.rows):
            return _run_fused_qkv(
                attention, positions, hidden, batch, mirror_kv, buffers, plan
            )

    # Choose the fallback before submitting any chunks. ModelSlim accepts
    # prequantized input for both the ordinary and the packed Source projection.
    if attention.is_mx:
        if plan.ag_slices:
            plan = plan._replace(ag_slices=())
        inputs, gate_input = gather_qkv_inputs(plan, hidden)
        qx, scale = next(inputs)
        projection_input = (qx[: plan.rows], scale[: plan.rows])
    else:
        projection_input = attn_tp_gather(hidden, owned=True)[: plan.rows]
        gate_input = GateInput(projection_input)
    result = _forward_fallback_npu(
        attention, positions, projection_input, batch, mirror_kv, None
    )
    return result, gate_input


def _forward_prefill_npu(
    attention: "WelmAttention",
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    forward_batch: "ForwardBatch",
    mirror_kv,
    tail,
) -> QkvResult:
    if not _can_fuse_prefill(attention, hidden_states, forward_batch):
        return _forward_fallback_npu(
            attention, positions, hidden_states, forward_batch, mirror_kv, tail
        )
    return _forward_dynamic_npu(
        attention,
        positions,
        hidden_states,
        forward_batch,
        mirror_kv,
        tail,
    )


def forward_gqa_prepare_npu(
    attention: "WelmAttention",
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    forward_batch: "ForwardBatch",
    mirror_kv,
    tail,
) -> QkvResult:
    """Return Q/K/V and whether the fused program already wrote KV cache."""
    if attention.mirror_source is not None:
        return _forward_mirror_npu(
            attention, positions, hidden_states, forward_batch, mirror_kv, tail
        )
    # A top-1 verification chain supplies one position and one physical
    # write slot per row, just like a flattened decode batch.
    if forward_batch.forward_mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
        return _forward_decode_npu(
            attention, positions, hidden_states, forward_batch, mirror_kv, tail
        )
    return _forward_prefill_npu(
        attention, positions, hidden_states, forward_batch, mirror_kv, tail
    )
