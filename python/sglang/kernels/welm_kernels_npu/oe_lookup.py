# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""WeLM BF16 four-table OE lookup on device or host-mapped weights."""

from typing import Sequence

import torch
import triton
import triton.language as tl

from sglang.kernels.welm_kernels_npu.launch_utils import (
    _welmv4_1d_grid,
    _welmv4_vector_core_count,
)

_WELMV4_OE_HASH_MULTIPLIER = 2654435761
_WELMV4_OE_BRANCHES = 4


@triton.jit
def _welmv4_u32_remainder(value, divisor: tl.constexpr):
    """Exact uint32 remainder supported efficiently by Triton Ascend."""
    quotient = value // divisor
    return value - quotient * divisor


@triton.jit(
    do_not_specialize=["num_tokens", "out_stride", "num_token_tiles", "num_tasks"]
)
def _welmv4_oe_hash_prefill_4way_kernel(
    input_ids_ptr,
    token_table_ptr,
    req_rows_ptr,
    token_offsets_ptr,
    req_lens_ptr,
    column_starts_ptr,
    hashed_out_ptr,
    num_tokens,
    out_stride,
    context_len: tl.constexpr,
    num_token_tiles,
    num_tasks,
    VOCAB_SIZE: tl.constexpr,
    OE_V0: tl.constexpr,
    OE_V1: tl.constexpr,
    OE_V2: tl.constexpr,
    OE_V3: tl.constexpr,
    HASH_MUL: tl.constexpr,
    BLOCK_T: tl.constexpr,
    COLUMN_SHIFT: tl.constexpr,
):
    """Fuse request mapping, history gather, pack, hash and four mods."""
    pid = tl.program_id(0)
    program_count = tl.num_programs(0)
    tasks_per_program = (num_tasks + program_count - 1) // program_count
    task_start = pid * tasks_per_program
    task_end = tl.minimum(task_start + tasks_per_program, num_tasks)
    base_offsets = tl.arange(0, BLOCK_T)

    for task_idx in range(task_start, task_end):
        req_idx = task_idx // num_token_tiles
        tile_idx = task_idx - req_idx * num_token_tiles
        local_offsets = tile_idx * BLOCK_T + base_offsets

        req_len = tl.load(req_lens_ptr + req_idx).to(tl.int32)
        token_start = tl.load(token_offsets_ptr + req_idx).to(tl.int32)
        request_row = tl.load(req_rows_ptr + req_idx).to(tl.int32)
        column_start = tl.load(column_starts_ptr + req_idx).to(tl.int32)

        flat_indices = token_start + local_offsets
        token_mask = (local_offsets.to(tl.float32) < req_len.to(tl.float32)) & (
            flat_indices.to(tl.float32) < num_tokens
        )
        logical_positions = column_start + COLUMN_SHIFT + local_offsets
        current = tl.load(input_ids_ptr + flat_indices, mask=token_mask, other=0).to(
            tl.uint32
        )

        # Current-chunk history is contiguous in input_ids. Only the first two
        # boundary tokens need an indexed request-token-table read.
        local_offsets_fp32 = local_offsets.to(tl.float32)
        logical_positions_fp32 = logical_positions.to(tl.float32)
        prev1_from_chunk_mask = token_mask & (local_offsets_fp32 >= 1.0)
        prev1_from_table_mask = (
            token_mask & (local_offsets_fp32 < 1.0) & (logical_positions_fp32 >= 1.0)
        )
        prev1_from_chunk = tl.load(
            input_ids_ptr + flat_indices - 1,
            mask=prev1_from_chunk_mask,
            other=0,
        ).to(tl.uint32)
        prev1_from_table = tl.load(
            token_table_ptr + request_row * context_len + logical_positions - 1,
            mask=prev1_from_table_mask,
            other=0,
        ).to(tl.uint32)
        previous1 = prev1_from_chunk + prev1_from_table

        prev2_from_chunk_mask = token_mask & (local_offsets_fp32 >= 2.0)
        prev2_from_table_mask = (
            token_mask & (local_offsets_fp32 < 2.0) & (logical_positions_fp32 >= 2.0)
        )
        prev2_from_chunk = tl.load(
            input_ids_ptr + flat_indices - 2,
            mask=prev2_from_chunk_mask,
            other=0,
        ).to(tl.uint32)
        prev2_from_table = tl.load(
            token_table_ptr + request_row * context_len + logical_positions - 2,
            mask=prev2_from_table_mask,
            other=0,
        ).to(tl.uint32)
        previous2 = prev2_from_chunk + prev2_from_table

        packed2 = current + previous1 * VOCAB_SIZE
        packed3 = packed2 + previous2 * VOCAB_SIZE * VOCAB_SIZE
        hash2 = (packed2 * HASH_MUL).to(tl.uint32)
        hash3 = (packed3 * HASH_MUL).to(tl.uint32)

        tl.store(
            hashed_out_ptr + flat_indices,
            _welmv4_u32_remainder(hash2, OE_V0).to(tl.int32),
            mask=token_mask,
        )
        tl.store(
            hashed_out_ptr + out_stride + flat_indices,
            _welmv4_u32_remainder(hash2, OE_V1).to(tl.int32),
            mask=token_mask,
        )
        tl.store(
            hashed_out_ptr + 2 * out_stride + flat_indices,
            _welmv4_u32_remainder(hash3, OE_V2).to(tl.int32),
            mask=token_mask,
        )
        tl.store(
            hashed_out_ptr + 3 * out_stride + flat_indices,
            _welmv4_u32_remainder(hash3, OE_V3).to(tl.int32),
            mask=token_mask,
        )


def _validate_welmv4_oe_vocab_sizes(
    oe_vocab_sizes: Sequence[int],
) -> tuple[int, int, int, int]:
    values = tuple(int(v) for v in oe_vocab_sizes)
    if len(values) != _WELMV4_OE_BRANCHES or any(v <= 0 for v in values):
        raise ValueError("oe_vocab_sizes must contain four positive integers")
    if any(v > (1 << 31) for v in values):
        raise ValueError("int32 OE hash output requires every vocab size <= 2^31")
    return values


def welmv4_oe_hash_prefill_4way_npu(
    input_ids: torch.Tensor,
    token_table: torch.Tensor,
    req_pool_indices: torch.Tensor,
    token_offsets: torch.Tensor,
    req_lens: torch.Tensor,
    column_starts: torch.Tensor,
    *,
    max_req_len: int,
    vocab_size: int,
    oe_vocab_sizes: Sequence[int],
    block_t: int = 512,
    output_dtype: torch.dtype = torch.int32,
    output: torch.Tensor | None = None,
    column_shift: int = 0,
) -> torch.Tensor:
    """Return [4, num_tokens] IDs; dtype selection does not change hash arithmetic."""
    oe_v0, oe_v1, oe_v2, oe_v3 = _validate_welmv4_oe_vocab_sizes(oe_vocab_sizes)
    num_tokens = input_ids.numel()
    if output is None:
        output = torch.empty(
            (_WELMV4_OE_BRANCHES, num_tokens),
            dtype=output_dtype,
            device=input_ids.device,
        )
    if num_tokens == 0:
        return output
    num_token_tiles = triton.cdiv(max_req_len, block_t)
    num_tasks = req_lens.numel() * num_token_tiles
    _welmv4_oe_hash_prefill_4way_kernel[_welmv4_1d_grid(num_tasks, input_ids.device)](
        input_ids,
        token_table,
        req_pool_indices,
        token_offsets,
        req_lens,
        column_starts,
        output,
        num_tokens,
        output.stride(0),
        token_table.shape[1],
        num_token_tiles,
        num_tasks,
        VOCAB_SIZE=int(vocab_size),
        OE_V0=oe_v0,
        OE_V1=oe_v1,
        OE_V2=oe_v2,
        OE_V3=oe_v3,
        HASH_MUL=_WELMV4_OE_HASH_MULTIPLIER,
        BLOCK_T=block_t,
        COLUMN_SHIFT=column_shift,
    )
    return output


@triton.jit
def _welm_oe_previous(
    history,
    explicit,
    row,
    position,
    history_base,
    mask,
    DIST: tl.constexpr,
):
    # Draft proposals are not in the request table. Never use a rejected
    # suffix in place of the current bonus or proposal.
    if explicit is not None:
        return tl.load(explicit + row, mask=mask, other=0).to(tl.uint32)
    return tl.load(
        history + history_base - DIST,
        mask=mask & (position >= DIST),
        other=0,
    ).to(tl.uint32)


@triton.jit
def _welm_oe_lookup_kernel(
    ids,
    tokens,
    history,
    requests,
    columns,
    prev1,
    prev2,
    accept_lens,
    weight0,
    weight1,
    weight2,
    weight3,
    output,
    ROWS: tl.constexpr,
    CONTEXT: tl.constexpr,
    IDS_STRIDE_0: tl.constexpr,
    IDS_STRIDE_1: tl.constexpr,
    VOCAB: tl.constexpr,
    OE_VOCABS: tl.constexpr,
    SHARDS: tl.constexpr,
    FUSE_HASH: tl.constexpr,
    WIDTH: tl.constexpr,
    COLUMN_SHIFT: tl.constexpr,
    HOST_MAPPED: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    if HOST_MAPPED:
        weight0 = weight0.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
        weight1 = weight1.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
        weight2 = weight2.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
        weight3 = weight3.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    row_tiles: tl.constexpr = triton.cdiv(ROWS, BLOCK_R)
    tasks: tl.constexpr = 4 * row_tiles
    # Balanced contiguous ranges keep every launched core busy even when the
    # task count is only slightly larger than the device's AIV count.
    start = tl.program_id(0) * tasks // tl.num_programs(0)
    end = (tl.program_id(0) + 1) * tasks // tl.num_programs(0)
    features = tl.arange(0, 512)
    for task in range(start, end):
        task_branch = task // row_tiles
        if HOST_MAPPED:
            # Keep the row scalar: even arange(0, 1) makes the weight load a
            # 2-D indirect gather over an int-derived pointer on Ascend A5.
            logical_row = task - task_branch * row_tiles
        else:
            logical_row = (task - task_branch * row_tiles) * BLOCK_R + tl.arange(
                0, BLOCK_R
            )
        row_mask = logical_row < ROWS
        row = logical_row
        if FUSE_HASH:
            request = row // WIDTH
            offset = row - request * WIDTH
            history_row = tl.load(requests + request, mask=row_mask, other=0)
            column = tl.load(columns + request, mask=row_mask, other=0).to(tl.int32)
            position = column + COLUMN_SHIFT + offset
            if accept_lens is not None:
                position += tl.load(accept_lens + request, mask=row_mask, other=0).to(
                    tl.int32
                )
            history_base = history_row.to(tl.int64) * CONTEXT + position
            current = tl.load(tokens + row, mask=row_mask, other=0).to(tl.uint32)
            previous1 = _welm_oe_previous(
                history, prev1, row, position, history_base, row_mask, 1
            )
            packed2 = current + previous1 * VOCAB

        # A branch owns contiguous 512-element rows. Keep the four branches
        # parallel at small BS instead of serializing all four table reads.
        # Explicitly unwrap constexpr tuple arguments for older Triton frontends.
        for branch in tl.static_range(4):
            if task_branch == branch:
                if FUSE_HASH:
                    if branch >= 2:
                        previous2 = _welm_oe_previous(
                            history, prev2, row, position, history_base, row_mask, 2
                        )
                        packed = packed2 + previous2 * VOCAB * VOCAB
                    else:
                        packed = packed2
                    hashed = (packed * 2654435761).to(tl.uint32)
                    index = _welmv4_u32_remainder(hashed, OE_VOCABS.value[branch]).to(
                        tl.int32
                    )
                else:
                    index = tl.load(
                        ids + branch * IDS_STRIDE_0 + row * IDS_STRIDE_1,
                        mask=row_mask,
                        other=0,
                    )
                org_start = SHARDS.value[branch][0]
                org_end = SHARDS.value[branch][1]
                padding = SHARDS.value[branch][2]
                added_start = SHARDS.value[branch][3]
                added_end = SHARDS.value[branch][4]
                original = (index >= org_start) & (index < org_end)
                added = (index >= added_start) & (index < added_end)
                local = tl.where(
                    original,
                    index - org_start,
                    index - added_start + org_end - org_start + padding,
                )
                valid = row_mask & (original | added)
                # OE tables can exceed the signed 32-bit element-offset range.
                table = (weight0, weight1, weight2, weight3)[branch]
                if HOST_MAPPED:
                    row_ptr = table + local.to(tl.int64) * 512
                    value = tl.load(row_ptr + features, mask=valid, other=0)
                    tl.store(
                        output + row * 2048 + branch * 512 + features,
                        value,
                        mask=row_mask,
                    )
                else:
                    address = local.to(tl.int64)[:, None] * 512 + features[None, :]
                    value = tl.load(table + address, mask=valid[:, None], other=0)
                    tl.store(
                        output + row[:, None] * 2048 + branch * 512 + features[None, :],
                        value,
                        mask=row_mask[:, None],
                    )


def _launch_lookup(
    ids,
    tables,
    shards,
    output,
    *,
    tokens=None,
    history=None,
    requests=None,
    columns=None,
    width=1,
    column_shift=0,
    predecessors=(None, None),
    accept_lens=None,
    vocab_size=0,
    oe_vocab_sizes=(1, 1, 1, 1),
    block_rows=None,
):
    rows = output.shape[0]
    if rows == 0:
        return output
    cores = _welmv4_vector_core_count(output.device)
    # WeLM creates all four OE tables with the same host-offload setting.
    host_mapped = isinstance(tables[0], int)
    if host_mapped:
        # Scalar row addressing avoids the A5 int_to_ptr + indirect-load path.
        block_rows = 1
    elif block_rows is None:
        # At most 8 KiB of BF16 payload per tile, with extra room for the
        # gather addresses/masks in UB. Small BS keeps one row per branch/task.
        block_rows = min(
            8, triton.next_power_of_2(max(1, triton.cdiv(4 * rows, cores)))
        )
    tasks = 4 * triton.cdiv(rows, block_rows)
    _welm_oe_lookup_kernel[(min(tasks, cores),)](
        ids,
        tokens,
        history,
        requests,
        columns,
        *predecessors,
        accept_lens,
        *tables,
        output,
        ROWS=rows,
        IDS_STRIDE_0=0 if ids is None else ids.stride(0),
        IDS_STRIDE_1=0 if ids is None else ids.stride(1),
        CONTEXT=0 if history is None else history.shape[1],
        VOCAB=int(vocab_size),
        OE_VOCABS=tuple(oe_vocab_sizes),
        SHARDS=tuple(tuple(s) for s in shards),
        FUSE_HASH=tokens is not None,
        WIDTH=width,
        COLUMN_SHIFT=column_shift,
        HOST_MAPPED=host_mapped,
        BLOCK_R=block_rows,
    )
    return output


def welm_oe_lookup_npu(ids, tables, shards, output, *, block_rows=None):
    """Write local [T,2048] BF16 rows; caller owns allocation and TP reduction."""
    return _launch_lookup(ids, tables, shards, output, block_rows=block_rows)


def welm_oe_hash_lookup_npu(
    tokens,
    history,
    requests,
    columns,
    tables,
    shards,
    output,
    *,
    vocab_size,
    oe_vocab_sizes,
    block_rows=None,
    width=1,
    column_shift=0,
    predecessors=(None, None),
    accept_lens=None,
):
    """Fuse decode or fixed-width MTP chain hashing with the four OE lookups."""
    vocab_sizes = _validate_welmv4_oe_vocab_sizes(oe_vocab_sizes)
    if tokens.numel() != requests.numel() * width:
        raise ValueError("fused OE lookup requires a fixed token count per request")
    return _launch_lookup(
        None,
        tables,
        shards,
        output,
        tokens=tokens,
        history=history,
        requests=requests,
        columns=columns,
        width=width,
        column_shift=column_shift,
        predecessors=predecessors,
        accept_lens=accept_lens,
        vocab_size=vocab_size,
        oe_vocab_sizes=vocab_sizes,
        block_rows=block_rows,
    )
