# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""WeLM BF16 four-table OE lookup on device or host-mapped weights."""

import triton
import triton.language as tl

from sglang.kernels.welm_kernels_npu.ops import (
    _validate_welmv4_oe_vocab_sizes,
    _welmv4_u32_remainder,
    _welmv4_vector_core_count,
)


@triton.jit
def _welm_oe_lookup_kernel(
    ids,
    tokens,
    history,
    requests,
    columns,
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
            history_row = tl.load(requests + row, mask=row_mask, other=0)
            position = tl.load(columns + row, mask=row_mask, other=0).to(tl.int32)
            history_base = history_row.to(tl.int64) * CONTEXT + position
            current = tl.load(tokens + row, mask=row_mask, other=0).to(tl.uint32)
            previous1 = tl.load(
                history + history_base - 1, mask=row_mask & (position >= 1), other=0
            ).to(tl.uint32)
            packed2 = current + previous1 * VOCAB

        # A branch owns contiguous 512-element rows. Keep the four branches
        # parallel at small BS instead of serializing all four table reads.
        # Explicitly unwrap constexpr tuple arguments for older Triton frontends.
        for branch in tl.static_range(4):
            if task_branch == branch:
                if FUSE_HASH:
                    if branch >= 2:
                        previous2 = tl.load(
                            history + history_base - 2,
                            mask=row_mask & (position >= 2),
                            other=0,
                        ).to(tl.uint32)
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
):
    """Hash the current decode token and its committed history with uint32 wraparound."""
    vocab_sizes = _validate_welmv4_oe_vocab_sizes(oe_vocab_sizes)
    if tokens.numel() != requests.numel():
        raise ValueError("fused OE lookup requires one decode token per request")
    return _launch_lookup(
        None,
        tables,
        shards,
        output,
        tokens=tokens,
        history=history,
        requests=requests,
        columns=columns,
        vocab_size=vocab_size,
        oe_vocab_sizes=vocab_sizes,
        block_rows=block_rows,
    )
