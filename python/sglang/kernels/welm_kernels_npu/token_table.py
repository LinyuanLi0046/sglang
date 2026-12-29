# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""WeLM Ascend writers for prefill history and sampled tokens."""

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.welm_kernels_npu.launch_utils import _welmv4_1d_grid


@triton.jit(
    do_not_specialize=["num_tokens", "num_token_tiles", "num_tasks"]
)
def _welmv4_token_table_ragged_update_kernel(
    token_table_ptr,
    tokens_ptr,
    row_indices_ptr,
    token_offsets_ptr,
    column_starts_ptr,
    req_lens_ptr,
    num_tokens,
    context_len: tl.constexpr,
    num_token_tiles,
    num_tasks,
    BLOCK_T: tl.constexpr,
):
    """Copy request-segmented tokens without materializing flat row/col ids."""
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
        row = tl.load(row_indices_ptr + req_idx).to(tl.int32)
        column_start = tl.load(column_starts_ptr + req_idx).to(tl.int32)
        token_indices = token_start + local_offsets
        columns = column_start + local_offsets
        mask = (
            (local_offsets.to(tl.float32) < req_len.to(tl.float32))
            & (token_indices.to(tl.float32) < num_tokens)
            & (columns.to(tl.float32) < context_len)
        )
        values = tl.load(tokens_ptr + token_indices, mask=mask, other=0)
        tl.store(token_table_ptr + row * context_len + columns, values, mask=mask)


@triton.jit(do_not_specialize=["batch_size", "num_tasks"])
def _welmv4_token_table_decode_update_kernel(
    token_table_ptr,
    next_token_ids_ptr,
    req_pool_indices_ptr,
    seq_lens_ptr,
    skip_mask_ptr,
    batch_size,
    context_len: tl.constexpr,
    num_tasks,
    HAS_SKIP_MASK: tl.constexpr,
    BLOCK_B: tl.constexpr,
    WIDTH: tl.constexpr,
):
    """Write a sampled token or a fixed-width verify chain per real request."""
    pid = tl.program_id(0)
    program_count = tl.num_programs(0)
    tasks_per_program = (num_tasks + program_count - 1) // program_count
    task_start = pid * tasks_per_program
    task_end = tl.minimum(task_start + tasks_per_program, num_tasks)
    base_offsets = tl.arange(0, BLOCK_B)

    for task_idx in range(task_start, task_end):
        tokens = task_idx * BLOCK_B + base_offsets
        req_indices = tokens // WIDTH
        real_mask = req_indices.to(tl.float32) < batch_size
        if HAS_SKIP_MASK:
            skip = tl.load(
                skip_mask_ptr + req_indices, mask=real_mask, other=1
            ).to(tl.int1)
        else:
            skip = tl.zeros((BLOCK_B,), dtype=tl.int1)
        rows = tl.load(
            req_pool_indices_ptr + req_indices, mask=real_mask, other=0
        ).to(tl.int32)
        columns = tl.load(
            seq_lens_ptr + req_indices, mask=real_mask, other=0
        ).to(tl.int32)
        columns += tokens - req_indices * WIDTH
        values = tl.load(next_token_ids_ptr + tokens, mask=real_mask, other=0)
        update_mask = (
            real_mask & (~skip) & (columns.to(tl.float32) < context_len)
        )
        tl.store(
            token_table_ptr + rows * context_len + columns,
            values,
            mask=update_mask,
        )


def welmv4_token_table_ragged_update_npu(
    token_table: torch.Tensor,
    tokens: torch.Tensor,
    row_indices: torch.Tensor,
    token_offsets: torch.Tensor,
    column_starts: torch.Tensor,
    req_lens: torch.Tensor,
    *,
    max_req_len: int,
    block_t: int = 256,
) -> None:
    """Update prefill request segments directly in the request token table."""
    num_tokens = tokens.numel()
    if num_tokens == 0:
        return
    num_token_tiles = triton.cdiv(max_req_len, block_t)
    num_tasks = req_lens.numel() * num_token_tiles
    _welmv4_token_table_ragged_update_kernel[
        _welmv4_1d_grid(num_tasks, tokens.device)
    ](
        token_table,
        tokens,
        row_indices,
        token_offsets,
        column_starts,
        req_lens,
        num_tokens,
        token_table.shape[1],
        num_token_tiles,
        num_tasks,
        BLOCK_T=block_t,
    )


def welmv4_token_table_decode_update_npu(
    token_table: torch.Tensor,
    next_token_ids: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    skip_mask: Optional[torch.Tensor],
    *,
    batch_size: int,
    block_b: int = 16,
    width: int = 1,
) -> None:
    """Update real request history before graph padding, without a token cast."""
    if batch_size == 0:
        return
    num_tasks = triton.cdiv(batch_size * width, block_b)
    # A compile-time flag removes the skip load for normal decode. Triton still
    # needs a pointer argument, so next_token_ids is an unused safe placeholder.
    skip_mask_ptr = next_token_ids if skip_mask is None else skip_mask
    _welmv4_token_table_decode_update_kernel[
        _welmv4_1d_grid(num_tasks, next_token_ids.device)
    ](
        token_table,
        next_token_ids,
        req_pool_indices,
        seq_lens,
        skip_mask_ptr,
        batch_size,
        token_table.shape[1],
        num_tasks,
        HAS_SKIP_MASK=skip_mask is not None,
        BLOCK_B=block_b,
        WIDTH=width,
    )
