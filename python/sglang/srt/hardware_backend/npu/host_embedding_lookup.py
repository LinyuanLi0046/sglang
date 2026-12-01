# SPDX-License-Identifier: Apache-2.0
"""BF16 row lookup from an owned, host-mapped NPU allocation."""

import torch
import triton
import triton.language as tl


@triton.jit
def _host_embedding_lookup_kernel(
    weight_address,
    ids,
    invalid_rows,
    output,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    HAS_INVALID_ROWS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # Like SGLang's PLE gather, pass the mapped address as an integer: passing
    # the NPU alias as a Tensor invokes unsupported host-pointer inspection.
    weight = weight_address.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    columns = tl.arange(0, BLOCK_D)
    # Keep each host row scalar (the existing A5 int_to_ptr workaround).
    # The loop also handles prefill batches larger than Ascend's grid limit.
    for row in range(tl.program_id(0).to(tl.int64), ROWS, tl.num_programs(0)):
        index = tl.load(ids + row).to(tl.int64)
        owned = True
        if HAS_INVALID_ROWS:
            owned = ~tl.load(invalid_rows + row)
        index = tl.where(owned, index, 0)
        # As in vLLM-Ascend PLE, exclude shard misses from the host load itself.
        values = tl.load(
            weight + index * WIDTH + columns,
            mask=owned & (columns < WIDTH),
            other=0,
        )
        tl.store(output + row * WIDTH + columns, values, mask=columns < WIDTH)


def host_embedding_lookup(input_ids, allocation, embedding_dim, invalid_rows=None):
    """Gather local IDs; the caller retains vocab mapping and TP reduction.

    Called inside VocabParallelEmbedding's symmetric allocation context.
    The module owns ``allocation`` for the entire graph/replay lifetime.
    """
    output = torch.empty(
        (*input_ids.shape, embedding_dim),
        dtype=torch.bfloat16,
        device=input_ids.device,
    )
    rows = input_ids.numel()
    if rows == 0:
        return output
    ids = input_ids.reshape(-1).contiguous()
    mask = None if invalid_rows is None else invalid_rows.reshape(-1).contiguous()
    _host_embedding_lookup_kernel[(min(rows, 65535),)](
        allocation.dev_ptr,
        ids,
        mask,
        output,
        ROWS=rows,
        WIDTH=embedding_dim,
        HAS_INVALID_ROWS=mask is not None,
        BLOCK_D=triton.next_power_of_2(embedding_dim),
    )
    return output
