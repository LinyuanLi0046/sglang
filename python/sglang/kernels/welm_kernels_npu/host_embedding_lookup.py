# SPDX-License-Identifier: Apache-2.0
"""BF16 row lookup from an owned, host-mapped NPU allocation."""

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


def host_embedding_lookup(input_ids, weight_address, output, invalid_rows=None):
    """Read local BF16 rows into a preallocated vocab-parallel output."""
    ids = input_ids.reshape(-1).contiguous()
    mask = None if invalid_rows is None else invalid_rows.reshape(-1).contiguous()
    rows = ids.numel()
    width = output.shape[-1]
    _host_embedding_lookup_kernel[(min(rows, 65535),)](
        weight_address,
        ids,
        mask,
        output,
        ROWS=rows,
        WIDTH=width,
        HAS_INVALID_ROWS=mask is not None,
        BLOCK_D=triton.next_power_of_2(width),
    )
