"""Pack local Type1 expert counts into a fixed-size Type2 group list."""

import torch
import triton
import triton.language as tl

from sglang.srt.utils.custom_op import register_custom_op


@triton.jit
def _pack_local_ep_group_list_kernel(
    counts_ptr,
    packed_ptr,
    NUM_EXPERTS: tl.constexpr,
    COUNTS_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    expert = tl.arange(0, BLOCK_SIZE)
    valid = expert < NUM_EXPERTS
    counts = tl.load(counts_ptr + expert * COUNTS_STRIDE, mask=valid, other=0)
    nonempty = valid & (counts > 0)
    active = nonempty.to(tl.int32)
    prefix = tl.cumsum(active, axis=0)
    num_active = tl.sum(active, axis=0)
    # Each expert owns one distinct row. Both partitions retain local ID order.
    row = tl.where(nonempty, prefix - 1, num_active + expert - prefix)
    tl.store(packed_ptr + row * 2, expert.to(tl.int64), mask=valid)
    tl.store(packed_ptr + row * 2 + 1, counts, mask=valid)


def _pack_local_ep_group_list_fake(counts: torch.Tensor) -> torch.Tensor:
    if counts.ndim != 1 or counts.dtype != torch.int64:
        raise ValueError("local expert counts must be a one-dimensional int64 tensor")
    return counts.new_empty((counts.shape[0], 2))


@register_custom_op(fake_impl=_pack_local_ep_group_list_fake)
def pack_local_ep_group_list(counts: torch.Tensor) -> torch.Tensor:
    """Return contiguous int64 ``[E_local, 2]`` rows ``[local_id, count]``.

    Input is a device Type1 vector of nonnegative local expert counts. Nonzero
    groups come first, then zero groups, with ascending IDs in each partition.
    All rows, including zero groups, are rewritten by one device kernel on
    every call/replay. Tensor values never participate in host control flow.
    The registered fake implementation keeps the output shape fixed in compile
    regions; the caller can share this result between the two grouped matmuls.
    """
    packed = _pack_local_ep_group_list_fake(counts)
    num_experts = counts.shape[0]
    if num_experts:
        _pack_local_ep_group_list_kernel[(1,)](
            counts,
            packed,
            NUM_EXPERTS=num_experts,
            COUNTS_STRIDE=counts.stride(0),
            BLOCK_SIZE=triton.next_power_of_2(num_experts),
        )
    return packed
