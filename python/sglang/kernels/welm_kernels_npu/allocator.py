import triton
import triton.language as tl

NPU_ALLOC_EXTEND_MAX_BATCH_SIZE = 128
NPU_ALLOC_EXTEND_BLOCK_SIZE = 2048


@triton.jit(
    do_not_specialize=[
        "pre_lens_ptr",
        "seq_lens_ptr",
        "last_loc_ptr",
        "free_page_ptr",
        "out_indices_ptr",
        "num_new_pages_item",
    ]
)
def alloc_extend_kernel_npu(
    pre_lens_ptr,
    seq_lens_ptr,
    last_loc_ptr,
    free_page_ptr,
    out_indices_ptr,
    num_new_pages_item,
    MAX_BATCH_SIZE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Allocate arbitrary-length NPU extend indices with one JIT variant.

    Grid axis 0 is the request id and axis 1 is a fixed-size token chunk.
    Request lengths therefore only change the launch grid and runtime masks;
    they never enter the JIT signature.  ``MAX_BATCH_SIZE`` is a fixed envelope
    used for the small prefix reductions, not the live request batch size.
    """
    request_id = tl.program_id(0)
    chunk_id = tl.program_id(1)

    # Prefix sums locate this request in the concatenated output and in the
    # free-page slice.  All masked lanes explicitly contribute zero.
    batch_offsets = tl.arange(0, MAX_BATCH_SIZE)
    preceding_request_mask = batch_offsets < request_id
    preceding_seq_lens = tl.load(
        seq_lens_ptr + batch_offsets,
        mask=preceding_request_mask,
        other=0,
    )
    preceding_pre_lens = tl.load(
        pre_lens_ptr + batch_offsets,
        mask=preceding_request_mask,
        other=0,
    )
    output_start = tl.sum(preceding_seq_lens - preceding_pre_lens)

    preceding_pages_after = (preceding_seq_lens + PAGE_SIZE - 1) // PAGE_SIZE
    preceding_pages_before = (preceding_pre_lens + PAGE_SIZE - 1) // PAGE_SIZE
    new_page_start = tl.sum(preceding_pages_after - preceding_pages_before)

    seq_len = tl.load(seq_lens_ptr + request_id)
    pre_len = tl.load(pre_lens_ptr + request_id)
    pages_after = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
    pages_before = (pre_len + PAGE_SIZE - 1) // PAGE_SIZE
    num_new_pages = pages_after - pages_before

    # Part 1: finish the request's existing partial page.  Only chunk zero
    # performs the small boundary writes; all token chunks remain independent.
    next_page_boundary = pages_before * PAGE_SIZE
    part1_end = tl.minimum(seq_len, next_page_boundary)
    num_part1 = tl.maximum(part1_end - pre_len, 0)
    page_offsets = tl.arange(0, PAGE_SIZE)
    is_first_chunk = chunk_id == 0
    part1_mask = page_offsets < num_part1
    part1_mask = part1_mask & is_first_chunk
    last_loc = tl.load(
        last_loc_ptr + request_id,
        mask=is_first_chunk,
        other=0,
    )
    tl.store(
        out_indices_ptr + output_start + page_offsets,
        last_loc + 1 + page_offsets,
        mask=part1_mask,
    )

    # No new pages means Part 1 is sufficient.  In particular, do not issue
    # even masked free-page loads when the free-page tensor may be empty.
    if num_new_pages_item > 0:
        # Part 2: each program writes one independent 2K slice of the new full
        # pages.  Increasing the request length only increases grid axis 1.
        full_page_start = pages_before * PAGE_SIZE
        full_page_end = (seq_len // PAGE_SIZE) * PAGE_SIZE
        num_part2 = tl.maximum(full_page_end - full_page_start, 0)
        block_offsets = tl.arange(0, BLOCK_SIZE)
        part2_offsets = chunk_id * BLOCK_SIZE + block_offsets
        part2_mask = part2_offsets < num_part2
        # Keep masked lanes inside the reserved free-page range as well.
        # Valid lanes retain their original request-local page indices.
        part2_page = part2_offsets // PAGE_SIZE
        page_in_req = tl.minimum(part2_page, tl.maximum(num_new_pages - 1, 0))
        safe_page = tl.minimum(new_page_start + page_in_req, num_new_pages_item - 1)
        safe_page = tl.maximum(safe_page, 0)
        page_ids = tl.load(
            free_page_ptr + safe_page,
            mask=part2_mask,
            other=0,
        )
        tl.store(
            out_indices_ptr + output_start + num_part1 + part2_offsets,
            page_ids * PAGE_SIZE + part2_offsets % PAGE_SIZE,
            mask=part2_mask,
        )

        # Part 3: write the final new partial page, again only from chunk zero.
        num_part3 = seq_len - full_page_end
        has_remaining_after_part1 = pre_len + num_part1 < seq_len
        has_part3 = has_remaining_after_part1 & (num_part3 > 0)
        has_part3 = has_part3 & is_first_chunk
        has_part3 = has_part3 & (num_new_pages > 0)
        last_new_page_offset = tl.minimum(
            tl.maximum(num_new_pages - 1, 0),
            tl.maximum(num_new_pages_item - new_page_start - 1, 0),
        )
        safe_last_page = tl.minimum(
            new_page_start + last_new_page_offset, num_new_pages_item - 1
        )
        safe_last_page = tl.maximum(safe_last_page, 0)
        last_new_page = tl.load(
            free_page_ptr + safe_last_page,
            mask=has_part3,
            other=0,
        )
        part3_mask = page_offsets < num_part3
        part3_mask = part3_mask & has_part3
        tl.store(
            out_indices_ptr + output_start + num_part1 + num_part2 + page_offsets,
            last_new_page * PAGE_SIZE + page_offsets,
            mask=part3_mask,
        )
