"""One graph-recordable launch for WeLM decode and fixed-width MTP metadata."""

import triton
import triton.language as tl


@triton.jit
def _page_id(location, PAGE_SIZE: tl.constexpr):
    # Triton's signed // truncates toward zero. Preserve torch.floor_divide
    # for the -1 cache sentinel as well, without floating-point conversion.
    return tl.where(
        location < 0,
        -1 - ((-1 - location) // PAGE_SIZE),
        location // PAGE_SIZE,
    )


@triton.jit
def _store_page_block(
    req_table,
    swa_map,
    full_pages,
    swa_pages,
    row,
    page,
    length,
    request,
    PAGES: tl.constexpr,
    CONTEXT: tl.constexpr,
    REQ_ROWS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HAS_SWA: tl.constexpr,
):
    column = page * PAGE_SIZE
    valid = (
        (page < PAGES)
        & (length > 0)
        & (request >= 0)
        & (request < REQ_ROWS)
        & (column < length)
        & (column < CONTEXT)
    )
    # Widen the table address, not all page arithmetic: the complete
    # request pool can contain more than 2^31 entries.
    full = tl.load(
        req_table + request.to(tl.int64) * CONTEXT + column,
        mask=valid,
        other=0,
    )
    tl.store(
        full_pages + row * PAGES + page,
        _page_id(full, PAGE_SIZE),
        mask=page < PAGES,
    )
    if HAS_SWA:
        mapped = tl.load(swa_map + full, mask=valid & (full >= 0), other=0)
        mapped = tl.where(full < 0, full, mapped)
        tl.store(
            swa_pages + row * PAGES + page,
            _page_id(mapped, PAGE_SIZE),
            mask=page < PAGES,
        )


@triton.jit
def _kv_length(
    length, row, accepted, VERIFY_WIDTH: tl.constexpr, EXTEND_WIDTH: tl.constexpr
):
    # Verify appends the entire candidate chain to its prefix. Draft extend
    # receives L + D, but only queries the last accepted row at L + accept - 1.
    if VERIFY_WIDTH:
        return tl.where(length > 0, length + VERIFY_WIDTH, 0)
    if EXTEND_WIDTH:
        count = tl.load(accepted + row, mask=length > 0, other=0)
        return tl.where(count > 0, length - EXTEND_WIDTH + count, 0)
    return tl.maximum(length, 0)


@triton.jit(do_not_specialize=["input_slots"])
def _welm_decode_metadata_kernel(
    req_table,
    req_ids,
    lengths,
    accepted,
    slots,
    swa_map,
    full_pages,
    swa_pages,
    full_slots,
    swa_slots,
    used_q,
    used_kv,
    scatter_slots,
    scatter_swa_slots,
    token_table,
    prev1,
    prev2,
    input_slots,
    BATCH: tl.constexpr,
    MAX_BATCH: tl.constexpr,
    PAGES: tl.constexpr,
    CONTEXT: tl.constexpr,
    OE_CONTEXT: tl.constexpr,
    REQ_ROWS: tl.constexpr,
    VERIFY_WIDTH: tl.constexpr,
    EXTEND_WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HAS_SWA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    QUERY_WIDTH: tl.constexpr = VERIFY_WIDTH if VERIFY_WIDTH else 1
    page_tiles: tl.constexpr = triton.cdiv(PAGES, BLOCK)
    page_tasks: tl.constexpr = BATCH * page_tiles
    # A smaller bucket must clear all shared lengths, while a wide verify
    # chain can have more physical slots than there are requests in storage.
    rows: tl.constexpr = max(MAX_BATCH, BATCH * QUERY_WIDTH)
    num_tasks: tl.constexpr = page_tasks + triton.cdiv(rows, BLOCK)
    start = tl.program_id(0) * num_tasks // tl.num_programs(0)
    end = (tl.program_id(0) + 1) * num_tasks // tl.num_programs(0)
    lanes = tl.arange(0, BLOCK)
    for task in range(start, end):
        if task < page_tasks:
            row = task // page_tiles
            page = (task - row * page_tiles) * BLOCK + lanes
            length = _kv_length(
                tl.load(lengths + row), row, accepted, VERIFY_WIDTH, EXTEND_WIDTH
            )
            request = tl.load(req_ids + row)
            _store_page_block(
                req_table,
                swa_map,
                full_pages,
                swa_pages,
                row,
                page,
                length,
                request,
                PAGES,
                CONTEXT,
                REQ_ROWS,
                PAGE_SIZE,
                HAS_SWA,
            )
        else:
            # Keep slot locals distinct from page locals: Triton merges names
            # across this runtime branch, including unused scalar/vector pairs.
            token = (task - page_tasks) * BLOCK + lanes
            valid_row = token < BATCH
            row_length = tl.load(lengths + token, mask=valid_row, other=0)
            kv_len = _kv_length(row_length, token, accepted, VERIFY_WIDTH, EXTEND_WIDTH)
            q_len = tl.where(kv_len > 0, QUERY_WIDTH, 0)
            valid_length = token < MAX_BATCH
            tl.store(used_q + token, q_len, mask=valid_length)
            tl.store(used_kv + token, kv_len, mask=valid_length)
            if token_table is not None:
                # The next bonus follows the accepted prefix, not the rejected
                # verify suffix. Snapshot both predecessors before WAR release.
                req = tl.load(req_ids + token, mask=valid_row, other=-1)
                valid_req = (req >= 0) & (req < REQ_ROWS) & (kv_len <= OE_CONTEXT)
                end_ptr = token_table + req.to(tl.int64) * OE_CONTEXT + kv_len
                p1 = tl.load(end_ptr - 1, mask=valid_req & (kv_len >= 1), other=0)
                p2 = tl.load(end_ptr - 2, mask=valid_req & (kv_len >= 2), other=0)
                tl.store(prev1 + token, p1, mask=valid_row)
                tl.store(prev2 + token, p2, mask=valid_row)
            # Only the target writes KV, including the NextN mirror. Its
            # scatter buffers contain B * width slots, not one per request.
            if slots is not None:
                valid_token = token < BATCH * QUERY_WIDTH
                if QUERY_WIDTH == 1:
                    slot_length = row_length
                else:
                    slot_length = tl.load(
                        lengths + token // QUERY_WIDTH, mask=valid_token, other=0
                    )
                supplied = valid_token & (token < input_slots) & (slot_length > 0)
                # The dynamic BF16 and MXFP8 writers skip -1; 0 would let
                # padded verify rows overwrite the same reserved cache line.
                slot_full = tl.load(
                    slots + token, mask=supplied, other=-1 if VERIFY_WIDTH else 0
                )
                tl.store(full_slots + token, slot_full, mask=valid_token)
                tl.store(scatter_slots + token, slot_full, mask=valid_token)
                if HAS_SWA:
                    slot_mapped = tl.load(
                        swa_map + slot_full, mask=supplied & (slot_full >= 0), other=0
                    )
                    slot_mapped = tl.where(slot_full < 0, slot_full, slot_mapped)
                    tl.store(swa_slots + token, slot_mapped, mask=valid_token)
                    tl.store(scatter_swa_slots + token, slot_mapped, mask=valid_token)


def prepare_welm_decode_metadata(
    *,
    req_to_token,
    req_ids,
    seq_lens,
    write_locs,
    swa_map,
    metadata,
    page_size,
    length_storage=None,
    is_verify=False,
    accepted=None,
    extend_width=0,
    token_table=None,
    predecessors=(None, None),
):
    from sglang.kernels.welm_kernels_npu.launch_utils import _welmv4_1d_grid

    batch, pages = metadata.block_tables.shape
    if length_storage is None:
        length_storage = metadata
    max_batch = length_storage.seqused_q.shape[0]
    if max_batch == 0:
        return
    block = 128
    width = metadata.max_q
    num_tasks = batch * triton.cdiv(pages, block) + triton.cdiv(
        max(max_batch, batch * width), block
    )
    # Specialize on graph geometry, not the number of live slots in the bucket.
    _welm_decode_metadata_kernel[_welmv4_1d_grid(num_tasks, seq_lens.device)](
        req_to_token,
        req_ids,
        seq_lens,
        accepted,
        write_locs,
        swa_map,
        metadata.block_tables,
        metadata.block_tables_swa,
        metadata.full_out_cache_loc_int64,
        metadata.swa_out_cache_loc,
        length_storage.seqused_q,
        length_storage.seq_lens,
        metadata.scatter_full,
        metadata.scatter_swa,
        token_table,
        *predecessors,
        write_locs.numel() if write_locs is not None else 0,
        BATCH=batch,
        MAX_BATCH=max_batch,
        PAGES=pages,
        CONTEXT=req_to_token.shape[1],
        OE_CONTEXT=token_table.shape[1] if token_table is not None else 0,
        REQ_ROWS=req_to_token.shape[0],
        VERIFY_WIDTH=width if is_verify else 0,
        EXTEND_WIDTH=extend_width,
        PAGE_SIZE=page_size,
        HAS_SWA=swa_map is not None,
        BLOCK=block,
    )
