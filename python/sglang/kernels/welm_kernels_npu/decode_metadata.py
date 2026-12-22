"""One graph-recordable Triton launch for WeLM Full/SWA decode metadata."""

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


@triton.jit(do_not_specialize=["input_slots"])
def _welm_decode_metadata_kernel(
    req_table,
    req_ids,
    lengths,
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
    input_slots,
    BATCH: tl.constexpr,
    MAX_BATCH: tl.constexpr,
    PAGES: tl.constexpr,
    CONTEXT: tl.constexpr,
    REQ_ROWS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HAS_SWA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    page_tiles: tl.constexpr = triton.cdiv(PAGES, BLOCK)
    page_tasks: tl.constexpr = BATCH * page_tiles
    num_tasks: tl.constexpr = page_tasks + triton.cdiv(MAX_BATCH, BLOCK)
    start = tl.program_id(0) * num_tasks // tl.num_programs(0)
    end = (tl.program_id(0) + 1) * num_tasks // tl.num_programs(0)
    lanes = tl.arange(0, BLOCK)
    for task in range(start, end):
        if task < page_tasks:
            row = task // page_tiles
            page = (task - row * page_tiles) * BLOCK + lanes
            length = tl.load(lengths + row)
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
            valid_token = token < BATCH
            slot_row = token
            slot_length = tl.load(lengths + slot_row, mask=valid_token, other=0)
            # The local slot count can vary within one decode graph bucket.
            supplied = token < input_slots
            slot_full = tl.load(slots + token, mask=valid_token & supplied, other=0)
            slot_full = tl.where(slot_length > 0, slot_full, 0)
            tl.store(full_slots + token, slot_full, mask=valid_token)
            tl.store(scatter_slots + token, slot_full, mask=valid_token)
            if HAS_SWA:
                valid_swa = valid_token & supplied & (slot_length > 0)
                slot_mapped = tl.load(
                    swa_map + slot_full, mask=valid_swa & (slot_full >= 0), other=0
                )
                slot_mapped = tl.where(
                    valid_swa & (slot_full < 0), slot_full, slot_mapped
                )
                tl.store(swa_slots + token, slot_mapped, mask=valid_token)
                tl.store(scatter_swa_slots + token, slot_mapped, mask=valid_token)
            # Clear stale lengths from larger graphs using the masked load's zero.
            valid_length = token < MAX_BATCH
            tl.store(used_q + token, (slot_length > 0).to(tl.int32), mask=valid_length)
            tl.store(used_kv + token, tl.maximum(slot_length, 0), mask=valid_length)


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
):
    from sglang.kernels.welm_kernels_npu.launch_utils import _welmv4_1d_grid

    batch, pages = metadata.block_tables.shape
    if length_storage is None:
        length_storage = metadata
    max_batch = length_storage.seqused_q.shape[0]
    if max_batch == 0:
        return
    block = 128
    num_tasks = batch * triton.cdiv(pages, block) + triton.cdiv(max_batch, block)
    # All destinations belong to the existing graph metadata registry. Kernel
    # specialization uses shapes only; no sequence length is read on the host.
    _welm_decode_metadata_kernel[_welmv4_1d_grid(num_tasks, seq_lens.device)](
        req_to_token,
        req_ids,
        seq_lens,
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
        write_locs.numel(),
        BATCH=batch,
        MAX_BATCH=max_batch,
        PAGES=pages,
        CONTEXT=req_to_token.shape[1],
        REQ_ROWS=req_to_token.shape[0],
        PAGE_SIZE=page_size,
        HAS_SWA=swa_map is not None,
        BLOCK=block,
    )
