"""Prepare both WeLM prefill Flash views in one launch before graph replay."""

import triton
import triton.language as tl
from sglang.kernels.welm_kernels_npu.decode_metadata import _store_page_block
from sglang.kernels.welm_kernels_npu.launch_utils import _welmv4_1d_grid


@triton.jit(do_not_specialize=["bs", "real_tokens"])
def _prefill_metadata_kernel(
    req_table,
    req_ids,
    lengths,
    extend_lens,
    starts,
    slots,
    swa_map,
    pages,
    swa_pages,
    full_slots,
    swa_slots,
    scatter_full,
    scatter_swa,
    cu_q,
    used_q,
    used_kv,
    mirror_used,
    tails,
    oe_ids,
    bs,
    real_tokens,
    B: tl.constexpr,
    T: tl.constexpr,
    PAGES: tl.constexpr,
    CONTEXT: tl.constexpr,
    REQ_ROWS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HAS_SWA: tl.constexpr,
    OE_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    page_tiles: tl.constexpr = triton.cdiv(PAGES, BLOCK)
    page_tasks: tl.constexpr = B * page_tiles
    tasks: tl.constexpr = page_tasks + triton.cdiv(T, BLOCK)
    lanes = tl.arange(0, BLOCK)
    for task in range(tl.program_id(0), tasks, tl.num_programs(0)):
        if task < page_tasks:
            row = task // page_tiles
            tile = task % page_tiles
            page = tile * BLOCK + lanes
            live = row < bs
            length = tl.load(lengths + row, mask=live, other=0)
            request = tl.load(req_ids + row, mask=live, other=0)
            _store_page_block(
                req_table,
                swa_map,
                pages,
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
            if tile == 0:
                count = tl.load(extend_lens + row, mask=live, other=0)
                start = tl.load(starts + row, mask=live, other=real_tokens)
                tl.store(used_q + row, count)
                tl.store(used_kv + row, length)
                tl.store(cu_q + row, start)
                tl.store(mirror_used + row, live.to(tl.int32))
                tl.store(tails + row, tl.where(live, start + count - 1, 0))
                if row == B - 1:
                    # The final physical segment includes the token-bucket padding.
                    tl.store(cu_q + B, T)
        else:
            token = (task - page_tasks) * BLOCK + lanes
            slot = tl.load(slots + token, mask=token < real_tokens, other=-1)
            slot = tl.maximum(slot, -1)
            tl.store(full_slots + token, slot, mask=token < T)
            tl.store(scatter_full + token, slot, mask=token < T)
            if OE_STRIDE:
                # The graph hashes only live tokens. A negative ID skips the
                # lookup on every TP shard, including host-mapped OE tables.
                for branch in tl.static_range(4):
                    tl.store(
                        oe_ids + branch * OE_STRIDE + token,
                        -1,
                        mask=(token >= real_tokens) & (token < T),
                    )
            if HAS_SWA:
                mapped = tl.load(swa_map + slot, mask=slot >= 0, other=-1)
                mapped = tl.maximum(mapped, -1)
                tl.store(swa_slots + token, mapped, mask=token < T)
                tl.store(scatter_swa + token, mapped, mask=token < T)


def prepare_welm_prefill_metadata(
    backend, requests, slots, bs, real_tokens, prompt, mirror_used, tails, oe_ids
):
    # Padded input_ids/out_cache_loc may already cover more than real_tokens.
    # Only the live prefix owns KV slots in either cache.
    b, pages = prompt.block_tables.shape
    t = prompt.real_tokens
    block = 128
    grid = _welmv4_1d_grid(
        b * triton.cdiv(pages, block) + triton.cdiv(t, block), slots.device
    )
    swa_map = backend.full_to_swa_index_mapping if backend.is_hybrid_swa else None
    _prefill_metadata_kernel[grid](
        backend.req_to_token,
        requests["req_pool_indices"],
        requests["seq_lens"],
        requests["extend_seq_lens"],
        requests["extend_start_loc"],
        slots,
        swa_map,
        prompt.block_tables,
        prompt.block_tables_swa,
        prompt.full_out_cache_loc_int64,
        prompt.swa_out_cache_loc,
        prompt.scatter_full,
        prompt.scatter_swa,
        prompt.cu_seqlens_q,
        prompt.seqused_q,
        prompt.seq_lens,
        mirror_used,
        tails,
        oe_ids,
        bs,
        real_tokens,
        B=b,
        T=t,
        PAGES=pages,
        CONTEXT=backend.req_to_token.shape[1],
        REQ_ROWS=backend.req_to_token.shape[0],
        PAGE_SIZE=backend.page_size,
        HAS_SWA=swa_map is not None,
        OE_STRIDE=oe_ids.stride(0) if oe_ids is not None else 0,
        BLOCK=block,
    )
