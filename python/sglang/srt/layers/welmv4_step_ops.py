# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""WeLM-only step fusions, used automatically for supported inputs."""

import torch


def _oe_lookup_shards(modules, device):
    from sglang.srt.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    # Unquantized embedding creation/loading preserves dense row-major layout.
    # Host-mapped views need no Torch-NPU storage-format query.
    if not (
        len(modules) == 4
        and all(
            isinstance(m.quant_method, UnquantizedEmbeddingMethod)
            and m.weight.dtype == torch.bfloat16
            and m.weight.ndim == 2
            and m.weight.shape[1] == 512
            and m.weight.is_contiguous()
            and m.weight.device == device
            for m in modules
        )
    ):
        return None
    shards = []
    for module in modules:
        s = module.shard_indices
        shards.append(
            (
                s.org_vocab_start_index,
                s.org_vocab_end_index,
                s.num_org_vocab_padding,
                s.added_vocab_start_index,
                s.added_vocab_end_index,
            )
        )
    return shards


def _oe_output(rows, modules):
    from sglang.srt.layers.vocab_parallel_embedding import (
        get_tp_group,
        is_allocation_symmetric,
        use_symmetric_memory,
    )

    with use_symmetric_memory(get_tp_group(), disabled=not is_allocation_symmetric()):
        return torch.empty(
            (rows, 2048), dtype=modules[0].weight.dtype, device=modules[0].weight.device
        )


def welm_oe_lookup(ids, modules):
    """Four local lookups, with the original allocator and one TP reduction."""
    from sglang.srt.layers.vocab_parallel_embedding import maybe_detect_oob
    from sglang.srt.layers.welmv4_oe_lookup import welm_oe_lookup_npu

    # Prefill graph IDs may be a capacity slice of a larger [4, Tmax] buffer.
    # The kernel reads the actual strides without materializing another copy.
    if not (ids.ndim == 2 and ids.shape[0] == 4
            and ids.dtype in (torch.int32, torch.int64)):
        return None
    shards = _oe_lookup_shards(modules, ids.device)
    if shards is None:
        return None
    for i, module in enumerate(modules):
        maybe_detect_oob(ids[i], 0, module.num_embeddings, "VocabParallelEmbedding input id")
    result = _oe_output(ids.shape[1], modules)
    welm_oe_lookup_npu(ids, [m.weight for m in modules], shards, result)
    return modules[0].reduce_local_output(result)


def welm_oe_hash_lookup(
    tokens, history, requests, columns, modules, *, vocab_size, oe_vocab_sizes,
    width=1, token_offsets=None,
):
    """Fuse target hash + local lookup, leaving the collective boundary intact."""
    from sglang.srt.layers.welmv4_oe_lookup import welm_oe_hash_lookup_npu

    shards = _oe_lookup_shards(modules, tokens.device)
    if shards is None or tokens.numel() != requests.numel() * width:
        return None
    result = _oe_output(tokens.numel(), modules)
    welm_oe_hash_lookup_npu(
        tokens, history, requests, columns, [m.weight for m in modules], shards, result,
        vocab_size=vocab_size, oe_vocab_sizes=oe_vocab_sizes,
        width=width, token_offsets=token_offsets,
    )
    return modules[0].reduce_local_output(result)


def welm_final_norm(norm, hidden, residual):
    """Return norm output and the BF16 pre-norm hidden used by MTP capture."""
    if not (
        hidden.ndim == 2
        and hidden.shape[1] == 2048
        and hidden.shape[0] > 0
        and hidden.dtype == norm.weight.dtype == torch.bfloat16
        and hidden.shape == residual.shape
        and residual.dtype == torch.float32
        and hidden.is_contiguous()
        and residual.is_contiguous()
        and norm.weight.is_contiguous()
    ):
        return None
    from sglang.srt.layers.welmv4_npu_op import welmv4_fused_rms_norm_false_false_npu

    return welmv4_fused_rms_norm_false_false_npu(
        hidden,
        residual,
        norm.weight,
        norm.eps,
        hidden.dtype,
        norm.num_sms // 8,
        residual_output_dtype=norm.weight.dtype,
    )
