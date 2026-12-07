# SPDX-License-Identifier: Apache-2.0
"""WeLM base vocabulary lookup from a BF16 PLE host table."""

import torch
from sglang.kernels.welm_kernels_npu.host_embedding_lookup import host_embedding_lookup
from sglang.srt.layers.vocab_parallel_embedding import (
    get_masked_input_and_mask,
    maybe_detect_oob,
)
from sglang.srt.models.qwen4_exp import Qwen4ExpPinnedHostEmbedding


class WelmHostEmbedding(Qwen4ExpPinnedHostEmbedding):
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        maybe_detect_oob(
            input_ids, 0, self.num_embeddings, "VocabParallelEmbedding input id"
        )
        output = self.allocate_output(
            (*input_ids.shape, self.embedding_dim), input_ids.device
        )
        if not input_ids.numel():
            return output

        local_ids, invalid = input_ids, None
        if self.tp_size > 1:
            shard = self.shard_indices
            local_ids, invalid = get_masked_input_and_mask(
                input_ids,
                shard.org_vocab_start_index,
                shard.org_vocab_end_index,
                shard.num_org_vocab_padding,
                shard.added_vocab_start_index,
                shard.added_vocab_end_index,
            )
        host_embedding_lookup(
            local_ids,
            self._npu_uva_table.get_device_pointer(input_ids.device),
            output,
            invalid,
        )
        return self.reduce(output)
