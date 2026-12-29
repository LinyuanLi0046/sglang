# Licensed under the Apache License, Version 2.0
"""WeLMv4 single-layer NextN draft on Ascend."""

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.configs.model_config import get_welmv4_layerwise_sliding_windows
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.models.welmv4 import (
    WelmDecoderLayer,
    WelmLogitsProcessor,
    WelmModel,
    WeLMV4MoeForCausalLM,
)


def _draft_windows(config):
    return get_welmv4_layerwise_sliding_windows(
        config,
        context_len=getattr(config, "context_len", None),
        layer_offset=config.num_target_hidden_layers,
        num_layers=1,
    )


def _draft_weights(weights, layer_id):
    prefix = f"model.layers.{layer_id}."
    for name, weight in weights:
        if not name.startswith(prefix):
            continue
        suffix = name[len(prefix) :]
        if suffix.startswith(("shared_head.head.", "embed_tokens.")):
            continue
        if suffix.startswith(("enorm.", "hnorm.", "eh_proj.", "shared_head.norm.")):
            yield "model." + suffix, weight
        else:
            yield "model.layers.0." + suffix, weight


class WelmNextNModel(WelmModel):
    def __init__(self, config, quant_config, prefix):
        from sglang.kernels.welm_kernels_npu.norm import WelmV4FusedRMSNorm

        nn.Module.__init__(self)
        self.is_nextn_model = True
        self.capture_mtp = True
        self.mtp_source = None
        self._init_parallel(config)
        self.enable_weight_prefetch = False
        self.prefill_overlap = self.welm_megamoe = None
        self.windows = _draft_windows(config)
        self.has_mirror_tail = True
        self.first_mirror = self.first_tail_layer = 0
        self.pairs = {}
        # Checkpoint rules use the logical layer id. KV and MoE use local id 0.
        layer_prefix = add_prefix(f"layers.{config.num_target_hidden_layers}", prefix)
        self.layers = nn.ModuleList(
            [
                WelmDecoderLayer(
                    config, 0, quant_config, layer_prefix, self.windows, self.pairs
                )
            ]
        )
        self.first_ppln = 0 if self.layers[0].ppln else 1
        size = config.hidden_size
        self.enorm = RMSNorm(size, eps=config.rms_norm_eps)
        self.hnorm = RMSNorm(size, eps=config.rms_norm_eps)
        self.eh_proj = nn.Linear(2 * size, size, bias=True)
        self.shared_head = nn.Module()
        self.shared_head.norm = WelmV4FusedRMSNorm(size, eps=config.rms_norm_eps)

    @property
    def norm(self):
        return self.shared_head.norm

    def prepare_draft_inputs(self, ids, positions, batch, input_embeds, prefill_graph):
        mode = batch.forward_mode
        spec = batch.spec_info
        previous = spec.hidden_states
        tail = None
        select = getattr(spec, "select_index", None)
        if select is not None:
            # Verification wrote the entire chain. Only the last accepted
            # query seeds the next chain, with one row per request.
            if select.numel() < batch.batch_size:
                # Eager attention-DP pads lengths and hidden states to the
                # largest replica. Dummy queries gather a safe in-bounds row.
                select = F.pad(select, (0, batch.batch_size - select.numel()))
        elif mode.is_decode():
            # Iterative proposals read a frozen target prefix. The worker
            # increments positions for ordinary EAGLE drafts, not for NextN.
            positions = (batch.seq_lens.to(torch.int64) - 1).clamp_min_(0)
        elif prefill_graph is not None:
            # Replay already supplies one query, token and hidden row per request.
            tail = batch.extend_start_loc
        elif batch.welm_row_metadata.can_trim:
            if spec.input_ids is not None:
                ids = spec.input_ids
                positions = batch.seq_lens[: ids.shape[0]] - 1
                tail = batch.extend_start_loc
            else:
                tail = select = batch.extend_seq_lens.cumsum(0) - 1

        if select is not None:
            ids = ids.index_select(0, select)
            positions = positions.index_select(0, select)
            if input_embeds is not None:
                input_embeds = input_embeds.index_select(0, select)
            # Target Mirror prefill already returns one hidden row per prompt.
            if previous.shape[0] != select.numel():
                previous = previous.index_select(0, select)
        # Shifted input follows its query position: L-1 on the first extend,
        # L+accepted-1 after verify. Reuse the selected RoPE positions.
        columns = positions if select is not None or tail is not None else None
        hidden = self.embed(ids, batch, input_embeds, columns=columns)
        if (read_done := getattr(batch, "welm_read_done", None)) is not None:
            read_done()
        if hidden.shape[0]:
            hidden = self.eh_proj(
                torch.cat((self.enorm(hidden), self.hnorm(previous)), dim=-1)
            )
        return hidden, positions, tail


class WeLMV4MoeForCausalLMNextN(WeLMV4MoeForCausalLM):
    def __init__(self, config, quant_config=None, prefix=""):
        nn.Module.__init__(self)
        self.is_welm_nextn = True
        self.config = config
        self.model = WelmNextNModel(config, quant_config, add_prefix("model", prefix))
        self.lm_head = None
        self.logits_processor = WelmLogitsProcessor(config)

    @staticmethod
    def sliding_layer_window_size(config):
        return _draft_windows(config)[0]

    def set_embed_and_head(self, target, head):
        self.model.embed_tokens = target.embed_tokens
        self.model.oe_vocab_sizes = target.oe_vocab_sizes
        if target.oe_vocab_sizes:
            self.model.oe_tables = target.oe_tables
            self.model.oe_shards = target.oe_shards
            self.model.oe_gate_up_proj = target.oe_gate_up_proj
        self.lm_head = head

    def load_weights(self, weights):
        super().load_weights(
            _draft_weights(weights, self.config.num_target_hidden_layers)
        )


EntryClass = WeLMV4MoeForCausalLMNextN
