# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""WeLMv4 target on Ascend, including its Mirror attention and expert routing."""

from __future__ import annotations

import os
from contextlib import nullcontext
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from sglang.srt.configs.model_config import get_welmv4_layerwise_sliding_windows
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.eplb.expert_location_dispatch import (
    ExpertLocationDispatchInfo,
    topk_ids_logical_to_physical,
)
from sglang.srt.layers.layer_boundary.adapters.attention import attn_tp_gather
from sglang.srt.layers.layer_boundary.ops import (
    attn_tp_all_reduce,
    attn_tp_reduce_scatter,
)
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
from sglang.srt.layers.moe import get_moe_a2a_backend, get_moe_ascend_ops_config
from sglang.srt.layers.moe.ep_moe.layer import get_moe_impl_class
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.srt.layers.rotary_embedding.yarn import (
    yarn_find_correction_range,
    yarn_get_mscale,
    yarn_linear_ramp_mask,
)
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_parallel,
    get_schedule,
    get_serving,
)
from sglang.srt.utils import is_npu
from torch import nn
from transformers import PretrainedConfig

if is_npu():
    from sglang.kernels.welm_kernels_npu.norm import (
        WelmV4FusedRMSNorm,
        mmq_style_norm_after_attn,
        welmv4_fused_rms_norm_residual_out_npu,
    )
    from sglang.kernels.welm_kernels_npu.sigmod_mul import inplace_sigmoid_mul_npu
    from sglang.kernels.welm_kernels_npu.welm_rope import welmv4_inplace_rope_npu
    from sglang.srt.hardware_backend.npu.cmo import (
        prepare_weight_cache,
        wait_cmo_stream,
    )
    from sglang.srt.hardware_backend.npu.modules.welm_attention_gqa_preprocess import (
        forward_gqa_prepare_npu,
        prepare_mirror_query,
        prepare_prefill_qkv_overlap,
        write_mirror_kv,
    )
    from sglang.srt.hardware_backend.npu.modules.welm_prefill_overlap import (
        WelmPrefillOverlap,
        project_and_reduce_scatter,
    )
    from sglang.srt.hardware_backend.npu.utils import (
        is_npu_arch35,
        process_shared_expert,
        wait_share_stream,
    )


class WelmV4InplaceRotaryEmbedding(RotaryEmbedding):
    def forward_npu(
        self,
        positions,
        query,
        key,
        *,
        last_index=None,
        positions_are_contiguous=False,
        segment_tile_starts=None,
    ):
        return welmv4_inplace_rope_npu(
            query.view(query.shape[0], -1, self.head_size),
            key.view(key.shape[0], -1, self.head_size),
            positions,
            self.cos_sin_cache,
            last_index=last_index,
            head_dim=self.head_size,
            rope_dim=self.rotary_dim,
            positions_are_contiguous=positions_are_contiguous,
            segment_tile_starts=segment_tile_starts,
        )


class LinearScalingRotaryEmbedding(WelmV4InplaceRotaryEmbedding):
    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: int,
        is_neox_style: bool,
        scaling_factors: Union[List[float], float],
        dtype: torch.dtype,
    ) -> None:
        if isinstance(scaling_factors, (float, int)):
            scaling_factors = [scaling_factors]
        self.scaling_factors: List[float] = scaling_factors  # noqa
        super().__init__(
            head_size, rotary_dim, max_position_embeddings, base, is_neox_style, dtype
        )
        # Lazy initialized.
        self._scaling_factor_to_offset: Dict[float, int]

    def _compute_cos_sin_cache(self) -> torch.Tensor:
        inv_freq = self._compute_inv_freq(self.base)
        cache_list: List[torch.Tensor] = []
        # offsets to the next cache in a tensor.
        # Each offset corresponds to the same index in scaling_factors.
        offsets: List[int] = []
        for scaling_factor in self.scaling_factors:
            # NOTE(woosuk): self.max_position_embeddings is the original
            # maximum length before applying the rope scaling.
            # Thus, the maximum length after applying the rope scaling is
            # self.max_position_embeddings * self.scaling_factor.
            max_len = self.max_position_embeddings * scaling_factor
            t = torch.arange(max_len, dtype=torch.float)
            t = t / scaling_factor

            freqs = torch.einsum("i,j -> ij", t, inv_freq)
            cos = freqs.cos()
            sin = freqs.sin()
            cache = torch.cat((cos, sin), dim=-1)
            if not cache_list:
                offset = 0
            else:
                last_offset = offsets[-1]
                next_max_len = cache_list[-1].shape[0]
                offset = last_offset + next_max_len
            offsets.append(offset)
            cache_list.append(cache)
        self._scaling_factor_to_offset = {
            float(scaling_factor): offsets[i]
            for i, scaling_factor in enumerate(self.scaling_factors)
        }
        assert len(self.scaling_factors) == len(offsets)
        return torch.cat(cache_list, dim=0)

    @property
    def scaling_factor_to_offset(self) -> Dict[float, int]:
        return self._scaling_factor_to_offset


# WelmV4InplaceRotaryEmbedding
class Qwen2MoeYarnScalingRotaryEmbedding(WelmV4InplaceRotaryEmbedding):
    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: int,
        is_neox_style: bool,
        scaling_factor: float,
        dtype: torch.dtype,
        *,
        extrapolation_factor: float = 1,
        attn_factor: float = 1,
        beta_fast: int = 32,
        beta_slow: int = 1,
        mscale: float = 1,
        mscale_all_dim: float = 0,
        compress: float = 0,
        max_position: int = 40 * 4096,
    ) -> None:
        self.scaling_factor = scaling_factor
        self.extrapolation_factor = extrapolation_factor
        self.attn_factor = attn_factor
        self.beta_fast = beta_fast
        self.beta_slow = beta_slow
        self.compress = compress
        super().__init__(
            head_size, rotary_dim, max_position_embeddings, base, is_neox_style, dtype
        )

        self.mscale = mscale
        self.mscale_all_dim = mscale_all_dim
        self.max_position = max_position
        inv_freq_extra = 1.0 / (
            self.base
            ** (
                torch.arange(0, self.rotary_dim, 2, dtype=torch.float32)
                / self.rotary_dim
            )
        )
        inv_freq_inter = 1.0 / (
            self.scaling_factor
            * self.base
            ** (
                torch.arange(0, self.rotary_dim, 2, dtype=torch.float32)
                / self.rotary_dim
            )
        )
        self.register_buffer("inv_freq_extra", inv_freq_extra, persistent=False)
        self.register_buffer("inv_freq_inter", inv_freq_inter, persistent=False)

        self.cos_sin_cache = self._update_cos_sin_cache(self.max_position)

    def _update_cos_sin_cache(self, seqlen: int):
        """Update cos/sin cache with YaRN scaling"""
        low, high = yarn_find_correction_range(
            self.beta_fast,
            self.beta_slow,
            self.rotary_dim,
            self.base,
            self.max_position_embeddings,
        )
        inv_freq_mask = 1.0 - yarn_linear_ramp_mask(
            low, high, self.rotary_dim // 2, dtype=torch.float32
        ).to(device=self.inv_freq_inter.device)

        inv_freq = (
            self.inv_freq_inter * (1 - inv_freq_mask)
            + self.inv_freq_extra * inv_freq_mask
        )

        seq = (
            torch.arange(seqlen, device=self.inv_freq_extra.device, dtype=torch.float32)
            * self.compress
        )

        freqs = torch.outer(seq, inv_freq)

        _mscale = float(
            yarn_get_mscale(self.scaling_factor, self.mscale)
            / yarn_get_mscale(self.scaling_factor, self.mscale_all_dim)
        )

        _cos_cached = (torch.cos(freqs) * _mscale).to(torch.float32)
        _sin_cached = (torch.sin(freqs) * _mscale).to(torch.float32)
        cache = torch.cat((_cos_cached, _sin_cached), dim=-1)
        return cache


_ROPE_DICT: Dict[Tuple, RotaryEmbedding] = {}


def get_rope(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: int,
    is_neox_style: bool = True,
    compress: float = 1.0,
    rope_scaling: Optional[Dict[str, Any]] = None,
    dtype: Optional[torch.dtype] = None,
    partial_rotary_factor: float = 1.0,
) -> RotaryEmbedding:
    if dtype is None:
        dtype = torch.get_default_dtype()
    if rope_scaling is not None:
        # Transforms every value that is a list into a tuple for caching calls
        rope_scaling_tuple = {
            k: tuple(v) if isinstance(v, list) else v for k, v in rope_scaling.items()
        }
        rope_scaling_args = tuple(rope_scaling_tuple.items())
    else:
        rope_scaling_args = None
    if partial_rotary_factor < 1.0:
        rotary_dim = int(rotary_dim * partial_rotary_factor)
    key = (
        head_size,
        rotary_dim,
        max_position,
        base,
        is_neox_style,
        rope_scaling_args,
        compress,
        torch.get_default_device(),
        dtype,
    )
    if key in _ROPE_DICT:
        return _ROPE_DICT[key]

    if rope_scaling is None:
        raise ValueError("WeLM RoPE scaling is missing")
    else:
        scaling_type = rope_scaling.get("rope_type") or rope_scaling.get("type")
        if scaling_type is None:
            raise ValueError("RoPE scaling must define either 'rope_type' or 'type'")

        if scaling_type == "linear":
            scaling_factor = rope_scaling["factor"]
            rotary_emb = LinearScalingRotaryEmbedding(
                head_size,
                rotary_dim,
                max_position,
                base,
                is_neox_style,
                scaling_factor,
                dtype,
            )

        elif scaling_type == "yarn":
            scaling_factor = rope_scaling["factor"]
            original_max_position = rope_scaling["original_max_position_embeddings"]
            base_max_position = int(original_max_position * scaling_factor)
            if max_position < base_max_position:
                raise ValueError(
                    f"max_position ({max_position}) < original_max_position "
                    f"({original_max_position}) * scaling_factor ({scaling_factor})"
                )
            extra_kwargs = {
                k: v
                for k, v in rope_scaling.items()
                if k
                in (
                    "extrapolation_factor",
                    "attn_factor",
                    "beta_fast",
                    "beta_slow",
                    "mscale",
                    "mscale_all_dim",
                )
            }
            rotary_emb = Qwen2MoeYarnScalingRotaryEmbedding(
                head_size,
                rotary_dim,
                original_max_position,
                base,
                is_neox_style,
                scaling_factor,
                dtype,
                **extra_kwargs,
                compress=compress,
                max_position=max_position,
            )
        else:
            raise ValueError(f"Unknown RoPE scaling type {scaling_type}")
    _ROPE_DICT[key] = rotary_emb
    return rotary_emb


class WelmAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        layer_id: int = 0,
        rope_theta: float = 10000,
        rope_scaling: Optional[Dict[str, Any]] = None,
        compress: float = 1.0,
        max_position_embeddings: int = 8192,
        qkv_bias: int = True,
        out_bias: int = False,
        qk_norm: bool = False,
        k_norm: bool = False,
        qk_rope_head_dim: int = 0,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        sliding_window_size: int = -1,
        enable_attn_sink_layerwise=(),
        o_norm=False,
        rms_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size

        attn_tp_size = get_parallel().attn_tp_size

        self.total_num_heads = num_heads
        assert self.total_num_heads % attn_tp_size == 0
        self.num_heads = self.total_num_heads // attn_tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= attn_tp_size:
            # Number of KV heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            assert self.total_num_kv_heads % attn_tp_size == 0
        else:
            # Number of KV heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            assert attn_tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // attn_tp_size)
        self.head_dim = head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.rope_theta = rope_theta
        self.compress = compress
        self.max_position_embeddings = max_position_embeddings
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_norm = qk_norm
        self.only_k_norm = k_norm
        self.use_o_norm = o_norm
        self.o_norm = (
            WelmV4FusedRMSNorm(self.hidden_size, eps=rms_norm_eps)
            if self.use_o_norm
            else None
        )

        self.q_norm = (
            WelmV4FusedRMSNorm(self.head_dim, eps=rms_norm_eps)
            if self.qk_norm
            else None
        )
        self.k_norm = (
            WelmV4FusedRMSNorm(self.head_dim, eps=rms_norm_eps)
            if self.qk_norm or self.only_k_norm
            else None
        )

        self.layer_id = layer_id
        self.sliding_window_size = int(sliding_window_size)
        if len(enable_attn_sink_layerwise) > layer_id:
            self.enable_attention_sink = enable_attn_sink_layerwise[layer_id]
        else:
            self.enable_attention_sink = False
        if self.enable_attention_sink:
            self.attn_sink = nn.Parameter(
                torch.empty(self.num_heads, dtype=torch.float32), requires_grad=False
            )
        else:
            self.attn_sink = None

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
            quant_config=quant_config,
            parallel_group="attn_tp",
            prefix=add_prefix("qkv_proj", prefix),
        )

        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=out_bias,
            quant_config=quant_config,
            parallel_group="attn_tp",
            reduce_results=False,
            prefix=add_prefix("o_proj", prefix),
        )

        if rope_scaling is None:
            rope_scaling = {"type": "linear", "factor": 1 / self.compress}
        else:
            assert self.compress == 1.0, "Compress must be 1.0 for custom rope scaling."
            scaling_type = rope_scaling.get("rope_type") or rope_scaling.get("type")
            if scaling_type == "yarn":
                mscale_all_dim = rope_scaling.get("mscale_all_dim", False)
                apply_softmax_scale = rope_scaling.get("apply_softmax_scale", False)
                scaling_factor = rope_scaling["factor"]
                if apply_softmax_scale and mscale_all_dim:
                    mscale = yarn_get_mscale(scaling_factor, float(mscale_all_dim))
                    self.scaling = self.scaling * mscale * mscale

        self.rotary_emb = get_rope(
            # self.qk_rope_head_dim,
            self.head_dim,
            rotary_dim=self.qk_rope_head_dim,
            max_position=max_position_embeddings,
            base=rope_theta,
            compress=self.compress,
            rope_scaling=rope_scaling,
        )

        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
            sliding_window_size=self.sliding_window_size,
        )
        self.gate_proj = ColumnParallelLinear(
            hidden_size,
            self.total_num_heads,
            bias=False,
            parallel_group="attn_tp",
        )
        self.fused_qkv_attn_tp_size = attn_tp_size

        self.fused_qkv = os.getenv("SGLANG_NPU_WELMV4_FUSED_QKV", "0") == "1"

    def get_qkv_prefetch_weights(self):
        # Packed BF16 source/consumer projections replace the original QKV
        # weight. MXFP8 instead uses the loader's final weight and block scale.
        packed = getattr(self, "qkv_proj_weight", None)
        if not self.is_mx and packed is not None:
            return packed
        if self.is_mx:
            scale = getattr(self.qkv_proj, "weight_scale_inv", None)
            if scale is None:
                scale = self.qkv_proj.weight_scale
            return [self.qkv_proj.weight, scale]
        return self.qkv_proj.weight

    def forward(
        self, hidden, positions, batch, mirror_kv, tail, *, prefetch=False, plan=None
    ):
        gate_input = None
        if mirror_kv is None:
            # Graph two reads the consumer KV written by graph one.
            q = prepare_mirror_query(self, positions, hidden)
            k = v = None
            kv_cache_written = True
        elif plan is not None and plan.gather_input:
            (q, k, v, kv_cache_written), gate_input = prepare_prefill_qkv_overlap(
                self, positions, hidden, batch, mirror_kv, plan
            )
        else:
            q, k, v, kv_cache_written = forward_gqa_prepare_npu(
                self, positions, hidden, batch, mirror_kv, tail
            )
        # Mirror layers can have B query rows and T KV rows. The ordinary
        # RadixAttention padding wrapper assumes identical leading dimensions.
        out = get_attn_backend().forward(
            q,
            k,
            v,
            self.attn,
            batch,
            save_kv_cache=not kv_cache_written,
            sinks=self.attn_sink,
            mirror_prefill=tail is not None or mirror_kv is None,
        )
        if prefetch:
            weight = self.o_proj.weight
            scale = getattr(self.o_proj, "weight_scale_inv", None)
            prepare_weight_cache(out, [weight, scale] if scale is not None else weight)
        gate = (
            self.gate_proj(hidden)[0].unsqueeze(-1)
            if gate_input is None
            else gate_input.project(self.gate_proj)
        )
        inplace_sigmoid_mul_npu(gate, out.view(-1, self.num_heads, self.head_dim))
        if prefetch:
            wait_cmo_stream()
        # Deferred AG leaves hidden sharded, while Flash returns full rows.
        out = out.reshape(-1, self.q_size)
        if plan is not None and plan.reduce_output:
            return project_and_reduce_scatter(plan, self.o_proj, out)
        return self.o_proj(out)[0]


class WelmMoE(nn.Module):
    def __init__(self, config, layer_id, quant_config, prefix, *, use_eplb):
        super().__init__()
        parallel = get_parallel()
        self.ep = parallel.moe_ep_size > 1
        self.top_k = config.num_experts_per_tok
        self.renorm = config.norm_topk_prob
        self.score_func = getattr(config, "router_score_func", "softmax")
        self.use_bias = config.moe_routing_type == "expert_bias"
        self.layer_id = layer_id
        self.use_multi_stream = envs.SGLANG_NPU_USE_MULTI_STREAM.get()
        self.expert_bias = nn.Parameter(
            torch.zeros(config.num_experts, dtype=torch.float32)
        )
        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.num_experts,
            bias=False,
            params_dtype=torch.float32,
            prefix=add_prefix("gate", prefix),
        )
        self.register_buffer("router_weight_t", None, persistent=False)

        def clamp_for(name):
            limits = getattr(config, name, ())
            return (
                limits[layer_id]
                if layer_id < len(limits) and limits[layer_id] > 0
                else None
            )

        # Router and checkpoint IDs stay logical. Only ordinary layers allocate
        # physical replicas and load through the in-place placement table.
        self.expert_location_dispatch_info = (
            ExpertLocationDispatchInfo.init_new(layer_id) if use_eplb else None
        )
        self.experts = get_moe_impl_class(quant_config)(
            layer_id=layer_id,
            top_k=self.top_k,
            num_experts=(
                self.expert_location_dispatch_info.num_physical_experts
                if use_eplb
                else config.num_experts
            ),
            uses_expert_location=use_eplb,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            quant_config=quant_config,
            prefix=add_prefix("experts", prefix),
            gemm1_clamp_limit=clamp_for("moe_expert_swiglu_clamp_limit_layerwise"),
            reduce_results=False,
        )
        self.shared_expert = None
        self.shared_expert_gate = None
        self.prefill_megamoe = None
        if config.shared_expert_intermediate_size:
            self.shared_expert = WelmSharedExpert(
                config,
                quant_config,
                add_prefix("shared_expert", prefix),
                clamp_for("shared_expert_swiglu_clamp_limit_layerwise"),
                self.ep,
            )
            if getattr(config, "has_shared_expert_gate", True):
                self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def topk(self, hidden, logits):
        if not hidden.shape[0]:
            weights = hidden.new_empty((0, self.top_k), dtype=torch.float32)
            ids = hidden.new_empty((0, self.top_k), dtype=torch.int32)
            return StandardTopKOutput(weights, ids, None)
        norm_type = 0 if self.score_func == "softmax" else (1 if self.renorm else 3)
        weights, ids, _ = torch.ops.npu.npu_moe_gating_top_k(
            logits,
            k=self.top_k,
            bias=self.expert_bias if self.use_bias else None,
            k_group=1,
            group_count=1,
            group_select_mode=0,
            renorm=int(self.renorm),
            norm_type=norm_type,
            out_flag=False,
            routed_scaling_factor=1.0,
            eps=1e-20,
        )
        if self.expert_location_dispatch_info is not None:
            ids = topk_ids_logical_to_physical(ids, self.expert_location_dispatch_info)
        return StandardTopKOutput(weights.float(), ids.int(), logits)

    def _record_expert_load(self, ids, padding_mask, received):
        recorder = get_global_expert_distribution_recorder()
        with recorder.with_current_layer(self.layer_id):
            # MegaMoE counts include padding. All EP ranks must use the same
            # source for a layer, including ranks whose own shard is full.
            if received is not None and padding_mask is None:
                parallel = get_parallel()
                counts = recorder.get_current_pass_local_count_buffer(
                    num_experts=self.experts.num_experts,
                    ep_rank=parallel.moe_ep_rank,
                    ep_size=parallel.moe_ep_size,
                )
                if (
                    counts is not None
                    and received.shape == counts.shape
                    and received.dtype == counts.dtype
                ):
                    counts.copy_(received)
                    return
            if padding_mask is not None:
                ids = ids.masked_fill(padding_mask, -1)
            recorder.on_select_experts(topk_ids=ids)

    def _forward_shared_expert(self, hidden):
        return self._apply_shared_gate(hidden, self.shared_expert(hidden))

    def _apply_shared_gate(self, hidden, shared):
        if self.shared_expert_gate is not None:
            shared = torch.sigmoid(self.shared_expert_gate(hidden)) * shared
        return shared

    def forward(
        self,
        hidden,
        mode,
        *,
        disable_shared_overlap=False,
        megamoe_rows=0,
        eplb_padding_mask=None,
        local_slice=None,
        final_residual=None,
    ):
        if mode == "standard" and not hidden.shape[0]:
            return hidden
        fused = megamoe_rows > 0 and self.prefill_megamoe is not None
        if fused:
            # The custom collective needs equal shard sizes even on idle ranks.
            local_rows = hidden.shape[0]
            hidden = _pad_rows(hidden, megamoe_rows)
        overlap_shared = (
            self.use_multi_stream
            and self.shared_expert is not None
            and hidden.shape[0] > 0
            and not disable_shared_overlap
            and not fused
        )
        shared = logits = None
        staged_shared = None
        if hidden.shape[0]:
            logits = torch.mm(hidden, self.router_weight_t, out_dtype=torch.float32)
            if overlap_shared and mode != "prefill":
                # Keep this main-stream copy alive until the shared stream rejoins.
                shared_input = hidden.clone()
                if self.ep and mode == "allreduce":
                    staged_shared = _WelmSharedExpertOverlap(self, shared_input)
                else:
                    shared = process_shared_expert(
                        shared_input, self._forward_shared_expert
                    )
        topk = self.topk(hidden, logits)
        received = None
        if fused:
            output, received = self.prefill_megamoe(
                hidden, topk.topk_ids, topk.topk_weights.bfloat16()
            )
        if self.expert_location_dispatch_info is not None and mode == "prefill":
            self._record_expert_load(topk.topk_ids, eplb_padding_mask, received)
        if fused:
            return output[:local_rows]
        if overlap_shared and mode == "prefill":
            # Launch after TopK to overlap AllGather, which only reads local rows.
            shared = process_shared_expert(hidden, self._forward_shared_expert)
        if self.ep and mode in ("allreduce", "low_latency", "allgather"):
            from sglang.srt.runtime_context import get_forward

            # Decode steps and the prefill Mirror layers name their transport
            # explicitly; the Ascend dispatcher owns dispatch and combine.
            with get_forward().scoped(ascend_ops_transport=mode):
                if staged_shared is None:
                    routed = self.experts(hidden, topk)
                else:
                    self.experts.set_overlap_args(None, {"welm_shared": staged_shared})
                    try:
                        routed = self.experts(hidden, topk)
                    finally:
                        self.experts.clear_overlap_args()
                    shared = staged_shared.output
        else:
            routed = self.experts(hidden, topk)
        if final_residual is not None:
            routed = routed.float() + final_residual.float()
        if self.shared_expert is not None and hidden.shape[0]:
            if overlap_shared:
                wait_share_stream()
                shared.record_stream(torch.get_device_module().current_stream())
            else:
                shared = self._forward_shared_expert(hidden)
            routed = routed + (shared.float() if final_residual is not None else shared)
        if not self.ep and get_parallel().moe_tp_size > 1:
            routed = get_parallel().moe_tp_group.all_reduce(routed)
        if local_slice is not None and not self.ep:
            routed = routed[local_slice]
        return routed


class WelmSharedExpert(nn.Module):
    def __init__(self, config, quant_config, prefix, limit, replicated):
        super().__init__()
        from sglang.srt.layers.activation import SiluAndMul

        group = "replicated" if replicated else "tp"
        dim = config.shared_expert_intermediate_size
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [dim, dim],
            bias=False,
            quant_config=quant_config,
            parallel_group=group,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            dim,
            config.hidden_size,
            bias=False,
            reduce_results=False,
            quant_config=quant_config,
            parallel_group=group,
            prefix=add_prefix("down_proj", prefix),
        )
        self.limit = limit
        self.activation = SiluAndMul()

    def forward(self, hidden):
        gate_up = self.gate_up_proj(hidden)[0]
        return self.down_proj(self.activate(gate_up))[0]

    def activate(self, gate_up):
        if self.limit is None:
            return self.activation(gate_up)
        gate, up = gate_up.chunk(2, -1)
        return F.silu(gate).clamp_(max=self.limit) * up.clamp(-self.limit, self.limit)


class _WelmSharedExpertOverlap:
    """Stage one shared expert across the AllReduce MoE call on the same side stream."""

    def __init__(self, moe: WelmMoE, hidden: torch.Tensor):
        self.moe = moe
        self.hidden = hidden
        self.intermediate, _ = process_shared_expert(
            hidden, moe.shared_expert.gate_up_proj
        )

    def run_activation(self):
        self.intermediate = process_shared_expert(
            self.intermediate, self.moe.shared_expert.activate
        )

    def run_down_proj(self):
        self.output = process_shared_expert(self.intermediate, self._down_proj)

    def _down_proj(self, act):
        shared = self.moe.shared_expert.down_proj(act)[0]
        return self.moe._apply_shared_gate(self.hidden, shared)


class WelmDecoderLayer(nn.Module):
    def __init__(
        self, config, layer_id, quant_config, prefix, windows, pairs, *, use_eplb
    ):
        super().__init__()
        self.layer_id = layer_id
        self.ppln = bool(
            getattr(config, "ppln", False)
            and layer_id not in getattr(config, "prenorm_layer_idx", ())
        )
        hidden = config.hidden_size
        head_dim = getattr(config, "head_dim", hidden // config.num_attention_heads)
        rope = getattr(config, "rope_parameters", None) or getattr(
            config, "rope_scaling", None
        )
        theta = (rope or {}).get("rope_theta", getattr(config, "rope_theta", 10000))
        if rope and (rope.get("rope_type") or rope.get("type")) == "default":
            rope = None
        bias = getattr(config, "qkv_bias", None)
        self.self_attn = WelmAttention(
            hidden,
            config.num_attention_heads,
            config.num_key_value_heads,
            head_dim,
            layer_id=layer_id,
            rope_theta=theta,
            rope_scaling=rope,
            compress=getattr(config, "rotary_compress", 1.0),
            max_position_embeddings=getattr(config, "max_position_embeddings", 8192),
            qkv_bias=getattr(config, "qkv_proj_bias", True) if bias is None else bias,
            out_bias=getattr(config, "out_proj_bias", False),
            qk_norm=getattr(config, "qk_norm", False),
            k_norm=getattr(config, "k_norm", False),
            qk_rope_head_dim=getattr(config, "qk_rope_head_dim", head_dim),
            sliding_window_size=windows[layer_id],
            enable_attn_sink_layerwise=getattr(
                config, "enable_attn_sink_layerwise", ()
            ),
            o_norm=getattr(config, "o_norm", False)
            and layer_id not in getattr(config, "prenorm_layer_idx", ()),
            rms_norm_eps=config.rms_norm_eps,
            quant_config=quant_config,
            prefix=add_prefix("self_attn", prefix),
        )
        self.self_attn.mirror_source = next(
            (s for s, target in pairs.items() if target == layer_id), None
        )
        self.self_attn.mirror_consumer = pairs.get(layer_id)
        from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
            NPUMXFP8LinearMethod,
        )

        projection = self.self_attn.qkv_proj
        method = getattr(
            getattr(projection, "scheme", None), "kernel", projection.quant_method
        )
        self.self_attn.is_mx = isinstance(method, NPUMXFP8LinearMethod)
        if not self.self_attn.is_mx and not isinstance(method, UnquantizedLinearMethod):
            raise ValueError("WeLM target QKV needs BF16 or W8A8_MXFP8 weights")
        self.input_layernorm = WelmV4FusedRMSNorm(hidden, eps=config.rms_norm_eps)
        self.post_attention_layernorm = WelmV4FusedRMSNorm(
            hidden, eps=config.rms_norm_eps
        )
        self.mlp = WelmMoE(
            config, layer_id, quant_config, add_prefix("mlp", prefix), use_eplb=use_eplb
        )

    def prepare_attention(self, hidden, residual):
        if not hidden.shape[0]:
            return hidden, hidden.float() if residual is None else residual
        if self.ppln:
            hidden, _, residual = self.input_layernorm(
                hidden,
                residual,
                residual_after_layernorm=True,
                clone_fp32_out=True,
                output_dtype=self.input_layernorm.weight.dtype,
            )
        else:
            hidden, residual = self.input_layernorm(hidden, residual)
        return hidden, residual

    def prepare_moe(self, partial, residual):
        if not partial.shape[0]:
            return partial, residual
        o_norm = self.self_attn.o_norm
        if self.ppln and o_norm is not None:
            hidden, residual, _ = mmq_style_norm_after_attn(
                partial,
                residual,
                o_norm.weight,
                self.post_attention_layernorm.weight,
                self.post_attention_layernorm.eps,
                return_fp32_out=False,
            )
        else:
            if o_norm is not None:
                partial, _ = o_norm(partial)
            hidden, residual, _ = self.post_attention_layernorm(
                partial, residual, clone_fp32_out=True
            )
        return hidden, residual


class _MirrorTailLogitsMetadata(LogitsMetadata):
    """The decoder already selected each request's final hidden row."""


class WelmLogitsProcessor(LogitsProcessor):
    def _get_pruned_states(
        self,
        hidden_states,
        hidden_states_before_norm,
        aux_hidden_states,
        logits_metadata,
    ):
        if (
            isinstance(logits_metadata, _MirrorTailLogitsMetadata)
            and logits_metadata.forward_mode.is_extend_without_speculative()
        ):
            return (
                hidden_states,
                hidden_states_before_norm,
                aux_hidden_states,
                None,
                None,
                [],
            )
        return super()._get_pruned_states(
            hidden_states, hidden_states_before_norm, aux_hidden_states, logits_metadata
        )


def _pad_rows(tensor, rows):
    if tensor.shape[0] < rows:
        tensor = F.pad(tensor, (0, 0, 0, rows - tensor.shape[0]))
    return tensor


class WelmModel(nn.Module):
    def __init__(self, config, quant_config, prefix):
        super().__init__()
        self.config = config
        self.enable_weight_prefetch = envs.SGLANG_NPU_WELMV4_WEIGHT_PREFETCH.get()
        self.parallel = parallel = get_parallel()
        if parallel.attn_cp_size != 1:
            raise ValueError(
                "WeLM target uses one context-parallel rank per attention replica"
            )
        if parallel.pp_size != 1:
            raise ValueError(
                "WeLM target Mirror source and consumer must share a pipeline stage"
            )
        if getattr(config, "scale_seq_times", 0):
            raise ValueError("WeLM target requires scale_seq_times=0")
        self.ep = parallel.moe_ep_size > 1
        if self.ep:
            if (
                parallel.moe_ep_size != parallel.tp_size
                or not get_moe_a2a_backend().is_ascend_ops()
            ):
                raise ValueError(
                    "WeLM expert parallelism requires TP=EP "
                    "and --moe-a2a-backend ascend_ops"
                )
            ops = get_moe_ascend_ops_config()
            if ops.uses_fused_op:
                raise ValueError("WeLM target EP does not support fused_op")
            if parallel.attn_dp_enabled and ops.prefill != "allgather":
                raise ValueError(
                    "WeLM target EP with attention DP requires prefill=allgather"
                )

            self.prefill_mode = ops.prefill
            self.decode_mode = ops.decode
            self.mirror_mode = ops.mirror or (
                "allgather" if parallel.attn_dp_enabled else "allreduce"
            )
            if parallel.attn_dp_enabled:
                if self.mirror_mode != "allgather":
                    raise ValueError(
                        "WeLM target EP with attention DP requires mirror=allgather"
                    )
                if self.decode_mode not in ("allgather", "low_latency"):
                    raise ValueError(
                        "WeLM target EP with attention DP requires "
                        "decode=allgather or low_latency"
                    )
            else:
                if self.mirror_mode != "allreduce":
                    raise ValueError(
                        "WeLM target EP with attention TP requires mirror=allreduce"
                    )
                if self.decode_mode not in ("allreduce", "low_latency"):
                    raise ValueError(
                        "WeLM target EP with attention TP requires "
                        "decode=allreduce or low_latency"
                    )

        # EP AllReduce uses the full TP group, which is also attention TP
        # whenever this transport is enabled. The two groups below may alias.
        parallel.attn_tp_group.enable_hccl_outplace_all_reduce()
        if not self.ep:
            parallel.moe_tp_group.enable_hccl_outplace_all_reduce()

        offload = get_exec().offload
        host = offload.ple_offload_embedding

        if host:
            from sglang.kernels.welm_kernels_npu.host_embedding_lookup import (
                host_embedding_lookup,
            )
            from sglang.srt.layers.vocab_parallel_embedding import (
                get_masked_input_and_mask,
                maybe_detect_oob,
            )
            from sglang.srt.models.qwen4_exp import Qwen4ExpPinnedHostEmbedding

            class WelmHostEmbedding(Qwen4ExpPinnedHostEmbedding):
                def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                    maybe_detect_oob(
                        input_ids,
                        0,
                        self.num_embeddings,
                        "VocabParallelEmbedding input id",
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

        def make_embedding(size, dim, table_name, weight_prefix=""):
            with torch.device("meta") if host else nullcontext():
                table = VocabParallelEmbedding(
                    size,
                    dim,
                    use_attn_tp_group=parallel.attn_dp_enabled,
                    prefix=weight_prefix,
                )
            if not host:
                return table
            from pathlib import Path

            from sglang.srt.models.qwen4_exp_ple_table import default_ple_table_dir

            if table.weight.dtype != torch.bfloat16:
                raise ValueError("WeLM host embedding lookup requires BF16 weights")
            # PLE accepts an optional scale. Both WeLM embedding types are BF16.
            table.register_buffer("weight_scale", None)
            directory = None
            if offload.ple_offload_backend == "file":
                root = offload.ple_offload_dir or default_ple_table_dir(
                    config._name_or_path
                )
                directory = str(Path(root) / table_name)
            return WelmHostEmbedding(
                table, backend=offload.ple_offload_backend, table_dir=directory
            )

        self.embed_tokens = make_embedding(
            config.vocab_size,
            config.hidden_size,
            "welm-base",
            add_prefix("embed_tokens", prefix),
        )
        self.oe_vocab_sizes = tuple(getattr(config, "oe_vocab_sizes", ()) or ())
        if self.oe_vocab_sizes:
            if (
                tuple(config.oe_grams) != (2, 2, 3, 3)
                or len(self.oe_vocab_sizes) != 4
                or config.oe_dim != 512
            ):
                raise ValueError(
                    "WeLM fused OE requires four width-512 (2,2,3,3) tables"
                )
            self.oe_embed = nn.ModuleList()
            self.oe_shards = []
            self.oe_tables = []
            for i, size in enumerate(self.oe_vocab_sizes):
                table = make_embedding(size, config.oe_dim, f"welm-oe-{i}")
                if table.weight.dtype != torch.bfloat16:
                    raise ValueError("WeLM fused OE tables require BF16")
                self.oe_embed.append(table)
                self.oe_tables.append(
                    table._npu_uva_table.device_ptr if host else table.weight
                )
                shard = table.shard_indices
                self.oe_shards.append(
                    (
                        shard.org_vocab_start_index,
                        shard.org_vocab_end_index,
                        shard.num_org_vocab_padding,
                        shard.added_vocab_start_index,
                        shard.added_vocab_end_index,
                    )
                )
            self.oe_gate_up_proj = ReplicatedLinear(
                2048, config.hidden_size, bias=False
            )

        source = getattr(config, "kv_mirror_imitated_layers", ()) or ()
        consumers = getattr(config, "kv_mirror_layers", ()) or ()
        logical = config.num_hidden_layers + (
            getattr(config, "num_nextn_predict_layers", 0) or 0
        )
        if (
            len(source) != len(set(source))
            or len(consumers) != len(set(consumers))
            or set(source).intersection(consumers)
        ):
            raise ValueError(
                "WeLM Mirror sources and consumers must be unique, disjoint layer IDs"
            )
        self.pairs = {}
        for s, t in zip(source, consumers, strict=True):
            if not 0 <= s < t < logical:
                raise ValueError(f"Invalid WeLM Mirror pair {s} -> {t}")
            if t < config.num_hidden_layers:
                self.pairs[s] = t
        self.first_mirror = min(self.pairs.values(), default=config.num_hidden_layers)
        self.has_mirror_tail = bool(self.pairs) and set(self.pairs.values()) == set(
            range(self.first_mirror, config.num_hidden_layers)
        )
        self.windows = get_welmv4_layerwise_sliding_windows(
            config, context_len=getattr(config, "context_len", None)
        )
        self.eplb_end = self.first_mirror if get_exec().moe.enable_eplb else 0
        self.layers = nn.ModuleList(
            WelmDecoderLayer(
                config,
                i,
                quant_config,
                add_prefix(f"layers.{i}", prefix),
                self.windows,
                self.pairs,
                use_eplb=i < self.eplb_end,
            )
            for i in range(config.num_hidden_layers)
        )
        self.norm = WelmV4FusedRMSNorm(config.hidden_size, config.rms_norm_eps)
        if self.eplb_end and (
            quant_config is not None or self.norm.weight.dtype != torch.bfloat16
        ):
            raise ValueError("WeLM EPLB requires unquantized BF16 weights")
        self.welm_megamoe = None
        if (
            self.ep
            and envs.WELM_NPU_USE_MEGAMOE.get()
            and self.norm.weight.dtype == torch.bfloat16
            and get_disagg().disaggregation_mode != "decode"
            and is_npu_arch35()
        ):
            from sglang.srt.hardware_backend.npu.moe.welm_megamoe import (
                WelmPrefillMegaMoE,
            )

            self.welm_megamoe = WelmPrefillMegaMoE(self)
        self.prefill_overlap = (
            WelmPrefillOverlap(parallel, self.layers)
            if parallel.attn_tp_size > 1 and (self.ep or parallel.attn_dp_size > 1)
            else None
        )

    def supports_mirror_prefill(self, runner):
        """Whether this runner supports WeLM two-graph prefill."""
        p = self.parallel
        moe_backend = get_moe_a2a_backend()
        return (
            self.has_mirror_tail
            and getattr(runner.attn_backend, "use_flash_attn", False)
            and runner.dtype == torch.bfloat16
            and runner.kv_cache_dtype == torch.bfloat16
            and p.pp_size == p.attn_cp_size == p.attn_dcp_size == 1
            and runner.spec_algorithm.is_none()
            and (moe_backend.is_none() or moe_backend.is_ascend_ops())
            and runner.lora_manager is None
            and not runner.server_args.enable_two_batch_overlap
        )

    def prefill_oe_ids(
        self, ids, batch: ForwardBatch, requests, max_req_len, output=None
    ):
        from sglang.kernels.welm_kernels_npu.oe_lookup import (
            welmv4_oe_hash_prefill_4way_npu,
        )

        info = batch.ngram_embedding_info
        return welmv4_oe_hash_prefill_4way_npu(
            ids,
            info.token_table,
            batch.req_pool_indices[:requests],
            batch.extend_start_loc[:requests],
            info.req_lens[:requests],
            info.column_starts[:requests],
            max_req_len=max_req_len,
            output=output,
            vocab_size=self.config.vocab_size,
            oe_vocab_sizes=self.oe_vocab_sizes,
        )

    def embed(self, ids, forward_batch, input_embeds, oe_ids=None):
        hidden = self.embed_tokens(ids) if input_embeds is None else input_embeds
        if (
            not self.oe_vocab_sizes
            or not ids.numel()
            or getattr(forward_batch, "_original_batch_size", None) == 0
        ):
            return hidden
        from sglang.kernels.welm_kernels_npu.oe_lookup import (
            welm_oe_hash_lookup_npu,
            welm_oe_lookup_npu,
        )

        if oe_ids is not None:
            out = hidden.new_empty((ids.numel(), 2048))
            welm_oe_lookup_npu(oe_ids, self.oe_tables, self.oe_shards, out)
            return self._combine_oe(hidden, out)
        info = forward_batch.ngram_embedding_info
        if info is None:
            raise ValueError(
                "WeLM OE tables require the request token history in ForwardBatch"
            )
        n = ids.numel()
        if forward_batch._original_num_tokens is not None:
            n = min(n, forward_batch._original_num_tokens)
        elif forward_batch.forward_mode.is_extend_without_speculative():
            n = min(n, sum(forward_batch.extend_seq_lens_cpu))
        if not n:
            return hidden
        requests = min(info.req_lens.numel(), forward_batch.req_pool_indices.numel(), n)
        if forward_batch._original_batch_size is not None:
            requests = min(requests, forward_batch._original_batch_size)
        # Decode fuses hashing with lookup. Prefill hashes by request segment.
        if forward_batch.forward_mode.is_decode():
            n = requests
        out = hidden.new_empty((n, 2048))
        if forward_batch.forward_mode.is_decode():
            welm_oe_hash_lookup_npu(
                ids[:n],
                info.token_table,
                forward_batch.req_pool_indices[:requests],
                info.column_starts[:requests],
                self.oe_tables,
                self.oe_shards,
                out,
                vocab_size=self.config.vocab_size,
                oe_vocab_sizes=self.oe_vocab_sizes,
            )
        else:
            hashed = self.prefill_oe_ids(
                ids[:n],
                forward_batch,
                requests,
                max(forward_batch.extend_seq_lens_cpu, default=0),
            )
            welm_oe_lookup_npu(hashed, self.oe_tables, self.oe_shards, out)
        result = self._combine_oe(hidden[:n], out)
        return result if n == hidden.shape[0] else torch.cat((result, hidden[n:]))

    def _combine_oe(self, hidden, out):
        if self.parallel.attn_tp_size > 1:
            out = self.parallel.attn_tp_group.all_reduce(out)
        return (hidden + self.oe_gate_up_proj(out)[0]) * 0.5

    def forward(
        self,
        ids,
        positions,
        forward_batch,
        input_embeds=None,
        *,
        prefill_graph=None,
        mirror_phase=False,
    ):
        from sglang.srt.layers.dp_attention import get_is_extend_in_batch
        from sglang.srt.runtime_context import get_forward

        parallel = self.parallel
        extend = forward_batch.forward_mode.is_extend_without_speculative()
        # Capture has no scheduler vote. Both prefill graph bodies use EXTEND.
        group_extend = (
            get_is_extend_in_batch()
            if parallel.attn_dp_enabled and prefill_graph is None
            else extend
        )
        row_metadata = forward_batch.welm_row_metadata
        if row_metadata is None:
            raise RuntimeError(
                "WeLM row metadata must be prepared before model forward"
            )
        megamoe_rows = 0
        if self.welm_megamoe is not None and group_extend and not mirror_phase:
            megamoe_rows = self.welm_megamoe.prefill_rows(forward_batch, prefill_graph)

        eplb_padding_mask = None
        if self.eplb_end and group_extend and not mirror_phase:
            geometry = row_metadata.normal
            real = forward_batch.global_num_token_non_padded_cpu
            if prefill_graph is not None:
                # The last RoPE tile boundary tracks real prompt rows on replay.
                real = get_attn_backend().forward_metadata.segment_tile_starts[-1:]
            elif real is None:
                real = ids.numel()
            if prefill_graph is not None or real != geometry.padded_rows:
                shard = geometry.residual_slice
                indices = torch.arange(
                    shard.start, shard.stop, device=ids.device, dtype=torch.int32
                )
                eplb_padding_mask = (indices >= real)[:, None]

        if mirror_phase:
            # The prompt already normalized and gathered the first consumer input.
            hidden, residual, positions = prefill_graph.mirror_inputs(
                forward_batch.batch_size
            )
            mirror_kv = None
            layers = self.layers[self.first_mirror :]
        else:
            oe_ids = (
                prefill_graph.oe_view(ids.numel())
                if prefill_graph is not None
                else None
            )
            hidden = self.embed(ids, forward_batch, input_embeds, oe_ids)
            residual = None
            mirror_kv = {}
            layers = self.layers
        tp = parallel.attn_tp_size
        rows = hidden.shape[0]
        # MAX_LEN can present a local Decode/Idle as EXTEND. Prompt graphs
        # instead use the fixed collective schedule of the captured bucket.
        overlap_buffers = None
        if (
            self.prefill_overlap is not None
            and group_extend
            and rows
            and not mirror_phase
            and not get_forward().sp_active
        ):
            local_mode = forward_batch._original_forward_mode
            if local_mode is None:
                local_mode = forward_batch.forward_mode
            if prefill_graph is not None:
                overlap_buffers = prefill_graph.overlap_buffers
            elif local_mode in (ForwardMode.EXTEND, ForwardMode.MIXED):
                overlap_buffers = {}
        previous_sharded = False
        tail = None
        for layer in layers:
            mirror = layer.layer_id >= self.first_mirror
            prefetch = (
                self.enable_weight_prefetch and rows > 0 and (not group_extend or mirror)
                and (prefill_graph is None or mirror_phase)
            )
            if prefetch:
                prepare_weight_cache(hidden, layer.self_attn.get_qkv_prefetch_weights())
            if not (mirror_phase and layer.layer_id == self.first_mirror):
                hidden, residual = layer.prepare_attention(hidden, residual)
            plan = None
            if overlap_buffers is not None and not mirror:
                plan = self.prefill_overlap.plan(
                    layer.self_attn, hidden, rows, previous_sharded, overlap_buffers
                )
            if previous_sharded and rows and (plan is None or not plan.gather_input):
                hidden = attn_tp_gather(hidden, owned=True)[:rows]
            if row_metadata.can_trim and layer.layer_id == self.first_mirror:
                if previous_sharded:
                    residual = attn_tp_gather(residual, owned=True)[:rows]
                    previous_sharded = False
                if prefill_graph is not None:
                    for source, consumer in self.pairs.items():
                        write_mirror_kv(
                            self.layers[consumer].self_attn,
                            positions,
                            mirror_kv.pop(source),
                        )
                    prefill_graph.finish_prompt(hidden, residual, positions)
                    return None
                tail = forward_batch.extend_seq_lens.cumsum(0) - 1
                hidden = hidden[tail]
                residual = residual[tail]
                rows = tail.numel()
            geometry = (
                row_metadata.mirror
                if group_extend and mirror
                else row_metadata.normal
            )
            row_sizes = geometry.attn_tp_row_sizes_cpu
            mode = "standard"
            if self.ep:
                mode = self.decode_mode
                if group_extend:
                    mode = self.mirror_mode if mirror else "prefill"
            # Non-EP DP attention gathers rows in the model; EP dispatch owns
            # any cross-rank MoE communication.
            cross_dp = parallel.attn_dp_size > 1 and not self.ep
            sharded = tp > 1 and (self.ep and mode != "allreduce" or cross_dp)
            if prefetch:
                wait_cmo_stream()
            partial = (
                layer.self_attn(
                    hidden,
                    positions,
                    forward_batch,
                    mirror_kv,
                    tail,
                    prefetch=prefetch,
                    plan=plan,
                )
                if rows
                else hidden
            )
            if prefetch:
                prepare_weight_cache(partial, layer.mlp.router_weight_t)
            shard_rows = geometry.shard_rows
            if sharded and rows:
                if plan is None or not plan.reduce_output:
                    partial = attn_tp_reduce_scatter(
                        _pad_rows(partial, geometry.padded_rows).contiguous()
                    )
                if not previous_sharded:
                    residual = _pad_rows(residual, geometry.padded_rows)[
                        geometry.residual_slice
                    ]
            else:
                if tp > 1 and rows:
                    partial = attn_tp_all_reduce(
                        partial, forward_batch, may_quantize=False
                    )
                if previous_sharded and rows:
                    residual = attn_tp_gather(residual, owned=True)[:rows]
            hidden, residual = layer.prepare_moe(partial, residual)
            if prefetch:
                wait_cmo_stream()
            # Single-rank exp rounds only after adding routed, residual and
            # shared in FP32 at the last layer.
            final = layer.layer_id == len(self.layers) - 1 and parallel.tp_size == 1
            if cross_dp:
                if geometry.max_rows:
                    gathered = parallel.tp_group.all_gather(
                        _pad_rows(hidden, geometry.max_rows).contiguous(), dim=0
                    )
                    hidden = layer.mlp(
                        gathered,
                        mode,
                        disable_shared_overlap=group_extend and not mirror,
                        local_slice=geometry.moe_local_slice,
                    )
            elif mode == "allgather":
                with get_forward().scoped(
                    ascend_ops_transport="allgather",
                    ascend_allgather_row_sizes=row_sizes,
                ):
                    hidden = layer.mlp(
                        hidden,
                        mode,
                        disable_shared_overlap=group_extend and not mirror,
                    )
            elif mode == "prefill":
                with get_forward().scoped(
                    is_extend_in_batch=True,
                    moe_input_attn_tp_sliced=sharded,
                    ascend_allgather_row_sizes=row_sizes,
                ):
                    hidden = layer.mlp(
                        hidden,
                        mode,
                        disable_shared_overlap=self.prefill_mode != "allgather",
                        megamoe_rows=megamoe_rows,
                        eplb_padding_mask=eplb_padding_mask,
                    )
            else:
                hidden = layer.mlp(
                    hidden,
                    mode,
                    disable_shared_overlap=group_extend and not mirror,
                    final_residual=residual if final else None,
                )
            if final:
                residual = None
                hidden = hidden.to(self.norm.weight.dtype)
            previous_sharded = sharded
        if hidden.shape[0]:
            if residual is None:
                hidden = self.norm(hidden)[0]
            elif (
                forward_batch.forward_mode.is_decode()
                and hidden.shape[1] == 2048
                and residual.dtype == torch.float32
            ):
                hidden, _ = welmv4_fused_rms_norm_residual_out_npu(
                    hidden.contiguous(),
                    residual.contiguous(),
                    self.norm.weight,
                    self.norm.eps,
                    hidden.dtype,
                    self.norm.num_sms // 8,
                    residual_output_dtype=self.norm.weight.dtype,
                )
            else:
                hidden = self.norm(
                    (hidden.float() + residual.float()).to(self.norm.weight.dtype)
                )[0]
        if previous_sharded and rows:
            hidden = attn_tp_gather(hidden, owned=True)[:rows]
        return hidden if mirror_phase else (hidden, tail is not None)


class WeLMV4MoeForCausalLM(nn.Module):
    fall_back_to_pt_during_load = False

    def __init__(self, config: PretrainedConfig, quant_config=None, prefix=""):
        super().__init__()
        if not is_npu():
            raise ValueError("WeLMv4 target requires the Ascend backend")
        if quant_config is not None and quant_config.get_name() != "modelslim":
            raise ValueError("WeLM target supports BF16 and ModelSlim W8A8_MXFP8")
        self.config = config
        self.model = WelmModel(config, quant_config, add_prefix("model", prefix))
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("lm_head", prefix),
            use_attn_tp_group=get_parallel().enable_dp_lm_head,
        )
        self.logits_processor = WelmLogitsProcessor(config)

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        moe = get_exec().moe
        if not moe.enable_eplb:
            return None
        disagg = get_disagg()
        if disagg.disaggregation_mode != "prefill" or disagg.enable_pd_role_switch:
            raise ValueError("WeLM EPLB requires a fixed PD prefill worker")
        parallel = get_parallel()
        if (
            parallel.nnodes != 1
            or parallel.pp_size != 1
            or parallel.attn_cp_size != 1
            or parallel.attn_dp_size != 1
            or parallel.tp_size != 4
            or parallel.moe_ep_size != 4
            or torch.distributed.get_world_size() != 4
            or moe.moe_a2a_backend != "ascend_ops"
            or moe.elastic_ep_backend is not None
        ):
            raise ValueError(
                "WeLM EPLB requires single-node TP=EP=WORLD=4, PP=CP=DP=1 "
                "and non-elastic ascend_ops"
            )
        redundant = moe.ep_num_redundant_experts
        if redundant < 0 or (config.num_experts + redundant) % parallel.moe_ep_size:
            raise ValueError(
                "WeLM EPLB requires non-negative --ep-num-redundant-experts "
                "and a total physical expert count divisible by EP size"
            )
        if (
            moe.init_expert_location != "trivial"
            or moe.ep_dispatch_algorithm != "static"
            or moe.expert_distribution_recorder_mode != "stat"
            or moe.eplb_rebalance_layers_per_chunk is not None
        ):
            raise ValueError(
                "WeLM EPLB requires trivial initial placement, "
                "static dispatch, stat recording and full-window rebalancing"
            )
        return ModelConfigForExpertLocation(
            num_layers=config.num_hidden_layers,
            num_logical_experts=config.num_experts,
        )

    @property
    def routed_experts_weights_of_layer(self):
        # Read the final storage after loading. Mirror keeps its original layout.
        weights = {}
        for i in range(self.model.eplb_end):
            experts = self.model.layers[i].mlp.experts
            weights[i] = [experts.w13_weight.data, experts.w2_weight.data]
        return weights

    def precompile_kernels_after_loading(self):
        if self.model.welm_megamoe is not None:
            self.model.welm_megamoe.prepare()

        if get_serving().skip_server_warmup:
            return

        from sglang.kernels.ops.sampling import argmax

        # Sampling sees every unpadded local BS. NPU row_argmax handles at most 384.
        max_bs = min(get_exec().graph.cuda_graph_config.decode.max_bs or 0, 384)
        max_requests = get_schedule().max_running_requests
        if max_requests is not None:
            max_bs = min(max_bs, max(1, max_requests // get_parallel().attn_dp_size))
        if not max_bs:
            return
        logits = self.model.norm.weight.new_zeros(
            (max_bs, self.config.vocab_size), dtype=torch.float32
        )
        for bs in range(1, max_bs + 1):
            argmax(logits[:bs])

    @property
    def start_layer(self):
        return 0

    @property
    def end_layer(self):
        return self.config.num_hidden_layers

    def get_attention_sliding_window_size(self):
        return max((w for w in self.model.windows if w >= 0), default=None)

    @torch.no_grad()
    def forward(
        self,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        pp_proxy_tensors=None,
    ):
        hidden, selected_tail = self.model(
            input_ids, positions, forward_batch, input_embeds
        )
        metadata = (
            _MirrorTailLogitsMetadata.from_forward_batch(forward_batch)
            if selected_tail
            else forward_batch
        )
        return self.logits_processor(input_ids, hidden, self.lm_head, metadata)

    @torch.no_grad()
    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked = (
            (".q_proj.", ".qkv_proj.", "q"),
            (".k_proj.", ".qkv_proj.", "k"),
            (".v_proj.", ".qkv_proj.", "v"),
            (".shared_expert.gate_proj.", ".shared_expert.gate_up_proj.", 0),
            (".shared_expert.up_proj.", ".shared_expert.gate_up_proj.", 1),
        )
        experts = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.num_experts,
        )
        params = dict(self.named_parameters())
        for name, weight in weights:
            # The checkpoint stores the fused OE projection under its original name.
            if name == "model.oe_up_proj.weight":
                name = "model.oe_gate_up_proj.weight"
            if (
                name.startswith("model.layers.")
                and int(name.split(".")[2]) >= self.config.num_hidden_layers
            ):
                continue
            if "rotary_emb.inv_freq" in name:
                continue
            if ".mlp.experts." in name:
                for param_name, ckpt_name, expert_id, shard_id in experts:
                    if ckpt_name in name:
                        target = name.replace(ckpt_name, param_name)
                        if target in params:
                            param = params[target]
                            param.weight_loader(
                                param,
                                weight,
                                target,
                                shard_id=shard_id,
                                expert_id=expert_id,
                            )
                        break
                continue
            for ckpt, packed, shard in stacked:
                if ckpt in name:
                    target = name.replace(ckpt, packed)
                    if target in params:
                        param = params[target]
                        param.weight_loader(param, weight, shard)
                    break
            else:
                if name in params:
                    param = params[name]
                    if name.endswith(".attn_sink"):
                        weight = weight.narrow(
                            0,
                            get_parallel().attn_tp_rank * param.numel(),
                            param.numel(),
                        )
                    getattr(param, "weight_loader", default_weight_loader)(
                        param, weight
                    )
        self.post_load_weights()

    @torch.no_grad()
    def post_load_weights(self):
        # Called by the normal loader before the mainline ModelSlim relayout.
        # Other loaders call this hook directly on their raw model tensors.
        for layer in self.model.layers:
            gate = layer.mlp.gate.weight.to(
                layer.post_attention_layernorm.weight.dtype
            ).t()
            if layer.mlp.router_weight_t is None:
                layer.mlp.router_weight_t = gate.contiguous()
            else:
                layer.mlp.router_weight_t.copy_(gate)
        for s, t in self.model.pairs.items():
            source, consumer = (
                self.model.layers[s].self_attn,
                self.model.layers[t].self_attn,
            )
            left, right = source.qkv_proj, consumer.qkv_proj
            if source.is_mx != consumer.is_mx:
                raise ValueError(
                    f"WeLM Mirror projections {s} and {t} must have the same quantization"
                )
            q = consumer.q_size
            if source.is_mx and (
                not hasattr(left, "weight_scale") or not hasattr(right, "weight_scale")
            ):
                raise RuntimeError(
                    "WeLM Mirror MXFP8 pairing requires raw checkpoint weight_scale before ModelSlim postprocessing"
                )

            def pair(a, b):
                return torch.cat((a, b[q:]), dim=0), b[:q].clone()

            sw, cw = pair(left.weight, right.weight)
            sb, cb = (
                pair(left.bias, right.bias) if right.bias is not None else (None, None)
            )
            if source.is_mx:
                attn_tp_size = self.model.parallel.attn_tp_size
                ss, cs = pair(left.weight_scale, right.weight_scale)
                for proj, weight, scale, bias, parts in (
                    (left, sw, ss, sb, [source.q_size] + [source.kv_size] * 4),
                    (right, cw, cs, cb, [q]),
                ):
                    proj.weight = nn.Parameter(weight, requires_grad=False)
                    proj.weight_scale = nn.Parameter(scale, requires_grad=False)
                    if bias is not None:
                        proj.bias = nn.Parameter(bias, requires_grad=False)
                    proj.output_partition_sizes = parts
                    proj.output_size_per_partition = sum(parts)
                    proj.output_sizes = [n * attn_tp_size for n in parts]
                    proj.output_size = sum(proj.output_sizes)
                source._kv_mirror_mxfp8_source_projection = True
            else:
                for attn, weight, bias in ((source, sw, sb), (consumer, cw, cb)):
                    if hasattr(attn, "qkv_proj_weight"):
                        attn.qkv_proj_weight.copy_(weight)
                        if bias is not None:
                            attn.qkv_proj_bias.copy_(bias)
                    else:
                        attn.register_buffer(
                            "qkv_proj_weight", weight.detach(), persistent=False
                        )
                        attn.register_buffer(
                            "qkv_proj_bias",
                            bias.detach() if bias is not None else None,
                            persistent=False,
                        )


EntryClass = WeLMV4MoeForCausalLM
