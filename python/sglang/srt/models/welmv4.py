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

import json
import os
from contextlib import nullcontext
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from sglang.srt.configs.model_config import get_welmv4_layerwise_sliding_windows
from sglang.srt.environ import envs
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
from sglang.srt.layers.logits_processor import (
    LogitsMetadata,
    LogitsProcessor,
    extend_reads_input_logprobs,
)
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
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.utils import is_npu
from sglang.srt.utils.device import async_h2d_tensor
from torch import nn
from transformers import PretrainedConfig

if is_npu():
    import torch_npu
    from sglang.kernels.welm_kernels_npu.norm import (
        WelmV4FusedRMSNorm,
        mmq_style_k_rms_norm,
        mmq_style_norm_after_attn,
        welmv4_fused_rms_norm_false_false_npu,
    )
    from sglang.kernels.welm_kernels_npu.sigmod_mul import inplace_sigmoid_mul_npu
    from sglang.kernels.welm_kernels_npu.welm_rope import (
        build_welmv4_rope_segment_tile_starts,
        welmv4_inplace_rope_npu,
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


@lru_cache(None)
def _get_welm_fused_qkv_program(
    device, qkv_width, num_slots, max_pos, positions_contiguous
):
    from sglang.kernels.welm_kernels_npu.fused_qkv_proj_norm_rope_cache import (
        compile_aot,
    )

    return compile_aot(
        qkv_width,
        num_slots,
        max_pos,
        return_v=True,
        positions_contiguous=positions_contiguous,
    )


@lru_cache(None)
def _get_welm_fused_qkv_mx_program(
    device, qkv_width, num_slots, max_pos, positions_contiguous
):
    from sglang.kernels.welm_kernels_npu.fused_qkv_proj_norm_rope_cache_mx import (
        compile_aot_mx,
    )

    return compile_aot_mx(
        qkv_width,
        num_slots,
        max_pos,
        return_v=True,
        positions_contiguous=positions_contiguous,
    )


_WELMV4_FUSED_QKV_DECODE_PROGRAMS = {}


@torch.compiler.disable
def _get_welm_fused_qkv_decode_program(
    device: Any,
    attn_tp_size: int,
    num_tokens: int,
    has_mirror: bool,
    num_slots: int,
    max_pos: int,
    *,
    mirror_input_strides: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None,
) -> Any:
    # M is the physical input size (B*D for Verify), not the live request count.
    # Programs share geometry across layers; weights and activations stay inputs.
    key = (
        device,
        attn_tp_size,
        num_tokens,
        has_mirror,
        num_slots,
        max_pos,
        mirror_input_strides,
    )
    program = _WELMV4_FUSED_QKV_DECODE_PROGRAMS.get(key)
    if program is None:
        if torch.npu.is_current_stream_capturing():
            # Ordinary graph warmup prepares/loads every captured shape.
            return None
        from cannbotdsl.ops.info import get_platform_info
        from sglang.kernels.welm_kernels_npu.decode_qkv import compile_qkv

        info = get_platform_info(stream=torch.npu.current_stream(device))
        if not info.available or info.cube_core_num < 1:
            raise RuntimeError("WeLM fused QKV requires the DSL NPU core budget")
        program = compile_qkv(
            num_slots,
            max_pos,
            tp_size=attn_tp_size,
            has_mirror=has_mirror,
            static_m=num_tokens,
            max_blocks=int(info.cube_core_num),
            mirror_consumer=mirror_input_strides is not None,
            mirror_k_stride=(
                None if mirror_input_strides is None else mirror_input_strides[0]
            ),
            mirror_v_stride=(
                None if mirror_input_strides is None else mirror_input_strides[1]
            ),
        )
        _WELMV4_FUSED_QKV_DECODE_PROGRAMS[key] = program
    return program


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

    def _try_npu_fused_qkv(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> Optional[
        Tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            Optional[torch.Tensor],
            Optional[torch.Tensor],
        ]
    ]:
        """Use dynamic-M TP4 projection or a fixed decode bucket at TP1/TP2."""
        num_tokens = hidden_states.shape[0]
        if num_tokens == 0:
            return None
        mode = forward_batch.forward_mode
        small_tp = self.fused_qkv_attn_tp_size in (1, 2)
        if small_tp and (
            mode not in (ForwardMode.DECODE,)
            or not isinstance(self.qkv_proj.quant_method, UnquantizedLinearMethod)
            or self.hidden_size != 2048
            or self.head_dim != 256
            or self.qk_rope_head_dim != 64
            or self.q_norm is not None
            or self.k_norm is None
            or not isinstance(self.rotary_emb, WelmV4InplaceRotaryEmbedding)
            or not self.rotary_emb.is_neox_style
        ):
            return None
        cos_sin_cache = self.rotary_emb.cos_sin_cache
        if mode in (ForwardMode.EXTEND, ForwardMode.MIXED):
            if mode == ForwardMode.EXTEND and forward_batch.batch_size == 1:
                # EP's suffix padding need not have the same RoPE as position 0:
                # its outputs are ignored and its KV writes use the dummy slot.
                # Only use per-row positions when extrapolating that suffix could
                # exceed the table. Read existing CPU metadata, not device scalars.
                positions_contiguous = (
                    forward_batch.extend_prefix_lens_cpu[0] + num_tokens
                    <= cos_sin_cache.shape[0]
                )
            else:
                # Each request has its own position range. Keep fused QKV
                # enabled, using the original per-row cos/sin loads.
                positions_contiguous = False
        elif mode in (ForwardMode.DECODE,):
            # Different requests can have unrelated decode positions.
            positions_contiguous = False
        else:
            return None

        has_mirror = self.mirror_consumer is not None
        weight = self.qkv_proj_weight if has_mirror else self.qkv_proj.weight
        # CANNBotDSL accepts plain tensors; do not bind/copy loader Parameters.
        weight = weight.data
        gamma = self.k_norm.weight.data.view(1, self.head_dim)
        if small_tp:
            tp = self.fused_qkv_attn_tp_size
            qw, kvw = (24 // tp) * 256, (2 // tp) * 256
            bias = self.qkv_proj_bias if has_mirror else self.qkv_proj.bias
            tensors = (
                (hidden_states, (num_tokens, 2048), torch.bfloat16),
                (weight, (qw + (4 if has_mirror else 2) * kvw, 2048), torch.bfloat16),
                (gamma, (1, 256), torch.bfloat16),
                (cos_sin_cache, (cos_sin_cache.shape[0], 64), torch.float32),
            )
            if (
                (self.q_size, self.kv_size) != (qw, kvw)
                or bias is not None
                or any(
                    tuple(t.shape) != shape
                    or t.dtype != dtype
                    or t.device != hidden_states.device
                    or not t.is_contiguous()
                    or torch_npu.get_npu_format(t) != 2
                    for t, shape, dtype in tensors
                )
            ):
                return None
        backend = get_attn_backend()
        k_cache, v_cache = backend.kv_layers.read(self.attn.layer_id).kv()
        if small_tp and (
            k_cache.shape != v_cache.shape
            or any(
                t.dtype != torch.bfloat16
                or t.device != hidden_states.device
                or not t.is_contiguous()
                or tuple(t.shape[-2:]) != (self.num_kv_heads, self.head_dim)
                or torch_npu.get_npu_format(t) not in (0, 2, 30)
                for t in (k_cache, v_cache)
            )
        ):
            return None
        # A TP1 physical slot contains both KV heads, never two token slots.
        k_cache = k_cache.view(-1, self.kv_size)
        v_cache = v_cache.view(-1, self.kv_size)
        slot_mapping = (
            backend.forward_metadata.swa_out_cache_loc
            if backend._is_swa_layer(self.attn)
            else backend.forward_metadata.full_out_cache_loc_int64
        )

        if small_tp:
            if any(
                t is None
                or t.shape != (num_tokens,)
                or t.device != hidden_states.device
                or t.dtype not in (torch.int32, torch.int64)
                or not t.is_contiguous()
                for t in (positions, slot_mapping)
            ):
                return None
            program = _get_welm_fused_qkv_decode_program(
                hidden_states.device,
                self.fused_qkv_attn_tp_size,
                num_tokens,
                has_mirror,
                k_cache.shape[0],
                cos_sin_cache.shape[0],
            )
            if program is None:
                return None
        else:
            program = _get_welm_fused_qkv_program(
                hidden_states.device,
                weight.shape[0],
                k_cache.shape[0],
                cos_sin_cache.shape[0],
                positions_contiguous,
            )

        q = hidden_states.new_empty((num_tokens, self.q_size))
        k = hidden_states.new_empty((num_tokens, self.kv_size))
        v = hidden_states.new_empty((num_tokens, self.kv_size))
        mirror_rows = num_tokens if has_mirror else 1
        mirror_k = hidden_states.new_empty((mirror_rows, self.kv_size))
        mirror_v = hidden_states.new_empty((mirror_rows, self.kv_size))
        args = (
            hidden_states,
            weight,
            gamma,
            positions.to(torch.int64),
            cos_sin_cache,
            slot_mapping.to(torch.int64),
            q,
            k,
            v,
            mirror_k,
            mirror_v,
            k_cache,
            v_cache,
            float(self.k_norm.eps),
        )
        program(
            *args,
        )
        return (
            q,
            k,
            v,
            mirror_k if has_mirror else None,
            mirror_v if has_mirror else None,
        )

    def _try_npu_fused_mirror_qkv(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        mirror_k: torch.Tensor,
        mirror_v: torch.Tensor,
    ):
        """Q-only projection plus consumer K norm/RoPE and physical KV writes."""
        num_tokens = hidden_states.shape[0]
        if (
            forward_batch.forward_mode not in (ForwardMode.DECODE,)
            or num_tokens == 0
            or not isinstance(self.qkv_proj.quant_method, UnquantizedLinearMethod)
            or self.hidden_size != 2048
            or self.head_dim != 256
            or self.qk_rope_head_dim != 64
            or self.q_norm is not None
            or self.k_norm is None
            or not isinstance(self.rotary_emb, WelmV4InplaceRotaryEmbedding)
            or not self.rotary_emb.is_neox_style
            or not hasattr(self, "qkv_proj_weight")
            or self.qkv_proj_bias is not None
        ):
            return None
        tp = self.fused_qkv_attn_tp_size
        q_width = (24 // tp) * 256
        kv_width = max(1, 2 // tp) * 256
        weight = self.qkv_proj_weight.data
        gamma = self.k_norm.weight.data.view(1, 256)
        cos_sin_cache = self.rotary_emb.cos_sin_cache
        tensors = (
            (hidden_states, (num_tokens, 2048), torch.bfloat16),
            (weight, (q_width, 2048), torch.bfloat16),
            (gamma, (1, 256), torch.bfloat16),
            (cos_sin_cache, (cos_sin_cache.shape[0], 64), torch.float32),
        )
        if (self.q_size, self.kv_size) != (q_width, kv_width) or any(
            tuple(t.shape) != shape
            or t.dtype != dtype
            or t.device != hidden_states.device
            or not t.is_contiguous()
            or torch_npu.get_npu_format(t) != 2
            for t, shape, dtype in tensors
        ):
            return None
        # Source fusion produces packed rows; the unfused source produces
        # split views. Specialize their actual row strides without copies.
        if any(
            tuple(t.shape) != (num_tokens, kv_width)
            or t.dtype != torch.bfloat16
            or t.device != hidden_states.device
            or t.stride(-1) != 1
            or t.stride(0) < kv_width
            or torch_npu.get_npu_format(t) != 2
            for t in (mirror_k, mirror_v)
        ):
            return None
        backend = get_attn_backend()
        k_cache, v_cache = backend.kv_layers.read(self.attn.layer_id).kv()
        if k_cache.shape != v_cache.shape or any(
            t.dtype != torch.bfloat16
            or t.device != hidden_states.device
            or not t.is_contiguous()
            or tuple(t.shape[-2:]) != (self.num_kv_heads, self.head_dim)
            or torch_npu.get_npu_format(t) not in (0, 2, 30)
            for t in (k_cache, v_cache)
        ):
            return None
        k_cache = k_cache.view(-1, kv_width)
        v_cache = v_cache.view(-1, kv_width)
        if backend._is_swa_layer(self.attn):
            slot_mapping = backend.forward_metadata.swa_out_cache_loc
        else:
            slot_mapping = backend.forward_metadata.full_out_cache_loc_int64
            if slot_mapping is None:
                slot_mapping = forward_batch.out_cache_loc
        if any(
            t is None
            or t.shape != (num_tokens,)
            or t.device != hidden_states.device
            or t.dtype not in (torch.int32, torch.int64)
            or not t.is_contiguous()
            for t in (positions, slot_mapping)
        ):
            return None
        program = _get_welm_fused_qkv_decode_program(
            hidden_states.device,
            tp,
            num_tokens,
            False,
            k_cache.shape[0],
            cos_sin_cache.shape[0],
            mirror_input_strides=(tuple(mirror_k.stride()), tuple(mirror_v.stride())),
        )
        if program is None:
            return None
        q = hidden_states.new_empty((num_tokens, q_width))
        k = hidden_states.new_empty((num_tokens, kv_width))
        v = hidden_states.new_empty((num_tokens, kv_width))
        program(
            hidden_states,
            weight,
            gamma,
            positions.to(torch.int64),
            cos_sin_cache,
            slot_mapping.to(torch.int64),
            q,
            k,
            v,
            mirror_k,
            mirror_v,
            k_cache,
            v_cache,
            float(self.k_norm.eps),
        )
        return q, k, v, None, None

    def _try_npu_fused_qkv_mxfp8(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> Optional[
        Tuple[
            Tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                Optional[torch.Tensor],
                Optional[torch.Tensor],
            ],
            Optional[torch.Tensor],
            bool,
        ]
    ]:
        """Run the ordinary TP4 MXFP8 projection and cache writer."""
        # The new TP1/TP2 kernel is BF16. Preserve the existing TP4 MX ABI.
        if self.fused_qkv_attn_tp_size != 4:
            return None
        local_rows = hidden_states.shape[0]
        if local_rows == 0:
            return None
        mode = forward_batch.forward_mode
        if mode not in (
            ForwardMode.EXTEND,
            ForwardMode.MIXED,
            ForwardMode.DECODE,
        ):
            return None

        num_tokens = local_rows
        cos_sin_cache = self.rotary_emb.cos_sin_cache
        positions_contiguous = (
            mode == ForwardMode.EXTEND
            and forward_batch.batch_size == 1
            and forward_batch.extend_prefix_lens_cpu[0] + num_tokens
            <= cos_sin_cache.shape[0]
        )
        has_mirror = getattr(self, "_kv_mirror_mxfp8_source_projection", False)
        # Weight postprocessing stores transpose views. Undo those views, then
        # reinterpret bytes without copying or modifying the fallback weights.
        weight = self.qkv_proj.weight.data.transpose(0, 1).view(torch.int8)
        weight_scale = self.qkv_proj.weight_scale_inv.data.transpose(0, 1).view(
            torch.int8
        )
        gamma = self.k_norm.weight.data.view(1, self.head_dim)
        backend = get_attn_backend()
        k_cache, v_cache = backend.kv_layers.read(self.attn.layer_id).kv()
        k_cache = k_cache.view(-1, self.head_dim)
        v_cache = v_cache.view(-1, self.head_dim)
        slots = (
            backend.forward_metadata.swa_out_cache_loc
            if backend._is_swa_layer(self.attn)
            else backend.forward_metadata.full_out_cache_loc_int64
        )
        program = _get_welm_fused_qkv_mx_program(
            hidden_states.device,
            weight.shape[0],
            k_cache.shape[0],
            cos_sin_cache.shape[0],
            positions_contiguous,
        )
        positions = positions.to(torch.int64)
        slots = slots.to(torch.int64)
        quantized_x, x_scale = torch.ops.npu.npu_dynamic_mx_quant(
            hidden_states, dst_type=torch.float8_e4m3fn
        )
        output_kwargs = dict(device=hidden_states.device, dtype=hidden_states.dtype)
        q = torch.empty((num_tokens, self.q_size), **output_kwargs)
        k = torch.empty((num_tokens, self.kv_size), **output_kwargs)
        v = torch.empty((num_tokens, self.kv_size), **output_kwargs)
        mirror_rows = num_tokens if has_mirror else 1
        mirror_k = torch.empty((mirror_rows, self.kv_size), **output_kwargs)
        mirror_v = torch.empty((mirror_rows, self.kv_size), **output_kwargs)
        program(
            quantized_x.view(torch.int8),
            x_scale.view(torch.int8),
            weight,
            weight_scale,
            gamma,
            positions,
            cos_sin_cache,
            slots,
            q,
            k,
            v,
            mirror_k,
            mirror_v,
            k_cache,
            v_cache,
            float(self.k_norm.eps),
        )
        return (
            q,
            k,
            v,
            mirror_k if has_mirror else None,
            mirror_v if has_mirror else None,
        )

    def forward(self, hidden, positions, batch, mirror_kv, tail, tiles):
        md = get_attn_backend().forward_metadata
        # A fused launch writes every projected row. Eager DP can pad hidden
        # past the number of physical KV slots; use the unfused writer there.
        group = get_parallel()
        tp = self.fused_qkv_attn_tp_size
        eligible = (
            self.fused_qkv
            and tp in (1, 2, 4)
            and self.hidden_size == 2048
            and self.head_dim == 256
            and self.qk_rope_head_dim == 64
            and self.q_norm is None
            and self.k_norm is not None
            and self.q_size == 24 // tp * 256
            and self.kv_size == max(1, 2 // tp) * 256
            and self.qkv_proj.bias is None
            and hidden.dtype == torch.bfloat16
            and self.rotary_emb.cos_sin_cache.dtype == torch.float32
            and self.k_norm.weight.dtype == torch.bfloat16
            and md.full_out_cache_loc_int64.numel() == hidden.shape[0]
            and (
                batch.forward_mode.is_decode()
                or (tp == 4 and not group.attn_dp_enabled)
            )
        )
        fused = None
        if self.mirror_source is not None:
            k, v = mirror_kv.pop(self.mirror_source)
            if eligible and batch.forward_mode.is_decode() and not self.is_mx:
                fused = self._try_npu_fused_mirror_qkv(positions, hidden, batch, k, v)
            if fused is None:
                q = (
                    self.qkv_proj(hidden)[0]
                    if self.is_mx
                    else F.linear(hidden, self.qkv_proj_weight, self.qkv_proj_bias)
                )
        else:
            if eligible:
                if self.is_mx:
                    fused = self._try_npu_fused_qkv_mxfp8(positions, hidden, batch)
                else:
                    fused = self._try_npu_fused_qkv(positions, hidden, batch)
            if fused is None:
                if self.mirror_consumer is None:
                    q, k, v = self.qkv_proj(hidden)[0].split(
                        [self.q_size, self.kv_size, self.kv_size], -1
                    )
                else:
                    packed = (
                        self.qkv_proj(hidden)[0]
                        if self.is_mx
                        else F.linear(hidden, self.qkv_proj_weight, self.qkv_proj_bias)
                    )
                    q, k, v, raw_k, raw_v = packed.split(
                        [self.q_size] + [self.kv_size] * 4, -1
                    )
                    mirror_kv[self.layer_id] = (raw_k, raw_v)
        if fused is None:
            if self.q_norm is not None:
                q = self.q_norm(q.reshape(-1, self.num_heads, self.head_dim))[0]
            q = q.contiguous()
            if self.k_norm is not None:
                k = mmq_style_k_rms_norm(
                    k.reshape(-1, self.num_kv_heads, self.head_dim).contiguous(),
                    self.k_norm.weight,
                    self.k_norm.eps,
                )
            q, k = self.rotary_emb.forward_npu(
                positions,
                q,
                k,
                last_index=tail,
                positions_are_contiguous=batch.batch_size == 1
                and batch.forward_mode.is_extend_without_speculative()
                and positions.numel() == md.real_tokens,
                segment_tile_starts=tiles,
            )
        else:
            q, k, v, raw_k, raw_v = fused
            if raw_k is not None:
                mirror_kv[self.layer_id] = (raw_k, raw_v)
        # The Mirror suffix can have B query rows and T KV rows. The ordinary
        # RadixAttention padding wrapper assumes identical leading dimensions.
        out = get_attn_backend().forward(
            q,
            k,
            v,
            self.attn,
            batch,
            save_kv_cache=fused is None,
            sinks=self.attn_sink,
            mirror_prefill=tail is not None,
        )
        gate = self.gate_proj(hidden)[0].unsqueeze(-1)
        inplace_sigmoid_mul_npu(gate, out.view(-1, self.num_heads, self.head_dim))
        return self.o_proj(out.reshape(hidden.shape[0], self.q_size))[0]


class WelmMoE(nn.Module):
    def __init__(self, config, layer_id, quant_config, prefix):
        super().__init__()
        parallel = get_parallel()
        self.ep = parallel.moe_ep_size > 1
        self.top_k = config.num_experts_per_tok
        self.renorm = config.norm_topk_prob
        self.score_func = getattr(config, "router_score_func", "softmax")
        self.use_bias = config.moe_routing_type == "expert_bias"
        self.layer_id = layer_id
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

        self.experts = get_moe_impl_class(quant_config)(
            layer_id=layer_id,
            top_k=self.top_k,
            num_experts=config.num_experts,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            quant_config=quant_config,
            prefix=add_prefix("experts", prefix),
            gemm1_clamp_limit=clamp_for("moe_expert_swiglu_clamp_limit_layerwise"),
            reduce_results=False,
        )
        self.shared_expert = None
        self.shared_expert_gate = None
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

    def route(self, hidden):
        if not hidden.shape[0]:
            weights = hidden.new_empty((0, self.top_k), dtype=torch.float32)
            ids = hidden.new_empty((0, self.top_k), dtype=torch.int32)
            return StandardTopKOutput(weights, ids, None)
        logits = torch.mm(hidden, self.router_weight_t, out_dtype=torch.float32)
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
        return StandardTopKOutput(weights.float(), ids.int(), logits)

    def forward(
        self, hidden, mode, *, local_slice=None, final_residual=None, mc2_capacity=None
    ):
        if mode == "standard" and not hidden.shape[0]:
            return hidden
        topk = self.route(hidden)
        if mode in ("local_sort", "low_latency"):
            dispatcher = self.experts.dispatcher
            if mode == "local_sort":
                dispatched = dispatcher.dispatch_replicated(hidden, topk)
            else:
                dispatched = dispatcher.dispatch_low_latency(
                    hidden, topk, padded_bs=mc2_capacity
                )
            combined = self.experts.run_moe_core(dispatched)
            if mode == "local_sort":
                routed = get_parallel().moe_ep_group.all_reduce(combined.hidden_states)
            else:
                routed = dispatcher.combine(combined)
        else:
            routed = self.experts(hidden, topk)
        if local_slice is not None and self.ep:
            # The replicated shared expert only serves rows owned by this rank.
            hidden, routed = hidden[local_slice], routed[local_slice]
        if final_residual is not None:
            routed = routed.float() + final_residual.float()
        if self.shared_expert is not None and hidden.shape[0]:
            shared = self.shared_expert(hidden)
            if self.shared_expert_gate is not None:
                shared = torch.sigmoid(self.shared_expert_gate(hidden)) * shared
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
        if self.limit is None:
            act = self.activation(gate_up)
        else:
            gate, up = gate_up.chunk(2, -1)
            act = F.silu(gate).clamp_(max=self.limit) * up.clamp(
                -self.limit, self.limit
            )
        return self.down_proj(act)[0]


class WelmDecoderLayer(nn.Module):
    def __init__(self, config, layer_id, quant_config, prefix, windows, pairs):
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
        self.mlp = WelmMoE(config, layer_id, quant_config, add_prefix("mlp", prefix))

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

            self.decode_mode = ops.decode
            self.mirror_mode = ops.mirror or getattr(
                config, "welm_mirror_moe_transport", "local_sort"
            )
            # Older checkpoints and launches may set decode on the HF config.
            # An explicit backend choice wins, including the default low_latency.
            if hasattr(config, "welm_decode_moe_transport"):
                raw = (get_exec().moe.moe_ascend_ops_config or "").strip()
                if "decode" not in json.loads(raw or "{}"):
                    self.decode_mode = config.welm_decode_moe_transport
            if (
                self.decode_mode not in ops.WELM_TRANSPORTS
                or self.mirror_mode not in ops.WELM_TRANSPORTS
            ):
                raise ValueError(
                    "WeLM decode and mirror must be low_latency or local_sort"
                )

        offload = get_exec().offload
        host = offload.ple_offload_embedding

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

            from sglang.srt.hardware_backend.npu.welm_embedding import WelmHostEmbedding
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
        self.prunable = bool(self.pairs) and set(self.pairs.values()) == set(
            range(self.first_mirror, config.num_hidden_layers)
        )
        self.windows = get_welmv4_layerwise_sliding_windows(
            config, context_len=getattr(config, "context_len", None)
        )
        self.layers = nn.ModuleList(
            WelmDecoderLayer(
                config,
                i,
                quant_config,
                add_prefix(f"layers.{i}", prefix),
                self.windows,
                self.pairs,
            )
            for i in range(config.num_hidden_layers)
        )
        self.norm = WelmV4FusedRMSNorm(config.hidden_size, config.rms_norm_eps)

    def embed(self, ids, fb, input_embeds):
        hidden = self.embed_tokens(ids) if input_embeds is None else input_embeds
        if (
            not self.oe_vocab_sizes
            or not ids.numel()
            or getattr(fb, "_original_batch_size", None) == 0
        ):
            return hidden
        from sglang.kernels.welm_kernels_npu.oe_lookup import (
            welm_oe_hash_lookup_npu,
            welm_oe_lookup_npu,
            welmv4_oe_hash_prefill_4way_npu,
        )

        info = fb.ngram_embedding_info
        if info is None:
            raise ValueError(
                "WeLM OE tables require the request token history in ForwardBatch"
            )
        n = ids.numel()
        if fb._original_num_tokens is not None:
            n = min(n, fb._original_num_tokens)
        elif fb.forward_mode.is_extend_without_speculative():
            n = min(n, sum(fb.extend_seq_lens_cpu))
        if not n:
            return hidden
        requests = min(info.req_lens.numel(), fb.req_pool_indices.numel(), n)
        if fb._original_batch_size is not None:
            requests = min(requests, fb._original_batch_size)
        req_ids = fb.req_pool_indices[:requests]
        cols = info.column_starts[:requests]
        if fb.forward_mode.is_decode():
            n = requests
        out = hidden.new_empty((n, 2048))
        if fb.forward_mode.is_decode():
            welm_oe_hash_lookup_npu(
                ids[:n],
                info.token_table,
                req_ids,
                cols,
                self.oe_tables,
                self.oe_shards,
                out,
                vocab_size=self.config.vocab_size,
                oe_vocab_sizes=self.oe_vocab_sizes,
            )
        else:
            hashed = welmv4_oe_hash_prefill_4way_npu(
                ids[:n],
                info.token_table,
                req_ids,
                fb.extend_start_loc[:requests],
                info.req_lens[:requests],
                cols,
                max_req_len=max(fb.extend_seq_lens_cpu, default=0),
                vocab_size=self.config.vocab_size,
                oe_vocab_sizes=self.oe_vocab_sizes,
            )
            welm_oe_lookup_npu(hashed, self.oe_tables, self.oe_shards, out)
        if self.parallel.attn_tp_size > 1:
            out = self.parallel.attn_tp_group.all_reduce(out)
        result = (hidden[:n] + self.oe_gate_up_proj(out)[0]) * 0.5
        return result if n == hidden.shape[0] else torch.cat((result, hidden[n:]))

    def forward(self, ids, positions, fb, input_embeds=None):
        from sglang.srt.layers.dp_attention import get_is_extend_in_batch
        from sglang.srt.runtime_context import get_forward

        hidden = self.embed(ids, fb, input_embeds)
        parallel = self.parallel
        tp, rank = parallel.attn_tp_size, parallel.attn_tp_rank
        extend = fb.forward_mode.is_extend_without_speculative()
        group_extend = (
            get_is_extend_in_batch() if parallel.attn_dp_enabled else extend
        )
        rows = hidden.shape[0]
        can_trim = (
            extend
            and rows > 0
            and self.prunable
            and self.first_mirror < len(self.layers)
            and not extend_reads_input_logprobs(fb)
        )
        dp = parallel.attn_dp_size > 1
        dp_rows = fb.global_num_tokens_padded_cpu or fb.global_num_tokens_cpu or [rows]
        # Prefix rows already include the scheduler's physical DP padding. RS
        # gives every attention-TP peer ceil(rows / tp) rows, including its tail.
        prefix_rows = (
            [(n + tp - 1) // tp for n in dp_rows for _ in range(tp)]
            if dp
            else [(rows + tp - 1) // tp] * tp
        )
        suffix_rows = prefix_rows
        if group_extend and self.prunable and self.first_mirror < len(self.layers):
            n = fb.batch_size if can_trim else rows
            own = (n + tp - 1) // tp
            if dp:
                # Only eager Mirror handoff needs new sizes. A rank requesting
                # input logprobs keeps all its rows while another can trim to B.
                # Exchange one host integer per rank once across all suffix layers.
                import torch.distributed as dist

                local = torch.tensor([own], dtype=torch.int64, device="cpu")
                counts = torch.empty(parallel.tp_size, dtype=torch.int64, device="cpu")
                dist.all_gather_into_tensor(
                    counts, local, group=parallel.tp_group.cpu_group
                )
                suffix_rows = counts.tolist()
            else:
                suffix_rows = [own] * tp
        mc2_limit = (
            envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.get()
            if self.ep
            else None
        )
        if (
            self.ep
            and not group_extend
            and self.decode_mode == "low_latency"
            and mc2_limit
            and max(prefix_rows) > mc2_limit
        ):
            raise ValueError(
                f"WeLM decode needs {max(prefix_rows)} rows per rank, exceeding MC2 capacity {mc2_limit}"
            )
        residual = None
        previous_sharded = False
        mirror_kv = {}
        tiles = tail = None
        if extend and rows and fb.batch_size > 1:
            starts = build_welmv4_rope_segment_tile_starts(
                fb.extend_seq_lens_cpu,
                batch_size=fb.batch_size,
                num_position_tokens=positions.numel(),
                ordinary_prefill=True,
            )
            if starts is not None:
                tiles = async_h2d_tensor(
                    torch.tensor(starts, dtype=torch.int32, device="cpu"),
                    positions.device,
                )
        for layer in self.layers:
            hidden, residual = layer.prepare_attention(hidden, residual)
            if previous_sharded and rows:
                hidden = attn_tp_gather(hidden, owned=True)[:rows]
            contract = can_trim and layer.layer_id == self.first_mirror
            if contract:
                tail = fb.extend_seq_lens.cumsum(0) - 1
                hidden = hidden[tail]
                if previous_sharded:
                    residual = attn_tp_gather(residual, owned=True)[:rows]
                    previous_sharded = False
                residual = residual[tail]
                rows = tail.numel()
            suffix = layer.layer_id >= self.first_mirror
            row_sizes = suffix_rows if group_extend and suffix else prefix_rows
            max_rows = max(row_sizes)
            mode = "standard"
            if self.ep:
                mode = self.decode_mode
                if group_extend:
                    mode = self.mirror_mode if suffix else "prefill"
                    if mode == "low_latency" and mc2_limit and max_rows > mc2_limit:
                        mode = "prefill"
            # Local sort needs one common row order on all EP ranks. With DP
            # distinct attention replicas contribute their own request segments.
            cross_dp = parallel.attn_dp_size > 1 and (
                mode == "local_sort" or not self.ep
            )
            sharded = tp > 1 and (self.ep and mode != "local_sort" or cross_dp)
            partial = (
                layer.self_attn(hidden, positions, fb, mirror_kv, tail, tiles)
                if rows
                else hidden
            )
            shard_rows = (rows + tp - 1) // tp
            if sharded and rows:
                partial = attn_tp_reduce_scatter(
                    _pad_rows(partial, shard_rows * tp).contiguous()
                )
                if not previous_sharded:
                    residual = _pad_rows(residual, shard_rows * tp)[
                        rank * shard_rows : (rank + 1) * shard_rows
                    ]
            else:
                if tp > 1 and rows:
                    partial = attn_tp_all_reduce(partial, fb, may_quantize=False)
                if previous_sharded and rows:
                    residual = attn_tp_gather(residual, owned=True)[:rows]
            hidden, residual = layer.prepare_moe(partial, residual)
            # Single-rank exp rounds only after adding routed, residual and
            # shared in FP32 at the last layer.
            final = layer.layer_id == len(self.layers) - 1 and parallel.tp_size == 1
            if cross_dp:
                width = max_rows
                local_n = hidden.shape[0]
                if width:
                    gathered = parallel.tp_group.all_gather(
                        _pad_rows(hidden, width).contiguous(), dim=0
                    )
                    offset = parallel.tp_rank * width
                    hidden = layer.mlp(
                        gathered, mode, local_slice=slice(offset, offset + local_n)
                    )
            elif mode == "prefill":
                with get_forward().scoped(
                    is_extend_in_batch=True,
                    moe_input_attn_tp_sliced=sharded,
                    ascend_allgather_row_sizes=row_sizes,
                ):
                    hidden = layer.mlp(hidden, mode)
            else:
                hidden = layer.mlp(
                    hidden,
                    mode,
                    final_residual=residual if final else None,
                    mc2_capacity=(mc2_limit or max(1, max_rows))
                    if mode == "low_latency"
                    else None,
                )
            if final:
                residual = None
                hidden = hidden.to(self.norm.weight.dtype)
            previous_sharded = sharded
        if hidden.shape[0]:
            if residual is None:
                hidden = self.norm(hidden)[0]
            elif (
                fb.forward_mode.is_decode()
                and hidden.shape[1] == 2048
                and residual.dtype == torch.float32
            ):
                hidden, _ = welmv4_fused_rms_norm_false_false_npu(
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
        return hidden, tail is not None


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
                    proj.output_sizes = [n * proj.tp_size for n in parts]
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
