from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional

import torch
import torch_npu
from sgl_kernel_npu.attention.sinks_attention import (
    attention_sinks_prefill_triton,
    attention_sinks_triton,
)

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.attention.ascend_torch_native_backend import (
    AscendTorchNativeAttnBackend,
)
from sglang.srt.hardware_backend.npu.attention.mla_preprocess import (
    is_fia_nz,
    is_mla_preprocess_enabled,
)
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.dsa.utils import is_dsa_enable_prefill_cp
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.layers.utils.cp_utils import cp_all_gather_rerange_kv_cache
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.runtime_context import get_flags, get_spec
from sglang.srt.speculative.spec_info import SpecInput, SpecInputType
from sglang.srt.utils import get_bool_env_var, get_current_device_stream_fast

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner

import logging

import numpy as np

from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)
FULL_ATTENTION_WINDOW = 2147483647


def _load_welm_full_sink_attention_ops():
    """Import the standalone Triton module only on the NPU execution path.

    Keeping this lazy preserves CPU-only config/unit-test imports where the
    Ascend Triton package is intentionally unavailable.
    """
    from sglang.srt.hardware_backend.npu.attention.sink_full_attention import (
        paged_attention_decode_impl,
    )
    from sglang.srt.hardware_backend.npu.attention.welmv4_sink_prefill_attention import (
        paged_attention_prefill_impl,
        paged_attention_prefill_prepare,
    )

    return (
        paged_attention_prefill_prepare,
        paged_attention_prefill_impl,
        paged_attention_decode_impl,
    )


def _load_welm_swa_sink_attention_ops():
    """Load the dedicated paged SWA+Sink Triton wrappers lazily."""
    from sglang.srt.hardware_backend.npu.attention.sink_full_attention import (
        swa_paged_decode_impl,
    )
    from sglang.srt.hardware_backend.npu.attention.welmv4_sink_prefill_attention import (
        swa_paged_prefill_impl,
    )

    return swa_paged_prefill_impl, swa_paged_decode_impl


def _is_dflash_verify(spec_info: Optional[SpecInput]) -> bool:
    return (
        spec_info is not None
        and spec_info.spec_input_type == SpecInputType.DFLASH_VERIFY
    )


def _expand_dsa_sparse_indices(topk_indices: torch.Tensor) -> torch.Tensor:
    """Expand [T, K] to [T, 1, K] for NPU sparse attention."""
    if topk_indices.dim() == 2:
        return topk_indices.unsqueeze(-2)
    return topk_indices


def _reshape_kv_for_fia_nz(
    tensor: torch.Tensor, num_heads: int, head_dim: int, page_size: int
) -> torch.Tensor:
    """Reshapes a tensor for FIA NZ format."""
    return tensor.view(-1, 1, num_heads * head_dim // 16, page_size, 16)


@dataclass
class ForwardMetadata:

    # calculated map for kv positions [bs * maxseqlen]
    block_tables: Optional[torch.Tensor] = None

    # mapped block_tables for swa
    block_tables_swa: Optional[torch.Tensor] = None

    # pre-translated full->SWA write target for SWAKVPool.set_kv_buffer
    swa_out_cache_loc: Optional[torch.Tensor] = None

    # One INT64 Full write-slot view per decode/verify step, shared by layers.
    # Graph captures retain this storage; replay refreshes its contents.
    full_out_cache_loc_int64: Optional[torch.Tensor] = None

    # seq len inputs
    extend_seq_lens_cpu_int: Optional[torch.Tensor] = None
    seq_lens_cpu_int: Optional[torch.Tensor] = None
    seq_lens_cpu_list: Optional[List[int]] = None
    seq_lens_list_cumsum: Optional[List[int]] = None
    seq_lens: Optional[torch.Tensor] = None
    actual_seq_lengths_q: Optional[torch.Tensor] = None
    actual_seq_lengths_q_pa: Optional[torch.Tensor] = None
    actual_seq_lengths_kv: Optional[torch.Tensor] = None

    # swa attention mask for graph mode decode
    swa_mask: Optional[torch.Tensor] = None

    # prefix cache
    prefix_lens: Optional[torch.Tensor] = None
    flatten_prefix_block_tables: Optional[torch.Tensor] = None

    # Per-forward cumulative Q lengths and LPT schedule for the dedicated WeLM
    # sink prefill kernels. SWA+Sink reuses the cumulative lengths, while Full
    # layers additionally share the LPT schedule.
    full_sink_prefill_cu_q_lens: Optional[torch.Tensor] = None
    full_sink_prefill_schedule: Optional[tuple] = None
    full_sink_prefill_schedule_key: Optional[tuple] = None

    # FlashAttn separates physical TND offsets from effective sequence lengths.
    # Graph capture owns these buffers; replay preparation or the captured
    # metadata prologue updates their contents in place.
    welm_flash_cu_seqlens_q: Optional[torch.Tensor] = None
    welm_flash_seqused_q: Optional[torch.Tensor] = None
    welm_flash_seqused_kv: Optional[torch.Tensor] = None
    welm_flash_max_seqlen_q: int = -1

    # Fixed at capture time: replay must use the same metadata preparation path.
    welm_decode_metadata_in_graph: bool = False

    # Read-only schedules shared by equal attention geometries in this forward.
    # Each graph bucket owns its capture outputs; never share across forwards.
    welm_flash_schedules: dict[tuple, torch.Tensor] = field(default_factory=dict)
    # Ordinary prefill consumers use one Q per request, unlike source layers.
    welm_flash_mirror_q_lengths: Optional[tuple[torch.Tensor, torch.Tensor]] = None


class AscendAttnMaskBuilder:
    def __init__(self, model_runner: ModelRunner, device, use_fia, use_mla):
        """
        Initialize the AscendAttnMaskBuilder class.

        :param model_runner: ModelRunner instance for model execution.
        :param device: Device to run the model on (e.g., 'cuda', 'npu').
        :param use_fia: Boolean flag to indicate if environment variable ASCEND_USE_FIA is set to 1.
        """
        self.use_fia = use_fia
        self.model_runner = model_runner
        self.device = device

        # Initialize mask
        mask_len = 128
        self.mask = self.generate_attn_mask(mask_len, "norm", model_runner.dtype).to(
            self.device
        )

        # Initialize FIA mask
        fia_mask_len = 2048
        self.fia_mask = self.generate_mask_flag(fia_mask_len).to(self.device)

        # Initialize MTP mask
        mtp_mask_len = 2048
        self.mtp_mask = self.generate_mask_flag(mtp_mask_len).to(self.device)

        # Initialize mixed chunk mask cache
        mixed_mask_len = 2048
        self.mixed_chunk_attn_mask = self.get_splitfuse_attn_mask(mixed_mask_len)

        if use_mla:
            # Initialize RingMla mask
            ringmla_mask_len = 512
            self.ringmla_mask = self.generate_attn_mask(
                ringmla_mask_len, "norm", torch.bfloat16
            ).to(self.device)

    @staticmethod
    def generate_mask_flag(max_seq_len):
        """
        Generate a mask flag for attention masks.

        :param max_seq_len: Maximum sequence length for the mask.
        :return: A boolean tensor representing the mask flag.
        """
        # Construct lower triangle matrix.
        mask_flag = torch.ones((max_seq_len, max_seq_len), dtype=torch.bool).tril_()
        # Create upper triangle matrix used to mark mask positions.
        mask_flag = ~mask_flag
        return mask_flag

    @staticmethod
    def generate_attn_mask(max_seq_len, mode, dtype=torch.float16):
        """
        Generate an attention mask.

        :param max_seq_len: Maximum sequence length for the mask.
        :param mode: Mode of the mask ('mix' or 'norm').
        :param dtype: Data type of the mask tensor.
        :return: A tensor representing the attention mask.
        """
        mask_flag = AscendAttnMaskBuilder.generate_mask_flag(max_seq_len)
        if mode == "mix":
            mask_value = (
                float("-inf") if dtype in [torch.float16, torch.bfloat16] else 1
            )
        else:
            mask_value = torch.finfo(torch.float32).min if dtype == torch.float16 else 1
        attn_mask = (
            torch.zeros(size=(max_seq_len, max_seq_len))
            .masked_fill_(mask_flag, mask_value)
            .to(dtype)
        )
        return attn_mask

    @staticmethod
    def get_attention_mask_id(seq_lens, extend_lens):
        """
        Generate attention mask IDs based on sequence lengths and extended lengths.

        :param seq_lens: Sequence lengths.
        :param extend_lens: Extended lengths.
        :return: A tensor containing the attention mask IDs.
        """
        starts = seq_lens - extend_lens
        ends = seq_lens

        # Use torch.stack to stack the start and end indices together
        ranges = torch.stack((starts, ends), dim=-1)

        # Use list comprehension to generate tensors for each range and concatenate them
        attn_mask_id = torch.cat([torch.arange(start, end) for start, end in ranges])
        return attn_mask_id

    def update_attn_cache(
        self,
        seqlen: int,
        mask_cache: torch.Tensor,
        seq_len_cached: int,
        dtype: torch.dtype,
        mode,
    ):
        """
        Update the attention mask cache.

        :param seqlen: Maximum sequence length.
        :param mask_cache: Current attention mask cache.
        :param seq_len_cached: Cached sequence length.
        :param dtype: Data type of the mask tensor.
        :param mode: Mode of the mask ('mix' or 'norm').
        :return: Updated mask cache and sequence length cache.
        """
        if seqlen > seq_len_cached:
            seq_len_cached = seqlen
            mask_cache = self.generate_attn_mask(seqlen, mode, dtype)
        if mask_cache.dtype != dtype:
            mask_cache = mask_cache.to(dtype)
        return mask_cache, seq_len_cached

    def get_splitfuse_attn_mask(
        self,
        seq_lens: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Generate a splitfuse attention mask.

        :param seq_lens: Sequence lengths.
        :return: A tensor representing the splitfuse attention mask.
        """
        attn_mask = (
            torch.triu(torch.ones(seq_lens, seq_lens), diagonal=1)
            .to(torch.int8)
            .to(self.device)
        )
        return attn_mask

    def get_swa_mask(self, seq_lens: torch.Tensor, s2: int, left_context=512):
        if seq_lens.dim() == 1:
            seq_lens = seq_lens.unsqueeze(1)
        b = seq_lens.size(0)
        device = seq_lens.device
        indices = torch.arange(s2, device=device).unsqueeze(0).expand(b, -1)
        start_indices = torch.clamp(seq_lens - left_context, min=0)
        mask = (indices < start_indices) | (indices >= seq_lens)
        return mask.unsqueeze(1).to(self.device, non_blocking=True)


def _cp_allgather_and_save_kv_npu(
    forward_batch, layer, k, v, cp_size, token_to_kv_pool, swa_loc=None
):
    """NPU-compatible CP KV all-gather with merged K/V communication.

    Merges K and V along the feature dimension so only one all-gather is
    needed instead of two, halving communication latency.

    k shape: [S_local, tp_k_head_num, qk_head_dim]
    v shape: [S_local, tp_v_head_num, v_head_dim]

    Equivalent to cp_allgather_and_save_kv_cache() in cp_utils.py, but uses
    a single all-gather for both K and V.

    swa_loc is the pre-translated full->SWA write target for hybrid SWA pools
    (None for non-SWA pools); set_kv_buffer never translates internally.
    """
    cache_loc = (
        forward_batch.out_cache_loc
        if not layer.is_cross_attention
        else forward_batch.encoder_out_cache_loc
    )
    # Save original trailing shapes for reshape after gather.
    k_tail = k.shape[1:]  # (tp_k_head_num, qk_head_dim)
    v_tail = v.shape[1:]  # (tp_v_head_num, v_head_dim)

    # Flatten trailing dims then concat → one all-gather instead of two.
    # Works for GQA where tp_k_head_num != tp_v_head_num.
    k_flat = k.contiguous().reshape(k.shape[0], -1)  # [S_local, k_feat]
    v_flat = v.contiguous().reshape(v.shape[0], -1)  # [S_local, v_feat]
    k_feat_size = k_flat.shape[-1]
    kv_flat = torch.cat([k_flat, v_flat], dim=-1)  # [S_local, k_feat + v_feat]

    kv_full = cp_all_gather_rerange_kv_cache(
        kv_flat, cp_size, forward_batch, get_current_device_stream_fast()
    )  # [S_full, k_feat + v_feat]

    key_cache_full = kv_full[..., :k_feat_size].reshape(-1, *k_tail)
    value_cache_full = kv_full[..., k_feat_size:].reshape(-1, *v_tail)

    token_to_kv_pool.set_kv_buffer(
        layer,
        KVWriteLoc(cache_loc, swa_loc),
        key_cache_full,
        value_cache_full,
    )


class AscendAttnBackend(AttentionBackend):

    def __init__(self, model_runner: ModelRunner, speculative_step_id: int = 0):
        super().__init__()
        self.forward_metadata = None
        self.device = model_runner.device
        self.speculative_step_id = speculative_step_id
        self.speculative_step_offset_npu = torch.tensor(
            speculative_step_id + 1, device="npu"
        )
        self.page_size = model_runner.page_size
        self.model_dtype = model_runner.model_config.dtype
        self.use_mla = model_runner.model_config.attention_arch == AttentionArch.MLA
        if self.use_mla:
            self.kv_lora_rank = model_runner.model_config.kv_lora_rank
            self.qk_rope_head_dim = model_runner.model_config.qk_rope_head_dim
            if (
                "MiniCPM3ForCausalLM"
                in model_runner.model_config.hf_config.architectures
            ):
                self.qk_nope_head_dim = (
                    model_runner.model_config.hf_config.qk_nope_head_dim
                )
            else:
                self.qk_nope_head_dim = model_runner.model_config.qk_nope_head_dim
            self.q_head_dim = self.qk_rope_head_dim + self.qk_nope_head_dim
        else:
            self.use_alibi = getattr(model_runner.model_config, "use_alibi", False)
            if (
                "Gemma2ForSequenceClassification"
                in model_runner.model_config.hf_config.architectures
            ):
                self.use_native_sdpa = True
        self.native_attn = AscendTorchNativeAttnBackend()
        self.graph_metadata = {}
        self.max_context_len = model_runner.model_config.context_len
        # Pool refs — captured at construction so they survive deletion of the
        # corresponding ForwardBatch fields.
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        self.graph_mode = False
        self.use_fa = get_bool_env_var("ASCEND_USE_FA", "False")
        self.use_fia = get_bool_env_var("ASCEND_USE_FIA", "False")
        architectures = model_runner.model_config.hf_config.architectures or []
        self.is_welm_v4 = any(
            arch in ("WeLMV4MoeForCausalLM", "WeLMV4MoeForCausalLMNextN")
            for arch in architectures
        )
        self.use_welm_flash_attn = self.is_welm_v4 and get_bool_env_var(
            "WELM_NPU_USE_FLASH_ATTN", "False"
        )
        if self.use_welm_flash_attn:
            # Optional dependency: the default Triton path does not import it.
            import cann_ops_transformer

            self._welm_flash_attn = cann_ops_transformer.flash_attn
            self._welm_flash_attn_metadata = cann_ops_transformer.flash_attn_metadata
        # With native FlashAttn disabled, keep the existing WeLM split: sink
        # layers use Triton, while non-sink decode-graph layers use FIA v2 and
        # its shared host sequence-length binding. FlashAttn returns before
        # either legacy attention branch.
        self.force_fia_v2_decode_graph = self.is_welm_v4
        self.enable_torch_compile = get_flags().capture.enable_torch_compile
        self.speculative_num_draft_tokens = get_spec().speculative_num_draft_tokens
        self.speculative_num_steps = get_spec().speculative_num_steps
        self.speculative_eagle_topk = get_spec().speculative_eagle_topk
        self.ascend_attn_mask_builder = AscendAttnMaskBuilder(
            model_runner, self.device, self.use_fia, self.use_mla
        )
        self.mask, self.fia_mask, self.mtp_mask, self.mix_mask = (
            self.ascend_attn_mask_builder.mask,
            self.ascend_attn_mask_builder.fia_mask,
            self.ascend_attn_mask_builder.mtp_mask,
            self.ascend_attn_mask_builder.mixed_chunk_attn_mask,
        )
        if self.use_welm_flash_attn:
            # Fixed 2048 x 2048 upper-triangular template, 1 = masked. Convert
            # once before capture, not at every layer/forward.
            self.welm_flash_attn_mask = self.fia_mask.to(torch.int8)
        if self.use_mla:
            self.ringmla_mask = self.ascend_attn_mask_builder.ringmla_mask
        self.is_hybrid_swa = model_runner.is_hybrid_swa
        if self.is_hybrid_swa:
            self.full_to_swa_index_mapping = (
                model_runner.token_to_kv_pool.full_to_swa_index_mapping
            )
            self.sliding_window_size = model_runner.sliding_window_size
        self.use_sliding_window_kv_pool = (
            isinstance(self.token_to_kv_pool, SWAKVPool)
            and self.token_to_kv_pool.swa_layer_nums > 0
        )

        # head num padding
        self.padding_size_list = [1, 2, 4, 8, 16, 32, 64, 128]
        self.q_head_num_padding = None
        if hasattr(model_runner.model_config, "num_attention_heads") and self.use_mla:
            self.tp_q_head_num = (
                model_runner.model_config.num_attention_heads
                // get_parallel().attn_tp_size
            )
            for num in self.padding_size_list:
                if num >= self.tp_q_head_num:
                    self.q_head_num_padding = num
                    break

        # dllm model config
        self.dllm_config = DllmConfig.from_server_args(model_runner.server_args)
        self.is_dllm_model = False
        if self.dllm_config is not None:
            self.is_dllm_model = True
            self.dllm_block_size = self.dllm_config.block_size

        self.attn_cp_size = model_runner.ps.attn_cp_size
        # Set before DecodeCudaGraphRunner starts capturing in its constructor.
        # Speculative/draft and other attention paths retain eager preparation.
        self.capture_welm_decode_metadata = (
            self.use_welm_flash_attn
            and model_runner.spec_algorithm.is_none()
            and not model_runner.is_draft_worker
            and not self.is_dllm_model
        )

        self._welm_flash_kv_aliases = {}
        if (
            self.use_welm_flash_attn
            and not model_runner.is_draft_worker
            and not model_runner.server_args.disable_cuda_graph
            and envs.SGLANG_NPU_ENABLE_STATIC_KERNEL.get()
            and envs.SGLANG_NPU_ENABLE_SUPERKERNEL.get()
            and (
                getattr(model_runner.model, "npu_whole_model_enabled", False)
                or envs.WELM_NPU_SUPERKERNEL_ATTN.get() in (1, 2)
            )
        ):
            self._init_welm_flash_kv_aliases()

    def _init_welm_flash_kv_aliases(self) -> None:
        """Cache zero-copy, zero-offset KV aliases before compilation/capture."""
        pool = self.token_to_kv_pool
        if isinstance(pool, SWAKVPool):
            layer_pools = {
                layer_id: (pool.swa_kv_pool if is_swa else pool.full_kv_pool, index)
                for layer_id, (index, is_swa) in pool.layers_mapping.items()
            }
        else:
            layer_pools = {
                pool.start_layer + index: (pool, index)
                for index in range(pool.layer_num)
            }

        for layer_id, (layer_pool, index) in layer_pools.items():
            # Inspect the backing allocation directly: the attention getters
            # can wait for HiCache transfers and must not run at initialization.
            k_buffer, v_buffer = layer_pool.get_hicache_transfer_buffers()
            self._welm_flash_kv_aliases[layer_id] = (
                self._make_welm_flash_kv_alias(k_buffer[index]),
                self._make_welm_flash_kv_alias(v_buffer[index]),
            )

    @staticmethod
    def _make_welm_flash_kv_alias(tensor: torch.Tensor) -> torch.Tensor:
        if (
            tensor.dtype != torch.bfloat16
            or not tensor.is_contiguous()
            # NCHW, ND and NCDHW are the unpadded base formats used by the pool.
            or torch_npu.get_npu_format(tensor) not in (0, 2, 30)
        ):
            raise ValueError(
                "WeLM Flash SuperKernel KV aliases require contiguous BF16 "
                "base-format KV buffers"
            )
        start = tensor.storage_offset() * tensor.element_size()
        nbytes = tensor.numel() * tensor.element_size()
        # UntypedStorage slices use bytes, share the same memory, and retain
        # the original storage. Rebase the storage before setting offset=0.
        storage = tensor.untyped_storage()[start : start + nbytes]
        return torch.empty(0, dtype=tensor.dtype, device=tensor.device).set_(
            storage, 0, tensor.size(), tensor.stride()
        )

    def _is_swa_layer(self, layer: RadixAttention) -> bool:
        if not self.is_hybrid_swa:
            return False

        # With a split SWA/Full pool, pool ownership is authoritative.  Using
        # only the numerical attention window can pair a Full KV buffer with an
        # SWA block table when a checkpoint represents full attention with a
        # large positive marker value.
        if isinstance(self.token_to_kv_pool, SWAKVPool):
            mapping = self.token_to_kv_pool.layers_mapping.get(layer.layer_id)
            if mapping is None:
                raise RuntimeError(
                    "Hybrid SWA KV pool has no layer mapping for attention "
                    f"layer {layer.layer_id}."
                )
            return mapping[1]

        # Specialized hybrid pools that do not expose layer ownership retain
        # their existing numerical-window dispatch.
        return (
            layer.sliding_window_size is not None
            and layer.sliding_window_size > -1
        )

    @staticmethod
    def _has_layerwise_sliding_window(layer: RadixAttention) -> bool:
        """Whether this layer requests a window, independent of SWA KV pools."""
        return (
            layer.sliding_window_size is not None
            and layer.sliding_window_size > -1
        )

    def _use_welm_sink_triton(self, sinks: Optional[torch.Tensor]) -> bool:
        """Route WeLMv4 layers enabled by config to the NPU Triton kernel.

        ``welmv4.py`` materializes ``enable_attn_sink_layerwise[layer_id]`` as
        either a per-head sink tensor or ``None``, so this test is exactly the
        layerwise config decision without indexing the config again here.
        """
        return (
            self.is_welm_v4
            and sinks is not None
            and not self.use_welm_flash_attn
        )

    def _prepare_welm_flash_metadata_inputs(
        self, forward_batch: ForwardBatch, *, pin_memory: bool = False
    ) -> None:
        """Build eager FlashAttn lengths from the pre-collective local batch.

        KV lengths have already been normalized for the forward mode. Keep
        the original lengths for identifying padding before verify adds D.
        CPU Q lengths are also retained for restoring eager collective padding.
        """
        metadata = self.forward_metadata
        bs = forward_batch.seq_lens.shape[0]
        mode = forward_batch.forward_mode
        if mode.is_target_verify() or mode.is_decode_or_idle():
            width = self.speculative_num_draft_tokens if mode.is_target_verify() else 1
            q_lens_cpu = torch.full((bs,), width, dtype=torch.int32, device="cpu")
        else:
            q_lens_cpu = metadata.extend_seq_lens_cpu_int.clone()
        q_lens_cpu.masked_fill_(forward_batch.seq_lens_cpu <= 0, 0)
        if mode.is_target_verify():
            metadata.welm_flash_max_seqlen_q = self.speculative_num_draft_tokens
        elif mode.is_decode_or_idle():
            metadata.welm_flash_max_seqlen_q = 1
        else:
            # Already on CPU: no new device synchronization. Fixed-slot draft
            # extend yields D; prefill draft extend retains its prompt Q length.
            metadata.welm_flash_max_seqlen_q = (
                max(1, int(q_lens_cpu.max().item())) if bs else 1
            )
        metadata.extend_seq_lens_cpu_int = q_lens_cpu
        if pin_memory:
            # Fresh staging; async copies may outlive this Python call under
            # scheduler overlap. Never refill an in-flight pinned CPU buffer.
            q_lens_cpu = q_lens_cpu.pin_memory()
        metadata.welm_flash_seqused_q = q_lens_cpu.to(self.device, non_blocking=True)
        cu_q_cpu = torch.zeros(
            bs + 1, dtype=torch.int32, device="cpu", pin_memory=pin_memory
        )
        torch.cumsum(q_lens_cpu, dim=0, out=cu_q_cpu[1:])
        metadata.welm_flash_cu_seqlens_q = cu_q_cpu.to(self.device, non_blocking=True)
        metadata.welm_flash_seqused_kv = torch.where(
            forward_batch.seq_lens > 0, metadata.seq_lens, 0
        ).to(torch.int32)

    def create_welm_prefill_graph_metadata(self, max_requests: int) -> ForwardMetadata:
        """Private prefill inputs; never alias decode's graph_metadata buffers."""
        if not hasattr(torch_npu, "npu_scatter_pa_kv_cache"):
            raise RuntimeError(
                "WeLM Flash prefill graph requires npu_scatter_pa_kv_cache "
                "with negative-slot masking support"
            )
        max_blocks = (self.max_context_len + self.page_size - 1) // self.page_size
        tables = torch.zeros(
            (max_requests, max_blocks), dtype=torch.int32, device=self.device
        )
        return ForwardMetadata(
            block_tables=tables,
            block_tables_swa=torch.zeros_like(tables) if self.is_hybrid_swa else None,
            welm_flash_seqused_q=torch.zeros(
                max_requests, dtype=torch.int32, device=self.device
            ),
            welm_flash_seqused_kv=torch.zeros(
                max_requests, dtype=torch.int32, device=self.device
            ),
            # The actual max(E_i) varies within a T bucket. Flash's explicit
            # max length attribute requires an exact value, not an upper bound.
            welm_flash_max_seqlen_q=-1,
        )

    def prepare_welm_prefill_graph_metadata(
        self, metadata: ForwardMetadata, batch: ForwardBatch, *, capture: bool = False
    ) -> None:
        """Update only the adapter-owned inputs, on the current forward stream.

        Page-table columns are fixed to context capacity; only live pages are
        gathered. Both phases share these inputs and replay in stream order.
        No device lengths are read back and no eager/decode state is rebound.
        """
        bs = batch.batch_size
        max_seq_len = int(batch.seq_lens_cpu.max().item())
        if (
            bs > metadata.welm_flash_seqused_kv.numel()
            or max_seq_len > self.max_context_len
        ):
            raise ValueError("WeLM prefill Flash metadata capacity exceeded")
        metadata.welm_flash_seqused_q.zero_()
        metadata.welm_flash_seqused_q[:bs].copy_(batch.extend_seq_lens)
        metadata.welm_flash_seqused_kv.zero_()
        metadata.welm_flash_seqused_kv[:bs].copy_(batch.seq_lens)
        metadata.block_tables.zero_()
        if metadata.block_tables_swa is not None:
            metadata.block_tables_swa.zero_()
        if capture:
            # Startup dummy requests read the reserved zero page, independent
            # of unallocated entries in req_to_token / Full->SWA mappings.
            return
        page_tokens = self.req_to_token_pool.req_to_token[
            batch.req_pool_indices, : max_seq_len : self.page_size
        ]
        num_pages = page_tokens.shape[1]
        metadata.block_tables[:bs, :num_pages].copy_(page_tokens // self.page_size)
        if metadata.block_tables_swa is not None:
            metadata.block_tables_swa[:bs, :num_pages].copy_(
                self.full_to_swa_index_mapping[page_tokens] // self.page_size
            )

    def prepare_welm_prefill_graph_metadata_device(
        self,
        metadata: ForwardMetadata,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        extend_seq_lens: torch.Tensor,
        page_starts: torch.Tensor,
        page_in_bounds: torch.Tensor,
    ) -> None:
        """Capture prefill metadata from the adapter's fixed Bmax inputs.

        Replay clears only unused E rows; every consumer masks req/seq tails
        with E>0. Capture dummy requests retain legal Q/KV lengths but use
        reserved request 0, whose page tables must remain zero.
        """
        has_q = extend_seq_lens > 0
        metadata.welm_flash_seqused_q.copy_(extend_seq_lens)
        metadata.welm_flash_seqused_kv.copy_(torch.where(has_q, seq_lens, 0))
        self._prepare_welm_graph_page_tables_device(
            metadata,
            req_pool_indices,
            seq_lens,
            has_q & (req_pool_indices > 0),
            page_starts,
            page_in_bounds,
        )

    def _prepare_welm_graph_page_tables_device(
        self,
        metadata: ForwardMetadata,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        valid_rows: torch.Tensor,
        page_starts: torch.Tensor,
        page_in_bounds: torch.Tensor,
    ) -> None:
        """Gather Full/SWA page heads into fixed graph-owned output tables."""
        valid_pages = valid_rows[:, None] & (page_starts < seq_lens[:, None])
        valid_pages = valid_pages & page_in_bounds

        # Mask BEFORE gathering: padding and unused pages must not read stale
        # entries of a real request (or use them to index the SWA mapping).
        # ReqToTokenPool reserves row 0 for padding; token offset 0 is in bounds.
        req_indices = torch.where(valid_pages, req_pool_indices[:, None], 0)
        token_indices = torch.where(valid_pages, page_starts, 0)
        full_page_locs = torch.where(
            valid_pages, self.req_to_token[req_indices, token_indices], 0
        )
        metadata.block_tables.copy_(full_page_locs // self.page_size)
        if self.is_hybrid_swa:
            # Reuse upstream's page-head gather -> SWA mapping order. Full and
            # SWA share the gather; never materialize a B x context token map.
            # Floor division preserves the existing negative sentinel semantics.
            swa_page_locs = self.full_to_swa_index_mapping[full_page_locs]
            metadata.block_tables_swa.copy_(
                torch.where(valid_pages, swa_page_locs, 0) // self.page_size
            )

    def write_welm_prefill_graph_kv(self, layer, k, v, full_locs, swa_locs) -> None:
        """Fixed-row BF16 cache write for this graph path only.

        Norm ScatterPaKvCache skips negative slot IDs. The generic prefill
        writer can use scatter_nd, which has no such padding contract. Do not
        change its default or the scatter environment policy for eager/decode.
        """
        k_cache = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
        v_cache = self.token_to_kv_pool.get_value_buffer(layer.layer_id)
        slots = swa_locs if self._is_swa_layer(layer) else full_locs
        torch_npu.npu_scatter_pa_kv_cache(
            k.reshape(-1, layer.tp_k_head_num, layer.qk_head_dim).contiguous(),
            v.reshape(-1, layer.tp_v_head_num, layer.v_head_dim).contiguous(),
            k_cache.view(-1, self.page_size, layer.tp_k_head_num, layer.qk_head_dim),
            v_cache.view(-1, self.page_size, layer.tp_v_head_num, layer.v_head_dim),
            slots.to(torch.int32).contiguous(),
            cache_mode="Norm",
        )

    def _forward_welm_flash_attention(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        layer: RadixAttention,
        sinks: Optional[torch.Tensor],
        *,
        mirror_prefill: bool = False,
        graph_metadata: Optional[ForwardMetadata] = None,
        welm_flash_executor=None,
    ) -> torch.Tensor:
        """Paged Full/SWA attention with native FP32 sinks, eager or graph.

        Generate one schedule per Q family and attention geometry in this
        forward. The in-graph hook clears warmup results before actual capture.
        """
        metadata = self.forward_metadata if graph_metadata is None else graph_metadata
        query = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim).contiguous()
        padded_tokens = query.shape[0]
        kv_lens = metadata.welm_flash_seqused_kv
        if mirror_prefill:
            # Ordinary consumers prune Q to one row per request, but retain
            # the full prompt K/V. Do not overwrite source/prefill Q metadata.
            num_tokens = kv_lens.shape[0]
            if metadata.welm_flash_mirror_q_lengths is None:
                metadata.welm_flash_mirror_q_lengths = (
                    torch.arange(num_tokens + 1, dtype=torch.int32, device=q.device),
                    (kv_lens > 0).to(torch.int32),
                )
            cu_q, q_lens = metadata.welm_flash_mirror_q_lengths
            max_q = 1
        else:
            cu_q = metadata.welm_flash_cu_seqlens_q
            q_lens = metadata.welm_flash_seqused_q
            max_q = metadata.welm_flash_max_seqlen_q
            num_tokens = (
                padded_tokens
                if graph_metadata is not None or self.graph_mode
                else int(metadata.extend_seq_lens_cpu_int.sum().item())
            )
        if num_tokens == 0:
            return q.new_zeros((padded_tokens, layer.tp_q_head_num * layer.v_head_dim))
        query = query[:num_tokens]
        if welm_flash_executor is not None and self._welm_flash_kv_aliases:
            # Only region A with SuperKernel uses the aliases. The original
            # getters have already preserved any layer-wise HiCache waits.
            k_cache, v_cache = self._welm_flash_kv_aliases[layer.layer_id]
        key = k_cache.view(-1, self.page_size, layer.tp_k_head_num, layer.qk_head_dim)
        value = v_cache.view(-1, self.page_size, layer.tp_v_head_num, layer.v_head_dim)
        block_table = (
            metadata.block_tables_swa
            if self._is_swa_layer(layer)
            else metadata.block_tables
        )
        is_swa = self._has_layerwise_sliding_window(layer)
        # The metadata and attention calls must agree on every scheduling
        # attribute. Physical offsets cover all graph rows; used lengths can
        # be zero for padding, whose output is initialized by FlashAttn itself.
        common = dict(
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=None,
            seqused_q=q_lens,
            seqused_kv=kv_lens,
            max_seqlen_q=max_q,
            max_seqlen_kv=-1,
            mask_mode=4 if is_swa else 3,
            win_left=layer.sliding_window_size if is_swa else -1,
            win_right=0 if is_swa else -1,
            layout_q="TND",
            layout_kv="PA_BBND",
            layout_out="TND",
        )
        # Lengths/batch/device are fixed within this ForwardMetadata and Q
        # family. KV cache addresses, layer IDs and sink values do not affect
        # scheduling. Mirror consumers must not reuse the source's multi-Q plan.
        schedule_key = (
            mirror_prefill,
            layer.tp_q_head_num,
            layer.tp_k_head_num,
            layer.qk_head_dim,
            common["mask_mode"],
            common["win_left"],
            common["win_right"],
            common["layout_q"],
            common["layout_kv"],
            common["layout_out"],
            common["max_seqlen_q"],
            common["max_seqlen_kv"],
        )
        schedule = metadata.welm_flash_schedules.get(schedule_key)
        if schedule is None:
            schedule = self._welm_flash_attn_metadata(
                layer.tp_q_head_num,
                layer.tp_k_head_num,
                layer.qk_head_dim,
                **common,
            )
            metadata.welm_flash_schedules[schedule_key] = schedule
        if welm_flash_executor is not None:
            # Schedule production stays outside the model-owned region. The
            # callback may launch fused QKV/cache writes before Flash, and also
            # owns the post-Flash gate/OProj computation.
            return welm_flash_executor(
                self._welm_flash_attn,
                query,
                key,
                value,
                padded_tokens=padded_tokens,
                block_table=block_table,
                sinks=sinks.float() if sinks is not None else None,
                attn_mask=self.welm_flash_attn_mask,
                metadata=schedule,
                softmax_scale=layer.scaling,
                return_softmax_lse=False,
                **common,
            )
        output, _ = self._welm_flash_attn(
            query,
            key,
            value,
            block_table=block_table,
            sinks=sinks.float() if sinks is not None else None,
            attn_mask=self.welm_flash_attn_mask,
            metadata=schedule,
            softmax_scale=layer.scaling,
            return_softmax_lse=False,
            **common,
        )
        if num_tokens != padded_tokens:
            output = torch.cat(
                [
                    output,
                    output.new_zeros(
                        (
                            padded_tokens - num_tokens,
                            layer.tp_q_head_num,
                            layer.v_head_dim,
                        )
                    ),
                ],
                dim=0,
            )
        return output.reshape(padded_tokens, layer.tp_q_head_num * layer.v_head_dim)

    def _get_sink_triton_window_size(self, layer: RadixAttention) -> int:
        """Convert WeLMv4's left-window value to the Triton kernel's span."""
        window_left = layer.sliding_window_size
        if window_left is None or window_left < 0:
            return -1

        # WeLMv4 stores the number of tokens to the left (HF value minus one),
        # while sinks_attention.py subtracts this value directly from kv_len
        # and therefore expects the total visible span including the query.
        return window_left + 1 if self.is_welm_v4 else window_left

    @staticmethod
    def _get_fia_pre_tokens(layer: RadixAttention) -> int:
        """Translate SGLang's Full sentinel to FIA's explicit large window."""
        window_left = layer.sliding_window_size
        return (
            window_left
            if window_left is not None and window_left >= 0
            else FULL_ATTENTION_WINDOW
        )

    def _is_welm_full_sink_layer(
        self, layer: RadixAttention, sinks: Optional[torch.Tensor]
    ) -> bool:
        """Whether a Triton sink call should use the dedicated Full kernel."""
        return (
            self.is_welm_v4
            and sinks is not None
            # Attention semantics, not split-pool ownership, decides whether
            # this is Full.  With hybrid memory disabled an SWA layer still
            # reads the Full pool but must remain on the windowed kernel.
            and not self._has_layerwise_sliding_window(layer)
        )

    def _is_welm_swa_sink_layer(
        self, layer: RadixAttention, sinks: Optional[torch.Tensor]
    ) -> bool:
        """Whether this call should use the dedicated paged SWA+Sink kernel."""
        return self._use_welm_sink_triton(
            sinks
        ) and self._has_layerwise_sliding_window(layer)

    @staticmethod
    def _get_welm_swa_sink_local_window_size(layer: RadixAttention) -> int:
        """Return the SWA kernel's left-token count without Full-path +1."""
        window_left = layer.sliding_window_size
        if window_left is None or window_left < 0:
            raise RuntimeError(
                "The dedicated WeLM SWA+Sink kernel requires a non-negative "
                "left sliding-window size."
            )
        return window_left

    @staticmethod
    def _view_welm_full_sink_kv_cache(
        cache: torch.Tensor,
        page_size: int,
        num_heads: int,
        head_dim: int,
    ) -> torch.Tensor:
        """Expose cache for the dedicated sink kernels without copying."""
        return cache.view(-1, page_size, num_heads, head_dim).permute(0, 2, 1, 3)

    def _get_welm_sink_prefill_cu_q_lens(
        self, q: torch.Tensor
    ) -> torch.Tensor:
        """Build cumulative real-query lengths once per forward batch."""
        metadata = self.forward_metadata
        extend_lens_cpu = metadata.extend_seq_lens_cpu_int
        if extend_lens_cpu is None:
            raise RuntimeError(
                "WeLM sink prefill requires CPU extend sequence lengths."
            )
        cu_q_lens = metadata.full_sink_prefill_cu_q_lens
        if cu_q_lens is None:
            extend_lens_cpu = extend_lens_cpu.to(dtype=torch.int32, device="cpu")
            cu_q_lens_cpu = torch.nn.functional.pad(
                torch.cumsum(extend_lens_cpu, dim=0, dtype=torch.int32), (1, 0)
            )
            cu_q_lens = cu_q_lens_cpu.to(device=q.device, non_blocking=True)
            metadata.full_sink_prefill_cu_q_lens = cu_q_lens

        real_q_tokens = int(extend_lens_cpu.sum().item())
        if q.shape[0] < real_q_tokens:
            raise RuntimeError(
                "WeLM sink prefill query buffer is shorter than the real token "
                f"count: q={q.shape[0]}, real={real_q_tokens}."
            )
        return cu_q_lens

    def _get_welm_sink_prefill_max_q_len(
        self, forward_batch: ForwardBatch
    ) -> int:
        """Return a stable dispatch width without inferring it from padded Q."""
        if (
            forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            max_q_len = int(self.speculative_num_draft_tokens or 0)
            if max_q_len < 1:
                raise RuntimeError(
                    "WeLM Spec-V2 prefill requires a positive fixed query width."
                )
            return max_q_len

        extend_lens_cpu = self.forward_metadata.extend_seq_lens_cpu_int
        if extend_lens_cpu is None:
            raise RuntimeError(
                "WeLM prefill dispatch requires CPU extend sequence lengths."
            )
        if extend_lens_cpu.numel() == 0:
            return 0
        max_q_len = int(extend_lens_cpu.max().item())
        if max_q_len < 0:
            raise RuntimeError(
                "WeLM prefill dispatch received a negative query length: "
                f"{max_q_len}."
            )
        return max_q_len

    def _check_welm_mtp(self) -> int:
        """Both paged backends require the existing topk=1 linear MTP window."""
        draft_token_num = int(self.speculative_num_draft_tokens or 0)
        if draft_token_num < 1:
            raise RuntimeError("WeLM MTP requires a positive fixed verify width.")
        if int(self.speculative_eagle_topk or 0) != 1:
            raise RuntimeError("WeLM MTP requires the topk=1 linear Spec-V2 tree.")
        if draft_token_num != int(self.speculative_num_steps or 0) + 1:
            raise RuntimeError(
                "WeLM MTP requires verify width D=S+1; got "
                f"D={draft_token_num}, S={self.speculative_num_steps}."
            )
        return draft_token_num

    def _prepare_welm_mtp_triton_metadata(
        self, q: torch.Tensor, forward_batch: ForwardBatch
    ) -> None:
        """Materialize the linear Spec-V2 MTP lengths used by WeLM Triton.

        Spec V2 stores ``seq_lens`` before the verify window for
        TARGET_VERIFY, but after the window for DRAFT_EXTEND_V2. The sink
        prefill kernels consume post-write KV lengths in both cases.
        ``init_forward_metadata`` already normalizes the KV side; this helper
        supplies and validates the per-request Q lengths without changing that
        convention. Eager MLP-sync padding is represented by zero-length rows.
        """
        if not (
            forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            raise RuntimeError(
                "WeLM MTP Triton only supports TARGET_VERIFY and "
                "DRAFT_EXTEND_V2 forwards."
            )

        draft_token_num = self._check_welm_mtp()

        metadata = self.forward_metadata
        if metadata.extend_seq_lens_cpu_int is None:
            batch_size = int(metadata.seq_lens.shape[0])
            # ``_original_num_tokens`` is a dataclass field, so ``getattr``'s
            # default is not used when an unpadded eager batch leaves it as
            # None.  EP/MLP-sync padding normally fills one of the first two
            # counters, while pure-TP eager execution legitimately fills
            # neither; in that case every row in Q is real.
            original_num_tokens = getattr(
                forward_batch, "_original_num_tokens", None
            )
            if original_num_tokens is None:
                original_num_tokens = getattr(
                    forward_batch, "num_token_non_padded_cpu", None
                )
            if original_num_tokens is None:
                original_num_tokens = q.shape[0]
            original_num_tokens = int(original_num_tokens)
            if original_num_tokens % draft_token_num != 0:
                raise RuntimeError(
                    "WeLM TARGET_VERIFY token count is not divisible by the "
                    f"fixed width D={draft_token_num}: {original_num_tokens}."
                )
            real_batch_size = original_num_tokens // draft_token_num
            if real_batch_size > batch_size:
                raise RuntimeError(
                    "WeLM TARGET_VERIFY real request count exceeds the padded "
                    f"batch: real={real_batch_size}, padded={batch_size}."
                )
            q_lens_cpu = torch.zeros(
                (batch_size,), dtype=torch.int32, device="cpu"
            )
            q_lens_cpu[:real_batch_size].fill_(draft_token_num)
            metadata.extend_seq_lens_cpu_int = q_lens_cpu
        else:
            q_lens_cpu = metadata.extend_seq_lens_cpu_int.to(
                dtype=torch.int32, device="cpu"
            )
            valid_q_lens = (q_lens_cpu >= 0) & (
                q_lens_cpu <= draft_token_num
            )
            if q_lens_cpu.numel() == 0 or not bool(torch.all(valid_q_lens)):
                raise RuntimeError(
                    "WeLM Spec-V2 MTP query lengths must be in the linear "
                    f"window [0, D={draft_token_num}]; got "
                    f"{q_lens_cpu.tolist()}."
                )
            metadata.extend_seq_lens_cpu_int = q_lens_cpu

        real_q_tokens = int(metadata.extend_seq_lens_cpu_int.sum().item())
        if q.shape[0] < real_q_tokens:
            raise RuntimeError(
                "WeLM MTP query buffer is shorter than the fixed Spec-V2 "
                f"window: q={q.shape[0]}, required={real_q_tokens}."
            )

        # These objects are per-forward/capture metadata. Never reuse a normal
        # prefill schedule whose query/KV convention is different from MTP.
        if metadata.full_sink_prefill_cu_q_lens is None:
            metadata.full_sink_prefill_schedule = None
            metadata.full_sink_prefill_schedule_key = None

    def _get_welm_full_sink_prefill_mask(self, device: torch.device) -> torch.Tensor:
        mask = getattr(self, "_welm_full_sink_prefill_mask", None)
        if mask is None or mask.device != device:
            # The kernel indexes this relative causal template with a clamped
            # offset.  Keep one backend-owned copy instead of allocating it in
            # every Full layer.
            mask = torch.ones(
                (1024, 1024 * 3), device=device, dtype=torch.bool
            ).tril_(diagonal=1024)
            self._welm_full_sink_prefill_mask = mask
        return mask

    def _get_welm_full_sink_prefill_schedule(
        self,
        q: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
    ):
        metadata = self.forward_metadata
        schedule_key = (
            layer.tp_q_head_num,
            layer.tp_k_head_num,
            self.page_size,
            False,  # WeLM's local GQA heads use contiguous Q-head groups.
        )
        if metadata.full_sink_prefill_schedule is not None:
            if metadata.full_sink_prefill_schedule_key != schedule_key:
                raise RuntimeError(
                    "WeLM Full+Sink prefill layers changed their head/page layout "
                    "within one forward batch."
                )
            return (
                metadata.full_sink_prefill_cu_q_lens,
                *metadata.full_sink_prefill_schedule,
            )

        extend_lens_cpu = metadata.extend_seq_lens_cpu_int
        seq_lens_cpu = metadata.seq_lens_cpu_int
        if extend_lens_cpu is None or seq_lens_cpu is None:
            raise RuntimeError(
                "WeLM Full+Sink prefill requires CPU extend/sequence lengths."
            )

        extend_lens_cpu = extend_lens_cpu.to(dtype=torch.int32, device="cpu")
        seq_lens_cpu = seq_lens_cpu.to(dtype=torch.int32, device="cpu")
        cu_q_lens_cpu = torch.nn.functional.pad(
            torch.cumsum(extend_lens_cpu, dim=0, dtype=torch.int32), (1, 0)
        )
        real_q_tokens = int(cu_q_lens_cpu[-1].item())
        if q.shape[0] < real_q_tokens:
            raise RuntimeError(
                "WeLM Full+Sink prefill query buffer is shorter than the "
                f"scheduled token count: q={q.shape[0]}, scheduled={real_q_tokens}."
            )

        prepare, _, _ = _load_welm_full_sink_attention_ops()
        schedule = prepare(
            cu_q_lens_cpu,
            seq_lens_cpu,
            layer.tp_q_head_num,
            layer.tp_k_head_num,
            False,
            self.page_size,
            device=q.device,
        )
        metadata.full_sink_prefill_cu_q_lens = cu_q_lens_cpu.to(
            device=q.device, non_blocking=True
        )
        metadata.full_sink_prefill_schedule = schedule
        metadata.full_sink_prefill_schedule_key = schedule_key
        return metadata.full_sink_prefill_cu_q_lens, *schedule

    def _forward_welm_full_sink_prefill(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        block_tables: torch.Tensor,
        sinks: torch.Tensor,
    ) -> torch.Tensor:
        _, prefill, _ = _load_welm_full_sink_attention_ops()
        q_3d = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim).contiguous()
        k_cache_4d = self._view_welm_full_sink_kv_cache(
            k_cache, self.page_size, layer.tp_k_head_num, layer.qk_head_dim
        )
        v_cache_4d = self._view_welm_full_sink_kv_cache(
            v_cache, self.page_size, layer.tp_v_head_num, layer.v_head_dim
        )
        if k_cache_4d.shape != v_cache_4d.shape:
            raise RuntimeError(
                "The dedicated WeLM Full+Sink kernel requires matching K/V "
                f"cache shapes, got K={tuple(k_cache_4d.shape)}, "
                f"V={tuple(v_cache_4d.shape)}."
            )

        extend_lens_cpu = self.forward_metadata.extend_seq_lens_cpu_int
        if extend_lens_cpu is None:
            raise RuntimeError(
                "WeLM Full+Sink prefill requires CPU extend sequence lengths."
            )
        real_q_tokens = int(extend_lens_cpu.sum().item())
        if q_3d.shape[0] < real_q_tokens:
            raise RuntimeError(
                "WeLM Full+Sink prefill query buffer is shorter than the "
                f"real token count: q={q_3d.shape[0]}, real={real_q_tokens}."
            )
        if real_q_tokens == 0:
            return q.new_zeros(
                (q_3d.shape[0], layer.tp_q_head_num * layer.v_head_dim)
            )

        max_q_len = self._get_welm_sink_prefill_max_q_len(forward_batch)
        cu_q_lens, task_b, task_q_block, task_q_head, core_task_offsets = (
            self._get_welm_full_sink_prefill_schedule(q_3d, layer, forward_batch)
        )
        output = prefill(
            # Attention-DP can append collective padding rows.  They are not
            # represented by cu_q_lens and must not be scheduled as real query
            # tokens; restore zero rows below to preserve the caller's shape.
            q=q_3d[:real_q_tokens],
            key_cache=k_cache_4d,
            value_cache=v_cache_4d,
            cu_q_lens=cu_q_lens,
            seqlens_kv=self.forward_metadata.seq_lens,
            block_tables=block_tables,
            gqa_interleave=False,
            task_b=task_b,
            task_q_block=task_q_block,
            task_q_head=task_q_head,
            core_task_offsets=core_task_offsets,
            softmax_scale=layer.scaling,
            aux_mask=self._get_welm_full_sink_prefill_mask(q.device),
            max_q_len=max_q_len,
            sinks=sinks,
        )
        if real_q_tokens != q_3d.shape[0]:
            output = torch.cat(
                [
                    output,
                    output.new_zeros(
                        q_3d.shape[0] - real_q_tokens,
                        layer.tp_q_head_num,
                        layer.v_head_dim,
                    ),
                ],
                dim=0,
            )
        return output.reshape(output.shape[0], -1)

    def _forward_welm_swa_sink_prefill(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        block_tables: torch.Tensor,
        sinks: torch.Tensor,
    ) -> torch.Tensor:
        """Run WeLM paged causal SWA with a per-query-head sink logit."""
        prefill, _ = _load_welm_swa_sink_attention_ops()
        q_3d = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim).contiguous()
        k_cache_4d = self._view_welm_full_sink_kv_cache(
            k_cache, self.page_size, layer.tp_k_head_num, layer.qk_head_dim
        )
        v_cache_4d = self._view_welm_full_sink_kv_cache(
            v_cache, self.page_size, layer.tp_v_head_num, layer.v_head_dim
        )
        if k_cache_4d.shape != v_cache_4d.shape:
            raise RuntimeError(
                "The dedicated WeLM SWA+Sink kernel requires matching K/V "
                f"cache shapes, got K={tuple(k_cache_4d.shape)}, "
                f"V={tuple(v_cache_4d.shape)}."
            )

        cu_q_lens = self._get_welm_sink_prefill_cu_q_lens(q_3d)
        batch_size = cu_q_lens.shape[0] - 1
        if block_tables.shape[0] != batch_size:
            raise RuntimeError(
                "The dedicated WeLM SWA+Sink prefill kernel requires one "
                f"block table per request, got tables={block_tables.shape[0]}, "
                f"requests={batch_size}."
            )

        real_q_tokens = int(
            self.forward_metadata.extend_seq_lens_cpu_int.sum().item()
        )
        if real_q_tokens == 0:
            return q.new_zeros(
                (q_3d.shape[0], layer.tp_q_head_num * layer.v_head_dim)
            )

        max_q_len = self._get_welm_sink_prefill_max_q_len(forward_batch)
        output = prefill(
            # Attention-DP padding rows are not represented by cu_q_lens.
            q=q_3d[:real_q_tokens],
            k_cache=k_cache_4d,
            v_cache=v_cache_4d,
            cu_q_lens=cu_q_lens,
            kvlens=self.forward_metadata.seq_lens,
            block_table=block_tables,
            is_causal=True,
            local_window_size=self._get_welm_swa_sink_local_window_size(layer),
            global_window_size=0,
            softmax_scale=layer.scaling,
            gqa_interleave=False,
            sinks=sinks,
            max_q_len=max_q_len,
        )
        if real_q_tokens != q_3d.shape[0]:
            output = torch.cat(
                [
                    output,
                    output.new_zeros(
                        q_3d.shape[0] - real_q_tokens,
                        layer.tp_q_head_num,
                        layer.v_head_dim,
                    ),
                ],
                dim=0,
            )
        return output.reshape(output.shape[0], -1)

    def _forward_welm_full_sink_decode(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        layer: RadixAttention,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        sinks: torch.Tensor,
        mirror_prefill: bool = False,
    ) -> torch.Tensor:
        _, _, decode = _load_welm_full_sink_attention_ops()
        q_3d = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim).contiguous()
        actual_batch_size = seq_lens.shape[0]
        if block_tables.shape[0] != actual_batch_size:
            raise RuntimeError(
                "The dedicated WeLM Full+Sink decode kernel requires one block "
                "table per request, got "
                f"tables={block_tables.shape[0]}, requests={actual_batch_size}."
            )
        if q_3d.shape[0] < actual_batch_size:
            raise RuntimeError(
                "The dedicated WeLM Full+Sink decode query buffer is shorter "
                f"than the request batch: q={q_3d.shape[0]}, "
                f"requests={actual_batch_size}."
            )
        k_cache_4d = self._view_welm_full_sink_kv_cache(
            k_cache, self.page_size, layer.tp_k_head_num, layer.qk_head_dim
        )
        v_cache_4d = self._view_welm_full_sink_kv_cache(
            v_cache, self.page_size, layer.tp_v_head_num, layer.v_head_dim
        )
        if k_cache_4d.shape != v_cache_4d.shape:
            raise RuntimeError(
                "The dedicated WeLM Full+Sink kernel requires matching K/V "
                f"cache shapes, got K={tuple(k_cache_4d.shape)}, "
                f"V={tuple(v_cache_4d.shape)}."
            )

        if self.graph_mode or mirror_prefill:
            max_kv_len_hint = self.max_context_len
        elif self.forward_metadata.seq_lens_cpu_int is not None:
            max_kv_len_hint = int(
                self.forward_metadata.seq_lens_cpu_int.max().item()
            )
        else:
            max_kv_len_hint = None

        output = decode(
            # Eager attention-DP may pad q to the largest batch across ranks,
            # while seq_lens/block_tables intentionally stay rank-local.
            q=q_3d[:actual_batch_size],
            key_cache=k_cache_4d,
            value_cache=v_cache_4d,
            seqlens=seq_lens,
            block_tables=block_tables,
            gqa_interleave=False,
            softmax_scale=layer.scaling,
            sinks=sinks,
            max_kv_len_hint=max_kv_len_hint,
        )
        if actual_batch_size != q_3d.shape[0]:
            output = torch.cat(
                [
                    output,
                    output.new_zeros(
                        q_3d.shape[0] - actual_batch_size,
                        layer.tp_q_head_num,
                        layer.v_head_dim,
                    ),
                ],
                dim=0,
            )
        return output.reshape(output.shape[0], -1)

    def _forward_welm_swa_sink_decode(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        layer: RadixAttention,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        sinks: torch.Tensor,
        mirror_prefill: bool = False,
    ) -> torch.Tensor:
        """Run one-query paged SWA+Sink for eager, graph, or KV mirror."""
        _, decode = _load_welm_swa_sink_attention_ops()
        q_3d = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim).contiguous()
        actual_batch_size = seq_lens.shape[0]
        if block_tables.shape[0] != actual_batch_size:
            raise RuntimeError(
                "The dedicated WeLM SWA+Sink decode kernel requires one block "
                "table per request, got "
                f"tables={block_tables.shape[0]}, requests={actual_batch_size}."
            )
        if q_3d.shape[0] < actual_batch_size:
            raise RuntimeError(
                "The dedicated WeLM SWA+Sink decode query buffer is shorter "
                f"than the request batch: q={q_3d.shape[0]}, "
                f"requests={actual_batch_size}."
            )

        k_cache_4d = self._view_welm_full_sink_kv_cache(
            k_cache, self.page_size, layer.tp_k_head_num, layer.qk_head_dim
        )
        v_cache_4d = self._view_welm_full_sink_kv_cache(
            v_cache, self.page_size, layer.tp_v_head_num, layer.v_head_dim
        )
        if k_cache_4d.shape != v_cache_4d.shape:
            raise RuntimeError(
                "The dedicated WeLM SWA+Sink kernel requires matching K/V "
                f"cache shapes, got K={tuple(k_cache_4d.shape)}, "
                f"V={tuple(v_cache_4d.shape)}."
            )

        output = decode(
            q=q_3d[:actual_batch_size],
            key_cache=k_cache_4d,
            value_cache=v_cache_4d,
            seqlens=seq_lens,
            block_tables=block_tables,
            local_window_size=self._get_welm_swa_sink_local_window_size(layer),
            global_window_size=0,
            gqa_interleave=False,
            softmax_scale=layer.scaling,
            sinks=sinks,
        )
        if actual_batch_size != q_3d.shape[0]:
            output = torch.cat(
                [
                    output,
                    output.new_zeros(
                        q_3d.shape[0] - actual_batch_size,
                        layer.tp_q_head_num,
                        layer.v_head_dim,
                    ),
                ],
                dim=0,
            )
        return output.reshape(output.shape[0], -1)

    @staticmethod
    def _can_use_tnd(layer: RadixAttention) -> bool:
        """Check if TND layout is supported."""
        d = layer.qk_head_dim
        v = layer.v_head_dim
        return (d == v and d in (128, 192, 256)) or (d == 192 and v == 128)

    def update_verify_buffers_to_fill_after_draft(
        self, spec_info: SpecInput, cuda_graph_bs: Optional[int]
    ):
        pass

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        bs = forward_batch.batch_size
        if in_capture:
            self._init_cuda_graph_metadata(
                bs,
                forward_batch.forward_mode,
                forward_batch.seq_lens,
                forward_batch.out_cache_loc,
                welm_decode_metadata_in_graph=(
                    self.capture_welm_decode_metadata
                    and forward_batch.forward_mode.is_decode_or_idle()
                    and forward_batch.spec_info is None
                    and not forward_batch.is_extend_in_batch
                ),
            )
        metadata = self.graph_metadata[bs]
        if metadata.welm_decode_metadata_in_graph:
            # The graph reads the registry inputs captured by run_once, not the
            # live out_cache_loc carried by build_replay_fb_view. No device work
            # belongs here: the prologue runs once inside the model graph.
            self.forward_metadata = metadata
            self.graph_mode = True
            return
        self._apply_cuda_graph_metadata(
            bs=bs,
            req_pool_indices=forward_batch.req_pool_indices,
            seq_lens=forward_batch.seq_lens,
            seq_lens_cpu=(
                forward_batch.seq_lens.cpu()
                if in_capture
                else forward_batch.seq_lens_cpu
            ),
            forward_mode=forward_batch.forward_mode,
            spec_info=forward_batch.spec_info,
            out_cache_loc=forward_batch.out_cache_loc,
        )

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        if self.forward_metadata.welm_decode_metadata_in_graph:
            self._prepare_welm_decode_metadata_device(forward_batch)
        if self.use_welm_flash_attn:
            # run_once invokes this for each warmup AND the actual capture.
            # Capture must record fresh producers, not reuse warmup schedules.
            self.forward_metadata.welm_flash_schedules.clear()
            self.forward_metadata.welm_flash_mirror_q_lengths = None

    def _prepare_welm_decode_metadata_device(
        self, forward_batch: ForwardBatch
    ) -> None:
        """Capture ordinary decode metadata from fixed registry input buffers."""
        metadata = self.forward_metadata
        seq_lens = forward_batch.seq_lens
        if self._use_fused_welm_decode_metadata():
            from .welm_decode_metadata import prepare_welm_decode_metadata

            prepare_welm_decode_metadata(
                req_to_token=self.req_to_token,
                req_ids=forward_batch.req_pool_indices,
                seq_lens=seq_lens,
                write_locs=forward_batch.out_cache_loc,
                swa_map=(self.full_to_swa_index_mapping if self.is_hybrid_swa else None),
                metadata=metadata,
                page_size=self.page_size,
            )
            return
        # This copy is captured, not a Python cache populated only at warmup.
        metadata.full_out_cache_loc_int64.copy_(forward_batch.out_cache_loc)
        valid_rows = seq_lens > 0
        self._prepare_welm_graph_page_tables_device(
            metadata,
            forward_batch.req_pool_indices,
            seq_lens,
            valid_rows,
            self.graph_metadata["welm_decode_page_starts"],
            self.graph_metadata["welm_decode_page_in_bounds"],
        )

        if metadata.swa_out_cache_loc is not None:
            full_write_locs = torch.where(valid_rows, forward_batch.out_cache_loc, 0)
            swa_write_locs = self.token_to_kv_pool.translate_loc_from_full_to_swa(
                full_write_locs
            )
            metadata.swa_out_cache_loc.copy_(
                torch.where(valid_rows, swa_write_locs, 0)
            )

        # seq_lens already aliases the registry input; no self-copy is needed.
        # cu_seqlens_q and max_seqlen_q are capture-bucket constants (one Q/row).
        metadata.welm_flash_seqused_q.copy_(valid_rows)
        metadata.welm_flash_seqused_kv.copy_(torch.where(valid_rows, seq_lens, 0))

    def _use_fused_welm_decode_metadata(self) -> bool:
        return (
            self.use_welm_flash_attn
            and self.is_hybrid_swa == self.use_sliding_window_kv_pool
        )

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        """Init the metadata for a forward pass."""
        self.forward_metadata = ForwardMetadata()
        if (
            self.is_welm_v4
            and forward_batch.out_cache_loc is not None
            and (
                forward_batch.forward_mode.is_decode()
                or forward_batch.forward_mode.is_target_verify()
            )
        ):
            # Eager forwards have no persistent graph input to refresh. Share
            # this one conversion across Full layers for the current forward.
            self.forward_metadata.full_out_cache_loc_int64 = (
                forward_batch.out_cache_loc.to(torch.int64)
            )
        # Ordinary WeLM prefill already has authoritative CPU lengths. Avoid
        # a device scalar as a Python slice bound and an extend-lens D2H: both
        # would drain pending forward-stream work under scheduler overlap.
        welm_cpu_prefill = (
            self.use_welm_flash_attn
            and self.model_dtype == torch.bfloat16
            and not get_parallel().enable_dp_attention
            and self.attn_cp_size == 1
            and forward_batch.forward_mode in (ForwardMode.EXTEND, ForwardMode.MIXED)
            and forward_batch.seq_lens_cpu is not None
            and forward_batch.extend_seq_lens_cpu is not None
        )
        seq_lens_max = (
            int(forward_batch.seq_lens_cpu.max().item())
            if welm_cpu_prefill
            else forward_batch.seq_lens.max()
        )
        if forward_batch.forward_mode.is_target_verify():
            seq_lens_max += self.speculative_num_draft_tokens
        elif (
            forward_batch.forward_mode.is_decode_or_idle()
            and forward_batch.spec_info is not None
            and not bool(
                getattr(
                    forward_batch.spec_info, "welmv4_mtp_frozen_kv", False
                )
            )
        ):
            seq_lens_max += self.speculative_step_id + 1
        self.forward_metadata.block_tables = (
            self.req_to_token_pool.req_to_token[
                forward_batch.req_pool_indices, :seq_lens_max
            ][:, :: self.page_size]
            // self.page_size
        )
        if self.is_hybrid_swa:
            self.forward_metadata.block_tables_swa = (
                (
                    self.full_to_swa_index_mapping[
                        self.req_to_token_pool.req_to_token[
                            forward_batch.req_pool_indices, :seq_lens_max
                        ]
                    ][:, :: self.page_size]
                    // self.page_size
                )
                .to(torch.int32)
                .contiguous()
            )
        if forward_batch.extend_seq_lens is not None:
            self.forward_metadata.extend_seq_lens = forward_batch.extend_seq_lens
            self.forward_metadata.extend_seq_lens_cpu_int = (
                torch.tensor(
                    forward_batch.extend_seq_lens_cpu, dtype=torch.int32, device="cpu"
                )
                if welm_cpu_prefill
                else forward_batch.extend_seq_lens.cpu().int()
            )
        if forward_batch.seq_lens is not None:
            self.forward_metadata.seq_lens = forward_batch.seq_lens.int()
        else:
            self.forward_metadata.seq_lens = forward_batch.seq_lens_cpu.to(
                self.device
            ).int()

        # WeLM MTP has two different length semantics during TARGET_VERIFY:
        # ForwardBatch.seq_lens is the pre-verify length L used by ngram
        # embedding, while attention must see the post-write KV length L + D.
        # The addition also creates independent storage, so attention metadata
        # cannot overwrite the ForwardBatch input when it is already int32.
        if (
            self.is_welm_v4
            and forward_batch.forward_mode.is_target_verify()
            and not _is_dflash_verify(forward_batch.spec_info)
        ):
            self.forward_metadata.seq_lens = (
                self.forward_metadata.seq_lens
                + self.speculative_num_draft_tokens
            )

        if self.use_welm_flash_attn:
            if (
                forward_batch.forward_mode.is_decode_or_idle()
                and forward_batch.spec_info is not None
                and not bool(
                    getattr(forward_batch.spec_info, "welmv4_mtp_frozen_kv", False)
                )
            ):
                self.forward_metadata.seq_lens = (
                    self.forward_metadata.seq_lens + self.speculative_step_id + 1
                )
            self._prepare_welm_flash_metadata_inputs(
                forward_batch, pin_memory=welm_cpu_prefill
            )

        self.forward_metadata.seq_lens_cpu_int = forward_batch.seq_lens_cpu.int()
        if (
            not forward_batch.forward_mode.is_draft_extend_v2()
            and not forward_batch.forward_mode.is_target_verify()
        ):
            seq_lens_list_cumsum = np.cumsum(forward_batch.extend_seq_lens_cpu)
            self.forward_metadata.seq_lens_list_cumsum = seq_lens_list_cumsum

        if forward_batch.forward_mode.is_target_verify() and not _is_dflash_verify(
            forward_batch.spec_info
        ):
            self.forward_metadata.seq_lens_cpu_int += self.speculative_num_draft_tokens
        elif (
            forward_batch.forward_mode.is_decode_or_idle()
            and forward_batch.spec_info is not None
            and not bool(
                getattr(
                    forward_batch.spec_info, "welmv4_mtp_frozen_kv", False
                )
            )
        ):
            self.forward_metadata.seq_lens_cpu_int += self.speculative_step_id + 1

        # Set actual_seq_lengths_q from the pre-pad batch size so that the DSA
        # indexer reads a value consistent with actual_seq_lengths_kv /
        # block_tables (which are also built from the pre-pad batch here).
        # Without this, eager decode under DP attention pads q to the global
        # max while kv stays local, causing a shape mismatch in
        # npu_lightning_indexer.
        if (
            forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            self.forward_metadata.actual_seq_lengths_q = torch.arange(
                self.speculative_num_draft_tokens,
                self.speculative_num_draft_tokens
                + forward_batch.seq_lens.shape[0] * self.speculative_num_draft_tokens,
                self.speculative_num_draft_tokens,
                dtype=torch.int32,
                device=self.device,
            )
        elif forward_batch.forward_mode.is_decode_or_idle():
            self.forward_metadata.actual_seq_lengths_q = torch.tensor(
                [1 + i for i in range(forward_batch.seq_lens.shape[0])],
                dtype=torch.int32,
                device=self.device,
            )

        if (
            self.use_mla
            and forward_batch.forward_mode.is_extend()
            and not forward_batch.forward_mode.is_draft_extend_v2()
            and not forward_batch.forward_mode.is_target_verify()
            and sum(forward_batch.extend_prefix_lens_cpu) > 0
        ):
            self.forward_metadata.prefix_lens = forward_batch.extend_prefix_lens.to(
                "cpu"
            )
            seq_prefix_lens = self.forward_metadata.prefix_lens.tolist()
            self.forward_metadata.flatten_prefix_block_tables = torch.empty(
                0, dtype=torch.int32
            ).to(self.device)
            for req_idx, seq_len in zip(
                forward_batch.req_pool_indices.tolist(), seq_prefix_lens
            ):
                req_indices = self.req_to_token_pool.req_to_token[req_idx]
                req_prefix_block_tables = (
                    req_indices[:seq_len][:: self.page_size] // self.page_size
                )
                self.forward_metadata.flatten_prefix_block_tables = torch.cat(
                    (
                        self.forward_metadata.flatten_prefix_block_tables,
                        torch.flatten(req_prefix_block_tables),
                    )
                )

        if self.use_sliding_window_kv_pool and forward_batch.out_cache_loc is not None:
            self.forward_metadata.swa_out_cache_loc = (
                self.token_to_kv_pool.translate_loc_from_full_to_swa(
                    forward_batch.out_cache_loc
                )
            )

        self.graph_mode = False

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        if self.is_welm_v4:
            self.full_out_cache_loc_int64_buf = torch.empty(
                max_num_tokens, dtype=torch.int64, device=self.device
            )
        total_context_len = self.max_context_len + self.page_size - 1
        if self.speculative_num_draft_tokens is not None:
            total_context_len += self.speculative_num_draft_tokens
        self.graph_metadata = {
            "block_tables": torch.empty(
                (max_bs, total_context_len // self.page_size),
                dtype=torch.int32,
                device=self.device,
            ),
        }
        if self.capture_welm_decode_metadata:
            page_starts = (
                torch.arange(
                    self.graph_metadata["block_tables"].shape[1],
                    dtype=torch.int64,
                    device=self.device,
                )
                * self.page_size
            )
            self.graph_metadata["welm_decode_page_starts"] = page_starts
            self.graph_metadata["welm_decode_page_in_bounds"] = (
                page_starts < self.req_to_token.shape[1]
            )
        if self.is_hybrid_swa:
            self.graph_metadata["block_tables_swa"] = torch.empty(
                (max_bs, total_context_len // self.page_size),
                dtype=torch.int32,
                device=self.device,
            )
        if self.is_hybrid_swa and not self.use_welm_flash_attn:
            # SWA mask: True = masked out (don't attend), False = attend.
            # Pre-allocated at max size, sliced per batch size during capture,
            # content updated via copy_() during replay.
            self.graph_metadata["swa_mask"] = torch.ones(
                (max_bs, 1, total_context_len),
                dtype=torch.bool,
                device=self.device,
            )
            # Pre-allocated index buffer for mask generation during replay,
            # avoids torch.arange allocation on every replay step.
            self.graph_metadata["swa_indices"] = torch.arange(
                total_context_len, device=self.device, dtype=torch.int32
            )
        if self.use_sliding_window_kv_pool:
            # Shared by capture buckets, updated before attention consumes it.
            self.swa_out_cache_loc_buf = torch.zeros(
                max_num_tokens,
                dtype=torch.int64,
                device=self.device,
            )
        # V4-specific extra graph buffers. Default no-op on the base class;
        # DeepseekV4AscendAttnBackend overrides.
        self._init_dsv4_graph_buffers(max_bs=max_bs, max_num_tokens=max_num_tokens)

    def _init_dsv4_graph_buffers(self, *, max_bs: int, max_num_tokens: int) -> None:
        """Hook for V4-Flash to preallocate dsv4-specific graph buffers.

        Default no-op. Overridden by DeepseekV4AscendAttnBackend.
        """
        pass

    def _init_cuda_graph_metadata(
        self,
        bs: int,
        forward_mode: ForwardMode,
        seq_lens: torch.Tensor,
        out_cache_loc: Optional[torch.Tensor] = None,
        *,
        welm_decode_metadata_in_graph: bool = False,
    ) -> ForwardMetadata:
        """Create and store the per-bs ForwardMetadata for CUDA graph capture."""
        metadata = ForwardMetadata(
            welm_decode_metadata_in_graph=welm_decode_metadata_in_graph
        )
        if self.is_welm_v4 and out_cache_loc is not None and (
            forward_mode.is_decode_or_idle() or forward_mode.is_target_verify()
        ):
            metadata.full_out_cache_loc_int64 = self.full_out_cache_loc_int64_buf[
                : out_cache_loc.numel()
            ]
        metadata.block_tables = self.graph_metadata["block_tables"][:bs, :]
        if self.is_hybrid_swa:
            metadata.block_tables_swa = self.graph_metadata["block_tables_swa"][:bs, :]
        if self.is_hybrid_swa and not self.use_welm_flash_attn:
            metadata.swa_mask = self.graph_metadata["swa_mask"][:bs, :, :]
        if self.use_sliding_window_kv_pool and out_cache_loc is not None:
            num_tokens = out_cache_loc.shape[0]
            metadata.swa_out_cache_loc = self.swa_out_cache_loc_buf[:num_tokens]
        if not welm_decode_metadata_in_graph:
            metadata.seq_lens_cpu_list = seq_lens.cpu().int().tolist()
        metadata.seq_lens = seq_lens
        if self.is_welm_v4 and forward_mode.is_target_verify():
            # Keep the graph input's pre-verify L intact for WeLM ngram
            # embedding. Attention owns this stable capture buffer and replay
            # fills it with L + D in _apply_cuda_graph_metadata().
            metadata.seq_lens = torch.empty_like(seq_lens)
        if self.is_welm_v4 and (
            forward_mode.is_target_verify() or forward_mode.is_draft_extend_v2()
        ):
            # Graph capture has a fixed B x D query buffer. Replay updates the
            # device-side cumulative lengths so padded request rows become
            # zero-width, while these CPU values describe the capture bucket.
            draft_token_num = int(self.speculative_num_draft_tokens or 0)
            if draft_token_num < 1:
                raise RuntimeError(
                    "WeLM MTP graph capture requires a positive verify width."
                )
            metadata.extend_seq_lens_cpu_int = torch.full(
                (bs,), draft_token_num, dtype=torch.int32, device="cpu"
            )
            metadata.seq_lens_cpu_int = seq_lens.cpu().int()
            if forward_mode.is_target_verify():
                metadata.seq_lens_cpu_int = (
                    metadata.seq_lens_cpu_int + draft_token_num
                )
        if forward_mode.is_target_verify() or forward_mode.is_draft_extend_v2():
            metadata.actual_seq_lengths_q = torch.arange(
                self.speculative_num_draft_tokens,
                self.speculative_num_draft_tokens
                + bs * self.speculative_num_draft_tokens,
                self.speculative_num_draft_tokens,
                dtype=torch.int32,
                device=seq_lens.device,
            )
        else:
            metadata.actual_seq_lengths_q = torch.tensor(
                [1 + i for i in range(bs)],
                dtype=torch.int32,
                device=seq_lens.device,
            )
        if self.use_welm_flash_attn:
            width = (
                self.speculative_num_draft_tokens
                if forward_mode.is_target_verify() or forward_mode.is_draft_extend_v2()
                else 1
            )
            # Fixed per-request upper bound, including fully padded replays.
            metadata.welm_flash_max_seqlen_q = width
            # Unlike the Triton cu buffer, this describes the entire physical
            # B_bucket x width tensor and does not shrink with the live batch.
            metadata.welm_flash_cu_seqlens_q = (
                torch.arange(bs + 1, dtype=torch.int32, device=seq_lens.device) * width
            )
            metadata.welm_flash_seqused_q = torch.empty(
                bs, dtype=torch.int32, device=seq_lens.device
            )
            metadata.welm_flash_seqused_kv = torch.empty(
                bs, dtype=torch.int32, device=seq_lens.device
            )
        if forward_mode.is_dllm_extend():
            extend_seq_lens_cpu_int = torch.tensor(
                [self.dllm_block_size for i in range(bs)],
                dtype=torch.int32,
                device=seq_lens.device,
            )
            metadata.seq_lens_list_cumsum = (
                torch.cumsum(extend_seq_lens_cpu_int, dim=0).int().tolist()
            )
        if (
            self.q_head_num_padding is not None
            and self.q_head_num_padding > self.tp_q_head_num
        ):
            dtype = self.model_dtype if self.model_dtype is not None else torch.bfloat16
            metadata.nope_padding = torch.empty(
                [
                    bs,
                    1,
                    self.q_head_num_padding - self.tp_q_head_num,
                    self.kv_lora_rank,
                ],
                dtype=dtype,
                device=seq_lens.device,
            )
            metadata.rope_padding = torch.empty(
                [
                    bs,
                    1,
                    self.q_head_num_padding - self.tp_q_head_num,
                    self.qk_rope_head_dim,
                ],
                dtype=dtype,
                device=seq_lens.device,
            )
        self.graph_metadata[bs] = metadata
        return metadata

    def _apply_cuda_graph_metadata(
        self,
        bs: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        forward_mode: ForwardMode,
        spec_info: Optional[SpecInput],
        out_cache_loc: Optional[torch.Tensor] = None,
    ):
        """Eager preparation for graph paths without captured decode metadata.

        Public entry: :py:meth:`init_forward_metadata_out_graph`.
        """
        metadata = self.graph_metadata[bs]

        # Verify retains the existing out-of-graph refresh boundary. The kernel
        # reads pre-verify L and writes L+D to an independent attention buffer;
        # it never changes positions, the speculative mask, or OE's input L.
        if (
            forward_mode.is_target_verify()
            and not _is_dflash_verify(spec_info)
            and out_cache_loc is not None
            and self._use_fused_welm_decode_metadata()
        ):
            from .welm_decode_metadata import prepare_welm_decode_metadata

            width = int(self.speculative_num_draft_tokens)
            prepare_welm_decode_metadata(
                req_to_token=self.req_to_token,
                req_ids=req_pool_indices[:bs],
                seq_lens=seq_lens[:bs],
                write_locs=out_cache_loc,
                swa_map=(self.full_to_swa_index_mapping if self.is_hybrid_swa else None),
                metadata=metadata,
                page_size=self.page_size,
                query_width=width,
                length_delta=width,
                attention_lens=metadata.seq_lens,
            )
            if metadata.full_sink_prefill_cu_q_lens is not None:
                cu_q_lens = metadata.full_sink_prefill_cu_q_lens
                cu_q_lens.zero_()
                torch.cumsum(
                    metadata.welm_flash_seqused_q,
                    dim=0,
                    out=cu_q_lens[1 : bs + 1],
                )
            self.forward_metadata = metadata
            self.graph_mode = True
            return

        if metadata.full_out_cache_loc_int64 is not None and out_cache_loc is not None:
            n = out_cache_loc.numel()
            metadata.full_out_cache_loc_int64[:n].copy_(out_cache_loc)
            metadata.full_out_cache_loc_int64[n:].zero_()

        # Keep a copy of the pre-normalized lengths. TARGET_VERIFY below adds
        # D to the live KV lengths, so this mask must be formed first. Capture
        # buckets place real requests first and zero-fill padding requests.
        welm_mtp_real_rows = None
        if self.is_welm_v4 and (
            forward_mode.is_target_verify() or forward_mode.is_draft_extend_v2()
        ):
            welm_mtp_real_rows = seq_lens[:bs] > 0
        flash_real_rows = seq_lens[:bs] > 0 if self.use_welm_flash_attn else None

        # refill the captured SWA write-target buffer in place from the live loc
        if self.use_sliding_window_kv_pool and out_cache_loc is not None:
            n = out_cache_loc.shape[0]
            self.swa_out_cache_loc_buf[n:].zero_()
            self.swa_out_cache_loc_buf[:n].copy_(
                self.token_to_kv_pool.translate_loc_from_full_to_swa(out_cache_loc)
            )
        max_len = seq_lens_cpu[:bs].max().item()
        if forward_mode.is_target_verify() and not _is_dflash_verify(spec_info):
            max_len += self.speculative_num_draft_tokens
        elif (
            forward_mode.is_decode_or_idle()
            and spec_info is not None
            and not bool(getattr(spec_info, "welmv4_mtp_frozen_kv", False))
        ):
            max_len += self.speculative_step_id + 1
        max_seq_pages = (max_len + self.page_size - 1) // self.page_size

        if self.is_hybrid_swa:
            metadata.block_tables_swa[:bs, :max_seq_pages].copy_(
                self.full_to_swa_index_mapping[
                    self.req_to_token[req_pool_indices[:bs], :max_len]
                ][:, :: self.page_size]
                // self.page_size
            )
            metadata.block_tables_swa[:bs, max_seq_pages:].fill_(0)
            metadata.block_tables_swa[bs:, :].fill_(0)

            # Only generic FIA consumes this dense mask. WeLM MTP Triton and
            # native FlashAttn use page tables/lengths and their causal templates.
            if welm_mtp_real_rows is None and not self.use_welm_flash_attn:
                # True = masked out (don't attend), False = attend.
                seq_lens_int = seq_lens[:bs].int()
                starts = torch.clamp(seq_lens_int - self.sliding_window_size, min=0)
                indices = self.graph_metadata["swa_indices"]
                start_exp = starts.unsqueeze(1)
                seq_exp = seq_lens_int.unsqueeze(1)
                mask = (indices.unsqueeze(0) < start_exp) | (
                    indices.unsqueeze(0) >= seq_exp
                )
                metadata.swa_mask[:bs, 0, :].copy_(mask)
                metadata.swa_mask[bs:, :, :].fill_(True)
        metadata.block_tables[:bs, :max_seq_pages].copy_(
            self.req_to_token[req_pool_indices[:bs], 0 : max_len : self.page_size]
            // self.page_size
        )

        metadata.block_tables[:bs, max_seq_pages:].fill_(0)
        metadata.block_tables[bs:, :].fill_(0)

        attention_seq_lens = seq_lens
        if forward_mode.is_target_verify():
            attention_seq_lens = (
                seq_lens + self.speculative_num_draft_tokens
            )
        elif (
            forward_mode.is_decode_or_idle()
            and spec_info is not None
            and not bool(getattr(spec_info, "welmv4_mtp_frozen_kv", False))
        ):
            attention_seq_lens = seq_lens + self.speculative_step_offset_npu
        metadata.seq_lens[:bs].copy_(attention_seq_lens[:bs])

        if self.use_welm_flash_attn:
            width = (
                self.speculative_num_draft_tokens
                if forward_mode.is_target_verify() or forward_mode.is_draft_extend_v2()
                else 1
            )
            metadata.welm_flash_seqused_q.copy_(flash_real_rows.to(torch.int32) * width)
            metadata.welm_flash_seqused_kv.copy_(
                torch.where(flash_real_rows, attention_seq_lens[:bs], 0)
            )

        if (
            welm_mtp_real_rows is not None
            and metadata.full_sink_prefill_cu_q_lens is not None
        ):
            # The captured Triton kernels keep this storage address. Updating
            # it before replay lets a larger bucket safely execute a smaller
            # real batch: real rows contribute D, padding rows contribute 0.
            draft_token_num = int(self.speculative_num_draft_tokens)
            q_lens = welm_mtp_real_rows.to(torch.int32) * draft_token_num
            cu_q_lens = metadata.full_sink_prefill_cu_q_lens
            cu_q_lens.zero_()
            torch.cumsum(q_lens, dim=0, out=cu_q_lens[1 : bs + 1])

        self.forward_metadata = metadata

        self.graph_mode = True

    def _pad_topk_indices(
        self, topk_indices: torch.Tensor, num_tokens: int
    ) -> torch.Tensor:
        current_tokens = topk_indices.shape[0]
        if current_tokens == num_tokens:
            return topk_indices

        assert current_tokens <= num_tokens, (
            f"topk_indices rows ({current_tokens}) > num_tokens ({num_tokens}); "
            "this indicates a mismatch between indexer output and q layout."
        )

        pad_size = num_tokens - current_tokens
        padding = torch.full(
            (pad_size, topk_indices.shape[1]),
            -1,
            dtype=topk_indices.dtype,
            device=topk_indices.device,
        )
        return torch.cat([topk_indices, padding], dim=0)

    def get_cuda_graph_seq_len_fill_value(self):
        return 0

    def _generate_alibi_bias(
        self,
        seq_len: int,
        slopes: torch.Tensor,
        num_heads: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        position_point = (
            torch.arange(seq_len).view(1, 1, -1).expand(num_heads, -1, -1).to(device)
        )
        alibi = slopes.view(-1, 1, 1) * position_point
        alibi_bias = alibi.view(num_heads, 1, seq_len).to(device).to(dtype)
        return alibi_bias

    def generate_alibi_bias(
        self,
        q_seq_len: int,
        kv_seq_len: int,
        slopes: torch.Tensor,
        num_heads: int,
        device: torch.device,
        is_extend: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        MAX_LEN_ALB = 5000
        max_seq_len = max(kv_seq_len, q_seq_len, MAX_LEN_ALB)
        if getattr(self, "alibi_bias", None) is None:
            self.alibi_bias = self._generate_alibi_bias(
                max_seq_len, slopes, num_heads, device, dtype
            )

        if getattr(self, "super_mask", None) is None:
            super_mask = torch.ones(size=(1, max_seq_len, max_seq_len), dtype=dtype)
            super_mask = super_mask.float().fill_(float("-inf")).type_as(super_mask)
            super_mask = torch.triu(super_mask, 1).to(device)
            self.super_mask = super_mask
        if is_extend:
            return (
                self.alibi_bias[:, :q_seq_len, :kv_seq_len]
                + self.super_mask[:, :q_seq_len, :kv_seq_len]
            )
        else:
            return self.alibi_bias[:, :q_seq_len, :kv_seq_len]

    def attn_alibi(
        self,
        q,
        k_cache,
        v_cache,
        block_tables,
        seq_lens,
        query_lens,
        scale_value,
        num_heads,
        slopes,
        is_extend,
    ):
        curr = 0
        num_prompts = query_lens.shape[0]
        head_size = k_cache.shape[3]
        head_size_v = v_cache.shape[3]
        block_size = k_cache.shape[1]
        attn_output = []
        for i in range(num_prompts):
            seq_len = seq_lens[i].item()
            block_table = block_tables[i]

            j = torch.arange(seq_len, device=block_table.device)

            block_number = block_table[j // block_size]
            block_offset = j % block_size

            k = k_cache[block_number, block_offset]
            v = v_cache[block_number, block_offset]
            k = k.view(seq_len, num_heads, head_size)
            v = v.view(seq_len, num_heads, head_size_v)

            if is_extend:
                q_len = query_lens[i].item()
                query = q[curr : curr + q_len]
            else:
                q_len = 1
                query = q[curr : curr + 1]

            query = query.to(torch.float32)
            query = query * scale_value
            query = query.permute(1, 0, 2)
            k = k.permute(1, 2, 0)

            score = torch.bmm(query, k)
            score = score.to(torch.float32)
            if slopes is not None:
                alibi_bias = self.generate_alibi_bias(
                    q_seq_len=q_len,
                    kv_seq_len=seq_len,
                    slopes=slopes,
                    num_heads=num_heads,
                    device=q.device,
                    is_extend=is_extend,
                    dtype=query.dtype,
                )
                score = score + alibi_bias
            score = torch.max(score, torch.tensor(torch.finfo(score.dtype).min))
            p = torch.nn.functional.softmax(score, dim=-1)
            v = v.permute(1, 0, 2)
            out = torch.bmm(p, v)
            out = out.permute(1, 0, 2)
            out = out.reshape(-1, num_heads * head_size_v)
            attn_output.append(out)
            curr += q_len
        attn_output = torch.cat(attn_output, dim=0).to(q.dtype).to(q.device)
        attn_output = attn_output.view(-1, num_heads * head_size)
        return attn_output

    def do_cp_balance_attn(
        self,
        q_nope,
        k_nope,
        q_pe,
        k_pe,
        topk_indices,
        layer,
        actual_seq_qlen,
        actual_seq_lengths_kv,
    ):
        seq_len = q_nope.shape[0]
        split_len = (seq_len + 1) // 2
        q_nope_prev, q_nope_next = torch.split(q_nope, split_len, dim=0)
        q_rope_prev, q_rope_next = torch.split(q_pe, split_len, dim=0)
        q_nope_prev = q_nope_prev.contiguous()
        q_nope_next = q_nope_next.contiguous()
        q_rope_prev = q_rope_prev.contiguous()
        q_rope_next = q_rope_next.contiguous()
        topk_indices = _expand_dsa_sparse_indices(topk_indices)
        topk_indices_prev, topk_indices_next = torch.split(
            topk_indices, split_len, dim=0
        )

        actual_seq_qlen_prev, actual_seq_qlen_next = actual_seq_qlen
        actual_seq_lengths_kv_prev, actual_seq_lengths_kv_next = actual_seq_lengths_kv

        attn_out_prev, _, _ = torch_npu.npu_sparse_flash_attention(
            query=q_nope_prev,
            key=k_nope,
            value=k_nope,
            query_rope=q_rope_prev,
            key_rope=k_pe,
            sparse_indices=topk_indices_prev,
            scale_value=layer.scaling,
            actual_seq_lengths_query=actual_seq_qlen_prev.to(
                device=q_nope.device, dtype=torch.int32
            ),
            actual_seq_lengths_kv=actual_seq_lengths_kv_prev.to(
                device=q_nope.device, dtype=torch.int32
            ),
            block_table=self.forward_metadata.block_tables,
            sparse_block_size=1,
            layout_query="TND",
            layout_kv="PA_BSND",
            sparse_mode=3,
            attention_mode=2,
            return_softmax_lse=False,
        )
        attn_out_next, _, _ = torch_npu.npu_sparse_flash_attention(
            query=q_nope_next,
            key=k_nope,
            value=k_nope,
            query_rope=q_rope_next,
            key_rope=k_pe,
            sparse_indices=topk_indices_next,
            scale_value=layer.scaling,
            actual_seq_lengths_query=actual_seq_qlen_next.to(
                device=q_nope.device, dtype=torch.int32
            ),
            actual_seq_lengths_kv=actual_seq_lengths_kv_next.to(
                device=q_nope.device, dtype=torch.int32
            ),
            block_table=self.forward_metadata.block_tables,
            sparse_block_size=1,
            layout_query="TND",
            layout_kv="PA_BSND",
            sparse_mode=3,
            attention_mode=2,
            return_softmax_lse=False,
        )
        return torch.cat([attn_out_prev, attn_out_next], dim=0)

    def do_cp_attn_fia(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        """CP-aware attention for standard (non-MLA) models using FIA on Ascend NPU.

        Uses npu_fused_infer_attention_score with paged KV cache (block_table).
        The KV cache must already contain the full gathered sequence
        (written by _cp_allgather_and_save_kv_npu before this call).

        Args:
            q:            Query tensor, shape [total_q_tokens, tp_q_head_num * qk_head_dim]
            k_cache:      Full key cache from token_to_kv_pool
            v_cache:      Full value cache from token_to_kv_pool
            layer:        RadixAttention layer
            forward_batch: ForwardBatch with attn_cp_metadata populated

        Returns:
            attn_output [total_q_tokens, tp_q_head_num * v_head_dim]
        """
        cp_meta = forward_batch.attn_cp_metadata

        # Local tokens are laid out [all_seqs_prev, all_seqs_next]; split at
        # total_q_prev_tokens rather than the midpoint to support bs > 1.
        split = cp_meta.total_q_prev_tokens
        q_prev = (
            q[:split].contiguous().reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)
        )
        q_next = (
            q[split:].contiguous().reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)
        )

        k_cache_paged = k_cache.view(
            -1, self.page_size, layer.tp_k_head_num * layer.qk_head_dim
        )
        v_cache_paged = v_cache.view(
            -1, self.page_size, layer.tp_v_head_num * layer.v_head_dim
        )

        attn_out_prev, _ = torch.ops.npu.npu_fused_infer_attention_score(
            q_prev,
            k_cache_paged,
            v_cache_paged,
            block_table=self.forward_metadata.block_tables,
            block_size=self.page_size,
            num_heads=layer.tp_q_head_num,
            num_key_value_heads=layer.tp_k_head_num,
            input_layout="TND",
            atten_mask=self.fia_mask,
            sparse_mode=3,
            next_tokens=0,
            scale=layer.scaling,
            actual_seq_lengths=np.cumsum(cp_meta.actual_seq_q_prev_list).tolist(),
            actual_seq_lengths_kv=cp_meta.kv_len_prev_list,
        )

        attn_out_next, _ = torch.ops.npu.npu_fused_infer_attention_score(
            q_next,
            k_cache_paged,
            v_cache_paged,
            block_table=self.forward_metadata.block_tables,
            block_size=self.page_size,
            num_heads=layer.tp_q_head_num,
            num_key_value_heads=layer.tp_k_head_num,
            input_layout="TND",
            atten_mask=self.fia_mask,
            sparse_mode=3,
            next_tokens=0,
            scale=layer.scaling,
            actual_seq_lengths=np.cumsum(cp_meta.actual_seq_q_next_list).tolist(),
            actual_seq_lengths_kv=cp_meta.kv_len_next_list,
        )

        attn_out = torch.cat([attn_out_prev, attn_out_next], dim=0)
        return attn_out.view(-1, layer.tp_q_head_num * layer.v_head_dim)

    def forward_sparse(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        # For multi_head latent attention
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
        topk_indices: torch.Tensor = None,
    ):

        is_prefill = (
            forward_batch.forward_mode.is_extend()
            and not forward_batch.forward_mode.is_draft_extend_v2()
            and not forward_batch.forward_mode.is_target_verify()
        )

        if save_kv_cache:
            k = k.view(-1, layer.tp_k_head_num, self.kv_lora_rank)
            k_rope = k_rope.view(-1, layer.tp_k_head_num, self.qk_rope_head_dim)
            self.token_to_kv_pool.set_kv_buffer(
                layer, forward_batch.out_cache_loc, k, k_rope
            )
        q_nope, q_pe = q, q_rope
        k_nope, k_pe = self.token_to_kv_pool.get_kv_buffer(layer.layer_id)

        if is_prefill:
            if self.forward_metadata.actual_seq_lengths_q is not None:
                actual_seq_qlen = self.forward_metadata.actual_seq_lengths_q
            else:
                actual_seq_qlen = torch.cumsum(forward_batch.extend_seq_lens, dim=0)
        else:
            if self.forward_metadata.actual_seq_lengths_q is None:
                if (
                    forward_batch.forward_mode.is_draft_extend_v2()
                    or forward_batch.forward_mode.is_target_verify()
                ):
                    actual_seq_qlen = (
                        torch.arange(
                            self.speculative_num_draft_tokens,
                            self.speculative_num_draft_tokens + q.shape[0],
                            self.speculative_num_draft_tokens,
                            dtype=torch.int32,
                        )
                        .to(q.device)
                        .to(torch.int32)
                    )
                else:
                    actual_seq_qlen = (
                        torch.arange(1, q.shape[0] + 1).to(q.device).to(torch.int32)
                    )
            else:
                actual_seq_qlen = self.forward_metadata.actual_seq_lengths_q

        if self.forward_metadata.actual_seq_lengths_kv is not None:
            actual_seq_lengths_kv = self.forward_metadata.actual_seq_lengths_kv
        elif self.forward_metadata.seq_lens_cpu_int is not None:
            actual_seq_lengths_kv = self.forward_metadata.seq_lens_cpu_int
        else:
            actual_seq_lengths_kv = self.forward_metadata.seq_lens

        if (
            is_prefill
            and is_dsa_enable_prefill_cp()
            and forward_batch.attn_cp_metadata is not None
        ):
            attn_out = self.do_cp_balance_attn(
                q_nope,
                k_nope,
                q_pe,
                k_pe,
                topk_indices,
                layer,
                actual_seq_qlen,
                actual_seq_lengths_kv,
            )
        else:
            if topk_indices is not None:
                topk_indices = self._pad_topk_indices(topk_indices, q_nope.shape[0])
            topk_indices = _expand_dsa_sparse_indices(topk_indices)
            attn_out, _, _ = torch_npu.npu_sparse_flash_attention(
                query=q_nope,
                key=k_nope,
                value=k_nope,
                query_rope=q_pe,
                key_rope=k_pe,
                sparse_indices=topk_indices,
                scale_value=layer.scaling,
                actual_seq_lengths_query=actual_seq_qlen.to(
                    device=q_nope.device, dtype=torch.int32
                ),
                actual_seq_lengths_kv=actual_seq_lengths_kv.to(
                    device=q_nope.device, dtype=torch.int32
                ),
                block_table=self.forward_metadata.block_tables,
                sparse_block_size=1,
                layout_query="TND",
                layout_kv="PA_BSND",
                sparse_mode=3,
                attention_mode=2,
                return_softmax_lse=False,
            )

        return attn_out

    def _forward_extend_kv_mirror(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        sinks: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Run WeLMv4's last-query prefill against the source layer's full K/V.

        A mirror consumer receives one query row per request, while ``k_cache``
        still contains every prefix and extend token.  Ordinary prefill metadata
        describes ``extend_seq_lens`` query rows and therefore cannot be reused:
        the attention call needs Q length 1 per request together with the
        original, full KV lengths.
        """
        num_queries = q.shape[0]
        if num_queries != forward_batch.batch_size:
            raise RuntimeError(
                "WeLMv4 KV-mirror prefill expects one query per request, but got "
                f"{num_queries} query rows for batch size {forward_batch.batch_size}."
            )

        if self.use_welm_flash_attn:
            return self._forward_welm_flash_attention(
                q, k_cache, v_cache, layer, sinks, mirror_prefill=True
            )

        block_tables = (
            self.forward_metadata.block_tables_swa
            if self._is_swa_layer(layer)
            else self.forward_metadata.block_tables
        )
        if self._use_welm_sink_triton(sinks):
            # KV-mirror prefill has one query per request, so it has the same
            # shape contract as the paged Triton decode kernel.
            if self._is_welm_full_sink_layer(layer, sinks):
                return self._forward_welm_full_sink_decode(
                    q=q,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    layer=layer,
                    block_tables=block_tables,
                    seq_lens=self.forward_metadata.seq_lens[:num_queries],
                    sinks=sinks,
                    mirror_prefill=True,
                )
            if self._is_welm_swa_sink_layer(layer, sinks):
                return self._forward_welm_swa_sink_decode(
                    q=q,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    layer=layer,
                    block_tables=block_tables,
                    seq_lens=self.forward_metadata.seq_lens[:num_queries],
                    sinks=sinks,
                    mirror_prefill=True,
                )
            q = q.contiguous()
            k_cache = k_cache.view(
                -1,
                self.page_size,
                layer.tp_k_head_num,
                layer.qk_head_dim,
            )
            v_cache = v_cache.view(
                -1,
                self.page_size,
                layer.tp_v_head_num,
                layer.v_head_dim,
            )
            return attention_sinks_triton(
                q,
                k_cache,
                v_cache,
                sinks,
                block_tables,
                self.forward_metadata.seq_lens[:num_queries],
                layer.scaling,
                self._get_sink_triton_window_size(layer),
                layer.tp_q_head_num,
                layer.tp_k_head_num,
            )

        actual_seq_kvlen = self.forward_metadata.seq_lens_cpu_int[:num_queries]
        sliding_window = layer.sliding_window_size
        is_sliding_window = sliding_window is not None and sliding_window != -1
        pre_tokens = sliding_window if is_sliding_window else FULL_ATTENTION_WINDOW
        next_tokens = 0 if is_sliding_window else FULL_ATTENTION_WINDOW
        sparse_mode = 4 if is_sliding_window else 3

        q = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)
        key = k_cache.view(
            -1,
            self.page_size,
            layer.tp_k_head_num * layer.qk_head_dim,
        )
        value = v_cache.view(
            -1,
            self.page_size,
            layer.tp_v_head_num * layer.v_head_dim,
        )

        if self._can_use_tnd(layer):
            attn_out, _ = torch_npu.npu_fused_infer_attention_score_v2(
                query=q,
                key=key,
                value=value,
                pre_tokens=pre_tokens,
                next_tokens=next_tokens,
                atten_mask=self.fia_mask,
                block_table=block_tables,
                input_layout="TND",
                block_size=self.page_size,
                num_query_heads=layer.tp_q_head_num,
                num_key_value_heads=layer.tp_k_head_num,
                actual_seq_qlen=list(range(1, num_queries + 1)),
                actual_seq_kvlen=actual_seq_kvlen,
                softmax_scale=layer.scaling,
                sparse_mode=sparse_mode,
                learnable_sink=sinks,
                return_softmax_lse=False,
            )
        else:
            # Keep a generic BSND fallback for checkpoints whose head dimensions
            # are outside FIA's TND whitelist.  Each call still has Q length 1.
            attn_out = torch.empty(
                (num_queries, layer.tp_q_head_num, layer.v_head_dim),
                device=q.device,
                dtype=q.dtype,
            )
            for seq_idx, total_kv_len in enumerate(actual_seq_kvlen.tolist()):
                result, _ = torch_npu.npu_fused_infer_attention_score_v2(
                    query=q[None, seq_idx : seq_idx + 1],
                    key=key,
                    value=value,
                    num_query_heads=layer.tp_q_head_num,
                    num_key_value_heads=layer.tp_k_head_num,
                    input_layout="BSND",
                    block_table=block_tables[seq_idx : seq_idx + 1],
                    block_size=self.page_size,
                    actual_seq_qlen=[1],
                    actual_seq_kvlen=[int(total_kv_len)],
                    atten_mask=self.fia_mask.unsqueeze(0),
                    sparse_mode=sparse_mode,
                    softmax_scale=layer.scaling,
                    pre_tokens=pre_tokens,
                    next_tokens=next_tokens,
                    learnable_sink=sinks,
                    return_softmax_lse=False,
                )
                attn_out[seq_idx] = result[0, 0]

        return attn_out.view(-1, layer.tp_q_head_num * layer.v_head_dim)

    def forward_extend(
        self,
        q,
        k,
        v,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        # For multi_head latent attention
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
        topk_indices: Optional[torch.Tensor] = None,
        sinks: Optional[torch.Tensor] = None,
        slopes: Optional[torch.Tensor] = None,
        welm_flash_executor=None,
    ):
        if is_mla_preprocess_enabled() and self.use_mla:
            # MLAPO and MLAPROLOG do save kv_cache
            save_kv_cache = False
        if self.is_dllm_model:
            return self.forward_dllm(
                q,
                k,
                v,
                layer,
                forward_batch,
                save_kv_cache,
                q_rope=q_rope,
                k_rope=k_rope,
            )
        if topk_indices is not None:
            return self.forward_sparse(
                q,
                k,
                v,
                layer,
                forward_batch,
                save_kv_cache,
                q_rope,
                k_rope,
                topk_indices,
            )
        if (
            forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            return self.forward_mtp(
                q,
                k,
                v,
                layer,
                forward_batch,
                save_kv_cache,
                q_rope=q_rope,
                k_rope=k_rope,
                sinks=sinks,
                welm_flash_executor=welm_flash_executor,
            )

        if not self.use_mla:
            # Detect CP mode for prefill (context parallel)
            is_cp_mode = (
                forward_batch.forward_mode.is_context_parallel_extend()
                and forward_batch.attn_cp_metadata is not None
                and self.attn_cp_size > 1
            )

            # In cross attention layer, when there is no vision input,the values of k and v is None
            if save_kv_cache and k is not None and v is not None:
                if is_cp_mode:
                    # All-gather K/V from all CP ranks and write full sequence to KV pool
                    _cp_allgather_and_save_kv_npu(
                        forward_batch,
                        layer,
                        k,
                        v,
                        self.attn_cp_size,
                        self.token_to_kv_pool,
                        swa_loc=self.forward_metadata.swa_out_cache_loc,
                    )
                else:
                    # support cross attention
                    cache_loc = (
                        forward_batch.out_cache_loc
                        if not layer.is_cross_attention
                        else forward_batch.encoder_out_cache_loc
                    )
                    swa_loc = (
                        self.forward_metadata.swa_out_cache_loc
                        if not layer.is_cross_attention
                        else None
                    )
                    self.token_to_kv_pool.set_kv_buffer(
                        layer, KVWriteLoc(cache_loc, swa_loc), k, v
                    )

            k_cache = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
            v_cache = self.token_to_kv_pool.get_value_buffer(layer.layer_id)

            if (
                forward_batch.enable_kv_mirror
                and forward_batch.forward_mode.is_extend_without_speculative()
                and hasattr(forward_batch, "custom_last_index")
            ):
                if is_cp_mode:
                    raise NotImplementedError(
                        "WeLMv4 KV-mirror prefill query pruning is not yet "
                        "supported together with context-parallel prefill on Ascend."
                    )
                return self._forward_extend_kv_mirror(
                    q=q,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    layer=layer,
                    forward_batch=forward_batch,
                    sinks=sinks,
                )

            if self.use_welm_flash_attn:
                return self._forward_welm_flash_attention(
                    q, k_cache, v_cache, layer, sinks
                )

            if sinks is not None or (
                self._has_layerwise_sliding_window(layer) and self.use_fia
            ):
                # Use SWA block tables if hybrid SWA is enabled for this layer
                if self._is_swa_layer(layer):
                    block_tables = self.forward_metadata.block_tables_swa
                else:
                    block_tables = self.forward_metadata.block_tables
                if self.use_fia and not self._use_welm_sink_triton(sinks):
                    if self._can_use_tnd(layer):
                        num_token_padding = q.shape[0]
                        if num_token_padding > forward_batch.num_token_non_padded_cpu:
                            q, k, v = [
                                data[: forward_batch.num_token_non_padded_cpu]
                                for data in [q, k, v]
                            ]
                        q = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)
                        block_size = self.page_size
                        attn_out, _ = torch_npu.npu_fused_infer_attention_score_v2(
                            query=q,
                            key=k_cache.view(
                                -1,
                                self.page_size,
                                layer.tp_k_head_num * layer.qk_head_dim,
                            ),
                            value=v_cache.view(
                                -1,
                                self.page_size,
                                layer.tp_v_head_num * layer.v_head_dim,
                            ),
                            pre_tokens=(
                                layer.sliding_window_size
                                if layer.sliding_window_size != -1
                                else FULL_ATTENTION_WINDOW
                            ),
                            next_tokens=(
                                0
                                if layer.sliding_window_size != -1
                                else FULL_ATTENTION_WINDOW
                            ),
                            atten_mask=self.fia_mask,
                            block_table=block_tables,
                            input_layout="TND",
                            block_size=block_size,
                            num_query_heads=layer.tp_q_head_num,
                            num_key_value_heads=layer.tp_k_head_num,
                            actual_seq_qlen=self.forward_metadata.seq_lens_list_cumsum,
                            actual_seq_kvlen=self.forward_metadata.seq_lens_cpu_int,
                            softmax_scale=layer.scaling,
                            sparse_mode=4 if layer.sliding_window_size != -1 else 3,
                            learnable_sink=sinks,
                            return_softmax_lse=False,
                        )
                        attn_out = attn_out.view(
                            -1, layer.tp_q_head_num * layer.v_head_dim
                        )
                        if num_token_padding != forward_batch.num_token_non_padded_cpu:
                            attn_out = torch.cat(
                                [
                                    attn_out,
                                    attn_out.new_zeros(
                                        num_token_padding - attn_out.shape[0],
                                        *attn_out.shape[1:],
                                    ),
                                ],
                                dim=0,
                            )
                    else:
                        q = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)

                        # FIA BSND with paged KV cache (reads prefix tokens from cache)
                        seq_lens_cpu = forward_batch.seq_lens.cpu().tolist()
                        attn_out = torch.empty(
                            (q.shape[0], layer.tp_q_head_num, layer.v_head_dim),
                            device=q.device,
                            dtype=q.dtype,
                        )
                        q_len_offset = 0
                        for seq_idx, q_len in enumerate(
                            forward_batch.extend_seq_lens_cpu
                        ):
                            if q_len == 0:
                                continue
                            total_kv_len = seq_lens_cpu[seq_idx]
                            result, _ = torch_npu.npu_fused_infer_attention_score_v2(
                                query=q[None, q_len_offset : q_len_offset + q_len],
                                key=k_cache.view(
                                    -1,
                                    self.page_size,
                                    layer.tp_k_head_num * layer.qk_head_dim,
                                ),
                                value=v_cache.view(
                                    -1,
                                    self.page_size,
                                    layer.tp_v_head_num * layer.v_head_dim,
                                ),
                                num_query_heads=layer.tp_q_head_num,
                                num_key_value_heads=layer.tp_k_head_num,
                                input_layout="BSND",
                                block_table=block_tables[seq_idx : seq_idx + 1],
                                block_size=self.page_size,
                                actual_seq_qlen=[q_len],
                                actual_seq_kvlen=[total_kv_len],
                                atten_mask=self.fia_mask.unsqueeze(0),
                                sparse_mode=(
                                    4 if layer.sliding_window_size != -1 else 3
                                ),
                                softmax_scale=layer.scaling,
                                pre_tokens=(
                                    layer.sliding_window_size
                                    if layer.sliding_window_size != -1
                                    else FULL_ATTENTION_WINDOW
                                ),
                                next_tokens=(
                                    0
                                    if layer.sliding_window_size != -1
                                    else FULL_ATTENTION_WINDOW
                                ),
                                learnable_sink=sinks,
                                return_softmax_lse=False,
                            )
                            attn_out[q_len_offset : q_len_offset + q_len] = result[0]
                            q_len_offset += q_len

                        attn_out = attn_out.view(
                            -1, layer.tp_q_head_num * layer.v_head_dim
                        )

                else:
                    if self._is_welm_full_sink_layer(layer, sinks) and not is_cp_mode:
                        return self._forward_welm_full_sink_prefill(
                            q=q,
                            k_cache=k_cache,
                            v_cache=v_cache,
                            layer=layer,
                            forward_batch=forward_batch,
                            block_tables=block_tables,
                            sinks=sinks,
                        )
                    if self._is_welm_swa_sink_layer(layer, sinks) and not is_cp_mode:
                        return self._forward_welm_swa_sink_prefill(
                            q=q,
                            k_cache=k_cache,
                            v_cache=v_cache,
                            layer=layer,
                            forward_batch=forward_batch,
                            block_tables=block_tables,
                            sinks=sinks,
                        )
                    q = q.contiguous()
                    k_cache = k_cache.view(
                        -1,
                        self.page_size,
                        layer.tp_k_head_num,
                        layer.qk_head_dim,
                    )
                    v_cache = v_cache.view(
                        -1,
                        self.page_size,
                        layer.tp_v_head_num,
                        layer.v_head_dim,
                    )
                    attn_out = attention_sinks_prefill_triton(
                        q,
                        k_cache,
                        v_cache,
                        sinks,
                        self.forward_metadata.extend_seq_lens,
                        block_tables,
                        self.forward_metadata.seq_lens,
                        layer.scaling,
                        self._get_sink_triton_window_size(layer),
                        layer.tp_q_head_num,
                        layer.tp_k_head_num,
                    )
                return attn_out

            if is_cp_mode:
                if self.use_fia:
                    attn_output = self.do_cp_attn_fia(
                        q, k_cache, v_cache, layer, forward_batch
                    )
                else:
                    raise NotImplementedError(
                        "CP attention for non-FIA path on Ascend is not yet implemented. "
                        "Set ASCEND_USE_FIA=1 to use FIA-based CP attention."
                    )
                return attn_output

            if self.use_fia:
                if self._can_use_tnd(layer):
                    """FIA supports multi-bs in the current version of CANN"""
                    q = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)
                    num_token_padding = q.shape[0]
                    if num_token_padding > forward_batch.num_token_non_padded_cpu:
                        q, k, v = [
                            data[: forward_batch.num_token_non_padded_cpu]
                            for data in [q, k, v]
                        ]
                    attn_output, _ = torch_npu.npu_fused_infer_attention_score(
                        query=q,
                        key=k_cache.view(
                            -1, self.page_size, layer.tp_k_head_num * layer.qk_head_dim
                        ),
                        value=v_cache.view(
                            -1, self.page_size, layer.tp_v_head_num * layer.v_head_dim
                        ),
                        block_table=self.forward_metadata.block_tables,
                        block_size=self.page_size,
                        atten_mask=self.fia_mask,
                        input_layout="TND",
                        actual_seq_lengths=self.forward_metadata.seq_lens_list_cumsum,
                        actual_seq_lengths_kv=self.forward_metadata.seq_lens_cpu_int,
                        num_key_value_heads=layer.tp_k_head_num,
                        num_heads=layer.tp_q_head_num,
                        scale=layer.scaling,
                        sparse_mode=3,
                    )
                    attn_output = attn_output.view(
                        -1, layer.tp_q_head_num * layer.v_head_dim
                    )

                    if num_token_padding != forward_batch.num_token_non_padded_cpu:
                        attn_output = torch.cat(
                            [
                                attn_output,
                                attn_output.new_zeros(
                                    num_token_padding - attn_output.shape[0],
                                    *attn_output.shape[1:],
                                ),
                            ],
                            dim=0,
                        )
                else:
                    q = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)

                    # FIA BSND with paged KV cache (reads prefix tokens from cache)
                    seq_lens_cpu = forward_batch.seq_lens.cpu().tolist()
                    attn_output = torch.empty(
                        (q.shape[0], layer.tp_q_head_num, layer.v_head_dim),
                        device=q.device,
                        dtype=q.dtype,
                    )
                    q_len_offset = 0
                    for seq_idx, q_len in enumerate(forward_batch.extend_seq_lens_cpu):
                        if q_len == 0:
                            continue
                        total_kv_len = seq_lens_cpu[seq_idx]
                        result, _ = torch_npu.npu_fused_infer_attention_score_v2(
                            query=q[None, q_len_offset : q_len_offset + q_len],
                            key=k_cache.view(
                                -1,
                                self.page_size,
                                layer.tp_k_head_num * layer.qk_head_dim,
                            ),
                            value=v_cache.view(
                                -1,
                                self.page_size,
                                layer.tp_v_head_num * layer.v_head_dim,
                            ),
                            num_query_heads=layer.tp_q_head_num,
                            num_key_value_heads=layer.tp_k_head_num,
                            input_layout="BSND",
                            block_table=self.forward_metadata.block_tables[
                                seq_idx : seq_idx + 1
                            ],
                            block_size=self.page_size,
                            actual_seq_qlen=[q_len],
                            actual_seq_kvlen=[total_kv_len],
                            atten_mask=self.fia_mask.unsqueeze(0),
                            sparse_mode=3,
                            softmax_scale=layer.scaling,
                        )
                        attn_output[q_len_offset : q_len_offset + q_len] = result[0]
                        q_len_offset += q_len

                    attn_output = attn_output.view(
                        -1, layer.tp_q_head_num * layer.v_head_dim
                    )
            elif self.use_fa:
                from flash_attn_npu_v3 import flash_attn_with_kvcache

                q = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)
                k = k_cache.view(
                    -1, self.page_size, layer.tp_k_head_num, layer.qk_head_dim
                )
                v = v_cache.view(
                    -1, self.page_size, layer.tp_v_head_num, layer.v_head_dim
                )
                extend_seq_lens = self.forward_metadata.extend_seq_lens_cpu_int.npu()
                cu_seqlens_q = torch.cat(
                    [
                        torch.zeros(1, dtype=torch.int32).npu(),
                        extend_seq_lens.cumsum(0).to(torch.int32),
                    ]
                )
                max_seqlen_q = extend_seq_lens.max().item()
                attn_output = flash_attn_with_kvcache(
                    q,
                    k,
                    v,
                    cache_seqlens=self.forward_metadata.seq_lens,
                    page_table=self.forward_metadata.block_tables,
                    cu_seqlens_q=cu_seqlens_q,
                    max_seqlen_q=max_seqlen_q,
                    softmax_scale=layer.scaling,
                    causal=True,
                    window_size=[-1, -1],
                    softcap=0.0,
                    rotary_interleaved=False,
                    num_splits=0,
                    sm_margin=0,
                    return_softmax_lse=False,
                )
                attn_output = attn_output.view(
                    -1, layer.tp_q_head_num * layer.v_head_dim
                )
            else:
                causal = True
                if (
                    layer.is_cross_attention
                    or layer.attn_type == AttentionType.ENCODER_ONLY
                ):
                    causal = False
                # there are some accuracy issues in cross attention scene to use torch_npu._npu_flash_attention_qlens
                # forward_batch.encoder_lens is not None in cross attention scend, we add native attn to solve accuracy issues
                # Model skywork-reward-gemma2-2-27B also suffers from precision anomalies, thus the torch native backend becomes beneficial approach.
                if (
                    layer.qk_head_dim <= 128
                    and causal
                    and forward_batch.encoder_lens is None
                    and layer.logit_cap == 0
                    and not getattr(self, "use_native_sdpa", False)
                ):
                    if not self.use_alibi:
                        query = q.reshape(-1, layer.tp_q_head_num * layer.qk_head_dim)
                        attn_output = torch.empty(
                            (query.shape[0], layer.tp_q_head_num * layer.v_head_dim),
                            dtype=query.dtype,
                            device=query.device,
                        )
                        torch_npu._npu_flash_attention_qlens(
                            query=query,
                            key_cache=k_cache,
                            value_cache=v_cache,
                            mask=self.mask,
                            block_table=self.forward_metadata.block_tables,
                            seq_len=self.forward_metadata.extend_seq_lens_cpu_int,
                            context_lens=self.forward_metadata.seq_lens_cpu_int,
                            scale_value=layer.scaling,
                            num_heads=layer.tp_q_head_num,
                            num_kv_heads=layer.tp_k_head_num,
                            out=attn_output,
                        )
                    else:
                        attn_output = self.attn_alibi(
                            q=q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim),
                            k_cache=k_cache,
                            v_cache=v_cache,
                            block_tables=self.forward_metadata.block_tables,
                            seq_lens=self.forward_metadata.seq_lens_cpu_int,
                            query_lens=self.forward_metadata.extend_seq_lens_cpu_int,
                            scale_value=layer.scaling,
                            num_heads=layer.tp_q_head_num,
                            slopes=slopes,
                            is_extend=True,
                        )
                else:
                    if layer.qk_head_dim != layer.v_head_dim:
                        attn_output = q.new_empty(
                            (q.shape[0], layer.tp_q_head_num * layer.v_head_dim)
                        )
                    else:
                        attn_output = torch.empty_like(q)

                    use_gqa = layer.tp_q_head_num != layer.tp_k_head_num

                    q_ = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
                    o_ = attn_output.view(-1, layer.tp_q_head_num, layer.v_head_dim)

                    # add forward_batch.encoder_lens and is_cross_attention arguments for cross attention scene
                    attn_output = self.native_attn.run_sdpa_forward_extend(
                        q_,
                        o_,
                        k_cache.view(-1, layer.tp_k_head_num, layer.qk_head_dim),
                        v_cache.view(-1, layer.tp_v_head_num, layer.v_head_dim),
                        self.req_to_token_pool.req_to_token,
                        forward_batch.req_pool_indices,
                        forward_batch.seq_lens,
                        forward_batch.extend_prefix_lens,
                        forward_batch.extend_seq_lens,
                        forward_batch.encoder_lens,
                        is_cross_attention=layer.is_cross_attention,
                        scaling=layer.scaling,
                        enable_gqa=use_gqa,
                        causal=causal,
                        sliding_window_size=layer.sliding_window_size,
                        full_to_swa_mapping=(
                            self.full_to_swa_index_mapping
                            if self._is_swa_layer(layer)
                            else None
                        ),
                        logit_cap=layer.logit_cap,
                        logit_capping_method=layer.logit_capping_method,
                    )
                    attn_output = attn_output.view(
                        -1, layer.tp_q_head_num * layer.v_head_dim
                    )
        elif sum(forward_batch.extend_prefix_lens_cpu) > 0:
            # This branch adds support for prefix cache for GLM-4.7-Flash.
            # When using the MLA architecture, if qk head dim equals v head dim and the head count is not a power of 2,
            # we use the FIA kernel for computation.
            if layer.qk_head_dim == layer.v_head_dim:
                q = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)

                k_buffer = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
                v_buffer = self.token_to_kv_pool.get_value_buffer(layer.layer_id)
                kv_cached = torch.index_select(
                    k_buffer, 0, self.forward_metadata.flatten_prefix_block_tables
                )
                k_rope_cached = torch.index_select(
                    v_buffer, 0, self.forward_metadata.flatten_prefix_block_tables
                ).flatten(0, 1)

                assert layer.kv_b_proj is not None
                kv = layer.kv_b_proj(kv_cached)[0].view(
                    -1, layer.tp_k_head_num, self.qk_nope_head_dim + layer.v_head_dim
                )
                k_nope, v_pre = kv.split(
                    [self.qk_nope_head_dim, layer.v_head_dim], dim=-1
                )

                k_rope = k_rope_cached.expand(-1, layer.tp_k_head_num, -1)
                k_pre = torch.cat([k_nope, k_rope], dim=-1)

                attn_output = torch.empty(
                    (q.size(0), layer.tp_q_head_num, layer.v_head_dim),
                    device=q.device,
                    dtype=q.dtype,
                )
                q_len_offset = 0
                prefix_len_offset = 0
                for q_len, prefix_len in zip(
                    self.forward_metadata.extend_seq_lens_cpu_int,
                    self.forward_metadata.prefix_lens,
                ):
                    k_cur_slice = k[None, q_len_offset : q_len_offset + q_len]
                    v_cur_slice = v[None, q_len_offset : q_len_offset + q_len]
                    k_pre_slice = k_pre[
                        None, prefix_len_offset : prefix_len_offset + prefix_len
                    ]
                    v_pre_slice = v_pre[
                        None, prefix_len_offset : prefix_len_offset + prefix_len
                    ]

                    k_full = torch.cat([k_pre_slice, k_cur_slice], dim=1)
                    v_full = torch.cat([v_pre_slice, v_cur_slice], dim=1)

                    attn_output[q_len_offset : q_len_offset + q_len] = (
                        torch.ops.npu.npu_fused_infer_attention_score(
                            q[None, q_len_offset : q_len_offset + q_len],
                            k_full,
                            v_full,
                            num_heads=layer.tp_q_head_num,
                            num_key_value_heads=layer.tp_k_head_num,
                            input_layout="BSND",  # todo, TND not supports q_heads!=k_heads
                            atten_mask=self.fia_mask,
                            sparse_mode=3,
                            scale=layer.scaling,
                            next_tokens=0,
                        )[0]
                    )
                    q_len_offset += q_len
                    prefix_len_offset += prefix_len
                attn_output = attn_output.view(
                    -1, layer.tp_q_head_num * layer.v_head_dim
                )
            else:
                num_token_padding = q.shape[0]
                q, k, v = [
                    data[: forward_batch.num_token_non_padded_cpu] for data in [q, k, v]
                ]
                q_nope, q_rope = q.split(
                    [layer.v_head_dim, self.qk_rope_head_dim], dim=-1
                )
                k_nope, k_rope = k.split(
                    [layer.v_head_dim, self.qk_rope_head_dim], dim=-1
                )

                # 1st, compute extend tokens to get attn_output and attn_lse
                num_tokens = q_nope.size(0)
                attn_output = torch.zeros(
                    num_tokens,
                    layer.tp_q_head_num,
                    layer.v_head_dim,
                    dtype=q_nope.dtype,
                    device=q_nope.device,
                )
                attn_lse = torch.zeros(
                    layer.tp_q_head_num,
                    num_tokens,
                    dtype=torch.float32,
                    device=q_nope.device,
                )
                torch_npu.atb.npu_ring_mla(
                    q_nope=q_nope,
                    q_rope=q_rope,
                    k_nope=k_nope,
                    k_rope=k_rope,
                    value=v,
                    mask=self.ringmla_mask,
                    seqlen=self.forward_metadata.extend_seq_lens_cpu_int,
                    head_num=layer.tp_q_head_num,
                    kv_head_num=layer.tp_k_head_num,
                    pre_out=None,
                    prev_lse=None,
                    qk_scale=layer.scaling,
                    kernel_type="kernel_type_high_precision",
                    mask_type="mask_type_triu",
                    calc_type="calc_type_first_ring",
                    output=attn_output,
                    softmax_lse=attn_lse,
                )

                # 2nd, load history kvcache(kv_a and k_pe) and calculate k_nope
                k_buffer = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
                v_buffer = self.token_to_kv_pool.get_value_buffer(layer.layer_id)
                kv_cached = torch.index_select(
                    k_buffer, 0, self.forward_metadata.flatten_prefix_block_tables
                )
                k_rope_cached = torch.index_select(
                    v_buffer, 0, self.forward_metadata.flatten_prefix_block_tables
                ).flatten(0, 1)

                assert layer.kv_b_proj is not None
                kv = layer.kv_b_proj(kv_cached)[0].view(
                    -1, layer.tp_k_head_num, self.qk_nope_head_dim + layer.v_head_dim
                )
                k_nope, v = kv.split([self.qk_nope_head_dim, layer.v_head_dim], dim=-1)

                # 3rd, compute history kv to attn_out
                k_rope = k_rope_cached.expand(-1, layer.tp_k_head_num, -1)
                seq_len = torch.stack(
                    [
                        self.forward_metadata.extend_seq_lens_cpu_int,
                        self.forward_metadata.prefix_lens,
                    ]
                )
                torch_npu.atb.npu_ring_mla(
                    q_nope=q_nope,
                    q_rope=q_rope,
                    k_nope=k_nope,
                    k_rope=k_rope,
                    value=v,
                    mask=self.ringmla_mask,
                    seqlen=seq_len,
                    head_num=layer.tp_q_head_num,
                    kv_head_num=layer.tp_k_head_num,
                    pre_out=attn_output,
                    prev_lse=attn_lse,
                    qk_scale=layer.scaling,
                    kernel_type="kernel_type_high_precision",
                    mask_type="no_mask",
                    calc_type="calc_type_default",
                    output=attn_output,
                    softmax_lse=attn_lse,
                )
                attn_output = attn_output.reshape(
                    [-1, layer.tp_q_head_num, layer.v_head_dim]
                )
                if num_token_padding != forward_batch.num_token_non_padded_cpu:
                    attn_output = torch.cat(
                        [
                            attn_output,
                            attn_output.new_zeros(
                                num_token_padding - attn_output.shape[0],
                                *attn_output.shape[1:],
                            ),
                        ],
                        dim=0,
                    )
        else:
            if layer.qk_head_dim == layer.v_head_dim:
                """FIA will support multi-bs in the later version of CANN"""
                q = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)
                attn_output = torch.empty(
                    (q.size(0), layer.tp_q_head_num, layer.v_head_dim),
                    device=q.device,
                    dtype=q.dtype,
                )
                q_len_offset = 0
                for q_len in forward_batch.extend_seq_lens_cpu:
                    attn_output[q_len_offset : q_len_offset + q_len] = (
                        torch.ops.npu.npu_fused_infer_attention_score(
                            q[None, q_len_offset : q_len_offset + q_len],
                            k[None, q_len_offset : q_len_offset + q_len],
                            v[None, q_len_offset : q_len_offset + q_len],
                            num_heads=layer.tp_q_head_num,
                            num_key_value_heads=layer.tp_k_head_num,
                            input_layout="BSND",  # todo, TND not supports q_heads!=k_heads
                            atten_mask=self.fia_mask.unsqueeze(0),
                            sparse_mode=3 if q_len != 1 else 0,
                            scale=layer.scaling,
                            next_tokens=0,
                        )[0]
                    )
                    q_len_offset += q_len
                attn_output = attn_output.view(
                    -1, layer.tp_q_head_num * layer.v_head_dim
                )
            elif layer.v_head_dim in [256]:
                """Currently, in NO_QUANT situation, qk_nope_head_dim == v_head_dim, and rope exists, v_head_dim only support 512 and 128"""
                kv_lora_rank = k.shape[-1] - self.qk_rope_head_dim
                kv_c, k_rope = k.split([kv_lora_rank, self.qk_rope_head_dim], dim=-1)
                if save_kv_cache:
                    self.token_to_kv_pool.set_kv_buffer(
                        layer, forward_batch.out_cache_loc, kv_c, k_rope
                    )
                attn_output = q.new_empty(
                    (q.shape[0], layer.tp_q_head_num, kv_lora_rank)
                )
                use_gqa = layer.tp_q_head_num != layer.tp_k_head_num

                k_cache = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
                v_cache = self.token_to_kv_pool.get_value_buffer(layer.layer_id)
                kv_cache = torch.cat([k_cache, v_cache], dim=-1)
                attn_output = self.native_attn.run_sdpa_forward_extend(
                    q,
                    attn_output,
                    kv_cache.view(-1, layer.tp_k_head_num, layer.qk_head_dim),
                    k_cache.view(-1, layer.tp_v_head_num, layer.v_head_dim),
                    self.req_to_token_pool.req_to_token,
                    forward_batch.req_pool_indices,
                    forward_batch.seq_lens,
                    forward_batch.extend_prefix_lens,
                    forward_batch.extend_seq_lens,
                    scaling=layer.scaling,
                    enable_gqa=use_gqa,
                    causal=True,
                )
            else:
                num_token_padding = q.shape[0]
                q, k, v = [
                    data[: forward_batch.num_token_non_padded_cpu] for data in [q, k, v]
                ]

                q_nope, q_rope = q.split(
                    [layer.v_head_dim, self.qk_rope_head_dim], dim=-1
                )
                k_nope, k_rope = k.split(
                    [layer.v_head_dim, self.qk_rope_head_dim], dim=-1
                )

                attn_output, _ = torch.ops.npu.npu_fused_infer_attention_score(
                    q_nope,
                    k_nope,
                    v,
                    query_rope=q_rope,
                    key_rope=k_rope,
                    num_heads=layer.tp_q_head_num,
                    input_layout="TND",
                    atten_mask=self.fia_mask,
                    sparse_mode=3,
                    actual_seq_lengths=self.forward_metadata.seq_lens_list_cumsum,
                    actual_seq_lengths_kv=self.forward_metadata.seq_lens_list_cumsum,
                    scale=layer.scaling,
                    next_tokens=0,
                )

                attn_output = attn_output.reshape(
                    -1, layer.tp_q_head_num, layer.v_head_dim
                )
                if num_token_padding != forward_batch.num_token_non_padded_cpu:
                    attn_output = torch.cat(
                        [
                            attn_output,
                            attn_output.new_zeros(
                                num_token_padding - attn_output.shape[0],
                                *attn_output.shape[1:],
                            ),
                        ],
                        dim=0,
                    )

        return attn_output

    def forward_dllm(
        self,
        q,
        k,
        v,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        # For multi_head latent attention
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
        topk_indices: Optional[torch.Tensor] = None,
    ):
        if save_kv_cache:
            self.token_to_kv_pool.set_kv_buffer(
                layer,
                KVWriteLoc(
                    forward_batch.out_cache_loc,
                    self.forward_metadata.swa_out_cache_loc,
                ),
                k,
                v,
            )

        k_cache = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
        v_cache = self.token_to_kv_pool.get_value_buffer(layer.layer_id)
        query = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)

        if self.forward_metadata.seq_lens_cpu_int is None:
            # capture
            actual_seq_lengths_kv = self.forward_metadata.seq_lens_cpu_list
        else:
            # eagle
            actual_seq_lengths_kv = (
                self.forward_metadata.seq_lens_cpu_int.cpu().int().tolist()
            )

        if self.forward_metadata.extend_seq_lens_cpu_int is None:
            # capture & replay
            actual_seq_lengths = self.forward_metadata.seq_lens_list_cumsum
        else:
            actual_seq_lengths = (
                torch.cumsum(self.forward_metadata.extend_seq_lens_cpu_int, dim=0)
                .int()
                .tolist()
            )

        attn_output, _ = torch.ops.npu.npu_fused_infer_attention_score(
            query,
            k_cache.view(-1, self.page_size, layer.tp_k_head_num * layer.qk_head_dim),
            v_cache.view(-1, self.page_size, layer.tp_v_head_num * layer.v_head_dim),
            block_table=self.forward_metadata.block_tables,
            block_size=self.page_size,
            num_heads=layer.tp_q_head_num,
            num_key_value_heads=layer.tp_k_head_num,
            input_layout="TND",
            atten_mask=None,
            scale=layer.scaling,
            actual_seq_lengths=actual_seq_lengths,
            actual_seq_lengths_kv=actual_seq_lengths_kv,
        )
        attn_output = attn_output.view(-1, layer.tp_q_head_num * layer.v_head_dim)

        return attn_output

    def forward_mtp(
        self,
        q,
        k,
        v,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool,
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
        sinks: Optional[torch.Tensor] = None,
        welm_flash_executor=None,
    ):
        if save_kv_cache:
            if self.use_mla:
                k = k.view(-1, layer.tp_k_head_num, self.kv_lora_rank)
                k_rope = k_rope.view(-1, layer.tp_k_head_num, self.qk_rope_head_dim)
                self.token_to_kv_pool.set_kv_buffer(
                    layer, forward_batch.out_cache_loc, k, k_rope
                )
            else:
                self.token_to_kv_pool.set_kv_buffer(
                    layer,
                    KVWriteLoc(
                        forward_batch.out_cache_loc,
                        self.forward_metadata.swa_out_cache_loc,
                    ),
                    k,
                    v,
                    use_scatter_pa_kv_cache=True,
                )

        if not self.use_mla:
            k_cache = self.token_to_kv_pool.get_key_buffer(layer.layer_id).view(
                -1, self.page_size, layer.tp_k_head_num * layer.qk_head_dim
            )
            v_cache = self.token_to_kv_pool.get_value_buffer(layer.layer_id).view(
                -1, self.page_size, layer.tp_v_head_num * layer.v_head_dim
            )
            query = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim).contiguous()

            if self.use_welm_flash_attn:
                self._check_welm_mtp()
                return self._forward_welm_flash_attention(
                    query,
                    k_cache,
                    v_cache,
                    layer,
                    sinks,
                    welm_flash_executor=welm_flash_executor,
                )

            is_swa_layer = self._has_layerwise_sliding_window(layer)
            if is_swa_layer and self.is_hybrid_swa:
                block_table = self.forward_metadata.block_tables_swa
            else:
                block_table = self.forward_metadata.block_tables

            if self.is_welm_v4:
                # WeLM's configured sink is part of the attention definition,
                # not an optional optimization. Top-k=1 Spec V2 produces a
                # linear causal B x D window, so both Full and SWA layers reuse
                # the existing Triton prefill kernels. Never silently fall back
                # to FIA here: it would make TARGET_VERIFY/DRAFT_EXTEND differ
                # from WeLM's eager/decode Triton semantics.
                if sinks is None:
                    raise RuntimeError(
                        "WeLM MTP requires the configured per-head attention "
                        "sink on every physical target/draft layer."
                    )
                self._prepare_welm_mtp_triton_metadata(query, forward_batch)
                if is_swa_layer:
                    return self._forward_welm_swa_sink_prefill(
                        q=query,
                        k_cache=k_cache,
                        v_cache=v_cache,
                        layer=layer,
                        forward_batch=forward_batch,
                        block_tables=block_table,
                        sinks=sinks,
                    )
                return self._forward_welm_full_sink_prefill(
                    q=query,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    layer=layer,
                    forward_batch=forward_batch,
                    block_tables=block_table,
                    sinks=sinks,
                )

            if not self.graph_mode:
                num_token_padding = query.shape[0]
                query = query[: forward_batch.num_token_non_padded_cpu]

            if self.forward_metadata.seq_lens_cpu_int is None:
                actual_seq_lengths_kv = self.forward_metadata.seq_lens_cpu_list
            else:
                actual_seq_lengths_kv = (
                    self.forward_metadata.seq_lens_cpu_int.cpu().int().tolist()
                )

            if forward_batch.forward_mode.is_draft_extend_v2():
                actual_seq_lengths = (
                    np.array(forward_batch.extend_seq_lens_cpu).cumsum().tolist()
                )
            else:
                actual_seq_lengths = np.arange(
                    self.speculative_num_draft_tokens,
                    self.speculative_num_draft_tokens + query.shape[0],
                    self.speculative_num_draft_tokens,
                )

            is_swa_layer = layer.sliding_window_size != -1

            if layer.attn_type == AttentionType.ENCODER_ONLY:
                mask = None
                sparse_mode = 0
            else:
                mask = self.mtp_mask
                sparse_mode = 4 if is_swa_layer else 3

            if self.is_hybrid_swa:
                attn_output, _ = torch_npu.npu_fused_infer_attention_score_v2(
                    query,
                    k_cache,
                    v_cache,
                    block_table=block_table,
                    block_size=self.page_size,
                    num_query_heads=layer.tp_q_head_num,
                    num_key_value_heads=layer.tp_k_head_num,
                    input_layout="TND",
                    atten_mask=mask,
                    softmax_scale=layer.scaling,
                    actual_seq_qlen=actual_seq_lengths,
                    actual_seq_kvlen=actual_seq_lengths_kv,
                    sparse_mode=sparse_mode,
                    pre_tokens=(
                        layer.sliding_window_size
                        if is_swa_layer
                        else FULL_ATTENTION_WINDOW
                    ),
                    next_tokens=0 if is_swa_layer else FULL_ATTENTION_WINDOW,
                    learnable_sink=sinks,
                )
            else:
                attn_output, _ = torch.ops.npu.npu_fused_infer_attention_score(
                    query,
                    k_cache,
                    v_cache,
                    block_table=self.forward_metadata.block_tables,
                    block_size=self.page_size,
                    num_heads=layer.tp_q_head_num,
                    num_key_value_heads=layer.tp_k_head_num,
                    input_layout="TND",
                    atten_mask=mask,
                    scale=layer.scaling,
                    actual_seq_lengths=actual_seq_lengths,
                    actual_seq_lengths_kv=actual_seq_lengths_kv,
                    sparse_mode=sparse_mode,
                )
            attn_output = attn_output.view(-1, layer.tp_q_head_num * layer.v_head_dim)
            if (
                not self.graph_mode
                and forward_batch.num_token_non_padded_cpu is not None
                and forward_batch.num_token_non_padded_cpu != num_token_padding
            ):
                attn_output = torch.cat(
                    [
                        attn_output,
                        attn_output.new_zeros(
                            num_token_padding - forward_batch.num_token_non_padded_cpu,
                            *attn_output.shape[1:],
                        ),
                    ],
                    dim=0,
                )
            return attn_output
        else:
            c_kv, k_rope = self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
            if is_fia_nz():
                k_rope_cache = _reshape_kv_for_fia_nz(
                    k_rope, layer.tp_k_head_num, self.qk_rope_head_dim, self.page_size
                )
                c_kv_cache = _reshape_kv_for_fia_nz(
                    c_kv, layer.tp_v_head_num, self.kv_lora_rank, self.page_size
                )
            else:
                k_rope_cache = k_rope.view(
                    -1, layer.tp_k_head_num, self.page_size, self.qk_rope_head_dim
                )
                c_kv_cache = c_kv.view(
                    -1, layer.tp_v_head_num, self.page_size, self.kv_lora_rank
                )

            q_nope = q.view(-1, layer.tp_q_head_num, self.kv_lora_rank).contiguous()
            q_rope = q_rope.view(-1, layer.tp_q_head_num, self.qk_rope_head_dim)
            if not self.graph_mode:
                num_token_padding = q.shape[0]
                q_nope = q_nope[: forward_batch.num_token_non_padded_cpu]
                q_rope = q_rope[: forward_batch.num_token_non_padded_cpu]
            if self.forward_metadata.seq_lens_cpu_int is None:
                actual_seq_lengths_kv = self.forward_metadata.seq_lens_cpu_list
            else:
                actual_seq_lengths_kv = (
                    self.forward_metadata.seq_lens_cpu_int.cpu().int().tolist()
                )
            actual_seq_lengths = np.arange(
                self.speculative_num_draft_tokens,
                self.speculative_num_draft_tokens + q_nope.shape[0],
                self.speculative_num_draft_tokens,
            )

            # When not in graph_mode, query is sliced to num_token_non_padded
            # which may drop finished requests. The FIA TND kernel requires
            # block_table.shape[0] == len(actual_seq_lengths); slice to match.
            if not self.graph_mode:
                actual_bs = len(actual_seq_lengths)
                block_table = self.forward_metadata.block_tables[:actual_bs]
                actual_seq_lengths_kv = actual_seq_lengths_kv[:actual_bs]
            else:
                block_table = self.forward_metadata.block_tables

            if (
                self.q_head_num_padding is not None
                and self.q_head_num_padding > self.tp_q_head_num
            ):
                nope_padding = torch.empty(
                    [
                        q_nope.shape[0],
                        self.q_head_num_padding - self.tp_q_head_num,
                        self.kv_lora_rank,
                    ],
                    dtype=(
                        self.model_dtype
                        if self.model_dtype is not None
                        else torch.bfloat16
                    ),
                    device=q_nope.device,
                )
                rope_padding = torch.empty(
                    [
                        q_rope.shape[0],
                        self.q_head_num_padding - self.tp_q_head_num,
                        self.qk_rope_head_dim,
                    ],
                    dtype=(
                        self.model_dtype
                        if self.model_dtype is not None
                        else torch.bfloat16
                    ),
                    device=q_rope.device,
                )
                q_nope = torch.cat([q_nope, nope_padding], dim=1).contiguous()
                q_rope = torch.cat([q_rope, rope_padding], dim=1).contiguous()

            workspace = torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                q_nope,
                c_kv_cache,
                c_kv_cache,
                query_rope=q_rope,
                key_rope=k_rope_cache,
                num_heads=self.q_head_num_padding,
                num_key_value_heads=layer.tp_k_head_num,
                input_layout="TND",
                scale=layer.scaling,
                antiquant_mode=0,
                antiquant_scale=None,
                block_table=block_table,
                block_size=self.page_size,
                sparse_mode=3,
                atten_mask=self.mtp_mask,
                actual_seq_lengths=actual_seq_lengths,
                actual_seq_lengths_kv=actual_seq_lengths_kv,
            )
            attn_output = torch.empty_like(q_nope, dtype=q.dtype, device=q.device)
            softmax_lse = torch.empty(1, dtype=q.dtype, device=q.device)
            torch_npu.npu_fused_infer_attention_score.out(
                q_nope,
                c_kv_cache,
                c_kv_cache,
                query_rope=q_rope,
                key_rope=k_rope_cache,
                num_heads=self.q_head_num_padding,
                num_key_value_heads=layer.tp_k_head_num,
                input_layout="TND",
                scale=layer.scaling,
                antiquant_mode=0,
                antiquant_scale=None,
                block_table=block_table,
                block_size=self.page_size,
                sparse_mode=3,
                atten_mask=self.mtp_mask,
                actual_seq_lengths=actual_seq_lengths,
                actual_seq_lengths_kv=actual_seq_lengths_kv,
                workspace=workspace,
                out=[attn_output, softmax_lse],
            )
            attn_output = attn_output[:, : layer.tp_q_head_num, :]
            attn_output = attn_output.view(-1, layer.tp_q_head_num * layer.v_head_dim)
            if (
                not self.graph_mode
                and forward_batch.num_token_non_padded_cpu != num_token_padding
            ):
                attn_output = torch.cat(
                    [
                        attn_output,
                        attn_output.new_zeros(
                            num_token_padding - attn_output.shape[0],
                            *attn_output.shape[1:],
                        ),
                    ],
                    dim=0,
                )
            return attn_output

    def forward_decode_graph(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
        sinks: Optional[torch.Tensor] = None,
        welm_flash_executor=None,
    ):
        if save_kv_cache:
            if self.use_mla:
                k = k.view(-1, layer.tp_k_head_num, self.kv_lora_rank)
                k_rope = k_rope.view(-1, layer.tp_k_head_num, self.qk_rope_head_dim)
                self.token_to_kv_pool.set_kv_buffer(
                    layer, forward_batch.out_cache_loc, k, k_rope
                )
            else:
                self.token_to_kv_pool.set_kv_buffer(
                    layer,
                    KVWriteLoc(
                        forward_batch.out_cache_loc,
                        self.forward_metadata.swa_out_cache_loc,
                    ),
                    k,
                    v,
                    use_scatter_pa_kv_cache=True,
                )

        if self.use_welm_flash_attn:
            return self._forward_welm_flash_attention(
                q,
                self.token_to_kv_pool.get_key_buffer(layer.layer_id),
                self.token_to_kv_pool.get_value_buffer(layer.layer_id),
                layer,
                sinks,
                welm_flash_executor=welm_flash_executor,
            )

        if (
            self.force_fia_v2_decode_graph
            or sinks is not None
            or self.is_hybrid_swa
            or (self._has_layerwise_sliding_window(layer) and self.use_fia)
        ):
            # Use SWA block tables if hybrid SWA is enabled for this layer
            if self._is_swa_layer(layer):
                block_tables = self.forward_metadata.block_tables_swa
            else:
                block_tables = self.forward_metadata.block_tables
            if (
                self.use_fia or self.force_fia_v2_decode_graph
            ) and not self._use_welm_sink_triton(sinks):
                k_cache = (
                    self.token_to_kv_pool.get_key_buffer(layer.layer_id)
                    .view(-1, self.page_size, layer.tp_k_head_num * layer.qk_head_dim)
                    .contiguous()
                )
                v_cache = (
                    self.token_to_kv_pool.get_value_buffer(layer.layer_id)
                    .view(-1, self.page_size, layer.tp_v_head_num * layer.v_head_dim)
                    .contiguous()
                )
                query = q.reshape(
                    -1, layer.tp_q_head_num, layer.qk_head_dim
                ).contiguous()

                if self.forward_metadata.seq_lens_cpu_int is None:
                    actual_seq_lengths_kv = self.forward_metadata.seq_lens_cpu_list
                else:
                    actual_seq_lengths_kv = (
                        self.forward_metadata.seq_lens_cpu_int.cpu().int().tolist()
                    )
                seq_lens_list = (
                    self.forward_metadata.seq_lens_cpu_list
                    if self.forward_metadata.seq_lens_cpu_int is None
                    else self.forward_metadata.seq_lens_cpu_int.cpu().int().tolist()
                )
                actual_seq_lengths = (
                    torch.tensor([1] * len(seq_lens_list), dtype=torch.int32)
                    .cumsum(dim=0)
                    .tolist()
                )
                if layer.sliding_window_size != -1:
                    sparse_mode = 4
                else:
                    sparse_mode = 3

                attn_output, _ = torch_npu.npu_fused_infer_attention_score_v2(
                    query,
                    k_cache,
                    v_cache,
                    num_query_heads=layer.tp_q_head_num,
                    num_key_value_heads=layer.tp_k_head_num,
                    input_layout="TND",
                    pre_tokens=(
                        layer.sliding_window_size
                        if layer.sliding_window_size != -1
                        else FULL_ATTENTION_WINDOW
                    ),
                    next_tokens=(
                        0
                        if layer.sliding_window_size != -1
                        else FULL_ATTENTION_WINDOW
                    ),
                    atten_mask=self.fia_mask.to(torch.int8),
                    sparse_mode=sparse_mode,
                    softmax_scale=layer.scaling,
                    block_table=block_tables,
                    block_size=self.page_size,
                    actual_seq_qlen=actual_seq_lengths,
                    actual_seq_kvlen=actual_seq_lengths_kv,
                    learnable_sink=sinks,
                    return_softmax_lse=False,
                )
                attn_output = attn_output.view(
                    -1, layer.tp_q_head_num * layer.v_head_dim
                )
                return attn_output
            else:
                k_cache = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
                v_cache = self.token_to_kv_pool.get_value_buffer(layer.layer_id)
                if self._is_welm_full_sink_layer(layer, sinks):
                    return self._forward_welm_full_sink_decode(
                        q=q,
                        k_cache=k_cache,
                        v_cache=v_cache,
                        layer=layer,
                        block_tables=block_tables,
                        seq_lens=self.forward_metadata.seq_lens,
                        sinks=sinks,
                    )
                if self._is_welm_swa_sink_layer(layer, sinks):
                    return self._forward_welm_swa_sink_decode(
                        q=q,
                        k_cache=k_cache,
                        v_cache=v_cache,
                        layer=layer,
                        block_tables=block_tables,
                        seq_lens=self.forward_metadata.seq_lens,
                        sinks=sinks,
                    )
                q = q.contiguous()
                k_cache = k_cache.view(
                    -1,
                    self.page_size,
                    layer.tp_k_head_num,
                    layer.qk_head_dim,
                )
                v_cache = v_cache.view(
                    -1,
                    self.page_size,
                    layer.tp_v_head_num,
                    layer.v_head_dim,
                )
                attn_out = attention_sinks_triton(
                    q,
                    k_cache,
                    v_cache,
                    sinks,
                    block_tables,
                    self.forward_metadata.seq_lens,
                    layer.scaling,
                    self._get_sink_triton_window_size(layer),
                    layer.tp_q_head_num,
                    layer.tp_k_head_num,
                )
                return attn_out

        if not self.use_mla:
            seq_lens_cpu_int = self.forward_metadata.seq_lens_cpu_int
            seq_lens_cpu_list = self.forward_metadata.seq_lens_cpu_list
            if self._is_swa_layer(layer):
                # CUDA/NPU graph capture uses seq_len fill value 0 on Ascend.
                # Avoid dynamic window block-table construction during capture,
                # because it can create a zero-width block table and break tiling.
                block_tables = self.forward_metadata.block_tables_swa
                attn_mask = self.forward_metadata.swa_mask
            else:
                block_tables = self.forward_metadata.block_tables
                attn_mask = None
            k_cache = self.token_to_kv_pool.get_key_buffer(layer.layer_id).view(
                -1, self.page_size, layer.tp_k_head_num * layer.qk_head_dim
            )
            v_cache = self.token_to_kv_pool.get_value_buffer(layer.layer_id).view(
                -1, self.page_size, layer.tp_v_head_num * layer.v_head_dim
            )
            query = q.reshape(-1, 1, layer.tp_q_head_num * layer.qk_head_dim)
            if seq_lens_cpu_int is None:
                actual_seq_len_kv = seq_lens_cpu_list
            else:
                actual_seq_len_kv = seq_lens_cpu_int.cpu().int().tolist()

            num_tokens = query.shape[0]
            workspace = torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                query,
                k_cache,
                v_cache,
                block_table=block_tables,
                block_size=self.page_size,
                num_heads=layer.tp_q_head_num,
                num_key_value_heads=layer.tp_k_head_num,
                input_layout="BSH",
                scale=layer.scaling,
                actual_seq_lengths_kv=actual_seq_len_kv,
                atten_mask=attn_mask,
                sparse_mode=0,
            )
            output = torch.empty(
                (num_tokens, 1, layer.tp_q_head_num * layer.v_head_dim),
                dtype=q.dtype,
                device=q.device,
            )
            softmax_lse = torch.empty(1, dtype=q.dtype, device=q.device)
            torch_npu.npu_fused_infer_attention_score.out(
                query,
                k_cache,
                v_cache,
                block_table=block_tables,
                block_size=self.page_size,
                num_heads=layer.tp_q_head_num,
                num_key_value_heads=layer.tp_k_head_num,
                input_layout="BSH",
                scale=layer.scaling,
                actual_seq_lengths_kv=actual_seq_len_kv,
                atten_mask=attn_mask,
                sparse_mode=0,
                workspace=workspace,
                out=[output, softmax_lse],
            )
            return output.view(num_tokens, layer.tp_q_head_num * layer.v_head_dim)
        else:
            c_kv, k_rope = self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
            if is_fia_nz():
                k_rope_cache = _reshape_kv_for_fia_nz(
                    k_rope, layer.tp_k_head_num, self.qk_rope_head_dim, self.page_size
                )
                c_kv_cache = _reshape_kv_for_fia_nz(
                    c_kv, layer.tp_v_head_num, self.kv_lora_rank, self.page_size
                )
            else:
                k_rope_cache = k_rope.view(
                    -1, self.page_size, layer.tp_k_head_num * self.qk_rope_head_dim
                )
                c_kv_cache = c_kv.view(
                    -1, self.page_size, layer.tp_k_head_num * self.kv_lora_rank
                )

            q_nope = q.view(-1, 1, layer.tp_q_head_num, self.kv_lora_rank).contiguous()
            q_rope = q_rope.view(-1, 1, layer.tp_q_head_num, self.qk_rope_head_dim)

            assert (
                self.q_head_num_padding is None
                or self.q_head_num_padding >= layer.tp_q_head_num
            )

            if (
                self.q_head_num_padding is not None
                and self.q_head_num_padding > layer.tp_q_head_num
            ):
                # The FIA kernel only supports head counts that are powers of 2.
                # Therefore, we pad the head dimension when it is not a power of 2.
                q_nope = torch.cat(
                    [q_nope, self.forward_metadata.nope_padding], dim=2
                ).contiguous()
                q_rope = torch.cat(
                    [q_rope, self.forward_metadata.rope_padding], dim=2
                ).contiguous()

            if self.forward_metadata.seq_lens_cpu_int is None:
                actual_seq_len_kv = self.forward_metadata.seq_lens_cpu_list
            else:
                actual_seq_len_kv = (
                    self.forward_metadata.seq_lens_cpu_int.cpu().int().tolist()
                )

            workspace = torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                q_nope,
                c_kv_cache,
                c_kv_cache,
                query_rope=q_rope,
                key_rope=k_rope_cache,
                num_heads=self.q_head_num_padding,
                num_key_value_heads=layer.tp_k_head_num,
                block_table=self.forward_metadata.block_tables,
                block_size=self.page_size,
                input_layout="BSND",
                scale=layer.scaling,
                actual_seq_lengths_kv=actual_seq_len_kv,
                antiquant_mode=0,
                antiquant_scale=None,
                sparse_mode=0,
            )
            output = torch.empty_like(q_nope, dtype=q.dtype, device=q.device)
            softmax_lse = torch.empty(1, dtype=q.dtype, device=q.device)

            torch_npu.npu_fused_infer_attention_score.out(
                q_nope,
                c_kv_cache,
                c_kv_cache,
                query_rope=q_rope,
                key_rope=k_rope_cache,
                num_heads=self.q_head_num_padding,
                num_key_value_heads=layer.tp_k_head_num,
                block_table=self.forward_metadata.block_tables,
                block_size=self.page_size,
                input_layout="BSND",
                scale=layer.scaling,
                actual_seq_lengths_kv=actual_seq_len_kv,
                antiquant_mode=0,
                antiquant_scale=None,
                sparse_mode=0,
                workspace=workspace,
                out=[output, softmax_lse],
            )

            output = output[:, :, : layer.tp_q_head_num, :]
            return output.view(-1, layer.tp_q_head_num * self.kv_lora_rank)

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        # For multi-head latent attention
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
        topk_indices: Optional[torch.Tensor] = None,
        sinks: Optional[torch.Tensor] = None,
        slopes: Optional[torch.Tensor] = None,
        welm_flash_executor=None,
        **kwargs,
    ):
        if is_mla_preprocess_enabled() and self.use_mla:
            # MLAPO does saving kv_cache
            save_kv_cache = False
        if topk_indices is not None:
            return self.forward_sparse(
                q,
                k,
                v,
                layer,
                forward_batch,
                save_kv_cache,
                q_rope,
                k_rope,
                topk_indices,
            )

        if self.graph_mode and (not self.enable_torch_compile):
            return self.forward_decode_graph(
                q,
                k,
                v,
                layer,
                forward_batch,
                save_kv_cache,
                q_rope=q_rope,
                k_rope=k_rope,
                sinks=sinks,
                welm_flash_executor=welm_flash_executor,
            )

        if not self.use_mla:
            # In cross attention layer, when there is no vision input,the values of k and v is None
            if save_kv_cache and k is not None and v is not None:
                # support cross attention
                cache_loc = (
                    forward_batch.out_cache_loc
                    if not layer.is_cross_attention
                    else forward_batch.encoder_out_cache_loc
                )
                # swa_out_cache_loc is the full->SWA write target, derived from
                # out_cache_loc; it must not be applied to cross-attention writes
                # (which target encoder_out_cache_loc) and is None for non-SWA pools.
                swa_loc = (
                    self.forward_metadata.swa_out_cache_loc
                    if not layer.is_cross_attention
                    else None
                )
                self.token_to_kv_pool.set_kv_buffer(
                    layer,
                    KVWriteLoc(cache_loc, swa_loc),
                    k,
                    v,
                    use_scatter_pa_kv_cache=True,
                )
            num_tokens = q.shape[0]
            k_cache = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
            v_cache = self.token_to_kv_pool.get_value_buffer(layer.layer_id)

            if self.use_welm_flash_attn:
                # Whole-decoder compilation uses this path; the callback also
                # owns gate/OProj and must not be dropped here.
                return self._forward_welm_flash_attention(
                    q,
                    k_cache,
                    v_cache,
                    layer,
                    sinks,
                    welm_flash_executor=welm_flash_executor,
                )

            if sinks is not None or (
                self._has_layerwise_sliding_window(layer) and self.use_fia
            ):
                # Use SWA block tables if hybrid SWA is enabled for this layer
                if self._is_swa_layer(layer):
                    block_tables = self.forward_metadata.block_tables_swa
                else:
                    block_tables = self.forward_metadata.block_tables
                if self.use_fia and not self._use_welm_sink_triton(sinks):
                    if self.forward_metadata.seq_lens_cpu_int is None:
                        actual_seq_len_kv = self.forward_metadata.seq_lens_cpu_list
                    else:
                        actual_seq_len_kv = (
                            self.forward_metadata.seq_lens_cpu_int.cpu().int().tolist()
                        )
                    block_size = self.page_size

                    # FIA sparse_mode=4 expects its fixed compressed causal
                    # mask.  The runtime window comes from pre_tokens while
                    # the full block table keeps every cached page addressable.
                    # A per-request [B,1,1,S] SWA mask is not a valid mode-4
                    # mask and can produce a tiling error or wrong visibility.
                    mask = self.fia_mask

                    attn_out, _ = torch_npu.npu_fused_infer_attention_score_v2(
                        q.view(
                            forward_batch.batch_size,
                            -1,
                            layer.tp_q_head_num,
                            layer.qk_head_dim,
                        ),
                        k_cache.view(
                            -1, self.page_size, layer.tp_k_head_num * layer.qk_head_dim
                        ),
                        v_cache.view(
                            -1, self.page_size, layer.tp_v_head_num * layer.v_head_dim
                        ),
                        num_query_heads=layer.tp_q_head_num,
                        num_key_value_heads=layer.tp_k_head_num,
                        input_layout="BSND",
                        block_size=block_size,
                        atten_mask=(mask if layer.sliding_window_size != -1 else None),
                        sparse_mode=4 if layer.sliding_window_size != -1 else 0,
                        softmax_scale=layer.scaling,
                        block_table=block_tables,
                        actual_seq_qlen=[1] * len(self.forward_metadata.seq_lens),
                        actual_seq_kvlen=actual_seq_len_kv,
                        pre_tokens=self._get_fia_pre_tokens(layer),
                        next_tokens=0,
                        learnable_sink=sinks,
                        return_softmax_lse=False,
                    )
                    attn_out = attn_out.view(-1, layer.tp_q_head_num * layer.v_head_dim)
                else:
                    if self._is_welm_full_sink_layer(layer, sinks):
                        return self._forward_welm_full_sink_decode(
                            q=q,
                            k_cache=k_cache,
                            v_cache=v_cache,
                            layer=layer,
                            block_tables=block_tables,
                            seq_lens=self.forward_metadata.seq_lens,
                            sinks=sinks,
                        )
                    if self._is_welm_swa_sink_layer(layer, sinks):
                        return self._forward_welm_swa_sink_decode(
                            q=q,
                            k_cache=k_cache,
                            v_cache=v_cache,
                            layer=layer,
                            block_tables=block_tables,
                            seq_lens=self.forward_metadata.seq_lens,
                            sinks=sinks,
                        )
                    q = q.contiguous()
                    k_cache = k_cache.view(
                        -1,
                        self.page_size,
                        layer.tp_k_head_num,
                        layer.qk_head_dim,
                    )
                    v_cache = v_cache.view(
                        -1,
                        self.page_size,
                        layer.tp_v_head_num,
                        layer.v_head_dim,
                    )
                    attn_out = attention_sinks_triton(
                        q,
                        k_cache,
                        v_cache,
                        sinks,
                        block_tables,
                        self.forward_metadata.seq_lens,
                        layer.scaling,
                        self._get_sink_triton_window_size(layer),
                        layer.tp_q_head_num,
                        layer.tp_k_head_num,
                    )
                return attn_out

            if self.use_fia:
                if self.forward_metadata.seq_lens_cpu_int is None:
                    actual_seq_len_kv = self.forward_metadata.seq_lens_cpu_list
                else:
                    actual_seq_len_kv = (
                        self.forward_metadata.seq_lens_cpu_int.cpu().int().tolist()
                    )
                num_token_padding = q.shape[0]
                actual_bs = self.forward_metadata.block_tables.shape[0]
                q = q[:actual_bs]
                attn_output, _ = torch.ops.npu.npu_fused_infer_attention_score(
                    q.view(
                        -1,
                        1,
                        layer.tp_q_head_num,
                        layer.qk_head_dim,
                    ),
                    k_cache.view(
                        -1, self.page_size, layer.tp_k_head_num * layer.qk_head_dim
                    ),
                    v_cache.view(
                        -1, self.page_size, layer.tp_v_head_num * layer.v_head_dim
                    ),
                    num_heads=layer.tp_q_head_num,
                    num_key_value_heads=layer.tp_k_head_num,
                    input_layout="BSND",
                    atten_mask=None,
                    block_size=self.page_size,
                    block_table=self.forward_metadata.block_tables,
                    actual_seq_lengths_kv=actual_seq_len_kv,
                    scale=layer.scaling,
                )
                if actual_bs != num_token_padding:
                    attn_output = torch.cat(
                        [
                            attn_output,
                            attn_output.new_zeros(
                                num_token_padding - actual_bs,
                                *attn_output.shape[1:],
                            ),
                        ],
                        dim=0,
                    )
            elif self.use_fa:
                from flash_attn_npu_v3 import flash_attn_with_kvcache

                q = q.view(
                    forward_batch.batch_size, -1, layer.tp_q_head_num, layer.qk_head_dim
                )
                k = k_cache.view(
                    -1, self.page_size, layer.tp_k_head_num, layer.qk_head_dim
                )
                v = v_cache.view(
                    -1, self.page_size, layer.tp_v_head_num, layer.v_head_dim
                )
                attn_output = flash_attn_with_kvcache(
                    q,
                    k,
                    v,
                    page_table=self.forward_metadata.block_tables,
                    cache_seqlens=self.forward_metadata.seq_lens,
                    softmax_scale=layer.scaling,
                )
            # there are some accuracy issues in cross attention scene to use torch_npu._npu_flash_attention_qlens
            # forward_batch.encoder_lens is not None in cross attention scend, we add native attn to solve accuracy issues
            elif forward_batch.encoder_lens is None and layer.logit_cap == 0:
                query = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)
                num_tokens = query.shape[0]
                if not self.use_alibi:
                    attn_output = torch.empty(
                        (num_tokens, layer.tp_q_head_num, layer.v_head_dim),
                        dtype=query.dtype,
                        device=query.device,
                    )

                    torch_npu._npu_paged_attention(
                        query=query,
                        key_cache=k_cache,
                        value_cache=v_cache,
                        num_heads=layer.tp_q_head_num,
                        num_kv_heads=layer.tp_k_head_num,
                        scale_value=layer.scaling,
                        block_table=self.forward_metadata.block_tables,
                        context_lens=self.forward_metadata.seq_lens_cpu_int,
                        out=attn_output,
                    )
                else:
                    attn_output = self.attn_alibi(
                        q=query,
                        k_cache=k_cache,
                        v_cache=v_cache,
                        block_tables=self.forward_metadata.block_tables,
                        seq_lens=self.forward_metadata.seq_lens_cpu_int,
                        query_lens=torch.ones(num_tokens, dtype=torch.int32),
                        scale_value=layer.scaling,
                        num_heads=layer.tp_q_head_num,
                        slopes=slopes,
                        is_extend=False,
                    )
            else:
                if layer.qk_head_dim != layer.v_head_dim:
                    attn_output = q.new_empty(
                        (q.shape[0], layer.tp_q_head_num * layer.v_head_dim)
                    )
                else:
                    attn_output = torch.empty_like(q)

                use_gqa = layer.tp_q_head_num != layer.tp_k_head_num

                q_ = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
                o_ = attn_output.view(-1, layer.tp_q_head_num, layer.v_head_dim)

                attn_output = self.native_attn.run_sdpa_forward_decode(
                    q_,
                    o_,
                    k_cache.view(-1, layer.tp_k_head_num, layer.qk_head_dim),
                    v_cache.view(-1, layer.tp_v_head_num, layer.v_head_dim),
                    self.req_to_token_pool.req_to_token,
                    forward_batch.req_pool_indices,
                    forward_batch.seq_lens,
                    forward_batch.encoder_lens,
                    is_cross_attention=layer.is_cross_attention,
                    scaling=layer.scaling,
                    enable_gqa=use_gqa,
                    causal=False,
                    sliding_window_size=layer.sliding_window_size,
                    full_to_swa_mapping=(
                        self.full_to_swa_index_mapping
                        if self._is_swa_layer(layer)
                        else None
                    ),
                    logit_cap=layer.logit_cap,
                    logit_capping_method=layer.logit_capping_method,
                )
            return attn_output.view(num_tokens, layer.tp_q_head_num * layer.v_head_dim)
        else:
            if save_kv_cache:
                self.token_to_kv_pool.set_kv_buffer(
                    layer, forward_batch.out_cache_loc, k, k_rope
                )
            num_tokens = q.shape[0]
            kv_c = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
            k_pe = self.token_to_kv_pool.get_value_buffer(layer.layer_id)

            if self.use_fia and (layer.tp_q_head_num // layer.tp_k_head_num) >= 8:
                """layer.tp_q_head_num // layer.tp_k_head_num < 8 will support in the later version of CANN"""
                if is_fia_nz():
                    kv_c = _reshape_kv_for_fia_nz(
                        kv_c, layer.tp_k_head_num, self.kv_lora_rank, self.page_size
                    )
                    k_pe = _reshape_kv_for_fia_nz(
                        k_pe, layer.tp_k_head_num, self.qk_rope_head_dim, self.page_size
                    )
                else:
                    kv_c = kv_c.view(
                        -1, self.page_size, layer.tp_k_head_num * self.kv_lora_rank
                    )
                    k_pe = k_pe.view(
                        -1, self.page_size, layer.tp_k_head_num * self.qk_rope_head_dim
                    )
                q = q.view(
                    forward_batch.batch_size, -1, layer.tp_q_head_num, self.kv_lora_rank
                )
                q_rope = q_rope.view(
                    forward_batch.batch_size,
                    -1,
                    layer.tp_q_head_num,
                    self.qk_rope_head_dim,
                )
                attn_output, _ = torch.ops.npu.npu_fused_infer_attention_score(
                    q,
                    kv_c,
                    kv_c,
                    query_rope=q_rope,
                    key_rope=k_pe,
                    num_heads=layer.tp_q_head_num,
                    num_key_value_heads=layer.tp_k_head_num,
                    input_layout="BSND",
                    atten_mask=None,
                    sparse_mode=0,
                    scale=layer.scaling,
                    antiquant_mode=0,
                    antiquant_scale=None,
                    block_table=self.forward_metadata.block_tables,
                    block_size=self.page_size,
                    actual_seq_lengths_kv=self.forward_metadata.seq_lens_cpu_int,
                )
            else:
                assert (
                    self.graph_mode == False
                )  # _npu_paged_attention_mla not support graph mode
                if q_rope is not None:
                    q = torch.cat([q, q_rope], dim=-1)
                query = q.view(-1, layer.tp_q_head_num, layer.head_dim)
                kv_c_and_k_pe_cache = torch.cat([kv_c, k_pe], dim=-1)
                kv_c_and_k_pe_cache = kv_c_and_k_pe_cache.view(
                    -1,
                    self.page_size,
                    layer.tp_k_head_num,
                    self.kv_lora_rank + self.qk_rope_head_dim,
                )
                attn_output = torch.empty(
                    [num_tokens, layer.tp_q_head_num, self.kv_lora_rank],
                    dtype=q.dtype,
                    device=q.device,
                )
                torch_npu._npu_paged_attention_mla(
                    query=query,
                    key_cache=kv_c_and_k_pe_cache,
                    num_kv_heads=layer.tp_k_head_num,
                    num_heads=layer.tp_q_head_num,
                    scale_value=layer.scaling,
                    block_table=self.forward_metadata.block_tables,
                    context_lens=self.forward_metadata.seq_lens_cpu_int,
                    mla_vheadsize=self.kv_lora_rank,
                    out=attn_output,
                )
            return attn_output.view(num_tokens, layer.tp_q_head_num * self.kv_lora_rank)

    def forward_mixed(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
        topk_indices: Optional[torch.Tensor] = None,
        sinks: Optional[torch.Tensor] = None,
        slopes: Optional[torch.Tensor] = None,
    ):
        if self.use_welm_flash_attn:
            # One ragged native Flash call covers prefill and one-Q decode
            # requests, including mirror consumers and their Full/SWA sinks.
            # forward_extend owns KV writes; do not write twice here.
            return self.forward_extend(
                q,
                k,
                v,
                layer,
                forward_batch,
                save_kv_cache=save_kv_cache,
                q_rope=q_rope,
                k_rope=k_rope,
                topk_indices=topk_indices,
                sinks=sinks,
                slopes=slopes,
            )
        if (
            topk_indices is not None
            or self.use_mla
            or (not self.use_fia and layer.qk_head_dim > 128)
        ):
            raise NotImplementedError(
                "The 'enable-mixed-chunk' feature is currently unsupported in the following scenarios: "
                "1. When using the MLA backend on Ascend NPU devices, "
                "2. When using the deepseekv3.2 model on Ascend NPU devices, "
                "3. When the environment variable ASCEND_USE_FIA is set to 0 and qk_head_dim exceeds 128 on Ascend NPU devices."
            )
        if save_kv_cache:
            self.token_to_kv_pool.set_kv_buffer(
                layer,
                KVWriteLoc(
                    forward_batch.out_cache_loc,
                    self.forward_metadata.swa_out_cache_loc,
                ),
                k,
                v,
            )
        k_cache = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
        v_cache = self.token_to_kv_pool.get_value_buffer(layer.layer_id)
        num_block, block_size, _, _ = k_cache.shape
        key = k_cache.view(num_block, block_size, -1)
        value = v_cache.view(num_block, block_size, -1)

        query = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)

        attn_output, _ = torch.ops.npu.npu_fused_infer_attention_score(
            query,
            key,
            value,
            num_heads=layer.tp_q_head_num,
            num_key_value_heads=layer.tp_k_head_num,
            input_layout="TND",
            block_size=block_size,
            block_table=self.forward_metadata.block_tables,
            atten_mask=self.mix_mask,
            sparse_mode=3,
            actual_seq_lengths=self.forward_metadata.seq_lens_list_cumsum,
            actual_seq_lengths_kv=self.forward_metadata.seq_lens_cpu_int,
            scale=layer.scaling,
        )

        return attn_output.view(
            attn_output.shape[0], layer.tp_q_head_num * layer.v_head_dim
        )


class AscendAttnMultiStepDraftBackend:
    """
    Wrap multiple Ascend attention backends as one for multiple consecutive
    draft decoding steps
    """

    def __init__(
        self,
        model_runner: ModelRunner,
        topk: int,
        speculative_num_steps: int,
    ):
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps

        self.attn_backends = []
        for step_id in range(self.speculative_num_steps):
            self.attn_backends.append(
                AscendAttnBackend(model_runner, speculative_step_id=step_id)
            )

    def common_template(self, forward_batch: ForwardBatch, call_fn: int):
        assert forward_batch.spec_info is not None

        for i in range(self.speculative_num_steps - 1):
            call_fn(i, forward_batch)

    def _step_out_cache_loc(self, forward_batch: ForwardBatch, step_id: int):
        """Return the write locations owned by one draft-decode step.

        EAGLE stores all steps in request-major layout
        ``[batch, topk, step]``.  A single inner attention backend must only
        receive its ``[batch * topk]`` slice; passing the complete flattened
        buffer makes SWA graph metadata try to copy ``num_steps`` times more
        locations than its per-step graph buffer can hold.
        """
        out_cache_loc = forward_batch.out_cache_loc
        if out_cache_loc is None:
            return None

        single_step_width = forward_batch.batch_size * self.topk
        if out_cache_loc.numel() <= single_step_width:
            return out_cache_loc

        step_layout_width = self.topk * self.speculative_num_steps
        if step_layout_width == 0 or out_cache_loc.numel() % step_layout_width != 0:
            return out_cache_loc

        from sglang.srt.speculative.eagle_utils import per_step_draft_out_cache_loc

        batch_size = out_cache_loc.numel() // step_layout_width
        return per_step_draft_out_cache_loc(
            out_cache_loc,
            batch_size,
            self.topk,
            self.speculative_num_steps,
        )[step_id]

    def _with_step_out_cache_loc(
        self, forward_batch: ForwardBatch, step_id: int, call_fn
    ):
        original_out_cache_loc = forward_batch.out_cache_loc
        step_out_cache_loc = self._step_out_cache_loc(forward_batch, step_id)
        if step_out_cache_loc is not None:
            forward_batch.out_cache_loc = step_out_cache_loc
        try:
            return call_fn()
        finally:
            forward_batch.out_cache_loc = original_out_cache_loc

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        from sglang.srt.model_executor.forward_batch_info import build_inner_fb_view

        inner_fb = build_inner_fb_view(
            forward_batch,
            bs=forward_batch.batch_size,
            forward_mode=ForwardMode.DECODE,
        )

        def call_fn(i, _forward_batch):
            step_fb = type(inner_fb)(**vars(inner_fb))
            step_fb.out_cache_loc = self._step_out_cache_loc(forward_batch, i)
            self.attn_backends[i].init_forward_metadata_out_graph(
                step_fb, in_capture=in_capture
            )

        self.common_template(forward_batch, call_fn)

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        def call_fn(i, _forward_batch):
            self.attn_backends[i].init_forward_metadata_in_graph(forward_batch)

        self.common_template(forward_batch, call_fn)

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        def call_fn(i, forward_batch):
            assert forward_batch.spec_info is not None
            self._with_step_out_cache_loc(
                forward_batch,
                i,
                lambda: self.attn_backends[i].init_forward_metadata(forward_batch),
            )

        self.common_template(forward_batch, call_fn)

    def init_cuda_graph_state(self, max_bs, max_num_tokens):
        for i in range(self.speculative_num_steps):
            self.attn_backends[i].init_cuda_graph_state(max_bs, max_num_tokens)
