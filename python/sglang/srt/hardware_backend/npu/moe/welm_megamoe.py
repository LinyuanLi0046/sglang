"""Ascend 950 WeLM prefill with the shared-expert npu_ops_transformer ABI."""

import logging
from functools import partial

import torch
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.moe.mega_moe import (
    _arch35_expert_args,
    get_mega_moe_buffer,
)
from sglang.srt.layers.dp_attention import get_cuda_graph_max_batch_size
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_exec, get_schedule, max_prefill_buffer_tokens
from sglang.srt.utils.common import ceil_div

logger = logging.getLogger(__name__)
_MAX_TOKENS_PER_RANK = 16384
# Mixed chunks append one-token decode requests to the same prompt layout.
_PROMPT_MODES = (ForwardMode.EXTEND, ForwardMode.MIXED)


def _weight_args(mlp, mxfp8):
    # Both projections are replicated for the shared expert. Undo the GMM and
    # dense MXFP8 transpose views without copying or repacking the weights.
    experts = mlp.experts
    shared = mlp.shared_expert
    args = {}
    for name, prefix, proj in (
        ("l1", "w13", shared.gate_up_proj),
        ("l2", "w2", shared.down_proj),
    ):
        weight = proj.weight
        if mxfp8:
            routed, scales, _ = _arch35_expert_args(experts, prefix)
            args[f"{name}_weights_sf"] = scales
            weight = weight.t()
            scale = proj.weight_scale_inv.transpose(0, 1).view(torch.float8_e8m0fnu)
            args[f"{name}_weights_shared_sf"] = [scale.unsqueeze(0)]
        else:
            routed = [getattr(experts, f"{prefix}_weight")]
        args[f"{name}_weights"] = routed
        args[f"{name}_weights_shared"] = [weight.unsqueeze(0)]
    return args


def _run_megamoe(op, hidden, ids, weights):
    # Weights and the EP buffer are prebound. Capture the kernel launch
    # directly in the fixed-shape Prompt graph for this bucket.
    output, _ = op(hidden, ids, weights)
    return output


class WelmPrefillMegaMoE:
    def __init__(self, model):
        self.tp = model.parallel.attn_tp_size
        self.dp = model.parallel.attn_dp_size
        self.threshold = envs.WELM_NPU_MEGAMOE_PREFILL_TOKEN_THRESHOLD.get()
        tokens = max_prefill_buffer_tokens() or get_schedule().max_prefill_tokens
        # Explicit Prompt buckets can exceed the eager chunk size.
        prefill = get_exec().graph.cuda_graph_config.prefill
        if prefill.backend != Backend.DISABLED and prefill.bs:
            tokens = max(tokens, get_cuda_graph_max_batch_size(max(prefill.bs)))
        self.capacity = min(_MAX_TOKENS_PER_RANK, ceil_div(tokens, self.tp))
        self.mlps = []
        dispatch_dtype = None
        # Mixed DP/TP runs the last Prompt MLP with the Mirror AllReduce.
        end = model.first_mirror
        if model.dp_mirror_transition:
            end -= 1
        for layer in model.layers[:end]:
            mlp = layer.mlp
            shared = mlp.shared_expert
            experts = mlp.experts
            # The custom kernel implements plain SwiGLU and one common dtype.
            if (
                shared is None
                or mlp.shared_expert_gate is not None
                or shared.limit is not None
                or experts.moe_runner_config.gemm1_clamp_limit is not None
            ):
                continue
            # Each EP group has one window with a fixed dispatch dtype.
            dtype = experts.w13_weight.dtype
            if (
                dtype not in (torch.bfloat16, torch.float8_e4m3fn)
                or dispatch_dtype not in (None, dtype)
                or experts.w2_weight.dtype != dtype
                or shared.gate_up_proj.weight.dtype != dtype
                or shared.down_proj.weight.dtype != dtype
            ):
                continue
            # The same ND storage serves the normal decode and short-prefill GMMs.
            dispatch_dtype = dtype
            experts.npu_keep_weights_nd = True
            self.mlps.append(mlp)

    def prepare(self):
        """Bind views after ModelSlim relayout and allocate before KV sizing."""
        if not self.mlps:
            logger.warning("No WeLM prefill layers support shared-expert MegaMoE")
            return
        from npu_ops_transformer.ops.mega_moe import (
            get_symm_buffer_for_mega_moe,
            mega_moe,
        )

        experts = self.mlps[0].experts
        config = experts.moe_runner_config
        dtype = experts.w13_weight.dtype
        mxfp8 = dtype == torch.float8_e4m3fn
        # The custom wheel accepts the ACL E4M3 type code for MXFP8 dispatch.
        dispatch = (
            dict(dispatch_quant_mode=4, dispatch_quant_out_dtype=24)
            if mxfp8
            else dict(dispatch_quant_mode=0)
        )
        buffer = get_mega_moe_buffer(
            experts.dispatcher.ep_group,
            experts.w13_weight.device,
            get_symm_buffer_for_mega_moe,
            num_experts=config.num_experts,
            num_max_tokens_per_rank=self.capacity,
            num_topk=config.top_k,
            hidden=config.hidden_size,
            intermediate_hidden=0 if mxfp8 else config.intermediate_size_per_partition,
            max_recv_token_num=0,
            combine_quant_mode=0,
            comm_alg="",
            **dispatch,
        )
        for mlp in self.mlps:
            op = partial(mega_moe, sym_buffer=buffer, **_weight_args(mlp, mxfp8))
            mlp.prefill_megamoe = partial(_run_megamoe, op)
        logger.info(
            "WeLM prefill MegaMoE with shared expert: %s, threshold=%d, capacity=%d",
            dtype,
            self.threshold,
            self.capacity,
        )

    @staticmethod
    def dp_prefill_tokens(modes, tokens):
        # Decide across all active ranks before padding can relabel decode as
        # EXTEND and EP can discard the other ranks' token counts.
        for mode, count in zip(modes, tokens, strict=True):
            if count and mode not in _PROMPT_MODES:
                return 0
        return max(tokens)

    def is_prompt(self, batch):
        if self.dp > 1:
            return batch.welm_dp_prefill_tokens > 0
        return batch.logical_forward_mode in _PROMPT_MODES

    def rows_for_tokens(self, tokens):
        # The threshold counts padded OProj rows before attention TP scatter.
        rows = ceil_div(tokens, self.tp)
        if not self.mlps or rows > self.capacity or rows * self.tp < self.threshold:
            return 0
        return rows

    def prefill_rows(self, batch, prefill_graph):
        geometry = batch.welm_row_metadata.normal
        tokens = geometry.max_rows * self.tp
        if prefill_graph is None:
            if not self.is_prompt(batch):
                return 0
            if self.dp > 1:
                tokens = max(tokens, batch.welm_dp_prefill_tokens)
        return self.rows_for_tokens(tokens)
