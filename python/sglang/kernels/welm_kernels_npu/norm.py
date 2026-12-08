"""WeLM RMSNorm kernels. Residual updates retain FP32 at the model boundaries."""

from typing import Optional

import torch
import triton
import triton.language as tl
from torch import nn

from sglang.kernels.welm_kernels_npu.launch_utils import _get_num_sms

_WELMV4_RMS_NORM_HIDDEN_SIZE = 2048
_WELMV4_RMS_NORM_BLOCK_SIZE = 2048
_WELMV4_RMS_NORM_TWO_ROW_MIN = 40
_WELMV4_RMS_NORM_FOUR_ROW_MIN = 224
_WELMV4_RMS_NORM_TWO_ROWS = 2
_WELMV4_RMS_NORM_FOUR_ROWS = 4


@triton.jit
def _welmv4_fused_rms_norm_compute_npu(hidden, gamma, cols: int, eps: tl.constexpr):
    hidden = hidden.to(gamma.dtype).to(tl.float32)
    inv_rms = tl.math.rsqrt(tl.sum(hidden * hidden, axis=-1) / cols + eps)
    out = hidden * inv_rms
    out *= gamma
    return out


@triton.jit
def _welmv4_fused_rms_norm_compute_2d_npu(hidden, gamma, cols: int, eps: tl.constexpr):
    hidden = hidden.to(gamma.dtype).to(tl.float32)
    inv_rms = tl.math.rsqrt(tl.sum(hidden * hidden, axis=-1) / cols + eps)
    out = hidden * inv_rms[:, None]
    out *= gamma[None, :]
    return out


@triton.jit(do_not_specialize=["rows"])
def _welmv4_fused_rms_norm_clone_fp32_out_kernel_npu(
    hidden_states_ptr: tl.tensor,
    residual_ptr: tl.tensor,
    gamma_ptr: tl.tensor,
    out_ptr: tl.tensor,
    fp32_out_ptr: tl.tensor,
    rows: int,
    cols: tl.constexpr,
    eps: float,
    BLOCK_SIZE: tl.constexpr,
):
    program_id = tl.program_id(0)
    num_programs = tl.num_programs(0)
    row_begin = program_id * rows // num_programs
    row_end = (program_id + 1) * rows // num_programs
    cols_off = tl.arange(0, BLOCK_SIZE)
    gamma_shm = tl.load(gamma_ptr + cols_off)
    output_dtype = out_ptr.dtype.element_ty
    for row_id in tl.range(row_begin, row_end, num_stages=2):
        offsets = row_id * cols + cols_off
        hidden = tl.load(hidden_states_ptr + offsets).to(tl.float32)
        if residual_ptr is not None:
            residual = tl.load(residual_ptr + offsets).to(tl.float32)
            hidden = hidden + residual

        out = _welmv4_fused_rms_norm_compute_npu(hidden, gamma_shm, cols, eps)
        tl.store(fp32_out_ptr + offsets, out)
        tl.store(out_ptr + offsets, out.to(output_dtype))


@triton.jit(do_not_specialize=["rows"])
def _welmv4_fused_rms_norm_clone_fp32_out_multirow_kernel_npu(
    hidden_states_ptr: tl.tensor,
    residual_ptr: tl.tensor,
    gamma_ptr: tl.tensor,
    out_ptr: tl.tensor,
    fp32_out_ptr: tl.tensor,
    rows: int,
    cols: tl.constexpr,
    eps: float,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    program_id = tl.program_id(0)
    num_programs = tl.num_programs(0)
    num_row_blocks = tl.cdiv(rows, BLOCK_ROWS)
    block_begin = program_id * num_row_blocks // num_programs
    block_end = (program_id + 1) * num_row_blocks // num_programs
    row_lanes = tl.arange(0, BLOCK_ROWS)
    cols_off = tl.arange(0, BLOCK_SIZE)
    gamma_shm = tl.load(gamma_ptr + cols_off)
    output_dtype = out_ptr.dtype.element_ty
    for block_id in tl.range(block_begin, block_end, num_stages=2):
        row_ids = block_id * BLOCK_ROWS + row_lanes
        offsets = row_ids[:, None] * cols + cols_off[None, :]
        mask = row_ids[:, None] < rows
        hidden = tl.load(hidden_states_ptr + offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        if residual_ptr is not None:
            residual = tl.load(residual_ptr + offsets, mask=mask, other=0.0).to(
                tl.float32
            )
            hidden = hidden + residual

        out = _welmv4_fused_rms_norm_compute_2d_npu(hidden, gamma_shm, cols, eps)
        tl.store(fp32_out_ptr + offsets, out, mask=mask)
        tl.store(out_ptr + offsets, out.to(output_dtype), mask=mask)


@triton.jit(do_not_specialize=["rows"])
def _welmv4_fused_rms_norm_residual_out_kernel_npu(
    hidden_states_ptr: tl.tensor,
    residual_ptr: tl.tensor,
    gamma_ptr: tl.tensor,
    out_ptr: tl.tensor,
    out_residual_ptr: tl.tensor,
    rows: int,
    cols: tl.constexpr,
    eps: float,
    BLOCK_SIZE: tl.constexpr,
):
    program_id = tl.program_id(0)
    num_programs = tl.num_programs(0)
    row_begin = program_id * rows // num_programs
    row_end = (program_id + 1) * rows // num_programs
    cols_off = tl.arange(0, BLOCK_SIZE)
    gamma_shm = tl.load(gamma_ptr + cols_off)
    output_dtype = out_ptr.dtype.element_ty
    for row_id in tl.range(row_begin, row_end, num_stages=2):
        offsets = row_id * cols + cols_off
        hidden = tl.load(hidden_states_ptr + offsets).to(tl.float32)
        residual = tl.load(residual_ptr + offsets).to(tl.float32)
        norm_input = hidden + residual
        tl.store(out_residual_ptr + offsets, norm_input)

        out = _welmv4_fused_rms_norm_compute_npu(norm_input, gamma_shm, cols, eps)
        tl.store(out_ptr + offsets, out.to(output_dtype))


@triton.jit(do_not_specialize=["rows"])
def _welmv4_fused_rms_norm_residual_out_multirow_kernel_npu(
    hidden_states_ptr: tl.tensor,
    residual_ptr: tl.tensor,
    gamma_ptr: tl.tensor,
    out_ptr: tl.tensor,
    out_residual_ptr: tl.tensor,
    rows: int,
    cols: tl.constexpr,
    eps: float,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    program_id = tl.program_id(0)
    num_programs = tl.num_programs(0)
    num_row_blocks = tl.cdiv(rows, BLOCK_ROWS)
    block_begin = program_id * num_row_blocks // num_programs
    block_end = (program_id + 1) * num_row_blocks // num_programs
    row_lanes = tl.arange(0, BLOCK_ROWS)
    cols_off = tl.arange(0, BLOCK_SIZE)
    gamma_shm = tl.load(gamma_ptr + cols_off)
    output_dtype = out_ptr.dtype.element_ty
    for block_id in tl.range(block_begin, block_end, num_stages=2):
        row_ids = block_id * BLOCK_ROWS + row_lanes
        offsets = row_ids[:, None] * cols + cols_off[None, :]
        mask = row_ids[:, None] < rows
        hidden = tl.load(hidden_states_ptr + offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        residual = tl.load(residual_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        norm_input = hidden + residual
        tl.store(out_residual_ptr + offsets, norm_input, mask=mask)

        out = _welmv4_fused_rms_norm_compute_2d_npu(norm_input, gamma_shm, cols, eps)
        tl.store(out_ptr + offsets, out.to(output_dtype), mask=mask)


def welmv4_fused_rms_norm_clone_fp32_out_npu(
    hidden_states: torch.Tensor,
    residual: Optional[torch.Tensor],
    weight: torch.Tensor,
    eps: float,
    output_dtype: torch.dtype,
    num_vector_cores: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """NPU-only True+True path; the unused BF16 residual aliases output."""
    rows = hidden_states.shape[0]
    output = torch.empty_like(hidden_states, dtype=output_dtype)
    fp32_out = torch.empty_like(hidden_states, dtype=torch.float32)

    if rows < _WELMV4_RMS_NORM_TWO_ROW_MIN:
        num_programs = min(rows, num_vector_cores)
        _welmv4_fused_rms_norm_clone_fp32_out_kernel_npu[(num_programs,)](
            hidden_states,
            residual,
            weight,
            output,
            fp32_out,
            rows,
            _WELMV4_RMS_NORM_HIDDEN_SIZE,
            eps,
            _WELMV4_RMS_NORM_BLOCK_SIZE,
        )
    else:
        block_rows = (
            _WELMV4_RMS_NORM_TWO_ROWS
            if rows < _WELMV4_RMS_NORM_FOUR_ROW_MIN
            else _WELMV4_RMS_NORM_FOUR_ROWS
        )
        num_programs = min(triton.cdiv(rows, block_rows), num_vector_cores)
        _welmv4_fused_rms_norm_clone_fp32_out_multirow_kernel_npu[(num_programs,)](
            hidden_states,
            residual,
            weight,
            output,
            fp32_out,
            rows,
            _WELMV4_RMS_NORM_HIDDEN_SIZE,
            eps,
            _WELMV4_RMS_NORM_BLOCK_SIZE,
            block_rows,
        )

    return output, output, fp32_out


def welmv4_fused_rms_norm_residual_out_npu(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    output_dtype: torch.dtype,
    num_vector_cores: int,
    *,
    residual_output_dtype: Optional[torch.dtype] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 residual accumulation; final norm may request a BF16 pre-norm output."""
    rows = hidden_states.shape[0]
    output = torch.empty_like(hidden_states, dtype=output_dtype)
    out_residual = torch.empty_like(
        residual, dtype=residual_output_dtype or residual.dtype
    )

    if rows < _WELMV4_RMS_NORM_TWO_ROW_MIN:
        num_programs = min(rows, num_vector_cores)
        _welmv4_fused_rms_norm_residual_out_kernel_npu[(num_programs,)](
            hidden_states,
            residual,
            weight,
            output,
            out_residual,
            rows,
            _WELMV4_RMS_NORM_HIDDEN_SIZE,
            eps,
            _WELMV4_RMS_NORM_BLOCK_SIZE,
        )
    else:
        block_rows = (
            _WELMV4_RMS_NORM_TWO_ROWS
            if rows < _WELMV4_RMS_NORM_FOUR_ROW_MIN
            else _WELMV4_RMS_NORM_FOUR_ROWS
        )
        num_programs = min(triton.cdiv(rows, block_rows), num_vector_cores)
        _welmv4_fused_rms_norm_residual_out_multirow_kernel_npu[(num_programs,)](
            hidden_states,
            residual,
            weight,
            output,
            out_residual,
            rows,
            _WELMV4_RMS_NORM_HIDDEN_SIZE,
            eps,
            _WELMV4_RMS_NORM_BLOCK_SIZE,
            block_rows,
        )

    return output, out_residual


@triton.jit
def _do_rms_norm(hidden, gamma, cols: int, eps: tl.constexpr):
    hidden = hidden.to(gamma.dtype).to(tl.float32)
    inv_rms = tl.math.rsqrt(tl.sum(hidden * hidden, axis=-1) / cols + eps)
    out = hidden * inv_rms
    out *= gamma
    return out


@triton.jit
def _do_mmq_rms_norm(hidden, gamma, cols: int, eps: tl.constexpr):
    hidden = hidden.to(gamma.dtype)
    hidden = hidden.to(tl.float32)
    inv_rms = tl.math.rsqrt(tl.sum(hidden * hidden, axis=-1) / cols + eps)
    out = hidden * inv_rms
    out *= gamma
    return out, inv_rms


@triton.jit(do_not_specialize=["rows"])
def mmq_style_norm_after_attn_kernel(
    hidden_states_ptr: tl.tensor,
    residual_ptr: tl.tensor,
    onorm_gamma_ptr: tl.tensor,
    rnorm_gamma_ptr: tl.tensor,
    output_ptr: tl.tensor,
    residual_out_ptr: tl.tensor,
    fp32_out_ptr: tl.tensor,
    rows: int,
    cols: tl.constexpr,
    eps: float,
    BLOCK_SIZE: tl.constexpr,  # pylint: disable=invalid-name
    WRITE_FP32_OUT: tl.constexpr,  # pylint: disable=invalid-name
):
    cols_offsets = tl.arange(0, BLOCK_SIZE)
    mask = cols_offsets < cols
    onorm_gamma = tl.load(onorm_gamma_ptr + cols_offsets, mask=mask, other=0.0)
    rnorm_gamma = tl.load(rnorm_gamma_ptr + cols_offsets, mask=mask, other=0.0)
    output_dtype = output_ptr.dtype.element_ty

    for row_id in tl.range(tl.program_id(0), rows, tl.num_programs(0), num_stages=2):
        offsets = (row_id * cols + cols_offsets).to(tl.int64)
        hs = tl.load(hidden_states_ptr + offsets, mask=mask, other=0.0)
        # Start the independent residual read before the first RMSNorm so the
        # MTE2 pipeline can overlap it with vector work on Ascend.
        residual = tl.load(residual_ptr + offsets, mask=mask, other=0.0)
        onorm_out, _ = _do_mmq_rms_norm(hs, onorm_gamma, cols, eps)
        hs = onorm_out.to(hs.dtype)
        hs += residual
        rnorm_out, _ = _do_mmq_rms_norm(hs, rnorm_gamma, cols, eps)
        tl.store(residual_out_ptr + offsets, hs, mask=mask)
        if WRITE_FP32_OUT:
            tl.store(fp32_out_ptr + offsets, rnorm_out, mask=mask)
        tl.store(output_ptr + offsets, rnorm_out.to(output_dtype), mask=mask)


def mmq_style_norm_after_attn(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    onorm_weight: torch.Tensor,
    rnorm_weight: torch.Tensor,
    eps: float,
    *,
    return_fp32_out: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    assert hidden_states.dim() == 2
    assert residual.dim() == 2
    assert hidden_states.shape == residual.shape
    hidden_states = hidden_states.contiguous()
    residual = residual.contiguous()
    onorm_weight = onorm_weight.contiguous()
    rnorm_weight = rnorm_weight.contiguous()
    output = torch.empty_like(hidden_states)
    residual_out = torch.empty_like(hidden_states, dtype=torch.float32)
    fp32_out = (
        torch.empty_like(hidden_states, dtype=torch.float32)
        if return_fp32_out
        else None
    )
    # Triton kernels require a tensor argument even when the constexpr branch
    # removes all uses of it. Reusing residual_out avoids a needless allocation.
    fp32_out_ptr = fp32_out if fp32_out is not None else residual_out
    rows, cols = hidden_states.shape
    num_sms = min(rows, _get_num_sms(multiplier=8))
    block_size = triton.next_power_of_2(cols)
    mmq_style_norm_after_attn_kernel[(num_sms,)](
        hidden_states,
        residual,
        onorm_weight,
        rnorm_weight,
        output,
        residual_out,
        fp32_out_ptr,
        rows,
        cols,
        eps,
        block_size,
        return_fp32_out,
    )
    return output, residual_out, fp32_out


@triton.jit(
    do_not_specialize=[
        "rows",
        "hidden_states_num_kv",
        "hidden_states_kv_stride",
    ]
)
def rms_norm_kernel(  # pylint: disable=too-many-arguments,too-many-locals
    hidden_states_ptr: tl.tensor,
    reisdual_ptr: tl.tensor,
    gamma_ptr: tl.tensor,
    out_ptr: tl.tensor,
    out_residual_ptr: tl.tensor,
    out_copy_ptr: tl.tensor,
    rows: int,
    cols: tl.constexpr,
    eps: float,
    hidden_states_row_stride: int,
    hidden_states_num_kv: int,
    hidden_states_kv_stride: int,
    residual_row_stride: int,
    residual_after_layernorm: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,  # pylint: disable=invalid-name
):
    row_start = tl.program_id(0)
    cols_off = tl.arange(0, BLOCK_SIZE)
    mask = cols_off < cols
    gamma_shm = tl.load(gamma_ptr + cols_off, mask=mask, other=0.0)

    output_dtype = out_ptr.dtype.element_ty
    for row_id in tl.range(row_start, rows, tl.num_programs(0), num_stages=2):
        kv_idx = row_id // hidden_states_num_kv
        row_idx = row_id % hidden_states_num_kv
        kv_off = kv_idx * hidden_states_kv_stride
        h_offs = row_idx * hidden_states_row_stride + kv_off + cols_off
        # h_offs = (row_id * hidden_states_row_stride + cols_off).to(tl.int64)
        r_offs = (row_id * residual_row_stride + cols_off).to(tl.int64)
        h = tl.load(hidden_states_ptr + h_offs, mask=mask, other=0.0).to(tl.float32)
        if reisdual_ptr is not None:
            r = tl.load(reisdual_ptr + r_offs, mask=mask, other=0.0).to(tl.float32)
            h = h + r

        output_offs = (row_id * cols + cols_off).to(tl.int64)
        if not residual_after_layernorm and out_residual_ptr is not None:
            tl.store(
                out_residual_ptr + output_offs,
                h.to(reisdual_ptr.dtype.element_ty),
                mask=mask,
            )

        out = _do_rms_norm(h, gamma_shm, cols, eps)
        if out_copy_ptr is not None:
            tl.store(out_copy_ptr + output_offs, out, mask=mask)

        out = out.to(output_dtype)
        if residual_after_layernorm:
            tl.store(out_residual_ptr + output_offs, out, mask=mask)

        tl.store(out_ptr + output_offs, out, mask=mask)


@triton.jit(do_not_specialize=["tokens"])
def mmq_style_k_rms_norm_kernel(
    x_ptr: tl.tensor,
    gamma_ptr: tl.tensor,
    out_ptr: tl.tensor,
    tokens: int,
    kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    x_token_stride: int,
    out_token_stride: int,
    eps: float,
    KV_HEADS_BLOCK: tl.constexpr,  # pylint: disable=invalid-name
):
    head_dim_offs = tl.arange(0, head_dim)
    kv_head_offs = tl.arange(0, KV_HEADS_BLOCK)
    block_offs = kv_head_offs[:, None] * head_dim + head_dim_offs[None, :]
    gamma = tl.load(gamma_ptr + head_dim_offs)

    for token_id in tl.range(
        tl.program_id(0), tokens, tl.num_programs(0), num_stages=4
    ):
        in_offs = token_id * x_token_stride.to(tl.int64) + block_offs
        x = tl.load(
            x_ptr + in_offs, mask=kv_head_offs[:, None] < kv_heads, other=0.0
        ).to(tl.float32)
        inv_rms = tl.math.rsqrt(tl.sum(x * x, axis=-1) / head_dim + eps)
        out = x * inv_rms[:, None]
        out *= gamma[None, :]

        out_offs = token_id * out_token_stride.to(tl.int64) + block_offs
        tl.store(out_ptr + out_offs, out, mask=kv_head_offs[:, None] < kv_heads)


def mmq_style_k_rms_norm(
    x: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
):
    assert x.dim() == 3
    assert x.is_contiguous()
    output = torch.empty_like(x)
    tokens, kv_heads, head_dim = x.shape
    num_sms = min(tokens, _get_num_sms())
    mmq_style_k_rms_norm_kernel[(num_sms,)](
        x,
        gamma,
        output,
        tokens,
        kv_heads,
        head_dim,
        x.stride(0),
        output.stride(0),
        eps,
        triton.next_power_of_2(kv_heads),
    )
    return output


class WelmV4FusedRMSNorm(nn.Module):
    def __init__(
        self, hidden_size: int, eps: float = 1e-6, weight_dtype: Optional = None
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=weight_dtype))
        self.num_sms = _get_num_sms(multiplier=8)

    def _general(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        residual_after_layernorm: bool = False,
        clone_fp32_out: bool = False,
        output_dtype: Optional[torch.dtype] = None,
    ):
        assert x.dim() in [2, 3]
        output = torch.empty_like(x, dtype=output_dtype or x.dtype)
        fp32_out = None
        out_residual = None
        if residual_after_layernorm:
            out_residual = torch.empty_like(x)
        elif residual is not None:
            out_residual = torch.empty_like(residual)
        if clone_fp32_out:
            fp32_out = torch.empty_like(x, dtype=torch.float32)
        cols = x.shape[-1]
        rows = x.numel() // cols

        if residual is not None:
            assert residual.is_contiguous()
            residual_row_stride = residual.stride(0)
        else:
            residual_row_stride = 0
        x_row_stride = x.stride(-2)
        x_num_kv = x.shape[-2]
        if x.dim() == 2:
            kv_stride = x.numel()
        else:
            kv_stride = x.stride(0)

        num_sms = min(rows, self.num_sms)
        block_size = triton.next_power_of_2(cols)
        rms_norm_kernel[(num_sms,)](
            x,
            residual,
            self.weight,
            output,
            out_residual,
            fp32_out,
            rows,
            cols,
            self.eps,
            x_row_stride,
            x_num_kv,
            kv_stride,
            residual_row_stride,
            residual_after_layernorm,
            block_size,
        )
        if out_residual is None:
            out_residual = x

        if clone_fp32_out:
            return output, out_residual, fp32_out
        else:
            return output, out_residual

    def forward(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        residual_after_layernorm: bool = False,
        clone_fp32_out: bool = False,
        output_dtype: Optional[torch.dtype] = None,
    ):
        requested_output_dtype = output_dtype or x.dtype
        can_use_specialized_kernel = (
            self.hidden_size == 2048
            and x.dim() == 2
            and x.shape[-1] == 2048
            and x.shape[0] > 0
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and self.weight.dtype == torch.bfloat16
            and self.weight.is_contiguous()
            and self.weight.device == x.device
            and (
                residual is None
                or (
                    residual.shape == x.shape
                    and residual.dtype == torch.float32
                    and residual.is_contiguous()
                    and residual.device == x.device
                )
            )
            and requested_output_dtype == torch.bfloat16
        )
        if can_use_specialized_kernel:
            num_vector_cores = self.num_sms // 8
            if residual_after_layernorm and clone_fp32_out:
                return welmv4_fused_rms_norm_clone_fp32_out_npu(
                    x,
                    residual,
                    self.weight,
                    self.eps,
                    requested_output_dtype,
                    num_vector_cores,
                )
            if (
                residual is not None
                and not residual_after_layernorm
                and not clone_fp32_out
            ):
                return welmv4_fused_rms_norm_residual_out_npu(
                    x,
                    residual,
                    self.weight,
                    self.eps,
                    requested_output_dtype,
                    num_vector_cores,
                )

        return self._general(
            x,
            residual,
            residual_after_layernorm,
            clone_fp32_out,
            output_dtype,
        )
