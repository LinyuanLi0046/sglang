"""Compare WeLM TP4 rank chunks with a full projection on one Arch35 NPU."""

import os

import pytest
import torch

pytest.importorskip("torch_npu")


def _projection_inputs(tensor, mx):
    if not mx:
        return (tensor,)
    quantized, scale = torch.ops.npu.npu_dynamic_mx_quant(
        tensor, dst_type=torch.float8_e4m3fn
    )
    return quantized.view(torch.int8), scale.view(torch.int8)


@pytest.mark.parametrize("mx", [False, True], ids=["bf16", "mxfp8"])
@pytest.mark.parametrize(
    "width,local_rows,contiguous", [(2048, 512, True), (2560, 529, False)]
)
def test_rank_chunk_matches_full_projection(mx, width, local_rows, contiguous):
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    device = os.environ.get("NPU_DEVICE", "npu:0")
    torch.npu.set_device(device)
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    if not is_npu_arch35():
        pytest.skip("WeLM fused QKV requires Arch35")

    from sglang.kernels.welm_kernels_npu import (
        fused_qkv_proj_norm_rope_cache as bf16_op,
        fused_qkv_proj_norm_rope_cache_mx as mx_op,
    )

    torch.manual_seed(1234)
    rows = 4 * local_rows
    slots_count = 2 * rows
    positions = torch.arange(rows) if contiguous else torch.randperm(rows)
    slots = torch.arange(rows) * 2 + 1
    slots[local_rows + 256] = -1
    angles = torch.randn(rows, 32, device=device)
    metadata = (
        torch.ones(1, 256, device=device, dtype=torch.bfloat16),
        positions.to(device),
        torch.cat((angles.cos(), angles.sin()), dim=1),
        slots.to(device),
    )
    hidden = _projection_inputs(torch.randn(rows, 2048, device=device).bfloat16(), mx)
    weight = _projection_inputs(
        (torch.randn(width, 2048, device=device) * 0.02).bfloat16(), mx
    )

    def outputs():
        # Unwritten plain-layer mirror placeholders and unused KV slots stay -7.
        mirror_rows = rows if width == 2560 else 1
        shapes = [(rows, 1536)] + [(rows, 256)] * 2 + [(mirror_rows, 256)] * 2
        shapes += [(slots_count, 256)] * 2
        return [
            torch.full(shape, -7.0, device=device, dtype=torch.bfloat16)
            for shape in shapes
        ]

    compile_full = mx_op.compile_aot_mx if mx else bf16_op.compile_aot
    compile_chunk = (
        mx_op.compile_aot_mx_rank_chunk if mx else bf16_op.compile_aot_rank_chunk
    )
    reference, actual = outputs(), outputs()
    full = compile_full(
        width, slots_count, rows, return_v=True, positions_contiguous=False
    )
    full(*hidden, *weight, *metadata, *reference, 1e-6)

    chunk = compile_chunk(
        width, slots_count, rows, return_v=True, positions_contiguous=contiguous
    )
    # Emulate the AllGather order for both activation and MX scale. The source
    # case ends with 273 rows per rank, including a partial 256-row tile.
    for start, end in ((0, 256), (256, local_rows)):
        gathered = [
            x.view(4, local_rows, *x.shape[1:])[:, start:end].contiguous().flatten(0, 1)
            for x in hidden
        ]
        chunk(
            *gathered, *weight, *metadata, *actual, 1e-6, local_rows, end - start, start
        )

    names = ("q", "k", "v", "raw_k", "raw_v", "k_cache", "v_cache")
    untouched = torch.ones(slots_count, dtype=torch.bool)
    untouched[slots[slots >= 0]] = False
    for name, result, expected in zip(names, actual, reference):
        result = result.cpu()
        torch.testing.assert_close(result, expected.cpu(), rtol=0, atol=0, msg=name)
        if name.endswith("_cache"):
            assert (result[untouched] == -7).all()
