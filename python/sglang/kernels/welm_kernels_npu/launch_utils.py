"""Launch geometry shared by WeLM Ascend kernels."""

import torch
import triton

from sglang.srt.utils import is_npu

_WELMV4_VECTOR_CORE_CACHE: dict[tuple[str, int], int] = {}


def _welmv4_vector_core_count(device: torch.device) -> int:
    index = torch.npu.current_device() if device.index is None else int(device.index)
    key = (device.type, index)
    cached = _WELMV4_VECTOR_CORE_CACHE.get(key)
    if cached is not None:
        return cached
    properties = triton.runtime.driver.active.utils.get_device_properties(index)
    count = int(properties.get("num_vectorcore", properties.get("num_aicore", -1)))
    if count <= 0:
        raise RuntimeError("Failed to detect the Ascend Vector Core count")
    _WELMV4_VECTOR_CORE_CACHE[key] = count
    return count


def _get_num_sms(multiplier: int = 1) -> int:
    if is_npu():
        device = torch.device("npu", torch.npu.current_device())
        return _welmv4_vector_core_count(device) * multiplier

    return (
        torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
        * multiplier
    )


def _welmv4_1d_grid(num_tasks: int, device: torch.device) -> tuple[int]:
    if num_tasks <= 0:
        raise ValueError("num_tasks must be positive")
    return (min(num_tasks, _welmv4_vector_core_count(device)),)
