from __future__ import annotations

import torch


def on_triton_device(tensor: torch.Tensor) -> bool:
    # is_cuda also holds for NPU tensors under torch_npu's transfer_to_npu, whose
    # triton() calls reach the sgl_kernel_npu kernels.
    return tensor.is_cuda or tensor.device.type == "xpu"


def inputs_on_cuda(*args, **kwargs) -> bool:
    """Like ``inputs_on_triton_device``, but CUDA only."""
    for value in (*args, *kwargs.values()):
        if isinstance(value, torch.Tensor):
            return value.is_cuda
    raise AssertionError("kernel dispatch requires at least one tensor argument")


def inputs_on_triton_device(*args, **kwargs) -> bool:
    """Route kernel dispatch by input placement: the first tensor argument
    decides. CUDA / NPU / XPU inputs take the fused triton kernel; CPU inputs
    take the torch reference implementation (CPU-side callers such as unit
    tests exercise the reference path)."""
    for value in (*args, *kwargs.values()):
        if isinstance(value, torch.Tensor):
            return on_triton_device(value)
    raise AssertionError("kernel dispatch requires at least one tensor argument")
