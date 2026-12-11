# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Sinkhorn normalization functions used by manifold hyper-connections."""

from typing import Any

import torch

from hyper_parallel.components.ops import sinkhorn as selected_sinkhorn


class _TorchNpuSinkhorn(torch.autograd.Function):
    """Native Ascend normalization and derivative independent of Pre collapse."""

    @staticmethod
    def forward(ctx: Any, logits: torch.Tensor, iters: int, eps: float) -> torch.Tensor:
        """Keep only the native normalization caches for backward."""
        # Torch-npu is optional outside the native NPU path.
        import torch_npu  # pylint: disable=import-outside-toplevel

        output, norms, sums = torch_npu.npu_mhc_sinkhorn(logits, out_flag=1, eps=eps, num_iters=iters)
        ctx.save_for_backward(norms, sums)
        return output

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        """Differentiate logits using the native Sinkhorn backward."""
        # Torch-npu is optional outside the native NPU path.
        import torch_npu  # pylint: disable=import-outside-toplevel

        return torch_npu.npu_mhc_sinkhorn_backward(grad.contiguous(), *ctx.saved_tensors), None, None


def sinkhorn(h_res: torch.Tensor, sinkhorn_iters: int = 20, eps: float = 1e-6,
             *, backend: str | None = None) -> torch.Tensor:
    """Normalize a square mixing matrix through the configured OpSelect backend.

    Args:
        h_res: Residual mixing matrix.
        sinkhorn_iters: Number of normalization iterations.
        eps: Numerical stability epsilon.
        backend: Optional native Ascend override; None follows OpSelect.

    Returns:
        The normalized residual mixing matrix.
    """
    if backend is None:
        return selected_sinkhorn(h_res, sinkhorn_iters, eps)
    if backend != "torch_npu":
        raise ValueError("Explicit Sinkhorn backend must be torch_npu; configure other backends through OpSelect")
    return _TorchNpuSinkhorn.apply(h_res, sinkhorn_iters, eps)


def sinkhorn_knopps(h_res: torch.Tensor, sinkhorn_iters: int = 20, eps: float = 1e-6) -> torch.Tensor:
    """Normalize a square mixing matrix with the portable PyTorch algorithm.

    Args:
        h_res: Residual mixing logits.
        sinkhorn_iters: Number of normalization iterations.
        eps: Numerical stability epsilon.

    Returns:
        The normalized residual mixing matrix.
    """
    return selected_sinkhorn(h_res, sinkhorn_iters, eps)
