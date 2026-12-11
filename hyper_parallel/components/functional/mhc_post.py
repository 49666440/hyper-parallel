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
"""Manifold hyper-connection post-processing functions."""

from typing import Any

import torch

from hyper_parallel.components.ops import mhc_post as selected_mhc_post


class _TorchNpuMhcPost(torch.autograd.Function):
    """First-order bridge for the native Ascend Post and weighted reduction."""

    @staticmethod
    def forward(ctx: Any, streams: torch.Tensor, combine: torch.Tensor,
                output: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
        """Load the optional torch-npu binding only when selected."""
        # Torch-npu is optional outside the explicitly selected native NPU path.
        import torch_npu  # pylint: disable=import-outside-toplevel

        ctx.save_for_backward(streams, combine, output, post)
        return torch_npu.npu_mhc_post(streams, combine, output, post)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Propagate gradients through the original streams and coefficients."""
        # Torch-npu is an optional dependency for the explicitly selected backend.
        import torch_npu  # pylint: disable=import-outside-toplevel

        return torch_npu.npu_mhc_post_backward(grad.contiguous(), *ctx.saved_tensors)


def mhc_post(
    x: torch.Tensor,
    residual: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
    num_stream: int,
    *, backend: str | None = None,
) -> torch.Tensor:
    """Combine transformed and residual streams after an MHC-wrapped block.

    Args:
        x: Output of the wrapped block.
        residual: Flattened residual streams.
        h_post: Per-stream output mixing coefficients.
        h_res: Residual stream mixing matrix.
        num_stream: Number of residual streams.
        backend: Optional legacy native Ascend override; None follows OpSelect.

    Returns:
        Flattened mixed residual streams.

    Notes:
        Backend selection follows the process-wide ops configuration.
    """
    if backend is None:
        return selected_mhc_post(x, residual, h_post, h_res, num_stream)
    if backend != "torch_npu":
        raise ValueError("Explicit mHC backend must be torch_npu; configure other backends through OpSelect")
    streams = residual.reshape(*x.shape[:-1], num_stream, -1)
    if x.device.type == "cpu":
        output = h_post.unsqueeze(-1) * x.unsqueeze(-2)
        return (output + (h_res.unsqueeze(-1) * streams.unsqueeze(-2)).sum(dim=2)).flatten(2).to(x.dtype)
    return _TorchNpuMhcPost.apply(streams, h_res, x, h_post).flatten(2)


def weighted_stream_sum(streams: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Aggregate with arbitrary pre coefficients using native Post on NPU.

    The first destination column contains weights and all other columns are
    zero. Returning only that destination implements a weighted stream sum
    without materializing the FP32 product of streams and coefficients.

    Args:
        streams: Residual streams shaped [B,S,N,H].
        weights: FP32 pre coefficients shaped [B,S,N], possibly from an earlier boundary.

    Returns:
        Weighted sum shaped [B,S,H] in the input dtype; CPU uses Torch.
    """
    if streams.ndim != 4 or weights.shape != streams.shape[:-1] or weights.dtype != torch.float32:
        raise ValueError("Weighted stream sum requires [B,S,N,H] streams and FP32 [B,S,N] weights")
    if streams.device.type == "cpu":
        return (streams.float() * weights.unsqueeze(-1)).sum(-2).to(streams.dtype)
    if streams.device.type != "npu" or streams.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("Native weighted stream sum requires BF16/FP16 NPU streams")
    count = streams.shape[-2]
    combine = torch.nn.functional.pad(weights.unsqueeze(-1), (0, count - 1))
    zero_output = streams.new_zeros((*streams.shape[:-2], streams.shape[-1]))
    mixed = _TorchNpuMhcPost.apply(streams, combine, zero_output, torch.zeros_like(weights))
    return mixed[..., 0, :].contiguous()
