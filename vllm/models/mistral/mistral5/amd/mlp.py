# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral 5's non-gated dense and shared feed-forward layers on ROCm."""

import math

import torch
from torch import nn

from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.models.mistral.mistral5.amd.dense_prefetch_gfx950 import down_proj
from vllm.models.mistral.mistral5.amd.mxfp8_relu2_gfx950 import (
    fused_up,
    uses_aiter_mxfp8,
)


def clamped_relu2(x: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    """Apply the tanh clamp, then ReLU squared (not a hard clamp or gated op)."""
    clamped = clamp_scale * torch.tanh(x.float() / clamp_scale)
    return clamped.relu().square().to(x.dtype)


class ClampedReLU2FeedForward(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        clamp_scale: float,
        quant_config: QuantizationConfig | None,
        prefix: str,
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        if not math.isfinite(clamp_scale) or clamp_scale <= 0:
            raise ValueError("Mistral 5 requires a positive finite tanh clamp")
        self.clamp_scale = clamp_scale
        self.w1 = ColumnParallelLinear(
            hidden_size,
            intermediate_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.w1",
        )
        self.w2 = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.w2",
            reduce_results=reduce_results,
        )

    def forward(
        self, hidden_states: torch.Tensor | QuantizedActivation
    ) -> torch.Tensor:
        # MXFP8 W1 can emit the W2 input directly: ReLU2 and its quantization.
        if (fused := fused_up(self, hidden_states)) is not None:
            if (
                uses_aiter_mxfp8(self.w2)
                and (out := down_proj(self.w2, fused)) is not None
            ):
                return out
            return self.w2(fused)[0]
        x, _ = self.w1(hidden_states)
        x, _ = self.w2(clamped_relu2(x, self.clamp_scale))
        return x
