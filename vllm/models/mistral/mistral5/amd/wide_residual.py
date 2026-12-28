# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NemoChonk's wide residual stream operations on ROCm."""

import torch
from torch import nn

from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic


class WideResidualReadout(nn.Module):
    """Mix the residual streams into one model-width tensor."""

    def __init__(self, num_residuals: int) -> None:
        super().__init__()
        self.num_residuals = num_residuals
        self.read_logit = nn.Parameter(torch.empty(num_residuals, dtype=torch.float32))

    def read(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residuals = hidden_states.unflatten(-1, (self.num_residuals, -1))
        factors = torch.sigmoid(self.read_logit.float()).to(residuals.dtype)
        return torch.matmul(factors, residuals)

    def read_normed(self, hidden_states: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
        return norm(self.read(hidden_states).to(norm.weight.dtype))


class WideResidualConnection(WideResidualReadout):
    """Write a sublayer update back to the residual streams."""

    def __init__(self, num_residuals: int, max_forget: float) -> None:
        super().__init__(num_residuals)
        self.max_forget = max_forget
        self.write_logit = nn.Parameter(torch.empty(num_residuals, dtype=torch.float32))
        self.retention_logit = nn.Parameter(
            torch.empty(num_residuals, dtype=torch.float32)
        )

    def write(self, hidden_states: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        residuals = hidden_states.unflatten(-1, (self.num_residuals, -1))
        shape = (1,) * (residuals.ndim - 2) + (self.num_residuals, 1)
        write = 2 * torch.sigmoid(self.write_logit.float())
        write = write.to(residuals.dtype).view(shape)
        retention = 1 - self.max_forget * torch.sigmoid(-self.retention_logit.float())
        retention = retention.to(residuals.dtype).view(shape)
        return torch.addcmul(
            residuals * retention,
            update.to(residuals.dtype).unsqueeze(-2),
            write,
        ).flatten(-2)

    def write_read_norm(
        self,
        streams: torch.Tensor | tuple[torch.Tensor, ...],
        update: torch.Tensor,
        extra: torch.Tensor | None,
        reader: WideResidualReadout,
        norm: RMSNorm,
        *,
        shortcut: WideResidualReadout | None = None,
        shortcut_norm: RMSNorm | None = None,
        consumer: nn.Module | None = None,
        ffn: bool = False,
        final: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | QuantizedActivation,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Write `update` (+ `extra`), then read and normalize for the next sublayer.

        Runs `wide_residual_flydsl_gfx950`. Returns the new streams, the input
        of `consumer` (MXFP8-quantized when it takes that), and, with a
        `shortcut` reader, the BF16 first read and the normed shortcut read.
        """
        quant = consumer is not None and get_input_quant_key(consumer) == kMxfp8Dynamic
        args = (
            self.write_logit,
            self.retention_logit,
            reader.read_logit,
            norm.weight,
            self.max_forget,
            norm.variance_epsilon,
        )
        if ffn:
            # Leave this write to the next read, which repeats it in FP32
            # instead of storing and loading FP32 streams.
            assert isinstance(streams, torch.Tensor) and extra is None
            out = torch.ops.vllm.mistral5_wide_peek_norm(streams, update, *args, quant)
            pending = (streams, update, self.write_logit, self.retention_logit)
            if quant:
                activation = QuantizedActivation(
                    out[0], out[1], torch.bfloat16, out[0].shape, kMxfp8Dynamic
                )
                return pending, activation, None, None
            return pending, out[0], None, None
        shortcut_args = (
            None if shortcut is None else shortcut.read_logit,
            None if shortcut_norm is None else shortcut_norm.weight,
        )
        if isinstance(streams, tuple):
            outputs = torch.ops.vllm.mistral5_wide_prior_write_read_norm(
                *streams, update, extra, *args, *shortcut_args, quant, final
            )
        else:
            outputs = torch.ops.vllm.mistral5_wide_write_read_norm(
                streams, update, extra, *args, *shortcut_args, quant, False, final
            )
        activation = outputs[1]
        if quant:
            q, scale = outputs[-2:]
            activation = QuantizedActivation(
                q, scale, torch.bfloat16, q.shape, kMxfp8Dynamic
            )
        if shortcut is None:
            return outputs[0], activation, None, None
        return outputs[0], activation, outputs[1], outputs[2]
