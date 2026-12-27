# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP4 weights for the dense layers of the ML5 MTP draft on gfx1151 (opt-in).

`VLLM_ROCM_ML5_DRAFT_MX4=1` rounds four of the draft's MXFP8 matrices (QKV,
attention output, shared-expert W1 and W2) to MXFP4 while the model loads, with
the packer that Mixed uses for its dense FFN. No file is read or written and no
target weight changes. A draft is only a proposal, so greedy output stays what
the target alone produces.

The input projection stays MXFP8. In a replay of 340 greedy captures it lost as
many accepted tokens as its smaller read saves in time.

Both batch widths read the same values. Up to `GEMV_ROWS` rows run on the packed
4-bit copy, about half the bytes. Wider batches (draft prefill, many users) keep
the released MXFP8 kernels: E2M1 is a subset of E4M3, so the rounded values are
written back into the MXFP8 storage without loss.
"""

import torch
from torch import nn

from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.mxfp8.rdna import RdnaMxfp8LinearKernel
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    MXFP8_VALUE_DTYPE,
    dequant_mxfp8_to_bf16,
)
from vllm.model_executor.utils import replace_parameter
from vllm.models.mistral.mistral_large5.amd.mlp import clamped_relu2
from vllm.models.mistral.mistral_large5.amd.rdna_decode import GFX1151

logger = init_logger(__name__)

GEMV_ROWS = 7  # rdna_mx4_dense runs its GEMV up to here
KEEP_MXFP8 = ("eagle_linear",)
# E2M1 code -> E4M3FN byte of the same value (rdna_mx4_dense.E2M1_TO_E4M3).
_E4M3 = (0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C)


def mx4_as_mxfp8(codes: torch.Tensor) -> torch.Tensor:
    """MXFP4 bytes [N, K/2] -> E4M3FN [N, K], same values at the same scales."""
    lut = torch.tensor(
        [c | sign for sign in (0, 0x80) for c in _E4M3],
        dtype=torch.uint8,
        device=codes.device,
    )
    pairs = torch.stack((lut[(codes & 15).int()], lut[(codes >> 4).int()]), dim=-1)
    return pairs.flatten(-2).view(MXFP8_VALUE_DTYPE)


class RdnaDraftMx4Kernel(RdnaMxfp8LinearKernel):
    """The released MXFP8 kernel on MXFP4-rounded values, 4-bit at a few rows."""

    fuses_relu2 = True  # ClampedReLU2FeedForward hands over W1's activation

    @torch.no_grad()
    def process_weights_after_loading(self, layer: nn.Module) -> None:
        from vllm.models.mistral.mistral_large5.amd.dense_mixed import pack_mx4

        n, k = layer.weight.shape
        weight = layer.weight.data.contiguous()
        scale = layer.weight_scale.data[:n, : k // MXFP8_BLOCK_SIZE].contiguous()
        codes, exponents = pack_mx4(dequant_mxfp8_to_bf16(weight, scale))
        layer.register_buffer("draft_mx4_weight", codes, persistent=False)
        layer.register_buffer("draft_mx4_scale", exponents, persistent=False)
        replace_parameter(layer, "weight", mx4_as_mxfp8(codes))
        replace_parameter(layer, "weight_scale", exponents.clone())
        super().process_weights_after_loading(layer)

    def apply_weights(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        relu2_clamp: float = 0.0,
    ) -> torch.Tensor:
        k = layer.weight.shape[1]
        if (
            bias is None
            and x.dtype == torch.bfloat16
            and x.shape[-1] == k
            and 0 < x.numel() // k <= GEMV_ROWS
        ):
            # Not a custom op: the RDNA draft always runs eagerly.
            from vllm.model_executor.kernels.linear.mxfp8.rdna_mx4_dense import (
                rdna_mx4_dense_linear,
            )

            y = rdna_mx4_dense_linear(
                x,
                layer.draft_mx4_weight,
                layer.draft_mx4_scale,
                relu2=relu2_clamp > 0,
                clamp=relu2_clamp or 16.0,
                # Same arithmetic. A 4096-wide row is two short steps, so issue its
                # loads together: 6-8 us a matrix inside the draft graph.
                preload_w=k == 4096,
            )
            assert y is not None
            return y
        y = super().apply_weights(layer, x, bias)
        return clamped_relu2(y, relu2_clamp) if relu2_clamp else y


def draft_linears(model: nn.Module) -> dict[str, nn.Module]:
    """The five dense matrices of a one-layer MTP draft."""
    (index, layer), *rest = model.layers.items()
    if rest or not hasattr(layer.mlp, "shared_experts"):
        raise ValueError("VLLM_ROCM_ML5_DRAFT_MX4 requires a one-layer MoE draft.")
    shared = layer.mlp.shared_experts
    return {
        "eagle_linear": model.eagle_linear,
        f"layers.{index}.self_attn.qkv_proj": layer.self_attn.qkv_proj,
        f"layers.{index}.self_attn.o_proj": layer.self_attn.o_proj,
        f"layers.{index}.mlp.shared_experts.w1": shared.w1,
        f"layers.{index}.mlp.shared_experts.w2": shared.w2,
    }


def install(model: nn.Module, tp_size: int) -> None:
    """Swap the kernels before loading, so the rounding sees the loaded weights."""
    if not GFX1151 or tp_size != 1:
        raise ValueError("VLLM_ROCM_ML5_DRAFT_MX4 requires gfx1151 at TP1.")
    linears = {k: v for k, v in draft_linears(model).items() if k not in KEEP_MXFP8}
    for name, linear in linears.items():
        kernel = getattr(linear.quant_method, "kernel", None)
        if type(kernel) is not RdnaMxfp8LinearKernel or linear.bias is not None:
            raise ValueError(
                f"VLLM_ROCM_ML5_DRAFT_MX4 expects {name} on the released RDNA "
                f"MXFP8 kernel, got {type(kernel).__name__}."
            )
    for linear in linears.values():
        linear.quant_method.kernel = RdnaDraftMx4Kernel(
            linear.quant_method.kernel.config
        )
    logger.info(
        "MTP draft: MXFP4 copies of %d dense matrices, built at load: %s",
        len(linears),
        ", ".join(linears),
    )
