# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight-only MXFP4 linear for gfx1151 and gfx1201 (opt-in).

Runs the released RDNA MXFP8 kernel order with an exact E2M1 decode, so the
output equals the MXFP8 path on the dequantized weight. Enable with
VLLM_ROCM_RDNA_MX4_W4A16=1. See mxfp8/rdna_mx4_dense.py.
"""

import torch
import torch.nn.functional as F

import vllm.envs as envs
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import dequant_mxfp4
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp4Static,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

from .base import MxFp4LinearLayerConfig
from .emulation import EmulationMxfp4LinearKernel


def _on_rdna_target() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx1151, on_gfx1201

    return on_gfx1151() or on_gfx1201()


def _rdna_mx4_w4a16_impl(
    x: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor, relu2_clamp: float
) -> torch.Tensor:
    from vllm.model_executor.kernels.linear.mxfp8 import rdna, rdna_mx4_dense

    x2 = x.reshape(-1, x.shape[-1])
    relu2 = relu2_clamp > 0
    y = rdna_mx4_dense.rdna_mx4_dense_linear(
        x2, weight, scales, relu2=relu2, clamp=relu2_clamp if relu2 else 16.0,
        decode_graph=rdna._use_decode_wmma(x2.shape[0]),
    )  # fmt: skip
    if y is None:
        y = F.linear(x2, dequant_mxfp4(weight, scales, x.dtype))
        if relu2:
            from vllm.models.mistral.mistral_large5.amd.mlp import clamped_relu2

            y = clamped_relu2(y, relu2_clamp)
    return y.view(*x.shape[:-1], weight.shape[0])


def _rdna_mx4_w4a16_fake(
    x: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor, relu2_clamp: float
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


direct_register_custom_op(
    op_name="rdna_mx4_w4a16",
    op_func=_rdna_mx4_w4a16_impl,
    fake_impl=_rdna_mx4_w4a16_fake,
)


class RdnaW4A16MxFp4LinearKernel(EmulationMxfp4LinearKernel):
    """MXFP4 weights, BF16 activations, released RDNA MXFP8 order.

    Only layers tagged `_rdna_mx4_dense` (ML5 dense FFN W1/W2) use it; other
    MXFP4 linears keep the emulation kernel unchanged.
    """

    fuses_relu2 = True

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not envs.VLLM_ROCM_RDNA_MX4_W4A16:
            return False, "VLLM_ROCM_RDNA_MX4_W4A16 is not set"
        if envs.VLLM_BATCH_INVARIANT or not _on_rdna_target():
            return False, "requires gfx1151 or gfx1201 without batch invariance"
        return True, None

    @classmethod
    def _supports_quant_scheme(
        cls, weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        return weight_key == kMxfp4Static and activation_key is None

    @classmethod
    def can_implement(cls, config: MxFp4LinearLayerConfig) -> tuple[bool, str | None]:
        if config.activation_quant_key is not None:
            return False, "weight-only (BF16 activations)"
        return super().can_implement(config)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if not getattr(layer, "_rdna_mx4_dense", False):
            return super().process_weights_after_loading(layer)
        from vllm.model_executor.kernels.linear.mxfp8.rdna_mx4_dense import (
            scales_exact,
        )

        w, s = layer.weight.data.contiguous(), layer.weight_scale.data.contiguous()
        n, k_half = w.shape
        if (
            w.dtype != torch.uint8
            or s.shape != (n, 2 * k_half // 32)
            or n % 16
            or (2 * k_half) % 1024
            or not scales_exact(w, s)
        ):
            raise ValueError(
                f"RdnaW4A16MxFp4LinearKernel cannot run weight {tuple(w.shape)}"
            )
        layer.weight = torch.nn.Parameter(w, requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(s, requires_grad=False)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        relu2_clamp: float = 0.0,
    ) -> torch.Tensor:
        if not getattr(layer, "_rdna_mx4_dense", False):
            assert relu2_clamp == 0.0
            return super().apply_weights(layer, x, bias)
        y = torch.ops.vllm.rdna_mx4_w4a16(
            x, layer.weight, layer.weight_scale, relu2_clamp
        )
        return y if bias is None else y + bias
