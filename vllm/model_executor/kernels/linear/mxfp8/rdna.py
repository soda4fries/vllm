# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP8 linear for gfx1151 with BF16 activations and FP32 accumulation.

Weights stay in E4M3 with E8M0 block scales. Decode-sized inputs run a FlyDSL
GEMV that expands the weights in registers, inputs of up to 48 rows a FlyDSL
WMMA kernel that expands them in LDS. Larger inputs expand the weights to BF16
once per call and run a dense BF16 GEMM.
"""

import importlib.util

import torch

from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    MXFP8_VALUE_DTYPE,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from .emulation import EmulationMxfp8LinearKernel
from .Mxfp8LinearKernel import Mxfp8LinearLayerConfig

_EXPAND_BLOCK = 1024
_GEMV_MAX_ROWS = 16
_WMMA_MAX_ROWS = 48


@triton.jit
def _e4m3_to_float(q):
    # Align E4M3's mantissa and sign in FP16. Correcting the exponent bias
    # after widening also handles E4M3 subnormals.
    b = q.to(tl.uint16)
    bits = ((b & 127) << 7) | ((b & 128) << 8)
    f = bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * 256.0
    return tl.where((b & 127) == 127, float("nan"), f)


@triton.jit
def _expand_weights(W, S, Out, BLOCK: tl.constexpr):
    block = tl.program_id(0).to(tl.int64)
    k = block * BLOCK + tl.arange(0, BLOCK)
    s = tl.load(S + block * (BLOCK // 32) + tl.arange(0, BLOCK // 32))
    # E8M0 zero denotes 2**-127, a subnormal in FP32.
    scale = tl.where(s == 0, 0x00400000, s.to(tl.int32) << 23)
    w = tl.reshape(_e4m3_to_float(tl.load(W + k)), (BLOCK // 32, 32))
    w = w * tl.reshape(scale.to(tl.float32, bitcast=True), (BLOCK // 32, 1))
    tl.store(Out + k, tl.reshape(w, (BLOCK,)).to(tl.bfloat16))


def _expand(weight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """BF16 copy of an MXFP8 weight, equal to `dequant_mxfp8_to_bf16`."""
    out = torch.empty_like(weight, dtype=torch.bfloat16)
    _expand_weights[(weight.numel() // _EXPAND_BLOCK,)](
        weight.view(torch.uint8), scales, out, _EXPAND_BLOCK
    )
    return out


def _rdna_mxfp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    # Dispatch on the token count inside the op, since the compiled graph is
    # traced with a prefill-sized input.
    n, k = weight.shape
    m = x.numel() // k
    if m == 0:
        return x.new_empty((*x.shape[:-1], n))
    if m <= _GEMV_MAX_ROWS:
        from .rdna_flydsl import flydsl_mxfp8_gemv

        return flydsl_mxfp8_gemv(x, weight, scales, bias)
    if m <= _WMMA_MAX_ROWS and n % 16 == 0:
        from .rdna_wmma import flydsl_mxfp8_wmma

        return flydsl_mxfp8_wmma(x, weight, scales, bias)
    expanded = _expand(weight, scales)
    if bias is None:
        from .rdna_bf16_prefill import flydsl_dense_bf16_gemm

        out = flydsl_dense_bf16_gemm(x.reshape(-1, k), expanded)
        if out is not None:
            return out.view(*x.shape[:-1], n)
    return torch.nn.functional.linear(x, expanded, bias)


def _rdna_mxfp8_linear_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


direct_register_custom_op(
    op_name="rdna_mxfp8_linear",
    op_func=_rdna_mxfp8_linear,
    fake_impl=_rdna_mxfp8_linear_fake,
)


class RdnaMxfp8LinearKernel(EmulationMxfp8LinearKernel):
    """Packed MXFP8 weights with BF16 activations on gfx1151."""

    backend = "flydsl"

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "RDNA MXFP8 requires ROCm gfx1151"
        from vllm.platforms.rocm import on_gfx1151

        if not on_gfx1151():
            return False, "RDNA MXFP8 requires gfx1151"
        if importlib.util.find_spec("flydsl") is None:
            return False, "FlyDSL is not installed"
        return True, None

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return False

    @classmethod
    def can_implement(cls, c: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        n, k = c.weight_shape
        if c.bmm_batch_size is not None:
            return False, "does not support batched matmul"
        # The kernels address activations of up to 96 rows and the weight
        # with 32-bit byte offsets.
        if not n or not k or k % 1024 or max(n, 96) * k >= 2**31:
            return False, "requires K divisible by 1024 and N * K below 2**31"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        n, k = layer.weight.shape
        scales = layer.weight_scale.data[:n, : k // MXFP8_BLOCK_SIZE]
        replace_parameter(layer, "weight", layer.weight.data.contiguous())
        replace_parameter(layer, "weight_scale", scales.contiguous())

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n = layer.weight.shape[0]
        if (
            x.dtype == torch.bfloat16
            and layer.weight.dtype == MXFP8_VALUE_DTYPE
            and (
                bias is None
                or (
                    bias.dtype == torch.bfloat16
                    and bias.shape == (n,)
                    and bias.is_contiguous()
                )
            )
        ):
            return torch.ops.vllm.rdna_mxfp8_linear(
                x, layer.weight, layer.weight_scale, bias
            )
        return super().apply_weights(layer, x, bias)
