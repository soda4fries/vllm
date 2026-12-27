# SPDX-License-Identifier: Apache-2.0
"""Keep shape selection inside the custom op for dynamic prefill graphs."""

import functools

import torch

from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.kernels.linear.mxfp8.aiter import AiterFlyDSLMxfp8LinearKernel
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.utils.torch_utils import direct_register_custom_op

from .gfx950_mx8_up import run, table


def _fake(x, w, xs, ws, backend):
    return x.new_empty((x.size(0), w.size(0))), xs.new_empty(
        (x.size(0), w.size(0) // 32), dtype=torch.uint8
    )


@functools.cache
def _report(backend, rows, capturing):
    from vllm.logger import init_logger

    init_logger(__name__).info("ML5 MX8 up %s M%d capture=%s", backend, rows, capturing)


def _project(
    x: torch.Tensor, w: torch.Tensor, xs: torch.Tensor, ws: torch.Tensor, backend: str
) -> tuple[torch.Tensor, torch.Tensor]:
    table(x.device)  # cache before the first decode graph, even on a prefill warmup
    if x.size(0) in (32, 64, 128) and x.is_contiguous() and xs.is_contiguous():
        _report(backend, x.size(0), torch.cuda.is_current_stream_capturing())
        return run(backend, x, w, xs, ws)
    from .mlp import _quantized_relu2

    up = rocm_aiter_ops.gemm_a8w8_blockscale_bpreshuffle(
        x, w, xs.view(torch.float8_e8m0fnu), ws, torch.bfloat16
    )
    y = _quantized_relu2(up, 16.0)
    return y.data, y.scale


direct_register_custom_op(op_name="ml5_mx8_up", op_func=_project, fake_impl=_fake)


def fused_up(mlp, x, backend):
    if (
        not isinstance(x, QuantizedActivation)
        or x.quant_key != kMxfp8Dynamic
        or x.orig_dtype != torch.bfloat16
        or x.data.ndim != 2
        or mlp.clamp_scale != 16.0
        or get_input_quant_key(mlp.w2) != kMxfp8Dynamic
    ):
        return None
    layer = mlp.w1
    kernel = getattr(getattr(layer, "scheme", None), "ocp_mx_linear", None)
    if kernel is None:
        kernel = getattr(layer.quant_method, "kernel", None)
    if (
        not isinstance(kernel, AiterFlyDSLMxfp8LinearKernel)
        or layer.weight.shape != (4096, 3072)
        or layer.bias is not None
    ):
        return None
    data, scale = torch.ops.vllm.ml5_mx8_up(
        x.data, layer.weight, x.scale, layer.weight_scale, backend
    )
    return QuantizedActivation(data, scale, torch.bfloat16, data.shape, kMxfp8Dynamic)
