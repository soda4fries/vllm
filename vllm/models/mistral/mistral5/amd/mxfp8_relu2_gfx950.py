# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP8 up projection, clamped ReLU squared and MXFP8 quantization in one launch.

The GEMM body is AITER's batched MXFP8 kernel at one K split, so every element
accumulates K in the same order as AITER's MXFP8 GEMM. Only its epilogue
changes: round to BF16, apply the clamped ReLU squared, round to BF16 and
quantize 32-column groups as the W2 input. The activation repeats the
instruction sequence of the tanh that Triton links, so no lookup table is
needed.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.batched_gemm_a8w8_gfx950 import parse_bmm_kernel_name
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, ptr_arg

from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.kernels.linear.mxfp8.aiter import (
    AiterFlyDSLMxfp8LinearKernel,
)
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.mistral.mistral5.amd.dense_prefetch_gfx950 import try_mxfp8_relu2
from vllm.models.mistral.mistral5.amd.mxfp8_relu2_bmm_gfx950 import (
    CLAMP,
    launch_bmm_a8w8_mxscale,
)
from vllm.utils.torch_utils import direct_register_custom_op

HIDDEN = 3072
_NAME = "flydsl_bmm_mxfp8_mfma"
# Largest M of each tile. All run one K split.
_TILES = (
    (32, "_t16x32x512_w1x2_nb6_sk1_bd2_nt_xcd4"),
    (64, "_t32x32x256_w2x2_nb4_sk1_nt_xcd4"),
    (96, "_t64x32x256_w4x1_nb4_sk1_nt_xcd2"),
    (128, "_t32x64x256_w1x4_nb6_sk1_bd2_nt_xcd4"),
)


@functools.cache
def _launcher(name: str, n: int, k: int):
    launch = launch_bmm_a8w8_mxscale
    cfg = parse_bmm_kernel_name(name)
    assert cfg is not None and cfg["splits"] == 1
    cfg.update(x_scale_k=32, w_scale_n=1, w_scale_k=32, fuse_quant_out=True)

    @flyc.jit
    def run(
        q: fx.Pointer,
        x: fx.Pointer,
        w: fx.Pointer,
        xs: fx.Pointer,
        ws: fx.Pointer,
        s: fx.Pointer,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        launch(q, x, w, xs, ws, s, s, m, stream, n, k, 1, **cfg)

    run.compile_hints.update(launch.compile_hints)
    return run


def tile_name(m: int) -> str:
    return _NAME + next(t for top, t in _TILES if m <= top)


def supported(x, w, xs, ws) -> bool:
    m, k = x.shape
    n = w.shape[0]
    return (
        0 < m <= 128
        and k == HIDDEN
        and n in (4096, 12288)
        and w.shape == (n, k)
        and xs.shape == (m, k // 32)
        and ws.shape == (n, k // 32)
        and all(t.is_contiguous() and t.element_size() == 1 for t in (x, w, xs, ws))
    )


def run(x, w, xs, ws, name: str | None = None):
    """Codes [M, N] and row-major E8M0 scales [M, N / 32] of ReLU2(x @ w.T)."""
    m, k = x.shape
    n = w.shape[0]
    q = x.new_empty((m, n), dtype=torch.float8_e4m3fn)
    s = x.new_empty((m, n // 32), dtype=torch.uint8)
    _run_compiled(
        _launcher(name or tile_name(m), n, k),
        *map(ptr_arg, (q, x, w, xs, ws, s)),
        m,
        fx.Stream(torch.cuda.current_stream(x.device).cuda_stream),
        specialization_key=x.device,
    )
    return q, s


def _project(
    x: torch.Tensor, w: torch.Tensor, xs: torch.Tensor, ws: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if supported(x, w, xs, ws):
        if (fused := try_mxfp8_relu2(x, w, xs, ws)) is not None:
            return fused
        return run(x, w, xs, ws)
    up = rocm_aiter_ops.gemm_a8w8_blockscale_bpreshuffle(
        x, w, xs.view(torch.float8_e8m0fnu), ws, torch.bfloat16
    )
    # mlp.clamped_relu2, then the quantization the W2 kernel would apply.
    act = (CLAMP * torch.tanh(up.float() / CLAMP)).relu().square().to(up.dtype)
    q, s = mxfp8_e4m3_quantize(act)
    return q, s.view(torch.uint8)


def _project_fake(x, w, xs, ws):
    m, n = x.shape[0], w.shape[0]
    return x.new_empty((m, n)), x.new_empty((m, n // 32), dtype=torch.uint8)


direct_register_custom_op(
    op_name="mistral5_w1_relu2_mxfp8", op_func=_project, fake_impl=_project_fake
)


def uses_aiter_mxfp8(layer: torch.nn.Module) -> bool:
    """Whether `layer` runs on AiterFlyDSLMxfp8LinearKernel."""
    # Quark and compressed-tensors keep it on the scheme, ModelOpt on the method.
    kernels = [
        getattr(owner, name, None)
        for owner in (
            getattr(layer, "scheme", None),
            getattr(layer, "quant_method", None),
        )
        for name in ("ocp_mx_linear", "kernel")
    ]
    return any(isinstance(k, AiterFlyDSLMxfp8LinearKernel) for k in kernels)


def fused_up(mlp, x) -> QuantizedActivation | None:
    """W1 and its activation as one op, or None if this layer is not eligible."""
    w1 = mlp.w1
    eligible = (
        uses_aiter_mxfp8(w1)
        and isinstance(x, QuantizedActivation)
        and x.quant_key == kMxfp8Dynamic
        and x.orig_dtype == torch.bfloat16
        and x.data.ndim == 2
        and w1.bias is None
        and w1.weight.shape[1] == HIDDEN
        and mlp.clamp_scale == CLAMP
        and get_input_quant_key(mlp.w2) == kMxfp8Dynamic
    )
    if not eligible:
        return None
    q, s = torch.ops.vllm.mistral5_w1_relu2_mxfp8(
        x.data, w1.weight, x.scale, w1.weight_scale
    )
    return QuantizedActivation(q, s, torch.bfloat16, q.shape, kMxfp8Dynamic)
