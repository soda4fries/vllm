# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP8 up projection, clamped ReLU squared and MXFP8 quantization in one launch.

The GEMM body is AITER's batched MXFP8 kernel at one K split, so every element
accumulates K in the same order as the released projection. Only its epilogue
changes: round to BF16, apply the released activation, round to BF16 and
quantize 32-column groups. The activation repeats the instruction sequence of
the tanh that Triton links for `_relu2_mxfp8`, so no lookup table is needed.
"""

import functools

import torch

from vllm import envs
from vllm.utils.torch_utils import direct_register_custom_op

ENABLED = envs.VLLM_ROCM_ML5_W1_ACT
HIDDEN = 3072
CLAMP = 16.0
_NAME = "flydsl_bmm_mxfp8_mfma"
# Largest M of each tile. All run one K split.
_TILES = (
    (32, "_t16x32x512_w1x2_nb6_sk1_bd2_nt_xcd4"),
    (64, "_t32x32x256_w2x2_nb4_sk1_nt_xcd4"),
    (96, "_t64x32x256_w4x1_nb4_sk1_nt_xcd2"),
    (128, "_t32x64x256_w1x4_nb6_sk1_bd2_nt_xcd4"),
)


def relu2(vec):
    """max(16 tanh(x / 16), 0) ** 2 of the BF16-rounded lanes of a FP32 vector."""
    import flydsl.expr as fx
    from flydsl.expr import math as fmath
    from flydsl.expr.typing import Vector

    from .wide_residual_flydsl_gfx950 import _f32_intr, _rcp_f32

    def f32(bits):
        return fx.Int32(bits).bitcast(fx.Float32)

    def ldexp(x, exponent):
        from flydsl._mlir.dialects import llvm
        from flydsl.expr.typing import T

        args = [fx.as_ir_value(x), fx.as_ir_value(exponent)]
        return fx.Float32(
            llvm.call_intrinsic(T.f32, "llvm.ldexp.f32.i32", args, [], [])
        )

    rounded = vec.to(fx.BFloat16).to(fx.Float32)
    out = []
    for i in range(4):
        x = fx.Float32(rounded[i])
        y = x * fx.Float32(1.0 / CLAMP)
        # y >= 0.625: 1 - 2 / (exp(2y) + 1)
        t = y + y
        log2e = f32(0x3FB8AA3B)
        p = t * log2e
        n = _f32_intr("llvm.rint.f32", p)
        err = fmath.fma(t, log2e, -p)
        err = fmath.fma(t, f32(0x32A5705F), err)
        e = _f32_intr("llvm.amdgcn.exp2.f32", (p - n) + err)
        e = ldexp(e, n.to(fx.Int32))
        big = fmath.fma(
            _rcp_f32(e + fx.Float32(1.0)), fx.Float32(-2.0), fx.Float32(1.0)
        )
        big = (t > f32(0x42B17218)).select(fx.Float32(1.0), big)
        # y < 0.625: odd polynomial
        y2 = y * y
        q = fmath.fma(y2, f32(-0x444538C3), f32(0x3CA908C9))
        for coef in (-0x42A3E3B2, 0x3E088382, -0x41555567):
            q = fmath.fma(y2, q, f32(coef))
        small = fmath.fma(y2, y * q, y)
        z = (y < fx.Float32(0.625)).select(small, big) * fx.Float32(CLAMP)
        z = (x > fx.Float32(0.0)).select(z, fx.Float32(0.0))
        out.append(z * z)
    return Vector.from_elements(out, fx.Float32)


def quant_words(words):
    """Released MXFP8 codes and scale of 32 nonnegative BF16 values in 16 words."""
    import flydsl.expr as fx

    from .wide_residual_flydsl_gfx950 import _bits, _e4m3_pair, _maxnum

    vals = []
    for w in words:
        vals.append((w << fx.Int32(16)).bitcast(fx.Float32))
        vals.append((w & fx.Int32(-65536)).bitcast(fx.Float32))
    amax = vals[0]
    for v in vals[1:]:
        amax = _maxnum(amax, v)
    # ceil(log2(amax / 448)) + 127: a BF16 mantissa above 1.75 carries.
    code = (_bits(amax) + fx.Int32(0x1F0000)).shrui(fx.Int32(23)) - fx.Int32(8)
    code = (code < fx.Int32(0)).select(fx.Int32(0), code)
    code = (code > fx.Int32(254)).select(fx.Int32(254), code)
    rescale = ((fx.Int32(254) - code) << fx.Int32(23)).bitcast(fx.Float32)
    pairs = [
        _e4m3_pair(vals[i] * rescale, vals[i + 1] * rescale) for i in range(0, 32, 2)
    ]
    codes = [pairs[i] | (pairs[i + 1] << fx.Int32(16)) for i in range(0, 16, 2)]
    return codes, code


@functools.cache
def _launcher(name: str, n: int, k: int):
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.batched_gemm_a8w8_gfx950 import parse_bmm_kernel_name

    from .gfx950_mx8_act_bmm import launch_bmm_a8w8_mxscale as launch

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
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, ptr_arg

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


@functools.cache
def _report(rows: int, n: int, capturing: bool) -> None:
    from vllm.logger import init_logger

    init_logger(__name__).info("ML5 W1+act M%d N%d capture=%s", rows, n, capturing)


def _project(
    x: torch.Tensor, w: torch.Tensor, xs: torch.Tensor, ws: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if supported(x, w, xs, ws):
        _report(x.shape[0], w.shape[0], torch.cuda.is_current_stream_capturing())
        if envs.VLLM_ROCM_ML5_DENSE_PREFETCH:
            from .gfx950_dense_prefetch import try_mxfp8_relu2

            fused = try_mxfp8_relu2(x, w, xs, ws)
            if fused is not None:
                return fused
        return run(x, w, xs, ws)
    from vllm._aiter_ops import rocm_aiter_ops

    from .mlp import _quantized_relu2

    up = rocm_aiter_ops.gemm_a8w8_blockscale_bpreshuffle(
        x, w, xs.view(torch.float8_e8m0fnu), ws, torch.bfloat16
    )
    out = _quantized_relu2(up, CLAMP)
    return out.data, out.scale


def _project_fake(x, w, xs, ws):
    m, n = x.shape[0], w.shape[0]
    return x.new_empty((m, n)), x.new_empty((m, n // 32), dtype=torch.uint8)


if ENABLED:
    direct_register_custom_op(
        op_name="ml5_w1_act", op_func=_project, fake_impl=_project_fake
    )


def fused_up(mlp, x):
    """W1 and its activation as one op, or None if this layer is not eligible."""
    from vllm.model_executor.kernels.linear.mxfp8.aiter import (
        AiterFlyDSLMxfp8LinearKernel,
    )
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
        get_input_quant_key,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

    w1 = mlp.w1
    # Quark and compressed-tensors keep it on the scheme, ModelOpt on the method.
    kernels = [
        getattr(owner, name, None)
        for owner in (getattr(w1, "scheme", None), getattr(w1, "quant_method", None))
        for name in ("ocp_mx_linear", "kernel")
    ]
    eligible = (
        any(isinstance(k, AiterFlyDSLMxfp8LinearKernel) for k in kernels)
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
    q, s = torch.ops.vllm.ml5_w1_act(x.data, w1.weight, x.scale, w1.weight_scale)
    return QuantizedActivation(q, s, torch.bfloat16, q.shape, kMxfp8Dynamic)
