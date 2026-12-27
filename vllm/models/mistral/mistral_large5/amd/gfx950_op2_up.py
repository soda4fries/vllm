# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx950 TP1 shared expert W1 + clamp-16 ReLU^2 + MXFP8 requant in one launch.

Opt-in with NC48_OP2_MX8_UP=flydsl|triton (default off). Replaces the released
pair AITER gemm_a8w8_blockscale_bpreshuffle (bf16 out) -> _relu2_mxfp8 with one
kernel whose e4m3 codes and E8M0 scales are byte-identical to that pair:

* GEMM: every released AITER row for [4096, 3072] up to M=256 is split-K 1, a
  chain of scaled 16x16x128 MFMAs in K order from zero, rounded once to BF16.
  The FlyDSL path is AITER's own gfx950 bmm kernel (gfx950_op2_up_fly.py) on
  the same tile configs; the Triton twin uses the same MFMA chain.
* ReLU^2: a table over all 65536 BF16 inputs built by the deployed Triton
  expression, so tanh and both BF16 roundings are the released ones.
* Quant: vLLM's _quant_mxfp8_tile. FlyDSL computes its scale exactly from the
  BF16 amax bits (ceil(log2(amax / 448)) + 127, clamped to [0, 254]).

Other M, BF16 inputs and other shapes keep the released path.
"""

import functools
import inspect

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.triton_utils import tldevice as libdevice
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

N_UP, K_UP = 4096, 3072
MAX_M = 256
# M bucket -> AITER bmm config (split-K 1, tile_n % 32 == 0).
_FLY_CFG = (
    (32, "flydsl_bmm_mxfp8_mfma_t16x32x512_w1x2_nb6_sk1_bd2_nt_xcd4"),
    (64, "flydsl_bmm_mxfp8_mfma_t32x32x512_w2x2_nb3_sk1_nt_xcd4"),
    (128, "flydsl_bmm_mxfp8_mfma_t64x32x256_w4x1_nb4_sk1_nt_xcd2"),
    (256, "flydsl_bmm_mxfp8_mfma_t64x64x128_w1x4_nb6_sk1_bd2_xcd2"),
)
# M bucket -> (rows per program, K tile, warps) for the Triton twin.
_TRI_CFG = ((32, (16, 256, 2)), (128, (32, 256, 4)), (256, (64, 256, 4)))


def _pick(table, m):
    return next(cfg for top, cfg in table if m <= top)


@triton.jit
def _relu2_table_kernel(L, clamp: tl.constexpr):
    bits = tl.program_id(0) * 256 + tl.arange(0, 256)
    x = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    # The expression of mlp._relu2_mxfp8, both BF16 rounding points included.
    y = tl.maximum(clamp * libdevice.tanh(x / clamp), 0.0)
    tl.store(L + bits, (y * y).to(tl.bfloat16).to(tl.float32))


@functools.cache
def relu2_table(device: torch.device, clamp: float = 16.0) -> torch.Tensor:
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Build the OP2 ReLU^2 table before graph capture")
    lut = torch.empty(65536, device=device, dtype=torch.float32)
    _relu2_table_kernel[(256,)](lut, clamp, num_warps=1)
    return lut


@functools.cache
def _fly_launcher(name: str, n: int, k: int):
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.batched_gemm_a8w8_gfx950 import parse_bmm_kernel_name

    from .gfx950_op2_up_fly import launch_bmm_a8w8_mxscale

    cfg = parse_bmm_kernel_name(name)
    assert cfg is not None and cfg["splits"] == 1 and cfg["tile_n"] % 32 == 0
    bound = inspect.signature(launch_bmm_a8w8_mxscale.func).bind(
        *(None,) * 9,
        n,
        k,
        1,
        **cfg,
        x_scale_k=32,
        w_scale_n=1,
        w_scale_k=32,
        x_scale_transposed=False,
        fuse_quant_out=True,
        relu2_lut=True,
    )
    bound.apply_defaults()
    constexprs = bound.args[9:]

    @flyc.jit
    def launch(
        arg_c: fx.Pointer,
        arg_a: fx.Pointer,
        arg_b: fx.Pointer,
        arg_scale_a: fx.Pointer,
        arg_scale_b: fx.Pointer,
        arg_partials: fx.Pointer,
        arg_counters: fx.Pointer,
        i32_m: fx.Int32,
        stream: fx.Stream,
    ):
        launch_bmm_a8w8_mxscale(
            arg_c,
            arg_a,
            arg_b,
            arg_scale_a,
            arg_scale_b,
            arg_partials,
            arg_counters,
            i32_m,
            stream,
            *constexprs,
        )

    launch.compile_hints.update(launch_bmm_a8w8_mxscale.compile_hints)
    return launch


def _run_flydsl(x, xs, w, ws, lut, q, s):
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, ptr_arg

    m, k = x.shape
    exe = _fly_launcher(_pick(_FLY_CFG, m), w.shape[0], k)
    _run_compiled(
        exe,
        ptr_arg(q),
        ptr_arg(x),
        ptr_arg(w),
        ptr_arg(xs),
        ptr_arg(ws),
        ptr_arg(s),  # e8m0 scales out (the kernel's split-K partials slot)
        ptr_arg(lut),  # table (the kernel's split-K counters slot)
        m,
        fx.Stream(torch.cuda.current_stream(x.device).cuda_stream),
        specialization_key=x.device,
    )


@triton.jit
def _op2_up_triton(
    x_ptr,
    xs_ptr,
    w_ptr,
    ws_ptr,
    L,
    q_ptr,
    s_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    # BM rows x one 32-column quant group per program.
    pid = tl.program_id(0)
    m_tiles = tl.cdiv(M, BM)
    rows = (pid % m_tiles) * BM + tl.arange(0, BM)
    group = pid // m_tiles
    live = rows < M
    col = group * 32 + tl.arange(0, 32)
    offs_k = tl.arange(0, BK)
    offs_sk = tl.arange(0, BK // 32)
    # (16, 16)-preshuffled W: two contiguous 16-row panels, 16x16 blocks
    # transposed in registers.
    wp = (group * 2 + tl.arange(0, 2)) * (K * 16)
    acc = tl.zeros((BM, 32), dtype=tl.float32)
    for z in range(0, K // BK):
        x = tl.load(
            x_ptr + rows[:, None] * K + z * BK + offs_k[None, :],
            mask=live[:, None],
            other=0.0,
        )
        raw = tl.load(
            w_ptr + wp[:, None] + z * (BK * 16) + tl.arange(0, BK * 16)[None, :]
        )
        w = tl.reshape(
            tl.permute(tl.reshape(raw, (2, BK // 16, 16, 16)), (0, 2, 1, 3)), (32, BK)
        )
        ks = z * (BK // 32) + offs_sk
        a = tl.load(
            xs_ptr + rows[:, None] * (K // 32) + ks[None, :],
            mask=live[:, None],
            other=0,
        )
        b = tl.load(ws_ptr + col[:, None] * (K // 32) + ks[None, :])
        acc = tl.dot_scaled(x, a, "e4m3", w.T, b, "e4m3", acc=acc)
    bits = acc.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
    y = tl.load(L + bits)
    # rocm_native._quant_mxfp8_tile on one group per row.
    amax = tl.maximum(tl.max(tl.abs(y), axis=1), 1.1754943508222875e-38)
    sb = tl.ceil(tl.log2(amax / 448.0)) + 127.0
    sb = tl.minimum(tl.maximum(sb, 0.0), 254.0)
    qv = (y * tl.exp2(127.0 - sb)[:, None]).to(tl.float8e4nv)
    tl.store(q_ptr + rows[:, None] * N + col[None, :], qv, mask=live[:, None])
    tl.store(s_ptr + rows * (N // 32) + group, sb.to(tl.uint8), mask=live)


def _run_triton(x, xs, w, ws, lut, q, s):
    m, k = x.shape
    n = w.shape[0]
    bm, bk, warps = _pick(_TRI_CFG, m)
    _op2_up_triton[(triton.cdiv(m, bm) * (n // 32),)](
        x,
        xs.view(torch.uint8),
        w,
        ws.view(torch.uint8),
        lut,
        q,
        s,
        m,
        n,
        k,
        bm,
        bk,
        num_warps=warps,
        num_stages=2,
        matrix_instr_nonkdim=16,
    )


@functools.cache
def _report(backend, rows, capturing):
    logger.info("ML5 OP2 MX8 up %s M%d capture=%s", backend, rows, capturing)


def _op2_up(
    x: torch.Tensor, w: torch.Tensor, xs: torch.Tensor, ws: torch.Tensor, backend: str
) -> tuple[torch.Tensor, torch.Tensor]:
    m = x.size(0)
    lut = relu2_table(x.device)  # built on the first (warm-up) call
    if 0 < m <= MAX_M and x.is_contiguous() and xs.is_contiguous():
        q = torch.empty((m, w.size(0)), dtype=torch.float8_e4m3fn, device=x.device)
        s = torch.empty((m, w.size(0) // 32), dtype=torch.uint8, device=x.device)
        _report(backend, m, torch.cuda.is_current_stream_capturing())
        run = _run_flydsl if backend == "flydsl" else _run_triton
        run(x, xs, w, ws, lut, q, s)
        return q, s
    from vllm._aiter_ops import rocm_aiter_ops

    from .mlp import _quantized_relu2

    up = rocm_aiter_ops.gemm_a8w8_blockscale_bpreshuffle(
        x, w, xs.view(torch.float8_e8m0fnu), ws, torch.bfloat16
    )
    y = _quantized_relu2(up, 16.0)
    return y.data, y.scale


def _op2_up_fake(x, w, xs, ws, backend):
    return x.new_empty((x.size(0), w.size(0))), xs.new_empty(
        (x.size(0), w.size(0) // 32), dtype=torch.uint8
    )


direct_register_custom_op(
    op_name="ml5_op2_mx8_up", op_func=_op2_up, fake_impl=_op2_up_fake
)


def op2_up(mlp, x, backend: str):
    """The fused W1 activation for `mlp` (ClampedReLU2FeedForward) as a
    QuantizedActivation for w2, or None to keep the released path."""
    from vllm.model_executor.kernels.linear.mxfp8.aiter import (
        AiterFlyDSLMxfp8LinearKernel,
    )
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
        get_input_quant_key,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    if (
        not isinstance(x, QuantizedActivation)
        or x.quant_key != kMxfp8Dynamic
        or x.orig_dtype != torch.bfloat16
        or x.data.ndim != 2
        or x.data.shape[1] != K_UP
        or x.scale.shape != (x.data.shape[0], K_UP // 32)
        or mlp.clamp_scale != 16.0
        or get_input_quant_key(mlp.w2) != kMxfp8Dynamic
    ):
        return None
    layer = mlp.w1
    kernel = getattr(getattr(layer, "scheme", None), "ocp_mx_linear", None)
    if kernel is None:
        kernel = getattr(getattr(layer, "quant_method", None), "kernel", None)
    if (
        not isinstance(kernel, AiterFlyDSLMxfp8LinearKernel)
        or tuple(layer.weight.shape) != (N_UP, K_UP)
        or layer.bias is not None
    ):
        return None
    data, scale = torch.ops.vllm.ml5_op2_mx8_up(
        x.data, layer.weight, x.scale, layer.weight_scale, backend
    )
    return QuantizedActivation(data, scale, torch.bfloat16, data.shape, kMxfp8Dynamic)
