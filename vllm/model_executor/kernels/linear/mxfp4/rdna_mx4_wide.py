# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Strix (gfx1151) wide-M paths for packed MXFP4 Mixed (opt-in).

Enabled by VLLM_ROCM_ML5_MX4_WIDE=1. Only M >= 2048 changes; every smaller
width delegates to the existing MXFP4 dispatch, so decode is untouched.

GDP input (18432 x 3072): the canonical MXFP4 weight expands exactly into a
BF16 panel [N / 1536, K / 64, 1536, 64] (one shared scratch, or a cached
per-layer panel), then the released FlyDSL dense BF16 GEMM runs with panel
addressing. The tile, K order, stagger and reduction are the released ones,
so the output equals the released BF16 GDP projection on the dequantized
weight bit for bit.

Dense FFN W1/W2: the released MXFP8 wide path (rdna._rdna_mxfp8_linear at
M >= 2048) expands to BF16 and calls rdna_bf16_prefill. The MXFP4 weight
expands to the same BF16 values, so calling the same dispatch gives the
released bits (the old MXFP4 path used F.linear there).
"""

import functools

import torch

from vllm import envs
from vllm.triton_utils import tl, triton

WIDE_MIN = 2048
GDP_N, GDP_K = 18432, 3072
PANEL = 1536
_ROWS = 128  # rows per expand program: one contiguous 16 KiB panel strip


@triton.jit
def _e2m1(c):
    c = c.to(tl.uint32)
    e = (c >> 1) & 3
    f_exp = tl.where((c & 7) != 0, e + 126, 0)
    f_mant = tl.where(e > 0, c & 1, 0)
    bits = ((c >> 3) << 31) | (f_exp << 23) | (f_mant << 22)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _expand_mx4_panel(
    W, S, Out, K: tl.constexpr, PANEL: tl.constexpr, ROWS: tl.constexpr
):
    # Program pid writes Out[pid * ROWS * 64 : (pid + 1) * ROWS * 64], which is
    # rows r0..r0+ROWS of panel p at K block kb (64 values each).
    pid = tl.program_id(0).to(tl.int64)
    per_kb: tl.constexpr = PANEL // ROWS
    rc = pid % per_kb
    t = pid // per_kb
    kb = t % (K // 64)
    p = t // (K // 64)
    rows = p * PANEL + rc * ROWS + tl.arange(0, ROWS)
    b = tl.load(W + rows[:, None] * (K // 2) + kb * 32 + tl.arange(0, 32)[None, :])
    w = tl.reshape(tl.join(_e2m1(b & 15), _e2m1(b >> 4)), (ROWS, 64))
    s = tl.load(S + rows[:, None] * (K // 32) + kb * 2 + tl.arange(0, 2)[None, :])
    scale = tl.where(s == 0, 0x00400000, s.to(tl.int32) << 23).to(
        tl.float32, bitcast=True
    )
    w = tl.reshape(tl.reshape(w, (ROWS, 2, 32)) * scale[:, :, None], (ROWS * 64,))
    tl.store(Out + pid * (ROWS * 64) + tl.arange(0, ROWS * 64), w.to(tl.bfloat16))


def expand_panel(weight: torch.Tensor, scales: torch.Tensor, out: torch.Tensor) -> None:
    """Exact BF16 GDP panel from canonical MXFP4 [N, K/2] + E8M0 [N, K/32]."""
    n, k = weight.shape[0], 2 * weight.shape[1]
    assert (n, k) == (GDP_N, GDP_K) and out.shape == (n, k) and out.is_contiguous()
    assert out.dtype == torch.bfloat16 and scales.shape == (n, k // 32)
    _expand_mx4_panel[(n * k // (_ROWS * 64),)](
        weight, scales, out, k, PANEL, _ROWS, num_warps=2
    )


@functools.cache
def _scratch(device: torch.device) -> torch.Tensor:
    # Single ordered model stream: every GDP layer reuses one 108 MiB buffer.
    return torch.empty((GDP_N, GDP_K), device=device, dtype=torch.bfloat16)


def panel_gemm(x: torch.Tensor, panel: torch.Tensor) -> torch.Tensor:
    """Released FlyDSL dense BF16 GEMM (18432 x 3072 tile) on a BF16 panel."""
    from vllm.model_executor.kernels.linear.mxfp8.rdna_bf16_prefill import (
        _build_dense_bf16_gemm,
    )

    m, k = x.shape
    n = panel.shape[0]
    fn = _build_dense_bf16_gemm(n, k, k, m % 128 != 0, PANEL)
    out = x.new_empty((m, n))
    fn(
        x.view(-1).view(torch.int32),
        panel.view(-1).view(torch.int32),
        out.view(-1),
        m,
        ((m + 127) // 128) * 8,
        torch.cuda.current_stream(x.device),
    )
    return out


def gdp_wide(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    panel: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """GDP input at M >= 2048; None for any other width or shape."""
    if x.ndim != 2 or x.shape[0] < WIDE_MIN or not x.is_contiguous():
        return None
    if (weight.shape[0], 2 * weight.shape[1]) != (GDP_N, GDP_K):
        return None
    if x.shape[0] * GDP_N * 2 > (1 << 31) - 1 or x.storage_offset() % 8:
        return None
    if panel is None:
        panel = _scratch(x.device)
        expand_panel(weight, scales, panel)
    elif (
        panel.device != weight.device
        or panel.dtype != torch.bfloat16
        or panel.shape != (GDP_N, GDP_K)
        or not panel.is_contiguous()
        or panel.storage_offset()
    ):
        raise ValueError("Invalid cached Strix MXFP4 GDP panel")
    return panel_gemm(x, panel)


def dense_wide(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    relu2_clamp: float = 0.0,
) -> torch.Tensor | None:
    """Dense FFN at M >= 2048: the released MXFP8 wide dispatch on exact BF16."""
    from vllm.model_executor.kernels.linear.mxfp8 import rdna_mx4_dense
    from vllm.model_executor.kernels.linear.mxfp8.rdna import rdna_bf16_prefill

    if x.ndim != 2 or x.shape[0] < WIDE_MIN:
        return None
    expanded = rdna_mx4_dense.expand_mx4(weight, scales)
    if (
        relu2_clamp == 16.0
        and envs.VLLM_ROCM_ML5_MX4_FUSED_RELU2
        and not envs.VLLM_ROCM_ML5_GFX1151_SHORT_DENSE_PREFILL
    ):
        from vllm.model_executor.kernels.linear.mxfp8.rdna_bf16_prefill import (
            flydsl_dense_bf16_gemm,
        )

        if (y := flydsl_dense_bf16_gemm(x, expanded, relu2=True)) is not None:
            return y
    y = rdna_bf16_prefill(x, expanded)
    return rdna_mx4_dense.apply_relu2(y, relu2_clamp) if relu2_clamp > 0 else y
