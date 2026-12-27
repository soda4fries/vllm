# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Strix TP1 packed GDP prefill. Validate scales_exact at load time."""

import functools

import torch

from vllm.triton_utils import tl, triton

from .rdna import _expand_mxfp8

_MAX_BUF_BYTES = (1 << 31) - 1


def strix_mx8_wide(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
) -> torch.Tensor | None:
    """Fused 256x128 tile for M=49..2047. Only called with validated GDP weights."""
    from .rdna_short_prefill import _build_fused_mxfp8_gemm

    if (
        x.ndim != 2
        or weight.ndim != 2
        or x.dtype != torch.bfloat16
        or weight.dtype not in (torch.float8_e4m3fn, torch.uint8)
        or scales.dtype != torch.uint8
        or not (x.is_contiguous() and weight.is_contiguous())
        or not scales.is_contiguous()
        or x.device != weight.device
        or scales.device != weight.device
    ):
        return None
    m, k = x.shape
    n = weight.shape[0]
    if (n, k) != (18432, 3072) or weight.shape[1] != k or scales.shape != (n, k // 32):
        return None
    if m == 0 or max(m * k * 2, n * k, m * n * 2) > _MAX_BUF_BYTES:
        return None
    if x.storage_offset() % 8 or weight.storage_offset() % 16:
        return None
    wm, wn, group, stagger, splits = 4, 2, 8, None, 1
    bm = wm * 64
    out = x.new_empty((m, n))
    fn = _build_fused_mxfp8_gemm(n, k, wm, wn, group, stagger, splits)
    fn(
        x.view(-1).view(torch.int32),
        weight.view(torch.uint8).view(-1).view(torch.int32),
        scales.view(-1),
        out.view(-1),
        m,
        ((m + bm - 1) // bm) * group,
        torch.cuda.current_stream(x.device),
    )
    return out


_PANEL = 1536


@triton.jit
def _expand_panel(W, S, Out, PANEL: tl.constexpr, BLOCK: tl.constexpr):
    # Pack exactly once per projection into [N/PANEL, K/64, PANEL, 64].
    pid = tl.program_id(0)
    k = pid * BLOCK + tl.arange(0, BLOCK)
    scale = pid * (BLOCK // 32) + tl.arange(0, BLOCK // 32)
    idx = (
        k // (PANEL * 3072) * (PANEL * 3072)
        + (k % 3072) // 64 * (PANEL * 64)
        + (k // 3072) % PANEL * 64
        + k % 64
    )
    tl.store(Out + idx, _expand_mxfp8(tl.load(W + k), tl.load(S + scale)))


def _expand(weight: torch.Tensor, scales: torch.Tensor, out: torch.Tensor) -> None:
    assert weight.shape == out.shape == (18432, 3072) and out.is_contiguous()
    _expand_panel[(weight.numel() // 1024,)](
        weight.view(torch.uint8), scales, out, _PANEL, 1024
    )


@functools.cache
def _expand_buffer(device: torch.device, n: int, k: int) -> torch.Tensor:
    # Single ordered model stream. Reuse the same allocation across layers.
    return torch.empty((n, k), device=device, dtype=torch.bfloat16)


def released_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """The released BF16 dispatch for an unquantized linear (no bias)."""
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    return rocm_unquantized_gemm_impl(x, weight, None)


def expand_then_dense(
    x: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    """Use the released WMMA reduction with a K-tiled weight operand."""
    n, k = weight.shape
    buf = _expand_buffer(x.device, n, k)
    _expand(weight, scales, buf)
    return panel_gemm(x, buf)


def panel_gemm(x: torch.Tensor, buf: torch.Tensor) -> torch.Tensor:
    from .rdna_bf16_prefill import _build_dense_bf16_gemm

    m, k = x.shape
    n = buf.shape[0]
    fn = _build_dense_bf16_gemm(n, k, k, m % 128 != 0, _PANEL)
    out = x.new_empty((m, n))
    fn(
        x.view(-1).view(torch.int32),
        buf.view(-1).view(torch.int32),
        out.view(-1),
        m,
        ((m + 127) // 128) * 8,
        torch.cuda.current_stream(x.device),
    )
    return out
