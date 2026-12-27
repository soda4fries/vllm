# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1151 MXFP8 FP32 head for M33-48 in the released dense head order.

The released head at these widths is rdna.rdna_gemv -> _skinny_gemm with
BM=64, BN=16, BK=64, one warp and an unstaggered K loop. _skinny_gemm itself
staggers K whenever scales are given, so this copies its unscaled loop and
only feeds the MX8 tile through rdna._expand_mxfp8 (exact in BF16). Four
warps split the 64 rows: each output still sums its K chunks in order, and
one warp spills with the MX8 expand.
"""

import torch

from vllm.triton_utils import tl, triton

from .rdna import _expand_mxfp8


@triton.jit
def _head_mx8_kernel(
    X,
    W,
    S,
    Out,
    m,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = tl.arange(0, BM)
    cols = pid * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(K // BK):
        start = i * BK
        k = start + tl.arange(0, BK)
        x = tl.load(X + rows[:, None] * K + k[None, :], rows[:, None] < m, 0)
        w = tl.load(W + cols[:, None] * K + k[None, :])
        groups = start // 32 + tl.arange(0, BK // 32)
        s = tl.load(S + cols[:, None] * (K // 32) + groups[None, :])
        acc = tl.dot(x, tl.trans(_expand_mxfp8(w, s)), acc)
    tl.store(
        Out + rows[:, None] * N + cols[None, :],
        acc,
        (rows[:, None] < m) & (cols[None, :] < N),
    )


def head_mx8_1151(
    x: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    n, k = weight.shape
    m = x.numel() // k
    assert 32 < m <= 48 and n % 16 == 0
    y = x.new_empty((m, n), dtype=torch.float32)
    _head_mx8_kernel[(n // 16,)](
        x.contiguous(),
        weight.view(torch.uint8),
        scales,
        y,
        m,
        n,
        k,
        64,
        16,
        64,
        num_warps=4,
        num_stages=2,
    )
    return y
