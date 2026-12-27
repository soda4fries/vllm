# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Certified target head for greedy and small top-k verification (experimental).

A low-bit proxy of the target head rules out rows that provably cannot reach
the top k; only the survivors are rescored with the exact head (released BF16
or packed MXFP8). For row i and query x the exact score s_i obeys

    |s_i - fl32(x . p_i)| <= R_i(x) = up(||x||) * f_i,
    f_i = ||w_i - p_i|| + g(m) ||w_i|| + g(D + 1) ||p_i||,  g(n) = n u / (1 - n u)

where w_i is the exact row as the exact kernel reads it, p_i the proxy row,
m bounds the roundings on any reduction path of the exact kernel, and
u = 2^-24. Any k rows rescored exactly give T, a lower bound on the k-th
largest exact score; rows with fl32(x . p_i) + R_i < T are strictly below the
top k and are dropped. Survivors keep their exact scores, everything else gets
-inf, so argmax, top-k (lowest-ID ties included) and top-p within the top k see
the same values as with the full head. Requests that need the full distribution
(logprobs, penalties, biases, masks, min-p, top-k above `max_k`) must use the
full head, as must a query whose survivors overflow `capacity`.

This file is the CPU reference; a device version must keep the same arithmetic
or prove a wider bound.
"""

from dataclasses import dataclass

import torch

U = 2.0**-24
GROUP = 32


def gamma(n: int) -> float:
    return n * U / (1 - n * U)


def _norm_up(t: torch.Tensor) -> torch.Tensor:
    """FP64 L2 norm of each row, inflated past its own rounding, as FP32 rounded up."""
    n = torch.linalg.vector_norm(t.double(), dim=-1) * (1 + 2**-35)
    n32 = n.float()
    return torch.where(n32.double() < n, torch.nextafter(n32, n32 + 1), n32)


@dataclass
class ProxyHead:
    codes: torch.Tensor  # int8 [V, D]
    scales: torch.Tensor  # bf16 [V, D // 32]
    radius: torch.Tensor  # fp32 [V], f_i above, rounded up
    bits: int

    def dequant(self, rows: slice | torch.Tensor = slice(None)) -> torch.Tensor:
        codes = self.codes[rows].float()
        scales = self.scales[rows].float().repeat_interleave(GROUP, dim=-1)
        return codes * scales

    def nbytes_per_row(self) -> float:
        d = self.codes.shape[1]
        return d * self.bits / 8 + d // GROUP * 2 + 4


def build_proxy(exact_rows: torch.Tensor, bits: int, roundings: int) -> ProxyHead:
    """`exact_rows`: the head exactly as the exact kernel reads it, as FP32.
    `roundings`: the most roundings on one reduction path of the exact kernel."""
    if not 2 <= bits <= 8:
        raise ValueError(f"unsupported proxy width {bits}")
    w = exact_rows.float()
    v, d = w.shape
    if d % GROUP or not torch.isfinite(w).all():
        raise ValueError("proxy needs finite rows with a multiple of 32 columns")
    grp = w.view(v, d // GROUP, GROUP)
    lim = 2 ** (bits - 1) - 1
    scales = (grp.abs().amax(-1) / lim).bfloat16()
    s = scales.float().unsqueeze(-1)
    codes = (grp / torch.where(s > 0, s, 1)).round().clamp(-lim, lim).to(torch.int8)
    p = (codes.float() * s).view(v, d)
    radius = _norm_up(w - p).double() + gamma(roundings) * _norm_up(w).double()
    radius += gamma(d + 1) * _norm_up(p).double()
    r32 = radius.float()
    r32 = torch.where(r32.double() < radius, torch.nextafter(r32, r32 + 1), r32)
    return ProxyHead(codes.view(v, d), scales, r32, bits)


def certified_logits(
    x: torch.Tensor,
    proxy: ProxyHead,
    exact_score_fn,
    k: int,
    capacity: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dense [M, V] FP32 logits: exact scores on survivors, -inf elsewhere.

    `exact_score_fn(x_row, ids)` returns the exact kernel's FP32 scores of rows
    `ids` for query `x_row`. Returns (logits, overflow[M]); an overflowing row's
    logits are undefined and the caller must use the full head for it.
    """
    m = x.shape[0]
    v = proxy.codes.shape[0]
    x32 = x.float()
    a = x32 @ proxy.dequant().T
    xn = _norm_up(x32)
    inf = torch.tensor(float("inf"))
    rad = torch.nextafter(proxy.radius[None, :] * xn[:, None], inf)
    hi = torch.nextafter(a + rad, inf)
    out = torch.full((m, v), float("-inf"))
    overflow = torch.zeros(m, dtype=torch.bool)
    for r in range(m):
        if not torch.isfinite(a[r]).all() or not torch.isfinite(xn[r]):
            overflow[r] = True
            continue
        seed = a[r].topk(k).indices
        thr = exact_score_fn(x[r], seed).min()
        keep = (hi[r] >= thr).nonzero().squeeze(-1)
        if keep.numel() > capacity:
            overflow[r] = True
            continue
        out[r, keep] = exact_score_fn(x[r], keep)
    return out, overflow


def window_ms(
    vocab: int,
    dim: int,
    exact_bits: float,
    proxy: ProxyHead | None,
    survivors: float,
    gbps: float,
) -> float:
    """Head time per verification window from bytes read, ignoring launches."""
    if proxy is None:
        return vocab * dim * exact_bits / 8 / gbps / 1e6
    read = vocab * proxy.nbytes_per_row() + survivors * dim * exact_bits / 8
    return read / gbps / 1e6
