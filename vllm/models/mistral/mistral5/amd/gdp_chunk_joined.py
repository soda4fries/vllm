# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP chunk recurrence and outputs in one kernel.

Joins FLA's `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` with
`gdp_chunk_fwd_kernel_o`: each program evaluates a chunk's outputs from the state
it already holds, so the per-chunk states and residuals are never written to
memory. The state and residual are still rounded to the model dtype before the
output products, as when they pass through memory.
"""

import torch

from vllm.third_party.flash_linear_attention.ops.op import exp
from vllm.triton_utils import tl, triton


@triton.jit
def gdp_chunk_joined_kernel(
    q,  # [tokens, H, 128], one row per token
    k,  # [steps, H, 128]
    w,  # [steps, H, 128]
    u,  # [steps, H, V]
    g,  # [steps, H], chunk-local cumsum
    h0,  # [sequences, H, V, 128]
    ht,  # [sequences, H, V, 128]
    o,  # [tokens, H, V]
    step_starts,
    scale,
    H: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BQ: tl.constexpr,
    BV: tl.constexpr,
    U: tl.constexpr,
    XCD_REMAP: tl.constexpr,
):
    K: tl.constexpr = 128
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    if XCD_REMAP:
        # Keep the V blocks of one (sequence, head) on one XCD, which shares an L2.
        NV = tl.num_programs(0)
        lin = i_v + NV * i_nh
        i_v = (lin // 8) % NV
        i_nh = (lin // 8 // NV) * 8 + lin % 8
    i_n, i_h = i_nh // H, i_nh % H
    bos = tl.load(step_starts + i_n)
    T = tl.load(step_starts + i_n + 1) - bos

    row = (bos * H + i_h).to(tl.int64)
    q += ((bos // U) * H + i_h).to(tl.int64) * K
    o += ((bos // U) * H + i_h).to(tl.int64) * V
    k += row * K
    w += row * K
    u += row * V
    g += row
    state_offset = i_nh.to(tl.int64) * V * K

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k = tl.arange(0, 64)
    p_h = state_offset + o_v[:, None] * K + o_k[None, :]
    b_h1 = tl.load(h0 + p_h, mask=m_v[:, None], other=0.0).to(tl.float32)
    b_h2 = tl.load(h0 + p_h + 64, mask=m_v[:, None], other=0.0).to(tl.float32)

    for i_t in range(tl.cdiv(T, BT)):
        c0 = i_t * BT
        o_t = (c0 + tl.arange(0, BT)).to(tl.int64)
        m_t = o_t < T
        p_t = o_t[:, None] * (H * K) + o_k[None, :]
        b_k1 = tl.load(k + p_t, mask=m_t[:, None], other=0.0)
        b_k2 = tl.load(k + p_t + 64, mask=m_t[:, None], other=0.0)
        b_w1 = tl.load(w + p_t, mask=m_t[:, None], other=0.0)
        b_w2 = tl.load(w + p_t + 64, mask=m_t[:, None], other=0.0)
        b_u = tl.load(
            u + o_t[:, None] * (H * V) + o_v[None, :],
            mask=m_t[:, None] & m_v[None, :],
            other=0.0,
        )
        b_g = tl.load(g + o_t * H, mask=m_t, other=0.0)
        b_g_last = tl.load(g + (min(c0 + BT, T) - 1).to(tl.int64) * H)

        b_hr1 = b_h1.to(k.dtype.element_ty)
        b_hr2 = b_h2.to(k.dtype.element_ty)
        b_v = tl.dot(b_w1, tl.trans(b_hr1))
        b_v += tl.dot(b_w2, tl.trans(b_hr2))
        b_v = b_u - b_v

        # Outputs, at the last of each token's U steps.
        p_q = (U - 1 - c0 % U) % U + U * tl.arange(0, BQ)
        m_q = (p_q < BT) & (c0 + p_q < T)
        tok = ((c0 + p_q) // U).to(tl.int64)
        q_ptr = q + tok[:, None] * (H * K) + o_k[None, :]
        b_q1 = tl.load(q_ptr, mask=m_q[:, None], other=0.0)
        b_q2 = tl.load(q_ptr + 64, mask=m_q[:, None], other=0.0)
        b_gq = tl.load(g + (c0 + p_q).to(tl.int64) * H, mask=m_q, other=0.0)
        b_o = tl.dot(b_q1, tl.trans(b_hr1))
        b_o += tl.dot(b_q2, tl.trans(b_hr2))
        b_A = tl.dot(b_q1, tl.trans(b_k1))
        b_A += tl.dot(b_q2, tl.trans(b_k2))
        b_o = b_o * exp(b_gq)[:, None]
        b_A = b_A * exp(b_gq[:, None] - b_g[None, :])
        m_A = (p_q[:, None] >= tl.arange(0, BT)[None, :]) & m_q[:, None] & m_t[None, :]
        b_A = tl.where(m_A, b_A, 0).to(k.dtype.element_ty)
        b_o = b_o * scale + tl.dot(b_A, b_v.to(k.dtype.element_ty)) * scale
        tl.store(
            o + tok[:, None] * (H * V) + o_v[None, :],
            b_o.to(o.dtype.element_ty),
            mask=m_q[:, None] & m_v[None, :],
        )

        # State at the end of the chunk.
        b_v = b_v * tl.where(m_t, exp(b_g_last - b_g), 0)[:, None]
        b_v = b_v.to(k.dtype.element_ty)
        decay = exp(b_g_last)
        b_h1 = b_h1 * decay + tl.trans(tl.dot(tl.trans(b_k1), b_v))
        b_h2 = b_h2 * decay + tl.trans(tl.dot(tl.trans(b_k2), b_v))

    tl.store(ht + p_h, b_h1.to(ht.dtype.element_ty), mask=m_v[:, None])
    tl.store(ht + p_h + 64, b_h2.to(ht.dtype.element_ty), mask=m_v[:, None])


# Wider V tiles spill registers on gfx950.
LAUNCH = dict(BV=16, num_warps=4, num_stages=3)


def gdp_chunk_joined(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor,
    initial_state: torch.Tensor,
    step_starts: torch.Tensor,
    out: torch.Tensor,
    updates: int,
) -> torch.Tensor:
    """Write token outputs to `out` and return the FP32 final states."""
    N, H, V, _ = initial_state.shape
    final_state = torch.empty_like(initial_state, dtype=torch.float32)
    gdp_chunk_joined_kernel[(triton.cdiv(V, LAUNCH["BV"]), N * H)](
        q,
        k,
        w,
        u,
        g,
        initial_state,
        final_state,
        out,
        step_starts,
        k.shape[-1] ** -0.5,
        H=H,
        V=V,
        BT=64,
        BQ=32 if updates > 1 else 64,
        U=updates,
        XCD_REMAP=(N * H) % 8 == 0,
        **LAUNCH,
    )
    return final_state
