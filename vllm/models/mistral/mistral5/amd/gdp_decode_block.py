# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gated DeltaProduct decode that reads the state once per window.

An update changes the state by `r k^T`, so it moves the state's product with
any other vector `m` by `r (k . m)`. One matrix product of the state with all
the window's queries and keys, plus their Gram matrix, therefore gives every
update and output without reducing over the state again.
"""

import torch

from vllm.third_party.flash_linear_attention.ops.op import exp
from vllm.triton_utils import tl, tldevice, triton
from vllm.utils.platform_utils import num_compute_units

# State rows per matrix product; a program walks its rows in these chunks.
_CHUNK = 16


@triton.jit
def _gdp_decode_block_kernel(
    q,
    k,
    v,
    decay,
    beta_logits,
    a_log,
    dt_bias,
    state,
    state_indices,
    query_start_loc,
    num_accepted_tokens,
    out,
    stride_q_row,
    stride_k_row,
    stride_v_row,
    stride_decay_row,
    stride_beta_row,
    stride_state_slot,
    stride_indices_row,
    stride_indices_col,
    num_windows,
    num_rows,
    scale,
    decay_lower_bound,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    UPDATES: tl.constexpr,
    BV: tl.constexpr,
    BC: tl.constexpr,
    VECTORS: tl.constexpr,
    IS_SPEC: tl.constexpr,
):
    i_v, i_hv, i_n = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_h = i_hv // (HV // H)
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    bos = tl.load(query_start_loc + i_n).to(tl.int64)
    eos = tl.load(query_start_loc + i_n + 1).to(tl.int64)
    num_tokens = eos - bos
    p_out = out + i_hv * V + o_v
    zeros = tl.zeros([BV], dtype=out.dtype.element_ty)

    # The last window also clears the graph padding rows after the packed tokens.
    if i_n == num_windows - 1:
        for row in range(eos, num_rows):
            tl.store(p_out + row * HV * V, zeros)
    if num_tokens <= 0:
        return

    p_indices = state_indices + i_n * stride_indices_row
    first = 0
    if IS_SPEC:
        first = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1
    src = tl.load(p_indices + first * stride_indices_col).to(tl.int64)
    if src <= 0:  # NULL_BLOCK_ID: the window has no state.
        for row in range(bos, eos):
            tl.store(p_out + row * HV * V, zeros)
        return

    # Token t owns rows t * (UPDATES + 1) + (0: query, 1..: keys) of `b_m`.
    o_m = tl.arange(0, VECTORS)
    token, part = o_m // (UPDATES + 1), o_m % (UPDATES + 1)
    live = token < num_tokens
    is_q = part == 0
    m_row = bos + tl.where(live, token, 0)
    p_q = q + m_row[:, None] * stride_q_row + i_h * K + o_k[None, :]
    key = i_h * UPDATES + tl.where(is_q, 0, part - 1)
    p_k = k + m_row[:, None] * stride_k_row + key[:, None] * K + o_k[None, :]
    b_m = tl.load(p_q, mask=(live & is_q)[:, None], other=0.0).to(tl.float32)
    b_m += tl.load(p_k, mask=(live & (part > 0))[:, None], other=0.0).to(tl.float32)
    b_m = b_m / tl.sqrt(tl.sum(b_m * b_m, 1) + 1e-6)[:, None]
    gram = tl.dot(b_m, tl.trans(b_m))

    decay_rate = -tl.exp(tl.load(a_log + i_hv))
    bias = tl.load(dt_bias + i_hv)
    for chunk in range(BV // BC):
        o_c = i_v * BV + chunk * BC + tl.arange(0, BC)
        p_state = i_hv * V * K + o_c[:, None] * K + o_k[None, :]
        b_h = tl.load(state + src * stride_state_slot + p_state).to(tl.float32)
        # b_p[:, m] is the current state times vector m.
        b_p = tl.dot(b_h, tl.trans(b_m))
        for t in range(num_tokens):
            row = bos + t
            x = tl.load(decay + row * stride_decay_row + i_hv).to(tl.float32) + bias
            softplus = tl.where(x > 20.0, x, tldevice.log1p(tl.exp(x)))
            alpha = exp(tl.maximum(decay_rate * softplus, decay_lower_bound))
            b_p *= alpha
            b_r = tl.zeros([BC, VECTORS], dtype=tl.float32)
            for u in tl.static_range(UPDATES):
                this = o_m == t * (UPDATES + 1) + u + 1
                p_v = v + row * stride_v_row + (i_hv * UPDATES + u) * V + o_c
                p_beta = beta_logits + row * stride_beta_row + i_hv * UPDATES + u
                b_v = tl.load(p_v).to(tl.float32)
                b_v -= tl.sum(tl.where(this[None, :], b_p, 0.0), 1)
                b_v *= tl.sigmoid(tl.load(p_beta).to(tl.float32))
                b_g = tl.sum(tl.where(this[:, None], gram, 0.0), 0)
                b_p += b_v[:, None] * b_g[None, :]
                b_r += tl.where(this[None, :], b_v[:, None], 0.0)
            is_out = o_m == t * (UPDATES + 1)
            b_o = tl.sum(tl.where(is_out[None, :], b_p, 0.0), 1) * scale
            p_o = out + (row * HV + i_hv) * V + o_c
            tl.store(p_o, b_o.to(out.dtype.element_ty))

            b_h = tl.dot(b_r, b_m, b_h * alpha)
            dst = tl.load(p_indices + t * stride_indices_col).to(tl.int64)
            if dst > 0:
                p_dst = state + dst * stride_state_slot + p_state
                tl.store(p_dst, b_h.to(state.dtype.element_ty))


def _value_rows_per_program(num_heads: int, value_dim: int, num_cus: int) -> int:
    """Split each head's value rows until the programs fill the GPU."""
    rows = value_dim
    while rows > _CHUNK and num_heads * (value_dim // rows) < num_cus:
        rows //= 2
    return rows


def gated_delta_net_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    decay_lower_bound: float | None,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None,
    output: torch.Tensor,
) -> None:
    """Process ragged decode windows and store each token's state in its slot.

    Each window starts at slot `num_accepted_tokens - 1` (or slot zero in its
    block table when not speculating). Rows beyond the packed offsets, and rows
    of windows without a state slot, are zero.

    Args:
        q: [tokens, qk_heads, K].
        k: [tokens, qk_heads, updates, K].
        v: [tokens, v_heads, updates, V].
        decay: [tokens, v_heads] decay logits, as for `compute_log_decay`.
        beta_logits: [tokens, v_heads, updates] pre-sigmoid update strengths.
        a_log: [v_heads] FP32 log decay base.
        dt_bias: [v_heads] FP32 decay bias.
        decay_lower_bound: optional minimum log decay.
        ssm_state: [slots, v_heads, V, K] state pool, updated in place.
        state_indices: [windows, max window length] slots; <= 0 is no slot.
        query_start_loc: [windows + 1] packed window offsets.
        num_accepted_tokens: [windows], or None when not speculating.
        output: [tokens, v_heads, V], written in place.

    """
    tokens, v_heads, updates, value_dim = v.shape
    qk_heads, key_dim = q.shape[1:]
    windows = state_indices.shape[0]
    if not tokens or not windows:
        output.zero_()
        return
    # Layouts the kernel indexes with: only token rows and state slots may be padded.
    assert key_dim == triton.next_power_of_2(key_dim)
    assert value_dim == triton.next_power_of_2(value_dim) >= _CHUNK
    assert v_heads % qk_heads == 0
    assert q[0].is_contiguous() and k[0].is_contiguous() and v[0].is_contiguous()
    assert decay[0].is_contiguous() and beta_logits[0].is_contiguous()
    assert a_log.dtype == dt_bias.dtype == torch.float32
    assert ssm_state.shape[1:] == (v_heads, value_dim, key_dim)
    assert ssm_state[0].is_contiguous()
    assert output.shape == (tokens, v_heads, value_dim) and output.is_contiguous()

    rows = _value_rows_per_program(
        windows * v_heads, value_dim, num_compute_units(q.device.index)
    )
    _gdp_decode_block_kernel[(value_dim // rows, v_heads, windows)](
        q,
        k,
        v,
        decay,
        beta_logits,
        a_log,
        dt_bias,
        ssm_state,
        state_indices,
        query_start_loc,
        num_accepted_tokens,
        output,
        q.stride(0),
        k.stride(0),
        v.stride(0),
        decay.stride(0),
        beta_logits.stride(0),
        ssm_state.stride(0),
        state_indices.stride(0),
        state_indices.stride(1),
        windows,
        tokens,
        key_dim**-0.5,
        float("-inf") if decay_lower_bound is None else decay_lower_bound,
        H=qk_heads,
        HV=v_heads,
        K=key_dim,
        V=value_dim,
        UPDATES=updates,
        BV=rows,
        BC=_CHUNK,
        VECTORS=max(16, triton.next_power_of_2(state_indices.shape[1] * (updates + 1))),
        IS_SPEC=num_accepted_tokens is not None,
        num_warps=1,
    )
