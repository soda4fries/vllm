# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gated DeltaProduct decode in one Triton kernel.

Each program owns a slice of the value rows of one (window, value head) state.
It keeps the slice in registers over the window, so a token's Householder
updates need no intermediate state stores and no expansion into GDN steps. The
gates come from their logits in the same launch.
"""

import torch

from vllm.third_party.flash_linear_attention.ops.op import exp
from vllm.triton_utils import tl, tldevice, triton
from vllm.utils.platform_utils import num_compute_units


@triton.jit
def _gdp_decode_kernel(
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

    p_state = i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    b_h = tl.load(state + src * stride_state_slot + p_state).to(tl.float32)
    decay_rate = -tl.exp(tl.load(a_log + i_hv))
    bias = tl.load(dt_bias + i_hv)
    for t in range(num_tokens):
        row = bos + t
        x = tl.load(decay + row * stride_decay_row + i_hv).to(tl.float32) + bias
        softplus = tl.where(x > 20.0, x, tldevice.log1p(tl.exp(x)))
        b_h *= exp(tl.maximum(decay_rate * softplus, decay_lower_bound))
        for u in tl.static_range(UPDATES):
            p_k = k + row * stride_k_row + (i_h * UPDATES + u) * K + o_k
            p_v = v + row * stride_v_row + (i_hv * UPDATES + u) * V + o_v
            b_k = tl.load(p_k).to(tl.float32)
            b_v = tl.load(p_v).to(tl.float32)
            b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
            b_v -= tl.sum(b_h * b_k[None, :], 1)
            p_beta = beta_logits + row * stride_beta_row + i_hv * UPDATES + u
            b_v *= tl.sigmoid(tl.load(p_beta).to(tl.float32))
            b_h += b_v[:, None] * b_k[None, :]
        b_q = tl.load(q + row * stride_q_row + i_h * K + o_k).to(tl.float32)
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6) * scale
        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(p_out + row * HV * V, b_o.to(out.dtype.element_ty))

        dst = tl.load(p_indices + t * stride_indices_col).to(tl.int64)
        if dst > 0:
            p_dst = state + dst * stride_state_slot + p_state
            tl.store(p_dst, b_h.to(state.dtype.element_ty))


def _value_rows_per_program(num_heads: int, value_dim: int, num_cus: int) -> int:
    """Split each head's value rows until the programs fill the GPU."""
    rows = min(value_dim, 32)
    while rows > 8 and num_heads * (value_dim // rows) < num_cus:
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
    assert value_dim == triton.next_power_of_2(value_dim) >= 8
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
    _gdp_decode_kernel[(value_dim // rows, v_heads, windows)](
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
        IS_SPEC=num_accepted_tokens is not None,
        num_warps=1,
    )
