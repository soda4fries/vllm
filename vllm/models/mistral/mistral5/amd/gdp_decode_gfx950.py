# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral 5 Gated DeltaProduct decode step for gfx950.

One program carries a [BV, 128] slice of one head's FP32 state through the
tokens of one sequence: the softplus decay, three Householder updates with
L2-normalized keys, a state snapshot per token and the scaled query readout.
It reads the raw decay and update-strength logits, so the gates, the
Householder expansion and the recurrence run in one launch. Speculative
windows of up to four tokens run the FlyDSL kernel of `gdp_decode_window_gfx950`,
which gives the same bits. Verify windows of several sequences also run the
convolution on gfx950: `conv_window` fuses it into the window kernel and
`window_conv` runs it alone when that kernel does not apply.
"""

import torch

from vllm.models.mistral.mistral5.amd import gdp_conv_window_gfx950 as conv_window
from vllm.models.mistral.mistral5.amd import gdp_decode_window_gfx950 as window
from vllm.models.mistral.mistral5.amd import gdp_window_conv_gfx950 as window_conv
from vllm.third_party.flash_linear_attention.ops.op import exp
from vllm.triton_utils import tl, tldevice, triton

# Larger batches run the FLA kernels.
MAX_DECODE_TOKENS = 160


@triton.jit(do_not_specialize=["tokens"])
def _gdp_step(
    QKV,
    Gates,
    A,
    Bias,
    State,
    Slots,
    Out,
    Starts,
    Accepted,
    tokens,
    stride_x,
    stride_g,
    stride_state,
    stride_slot,
    stride_step,
    H: tl.constexpr,
    BV: tl.constexpr,
):
    seq = tl.program_id(1)
    h = tl.program_id(0) // (64 // BV)
    v = tl.program_id(0) % (64 // BV) * BV + tl.arange(0, BV)
    dst = Out + h * 64 + v
    slots = Slots + seq * stride_slot
    if Accepted is None:
        start = seq
        length = 1
        slot = tl.load(slots).to(tl.int64)
        if slot <= 0:
            tl.store(dst + start * H * 64, 0.0)
            return
    else:
        # Speculative windows are packed. Graph padding owns no state slots.
        live = tl.load(Starts + tl.num_programs(1))
        for pad in range(live + seq, tokens, tl.num_programs(1)):
            tl.store(dst + pad * H * 64, 0.0)
        start = tl.load(Starts + seq)
        length = tl.load(Starts + seq + 1) - start
        if length == 0:
            return
        accepted = tl.load(Accepted + seq) - 1
        slot = tl.load(slots + accepted * stride_step).to(tl.int64)
        if slot <= 0:
            for t in range(start, start + length):
                tl.store(dst + t * H * 64, 0.0)
            return

    d = tl.arange(0, 128)
    ptr = State + (h * 64 + v[:, None]) * 128 + d[None, :]
    state = tl.load(ptr + slot * stride_state).to(tl.float32)
    for step in range(length):
        t = start + step
        gates = Gates + t * stride_g
        dt = tl.load(gates + h).to(tl.float32) + tl.load(Bias + h)
        softplus = tl.where(dt > 20.0, dt, tldevice.log1p(tl.exp(dt)))
        state *= exp(-tl.exp(tl.load(A + h)) * softplus)

        # The three Householder updates share a state. Only the final update
        # produces a query result and a persistent snapshot.
        row = QKV + t * stride_x
        for j in tl.static_range(3):
            i = h * 3 + j
            key = tl.load(row + (H + i) * 128 + d).to(tl.float32)
            key /= tl.sqrt(tl.sum(key * key, 0) + 1.0e-6)
            value = tl.load(row + H * 4 * 128 + i * 64 + v).to(tl.float32)
            beta = tl.sigmoid(tl.load(gates + H + i).to(tl.float32))
            delta = (value - tl.sum(state * key[None, :], 1)) * beta
            state += delta[:, None] * key[None, :]
        if Accepted is not None:
            slot = tl.load(slots + step * stride_step).to(tl.int64)
        if slot > 0:
            tl.store(ptr + slot * stride_state, state)
        q = tl.load(row + h * 128 + d).to(tl.float32)
        q /= tl.sqrt(tl.sum(q * q, 0) + 1.0e-6)
        tl.store(dst + t * H * 64, tl.sum(state * (q * (128.0**-0.5))[None, :], 1))


def gdp_step(
    qkv: torch.Tensor,
    gates: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    slots: torch.Tensor,
    output: torch.Tensor,
    starts: torch.Tensor,
    accepted: torch.Tensor | None = None,
) -> None:
    """Write the readout of every token of `qkv` [T, conv_dim] to `output`.

    gates [T, 4 * H] holds the decay logits, then the three update-strength
    logits of each head. Without `accepted`, slots [T, 1] gives each token's
    state slot; with it, sequence s starts from slots[s, accepted[s] - 1] and
    stores step i to slots[s, i]. Rows past starts[-1] are zeroed.
    """
    if accepted is not None and window.supported(
        qkv, gates, state, slots, output, accepted
    ):
        window.gdp_step_window(
            qkv, gates, a_log, dt_bias, state, slots, output, starts, accepted
        )
        return
    heads = a_log.numel()
    # Smaller V tiles expose more independent waves without splitting K.
    bv = 2 if qkv.shape[0] <= 8 else 8
    _gdp_step[(heads * (64 // bv), slots.size(0))](
        qkv,
        gates,
        a_log,
        dt_bias,
        state,
        slots,
        output,
        starts,
        accepted,
        qkv.size(0),
        qkv.stride(0),
        gates.stride(0),
        state.stride(0),
        slots.stride(0),
        slots.stride(-1),
        heads,
        bv,
        num_warps=1,
    )


def convolve_windows(
    qkv: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    gates: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    slots: torch.Tensor,
    starts: torch.Tensor,
    accepted: torch.Tensor,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Convolve verify windows and, where the fused kernel applies, run them.

    Returns the GDP readout [T, H, 64] if the fused kernel ran, else the
    convolved `qkv` if the convolution kernel ran, else neither.
    """
    out = qkv.new_empty(qkv.shape[0], a_log.numel(), 64)
    args = (gates, state, slots, starts, accepted, out)
    if conv_window.supported(qkv, conv_state, conv_weight, *args):
        conv_window.run(
            qkv,
            conv_state,
            conv_weight,
            gates,
            a_log,
            dt_bias,
            state,
            slots,
            out,
            starts,
            accepted,
        )
        return out, None
    conv = torch.empty_like(qkv)
    args = (qkv, conv_state, conv_weight, slots, starts, accepted, conv)
    if window_conv.supported(*args):
        return None, window_conv.run(*args)
    return None, None
