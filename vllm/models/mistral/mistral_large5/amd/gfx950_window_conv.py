# SPDX-License-Identifier: Apache-2.0
"""Width-four speculative GDP convolution for TP1 verification on gfx950."""

import functools

import torch
import triton
import triton.language as tl

DIM = 16896  # 24 * (128 + 3 * (128 + 64))


@triton.jit
def _ml5_window_conv(
    X,
    W,
    State,
    Slots,
    Starts,
    Accepted,
    Out,
    T: tl.constexpr,
    D: tl.constexpr,
    SX: tl.constexpr,
    SS: tl.constexpr,
    B: tl.constexpr,
):
    seq = tl.program_id(1)
    slot = tl.load(Slots + seq * T)
    start = tl.load(Starts + seq)
    length = tl.load(Starts + seq + 1) - start
    if (slot <= 0) | (length <= 0):
        return
    col = tl.program_id(0) * B + tl.arange(0, B)
    offset = tl.load(Accepted + seq) - 1
    state = State + slot.to(tl.int64) * SS + col
    old = state + offset * D
    p = tl.load(old)
    q = tl.load(old + D)
    r = tl.load(old + 2 * D)
    taps = tl.load(W + 4 * col[:, None] + tl.arange(0, 4)[None, :])
    ab, cd = tl.split(tl.reshape(taps, (B, 2, 2)))
    a, c = tl.split(ab)
    b, d = tl.split(cd)
    # As in causal_conv1d_update, shift by one even for a rejected window.
    # The last two history columns are already in registers.
    tl.store(state, q)
    tl.store(state + D, r)
    for t in tl.static_range(T):
        x = tl.load(X + (start + tl.minimum(t, length - 1)) * SX + col)
        if t < length:
            tl.store(state + (t + 2) * D, x)
            acc = tl.full((B,), 0.0, tl.float32)
            acc += (a.to(tl.float32) * p.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            acc += (b.to(tl.float32) * q.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            acc += (c.to(tl.float32) * r.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            acc += (d.to(tl.float32) * x.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            tl.store(Out + (start + t) * D + col, acc / (1 + tl.exp(-acc)))
        p, q, r = q, r, x


def supported(x, state, weight, slots, starts, accepted, out):
    return (
        accepted is not None
        and x.is_cuda
        and slots.ndim == 2
        and starts.numel() >= slots.size(0) + 1
        and accepted.numel() >= slots.size(0)
        and all(a.data_ptr() % 4 == 0 for a in (x, state, weight, out))
        and (x.size(0), slots.size(1)) in ((32, 4), (64, 4), (128, 2))
        and x.shape == (x.size(0), DIM)
        and x.stride() in ((18432, 1), (DIM, 1))
        and weight.shape == (DIM, 4)
        and weight.is_contiguous()
        and state.shape[1:] == (DIM, slots.size(1) + 2)
        and state.stride()[1:] == (1, DIM)
        and state.stride(0) % 8 == 0
        and out.shape == x.shape
        and out.is_contiguous()
        and x.dtype == state.dtype == weight.dtype == out.dtype == torch.bfloat16
        and slots.dtype == starts.dtype == accepted.dtype == torch.int32
        and slots.is_contiguous()
        and starts.is_contiguous()
        and accepted.is_contiguous()
        and slots.size(0) > 0
    )


def run(backend, x, state, weight, slots, starts, accepted, out):
    assert supported(x, state, weight, slots, starts, accepted, out)
    n, t = slots.shape
    args = (x, weight, state, slots, starts, accepted, out)
    if backend == "triton":
        _ml5_window_conv[(DIM // 256, n)](
            *args, t, DIM, x.stride(0), state.stride(0), 256, num_warps=1
        )
    elif backend == "flydsl":
        import flydsl.expr as fx
        from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

        from .gfx950_window_conv_fly import build

        _run_compiled(
            build(t, DIM, x.stride(0), state.stride(0)),
            *(fx.Int64(a.data_ptr()) for a in args),
            fx.Int32(n),
            fx.Stream(torch.cuda.current_stream(x.device)),
        )
    else:
        raise ValueError(backend)
    return out


@functools.cache
def _report(backend, rows, capturing):
    from vllm.logger import init_logger

    init_logger(__name__).info(
        "ML5 window conv %s M%d capture=%s", backend, rows, capturing
    )


def update(backend, x, state, weight, slots, starts, accepted):
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update

    out = torch.empty_like(x)
    if supported(x, state, weight, slots, starts, accepted, out):
        _report(backend, x.size(0), torch.cuda.is_current_stream_capturing())
        return run(backend, x, state, weight, slots, starts, accepted, out)
    return causal_conv1d_update(
        x,
        state,
        weight,
        activation="silu",
        conv_state_indices=slots[:, 0],
        num_accepted_tokens=accepted,
        query_start_loc=starts,
        max_query_len=slots.size(1),
        out=out,
    )
