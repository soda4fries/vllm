# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single residual write, one or two reads, and weighted RMSNorm for M4."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _bf(x):
    bits = x.to(tl.uint32, bitcast=True)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return rounded.to(tl.float32, bitcast=True)


@triton.jit
def _halves(x, rows: tl.constexpr, width: tl.constexpr):
    t = tl.permute(tl.reshape(x, (rows, 2, width)), (0, 2, 1))
    a, b = tl.split(t)
    return a + b


@triton.jit
def _tree(x):
    # Four slots per lane, then two half waves, then eight wave sums.
    a, b = tl.split(tl.permute(tl.reshape(x, (2, 2, 256)), (0, 2, 1)))
    t = _halves(a + b, 1, 256)
    t = _halves(t, 16, 8)
    t = _halves(t, 16, 4)
    t = _halves(t, 16, 2)
    t = _halves(t, 16, 1)
    t = _halves(t, 8, 1)
    t = _halves(t, 1, 4)
    t = _halves(t, 1, 2)
    return tl.sum(_halves(t, 1, 1))


@triton.jit
def _fused(
    S,
    U,
    Write,
    Retain,
    Read,
    Weight,
    Read2,
    Weight2,
    Next,
    Out,
    Out2,
    forget,
    eps,
    PAIR: tl.constexpr,
):
    row = tl.program_id(0)
    branch = tl.program_id(1)
    if PAIR:
        read = tl.where(branch == 0, Read, Read2)
        weight = tl.where(branch == 0, Weight, Weight2)
        out = tl.where(branch == 0, Out, Out2)
    else:
        read, weight, out = Read, Weight, Out
    lane = tl.arange(0, 1024)
    acc = tl.full((1024,), 0.0, tl.float32)
    values = ()
    for j in tl.static_range(3):
        col = j * 1024 + lane
        u = tl.load(U + row * 3072 + col).to(tl.float32)
        mix = tl.full((1024,), 0.0, tl.float32)
        for i in tl.static_range(3):
            idx = (row * 3 + i) * 3072 + col
            old = tl.load(S + idx).to(tl.float32)
            gate = _bf(2.0 * tl.sigmoid(tl.load(Write + i)))
            keep = _bf(1.0 - forget * tl.sigmoid(-tl.load(Retain + i)))
            new = _bf(tl.fma(u, gate, _bf(old * keep)))
            if branch == 0:
                tl.store(Next + idx, new)
            mix += new * _bf(tl.sigmoid(tl.load(read + i)))
        x = _bf(mix)
        values += (x,)
        acc += x * x
    inv = tl.rsqrt(_tree(acc) / 3072.0 + eps)
    for j in tl.static_range(3):
        col = j * 1024 + lane
        w = tl.load(weight + col).to(tl.float32)
        tl.store(out + row * 3072 + col, _bf(_bf(values[j] * inv) * w))


def _buffers(s, u, pair):
    return (
        torch.empty_like(s),
        torch.empty_like(u),
        (torch.empty_like(u) if pair else u.new_empty(0)),
    )


def fused(
    s: torch.Tensor,
    u: torch.Tensor,
    write: torch.Tensor,
    keep: torch.Tensor,
    read: torch.Tensor,
    norm: torch.Tensor,
    second: torch.Tensor | None,
    norm2: torch.Tensor | None,
    forget: float,
    eps: float,
    backend: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert s.shape == (4, 9216) and u.shape == (4, 3072)
    assert s.is_contiguous() and u.is_contiguous()
    assert s.dtype == u.dtype == norm.dtype == torch.bfloat16
    pair = second is not None
    assert pair == (norm2 is not None)
    if not pair:
        second, norm2 = read, norm
    assert norm2.dtype == norm.dtype
    assert all(
        g.dtype == torch.float32 and g.numel() == 3 and g.is_contiguous()
        for g in (write, keep, read, second)
    )
    assert all(w.shape == (3072,) and w.is_contiguous() for w in (norm, norm2))
    outputs = _buffers(s, u, pair)
    args = (s, u, write, keep, read, norm, second, norm2, *outputs, forget, eps)
    if backend == "fly":
        from .fly import launch

        launch(pair, *args)
    elif backend == "triton":
        _fused[(4, 1 + int(pair))](*args, pair, num_warps=8, enable_fp_fusion=False)
    else:
        raise ValueError(backend)
    return outputs


def fake(s, u, write, keep, read, norm, second, norm2, forget, eps, backend):
    return _buffers(s, u, second is not None)
