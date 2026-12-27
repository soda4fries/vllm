# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A runner-up draft in the last verify row on gfx1151 (experimental, see adapt_rows).

A window of three or four rows is a chain of drafts, but its last row may instead
hold the second-best pick of an earlier draft. `hidden()` counts the rows between
that row and its parent, which it must not see. Zero is a plain chain, and then
every kernel here equals its released counterpart bit for bit.

    rows  hidden  window          parent of the last row
    3     1       a d0 d0'        a
    4     2       a d0 d1 d0'     a
    4     1       a d0 d1 d1'     d0

The released verifier follows the chain. `extend` then adds the runner-up if the
target picked it, and `commit` copies what row wrote to its place in the sequence,
so nothing after the window knows about it.
"""

import functools

import torch

from vllm.third_party.flash_linear_attention.ops.op import exp
from vllm.triton_utils import tl, tldevice, triton

ROWS = (3, 4)


@functools.cache
def hidden() -> torch.Tensor:
    return torch.zeros(1, dtype=torch.int32, device="cuda")


@triton.jit
def _conv_row(out, a, b, c, d, w0, w1, w2, w3, mask):
    acc = tl.zeros(a.shape, tl.float32)
    acc += a * w0
    acc += b * w1
    acc += c * w2
    acc += d * w3
    acc = acc / (1 + tl.exp(-acc))
    tl.store(out, acc, mask)


@triton.jit
def _conv_window(
    X,
    W,
    State,
    Slots,
    Accepted,
    Hidden,
    Out,
    stride_x,
    stride_w,
    stride_slot,
    stride_dim,
    stride_tok,
    stride_out,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    """causal_conv1d_update for one window of width-4 filters."""
    slot = tl.load(Slots).to(tl.int64)
    if slot == 0:
        return
    feats = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = feats < DIM
    base = State + slot * stride_slot + feats * stride_dim
    prior = base + (tl.load(Accepted) - 1) * stride_tok
    c0 = tl.load(prior, mask, 0.0)
    c1 = tl.load(prior + stride_tok, mask, 0.0)
    c2 = tl.load(prior + 2 * stride_tok, mask, 0.0)
    w = W + feats * stride_w
    w0 = tl.load(w, mask, 0.0)
    w1 = tl.load(w + 1, mask, 0.0)
    w2 = tl.load(w + 2, mask, 0.0)
    w3 = tl.load(w + 3, mask, 0.0)
    x0 = tl.load(X + feats, mask, 0.0)
    x1 = tl.load(X + stride_x + feats, mask, 0.0)
    x2 = tl.load(X + 2 * stride_x + feats, mask, 0.0)
    if ROWS == 4:
        x3 = tl.load(X + 3 * stride_x + feats, mask, 0.0)
    tl.debug_barrier()
    tl.store(base, c1, mask)
    tl.store(base + stride_tok, c2, mask)
    tl.store(base + 2 * stride_tok, x0, mask)
    tl.store(base + 3 * stride_tok, x1, mask)
    tl.store(base + 4 * stride_tok, x2, mask)
    if ROWS == 4:
        tl.store(base + 5 * stride_tok, x3, mask)

    # The last row reads the three inputs up to its parent.
    hide = tl.load(Hidden)
    out = Out + feats
    _conv_row(out, c0, c1, c2, x0, w0, w1, w2, w3, mask)
    _conv_row(out + stride_out, c1, c2, x0, x1, w0, w1, w2, w3, mask)
    if ROWS == 3:
        h0 = tl.where(hide == 0, c2, c1)
        h1 = tl.where(hide == 0, x0, c2)
        h2 = tl.where(hide == 0, x1, x0)
        _conv_row(out + 2 * stride_out, h0, h1, h2, x2, w0, w1, w2, w3, mask)
    else:
        _conv_row(out + 2 * stride_out, c2, x0, x1, x2, w0, w1, w2, w3, mask)
        h0 = tl.where(hide == 0, x0, tl.where(hide == 1, c2, c1))
        h1 = tl.where(hide == 0, x1, tl.where(hide == 1, x0, c2))
        h2 = tl.where(hide == 0, x2, tl.where(hide == 1, x1, x0))
        _conv_row(out + 3 * stride_out, h0, h1, h2, x3, w0, w1, w2, w3, mask)


def conv_window(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    slots: torch.Tensor,
    accepted: torch.Tensor,
) -> torch.Tensor:
    """conv_state is [slot, channel, 6]."""
    rows, dim = x.shape
    assert rows in ROWS and weight.shape == (dim, 4) and conv_state.shape[2] == 6
    assert x.stride(1) == weight.stride(1) == 1
    out = torch.empty_like(x)
    block = 256
    _conv_window[(triton.cdiv(dim, block),)](
        x,
        weight,
        conv_state,
        slots,
        accepted,
        hidden(),
        out,
        x.stride(0),
        weight.stride(0),
        *conv_state.stride(),
        out.stride(0),
        DIM=dim,
        BLOCK=block,
        ROWS=rows,
        num_warps=2,
    )
    return out


@triton.jit
def _gdp_step(
    QKV,
    Gates,
    A,
    Bias,
    State,
    Slots,
    Out,
    Accepted,
    Hidden,
    stride_x,
    stride_g,
    stride_state,
    H: tl.constexpr,
    BV: tl.constexpr,
    ROWS: tl.constexpr,
):
    """rdna_decode._gdp_step for one window. The last row starts from the state
    after its parent."""
    h = tl.program_id(0) // (64 // BV)
    v = tl.program_id(0) % (64 // BV) * BV + tl.arange(0, BV)
    dst = Out + h * 64 + v
    slot = tl.load(Slots + tl.load(Accepted) - 1).to(tl.int64)
    if slot <= 0:
        for t in range(ROWS):
            tl.store(dst + t * H * 64, 0.0)
        return
    hide = tl.load(Hidden)
    parent = tl.where(hide > 0, ROWS - 2 - hide, -1)
    d = tl.arange(0, 128)
    ptr = State + (h * 64 + v[:, None]) * 128 + d[None, :]
    state = tl.load(ptr + slot * stride_state).to(tl.float32)
    kept = state
    for t in range(ROWS):
        state = tl.where((t == ROWS - 1) & (parent >= 0), kept, state)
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
        kept = tl.where(t == parent, state, kept)
        slot = tl.load(Slots + t).to(tl.int64)
        if slot > 0:
            tl.store(ptr + slot * stride_state, state)
        q = tl.load(row + h * 128 + d).to(tl.float32)
        q /= tl.sqrt(tl.sum(q * q, 0) + 1.0e-6)
        tl.store(dst + t * H * 64, tl.sum(state * (q * (128.0**-0.5))[None, :], 1))


def gdp_step(qkv, gates, a_log, dt_bias, state, slots, output, accepted) -> None:
    heads, bv = a_log.numel(), 4
    assert qkv.shape[0] in ROWS and slots.shape[0] == 1 and slots.stride(-1) == 1
    _gdp_step[(heads * (64 // bv),)](
        qkv,
        gates,
        a_log,
        dt_bias,
        state,
        slots,
        output,
        accepted,
        hidden(),
        qkv.stride(0),
        gates.stride(0),
        state.stride(0),
        H=heads,
        BV=bv,
        ROWS=qkv.shape[0],
        num_warps=1,
        waves_per_eu=2,
    )


@triton.jit
def _mask_siblings(Scores, SeqLen, Hidden):
    """Before top-k, hide the `hidden` keys before the last row's own."""
    hide = tl.load(Hidden)
    own = Scores + tl.load(SeqLen) - 1
    if hide >= 1:
        tl.store(own - 1, -float("inf"))
    if hide == 2:
        tl.store(own - 2, -float("inf"))


@triton.jit
def _drop_siblings(Indices, SeqLen, Hidden, K: tl.constexpr):
    """Stable top-k lists every key of a short row without reading its score."""
    hide = tl.load(Hidden)
    if hide == 0:
        return
    own = tl.load(SeqLen) - 1
    ptr = Indices + tl.arange(0, K)
    idx = tl.load(ptr)
    tl.store(ptr, -1, (idx >= own - hide) & (idx < own))


def mask_siblings(scores: torch.Tensor, seq_lens: torch.Tensor) -> None:
    rows = scores.shape[0]
    last = seq_lens.reshape(-1)[rows - 1 :]
    _mask_siblings[(1,)](scores[rows - 1], last, hidden(), num_warps=1)


def drop_siblings(topk: torch.Tensor, seq_lens: torch.Tensor) -> None:
    rows, k = topk.shape
    last = seq_lens.reshape(-1)[rows - 1 :]
    _drop_siblings[(1,)](topk[rows - 1], last, hidden(), K=k, num_warps=2)


@triton.jit(do_not_specialize=["parent"])
def _extend(Sampled, NumSampled, NumRejected, RunnerUp, Next, Place, parent):
    """The released verifier ended at row `parent` and the target picked the
    runner-up there: add its row's token. `Place` is where that row belongs."""
    hit = (tl.load(NumSampled) == parent + 1) & (
        tl.load(Sampled + parent) == tl.load(RunnerUp)
    )
    if hit:
        tl.store(Sampled + parent + 1, tl.load(Next))
        tl.store(NumSampled, parent + 2)
        tl.store(NumRejected, tl.load(NumRejected) - 1)
    tl.store(Place, tl.where(hit, parent + 1, -1))


@triton.jit(do_not_specialize=["src"])
def _commit_rows(Place, Table, src, BLOCK: tl.constexpr):
    """Copy row `src` to row `Place` in every table entry: base, bytes per page,
    bytes per row, rows per page, words to copy, and the slot of each row."""
    place = tl.load(Place)
    if place < 0:
        return
    entry = Table + tl.program_id(0) * 6
    base = tl.load(entry)
    page_bytes = tl.load(entry + 1)
    row_bytes = tl.load(entry + 2)
    page = tl.load(entry + 3)
    words = tl.load(entry + 4)
    slots = tl.load(entry + 5).to(tl.pointer_type(tl.int64))
    a = tl.load(slots + src)
    b = tl.load(slots + place)
    a = base + a // page * page_bytes + a % page * row_bytes
    b = base + b // page * page_bytes + b % page * row_bytes
    a = a.to(tl.pointer_type(tl.int32))
    b = b.to(tl.pointer_type(tl.int32))
    for start in range(0, words, BLOCK):
        at = start + tl.arange(0, BLOCK)
        tl.store(b + at, tl.load(a + at, at < words), at < words)


@triton.jit(do_not_specialize=["src"])
def _commit_states(Place, Layers, src, WORDS: tl.constexpr, LOG: tl.constexpr):
    """The same for the GDP layers. The conv inputs are columns 2 + row of the first
    slot, WORDS 32-bit words each. The recurrent state has one slot per row, or with
    LOG a table of the rows to replay (see rdna_gdp_statelog), which gets `src`.
    Table entry: conv, its words per slot, state or table, its words per slot, slots.
    Program (part, layer)."""
    place = tl.load(Place)
    if place < 0:
        return
    part = tl.program_id(0)
    at = part * 1024 + tl.arange(0, 1024)
    layer = Layers + tl.program_id(1) * 5
    conv = tl.load(layer).to(tl.pointer_type(tl.int32))
    state = tl.load(layer + 2).to(tl.pointer_type(tl.int32))
    stride = tl.load(layer + 3)
    slots = tl.load(layer + 4).to(tl.pointer_type(tl.int32))
    first = tl.load(slots)
    if LOG:
        if part == 0:
            mode = state + first * stride + at
            swap = ((src - 1) ^ (place - 1)) << (2 * place)
            tl.store(mode, tl.load(mode, at < stride, 0) ^ swap, at < stride)
    else:
        a = tl.load(slots + src) * stride
        b = tl.load(slots + place) * stride
        tl.store(state + b + at, tl.load(state + a + at))
    if part * 1024 < WORDS:
        columns = conv + first * tl.load(layer + 1) + 2 * WORDS + at
        mask = at < WORDS
        x = tl.load(columns + src * WORDS, mask, 0)
        tl.store(columns + place * WORDS, x, mask)


def commit_states(place, layers, src: int, words: int, log: bool) -> None:
    parts = triton.cdiv(words, 1024) if log else 24 * 64 * 128 // 1024
    _commit_states[(parts, layers.shape[0])](
        place, layers, src, WORDS=words, LOG=log, num_warps=4
    )


def paged_entry(cache: torch.Tensor, slots: torch.Tensor, offset=0, width=None):
    """[page, row, bytes] cache rows, or a plane at `offset` bytes per page."""
    unit = cache.shape[2] * cache.element_size()
    width = unit if width is None else width
    assert slots.dtype == torch.int64 and slots.stride(0) == 1 and width % 4 == 0
    page_bytes = cache.stride(0) * cache.element_size()
    base = cache.data_ptr() + offset
    return base, page_bytes, width, cache.shape[1], width // 4, slots.data_ptr()
