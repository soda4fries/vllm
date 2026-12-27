# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1151 dynamic four-row draft tree for one greedy request (experimental).

A verify window holds [a, d0, d1, x]. `x` is draft 3 (mode 0), the runner-up of
draft 1 (mode 1, parent row 0) or the runner-up of draft 2 (mode 2, parent row
1). Row 3 keeps its own physical slot everywhere. The kernels read `state`, so
one captured graph serves every mode:

    state[0]  mode of the window about to run
    state[1]  1 if the last window accepted its runner-up: the recurrent state
              is then in slot 3 and the newest convolution input in column 5

With both zero, every kernel here equals its released counterpart bit for bit.
"""

import functools

import torch

from vllm import envs
from vllm.config import VllmConfig
from vllm.third_party.flash_linear_attention.ops.op import exp
from vllm.triton_utils import tl, tldevice, triton

ROWS = 4


def enabled(vllm_config: VllmConfig) -> bool:
    """Whether this engine can run tree windows. Requests are checked later."""
    from vllm.models.mistral.mistral_large5.amd.rdna_decode import GFX1151

    spec = vllm_config.speculative_config
    if not (envs.VLLM_ROCM_ML5_GFX1151_TREE4 and GFX1151 and spec is not None):
        return False
    # A tree can resume from slot 3. The state log reuses speculative slots
    # for deltas and can replay only the accepted prefix of a linear chain.
    if envs.VLLM_ROCM_ML5_GFX1151_GDP_STATELOG:
        raise ValueError("TREE4 and GDP_STATELOG require different GDP state layouts")
    parallel = vllm_config.parallel_config
    if (
        spec.method != "mtp"
        or spec.num_speculative_tokens != ROWS - 1
        or spec.draft_sample_method == "probabilistic"
        or spec.enable_adaptive_verification
        or spec.uses_dynamic_speculative_decoding()
        or parallel.world_size_across_dp != 1
        or vllm_config.lora_config is not None
        or vllm_config.cache_config.enable_prefix_caching
        or vllm_config.cache_config.cache_dtype != "fp8_ds_mla"
        or not envs.VLLM_MISTRAL_GFX1151_DRAFT_VOCAB
    ):
        raise ValueError(
            "VLLM_ROCM_ML5_GFX1151_TREE4 needs TP1 greedy MTP3 with the compact "
            "draft vocabulary, FP8 KV and no prefix cache or LoRA"
        )
    return True


@functools.cache
def window_state() -> torch.Tensor:
    return torch.zeros(2, dtype=torch.int32, device="cuda")


def layer_state(vllm_config: VllmConfig) -> torch.Tensor | None:
    """The tree state for a target layer, None for draft layers or when off."""
    model_type = getattr(vllm_config.model_config.hf_text_config, "model_type", None)
    if model_type == "mistral_large5_mtp" or not enabled(vllm_config):
        return None
    return window_state()


@triton.jit
def _conv_window(
    X,
    W,
    State,
    Slots,
    Accepted,
    Tree,
    Out,
    stride_x,
    stride_w,
    stride_slot,
    stride_dim,
    stride_tok,
    stride_out,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """causal_conv1d_update for one four-row window of width-4 filters."""
    slot = tl.load(Slots).to(tl.int64)
    if slot == 0:
        return
    feats = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = feats < DIM
    base = State + slot * stride_slot + feats * stride_dim
    first = tl.load(Accepted) - 1
    newest = tl.where(tl.load(Tree + 1) > 0, 5, first + 2)
    c0 = tl.load(base + first * stride_tok, mask, 0.0)
    c1 = tl.load(base + (first + 1) * stride_tok, mask, 0.0)
    c2 = tl.load(base + newest * stride_tok, mask, 0.0)
    w = W + feats * stride_w
    w0 = tl.load(w, mask, 0.0)
    w1 = tl.load(w + 1, mask, 0.0)
    w2 = tl.load(w + 2, mask, 0.0)
    w3 = tl.load(w + 3, mask, 0.0)
    x0 = tl.load(X + feats, mask, 0.0)
    x1 = tl.load(X + stride_x + feats, mask, 0.0)
    x2 = tl.load(X + 2 * stride_x + feats, mask, 0.0)
    x3 = tl.load(X + 3 * stride_x + feats, mask, 0.0)
    tl.debug_barrier()
    tl.store(base, c1, mask)
    tl.store(base + stride_tok, c2, mask)
    tl.store(base + 2 * stride_tok, x0, mask)
    tl.store(base + 3 * stride_tok, x1, mask)
    tl.store(base + 4 * stride_tok, x2, mask)
    tl.store(base + 5 * stride_tok, x3, mask)

    mode = tl.load(Tree)
    # The three inputs before row 3: after row 2, row 0 or row 1.
    h0 = tl.where(mode == 0, x0, tl.where(mode == 1, c1, c2))
    h1 = tl.where(mode == 0, x1, tl.where(mode == 1, c2, x0))
    h2 = tl.where(mode == 0, x2, tl.where(mode == 1, x0, x1))
    _conv_row(Out + feats, c0, c1, c2, x0, w0, w1, w2, w3, mask)
    _conv_row(Out + stride_out + feats, c1, c2, x0, x1, w0, w1, w2, w3, mask)
    _conv_row(Out + 2 * stride_out + feats, c2, x0, x1, x2, w0, w1, w2, w3, mask)
    _conv_row(Out + 3 * stride_out + feats, h0, h1, h2, x3, w0, w1, w2, w3, mask)


@triton.jit
def _conv_row(out, a, b, c, d, w0, w1, w2, w3, mask):
    acc = tl.zeros(a.shape, tl.float32)
    acc += a * w0
    acc += b * w1
    acc += c * w2
    acc += d * w3
    acc = acc / (1 + tl.exp(-acc))
    tl.store(out, acc, mask)


def conv_window(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    slots: torch.Tensor,
    accepted: torch.Tensor,
    tree: torch.Tensor,
) -> torch.Tensor:
    """conv_state is [slot, channel, 6]."""
    rows, dim = x.shape
    assert rows == ROWS and weight.shape == (dim, 4) and conv_state.shape[2] == 6
    assert x.stride(1) == weight.stride(1) == 1
    out = torch.empty_like(x)
    block = 256
    _conv_window[(triton.cdiv(dim, block),)](
        x,
        weight,
        conv_state,
        slots,
        accepted,
        tree,
        out,
        x.stride(0),
        weight.stride(0),
        *conv_state.stride(),
        out.stride(0),
        DIM=dim,
        BLOCK=block,
        num_warps=2,
    )
    return out


@triton.jit
def _mask_siblings(Scores, SeqLen, Tree):
    """Hide the drafts after row 3's parent from row 3 before top-k."""
    mode = tl.load(Tree)
    if mode == 0:
        return
    end = tl.load(SeqLen)
    tl.store(Scores + end - 2, -float("inf"))
    if mode == 1:
        tl.store(Scores + end - 3, -float("inf"))


@triton.jit
def _drop_siblings(Indices, SeqLen, Tree, K: tl.constexpr):
    """Stable top-k lists every key of a short row without reading its score."""
    mode = tl.load(Tree)
    if mode == 0:
        return
    end = tl.load(SeqLen)
    ptr = Indices + tl.arange(0, K)
    idx = tl.load(ptr)
    hidden = (idx == end - 2) | ((mode == 1) & (idx == end - 3))
    tl.store(ptr, -1, hidden)


def is_window(md) -> bool:
    """Indexer metadata of one request with four decode rows."""
    return (
        md.num_prefills == 0
        and md.num_decode_tokens == ROWS
        and md.decode is not None
        and not md.decode.requires_padding
        and (md.num_decodes == 1 or md.decode.seq_lens.numel() == ROWS)
    )


def indexer_topk(
    q: torch.Tensor,
    cache: torch.Tensor,
    weights: torch.Tensor,
    md,
    topk: torch.Tensor,
    max_model_len: int,
    tree: torch.Tensor,
) -> None:
    """The released decode indexer with row 3's siblings left out."""
    from vllm.v1.attention.ops.flydsl_kernels import rdna_stable_topk
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        rocm_fp8_paged_mqa_logits_triton,
    )

    decode = md.decode
    batch = decode.seq_lens.shape[0]
    q = q[:ROWS].reshape(batch, -1, *q.shape[1:])
    scores = rocm_fp8_paged_mqa_logits_triton(
        q,
        cache.unsqueeze(-2),
        weights[:ROWS],
        decode.seq_lens,
        decode.block_table,
        max_model_len,
    )
    end = decode.seq_lens.reshape(-1)[-1:]
    _mask_siblings[(1,)](scores[ROWS - 1], end, tree, num_warps=1)
    k = topk.shape[1]
    topk = topk[:ROWS]
    rdna_stable_topk.top_k_per_row_decode(
        scores, q.shape[1], decode.seq_lens, topk, ROWS, *scores.stride(), k
    )
    _drop_siblings[(1,)](topk[ROWS - 1], end, tree, K=k, num_warps=2)


@triton.jit
def _top2_partial(X, Values, Index, N: tl.constexpr, BLOCK: tl.constexpr):
    part = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    col = part * BLOCK + cols
    value = tl.load(X + col, col < N, -float("inf")).to(tl.float32)
    value = tl.where(value != value, -float("inf"), value)
    first = tl.argmax(value, axis=0)
    top = tl.max(value, axis=0)
    rest = tl.where(cols == first, -float("inf"), value)
    second = tl.argmax(rest, axis=0)
    tl.store(Values + part * 3, top)
    tl.store(Values + part * 3 + 1, tl.max(rest, axis=0))
    tl.store(Values + part * 3 + 2, tl.sum(tl.exp(value - top), axis=0))
    tl.store(Index + part * 2, part * BLOCK + first)
    tl.store(Index + part * 2 + 1, part * BLOCK + second)


@triton.jit
def _top2_finish(
    Values,
    Index,
    Vocab,
    Step,
    Out,
    Runner,
    LogP,
    Tree,
    HostMode,
    Draft3,
    pass_tokens,
    SPLITS: tl.constexpr,
):
    """The two best draft IDs, their log-probabilities and, after draft 2, the
    row-4 mode. Ties keep the first ID, as in greedy_argmax."""
    part = tl.arange(0, SPLITS)
    top = tl.load(Values + part * 3)
    second = tl.load(Values + part * 3 + 1)
    p = tl.argmax(top, axis=0)
    best = tl.max(top, axis=0)
    rest = tl.where(part == p, second, top)
    q = tl.argmax(rest, axis=0)
    total = tl.log(tl.sum(tl.exp(top - best) * tl.load(Values + part * 3 + 2), 0))
    lp = -total
    lq = tl.max(rest, axis=0) - best - total
    runner = tl.load(Vocab + tl.load(Index + q * 2 + (q == p).to(tl.int32)))
    tl.store(Out, tl.load(Vocab + tl.load(Index + p * 2)))
    step = tl.load(Step)
    tl.store(Runner + step, runner)
    tl.store(LogP + step * 2, lp)
    tl.store(LogP + step * 2 + 1, lq)
    if step == 1:
        p0 = tl.load(LogP)
        q0 = tl.load(LogP + 1)
        # Chance that each row-4 choice adds a token over [a, d0, d1]: logistic
        # fits on 26 archived trajectories. A third draft pass costs
        # `pass_tokens` at the current rate.
        chain = -0.9221 + 1.3379 * p0 + 1.5051 * lp - 0.0690 * q0 - 0.0890 * lq
        first = -0.1414 + 0.2841 * p0 - 0.2755 * lp + 0.7899 * q0 - 0.0452 * lq
        after = 0.1107 + 0.9783 * p0 + 0.4514 * lp - 0.0104 * q0 + 0.8085 * lq
        chain = tl.sigmoid(chain) - pass_tokens
        first = tl.sigmoid(first)
        after = tl.sigmoid(after)
        mode = tl.where(first >= after, 1, 2)
        mode = tl.where(chain >= tl.maximum(first, after), 0, mode)
        tl.store(Tree, mode)
        tl.store(HostMode, mode)
        tl.store(Draft3, tl.where(mode == 2, runner, tl.load(Runner)))


@triton.jit
def _accept(Target, Inputs, Tree, Sampled, NumSampled, NumRejected, Commit):
    mode = tl.load(Tree)
    t0, t1, t2 = tl.load(Target), tl.load(Target + 1), tl.load(Target + 2)
    t3 = tl.load(Target + 3)
    x = tl.load(Inputs + 3).to(tl.int64)
    ok0 = t0 == tl.load(Inputs + 1).to(tl.int64)
    ok1 = ok0 & (t1 == tl.load(Inputs + 2).to(tl.int64))
    ok2 = ok1 & (t2 == x) & (mode == 0)
    n = 1 + ok0.to(tl.int32) + ok1.to(tl.int32) + ok2.to(tl.int32)
    parent = tl.where(mode == 1, t0, t1)
    hit = (mode > 0) & (n == mode) & (parent == x)
    tl.store(Sampled, t0)
    tl.store(Sampled + 1, tl.where(hit & (n == 1), t3, t1))
    tl.store(Sampled + 2, tl.where(hit & (n == 2), t3, t2))
    tl.store(Sampled + 3, t3)
    tl.store(Commit, tl.where(hit, n, -1))
    tl.store(Tree + 1, hit.to(tl.int32))
    n += hit.to(tl.int32)
    tl.store(NumSampled, n)
    tl.store(NumRejected, 4 - n)


def accept(
    target: torch.Tensor,
    input_ids: torch.Tensor,
    tree: torch.Tensor,
    commit: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Follow the window's matching path with the target's greedy tokens."""
    sampled = target.new_empty((1, ROWS))
    num_sampled = tree.new_empty(1)
    num_rejected = tree.new_empty(1)
    assert target.dtype == torch.int64 and target.stride(0) == input_ids.stride(0) == 1
    _accept[(1,)](
        target,
        input_ids,
        tree,
        sampled,
        num_sampled,
        num_rejected,
        commit,
        num_warps=1,
    )
    return sampled, num_sampled, num_rejected


@triton.jit
def _commit_rows(Commit, Table, BLOCK: tl.constexpr):
    row = tl.load(Commit)
    if row < 0:
        return
    entry = Table + tl.program_id(0) * 6
    base = tl.load(entry)
    block_bytes = tl.load(entry + 1)
    row_bytes = tl.load(entry + 2)
    page = tl.load(entry + 3)
    words = tl.load(entry + 4)
    slots = tl.load(entry + 5).to(tl.pointer_type(tl.int64))
    src = tl.load(slots + 3)
    dst = tl.load(slots + row)
    src = base + src // page * block_bytes + src % page * row_bytes
    dst = base + dst // page * block_bytes + dst % page * row_bytes
    src = src.to(tl.pointer_type(tl.int32))
    dst = dst.to(tl.pointer_type(tl.int32))
    for start in range(0, words, BLOCK):
        at = start + tl.arange(0, BLOCK)
        tl.store(dst + at, tl.load(src + at, at < words), at < words)


def paged_entry(cache: torch.Tensor, slots: torch.Tensor, offset=0, width=None):
    """[block, row, bytes] cache rows, or a plane at `offset` bytes per page."""
    page, unit = cache.shape[1], cache.shape[2] * cache.element_size()
    width = unit if width is None else width
    assert slots.dtype == torch.int64 and slots.stride(0) == 1 and width % 4 == 0
    return (
        cache.data_ptr() + offset,
        cache.stride(0) * cache.element_size(),
        width,
        page,
        width // 4,
        slots.data_ptr(),
    )


def commit_rows(commit: torch.Tensor, table: torch.Tensor) -> None:
    """Move an accepted runner-up from row 3 to its place in the sequence."""
    _commit_rows[(table.shape[0],)](commit, table, BLOCK=256, num_warps=2)


def top2_parts(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Values [parts, 3] and rows [parts, 2] of the two best logits of each part:
    best, second and the sum of exp(value - best)."""
    assert logits.shape[0] == 1
    size, block = logits.shape[1], 4096
    parts = triton.cdiv(size, block)
    values = torch.empty((parts, 3), dtype=torch.float32, device=logits.device)
    index = torch.empty((parts, 2), dtype=torch.int32, device=logits.device)
    _top2_partial[(parts,)](logits, values, index, size, block, num_warps=4)
    return values, index


class DraftTop2:
    """Greedy draft picks plus the evidence for row 4."""

    def __init__(self, pass_tokens: float = 0.1) -> None:
        self.runner = torch.zeros(3, dtype=torch.int64, device="cuda")
        self.logp = torch.zeros(6, dtype=torch.float32, device="cuda")
        self.host_mode = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        self.pass_tokens = pass_tokens

    def __call__(
        self,
        parts: tuple[torch.Tensor, torch.Tensor],
        vocab: torch.Tensor,
        step: torch.Tensor,
        draft_tokens: torch.Tensor,
    ) -> torch.Tensor:
        values, index = parts
        splits = values.shape[0]
        assert vocab.dtype == torch.int64 and splits == triton.next_power_of_2(splits)
        out = torch.empty(1, dtype=torch.int64, device=values.device)
        _top2_finish[(1,)](
            values,
            index,
            vocab,
            step,
            out,
            self.runner,
            self.logp,
            window_state(),
            self.host_mode,
            draft_tokens[0, 2:],
            self.pass_tokens,
            splits,
            num_warps=1,
        )
        return out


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
    Tree,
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
        if Tree is not None:
            # See tree4.py: row 3 starts from the state after row `parent`.
            accepted = tl.where(tl.load(Tree + 1) > 0, 3, accepted)
            parent = tl.load(Tree) - 1
        slot = tl.load(slots + accepted * stride_step).to(tl.int64)
        if slot <= 0:
            for t in range(start, start + length):
                tl.store(dst + t * H * 64, 0.0)
            return

    d = tl.arange(0, 128)
    ptr = State + (h * 64 + v[:, None]) * 128 + d[None, :]
    state = tl.load(ptr + slot * stride_state).to(tl.float32)
    if Tree is not None:
        kept = state
    for step in range(length):
        t = start + step
        if Tree is not None:
            state = tl.where((step == 3) & (parent >= 0), kept, state)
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
        if Tree is not None:
            kept = tl.where(step == parent, state, kept)
        if Accepted is not None:
            slot = tl.load(slots + step * stride_step).to(tl.int64)
        if slot > 0:
            tl.store(ptr + slot * stride_state, state)
        q = tl.load(row + h * 128 + d).to(tl.float32)
        q /= tl.sqrt(tl.sum(q * q, 0) + 1.0e-6)
        tl.store(dst + t * H * 64, tl.sum(state * (q * (128.0**-0.5))[None, :], 1))


def gdp_step(qkv, gates, a_log, dt_bias, state, slots, output, starts, accepted, tree):
    """Only the gfx1151 four-row tree window uses this specialization."""
    assert tree is not None and accepted is not None and qkv.shape[0] == ROWS
    heads = a_log.numel()
    bv = 4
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
        tree,
        qkv.size(0),
        qkv.stride(0),
        gates.stride(0),
        state.stride(0),
        slots.stride(0),
        slots.stride(-1),
        heads,
        bv,
        num_warps=1,
        waves_per_eu=2,
    )
