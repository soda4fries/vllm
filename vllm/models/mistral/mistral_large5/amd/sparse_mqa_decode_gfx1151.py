# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1151 decode twin of the Triton sparse MQA kernel (bit-identical).

It keeps the incumbent `_sparse_mqa` arithmetic of `sparse_mqa_triton.py`:
the same split choice and boundaries, 16-key online-softmax blocks, 32-column
K tiles in the same order, the same conversions and the incumbent merge kernel.
It unrolls the K tiles, software-pipelines the key-block loop and launches more
waves per split, which hides the gather latency that bounds decode on gfx1151.
"""

import torch

from vllm.models.mistral.mistral_large5.amd.sparse_mqa_fp8_cache import (
    FP8_ROW_BYTES,
    HEAD_SIZE,
)
from vllm.models.mistral.mistral_large5.amd.sparse_mqa_triton import (
    _BLOCK_H,
    _D,
    _LN2,
    _merge_splits,
    _read_half,
)
from vllm.triton_utils import LOG2E, tl, triton
from vllm.utils.platform_utils import num_compute_units

# Fixed launch configuration per KV dtype (FP8?): (waves per split, stages).
_LAUNCH = {True: (8, 2), False: (4, 2)}
_MAX_TOKENS = 4


@triton.jit
def _sparse_mqa_pipelined(
    q,
    cache,
    scale_ptr,
    indices,
    counts,
    out,
    max_out,
    lse_out,
    q_token_stride,
    q_head_stride,
    row_stride,
    index_stride,
    num_rows,
    num_heads,
    topk,
    scale_log2,
    FP8: tl.constexpr,
    HAS_COUNTS: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TILE: tl.constexpr,
    STAGES: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    split = tl.program_id(2)
    head_mask = heads < num_heads
    cols = tl.arange(0, _D)
    q_rows = q + token * q_token_stride + heads[:, None] * q_head_stride
    max_logit = tl.full((BLOCK_H,), -float("inf"), tl.float32)
    total = tl.full((BLOCK_H,), 0, tl.float32)
    acc = tl.full((BLOCK_H, _D), 0, tl.float32)
    chunk = tl.cdiv(topk, SPLITS * BLOCK_N) * BLOCK_N
    lo = split * chunk
    hi = tl.minimum(lo + chunk, topk)
    if HAS_COUNTS:
        hi = tl.minimum(hi, tl.load(counts + token))
    for pos in tl.range(lo, hi, BLOCK_N, num_stages=STAGES):
        offs = pos + tl.arange(0, BLOCK_N)
        rows = tl.load(indices + token * index_stride + offs, offs < hi, -1)
        valid = (rows >= 0) & (rows < num_rows)
        row = rows.to(tl.int64) * row_stride
        dot = tl.zeros((BLOCK_H, BLOCK_N), tl.float32)
        for start in tl.static_range(0, _D, TILE):
            d = start + tl.arange(0, TILE)
            query = tl.load(q_rows + d[None, :], head_mask[:, None], 0)
            k = _read_half(cache, scale_ptr, row, d, valid, False, FP8, False, FP8)
            dot = tl.dot(query, tl.trans(k), dot)
        logits = dot * scale_log2
        mask = head_mask[:, None] & valid[None, :]
        logits = tl.where(mask, logits, -float("inf"))
        next_max = tl.maximum(max_logit, tl.max(logits, 1))
        safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        rescale = tl.exp2(max_logit - safe_max)
        probs = tl.where(mask, tl.exp2(logits - safe_max[:, None]), 0.0)
        v = _read_half(cache, scale_ptr, row, cols, valid, True, FP8, False, FP8)
        acc = acc * rescale[:, None] + tl.dot(probs.to(tl.bfloat16), v)
        total = total * rescale + tl.sum(probs, 1)
        max_logit = next_max

    nonempty = total > 0
    denom = tl.where(nonempty, total, 1.0)
    norm = acc / denom[:, None]
    lse = (max_logit + tl.log2(denom)) * _LN2
    max_logit *= _LN2
    scalar_dst = (token * num_heads + heads) * SPLITS + split
    tl.store(out + scalar_dst[:, None] * _D + cols[None, :], norm, head_mask[:, None])
    tl.store(lse_out + scalar_dst, lse, head_mask)
    tl.store(max_out + scalar_dst, max_logit, head_mask)


def _incumbent_splits(tokens: int, topk: int, fp8: bool, device: torch.device) -> int:
    # sparse_mqa_triton._run_sparse_mqa on gfx1151 with one head group.
    target = num_compute_units(device.index) * (4 if fp8 else 1) // tokens
    target = min(target, topk // 128)
    return max(s for s in (1, 2, 4, 8, 16) if s <= max(target, 1))


def gfx1151_sparse_mqa_decode(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
    *,
    fp8: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Bit-identical twin of triton_sparse_mqa{_fp8}_fwd for 1-4 decode rows.

    Returns None outside the checked domain; the caller then runs the incumbent.
    """
    tokens, heads = q.shape[:2]
    if (
        attn_sink is not None
        or not 1 <= tokens <= _MAX_TOKENS
        or heads > _BLOCK_H
        or q.dtype != torch.bfloat16
        or q.shape[-1] != HEAD_SIZE
        or q.stride(-1) != 1
        or kv.stride(-1) != 1
        or kv.shape[1:] != (1, FP8_ROW_BYTES if fp8 else 2 * HEAD_SIZE)
        or kv.dtype != (torch.uint8 if fp8 else torch.bfloat16)
        or indices.shape[:2] != (tokens, 1)
        or indices.stride(-1) != 1
        or (topk_length is not None and topk_length.shape != (tokens,))
        or (topk_length is not None and not topk_length.is_contiguous())
        or (out is not None and (out.shape != q.shape or out.stride(-1) != 1))
    ):
        return None
    topk = indices.shape[-1]
    if num_splits is None:
        num_splits = _incumbent_splits(tokens, topk, fp8, q.device)
    if num_splits == 1:
        return None
    if out is None:
        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    max_logits = torch.empty((tokens, heads), dtype=torch.float32, device=q.device)
    lse = torch.empty_like(max_logits)
    mid = torch.empty(
        (tokens, heads, num_splits, HEAD_SIZE), dtype=torch.float32, device=q.device
    )
    mid_lse = torch.empty(
        (tokens, heads, num_splits), dtype=torch.float32, device=q.device
    )
    mid_max = torch.empty_like(mid_lse)
    warps, stages = _LAUNCH[fp8]
    _sparse_mqa_pipelined[(tokens, 1, num_splits)](
        q,
        kv,
        kv,
        indices,
        topk_length,
        mid,
        mid_max,
        mid_lse,
        q.stride(0),
        q.stride(1),
        kv.stride(0),
        indices.stride(0),
        kv.shape[0],
        heads,
        topk,
        sm_scale * LOG2E,
        FP8=fp8,
        HAS_COUNTS=topk_length is not None,
        SPLITS=num_splits,
        BLOCK_H=_BLOCK_H,
        BLOCK_N=16,
        TILE=32,
        STAGES=stages,
        num_warps=warps,
        num_stages=1,
        matrix_instr_nonkdim=16,
    )
    _merge_splits[(tokens, heads)](
        mid,
        mid_max,
        mid_lse,
        out,
        max_logits,
        lse,
        heads,
        out.stride(0),
        out.stride(1),
        SPLITS=num_splits,
        num_warps=4,
    )
    return out, max_logits, lse
