# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm sparse attention over selected BF16 or E4M3 [K | V] rows."""

import torch

from vllm.models.mistral.mistral5.amd.sparse_mqa_fp8_cache import (
    FP8_ROW_BYTES,
    GROUP_SIZE,
    HEAD_SIZE,
)
from vllm.platforms import current_platform
from vllm.triton_utils import LOG2E, LOGE2, tl, triton
from vllm.utils.platform_utils import num_compute_units

_BLOCK_H = 16
_BLOCK_N = 32
# gfx1151 FP8 caches: 16-key blocks, a QK dot in 32-wide head tiles, integer E4M3
# decode, and up to 4 tokens on the software-pipelined decode kernel.
_ON_GFX1151 = False
if current_platform.is_rocm():
    from vllm.platforms.rocm import on_gfx1151

    _ON_GFX1151 = on_gfx1151()
_GFX1151_BLOCK_N = 16
_GFX1151_TILE = 32
_GFX1151_DECODE_TOKENS = 4
_D = tl.constexpr(HEAD_SIZE)
_GROUP = tl.constexpr(GROUP_SIZE)
_LN2 = tl.constexpr(LOGE2)


@triton.jit
def _e4m3_to_float(q):
    # Align E4M3's mantissa and sign in FP16. Correcting the exponent bias
    # after widening also handles E4M3 subnormals.
    b = q.to(tl.uint16)
    bits = ((b & 127) << 7) | ((b & 128) << 8)
    f = bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * 256.0
    return tl.where((b & 127) == 127, float("nan"), f)


@triton.jit
def _read_half(
    cache,
    scale_ptr,
    row,
    cols,
    valid,
    V: tl.constexpr,
    FP8: tl.constexpr,
    INT_E4M3: tl.constexpr = False,
):
    part = _D if V else 0
    addr = cache + row[:, None] + part + cols[None, :]
    if FP8:
        q = tl.load(addr, valid[:, None], 0)
        if INT_E4M3:
            x = _e4m3_to_float(q)
        else:
            x = q.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        scale = tl.load(
            scale_ptr.to(tl.pointer_type(tl.float32))
            + row[:, None] // 4
            + (2 * _D) // 4
            + (part + cols[None, :]) // _GROUP,
            valid[:, None],
            0.0,
        )
        result = (x * scale).to(tl.bfloat16)
    else:
        result = tl.load(addr, valid[:, None], 0)
    return result


@triton.jit
def _sparse_mqa(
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
    out_token_stride,
    out_head_stride,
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
):
    token = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    split = tl.program_id(2)
    head_mask = heads < num_heads
    cols = tl.arange(0, _D)
    q_rows = q + token * q_token_stride + heads[:, None] * q_head_stride
    if not TILE:
        query = tl.load(q_rows + cols[None, :], head_mask[:, None], 0)
    max_logit = tl.full((BLOCK_H,), -float("inf"), tl.float32)
    total = tl.full((BLOCK_H,), 0, tl.float32)
    acc = tl.full((BLOCK_H, _D), 0, tl.float32)
    chunk = tl.cdiv(topk, SPLITS * BLOCK_N) * BLOCK_N
    lo = split * chunk
    hi = tl.minimum(lo + chunk, topk)
    if HAS_COUNTS:
        hi = tl.minimum(hi, tl.load(counts + token))
    for pos in range(lo, hi, BLOCK_N):
        offs = pos + tl.arange(0, BLOCK_N)
        rows = tl.load(indices + token * index_stride + offs, offs < hi, -1)
        valid = (rows >= 0) & (rows < num_rows)
        row = rows.to(tl.int64) * row_stride
        if TILE:
            # Tile the head dimension to bound register pressure on wave32.
            dot = tl.zeros((BLOCK_H, BLOCK_N), tl.float32)
            for start in range(0, _D, TILE):
                d = start + tl.arange(0, TILE)
                query = tl.load(q_rows + d[None, :], head_mask[:, None], 0)
                k = _read_half(cache, scale_ptr, row, d, valid, False, FP8, True)
                dot = tl.dot(query, tl.trans(k), dot)
            logits = dot * scale_log2
        else:
            k = _read_half(cache, scale_ptr, row, cols, valid, False, FP8)
            logits = tl.dot(query, tl.trans(k)) * scale_log2
        mask = head_mask[:, None] & valid[None, :]
        logits = tl.where(mask, logits, -float("inf"))
        next_max = tl.maximum(max_logit, tl.max(logits, 1))
        safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        rescale = tl.exp2(max_logit - safe_max)
        probs = tl.where(mask, tl.exp2(logits - safe_max[:, None]), 0.0)
        v = _read_half(cache, scale_ptr, row, cols, valid, True, FP8, TILE != 0)
        acc = acc * rescale[:, None] + tl.dot(probs.to(tl.bfloat16), v)
        total = total * rescale + tl.sum(probs, 1)
        max_logit = next_max

    nonempty = total > 0
    denom = tl.where(nonempty, total, 1.0)
    norm = acc / denom[:, None]
    lse = (max_logit + tl.log2(denom)) * _LN2
    max_logit *= _LN2
    if SPLITS == 1:
        dst = token * out_token_stride + heads[:, None] * out_head_stride
        lse = tl.where(nonempty, lse, float("inf"))
        scalar_dst = token * num_heads + heads
    else:
        scalar_dst = (token * num_heads + heads) * SPLITS + split
        dst = scalar_dst[:, None] * _D
    tl.store(out + dst + cols[None, :], norm, head_mask[:, None])
    tl.store(lse_out + scalar_dst, lse, head_mask)
    tl.store(max_out + scalar_dst, max_logit, head_mask)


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
    out_token_stride,
    out_head_stride,
    num_rows,
    num_heads,
    topk,
    scale_log2,
    HAS_COUNTS: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TILE: tl.constexpr,
    STAGES: tl.constexpr,
):
    """`_sparse_mqa` for FP8 rows and several splits, with the head tiles
    unrolled and the key-block loop software-pipelined."""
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
            k = _read_half(cache, scale_ptr, row, d, valid, False, True, True)
            dot = tl.dot(query, tl.trans(k), dot)
        logits = dot * scale_log2
        mask = head_mask[:, None] & valid[None, :]
        logits = tl.where(mask, logits, -float("inf"))
        next_max = tl.maximum(max_logit, tl.max(logits, 1))
        safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        rescale = tl.exp2(max_logit - safe_max)
        probs = tl.where(mask, tl.exp2(logits - safe_max[:, None]), 0.0)
        v = _read_half(cache, scale_ptr, row, cols, valid, True, True, True)
        acc = acc * rescale[:, None] + tl.dot(probs.to(tl.bfloat16), v)
        total = total * rescale + tl.sum(probs, 1)
        max_logit = next_max

    denom = tl.where(total > 0, total, 1.0)
    lse = (max_logit + tl.log2(denom)) * _LN2
    scalar_dst = (token * num_heads + heads) * SPLITS + split
    tl.store(
        out + scalar_dst[:, None] * _D + cols[None, :],
        acc / denom[:, None],
        head_mask[:, None],
    )
    tl.store(lse_out + scalar_dst, lse, head_mask)
    tl.store(max_out + scalar_dst, max_logit * _LN2, head_mask)


@triton.jit
def _merge_splits(
    mid,
    mid_max,
    mid_lse,
    out,
    max_out,
    lse_out,
    num_heads,
    out_token_stride,
    out_head_stride,
    SPLITS: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    row = token * num_heads + head
    splits = tl.arange(0, SPLITS)
    cols = tl.arange(0, _D)
    src = row * SPLITS + splits
    lse = tl.load(mid_lse + src)
    max_lse = tl.max(lse, 0)
    valid = max_lse != -float("inf")
    weights = tl.exp(lse - tl.where(valid, max_lse, 0.0))
    total = tl.sum(weights, 0)
    partial = tl.load(mid + src[:, None] * _D + cols[None, :])
    val = tl.sum(partial * weights[:, None], 0) / tl.where(valid, total, 1.0)
    tl.store(out + token * out_token_stride + head * out_head_stride + cols, val)
    tl.store(max_out + row, tl.max(tl.load(mid_max + src), 0))
    tl.store(lse_out + row, tl.where(valid, max_lse + tl.log(total), float("inf")))


def _run_sparse_mqa(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None,
    topk_length: torch.Tensor | None,
    out: torch.Tensor | None,
    num_splits: int | None,
    *,
    fp8: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if attn_sink is not None:
        raise NotImplementedError("AMD sparse MQA does not support attention sinks")
    assert q.ndim == 3 and q.dtype == torch.bfloat16 and q.shape[-1] == HEAD_SIZE
    assert q.stride(-1) == 1
    tokens, heads, _ = q.shape
    assert kv.shape[1:] == (1, FP8_ROW_BYTES if fp8 else 2 * HEAD_SIZE)
    assert kv.dtype == (torch.uint8 if fp8 else torch.bfloat16) and kv.stride(-1) == 1
    assert indices.shape[:2] == (tokens, 1) and indices.stride(-1) == 1
    if topk_length is not None:
        assert topk_length.shape == (tokens,) and topk_length.is_contiguous()
    if out is None:
        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    assert out.shape == q.shape and out.stride(-1) == 1
    max_logits = torch.empty((tokens, heads), dtype=torch.float32, device=q.device)
    lse = torch.empty_like(max_logits)
    if tokens == 0:
        return out, max_logits, lse
    topk = indices.shape[-1]
    groups = triton.cdiv(heads, _BLOCK_H)
    gfx1151_fp8 = _ON_GFX1151 and fp8
    if num_splits is None:
        # Increase parallelism for few query rows; keep prefill scratch bounded.
        # Small wave32 workgroups need several resident splits per CU.
        units = num_compute_units(q.device.index) * (4 if gfx1151_fp8 else 1)
        target = min(units // (tokens * groups), topk // 128)
        num_splits = max(s for s in (1, 2, 4, 8, 16) if s <= max(target, 1))
    assert num_splits in (1, 2, 4, 8, 16)
    dst, dst_max, dst_lse = out, max_logits, lse
    if num_splits > 1:
        dst = torch.empty(
            (tokens, heads, num_splits, HEAD_SIZE), dtype=torch.float32, device=q.device
        )
        dst_lse = torch.empty(
            (tokens, heads, num_splits), dtype=torch.float32, device=q.device
        )
        dst_max = torch.empty_like(dst_lse)
    args = (
        q,
        kv,
        kv,
        indices,
        topk_length,
        dst,
        dst_max,
        dst_lse,
        q.stride(0),
        q.stride(1),
        kv.stride(0),
        indices.stride(0),
        out.stride(0),
        out.stride(1),
        kv.shape[0],
        heads,
        topk,
        sm_scale * LOG2E,
    )
    if gfx1151_fp8 and tokens <= _GFX1151_DECODE_TOKENS and num_splits > 1:
        # The same arithmetic and order as `_sparse_mqa` below.
        _sparse_mqa_pipelined[(tokens, groups, num_splits)](
            *args,
            HAS_COUNTS=topk_length is not None,
            SPLITS=num_splits,
            BLOCK_H=_BLOCK_H,
            BLOCK_N=_GFX1151_BLOCK_N,
            TILE=_GFX1151_TILE,
            STAGES=2,
            num_warps=8,
            num_stages=1,
            matrix_instr_nonkdim=16,
        )
    else:
        _sparse_mqa[(tokens, groups, num_splits)](
            *args,
            FP8=fp8,
            HAS_COUNTS=topk_length is not None,
            SPLITS=num_splits,
            BLOCK_H=_BLOCK_H,
            BLOCK_N=_GFX1151_BLOCK_N if gfx1151_fp8 else _BLOCK_N,
            TILE=_GFX1151_TILE if gfx1151_fp8 else 0,
            num_warps=(4 if tokens <= 4 else 2) if gfx1151_fp8 else 4,
            num_stages=1,
            matrix_instr_nonkdim=16,
        )
    if num_splits > 1:
        _merge_splits[(tokens, heads)](
            dst,
            dst_max,
            dst_lse,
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


def triton_sparse_mqa_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _run_sparse_mqa(
        q, kv, indices, sm_scale, attn_sink, topk_length, out, num_splits, fp8=False
    )


def triton_sparse_mqa_fp8_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _run_sparse_mqa(
        q, kv, indices, sm_scale, attn_sink, topk_length, out, num_splits, fp8=True
    )
