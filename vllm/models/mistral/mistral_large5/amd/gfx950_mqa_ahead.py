# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BF16 sparse MQA of small gfx950 decode batches with every load issued ahead.

sparse_mqa_triton._sparse_mqa walks the 128 keys of a split in four steps, and
each step waits for its indices, then its keys, then its values. No address
depends on a score. So this kernel maps the indices itself and requests all four
steps at once. Four workgroups share a split: each scores all of its keys and
owns 64 value dims. All softmax terms depend on the keys alone, so the
operations and their order match the Triton loop.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels.qkv_front_common import PRELOAD_HINTS
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from flydsl._mlir.dialects import arith
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from vllm.triton_utils import LOG2E, LOGE2

from .gfx950_gdp_fused import _f32_intr, _fma
from .sparse_mqa_fp8_prefill_gfx950 import (
    _as_f32,
    _ballot64,
    _bits_f32,
    _ds_read_tr16_v4bf16,
    _gload_i32,
    _gload_v4i32,
    _gptr,
    _ieee_div_f32,
    _lds_load_f32,
    _lds_ptr,
    _lds_store_v4i32,
    _maxnum_f32,
    _mfma_16x16x32_bf16,
    _permlane16_swap,
    _permlane32_swap,
    _pk_bf16_hw,
    _v4i32_to_bf16x8,
)
from .sparse_mqa_triton import _BLOCK_H, _merge_splits

SPLITS, PARTS, WAVES, STEPS = 16, 4, 4, 4
ROW = 1024  # bytes of a [K | V] cache row
NEG_INF = -(1 << 23)  # as float bits

L_V = 0
L_P = L_V + WAVES * STEPS * 1024
L_MAX = L_P + STEPS * 1024
L_SUM = L_MAX + STEPS * 64
L_LIVE = L_SUM + STEPS * 64
LDS_BYTES = L_LIVE + STEPS * 4


def _swapped(swap, x):
    return [_as_f32(v) for v in swap(_bits_f32(x))]


def _wave_max(x):
    return _maxnum_f32(
        *_swapped(_permlane32_swap, _maxnum_f32(*_swapped(_permlane16_swap, x)))
    )


def _wave_sum(x):
    a, b = _swapped(_permlane32_swap, x)
    a, b = _swapped(_permlane16_swap, a + b)
    return a + b


def _lds_load_v4i32(addr):
    return Vec(fx.ptr_load(_lds_ptr(addr, T.i32, 16), result_type=T.vec(4, T.i32)))


def _v4i32(words):
    return Vec.from_elements(words, fx.Int32)


@functools.cache
def _build(page: int, stride: int):
    @fx.struct
    class Lds:
        raw: fx.Array[fx.Uint8, LDS_BYTES, 16]

    @flyc.kernel(name="ml5_mqa_ahead", known_block_size=[WAVES * 64, 1, 1])
    def kernel(
        q: fx.Int64,
        cache: fx.Int64,
        indices: fx.Int64,
        table: fx.Int64,
        requests: fx.Int64,
        mid: fx.Int64,
        lse: fx.Int64,
        zeros: fx.Int64,
        q_token: fx.Int32,
        q_head: fx.Int32,
        index_stride: fx.Int32,
        table_stride: fx.Int32,
        table_width: fx.Int32,
        heads: fx.Int32,
        scale: fx.Float32,
    ):
        lds = fx.Int32(fx.ptrtoint(fx.SharedAllocator().allocate(Lds).peek().raw.ptr))
        group, tid = fx.Int32(fx.block_idx.x), fx.Int32(fx.thread_idx.x)
        part, split, token = group & 3, (group >> 2) & 15, group >> 6
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.as_ir_value(tid >> 6)))
        lane, head, quad = tid & 63, tid & 15, (tid >> 4) & 3
        neg_inf, zero = _as_f32(fx.Int32(NEG_INF)), fx.Float32(0.0)
        tok64 = fx.Int64(token)

        # Addresses: two keys to score and four value rows per lane.
        keys = indices + (tok64 * index_stride + split * 128) * 4
        mine = [wave * 32 + h * 16 + head for h in range(2)]
        values = [j * 32 + (tid >> 3) for j in range(4)]
        request = _gload_i32(requests + tok64 * 4)
        found = [_gload_i32(keys + fx.Int64(n) * 4) for n in mine + values]
        pages = table + fx.Int64(request) * table_stride * 4
        rows, known = [], []
        for pos in found:
            block = fx.Int32(
                arith.divui(fx.as_ir_value(pos), fx.as_ir_value(fx.Int32(page)))
            )
            ok = (pos >= 0) & (block < table_width)
            start = _gload_i32(pages + fx.Int64(ok.select(block, fx.Int32(0))) * 4)
            rows.append((start, pos - block * page))
            known.append(ok)
        rows = [
            ok.select(cache + (fx.Int64(b) * stride + fx.Int64(at)) * ROW, zeros)
            for (b, at), ok in zip(rows, known)
        ]

        query = (head < heads).select(
            q + (tok64 * q_token + fx.Int64(head * q_head)) * 2, zeros
        )
        words_q = [_gload_v4i32(query + fx.Int64(i * 64 + quad * 16)) for i in range(8)]
        words_k = [
            [_gload_v4i32(row + fx.Int64(i * 64 + quad * 16)) for i in range(8)]
            for row in rows[:2]
        ]
        piece = tid & 7
        words_v = [
            _gload_v4i32(row + fx.Int64(512 + part * 128 + piece * 16))
            for row in rows[2:]
        ]

        # Score this wave's step. The masks hold one bit per key.
        masks = [fx.Int32(_ballot64(ok)) for ok in known[:2]]
        logits = []
        for h in range_constexpr(2):
            acc = Vec.filled(4, zero, fx.Float32)
            for i in range_constexpr(8):
                acc = _mfma_16x16x32_bf16(
                    _v4i32_to_bf16x8(words_k[h][i]), _v4i32_to_bf16x8(words_q[i]), acc
                )
            for i in range_constexpr(4):
                live = ((masks[h] >> (quad * 4 + i)) & 1) != 0
                logits.append(live.select(fx.Float32(acc[i]) * scale, neg_inf))
        best = logits[0]
        for x in logits[1:]:
            best = _maxnum_f32(best, x)
        best = _wave_max(best)
        if quad == 0:
            fx.ptr_store(best, _lds_ptr(lds + L_MAX + wave * 64 + head * 4, T.f32, 4))
        if lane == 0:
            fx.ptr_store(masks[0] & 1, _lds_ptr(lds + L_LIVE + wave * 4, T.i32, 4))
        for j in range_constexpr(4):
            at = (piece >> 1) * 4096 + values[j] * 32 + (piece & 1) * 16
            _lds_store_v4i32(words_v[j], lds + L_V + at)
        fx.barrier()

        # Running maximum over the steps, then this step's probabilities.
        top, own = neg_inf, zero
        rescale, steps = [], []
        for n in range_constexpr(STEPS):
            steps.append(
                fx.Int32(fx.ptr_load(_lds_ptr(lds + L_LIVE + n * 4, T.i32, 4)))
            )
            new = _maxnum_f32(top, _lds_load_f32(lds + L_MAX + n * 64 + head * 4))
            safe = (new == neg_inf).select(zero, new)
            rescale.append(_f32_intr("llvm.amdgcn.exp2.f32", top - safe))
            own = (wave == n).select(safe, own)
            top = new
        p = [_f32_intr("llvm.amdgcn.exp2.f32", x - own) for x in logits]
        total = ((p[0] + p[2]) + (p[4] + p[6])) + ((p[1] + p[3]) + (p[5] + p[7]))
        total = _wave_sum(total)
        if quad == 0:
            fx.ptr_store(total, _lds_ptr(lds + L_SUM + wave * 64 + head * 4, T.f32, 4))
        packed = [_pk_bf16_hw(p[i], p[i + 1]) for i in range(0, 8, 2)]
        _lds_store_v4i32(_v4i32(packed), lds + L_P + wave * 1024 + lane * 16)
        fx.barrier()

        # This wave's 16 dims. A lane holds four of them for its head.
        acc, total = [zero] * 4, zero
        for n in range_constexpr(STEPS):
            tiles = []
            for h in range_constexpr(2):
                key = n * 32 + h * 16 + quad * 4 + (head >> 2)
                at = L_V + wave * 4096 + key * 32 + (head & 3) * 8
                tiles.append(_ds_read_tr16_v4bf16(lds + at))
            (a, b), live = tiles, steps[n] != 0
            prob = _lds_load_v4i32(lds + L_P + n * 1024 + lane * 16)
            old = Vec.from_elements([x * rescale[n] for x in acc], fx.Float32)
            new = _mfma_16x16x32_bf16(
                _v4i32_to_bf16x8(_v4i32([a[0], a[1], b[0], b[1]])),
                _v4i32_to_bf16x8(prob),
                old,
            )
            acc = [live.select(fx.Float32(new[i]), acc[i]) for i in range(4)]
            step = _lds_load_f32(lds + L_SUM + n * 64 + head * 4)
            total = live.select(_fma(total, rescale[n], step), total)
        denom = (total > zero).select(total, fx.Float32(1.0))
        if head < heads:
            slot = (tok64 * heads + fx.Int64(head)) * SPLITS + fx.Int64(split)
            dim = part * 64 + wave * 16 + quad * 4
            vals = [_ieee_div_f32(x, denom) for x in acc]
            fx.ptr_store(
                Vec.from_elements(vals, fx.Float32),
                _gptr(mid + (slot * 256 + fx.Int64(dim)) * 4, T.f32, 16),
            )
            if (tid < 16) & (part == 0):
                out = (top + _f32_intr("llvm.log2.f32", denom)) * fx.Float32(LOGE2)
                fx.ptr_store(out, _gptr(lse + slot * 4, T.f32, 4))

    @flyc.jit
    def launch(
        q: fx.Int64,
        cache: fx.Int64,
        indices: fx.Int64,
        table: fx.Int64,
        requests: fx.Int64,
        mid: fx.Int64,
        lse: fx.Int64,
        zeros: fx.Int64,
        q_token: fx.Int32,
        q_head: fx.Int32,
        index_stride: fx.Int32,
        table_stride: fx.Int32,
        table_width: fx.Int32,
        heads: fx.Int32,
        scale: fx.Float32,
        groups: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            q,
            cache,
            indices,
            table,
            requests,
            mid,
            lse,
            zeros,
            q_token,
            q_head,
            index_stride,
            table_stride,
            table_width,
            heads,
            scale,
        ).launch(grid=(groups,), block=(WAVES * 64,), stream=stream)

    launch.compile_hints = PRELOAD_HINTS
    return launch


@functools.cache
def zero_row():
    """Read in place of padding. The first call must come before graph capture."""
    return torch.zeros(ROW, dtype=torch.uint8, device="cuda")


def sparse_mqa_ahead(
    q,
    rows,
    block_stride,
    page,
    indices,
    table,
    requests,
    scale,
    out,
    *,
    prefix_guaranteed: bool = False,
):
    """The index remap, the split kernel and the merge in two launches.

    `rows` is flat_kv_row_view's view of the paged [K | V] cache and `block_stride`
    its rows per block. Valid indices fill a prefix of each row of `indices`.
    """
    tokens, heads, dims = q.shape
    # The launch indexes the cache in bytes and hard-codes split bits 2..5.
    assert SPLITS == 16 and _BLOCK_H == 16 and ROW == 1024
    assert 1 <= tokens <= 8 and 1 <= heads <= 16 and dims == 256
    assert q.dtype == rows.dtype == out.dtype == torch.bfloat16
    assert rows.ndim == 2 and rows.shape[1] == 512 and rows.stride() == (512, 1)
    assert indices.shape == (tokens, 2048) and indices.stride(1) == 1
    if not prefix_guaranteed:
        # Direct callers lack the served stable top-k producer contract.
        # Detect any invalid-to-valid transition, including across splits.
        valid = (indices >= 0) & (indices < page * table.shape[1])
        torch._assert_async(
            (valid[:, :-1] | ~valid[:, 1:]).all(), "MQA ahead requires valid prefixes"
        )
    mid = q.new_empty((tokens, heads, SPLITS, dims), dtype=torch.float32)
    lse = q.new_empty((tokens, heads, SPLITS), dtype=torch.float32)
    pointers = (q, rows, indices, table, requests, mid, lse, zero_row())
    ints = (
        q.stride(0),
        q.stride(1),
        indices.stride(0),
        table.stride(0),
        table.shape[1],
        heads,
    )
    _run_compiled(
        _build(page, block_stride),
        *(fx.Int64(t.data_ptr()) for t in pointers),
        *(fx.Int32(v) for v in ints),
        fx.Float32(scale * LOG2E),
        fx.Int32(tokens * SPLITS * PARTS),
        fx.Stream(torch.cuda.current_stream(q.device)),
    )
    # The merge also reduces the splits' maximum logits. Nothing reads those.
    unused, total = q.new_empty((2, tokens, heads), dtype=torch.float32)
    _merge_splits[(tokens, heads)](
        mid,
        lse,
        lse,
        out,
        unused,
        total,
        heads,
        out.stride(0),
        out.stride(1),
        SPLITS=SPLITS,
        num_warps=4,
    )
