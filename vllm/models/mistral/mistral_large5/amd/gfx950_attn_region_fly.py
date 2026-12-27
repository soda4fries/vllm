# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Two gfx950 launches for the front of sparse attention at up to 32 rows.

`project` runs the qkv projection, the index key projection, the index query
LayerNorm with its MXFP8 quantization and the top-k reset. `store` runs the
index query projection and writes the index keys and the attention keys and
values. Every block is one wave. Each part keeps the reduction order of the
kernel it replaces:

- MXFP8 projections: 16x16x128 scaled MFMA steps in ascending K, per K split.
- Index keys: wvSplitK's DOT2 lanes and DPP tree, up to four rows.
- LayerNorms: the trees and contractions of Inductor's pinned Triton kernels.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.qkv_front_common import PRELOAD_HINTS
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T, Vector

from .gdp_flydsl import _div_rn, _red, _xshfl
from .gfx950_gdp_fused import (
    _bf16_hi_f32,
    _bf16_lo_f32,
    _cvt_pk_bf16_i32,
    _f32_intr,
    _fma,
    _readlane_f32,
)
from .gfx950_mx8_up_fly import _bf16_pair, _dot, _load8, _pack, _pointer
from .sparse_mqa_fp8_prefill_gfx950 import _permlane16_swap, _permlane32_swap

K = 3072
INDEX_Q, INDEX_K, TOPK = 512, 132, 2048
STEPS = K // 128
KEY_ROWS = 4  # wvSplitK's row limit
DEPTH = 5  # K steps in flight
THIRD, TWO_THIRDS = 1 / 3, 2 / 3


def splits(rows):
    """K splits of AITER's tuned MXFP8 kernels at this row count."""
    return 1 if rows < 16 else 3


def _max(a, b):
    return (a > b).select(a, b)


def _abs(v):
    return _f32_intr("llvm.fabs.f32", v)


def _dwords(address, count):
    return Vector(
        fx.ptr_load(_pointer(address, T.i32, 4), result_type=T.vec(count, T.i32))
    )


def _floats(words, count):
    """The BF16 pairs of `count` words, widened."""
    out = []
    for i in range(count):
        out += [_bf16_lo_f32(words[i]), _bf16_hi_f32(words[i])]
    return out


def _partner(v, offset, lane):
    """`v` of lane ^ offset."""
    if offset < 16:
        return _xshfl(v, offset)
    swap = _permlane32_swap if offset == 32 else _permlane16_swap
    a, b = swap(v.bitcast(fx.Int32))
    return ((lane & offset) == 0).select(fx.Int32(b), fx.Int32(a)).bitcast(fx.Float32)


def _mx8_tile(x, xs, w, ws, width, tile, rows, lane, ring, blocks):
    """FP32 products of 16 rows with `blocks` 16-column blocks of `tile`.

    `width` counts output columns and `tile` counts column tiles first. Returns
    the products and the lane's row.
    """
    columns = width // (16 * blocks)
    first = (tile // columns) * 16 if rows > 16 else fx.Int32(0)
    tile = tile % columns if rows > 16 else tile
    row, part = lane % 16, lane // 16
    last = fx.Int32(rows - 1)
    # Rows past the batch repeat its last row. The caller drops them.
    near = first + row
    near = (near < rows).select(near, last)
    src = _pointer(w, T.i32, 16) + tile * (blocks * K * 4) + lane * 4
    scales_a = _pointer(xs, T.i32, 4) + near * (K // 128)
    scales_b = _pointer(ws, T.i32, 4) + (tile * (blocks * 16) + row) * (K // 128)
    column = ((lane % 8) ^ (lane // 8)) * 16
    zero = Vector.filled(4, 0.0, fx.Float32)
    acc, sums, pending = [zero] * blocks, None, []
    for z in range(STEPS + DEPTH):
        if z < STEPS:
            words = [
                _load8(src + j * (K * 4), z * 512, z * 512 + 256) for j in range(blocks)
            ]
            sa = fx.Int32(fx.ptr_load(scales_a + z)).shrui(part * 8)
            sw = [
                fx.Int32(fx.ptr_load(scales_b + j * (K // 8) + z)).shrui(part * 8)
                for j in range(blocks)
            ]
            pending.append((words, sa, sw))
            for half in range(2):
                a_row = first + lane // 8 + half * 8
                a_row = (a_row < rows).select(a_row, last)
                ptr = _pointer(x, T.i8, 16) + a_row * K + column + z * 128
                dst = ring + (z % (DEPTH + 1)) * 512 + half * 256
                fx.rocdl.global_load_async_lds(
                    fx.to_llvm_ptr(ptr), fx.to_llvm_ptr(dst), 16, 0
                )
            fx.rocdl.asyncmark()
        if z >= DEPTH:
            step = z - DEPTH
            fx.rocdl.wait_asyncmark(min(DEPTH, STEPS - 1 - step))
            slot = ring + (step % (DEPTH + 1)) * 512 + row * 32
            a = _load8(slot, (part ^ (lane % 8)) * 4, ((part + 4) ^ (lane % 8)) * 4)
            # The next step's DMA refills this slot. It counts on vmcnt, so LLVM does
            # not order it after these ds_reads.
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            ww, ax, bw = pending[step]
            acc = [_dot(ww[i], a, acc[i], bw[i], ax) for i in range(blocks)]
            if (step + 1) % (STEPS // splits(rows)) == 0:
                sums = acc if sums is None else [s + v for s, v in zip(sums, acc)]
                acc = [zero] * blocks
    return sums, first + row


def _dot2(acc, a, b):
    return llvm.InlineAsmOp(
        T.f32,
        [fx.as_ir_value(v) for v in (a, b, acc)],
        "v_dot2_f32_bf16 $0, $1, $2, $3",
        "=v,v,v,0",
        has_side_effects=False,
    ).result


def _lane_sum(v):
    """Sum over a wave in wvSplitK's order. Lane 63 holds the result."""
    dpp = " row_mask:0xf bank_mask:0xf bound_ctrl:1"
    # The compiler cannot see the DOT2 to VALU hazard across inline assembly.
    text = "s_nop 3\n\tv_mov_b32 $0, $1"
    for step in ("shr:8", "shr:4", "shr:2", "shr:1", "bcast:15", "bcast:31"):
        text += f"\n\ts_nop 1\n\tv_add_f32_dpp $0, $0, $0 row_{step}{dpp}"
    return llvm.InlineAsmOp(T.f32, [v], text, "=&v,v", has_side_effects=True).result


def _index_keys(x, w, col, rows, lane):
    """Dot products of `rows` rows with columns col and col + 1, as wvSplitK."""

    def chunks(base, cache):
        rsrc = buffer_ops.create_buffer_resource_from_addr(
            base, num_records_bytes=K * 2
        )
        return [
            Vector(
                buffer_ops.buffer_load(
                    rsrc,
                    lane * 4,
                    vec_width=4,
                    dtype=fx.Int32,
                    cache_modifier=cache,
                    soffset_bytes=i * 1024,
                )
            )
            for i in range(K // 512)
        ]

    b = [chunks(w + fx.Int64(col + y) * (K * 2), 2) for y in range(2)]
    a = [chunks(x + fx.Int64(r * K * 2), 0) for r in range(rows)]
    sums = []
    for r in range(rows):
        for y in range(2):
            total = fx.Float32(0.0).ir_value()
            for i in range(K // 512):
                for p in range(4):
                    total = _dot2(total, a[r][i][p], b[y][i][p])
            sums.append(total)
    return [fx.Float32(_lane_sum(v)) for v in sums]


def _merge(a, b, weight, share, mean_fma=True):
    """triton_helpers.welford_combine of (mean, m2) pairs, own values first."""
    delta = (a[0] == b[0]).select(fx.Float32(0.0), b[0] - a[0])
    return (
        _fma(share, delta, a[0]) if mean_fma else a[0] + share * delta,
        _fma(share, weight * (delta * delta), a[1] + b[1]),
    )


def _row_moments(groups, lane, mean_fma):
    """Mean and centered square sum of one 3072-wide row.

    Inductor's kernel has eight waves of 64 lanes with eight neighbours each.
    Six of them hold data. One wave replays the six in turn.
    """
    slots = []
    for x in groups:
        level = [(v, fx.Float32(0.0)) for v in x]
        weight = 1.0
        while len(level) > 1:
            pairs = zip(level[::2], level[1::2])
            level = [_merge(a, b, fx.Float32(weight), 0.5) for a, b in pairs]
            weight *= 2
        own = level[0]
        for offset in (32, 16, 8, 4, 2, 1):
            other = tuple(_partner(v, offset, lane) for v in own)
            own = _merge(own, other, fx.Float32(weight), 0.5)
            weight *= 2
        # All lanes of a wave store to one LDS word. The last lane wins.
        slots.append(tuple(_readlane_f32(v, 63) for v in own))
    # Lane c starts from wave c % 8. Waves 6 and 7 are empty.
    c = lane % 8
    own = [fx.Float32(0.0), fx.Float32(0.0)]
    for w, slot in enumerate(slots):
        own = [(c == w).select(s, v) for s, v in zip(slot, own)]
    other = [_partner(v, 4, lane) for v in own]
    both = (c % 4) < 2
    merged = _merge(own, other, fx.Float32(512.0), 0.5)
    alone = [(c < 4).select(a, b) for a, b in zip(own, other)]
    own = [both.select(a, b) for a, b in zip(merged, alone)]
    other = [_partner(v, 2, lane) for v in own]
    weight = both.select(fx.Float32(1024.0), fx.Float32(512.0))
    share = both.select(fx.Float32(THIRD), fx.Float32(TWO_THIRDS))
    # The only inexact share, so the only step where the contraction matters.
    own = _merge(own, other, weight, share, mean_fma)
    other = [_partner(v, 1, lane) for v in own]
    return _merge(own, other, fx.Float32(1536.0), 0.5)


def _pack8(values, scale):
    v = [x * scale for x in values]
    return [
        (_pack(v[i], v[i + 1]) & 65535) | (_pack(v[i + 2], v[i + 3]) << 16)
        for i in (0, 4)
    ]


def _amax(values, offsets, lane):
    peak = _abs(values[0])
    for v in values[1:]:
        peak = _max(peak, _abs(v))
    for offset in offsets:
        peak = _max(peak, _partner(peak, offset, lane))
    return peak


def _quantize_group(values, floor, lane):
    """sparse_mqa_fp8_cache._pow2_scale and E4M3 codes of 16 lanes x 8 values."""
    peak = _max(_amax(values, (8, 4, 2, 1), lane), floor)
    scale = _div_rn(peak, fx.Float32(448.0), fx.Float32(1 / 448)).bitcast(fx.Int32)
    scale = (scale + 0x7FFFFF) & 0x7F800000
    inverse = (scale > 0).select(fx.Int32(254 << 23) - scale, fx.Int32(0))
    return _pack8(values, inverse.bitcast(fx.Float32)), scale


@functools.cache
def _build_project(rows: int, width: int, mean_fma: bool):
    qkv_blocks = width // 32 * -(-rows // 16)
    key_blocks = INDEX_K // 2 if rows <= KEY_ROWS else 0

    @fx.struct
    class Ring:
        data: fx.Array[fx.Int32, (DEPTH + 1) * 512, 16]

    @flyc.kernel(name=f"ml5_attn_project_n{width}_m{rows}", known_block_size=[64, 1, 1])
    def kernel(
        x_q: fx.Int64,
        x_scale: fx.Int64,
        qkv_w: fx.Int64,
        qkv_scale: fx.Int64,
        qkv: fx.Int64,
        x: fx.Int64,
        key_w: fx.Int64,
        key: fx.Int64,
        norm_w: fx.Int64,
        norm_b: fx.Int64,
        query_q: fx.Int64,
        query_scale: fx.Int64,
        topk: fx.Int64,
    ):
        lane = fx.Int32(fx.thread_idx.x)
        block = fx.Int32(fx.block_idx.x)
        ring = fx.SharedAllocator().allocate(Ring).peek().data.ptr
        if block < qkv_blocks:
            acc, row = _mx8_tile(
                x_q, x_scale, qkv_w, qkv_scale, width, block, rows, lane, ring, 2
            )
            if row < rows:
                dst = _pointer(qkv, T.i32, 4) + row * (width // 2)
                dst = dst + block % (width // 32) * 16 + lane // 16 * 2
                for j in range_constexpr(2):
                    for i in range_constexpr(2):
                        pair = _bf16_pair(acc[j][2 * i], acc[j][2 * i + 1])
                        fx.ptr_store(pair, dst + j * 8 + i)
        elif block < qkv_blocks + key_blocks:
            pair = block - qkv_blocks
            sums = _index_keys(x, key_w, pair * 2, rows, lane)
            if lane == 63:
                dst = _pointer(key, T.i32, 4) + pair
                for r in range_constexpr(rows):
                    fx.ptr_store(
                        _cvt_pk_bf16_i32(sums[2 * r], sums[2 * r + 1]),
                        dst + r * (INDEX_K // 2),
                    )
        elif block < qkv_blocks + key_blocks + rows:
            row = block - (qkv_blocks + key_blocks)
            base = [fx.Int64(lane * 16 + w * 1024) for w in range(6)]
            words = [_dwords(x + fx.Int64(row * (K * 2)) + b, 4) for b in base]
            weights = [_dwords(norm_w + b, 4) for b in base]
            biases = [_dwords(norm_b + b, 4) for b in base]
            values = [_floats(w, 4) for w in words]
            mean, m2 = _row_moments(values, lane, mean_fma)
            inv = _f32_intr(
                "llvm.amdgcn.rsq.f32",
                _div_rn(m2, fx.Float32(3072.0), fx.Float32(1 / 3072))
                + fx.Float32(1e-06),
            )
            for w in range_constexpr(6):
                scale, bias = _floats(weights[w], 4), _floats(biases[w], 4)
                out = [
                    _fma((v - mean) * inv, s, b)
                    for v, s, b in zip(values[w], scale, bias)
                ]
                out = [_cvt_pk_bf16_i32(out[i], out[i + 1]) for i in (0, 2, 4, 6)]
                out = _floats(out, 4)
                # As gfx950_mx8_up_fly._quant: ceil(log2(amax / 448)) from the bits.
                code = _amax(out, (2, 1), lane).bitcast(fx.Int32) + 0x1F0000
                code = code.shrui(fx.Int32(23)) - 8
                code = (code > 0).select(code, fx.Int32(0))
                pair = _pack8(out, ((fx.Int32(254) - code) << 23).bitcast(fx.Float32))
                offset = row * K + w * 512 + lane * 8
                dst = _pointer(query_q + fx.Int64(offset), T.i32, 4)
                fx.ptr_store(pair[0], dst)
                fx.ptr_store(pair[1], dst + 1)
                if lane % 4 == 0:
                    byte = _pointer(query_scale + fx.Int64(offset // 32), T.i8, 1)
                    fx.ptr_store(code.to(fx.Int8), byte)
        else:
            row = block - (qkv_blocks + key_blocks + rows)
            dst = _pointer(topk, T.i32, 16) + row * TOPK + lane * 32
            none = Vector.filled(4, -1, fx.Int32)
            for i in range_constexpr(TOPK // 256):
                fx.ptr_store(none, dst + i * 4)

    @flyc.jit
    def launch(
        x_q: fx.Int64,
        x_scale: fx.Int64,
        qkv_w: fx.Int64,
        qkv_scale: fx.Int64,
        qkv: fx.Int64,
        x: fx.Int64,
        key_w: fx.Int64,
        key: fx.Int64,
        norm_w: fx.Int64,
        norm_b: fx.Int64,
        query_q: fx.Int64,
        query_scale: fx.Int64,
        topk: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(
            x_q,
            x_scale,
            qkv_w,
            qkv_scale,
            qkv,
            x,
            key_w,
            key,
            norm_w,
            norm_b,
            query_q,
            query_scale,
            topk,
        ).launch(grid=(qkv_blocks + key_blocks + 2 * rows,), block=(64,), stream=stream)

    launch.compile_hints = PRELOAD_HINTS
    return launch


@functools.cache
def _build_store(rows: int, width: int, page: int, index_page: int, fp8: bool):
    query_blocks, norm_blocks = INDEX_Q // 16 * -(-rows // 16), -(-rows // 4)
    row_bytes = 528 if fp8 else 1024

    @fx.struct
    class Ring:
        data: fx.Array[fx.Int32, (DEPTH + 1) * 512, 16]

    @flyc.kernel(name=f"ml5_attn_store_n{width}_m{rows}", known_block_size=[64, 1, 1])
    def kernel(
        query_q: fx.Int64,
        query_scale: fx.Int64,
        query_w: fx.Int64,
        query_ws: fx.Int64,
        query: fx.Int64,
        key: fx.Int64,
        norm_w: fx.Int64,
        norm_b: fx.Int64,
        index: fx.Int64,
        index_slots: fx.Int64,
        qkv: fx.Int64,
        cache: fx.Int64,
        slots: fx.Int64,
        index_stride: fx.Int64,
        cache_stride: fx.Int64,
        index_floor: fx.Float32,
        cache_floor: fx.Float32,
    ):
        lane = fx.Int32(fx.thread_idx.x)
        block = fx.Int32(fx.block_idx.x)
        ring = fx.SharedAllocator().allocate(Ring).peek().data.ptr
        if block < query_blocks:
            (acc,), row = _mx8_tile(
                query_q,
                query_scale,
                query_w,
                query_ws,
                INDEX_Q,
                block,
                rows,
                lane,
                ring,
                1,
            )
            if row < rows:
                dst = _pointer(query, T.i32, 4) + row * (INDEX_Q // 2)
                dst = dst + block % (INDEX_Q // 16) * 8 + lane // 16 * 2
                for i in range_constexpr(2):
                    pair = _bf16_pair(acc[2 * i], acc[2 * i + 1])
                    fx.ptr_store(pair, dst + i)
        elif block < query_blocks + norm_blocks:
            # Four rows of 16 lanes, as in Inductor's kernel with XBLOCK 4.
            row, column = (block - query_blocks) * 4 + lane // 16, lane % 16
            live = row < rows
            near = live.select(row, fx.Int32(rows - 1))
            zero = fx.Float32(0.0)
            x = _floats(
                _dwords(key + fx.Int64(near * (INDEX_K * 2) + column * 16), 4), 4
            )

            v = [live.select(e, zero) for e in x]
            half = [(v[i] + v[i + 2]) + (v[i + 4] + v[i + 6]) for i in (0, 1)]
            mean = _red(half[0] + half[1], (8, 4, 2, 1)) * fx.Float32(1 / 128)
            d = [e - mean for e in x]
            v = [live.select(e, zero) for e in d]
            # LLVM contracts the upper pairs only.
            half = [
                (v[i] * v[i] + v[i + 2] * v[i + 2])
                + _fma(v[i + 4], v[i + 4], v[i + 6] * v[i + 6])
                for i in (0, 1)
            ]
            var = _red(half[0] + half[1], (8, 4, 2, 1))
            inv = _f32_intr(
                "llvm.amdgcn.rsq.f32", _fma(var, 1 / 128, fx.Float32(1e-06))
            )
            scale = _floats(_dwords(norm_w + fx.Int64(column * 16), 4), 4)
            bias = _floats(_dwords(norm_b + fx.Int64(column * 16), 4), 4)
            out = [_fma(e * inv, s, b) for e, s, b in zip(d, scale, bias)]
            out = [_cvt_pk_bf16_i32(out[i], out[i + 1]) for i in (0, 2, 4, 6)]
            pair, exponent = _quantize_group(_floats(out, 4), index_floor, lane)
            slot = fx.Int64(fx.ptr_load(_pointer(index_slots, T.i64, 8) + near))
            if live & (slot >= 0):
                base = index + (slot // index_page) * index_stride
                at = slot % index_page
                dst = _pointer(base + at * 128 + fx.Int64(column * 8), T.i32, 4)
                fx.ptr_store(pair[0], dst)
                fx.ptr_store(pair[1], dst + 1)
                if column == 0:
                    dst = _pointer(base + index_page * 128 + at * 4, T.i32, 4)
                    fx.ptr_store(exponent, dst)
        else:
            row = block - (query_blocks + norm_blocks)
            src = qkv + fx.Int64(row * (width * 2) + (width - 512) * 2 + lane * 16)
            words = _dwords(src, 4)
            slot = fx.Int64(fx.ptr_load(_pointer(slots, T.i64, 8) + row))
            if slot >= 0:
                base = cache + (slot // page) * cache_stride + (slot % page) * row_bytes
                if const_expr(fp8):
                    pair, exponent = _quantize_group(
                        _floats(words, 4), cache_floor, lane
                    )
                    dst = _pointer(base + fx.Int64(lane * 8), T.i32, 4)
                    fx.ptr_store(pair[0], dst)
                    fx.ptr_store(pair[1], dst + 1)
                    if lane % 16 == 0:
                        dst = _pointer(base + 512 + fx.Int64(lane // 4), T.i32, 4)
                        fx.ptr_store(exponent, dst)
                else:
                    fx.ptr_store(words, _pointer(base + fx.Int64(lane * 16), T.i32, 4))

    @flyc.jit
    def launch(
        query_q: fx.Int64,
        query_scale: fx.Int64,
        query_w: fx.Int64,
        query_ws: fx.Int64,
        query: fx.Int64,
        key: fx.Int64,
        norm_w: fx.Int64,
        norm_b: fx.Int64,
        index: fx.Int64,
        index_slots: fx.Int64,
        qkv: fx.Int64,
        cache: fx.Int64,
        slots: fx.Int64,
        index_stride: fx.Int64,
        cache_stride: fx.Int64,
        index_floor: fx.Float32,
        cache_floor: fx.Float32,
        stream: fx.Stream,
    ):
        kernel(
            query_q,
            query_scale,
            query_w,
            query_ws,
            query,
            key,
            norm_w,
            norm_b,
            index,
            index_slots,
            qkv,
            cache,
            slots,
            index_stride,
            cache_stride,
            index_floor,
            cache_floor,
        ).launch(grid=(query_blocks + norm_blocks + rows,), block=(64,), stream=stream)

    launch.compile_hints = PRELOAD_HINTS
    return launch


def _launch(build, x, *args):
    _run_compiled(
        build,
        *(fx.Int64(a.data_ptr()) if isinstance(a, torch.Tensor) else a for a in args),
        fx.Stream(torch.cuda.current_stream(x.device)),
    )


def project(x_q, x_scale, x, qkv, key, norm, topk, mean_fma):
    """(qkv, index keys, query values, query scales). Resets rows of `topk`.

    The index keys stay unwritten above KEY_ROWS rows. `mean_fma` is
    gfx950_attn_region.mean_fma of the layer.
    """
    rows, width = x.shape[0], qkv[0].shape[0]
    out = x.new_empty((rows, width)), x.new_empty((rows, INDEX_K))
    query = (
        x.new_empty((rows, K), dtype=torch.float8_e4m3fn),
        x.new_empty((rows, K // 32), dtype=torch.uint8),
    )
    _launch(
        _build_project(rows, width, mean_fma), x, x_q, x_scale, *qkv, out[0], x,
        key, out[1], *norm, *query, topk,
    )  # fmt: skip
    return *out, *query


def store(query, weight, key, norm, index, index_slots, qkv, cache, slots, floors):
    """Write one index key and one key-value row per token. Returns the queries."""
    rows = key.shape[0]
    out = key.new_empty((rows, INDEX_Q))
    fp8 = cache.dtype == torch.uint8
    _launch(
        _build_store(rows, qkv.shape[1], cache.shape[1], index.shape[1], fp8), key,
        *query, *weight, out, key, *norm, index, index_slots, qkv, cache, slots,
        fx.Int64(index.stride(0)), fx.Int64(cache.stride(0) * cache.element_size()),
        *(fx.Float32(f) for f in floors),
    )  # fmt: skip
    return out
