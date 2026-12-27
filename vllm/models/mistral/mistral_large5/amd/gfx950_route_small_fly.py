# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlyDSL kernels of gfx950_route_small: the routing of up to four rows in two launches.

`project` runs the router and the latent down projection and scores the experts.
`rank` selects ten experts per token, packs the routes by expert and quantizes
the latent. Each part keeps the arithmetic of the kernel it replaces:

- Router: the chains, contractions and lane tree of AITER's compiled gemm_a16w32.
- Latent: wvSplitK's DOT2 lanes and DPP tree.
- Scores, selection and weights: `rdna_decode._route`.
- Activation codes and scales: `compile_prep_quant_sort`.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.qkv_front_common import (
    PRELOAD_HINTS,
    _bits,
    _dpp,
    _maxnum,
    _xmax,
)
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from flydsl._mlir.dialects import llvm
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, Vector

from .mxfp4_routed_experts_flydsl import (
    _ds_bpermute_i32,
    _e4m3_pair,
    _e8m0_and_rescale_from_amax,
)

K, GATE, DOWN, TOPK = 3072, 512, 768, 10
STEPS = K // 512
ROWS = 4
# Of five waves, two hold a router column and three a latent column.
UNIT = 5
WORDS = GATE // 32
BLOCK = 16  # rows per expert block
# row_shr:8/4/2/1, row_bcast:15/31
SHR8, SHR4, SHR2, SHR1, BCAST15, BCAST31 = 0x118, 0x114, 0x112, 0x111, 0x142, 0x143


def _intr(name, ty, *args):
    return llvm.call_intrinsic(ty, name, [fx.as_ir_value(a) for a in args], [], [])


def _f32(name, *args):
    return fx.Float32(_intr(name, T.f32, *args))


def _i32(name, *args):
    return fx.Int32(_intr(name, T.i32, *args))


def _fma(a, b, c):
    return _f32("llvm.fma.f32", a, b, c)


def _smax(a, b):
    return _i32("llvm.smax.i32", a, b)


def _readlane(v, lane):
    return _i32("llvm.amdgcn.readlane.i32", v, lane)


def _first(v):
    return fx.Int32(rocdl.readfirstlane(T.i32, fx.as_ir_value(v)))


def _popcount(v):
    return _i32("llvm.ctpop.i32", v)


def _buffer(address, num_bytes):
    return buffer_ops.create_buffer_resource_from_addr(
        address, num_records_bytes=num_bytes
    )


def _load(rsrc, offset, width, dtype, soffset=None, cache=0):
    v = buffer_ops.buffer_load(
        rsrc,
        offset,
        vec_width=width,
        dtype=dtype,
        soffset_bytes=soffset,
        cache_modifier=cache,
    )
    return Vector(v) if width > 1 else dtype(v)


def _widen(words):
    """The BF16 pairs of four words as FP32."""
    out = []
    for i in range(4):
        w = fx.Int32(words[i])
        out += [(w << 16).bitcast(fx.Float32), (w & -65536).bitcast(fx.Float32)]
    return out


def _shifted_add(v, ctrl):
    """Add the lane that a row shift or broadcast selects. Missing lanes add zero."""
    return v + _dpp(_bits(v), ctrl).bitcast(fx.Float32)


def _router_dot(a, w):
    """One logit, on lane 63.

    AITER's kernel has two waves of 64 lanes with four chains each. A lane here
    holds eight neighbouring chains, so two of its lanes.
    """
    chains = [None] * 8
    for step in range(STEPS):
        for i, (x, y) in enumerate(zip(_widen(a[step]), _widen(w[step]))):
            if step == 0:
                chains[i] = _fma(x, y, fx.Float32(0.0))
            elif step < 4:
                chains[i] = chains[i] + x * y
            else:
                chains[i] = _fma(x, y, chains[i])
    halves = [
        (chains[i] + chains[i + 2]) + (chains[i + 1] + chains[i + 3]) for i in (0, 4)
    ]
    for ctrl in (SHR4, SHR2, SHR1):
        halves = [_shifted_add(v, ctrl) for v in halves]
    total = halves[0] + halves[1]
    for ctrl in (SHR8, BCAST15, BCAST31):
        total = _shifted_add(total, ctrl)
    return total


def _latent_dot(a, w):
    """One latent value, on lane 63."""
    total = fx.Float32(0.0)
    for step in range(STEPS):
        for i in range(4):
            x, y = (
                llvm.bitcast(T.vec(2, T.bf16), fx.as_ir_value(v[step][i]))
                for v in (a, w)
            )
            total = _f32("llvm.amdgcn.fdot2.f32.bf16", x, y, total, fx.Boolean(False))
    for ctrl in (SHR8, SHR4, SHR2, SHR1, BCAST15, BCAST31):
        total = _shifted_add(total, ctrl)
    return total


# Inputs where the expf inside torch.sigmoid rounds differently (rdna_decode).
SIGMOID_FIX = (
    (-1057322722, 969968597),
    (-1049295672, 879756979),
    (-1046547310, 824272420),
    (-1041471980, 707084903),
    (-1041047142, 697498845),
    (-1037836694, 569267380),
    (-1036477472, 506123396),
    (-1034269725, 404353052),
    (-1033609889, 373735630),
    (-1032407015, 318854091),
    (-1030610709, 180403523),
    (-1030096057, 133376546),
    (-1029826866, 108625213),
    (-1028701240, 6240337),
)


def _sigmoid(x):
    """rdna_decode._torch_sigmoid_f32"""
    y = -x
    hi = y * fx.Float32(1.4426950216293335)
    lo = _fma(y, fx.Float32(1.4426950216293335), -hi)
    lo = _fma(y, fx.Float32(1.925963033500011e-08), lo)
    e = _f32("llvm.rint.f32", hi)
    p = _f32("llvm.amdgcn.exp2.f32", lo + (hi - e))
    r = _f32("llvm.ldexp.f32.i32", p, e.to(fx.Int32))
    r = (y < fx.Float32(-103.2789306640625)).select(fx.Float32(0.0), r)
    r = (y > fx.Float32(88.72283935546875)).select(fx.Float32(float("inf")), r)
    out = _bits(fx.Float32(1.0) / (fx.Float32(1.0) + r))
    for arg, val in SIGMOID_FIX:
        out = (_bits(x) == fx.Int32(arg)).select(fx.Int32(val), out)
    return out.bitcast(fx.Float32)


def score_row(logit, bias):
    """The routing score and its rank key: score + bias as an ordered integer."""
    score = _sigmoid(logit)
    key = _bits(score + bias)
    return score, key ^ (key >> 31).shrui(fx.Int32(1))


@functools.cache
def _build_project(rows: int):
    @flyc.kernel(name=f"ml5_route_project_m{rows}", known_block_size=[320, 1, 1])
    def kernel(
        p_x: fx.Int64,
        p_gate: fx.Int64,
        p_down: fx.Int64,
        p_bias: fx.Int64,
        p_score: fx.Int64,
        p_key: fx.Int64,
        p_latent: fx.Int64,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        lane, wave = tid % 64, _first(tid // 64)
        # Workgroups go to XCDs round robin. Each XCD owns neighbouring columns.
        block = _first(fx.Int32(fx.block_idx.x))
        block = (block % 8) * (GATE // 16) + block // 8
        # Waves 1 and 2 have a SIMD each. Waves 0 and 4 share one.
        router = (wave == 1) | (wave == 2)
        col = router.select(
            block * 2 + wave - 1,
            block * 3 + (wave == 0).select(fx.Int32(0), wave - 2),
        )
        src = router.select(p_gate, p_down) + fx.Int64(col) * (K * 2)

        def chunks(address, cache):
            rsrc = _buffer(address, K * 2)
            return [
                _load(rsrc, lane * 4, 4, fx.Int32, step * 1024, cache)
                for step in range(STEPS)
            ]

        w = chunks(src, 2)
        a = [chunks(p_x + r * (K * 2), 0) for r in range(rows)]
        if router:
            logits = [_bits(_router_dot(a[r], w)) for r in range(rows)]
            # One lane per row from here on.
            logit = _readlane(logits[0], fx.Int32(63))
            for r in range_constexpr(1, rows):
                row = _readlane(logits[r], fx.Int32(63))
                logit = (lane == r).select(row, logit)
            bias = _load(_buffer(p_bias, GATE * 4), col, 1, fx.Float32)
            score, key = score_row(logit.bitcast(fx.Float32), bias)
            if lane < rows:
                at = lane * GATE + col
                buffer_ops.buffer_store(score, _buffer(p_score, rows * GATE * 4), at)
                buffer_ops.buffer_store(key, _buffer(p_key, rows * GATE * 4), at)
        else:
            sums = [_latent_dot(a[r], w) for r in range(rows)]
            if lane == 63:
                out = _buffer(p_latent, rows * DOWN * 2)
                for r in range_constexpr(rows):
                    buffer_ops.buffer_store(
                        sums[r].to(fx.BFloat16), out, fx.Int32(r * DOWN) + col
                    )

    @flyc.jit
    def launch(
        p_x: fx.Int64,
        p_gate: fx.Int64,
        p_down: fx.Int64,
        p_bias: fx.Int64,
        p_score: fx.Int64,
        p_key: fx.Int64,
        p_latent: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(p_x, p_gate, p_down, p_bias, p_score, p_key, p_latent).launch(
            grid=((GATE + DOWN) // UNIT, 1, 1), block=(UNIT * 64, 1, 1), stream=stream
        )

    launch.compile_hints = PRELOAD_HINTS
    return launch


def _select(key, lane):
    """The ten largest of eight keys per lane, lowest expert first on ties."""
    lowest = fx.Int32(-(1 << 31))
    experts = []
    for _ in range(TOPK):
        best = functools.reduce(_smax, key)
        top = best
        # quad_perm [1, 0, 3, 2] and [2, 3, 0, 1], row_half_mirror, row_mirror
        for ctrl in (0xB1, 0x4E, 0x141, 0x140):
            top = _smax(_dpp(top, ctrl), top)
        row = [_readlane(top, fx.Int32(16 * i)) for i in range(4)]
        top = functools.reduce(_smax, row)
        hits = rocdl.ballot(T.i64, (best == top).ir_value())
        win = fx.Int64(_intr("llvm.cttz.i64", T.i64, hits, fx.Boolean(False)))
        win = win.to(fx.Int32) & 63
        slot = fx.Int32(7)
        for i in range(6, -1, -1):
            slot = (key[i] == top).select(fx.Int32(i), slot)
        gone = (lane == win).select(slot, fx.Int32(-1))
        key = [(gone == i).select(lowest, k) for i, k in enumerate(key)]
        experts.append(win * 8 + _readlane(slot, win))
    return experts


@functools.cache
def _build_rank(rows: int):
    @fx.struct
    class Smem:
        score: fx.Array[fx.Float32, ROWS * GATE, 16]
        chosen: fx.Array[fx.Int32, WORDS * ROWS, 16]

    @flyc.kernel(name=f"ml5_route_rank_m{rows}", known_block_size=[256, 1, 1])
    def kernel(
        p_score: fx.Int64,
        p_key: fx.Int64,
        p_latent: fx.Int64,
        p_padding: fx.Int64,
        p_weights: fx.Int64,
        p_ids: fx.Int64,
        p_code: fx.Int64,
        p_scale: fx.Int64,
        p_expert: fx.Int64,
        p_count: fx.Int64,
        p_routes: fx.Int64,
        p_total: fx.Int64,
        routed_scale: fx.Float32,
        max_blocks: fx.Int32,
    ):
        block = fx.Int32(fx.block_idx.x)
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % 64
        smem = fx.SharedAllocator().allocate(Smem).peek()
        if block == 0:
            token = _first(tid // 64)
            chosen = smem.chosen.ptr
            mine = fx.Int32(0)
            if token < rows:
                offset = token * GATE + lane * 8
                parts = []
                for p in (p_score, p_key):
                    rsrc = _buffer(p, rows * GATE * 4)
                    parts.append(
                        [_load(rsrc, offset, 4, fx.Int32, 16 * j) for j in range(2)]
                    )
                raw = smem.score.ptr + (token * GATE)
                for j in range_constexpr(2):
                    fx.ptr_store(
                        parts[0][j].bitcast(fx.Float32), raw + (lane * 8 + 4 * j)
                    )
                key = [fx.Int32(parts[1][i // 4][i % 4]) for i in range(8)]
                found = _select(key, lane)
                s = [fx.Float32(fx.ptr_load(raw + e)) for e in found]
                # Triton's sum over 16 lanes, of which ten hold a score.
                even = ((s[0] + s[8]) + s[4]) + (s[2] + s[6])
                odd = ((s[1] + s[9]) + s[5]) + (s[3] + s[7])
                total = even + odd
                expert, score = found[9], s[9]
                for r in range_constexpr(TOPK - 1):
                    expert = (lane == r).select(found[r], expert)
                    score = (lane == r).select(s[r], score)
                weight = score / total * routed_scale
                live = fx.Boolean(True)
                if p_padding != 0:
                    pad = _load(_buffer(p_padding, rows), token, 1, fx.Int8)
                    live = pad == 0
                weight = live.select(weight, fx.Float32(0.0))
                expert = live.select(expert, fx.Int32(-1))
                at = token * TOPK + lane
                if lane < TOPK:
                    for p, v in ((p_weights, weight), (p_ids, expert)):
                        buffer_ops.buffer_store(v, _buffer(p, rows * TOPK * 4), at)
                for r in range_constexpr(TOPK):
                    bit = fx.Int32(1) << (found[r] & 31)
                    mine = mine | (lane == found[r] // 32).select(bit, fx.Int32(0))
                mine = live.select(mine, fx.Int32(0))
                if lane < WORDS:
                    fx.ptr_store(mine, chosen + (lane * ROWS + token))
                gpu.barrier()
                sets = [
                    fx.Int32(fx.ptr_load(chosen + ((lane % WORDS) * ROWS + t)))
                    for t in range(rows)
                ]
                union = functools.reduce(lambda a, b: a | b, sets)
                ones = _popcount(union)
                upto = ones
                for ctrl in (SHR1, SHR2, SHR4, SHR8):
                    upto = upto + _dpp(upto, ctrl)
                if tid == WORDS - 1:
                    buffer_ops.buffer_store(upto, _buffer(p_total, 4), fx.Int32(0))
                # Rows with one expert share its block, in token order.
                word = expert.shrui(fx.Int32(5)) & (WORDS - 1)
                bit = fx.Int32(1) << (expert & 31)
                before = _ds_bpermute_i32(word, upto - ones)
                before = before + _popcount(_ds_bpermute_i32(word, union) & (bit - 1))
                row, count = fx.Int32(0), fx.Int32(0)
                for t in range_constexpr(rows):
                    hit = (_ds_bpermute_i32(word, sets[t]) & bit) != 0
                    row = row + (hit & (token > t)).select(fx.Int32(1), fx.Int32(0))
                    count = count + hit.select(fx.Int32(1), fx.Int32(0))
                if (lane < TOPK) & (expert >= 0):
                    buffer_ops.buffer_store(
                        at, _buffer(p_routes, max_blocks * BLOCK * 4), before * 16 + row
                    )
                    if row == 0:
                        for p, v in ((p_expert, expert), (p_count, count)):
                            buffer_ops.buffer_store(
                                v, _buffer(p, max_blocks * 4), before
                            )
            else:
                gpu.barrier()
        else:
            # Three waves per token, four values per lane, one scale per 32 values.
            part = (block - 1) * 4 + tid // 64
            at = part * 256 + lane * 4
            if part < rows * 3:
                words = _load(_buffer(p_latent, rows * DOWN * 2), at // 2, 2, fx.Int32)
                x = []
                for i in range_constexpr(2):
                    w = fx.Int32(words[i])
                    x += [
                        (w << 16).bitcast(fx.Float32),
                        (w & -65536).bitcast(fx.Float32),
                    ]
                peak = functools.reduce(_maxnum, [fx.math.absf(v) for v in x])
                for offset in (1, 2, 4):
                    peak = _xmax(peak, offset)
                scale, inverse = _e8m0_and_rescale_from_amax(peak)
                x = [v * inverse for v in x]
                code = _e4m3_pair(x[0], x[1]) | (_e4m3_pair(x[2], x[3]) << 16)
                buffer_ops.buffer_store(code, _buffer(p_code, rows * DOWN), at // 4)
                if lane % 8 == 0:
                    buffer_ops.buffer_store(
                        scale.to(fx.Int8), _buffer(p_scale, rows * DOWN // 32), at // 32
                    )

    @flyc.jit
    def launch(
        p_score: fx.Int64,
        p_key: fx.Int64,
        p_latent: fx.Int64,
        p_padding: fx.Int64,
        p_weights: fx.Int64,
        p_ids: fx.Int64,
        p_code: fx.Int64,
        p_scale: fx.Int64,
        p_expert: fx.Int64,
        p_count: fx.Int64,
        p_routes: fx.Int64,
        p_total: fx.Int64,
        routed_scale: fx.Float32,
        max_blocks: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_score,
            p_key,
            p_latent,
            p_padding,
            p_weights,
            p_ids,
            p_code,
            p_scale,
            p_expert,
            p_count,
            p_routes,
            p_total,
            routed_scale,
            max_blocks,
        ).launch(grid=(1 + -(-rows * 3 // 4), 1, 1), block=(256, 1, 1), stream=stream)

    launch.compile_hints = PRELOAD_HINTS
    return launch


def _pointers(*tensors):
    return [fx.Int64(0 if t is None else t.data_ptr()) for t in tensors]


def project(x, gate, down, bias):
    """(scores, rank keys, latent) of `x` for BF16 router and down weights."""
    rows = x.shape[0]
    score = x.new_empty((rows, GATE), dtype=torch.float32)
    key = x.new_empty((rows, GATE), dtype=torch.int32)
    latent = x.new_empty((rows, DOWN))
    _run_compiled(
        _build_project(rows),
        *_pointers(x, gate, down, bias, score, key, latent),
        fx.Stream(torch.cuda.current_stream(x.device)),
    )
    return score, key, latent


def rank(score, key, latent, padding, routed_scale, weights, ids, tables):
    """Fill the weights, the IDs and the expert tables of `compile_prep_quant_sort`."""
    _run_compiled(
        _build_rank(latent.shape[0]),
        *_pointers(score, key, latent, padding, weights, ids, *tables),
        fx.Float32(routed_scale),
        fx.Int32(tables[2].shape[0]),
        fx.Stream(torch.cuda.current_stream(latent.device)),
    )
