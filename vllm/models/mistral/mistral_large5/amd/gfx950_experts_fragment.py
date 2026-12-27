# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx950 ML5 MXFP4 prefill experts with activations in MFMA-fragment order.

Same result, bit for bit, as mxfp4_prefill_flydsl_gfx950: the MFMA instruction,
its K order, the scales, the activation, the quantizer and the top-10 sum are
the same. Only the memory order of the activation operand differs.

A 32x32x64 MFMA takes 32 rows x 64 bytes from the activation, and each lane holds
two 16-byte pieces of one row. Read from a row-major tensor, the 64 lanes of one
load touch 32 rows and do not coalesce. Here a 32-row group is stored as

    [K / 16, 32 rows, 16 bytes]

so that each load is 1 KiB of consecutive bytes. A gather pass writes the GEMM1
input this way and GEMM1 writes the GEMM2 input this way. Blocks are padded to 64
rows. Rows past the block count are neither written nor read.
"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.qkv_front_common import _bits, _maxnum, _pk_bf16
from flydsl._mlir.dialects import arith, llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .mxfp4_prefill_flydsl_gfx950 import (
    _ds_bpermute_i32,
    _e4m3_pair,
    _e8m0_and_rescale_from_amax,
    _lds_ptr,
    _mfma32_fp4_fp8,
    _v_perm_b32,
    compile_prefill_quant_hist,
    compile_prefill_scan_blocks,
    compile_prefill_scatter_routes,
    compile_prefill_sum_top10,
)

E = 512
H = 768
BM = 64
NUM_PARTS = 64
# One wave runs a 64-row x 128-column tile: 2 x 4 MFMAs per K step. Two waves form a
# workgroup. Bigger workgroups cannot hold the load queue in registers and spill.
M_SUBS = 2
N_SUBS = 4
LA = 2  # K steps loaded ahead
ONE_SCALE = 0x7F7F7F7F


def _rsrc(addr, nbytes):
    return buffer_ops.create_buffer_resource_from_addr(addr, num_records_bytes=nbytes)


def _load(rsrc, off, width=1, dtype=fx.Int32, **kw):
    v = buffer_ops.buffer_load(rsrc, off, vec_width=width, dtype=dtype, **kw)
    return dtype(v) if width == 1 else Vec(v)


def _f32_intr(name, *args):
    vals = [fx.as_ir_value(fx.Float32(a)) for a in args]
    return fx.Float32(llvm.call_intrinsic(fx.Float32.ir_type, name, vals, [], []))


def _round_pair(v):
    """Round two FP32 values to BF16 and back."""
    w = _pk_bf16(v[0], v[1])
    return [
        (w << fx.Int32(16)).bitcast(fx.Float32),
        (w & fx.Int32(-65536)).bitcast(fx.Float32),
    ]


def _v2(a, b):
    return Vec.from_elements([a, b], fx.Float32)


def _clamped_relu2_pair(a, b):
    """_clamped_relu2_exact for two values.

    The tanh sees a BF16 input and is rounded to BF16, so the direct formula
    16 - 32 / (exp(x / 8) + 1) only has to round the same way on every BF16 value.
    Below 1 the clamped value rounds to x itself.
    """
    # med3 replaces a max plus its NaN canonicalization. It differs only for
    # signaling NaNs, which an MFMA does not return. From 64 up the clamped value
    # rounds to 16.
    g = _round_pair([_f32_intr("llvm.amdgcn.fmed3.f32", x, 0.0, 64.0) for x in (a, b)])
    p = _v2(*g) * Vec.filled(2, math.log2(math.e) / 8, fx.Float32)
    e = [_f32_intr("llvm.amdgcn.exp2.f32", p[i]) for i in range(2)]
    q = _v2(*e) + Vec.filled(2, 1.0, fx.Float32)
    r = [_f32_intr("llvm.amdgcn.rcp.f32", q[i]) for i in range(2)]
    t = Vec(
        fmath.fma(
            fx.as_ir_value(_v2(*r)),
            fx.as_ir_value(Vec.filled(2, -32.0, fx.Float32)),
            fx.as_ir_value(Vec.filled(2, 16.0, fx.Float32)),
        )
    )
    one = fx.Float32(1.0)
    c = _round_pair([(g[i] < one).select(g[i], fx.Float32(t[i])) for i in range(2)])
    cc = _v2(*c)
    sq = cc * cc
    return _round_pair([sq[0], sq[1]])


def _max_nonneg(v):
    """Max of non-negative floats. Their bit patterns order like integers."""
    m = [_bits(x) for x in v]
    while len(m) > 1:
        m = [
            fx.Int32(arith.maxsi(m[i].ir_value(), m[i + 1].ir_value()))
            for i in range(0, len(m), 2)
        ]
    return m[0]


def _block(total_blks, tiles: int):
    """Keep the blocks of one expert on one XCD, as in PF4."""
    wg = fx.block_idx.x
    slot = wg // fx.Int32(8)
    in_xcd = slot // fx.Int32(tiles)
    per_xcd = (total_blks + fx.Int32(7)) // fx.Int32(8)
    blk = (wg % fx.Int32(8)) * per_xcd + in_xcd
    return blk, slot % fx.Int32(tiles), (in_xcd < per_xcd) & (blk < total_blks)


def _scalar(addr, idx, nbytes):
    return _load(_rsrc(addr, nbytes), idx, is_scalar=True)


@functools.cache
def compile_gather():
    """Copy each block's token rows and scales into fragment order."""

    @flyc.kernel(name="ml5_pff_gather_bm64", known_block_size=[128, 1, 1])
    def kernel(
        arg_xq: fx.Int64,
        arg_xs: fx.Int64,
        arg_blk_start: fx.Int64,
        arg_blk_count: fx.Int64,
        arg_total_blks: fx.Int64,
        arg_sorted_tok: fx.Int64,
        arg_xg: fx.Int64,
        arg_sg: fx.Int64,
        m_tokens: fx.Int32,
        max_blks: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave = tid // 64
        lane = tid % 64
        total = _scalar(arg_total_blks, fx.Int32(0), 4)
        blk, _, ok = _block(total, 1)
        if ok:
            nb = max_blks * fx.Int32(4)
            start = _scalar(arg_blk_start, blk, nb)
            cnt = _scalar(arg_blk_count, blk, nb)
            first = wave * fx.Int32(32)
            if first < cnt:
                h32 = lane // 32
                row = first + lane % 32
                vm = row < cnt
                tok = _load(
                    _rsrc(arg_sorted_tok + fx.Int64(start) * fx.Int64(4), BM * 4),
                    row,
                    mask=vm,
                )
                xq = _rsrc(arg_xq, m_tokens * fx.Int32(H))
                xs = _rsrc(arg_xs, m_tokens * fx.Int32(H // 32))
                xg = _rsrc(arg_xg + fx.Int64(blk) * fx.Int64(BM * H), BM * H)
                sg = _rsrc(arg_sg + fx.Int64(blk) * fx.Int64(1536), 1536)
                src = tok * fx.Int32(H // 4) + h32 * fx.Int32(4)
                dst = first * fx.Int32(H // 4) + lane * fx.Int32(4)
                for base in range_constexpr(0, H // 32, 4):
                    vs = [
                        _load(xq, src, 4, mask=vm, soffset_bytes=(base + i) * 32)
                        for i in range(4)
                    ]
                    if vm:
                        for i in range_constexpr(4):
                            buffer_ops.buffer_store(
                                vs[i], xg, dst, soffset_bytes=(base + i) * 1024
                            )
                sel = fx.Int32(0x06040200) + h32 * fx.Int32(0x01010101)
                s_src = tok * fx.Int32(6)
                lo = _load(xs, s_src, 4, mask=vm)
                hi = _load(xs, s_src + fx.Int32(4), 2, mask=vm)
                dws = [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1]]
                if vm:
                    for kb in range_constexpr(3):
                        sa = _v_perm_b32(
                            fx.Int32(dws[2 * kb + 1]), fx.Int32(dws[2 * kb]), sel
                        )
                        buffer_ops.buffer_store(
                            sa, sg, wave * fx.Int32(192) + fx.Int32(kb * 64) + lane
                        )

    @flyc.jit
    def launch(
        a0: fx.Int64,
        a1: fx.Int64,
        a2: fx.Int64,
        a3: fx.Int64,
        a4: fx.Int64,
        a5: fx.Int64,
        a6: fx.Int64,
        a7: fx.Int64,
        m_tokens: fx.Int32,
        max_blks: fx.Int32,
        gx: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(a0, a1, a2, a3, a4, a5, a6, a7, m_tokens, max_blks).launch(
            grid=(gx, 1, 1), block=(128, 1, 1), stream=stream
        )

    return flyc.compile(
        launch,
        *([fx.Int64(0)] * 8),
        *([fx.Int32(1)] * 3),
        fx.Stream(0),
        compile_only=True,
    )


@functools.cache
def compile_w1(INTER: int):
    """GEMM1, clamped ReLU^2 and MXFP8 quantization, stored for GEMM2."""
    N_TILES = INTER // 256
    K_STEPS = H // 64
    W_BYTES = INTER * (H // 2)
    S_BYTES = INTER * (H // 32)

    @flyc.kernel(name=f"ml5_pff1_i{INTER}", known_block_size=[128, 1, 1])
    def kernel(
        arg_xg: fx.Int64,
        arg_sg: fx.Int64,
        arg_w1: fx.Int64,
        arg_s1: fx.Int64,
        arg_blk_expert: fx.Int64,
        arg_blk_count: fx.Int64,
        arg_total_blks: fx.Int64,
        arg_actg: fx.Int64,
        arg_asg: fx.Int64,
        max_blks: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave = tid // 64
        lane = tid % 64
        total = _scalar(arg_total_blks, fx.Int32(0), 4)
        blk, n_blk, ok = _block(total, N_TILES)
        if ok:
            nb = max_blks * fx.Int32(4)
            e = _scalar(arg_blk_expert, blk, nb)
            cnt = _scalar(arg_blk_count, blk, nb)
            l32 = lane % 32
            h32 = lane // 32
            n_hi = l32 // 16
            n16 = l32 % 16
            w1 = _rsrc(arg_w1 + fx.Int64(e) * fx.Int64(W_BYTES), W_BYTES)
            s1 = _rsrc(arg_s1 + fx.Int64(e) * fx.Int64(S_BYTES), S_BYTES)
            xg = _rsrc(arg_xg + fx.Int64(blk) * fx.Int64(BM * H), BM * H)
            sg = _rsrc(arg_sg + fx.Int64(blk) * fx.Int64(1536), 1536)
            n32 = (n_blk * fx.Int32(2) + wave) * fx.Int32(N_SUBS)

            # Issue every scale load before the first use. A permute next to
            # its load pair would wait one memory round trip per pair.
            sel = fx.Int32(0x06020400) + n_hi * fx.Int32(0x01010101)
            raw_w = []
            for ns in range_constexpr(N_SUBS):
                for kb in range_constexpr(3):
                    off = (
                        ((n32 + fx.Int32(ns)) * fx.Int32(3) + fx.Int32(kb))
                        * fx.Int32(64)
                        + h32 * fx.Int32(16)
                        + n16
                    )
                    raw_w.append((_load(s1, off), _load(s1, off + fx.Int32(32))))

            valid = []
            raw_a = []
            a_off = []
            for ms in range_constexpr(M_SUBS):
                row0 = fx.Int32(ms * 32)
                vm = row0 + l32 < cnt
                valid.append(vm)
                a_off.append(row0 * fx.Int32(H // 4) + lane * fx.Int32(4))
                s_off = row0 * fx.Int32(6) + lane
                raw_a.append(
                    [_load(sg, s_off + fx.Int32(kb * 64), mask=vm) for kb in range(3)]
                )
            w_off = [
                ((n32 + fx.Int32(ns)) * fx.Int32(2) + n_hi) * fx.Int32(H * 2)
                + h32 * fx.Int32(64)
                + n16 * fx.Int32(4)
                for ns in range_constexpr(N_SUBS)
            ]

            def load_w(k64: int):
                return [
                    _load(w1, w_off[ns], 4, soffset_bytes=k64 * 512)
                    for ns in range(N_SUBS)
                ]

            def load_a(k64: int):
                res = []
                for ms in range_constexpr(M_SUBS):
                    p = [
                        _load(
                            xg,
                            a_off[ms],
                            4,
                            mask=valid[ms],
                            soffset_bytes=k64 * 2048 + half * 1024,
                        )
                        for half in range(2)
                    ]
                    res.append(
                        Vec.from_elements(
                            [p[0][j] for j in range(4)] + [p[1][j] for j in range(4)],
                            fx.Int32,
                        )
                    )
                return res

            w_q = {k: load_w(k) for k in range_constexpr(LA)}
            a_q = {k: load_a(k) for k in range_constexpr(LA)}
            fx.rocdl.sched_barrier(0)
            sw = [
                [_v_perm_b32(*raw_w[ns * 3 + kb][::-1], sel) for kb in range(3)]
                for ns in range(N_SUBS)
            ]
            sa = [
                [valid[ms].select(q, fx.Int32(ONE_SCALE)) for q in raw_a[ms]]
                for ms in range(M_SUBS)
            ]
            accs = [[None] * N_SUBS for _ in range(M_SUBS)]
            for k64 in range_constexpr(K_STEPS):
                if const_expr(k64 + LA < K_STEPS):
                    w_q[k64 + LA] = load_w(k64 + LA)
                    a_q[k64 + LA] = load_a(k64 + LA)
                fx.rocdl.sched_barrier(0)
                for ms in range_constexpr(M_SUBS):
                    for ns in range_constexpr(N_SUBS):
                        accs[ms][ns] = _mfma32_fp4_fp8(
                            w_q[k64][ns],
                            a_q[k64][ms],
                            accs[ms][ns],
                            sw[ns][k64 // 4],
                            sa[ms][k64 // 4],
                            k64 % 4,
                        )
                fx.rocdl.sched_barrier(0)

            actg = _rsrc(arg_actg + fx.Int64(blk) * fx.Int64(BM * INTER), BM * INTER)
            asg = _rsrc(
                arg_asg + fx.Int64(blk) * fx.Int64(BM * INTER // 32),
                BM * INTER // 32,
            )
            peer = lane ^ fx.Int32(32)
            is_h0 = h32 == fx.Int32(0)
            for ms in range_constexpr(M_SUBS):
                row0 = fx.Int32(ms * 32)
                sbs = []
                o_off = (
                    row0 * fx.Int32(INTER // 4)
                    + n32 * fx.Int32(256)
                    + lane * fx.Int32(4)
                )
                for ns in range_constexpr(N_SUBS):
                    v = Vec(accs[ms][ns])
                    act = []
                    for i in range_constexpr(0, 16, 2):
                        act += _clamped_relu2_pair(
                            fx.Float32(v[i]), fx.Float32(v[i + 1])
                        )
                    am = _max_nonneg(act)
                    am = _maxnum(
                        am.bitcast(fx.Float32),
                        _ds_bpermute_i32(peer, am).bitcast(fx.Float32),
                    )
                    sb, rescale = _e8m0_and_rescale_from_amax(am)
                    sbs.append(sb)
                    d = []
                    for g in range_constexpr(4):
                        lo = _e4m3_pair(act[4 * g] * rescale, act[4 * g + 1] * rescale)
                        hi = _e4m3_pair(
                            act[4 * g + 2] * rescale, act[4 * g + 3] * rescale
                        )
                        d.append(lo | (hi << fx.Int32(16)))
                    # Lane pair (row, h32) holds dwords 0,2,4,6 and 1,3,5,7 of
                    # the row's 32 bytes. Swap so each lane owns 16 bytes.
                    p0 = _ds_bpermute_i32(peer, is_h0.select(d[2], d[0]))
                    p1 = _ds_bpermute_i32(peer, is_h0.select(d[3], d[1]))
                    buffer_ops.buffer_store(
                        Vec.from_elements(
                            [
                                is_h0.select(d[0], p0),
                                is_h0.select(p0, d[2]),
                                is_h0.select(d[1], p1),
                                is_h0.select(p1, d[3]),
                            ],
                            fx.Int32,
                        ),
                        actg,
                        o_off + fx.Int32(ns * 256),
                        mask=valid[ms],
                    )
                    fx.rocdl.sched_barrier(0)
                if valid[ms] & is_h0:
                    sb4 = (
                        sbs[0]
                        | (sbs[1] << fx.Int32(8))
                        | (sbs[2] << fx.Int32(16))
                        | (sbs[3] << fx.Int32(24))
                    )
                    # [kb, row, 8 scales]. This wave has four of the eight.
                    buffer_ops.buffer_store(
                        sb4,
                        asg,
                        row0 * fx.Int32(INTER // 128)
                        + (n32 // fx.Int32(8)) * fx.Int32(64)
                        + l32 * fx.Int32(2)
                        + (n32 // fx.Int32(4)) % fx.Int32(2),
                    )

    @flyc.jit
    def launch(
        a0: fx.Int64,
        a1: fx.Int64,
        a2: fx.Int64,
        a3: fx.Int64,
        a4: fx.Int64,
        a5: fx.Int64,
        a6: fx.Int64,
        a7: fx.Int64,
        a8: fx.Int64,
        max_blks: fx.Int32,
        gx: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(a0, a1, a2, a3, a4, a5, a6, a7, a8, max_blks).launch(
            grid=(gx, 1, 1), block=(128, 1, 1), stream=stream
        )

    return flyc.compile(
        launch,
        *([fx.Int64(0)] * 9),
        *([fx.Int32(1)] * 2),
        fx.Stream(0),
        compile_only=True,
    )


@functools.cache
def compile_w2(INTER: int):
    """GEMM2 on fragment-ordered activations and the weighted FP32 route scatter."""
    N_TILES = H // 256
    K_STEPS = INTER // 64
    K_SCB = INTER // 256
    W_BYTES = H * (INTER // 2)
    S_BYTES = H * (INTER // 32)
    # One 32x32 FP32 tile with a padding word per row, then 32 route ids.
    ROW_F = 33
    WAVE_LDS = 32 * ROW_F * 4 + 128

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, 2 * WAVE_LDS, 16]

    @flyc.kernel(name=f"ml5_pff2_i{INTER}", known_block_size=[128, 1, 1])
    def kernel(
        arg_actg: fx.Int64,
        arg_asg: fx.Int64,
        arg_w2: fx.Int64,
        arg_s2: fx.Int64,
        arg_blk_expert: fx.Int64,
        arg_blk_start: fx.Int64,
        arg_blk_count: fx.Int64,
        arg_total_blks: fx.Int64,
        arg_sorted_routes: fx.Int64,
        arg_sorted_wt: fx.Int64,
        arg_down: fx.Int64,
        routes: fx.Int32,
        max_blks: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave = tid // 64
        lane = tid % 64
        raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        lds = fx.Int32(fx.ptrtoint(raw)) + wave * fx.Int32(WAVE_LDS)
        lds_rid = lds + fx.Int32(32 * ROW_F * 4)
        total = _scalar(arg_total_blks, fx.Int32(0), 4)
        blk, n_blk, ok = _block(total, N_TILES)
        if ok:
            nb = max_blks * fx.Int32(4)
            e = _scalar(arg_blk_expert, blk, nb)
            start = _scalar(arg_blk_start, blk, nb)
            cnt = _scalar(arg_blk_count, blk, nb)
            l32 = lane % 32
            h32 = lane // 32
            n_hi = l32 // 16
            n16 = l32 % 16
            w2 = _rsrc(arg_w2 + fx.Int64(e) * fx.Int64(W_BYTES), W_BYTES)
            s2 = _rsrc(arg_s2 + fx.Int64(e) * fx.Int64(S_BYTES), S_BYTES)
            actg = _rsrc(arg_actg + fx.Int64(blk) * fx.Int64(BM * INTER), BM * INTER)
            asg = _rsrc(
                arg_asg + fx.Int64(blk) * fx.Int64(BM * INTER // 32),
                BM * INTER // 32,
            )
            at = fx.Int64(start) * fx.Int64(4)
            sr = _rsrc(arg_sorted_routes + at, BM * 4)
            swt = _rsrc(arg_sorted_wt + at, BM * 4)
            down = _rsrc(arg_down, routes * fx.Int32(H * 4))
            n32 = (n_blk * fx.Int32(2) + wave) * fx.Int32(N_SUBS)
            sel_w = fx.Int32(0x06020400) + n_hi * fx.Int32(0x01010101)
            sel_a = fx.Int32(0x06040200) + h32 * fx.Int32(0x01010101)

            valid = []
            a_off = []
            as_off = []
            for ms in range_constexpr(M_SUBS):
                row0 = fx.Int32(ms * 32)
                valid.append(row0 + l32 < cnt)
                a_off.append(row0 * fx.Int32(INTER // 4) + lane * fx.Int32(4))
                as_off.append(row0 * fx.Int32(INTER // 128) + l32 * fx.Int32(2))
            w_off = [
                ((n32 + fx.Int32(ns)) * fx.Int32(2) + n_hi) * fx.Int32(INTER * 2)
                + h32 * fx.Int32(64)
                + n16 * fx.Int32(4)
                for ns in range_constexpr(N_SUBS)
            ]
            s_off = [
                (n32 + fx.Int32(ns)) * fx.Int32(K_SCB * 64) + h32 * fx.Int32(16) + n16
                for ns in range_constexpr(N_SUBS)
            ]

            def load_w(k64: int):
                return [
                    _load(w2, w_off[ns], 4, soffset_bytes=k64 * 512)
                    for ns in range(N_SUBS)
                ]

            def load_a(k64: int):
                res = []
                for ms in range_constexpr(M_SUBS):
                    p = [
                        _load(
                            actg,
                            a_off[ms],
                            4,
                            mask=valid[ms],
                            soffset_bytes=k64 * 2048 + half * 1024,
                        )
                        for half in range(2)
                    ]
                    res.append(
                        Vec.from_elements(
                            [p[0][j] for j in range(4)] + [p[1][j] for j in range(4)],
                            fx.Int32,
                        )
                    )
                return res

            def load_scales(kb: int):
                sw = [
                    (
                        _load(s2, s_off[ns], soffset_bytes=kb * 256),
                        _load(s2, s_off[ns] + fx.Int32(32), soffset_bytes=kb * 256),
                    )
                    for ns in range(N_SUBS)
                ]
                sa = [
                    _load(asg, as_off[ms], 2, mask=valid[ms], soffset_bytes=kb * 256)
                    for ms in range(M_SUBS)
                ]
                return sw, sa

            s_q = {0: load_scales(0)}
            w_q = {k: load_w(k) for k in range_constexpr(LA)}
            a_q = {k: load_a(k) for k in range_constexpr(LA)}
            accs = [[None] * N_SUBS for _ in range(M_SUBS)]
            rid = []
            wt = []
            sw, sa = [], []
            for k64 in range_constexpr(K_STEPS):
                if const_expr(k64 % 4 == 0 and k64 // 4 + 1 < K_SCB):
                    s_q[k64 // 4 + 1] = load_scales(k64 // 4 + 1)
                if const_expr(k64 + LA < K_STEPS):
                    w_q[k64 + LA] = load_w(k64 + LA)
                    a_q[k64 + LA] = load_a(k64 + LA)
                if const_expr(k64 == K_STEPS - 4):
                    for ms in range_constexpr(M_SUBS):
                        row = fx.Int32(ms * 32) + l32
                        rid.append(_load(sr, row, mask=valid[ms]))
                        wt.append(_load(swt, row, dtype=fx.Float32, mask=valid[ms]))
                fx.rocdl.sched_barrier(0)
                if const_expr(k64 % 4 == 0):
                    raw_w, raw_a = s_q[k64 // 4]
                    sw = [_v_perm_b32(d1, d0, sel_w) for d0, d1 in raw_w]
                    sa = [
                        valid[ms].select(
                            _v_perm_b32(
                                fx.Int32(raw_a[ms][1]),
                                fx.Int32(raw_a[ms][0]),
                                sel_a,
                            ),
                            fx.Int32(ONE_SCALE),
                        )
                        for ms in range(M_SUBS)
                    ]
                for ms in range_constexpr(M_SUBS):
                    for ns in range_constexpr(N_SUBS):
                        accs[ms][ns] = _mfma32_fp4_fp8(
                            w_q[k64][ns],
                            a_q[k64][ms],
                            accs[ms][ns],
                            sw[ns],
                            sa[ms],
                            k64 % 4,
                        )
                fx.rocdl.sched_barrier(0)

            r_loc = lane // 8
            c_loc = lane % 8
            for ms in range_constexpr(M_SUBS):
                if h32 == fx.Int32(0):
                    fx.ptr_store(rid[ms], _lds_ptr(lds_rid, T.i32, l32 * fx.Int32(4)))
                for ns in range_constexpr(N_SUBS):
                    v = Vec(accs[ms][ns])
                    for g in range_constexpr(4):
                        at4 = l32 * fx.Int32(ROW_F * 4) + (
                            fx.Int32(g * 8) + h32 * fx.Int32(4)
                        ) * fx.Int32(4)
                        for r in range_constexpr(4):
                            fx.ptr_store(
                                fx.Float32(v[4 * g + r]) * wt[ms],
                                _lds_ptr(lds, T.f32, at4 + fx.Int32(r * 4)),
                            )
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    col = (n32 + fx.Int32(ns)) * fx.Int32(32)
                    for it in range_constexpr(4):
                        rr = fx.Int32(it * 8) + r_loc
                        if fx.Int32(ms * 32) + rr < cnt:
                            to = fx.Int32(
                                fx.ptr_load(
                                    _lds_ptr(lds_rid, T.i32, rr * fx.Int32(4)),
                                    result_type=T.i32,
                                )
                            )
                            at4 = rr * fx.Int32(ROW_F * 4) + c_loc * fx.Int32(16)
                            f = [
                                fx.Float32(
                                    fx.ptr_load(
                                        _lds_ptr(lds, T.f32, at4 + fx.Int32(j * 4)),
                                        result_type=T.f32,
                                    )
                                )
                                for j in range_constexpr(4)
                            ]
                            buffer_ops.buffer_store(
                                Vec.from_elements(f, fx.Float32),
                                down,
                                to * fx.Int32(H) + col + c_loc * fx.Int32(4),
                            )
                    fx.rocdl.s_waitcnt(lgkmcnt=0)

    @flyc.jit
    def launch(
        a0: fx.Int64,
        a1: fx.Int64,
        a2: fx.Int64,
        a3: fx.Int64,
        a4: fx.Int64,
        a5: fx.Int64,
        a6: fx.Int64,
        a7: fx.Int64,
        a8: fx.Int64,
        a9: fx.Int64,
        a10: fx.Int64,
        routes: fx.Int32,
        max_blks: fx.Int32,
        gx: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, routes, max_blks).launch(
            grid=(gx, 1, 1), block=(128, 1, 1), stream=stream
        )

    return flyc.compile(
        launch,
        *([fx.Int64(0)] * 11),
        *([fx.Int32(1)] * 3),
        fx.Stream(0),
        compile_only=True,
    )


def fused_mxfp4_experts_fragment(
    x: torch.Tensor,
    w1_sh: torch.Tensor,
    s1_sh: torch.Tensor,
    w2_sh: torch.Tensor,
    s2_sh: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    clamp_scale: float = 16.0,
    *,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Drop-in for fused_mxfp4_experts_prefill_flydsl."""
    tokens = x.shape[0]
    inter = w1_sh.shape[1]
    routes = tokens * topk_ids.shape[1]
    assert w1_sh.shape[0] == E and x.shape[1] == H and topk_ids.shape[1] == 10
    assert x.dtype == torch.bfloat16 and clamp_scale == 16.0
    assert topk_ids.dtype == torch.int32 and topk_weights.dtype == torch.float32
    x = x.contiguous()
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.contiguous()
    if output is None:
        output = torch.empty_like(x)
    assert output.shape == x.shape and output.is_contiguous()
    if not tokens:
        return output

    st = torch.cuda.current_stream(x.device)
    max_blks = (routes + BM - 1) // BM + E
    chunk = (routes + NUM_PARTS - 1) // NUM_PARTS
    per_xcd = (max_blks + 7) // 8

    def u8(*shape):
        return x.new_empty(shape, dtype=torch.uint8)

    def i32(n):
        return topk_ids.new_empty(n)

    xq, xs = u8(tokens, H), u8(tokens, H // 32)
    xg, sg = u8(max_blks, BM * H), u8(max_blks, 1536)
    actg, asg = u8(max_blks, BM * inter), u8(max_blks, BM * inter // 32)
    partials, row_off = i32(NUM_PARTS * E), i32(E)
    b_expert, b_start, b_count = i32(max_blks), i32(max_blks), i32(max_blks)
    total = i32(1)
    s_routes, s_tok = i32(routes), i32(routes)
    s_wt = topk_weights.new_empty(routes)
    down = topk_weights.new_empty((routes, H))

    def ptrs(*ts):
        return [t.data_ptr() for t in ts]

    compile_prefill_quant_hist(E=E, H=H, NUM_PARTS=NUM_PARTS)(
        *ptrs(x, xq, xs, topk_ids, partials),
        routes, tokens, chunk, NUM_PARTS + (tokens + 1) // 2, st,
    )  # fmt: skip
    compile_prefill_scan_blocks(E=E, BM=BM, NUM_PARTS=NUM_PARTS)(
        *ptrs(partials, row_off, b_expert, b_start, b_count, total), max_blks, st
    )
    compile_prefill_scatter_routes(E=E, TOPK=10, NUM_PARTS=NUM_PARTS)(
        *ptrs(topk_ids, topk_weights, partials, row_off, s_routes, s_tok, s_wt),
        routes, chunk, st,
    )  # fmt: skip
    compile_gather()(
        *ptrs(xq, xs, b_start, b_count, total, s_tok, xg, sg),
        tokens, max_blks, 8 * per_xcd, st,
    )  # fmt: skip
    compile_w1(inter)(
        *ptrs(xg, sg, w1_sh, s1_sh, b_expert, b_count, total, actg, asg),
        max_blks, 8 * per_xcd * (inter // 256), st,
    )  # fmt: skip
    compile_w2(inter)(
        *ptrs(actg, asg, w2_sh, s2_sh, b_expert, b_start, b_count, total),
        *ptrs(s_routes, s_wt, down),
        routes, max_blks, 8 * per_xcd * (H // 256), st,
    )  # fmt: skip
    compile_prefill_sum_top10(H=H)(*ptrs(down, topk_ids, output), tokens, st)
    return output
