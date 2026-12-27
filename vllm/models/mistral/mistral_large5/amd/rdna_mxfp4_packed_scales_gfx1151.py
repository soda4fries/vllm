# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1151 routed MXFP4 experts with losslessly packed E8M0 scales.

The released MXFP4 experts keep one E8M0 byte per 32 weights, 5.9% of W1's
bytes. The zero-skipping W2 reads every scale of a routed expert but only
the nonzero K columns, so there scales are about 14% of the traffic. Within a
row the exponents almost always span at most four consecutive values. Store
them as a base byte per row plus 2-bit offsets:

  W1  [E, 4096, 2] int32   per row: 24 offsets (48 bits), base byte, zero byte
  W2  [E, 33, 768] uint8   leaf l < 32: per 8 channels, the 16-bit offset words of
                           K groups l, l + 32, l + 64, l + 96; row 32: base bytes

A wider row keeps its original scales: its base byte is zero and its lane
reads the unpacked tensor. A W2 lane covers eight rows, which escape together.
An all-zero weight block has a free exponent (every product is a signed zero),
so it takes the row's base.

The kernels are the released W1 WMMA (W1 GEMV at M <= 4) and W2 zero-skip kernels
with only the scale loads replaced. The reconstructed exponents, products, sums and
order are the same, so outputs match bit for bit.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import math as fmath

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from .flydsl_moe_common_gfx1151 import (
    _NEG_2_LOG2E,
    _activate_hw,
    _decode_mxfp4_word_fast,
    _make_b_pair_gfx11,
    _make_mxfp4_perm_tables,
    _pack_bf16_pair,
    _perm,
    _raw_load_i32,
    _raw_load_v4i32,
    _raw_store_v4i32,
    _wmma_bf16_gfx11,
    flydsl_compact_sort,
    flydsl_sum_top10,
)
from .rdna_mxfp4_flydsl import _raw_load_v2i32
from .rdna_mxfp4_zskip_gfx1151 import (
    _ROUTE_DIRECT,
    _ROUTE_GROUPS,
    _ROUTE_SORTED,
    _ballot32,
    _ctz32,
    _decode_ch8_f32,
    _popcnt32,
    _raw_load_u16_as_i32,
    _readlane_i32,
    _rot4,
)

W2_SCALE_BYTES = 33 * 768


def _spread(code8):
    """Four 2-bit offsets in bits 0..7 -> one per byte."""
    return (code8 | (code8 << 6) | (code8 << 12) | (code8 << 18)) & 0x03030303


def w1_escapes(p1: torch.Tensor) -> bool:
    return bool(((p1[..., 1] >> 16) & 255 == 0).any())


def _offsets(w: torch.Tensor, s: torch.Tensor, lane_rows: int):
    """Row base exponents, 2-bit offsets and which rows fit them.

    Returns None if a live exponent leaves 2..252, the range of the fast decode
    path of the released W1 (its slow path is not part of these kernels).
    """
    s = s.long()
    zero = ((w & 0x77).view(*s.shape, 16) == 0).all(-1)
    lo = torch.where(zero, 255, s).amin(-1, keepdim=True)
    hi = torch.where(zero, 0, s).amax(-1, keepdim=True)
    if (lo < 2).any() or (hi > 252).any():
        return None
    base = torch.where(lo == 255, 127, lo)  # every block of the row is zero
    code = torch.where(zero, 0, s - base)
    fits = (code <= 3).all(-1).view(len(s), -1, lane_rows).all(-1, keepdim=True)
    fits = fits.expand(-1, -1, lane_rows).reshape(len(s), -1, 1)
    code = torch.where(fits, code, 0)
    base = torch.where(fits, base, 0)
    return base.squeeze(-1), code, fits


@torch.no_grad()
def pack_scales(
    w1: torch.Tensor, s1: torch.Tensor, w2: torch.Tensor, s2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, int] | None:
    """Pack row-major `[E, N, K / 32]` scales. None keeps the released kernels.

    Also returns how many rows kept their original scales.
    """
    e = w1.shape[0]
    if (
        w1.shape != (e, 4096, 384)
        or s1.shape != (e, 4096, 24)
        or w2.shape != (e, 768, 2048)
        or s2.shape != (e, 768, 128)
    ):
        return None
    dev = s1.device
    p1 = torch.empty((e, 4096, 2), dtype=torch.int32, device=dev)
    p2 = torch.empty((e, 33, 768), dtype=torch.uint8, device=dev)
    kept = 0
    for a in range(0, e, 16):
        c = slice(a, min(a + 16, e))
        n = c.stop - c.start
        up, down = _offsets(w1[c], s1[c], 1), _offsets(w2[c], s2[c], 8)
        if up is None or down is None:
            return None
        base, code, fits = up
        kept += int((~fits).sum())
        word = (code << (torch.arange(24, device=dev) * 2)).sum(-1) | (base << 48)
        p1[c, :, 0] = _as_i32(word & 0xFFFFFFFF)
        p1[c, :, 1] = _as_i32(word >> 32)
        base, code, fits = down  # [n, 768], [n, 768, 128]
        kept += int((~fits).sum())
        code = code.view(n, 96, 8, 4, 32)  # lane, channel, step, leaf
        chan = (torch.arange(8, device=dev) * 2).view(8, 1, 1)
        words = (code << chan).sum(2).permute(0, 3, 1, 2)  # leaf, lane, step
        packed = torch.stack((words & 255, words >> 8), -1).to(torch.uint8)
        p2[c, :32] = packed.reshape(n, 32, 768)
        p2[c, 32] = base.to(torch.uint8)
    return p1, p2, kept


def _as_i32(word: torch.Tensor) -> torch.Tensor:
    return torch.where(word >= 1 << 31, word - (1 << 32), word).to(torch.int32)


@functools.cache
def _build_w1_packed(WAVES: int, MAX_MT: int):
    """Up projection `[4096, 768]` plus clamped ReLU^2 for one expert tile.

    Same 16x16x16 BF16 WMMA chain in ascending K as `_build_wmma1151_v3`. Each
    workgroup walks tiles `y, y + stride, ...` so that the launch covers the
    worst case of one tile per route without a workgroup for every empty slot.
    """
    N, K, BK, STEPS = 4096, 768, 256, 3
    assert MAX_MT in (1, 3) and N % (WAVES * 16) == 0
    W_AUX = 6  # slc | dlc: stream weights past the MALL
    TILE_M = MAX_MT * 16
    THREADS = WAVES * 32
    GRID_X = N // (WAVES * 16)
    ROW_B = K // 2

    # LDS dwords: W tiles, 16 rows of 256 BF16 inputs, route and row ids.
    W_ROW_DW, X_ROW_DW = 36, 132
    W_TILE_DW = 16 * W_ROW_DW
    X_BASE_DW = WAVES * W_TILE_DW
    RT_BASE_DW = X_BASE_DW + 16 * X_ROW_DW
    ROW_BASE_DW = RT_BASE_DW + 48
    TOTAL_LDS_DW = ROW_BASE_DW + 48

    @flyc.kernel
    def mxfp4_w1_packed_gfx1151(
        a: fx.Tensor,
        w: fx.Tensor,
        p: fx.Tensor,
        s: fx.Tensor,
        out: fx.Tensor,
        tile_meta: fx.Tensor,
        tile_off: fx.Tensor,
        sorted_routes: fx.Tensor,
        num_tiles: fx.Tensor,
        clamp: fx.Float32,
        inv_clamp: fx.Float32,
        neg_2log2e_inv_clamp: fx.Float32,
        stride: fx.Int32,
    ):
        ap, wp, pp, sp, op, tmeta, toff, sroutes, ntiles_p = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (
                a,
                w,
                p,
                s,
                out,
                tile_meta,
                tile_off,
                sorted_routes,
                num_tiles,
            )
        ]

        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_arr = shared.allocate(fx.Array[fx.Int32, TOTAL_LDS_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((TOTAL_LDS_DW,), (1,)))

        tid = fx.thread_idx.x
        wk = tid // 32
        lane = tid % 32
        cc = lane % 16
        half = lane // 16
        w_lds = wk * W_TILE_DW
        n_base = (fx.block_idx.x * WAVES + wk) * 16

        # Full 128B-line coalesced W load: 4 rows/load x 8 lanes/row (128 B/row).
        w_r = lane // 8
        w_c = lane % 8

        def barrier():
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        def stage_routes(base_off, t_cnt):
            for r_it in range(tid, TILE_M, THREADS):
                if r_it < t_cnt:
                    rt_i = _raw_load_i32(sroutes, (base_off + r_it) * 4, 0, 0)
                    fx.ptr_store(rt_i, smem_ptr + (RT_BASE_DW + r_it))
                    row = (rt_i * 52429) >> 19  # rt_i // 10
                    fx.ptr_store(row, smem_ptr + (ROW_BASE_DW + r_it))
                else:
                    fx.ptr_store(fx.Int32(0), smem_ptr + (RT_BASE_DW + r_it))
                    fx.ptr_store(fx.Int32(0), smem_ptr + (ROW_BASE_DW + r_it))
            barrier()

        def store_zeros(t_cnt):
            z4 = fx.Vector.from_elements([fx.Int32(0)] * 4, fx.Int32)
            for mt in range_constexpr(MAX_MT):
                m_idx = mt * 16 + cc
                if m_idx < t_cnt:
                    rt = smem[RT_BASE_DW + m_idx]
                    _raw_store_v4i32(op, (rt * N + n_base + half * 8) * 2, z4, 0)

        def run_tile(e, base_off, t_cnt):
            row0 = e * N + n_base
            w_off = (row0 + w_r) * ROW_B + w_c * 16

            def issue_w(step):
                return [
                    _raw_load_v4i32(wp, w_off, step * (BK // 2) + 4 * g * ROW_B, W_AUX)
                    for g in range_constexpr(4)
                ]

            def store_w(regs):
                for g in range_constexpr(4):
                    dst = w_lds + (4 * g + w_r) * W_ROW_DW + w_c * 4
                    fx.ptr_store(regs[g], smem_ptr + dst)

            # Row word: 24 two-bit exponent offsets, then the row's base byte.
            p_word = _raw_load_v2i32(pp, (row0 + cc) * 8, 0)
            p_lo, p_hi = p_word[0], p_word[1]
            p_base = _perm(0, p_hi, 0x02020202)
            packed = p_base != fx.Int32(0)
            stage_routes(base_off, t_cnt)

            def step_scales(step: int, sw):
                """Exponent bytes of this step's eight 32-wide blocks."""
                if packed:
                    code = p_hi if const_expr(step == 2) else p_lo >> (16 * step)
                    sw[0] = p_base + _spread(code & 255)
                    sw[1] = p_base + _spread((code >> 8) & 255)
                else:
                    raw = _raw_load_v2i32(sp, (row0 + cc) * 24 + step * 8, 0)
                    sw[0] = raw[0]
                    sw[1] = raw[1]

            def load_x(step: int, mt: int, rows):
                for cid in range(tid, rows << 5, THREADS):
                    xr = cid >> 5
                    xc = cid & 31
                    x_row = smem[ROW_BASE_DW + mt * 16 + xr]
                    xv = _raw_load_v4i32(
                        ap, x_row * (K * 2) + step * (BK * 2) + (xc << 4), 0, 0
                    )
                    dst = X_BASE_DW + xr * X_ROW_DW + (xc << 2)
                    fx.ptr_store(xv, smem_ptr + dst)

            def x_frag(off):
                return fx.Vector.from_elements(
                    [smem[off + i] for i in range_constexpr(8)], fx.Int32
                )

            def compute(sw, acc, rows):
                x_row = X_BASE_DW + (cc < rows).select(cc, fx.Int32(0)) * X_ROW_DW
                for kb in range(BK // 32):
                    xf0 = x_frag(x_row + kb * 16)
                    xf1 = x_frag(x_row + kb * 16 + 8)
                    # pack_scales checked that live exponents are in 2..252.
                    word = ((kb >> 2) != 0).select(sw[1], sw[0])
                    tables = _make_mxfp4_perm_tables((word >> ((kb & 3) * 8)) & 255)
                    off = w_lds + cc * W_ROW_DW + kb * 4 + half * 2
                    raw8 = _decode_mxfp4_word_fast(
                        smem[off], *tables
                    ) + _decode_mxfp4_word_fast(smem[off + 1], *tables)
                    wf0, wf1 = _make_b_pair_gfx11(raw8, half)
                    acc.store(_wmma_bf16_gfx11(wf0, xf0, acc.load()))
                    acc.store(_wmma_bf16_gfx11(wf1, xf1, acc.load()))

            def store_act(acc, mt: int):
                # Pack even and odd WMMA columns across wave halves so each
                # lane writes eight consecutive values.
                act = [
                    _activate_hw(acc[j], clamp, inv_clamp, neg_2log2e_inv_clamp)
                    for j in range_constexpr(8)
                ]
                q = [
                    _pack_bf16_pair(act[2 * j], act[2 * j + 1])
                    for j in range_constexpr(4)
                ]
                first = half == 0
                r0 = first.select(q[2], q[0]).shuffle_xor(16, 32)
                r1 = first.select(q[3], q[1]).shuffle_xor(16, 32)
                ev0, ev1 = first.select(q[0], r0), first.select(q[1], r1)
                od0, od1 = first.select(r0, q[2]), first.select(r1, q[3])
                v_out = fx.Vector.from_elements(
                    [
                        _perm(od0, ev0, 0x05040100),
                        _perm(od0, ev0, 0x07060302),
                        _perm(od1, ev1, 0x05040100),
                        _perm(od1, ev1, 0x07060302),
                    ],
                    fx.Int32,
                )
                m_idx = mt * 16 + cc
                if m_idx < t_cnt:
                    rt = smem[RT_BASE_DW + m_idx]
                    _raw_store_v4i32(op, (rt * N + n_base + half * 8) * 2, v_out, 0)

            def run_tier(active_mt: int):
                accs = [
                    fx.make_rmem_tensor(8, fx.Float32)
                    for _ in range_constexpr(active_mt)
                ]
                rows = []
                for mt in range_constexpr(active_mt):
                    accs[mt].fill(0)
                    rem = t_cnt - fx.Int32(mt * 16)
                    rows.append((rem > fx.Int32(16)).select(fx.Int32(16), rem))
                sw = fx.make_rmem_tensor(2, fx.Int32)
                for step in range_constexpr(STEPS):
                    w_regs = issue_w(step)
                    load_x(step, 0, rows[0])
                    store_w(w_regs)
                    barrier()
                    step_scales(step, sw)
                    compute(sw, accs[0], rows[0])
                    for mt in range_constexpr(1, active_mt):
                        barrier()
                        load_x(step, mt, rows[mt])
                        barrier()
                        compute(sw, accs[mt], rows[mt])
                    if const_expr(step + 1 < STEPS):
                        barrier()
                for mt in range_constexpr(active_mt):
                    store_act(accs[mt], mt)

            if const_expr(MAX_MT == 1):
                run_tier(1)
            else:
                if t_cnt <= 16:
                    run_tier(1)
                elif t_cnt <= 32:
                    run_tier(2)
                else:
                    run_tier(3)

        ntiles = fx.rocdl.s_buffer_load(ntiles_p, 0)
        for tile_idx in range(fx.block_idx.y, ntiles, stride):
            meta = fx.rocdl.s_buffer_load(tmeta, tile_idx)
            base_off = fx.rocdl.s_buffer_load(toff, tile_idx)
            e = meta >> 16
            t_cnt = meta & 65535
            barrier()  # the previous tile still reads its route ids
            if e < 0:
                stage_routes(base_off, t_cnt)
                store_zeros(t_cnt)
            else:
                run_tile(e, base_off, t_cnt)

    @flyc.jit
    def go(
        a: fx.Tensor,
        w: fx.Tensor,
        p: fx.Tensor,
        s: fx.Tensor,
        out: fx.Tensor,
        tile_meta: fx.Tensor,
        tile_off: fx.Tensor,
        sorted_routes: fx.Tensor,
        num_tiles: fx.Tensor,
        clamp: fx.Float32,
        inv_clamp: fx.Float32,
        neg_2log2e_inv_clamp: fx.Float32,
        stride: fx.Int32,
        stream: fx.Stream,
    ):
        mxfp4_w1_packed_gfx1151(
            a,
            w,
            p,
            s,
            out,
            tile_meta,
            tile_off,
            sorted_routes,
            num_tiles,
            clamp,
            inv_clamp,
            neg_2log2e_inv_clamp,
            stride,
        ).launch(grid=(GRID_X, stride), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, go)


@functools.cache
def _build_w2_packed(ROUTE_MODE: int = _ROUTE_SORTED, WAVES: int = 8):
    """`_build_zskip_w2_fma` with one 8-byte scale load per leaf.

    One route per tile, 32 leaves over 8 or 16 waves, eight channels per lane.
    """
    CH, N, K = 8, 768, 4096
    LEAVES_PER_WAVE, BATCH_K = 32 // WAVES, 8
    BN_WG = 32 * CH
    THREADS = WAVES * 32
    # Two accumulator slots per lane, reused for the partial sums of the waves.
    # With 16 waves of two leaves the first leaf stays in registers.
    ACC_LDS_DW = 2 * CH * 8 * 32
    # slc | dlc streams a single row's weights past the MALL. Otherwise the outputs,
    # which the reduction reads once.
    W_AUX, OUT_AUX = (6, 0) if WAVES == 16 else (0, 6)

    @flyc.kernel
    def mxfp4_w2_packed_gfx1151(
        a: fx.Tensor,
        w_km: fx.Tensor,
        p: fx.Tensor,
        s_km: fx.Tensor,
        out: fx.Tensor,
        ids: fx.Tensor,
        sorted_routes: fx.Tensor,
        weights: fx.Tensor,
    ):
        ap, wp, pp, sp, op, idp, srtp, wtp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (a, w_km, p, s_km, out, ids, sorted_routes, weights)
        ]

        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_arr = shared.allocate(fx.Array[fx.Int32, ACC_LDS_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((ACC_LDS_DW,), (1,)))

        bx = fx.block_idx.x
        tid = fx.thread_idx.x
        wk = tid // 32
        lane = tid % 32
        tile_idx = fx.block_idx.y
        if const_expr(ROUTE_MODE == _ROUTE_DIRECT):
            rt = tile_idx
            e = fx.rocdl.s_buffer_load(idp, rt)
        elif const_expr(ROUTE_MODE == _ROUTE_GROUPS):
            e = fx.rocdl.s_buffer_load(srtp, tile_idx * 2) >> 16
            rt = fx.rocdl.s_buffer_load(srtp, tile_idx * 2 + 1)
        else:
            rt = fx.rocdl.s_buffer_load(srtp, tile_idx)
            e = fx.rocdl.s_buffer_load(idp, rt)
        n_lane = bx * BN_WG + lane * CH
        dst_b = (rt * N + n_lane) * 4

        def load_f32(off):
            return smem[off].bitcast(fx.Float32)

        def store_f32(off, val):
            fx.ptr_store(val.bitcast(fx.Int32), smem_ptr + off)

        def fma(x, y, z):
            return fx.Float32(fmath.fma(x.ir_value(), y.ir_value(), z.ir_value()))

        def barrier():
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        if e < 0:
            if wk == 0:
                z4 = fx.Vector.from_elements([fx.Int32(0)] * 4, fx.Int32)
                _raw_store_v4i32(op, dst_b, z4, OUT_AUX)
                _raw_store_v4i32(op, dst_b + 16, z4, OUT_AUX)
        else:
            e_w_base = e * (K * (N // 2)) + n_lane // 2
            e_p_base = e * W2_SCALE_BYTES + n_lane
            # Base exponents of this lane's eight channels, all zero if escaped.
            p_base = _raw_load_v2i32(pp, e_p_base + 32 * N, 0)
            packed = p_base[0] != fx.Int32(0)
            col_base = n_lane >> 1
            a_base = rt * (K * 2)

            def load_w_col(k_global):
                return _raw_load_i32(wp, e_w_base + k_global * 384, 0, W_AUX)

            def load_scales(codes, leaf, sw):
                """Exponent bytes [step][lo, hi channels] of one leaf."""
                if packed:
                    for q in range_constexpr(4):
                        code = codes[q // 2] >> (16 * (q % 2))
                        sw[2 * q] = p_base[0] + _spread(code & 255)
                        sw[2 * q + 1] = p_base[1] + _spread((code >> 8) & 255)
                else:
                    for q in range_constexpr(4):
                        off = (e * 128 + leaf + q * 32) * N + n_lane
                        raw = _raw_load_v2i32(sp, off, 0)
                        sw[2 * q] = raw[0]
                        sw[2 * q + 1] = raw[1]

            def scale(sw, r: int, step: int):
                byte = (sw[2 * step + r // 4] >> (8 * (r % 4))) & 255
                return (byte << 23).bitcast(fx.Float32)

            acc_even = tid * CH
            acc_pair = (THREADS + tid) * CH
            t_s0 = fx.make_rmem_tensor(CH, fx.Float32)
            t_s1 = fx.make_rmem_tensor(CH, fx.Float32)
            t_s2 = fx.make_rmem_tensor(CH, fx.Float32)
            ev = fx.make_rmem_tensor(CH, fx.Float32)
            od = fx.make_rmem_tensor(CH, fx.Float32)
            d8_0 = fx.make_rmem_tensor(CH, fx.Float32)
            d8_1 = fx.make_rmem_tensor(CH, fx.Float32)
            first = fx.make_rmem_tensor(CH if WAVES == 16 else 1, fx.Float32)

            for li in range(LEAVES_PER_WAVE):
                leaf = wk * LEAVES_PER_WAVE + li
                codes = _raw_load_v2i32(pp, e_p_base + leaf * N, 0)
                for step in range(4):
                    g_idx = leaf + step * 32
                    # Only BF16 bits == 0x0000 (+0.0) are skipped; -0.0 (0x8000),
                    # NaN, Inf, and all nonzero values set their ballot bit.
                    xu = _raw_load_u16_as_i32(
                        ap, a_base + (g_idx * 32 + lane) * 2, 0, 0
                    )
                    x_bits = xu << 16
                    nz_mask = _ballot32(xu != fx.Int32(0))

                    k_g = g_idx * 32
                    d8_0.fill(0)
                    d8_1.fill(0)

                    if nz_mask != fx.Int32(0):
                        cur_q_r = fx.make_rmem_tensor(1, fx.Int32)
                        cur_q_r[0] = fx.Int32(-1)
                        rem_r = fx.make_rmem_tensor(1, fx.Int32)
                        rem_r[0] = nz_mask
                        ev.fill(0)
                        od.fill(0)

                        def flush_and_accum(bi, wi, cq_r, ev_t, od_t, d0_t, d1_t):
                            qi = bi >> 3
                            cq = cq_r[0]
                            if qi != cq:
                                if cq >= fx.Int32(0):
                                    if cq < fx.Int32(2):
                                        for r in range_constexpr(CH):
                                            d0_t[r] = d0_t[r] + (ev_t[r] + od_t[r])
                                    else:
                                        for r in range_constexpr(CH):
                                            d1_t[r] = d1_t[r] + (ev_t[r] + od_t[r])
                                    ev_t.fill(0)
                                    od_t.fill(0)
                                cq_r[0] = qi
                            wv = _decode_ch8_f32(wi)
                            xv = _readlane_i32(x_bits, bi).bitcast(fx.Float32)  # noqa: B023
                            if (bi & 1) == 0:
                                for r in range_constexpr(CH):
                                    ev_t[r] = fma(wv[r], xv, ev_t[r])
                            else:
                                for r in range_constexpr(CH):
                                    od_t[r] = fma(wv[r], xv, od_t[r])

                        def run_tail3(mask_v, cq_r, ev_t, od_t, d0_t, d1_t):
                            if mask_v != fx.Int32(0):
                                u0 = _ctz32(mask_v)
                                um1 = mask_v & (mask_v - fx.Int32(1))
                                uh1 = um1 != fx.Int32(0)
                                u1 = _ctz32(um1)
                                um2 = um1 & (um1 - fx.Int32(1))
                                uh2 = uh1 & (um2 != fx.Int32(0))
                                u2 = _ctz32(um2)
                                uw0 = load_w_col(k_g + u0)  # noqa: B023
                                uw1_r = fx.make_rmem_tensor(1, fx.Int32)
                                uw2_r = fx.make_rmem_tensor(1, fx.Int32)
                                if uh1:
                                    uw1_r[0] = load_w_col(k_g + u1)  # noqa: B023
                                if uh2:
                                    uw2_r[0] = load_w_col(k_g + u2)  # noqa: B023
                                fx.rocdl.sched_barrier(0)
                                flush_and_accum(u0, uw0, cq_r, ev_t, od_t, d0_t, d1_t)
                                if uh1:
                                    flush_and_accum(
                                        u1, uw1_r[0], cq_r, ev_t, od_t, d0_t, d1_t
                                    )
                                if uh2:
                                    flush_and_accum(
                                        u2, uw2_r[0], cq_r, ev_t, od_t, d0_t, d1_t
                                    )

                        w_buf = fx.make_rmem_tensor(BATCH_K, fx.Int32)
                        b_buf = fx.make_rmem_tensor(BATCH_K, fx.Int32)
                        n_iters = _popcnt32(nz_mask) >> 3
                        for _it in range(n_iters):
                            m_cur = rem_r[0]
                            for j in range_constexpr(BATCH_K):
                                bj = _ctz32(m_cur)
                                b_buf[j] = bj
                                m_cur = m_cur & (m_cur - fx.Int32(1))
                            rem_r[0] = m_cur
                            for j in range_constexpr(BATCH_K):
                                w_buf[j] = load_w_col(k_g + b_buf[j])
                            fx.rocdl.sched_barrier(0)
                            for j in range_constexpr(BATCH_K):
                                flush_and_accum(
                                    b_buf[j], w_buf[j], cur_q_r, ev, od, d8_0, d8_1
                                )

                        m_t = rem_r[0]
                        if m_t != fx.Int32(0):
                            if _popcnt32(m_t) >= fx.Int32(4):
                                qb0 = _ctz32(m_t)
                                qm1 = m_t & (m_t - fx.Int32(1))
                                qb1 = _ctz32(qm1)
                                qm2 = qm1 & (qm1 - fx.Int32(1))
                                qb2 = _ctz32(qm2)
                                qm3 = qm2 & (qm2 - fx.Int32(1))
                                qb3 = _ctz32(qm3)
                                rem_r[0] = qm3 & (qm3 - fx.Int32(1))
                                qw0 = load_w_col(k_g + qb0)
                                qw1 = load_w_col(k_g + qb1)
                                qw2 = load_w_col(k_g + qb2)
                                qw3 = load_w_col(k_g + qb3)
                                fx.rocdl.sched_barrier(0)
                                flush_and_accum(qb0, qw0, cur_q_r, ev, od, d8_0, d8_1)
                                flush_and_accum(qb1, qw1, cur_q_r, ev, od, d8_0, d8_1)
                                flush_and_accum(qb2, qw2, cur_q_r, ev, od, d8_0, d8_1)
                                flush_and_accum(qb3, qw3, cur_q_r, ev, od, d8_0, d8_1)
                            run_tail3(rem_r[0], cur_q_r, ev, od, d8_0, d8_1)

                        cq_f = cur_q_r[0]
                        if cq_f >= fx.Int32(0):
                            if cq_f < fx.Int32(2):
                                for r in range_constexpr(CH):
                                    d8_0[r] = d8_0[r] + (ev[r] + od[r])
                            else:
                                for r in range_constexpr(CH):
                                    d8_1[r] = d8_1[r] + (ev[r] + od[r])

                    if step == fx.Int32(0):
                        for r in range_constexpr(CH):
                            t_s0[r] = d8_0[r] + d8_1[r]
                    elif step == fx.Int32(1):
                        for r in range_constexpr(CH):
                            t_s1[r] = d8_0[r] + d8_1[r]
                    elif step == fx.Int32(2):
                        for r in range_constexpr(CH):
                            t_s2[r] = d8_0[r] + d8_1[r]
                    else:
                        for r in range_constexpr(CH):
                            d8_0[r] = d8_0[r] + d8_1[r]

                # Match the staggered FMA order in rdna_mxfp4_flydsl.py.
                sw = fx.make_rmem_tensor(8, fx.Int32)
                load_scales(codes, leaf, sw)
                for r in range_constexpr(CH):
                    col_r = col_base + (r // 2)
                    sh = ((col_r >> 2) + (col_r & 3)) & 3
                    bs = _rot4(*(scale(sw, r, q) for q in range_constexpr(4)), sh)
                    bt = _rot4(t_s0[r], t_s1[r], t_s2[r], d8_0[r], sh)
                    v = fx.Float32(0.0)
                    for q in range_constexpr(4):
                        v = fma(bt[q], bs[q], v)
                    d8_1[r] = v

                # Exact binary-tree leaf reduction, in t_s0 after the last leaf.
                if const_expr(WAVES == 16):
                    if li == fx.Int32(0):
                        for r in range_constexpr(CH):
                            first[r] = d8_1[r]
                    else:
                        for r in range_constexpr(CH):
                            t_s0[r] = first[r] + d8_1[r]
                elif (li & 1) == 0:
                    for r in range_constexpr(CH):
                        store_f32(acc_even + r, d8_1[r])
                elif li == fx.Int32(1):
                    for r in range_constexpr(CH):
                        store_f32(acc_pair + r, load_f32(acc_even + r) + d8_1[r])
                else:
                    for r in range_constexpr(CH):
                        t_s0[r] = load_f32(acc_pair + r) + (
                            load_f32(acc_even + r) + d8_1[r]
                        )

            barrier()
            for r in range_constexpr(CH):
                store_f32(wk * BN_WG + lane * CH + r, t_s0[r])
            barrier()
            if const_expr(WAVES == 16):
                if wk < fx.Int32(8):
                    pair = 2 * wk * BN_WG + lane * CH
                    for r in range_constexpr(CH):
                        low, high = load_f32(pair + r), load_f32(pair + BN_WG + r)
                        store_f32(pair + r, low + high)
                barrier()
            if wk == 0:
                wt = fx.rocdl.s_buffer_load(wtp, rt).bitcast(fx.Float32)
                vals = []
                for r in range_constexpr(CH):
                    part = [
                        load_f32(lane * CH + r + q * (WAVES // 8) * BN_WG)
                        for q in range_constexpr(8)
                    ]
                    left = (part[0] + part[1]) + (part[2] + part[3])
                    right = (part[4] + part[5]) + (part[6] + part[7])
                    vals.append(((left + right) * wt).bitcast(fx.Int32))
                for h in range_constexpr(2):
                    vec = fx.Vector.from_elements(vals[4 * h : 4 * h + 4], fx.Int32)
                    _raw_store_v4i32(op, dst_b + 16 * h, vec, OUT_AUX)

    @flyc.jit
    def go(
        a: fx.Tensor,
        w_km: fx.Tensor,
        p: fx.Tensor,
        s_km: fx.Tensor,
        out: fx.Tensor,
        ids: fx.Tensor,
        sorted_routes: fx.Tensor,
        weights: fx.Tensor,
        routes: fx.Int32,
        stream: fx.Stream,
    ):
        mxfp4_w2_packed_gfx1151(
            a, w_km, p, s_km, out, ids, sorted_routes, weights
        ).launch(grid=(N // BN_WG, routes), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, go)


def w2_packed_gemv(
    act: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    p2: torch.Tensor,
    topk_ids: torch.Tensor,
    groups: torch.Tensor | None,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    """Down projection at M <= 4. Same waves, grid and order as the E8M0 kernel."""
    down = torch.empty((len(act), 768), device=act.device, dtype=torch.float32)
    if groups is None:
        run = _build_w2_packed(_ROUTE_DIRECT, 16 if len(act) == 10 else 8)
    else:
        run = _build_w2_packed(_ROUTE_GROUPS)
    run(
        act.view(-1).view(torch.int32),
        w2.view(-1).view(torch.int32),
        p2.view(-1).view(torch.int32),
        s2.view(-1).view(torch.int32),
        down.view(-1),
        topk_ids.view(-1),
        (topk_ids if groups is None else groups).view(-1),
        topk_weights.view(-1),
        len(act),
        torch.cuda.current_stream(),
    )
    return down


def rdna_mxfp4_experts_packed_gfx1151(
    x: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    clamp_scale: float,
    output: torch.Tensor,
) -> torch.Tensor:
    """Multi-request decode at 5 <= M <= 48. W2 and S2 are the K-major copies."""
    tokens, hidden = x.shape
    routes = tokens * 10
    stream = torch.cuda.current_stream()
    waves, max_mt = (4, 1) if tokens <= 16 else (8, 3)
    tile_meta, tile_off, sorted_routes, num_tiles = flydsl_compact_sort(
        topk_ids, max_mt * 16, 512
    )
    act = torch.empty((routes, 4096), device=x.device, dtype=torch.bfloat16)
    inv_clamp = 1.0 / float(clamp_scale)
    _build_w1_packed(waves, max_mt)(
        x.view(-1).view(torch.int32),
        w1.view(-1).view(torch.int32),
        p1.view(-1),
        s1.view(-1).view(torch.int32),
        act.view(-1),
        tile_meta,
        tile_off,
        sorted_routes,
        num_tiles,
        float(clamp_scale),
        inv_clamp,
        _NEG_2_LOG2E * inv_clamp,
        (routes + 1) // 2,
        stream,
    )
    down = torch.empty((routes, hidden), device=x.device, dtype=torch.float32)
    _build_w2_packed()(
        act.view(-1).view(torch.int32),
        w2.view(-1).view(torch.int32),
        p2.view(-1).view(torch.int32),
        s2.view(-1).view(torch.int32),
        down.view(-1),
        topk_ids.view(-1),
        sorted_routes,
        topk_weights.view(-1),
        routes,
        stream,
    )
    flydsl_sum_top10(down, tokens, hidden, output)
    return output
