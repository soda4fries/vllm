# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W1 and the clamped ReLU² activation for MXFP4 experts on gfx1151.

Both kernels take BF16 activations and write the BF16 activation of every
route. `w1_gemv` reads each weight word once per route (or once per expert when
routes are grouped); `w1_wmma` runs 16-row WMMA tiles of routes sorted by
expert.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import math as fmath

from vllm.models.mistral.mistral5.amd.flydsl_moe_gfx1151 import (
    _NEG_2_LOG2E,
    _activate_hw,
    _decode_mxfp4_word_fast,
    _decode_mxfp4_word_slow,
    _make_b_pair_gfx11,
    _make_mxfp4_perm_tables,
    _pack_bf16_pair,
    _perm,
    _raw_load_i32,
    _raw_load_v2i32,
    _raw_load_v4i32,
    _raw_store_v4i32,
    _wave32_any,
    _wmma_bf16_gfx11,
)
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

N, K, TOPK = 4096, 768, 10
_SIGN_MASK = 0x80808080 - (1 << 32)
_HI16_MASK = 0xFFFF0000 - (1 << 32)
_LO_TAB0 = 0xC0804000 - (1 << 32)
_LO_TAB1 = 0xC0800000 - (1 << 32)
_NT_LOAD_AUX = 6  # slc | dlc


def _load_u8(ptr, off):
    view = fx.make_view(ptr + off, fx.make_layout(1, 1))
    frag = fx.make_rmem_tensor(1, fx.Uint8)
    fx.copy(fx.make_copy_atom(fx.rocdl.BufferCopy(8), fx.Uint8), view, frag)
    return frag.load()[0]


def _store_bf16(ptr, off, val):
    view = fx.make_view(ptr + off, fx.make_layout(1, 1))
    frag = fx.make_rmem_tensor(1, fx.BFloat16)
    frag.store(fx.Vector.from_elements([val], fx.BFloat16))
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy(16), fx.BFloat16)
    fx.copy(atom, frag, view)


def _dot8(w, x4):
    """Eight E2M1 nibbles times eight BF16 activations, in FP32."""
    mag0 = w & 0x07070707
    sign0 = (w << 4) & _SIGN_MASK
    hi0 = _perm(0x40404040, 0x3F3F3F00, mag0) | sign0
    lo0 = _perm(_LO_TAB0, _LO_TAB1, mag0)
    mag1 = (w >> 4) & 0x07070707
    sign1 = w & _SIGN_MASK
    hi1 = _perm(0x40404040, 0x3F3F3F00, mag1) | sign1
    lo1 = _perm(_LO_TAB0, _LO_TAB1, mag1)
    even = odd = None
    for j in range_constexpr(4):
        sel = 0x04000C0C + 0x01010000 * j
        v0 = _perm(hi0, lo0, sel).bitcast(fx.Float32)
        v1 = _perm(hi1, lo1, sel).bitcast(fx.Float32)
        xe = (x4[j] << 16).bitcast(fx.Float32)
        xo = (x4[j] & _HI16_MASK).bitcast(fx.Float32)
        if j == 0:
            even = v0 * xe
            odd = v1 * xo
        else:
            even = fx.Float32(fmath.fma(v0.ir_value(), xe.ir_value(), even.ir_value()))
            odd = fx.Float32(fmath.fma(v1.ir_value(), xo.ir_value(), odd.ir_value()))
    return even + odd


def _dot32(w, x, scale, acc):
    """One MX block: four packed weight words, their activations and scale."""
    sb = scale.to(fx.Int32) & 255
    sf = (sb == 0).select(fx.Int32(0x400000), sb << 23).bitcast(fx.Float32)
    tot = (_dot8(w[0], x[0]) + _dot8(w[1], x[1])) + (
        _dot8(w[2], x[2]) + _dot8(w[3], x[3])
    )
    return fx.Float32(fmath.fma(tot.ir_value(), sf.ir_value(), acc.ir_value()))


def _w1_exponent(row_word, g):
    """Exponent of block `g` of a packed W1 scale row that did not escape."""
    lo, hi = row_word[0], row_word[1]
    code = (g < 16).select(lo, hi) >> ((g & 15) * 2)
    return ((hi >> 16) & 255) + (code & 3)


def _activate(val, clamp):
    gate = val.to(fx.BFloat16).to(fx.Float32)
    t = clamp * fx.math.tanh(gate / clamp)
    relu = t.to(fx.BFloat16).to(fx.Float32).maximumf(fx.Float32(0.0))
    return (relu * relu).to(fx.BFloat16)


@functools.cache
def _build_w1_gemv(GROUPED: bool, PACKED: bool):
    """Eight lanes split K for each of four columns per wave, four waves per
    workgroup. `GROUPED` reads a route list sorted by expert, so each expert's
    weights are loaded once for all of its routes. `PACKED` reads the
    `pack_scales` W1 rows, none of them escaped, instead of E8M0 bytes."""
    GROUPS = K // 32
    LANES = 8
    SUB = 32 // LANES
    WAVES = 4
    BN_WG = WAVES * SUB
    GRID_X = N // BN_WG
    STEPS = GROUPS // LANES
    LOG = LANES.bit_length() - 1

    @flyc.kernel
    def mxfp4_w1_gemv_gfx1151(
        a: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        out: fx.Tensor,
        ids: fx.Tensor,
        clamp: fx.Float32,
    ):
        x, q, sc, y, idx = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (a, w, s, out, ids)
        ]
        bx = fx.block_idx.x
        slot = fx.block_idx.y
        tid = fx.thread_idx.x
        wave = tid // 32
        t_in_w = tid % 32
        lane = t_in_w % LANES
        sub = t_in_w // LANES
        n_base = bx * BN_WG + wave * SUB + sub
        if const_expr(GROUPED):
            meta = fx.rocdl.s_buffer_load(idx, slot * 2)
            e = meta >> 16
            count = meta & 65535
        else:
            e = fx.rocdl.s_buffer_load(idx, slot)
        if e < 0:
            if const_expr(GROUPED):
                slot = fx.rocdl.s_buffer_load(idx, slot * 2 + 1)
            if lane == 0:
                _store_bf16(y, slot * N + n_base, fx.Float32(0.0).to(fx.BFloat16))
        elif const_expr(GROUPED):
            if count > 0:
                # Keep the expert's weights in registers across its routes.
                words = []
                scales = []
                offsets = []
                if const_expr(PACKED):
                    row_word = _raw_load_v2i32(sc, (e * N + n_base) * 8)
                for st in range_constexpr(STEPS):
                    g = lane + st * LANES
                    offsets.append(g)
                    base = (e * N + n_base) * GROUPS + g
                    words.append(_raw_load_v4i32(q, base * 16, 0, _NT_LOAD_AUX))
                    if const_expr(PACKED):
                        scales.append(_w1_exponent(row_word, g))
                    else:
                        scales.append(_load_u8(sc, base))
                fx.rocdl.sched_barrier(0)
                for it in range(count):
                    route = fx.rocdl.s_buffer_load(idx, (slot + it) * 2 + 1)
                    row = route // TOPK
                    val = fx.Float32(0.0)
                    for st in range_constexpr(STEPS):
                        off = (row * GROUPS + offsets[st]) * 64
                        xs = [
                            _raw_load_v4i32(x, off, j * 16) for j in range_constexpr(4)
                        ]
                        val = _dot32(words[st], xs, scales[st], val)
                    for j in range_constexpr(LOG):
                        val = val + val.shuffle_xor(1 << j, 32)
                    if lane == 0:
                        _store_bf16(y, route * N + n_base, _activate(val, clamp))
        else:
            row = slot // TOPK
            acc = fx.make_rmem_tensor(1, fx.Float32)
            acc.fill(0)
            if const_expr(PACKED):
                row_word = _raw_load_v2i32(sc, (e * N + n_base) * 8)
            for st in range(STEPS):
                g = lane + st * LANES
                x_off = (row * GROUPS + g) * 64
                x_step = [
                    _raw_load_v4i32(x, x_off, j * 16, 0) for j in range_constexpr(4)
                ]
                base = (e * N + n_base) * GROUPS + g
                word = _raw_load_v4i32(q, base * 16, 0, _NT_LOAD_AUX)
                if const_expr(PACKED):
                    scale = _w1_exponent(row_word, g)
                else:
                    scale = _load_u8(sc, base)
                fx.rocdl.sched_barrier(0)
                acc[0] = _dot32(word, x_step, scale, acc[0])
            val = acc[0]
            for j in range_constexpr(LOG):
                val = val + val.shuffle_xor(1 << j, 32)
            if lane == 0:
                _store_bf16(y, slot * N + n_base, _activate(val, clamp))

    @flyc.jit
    def go(
        a: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        out: fx.Tensor,
        ids: fx.Tensor,
        clamp: fx.Float32,
        routes: fx.Int32,
        stream: fx.Stream,
    ):
        mxfp4_w1_gemv_gfx1151(a, w, s, out, ids, clamp).launch(
            grid=(GRID_X, routes), block=(32 * WAVES,), stream=stream
        )

    return functools.partial(_run_compiled, go)


def w1_gemv(
    x: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    out: torch.Tensor,
    topk_ids: torch.Tensor,
    groups: torch.Tensor | None,
    clamp: float,
) -> None:
    """`out[route] = act(x[route // 10] @ w1[expert].T)`; `groups` is the
    expert-sorted route list from `group_routes`, or None for one token. `s1`
    is E8M0 `[E, N, K / 32]` uint8 or packed `[E, N, 2]` int32 scales."""
    _build_w1_gemv(groups is not None, s1.dtype == torch.int32)(
        x.view(-1).view(torch.int32),
        w1.view(-1).view(torch.int32),
        s1.view(-1).view(torch.uint8),
        out.view(-1),
        (topk_ids if groups is None else groups).view(-1),
        float(clamp),
        topk_ids.numel(),
        torch.cuda.current_stream(),
    )


@functools.cache
def _build_w1_wmma(WAVES: int, MAX_MT: int):
    """W1 and the activation for tiles of up to `16 * MAX_MT` routes of one
    expert. Each wave owns 16 output columns; W and its scales go through LDS
    with full 128-byte rows per load."""
    BK = 256
    assert MAX_MT in (1, 3)
    NT = 1
    W_AUX, S_AUX, OUT_AUX = 6, 0, 0
    TILE_M = MAX_MT * 16
    BN_WAVE = NT * 16
    BN_WG = WAVES * BN_WAVE
    assert N % BN_WG == 0
    GRID_X = N // BN_WG
    STEPS = K // BK
    THREADS = WAVES * 32
    KB_PER_BK = BK // 32  # 8

    # LDS, 16-byte aligned with padded rows: per wave a 16 x 36 dword W tile
    # and 32 scale dwords, then 16 x 132 dwords of X and 48 + 48 dwords of
    # route and row indices.
    W_ROW_DW = 36
    W_TILE_DW = 16 * W_ROW_DW  # 576
    S_TILE_DW = 32
    X_ROW_DW = 132
    W_TOTAL_DW = WAVES * NT * W_TILE_DW
    S_BASE_DW = W_TOTAL_DW
    S_TOTAL_DW = WAVES * NT * S_TILE_DW
    X_BASE_DW = S_BASE_DW + S_TOTAL_DW
    X_TOTAL_DW = 16 * X_ROW_DW  # 2,112
    RT_BASE_DW = X_BASE_DW + X_TOTAL_DW
    ROW_BASE_DW = RT_BASE_DW + 48
    TOTAL_LDS_DW = ROW_BASE_DW + 48

    @flyc.kernel
    def mxfp4_w1_wmma_gfx1151(
        a: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        out: fx.Tensor,
        tile_meta: fx.Tensor,
        tile_off: fx.Tensor,
        sorted_routes: fx.Tensor,
        num_tiles: fx.Tensor,
        clamp: fx.Float32,
        inv_clamp: fx.Float32,
        neg_2log2e_inv_clamp: fx.Float32,
    ):
        ap, wp, sp, op, tmeta, toff, sroutes, ntiles_p = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (
                a,
                w,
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

        ntiles = fx.rocdl.s_buffer_load(ntiles_p, 0)

        w_wave_lds = wk * (NT * W_TILE_DW)
        s_wave_lds = S_BASE_DW + wk * (NT * S_TILE_DW)

        # Full 128B-line coalesced W load: 4 rows/load x 8 lanes/row (128 B/row).
        w_r = lane // 8  # 0..3
        w_c = lane % 8  # 0..7
        s_r = lane // 2  # 0..15
        s_c = lane % 2  # 0..1

        def run_task(bx, tile_idx):
            meta = fx.rocdl.s_buffer_load(tmeta, tile_idx)
            e = meta >> 16
            t_cnt = meta & 65535
            base_off = fx.rocdl.s_buffer_load(toff, tile_idx)
            n_wave_base = (bx * WAVES + wk) * BN_WAVE

            # Collaboratively stage up to TILE_M route slots & input rows.
            for r_it in range(tid, TILE_M, THREADS):
                if r_it < t_cnt:
                    rt_i = _raw_load_i32(sroutes, (base_off + r_it) * 4, 0, 0)
                    fx.ptr_store(rt_i, smem_ptr + (RT_BASE_DW + r_it))
                    # route // 10, exact for every route index here.
                    fx.ptr_store((rt_i * 52429) >> 19, smem_ptr + (ROW_BASE_DW + r_it))
                else:
                    fx.ptr_store(fx.Int32(0), smem_ptr + (RT_BASE_DW + r_it))
                    fx.ptr_store(fx.Int32(0), smem_ptr + (ROW_BASE_DW + r_it))
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

            if e < 0:
                z4 = fx.Vector.from_elements(
                    [fx.Int32(0), fx.Int32(0), fx.Int32(0), fx.Int32(0)], fx.Int32
                )
                for mt in range_constexpr(MAX_MT):
                    m_idx = mt * 16 + cc
                    if m_idx < t_cnt:
                        rt = smem[RT_BASE_DW + m_idx]
                        for nt in range_constexpr(NT):
                            n_col = n_wave_base + nt * 16 + half * 8
                            _raw_store_v4i32(op, (rt * N + n_col) * 2, z4, OUT_AUX)
            else:
                e_n_wave = e * N + n_wave_base
                w_row_stride_b = K // 2
                s_row_stride_b = K // 32
                w_g_bases = [
                    (e_n_wave + nt * 16 + w_r) * w_row_stride_b + w_c * 16
                    for nt in range_constexpr(NT)
                ]
                s_g_bases = [
                    (e_n_wave + nt * 16 + s_r) * s_row_stride_b + s_c * 4
                    for nt in range_constexpr(NT)
                ]

                def issue_w(k_step):
                    k_b = k_step * (BK // 2)
                    out_w = []
                    for nt in range_constexpr(NT):
                        for g in range_constexpr(4):
                            out_w.append(
                                _raw_load_v4i32(
                                    wp,
                                    w_g_bases[nt] + k_b,
                                    (4 * g) * w_row_stride_b,
                                    W_AUX,
                                )
                            )
                    return out_w

                def store_w_lds(w_regs):
                    for nt in range_constexpr(NT):
                        t_base = w_wave_lds + nt * W_TILE_DW
                        for g in range_constexpr(4):
                            dst = t_base + (4 * g + w_r) * W_ROW_DW + w_c * 4
                            fx.ptr_store(w_regs[nt * 4 + g], smem_ptr + dst)

                def issue_s(k_step):
                    k_sb = k_step * (BK // 32)
                    return [
                        _raw_load_i32(sp, s_g_bases[nt] + k_sb, 0, S_AUX)
                        for nt in range_constexpr(NT)
                    ]

                def store_s_lds(s_regs):
                    for nt in range_constexpr(NT):
                        t_base = s_wave_lds + nt * S_TILE_DW
                        fx.ptr_store(s_regs[nt], smem_ptr + (t_base + s_r * 2 + s_c))

                def load_x_mt(k_step, mt_idx, mt_rows):
                    k_b = k_step * (BK * 2)
                    active_chunks = mt_rows << 5
                    m_base = mt_idx * 16
                    for cid in range(tid, active_chunks, THREADS):
                        xr = cid >> 5
                        xc = cid & 31
                        x_row = smem[ROW_BASE_DW + m_base + xr]
                        xv = _raw_load_v4i32(
                            ap, x_row * (K * 2) + k_b + (xc << 4), 0, 0
                        )
                        fx.ptr_store(
                            xv, smem_ptr + (X_BASE_DW + xr * X_ROW_DW + (xc << 2))
                        )

                def load_x_frag(x_lds_row, k16_idx):
                    # Both wave halves read the same 16 BF16 values.
                    off = x_lds_row + k16_idx * 8
                    return fx.Vector.from_elements(
                        [smem[off + i] for i in range_constexpr(8)], fx.Int32
                    )

                def read_scales_lds():
                    sw0_l = []
                    sw1_l = []
                    any_e = fx.Boolean(False)
                    for nt in range_constexpr(NT):
                        s_base = s_wave_lds + nt * S_TILE_DW + cc * 2
                        sw0 = smem[s_base]
                        sw1 = smem[s_base + 1]
                        sw0_l.append(sw0)
                        sw1_l.append(sw1)
                        for bi in range_constexpr(4):
                            b0 = (sw0 >> (bi * 8)) & 255
                            b1 = (sw1 >> (bi * 8)) & 255
                            any_e = (
                                any_e | (b0 < 2) | (b0 > 252) | (b1 < 2) | (b1 > 252)
                            )
                    return sw0_l, sw1_l, _wave32_any(any_e)

                def compute_mt(sw0_l, sw1_l, is_edge, acc_row, mt_rows):
                    cc_safe = (cc < mt_rows).select(cc, fx.Int32(0))
                    x_lds_row = X_BASE_DW + cc_safe * X_ROW_DW
                    if is_edge:
                        for kb in range(KB_PER_BK):
                            xf0 = load_x_frag(x_lds_row, kb * 2)
                            xf1 = load_x_frag(x_lds_row, kb * 2 + 1)
                            hi_sw = (fx.Int32(kb) >> 2) != 0
                            shift = (kb & 3) * 8
                            for nt in range_constexpr(NT):
                                sw = fx.Int32(hi_sw.select(sw1_l[nt], sw0_l[nt]))
                                sb = (sw >> shift) & 255
                                sf = (
                                    (sb == 0)
                                    .select(fx.Int32(0x400000), sb << 23)
                                    .bitcast(fx.Float32)
                                )
                                w_off = (
                                    w_wave_lds + nt * W_TILE_DW + cc * W_ROW_DW + kb * 4
                                )
                                w_a = smem[w_off + half * 2]
                                w_b = smem[w_off + half * 2 + 1]
                                raw8 = _decode_mxfp4_word_slow(
                                    w_a, sf
                                ) + _decode_mxfp4_word_slow(w_b, sf)
                                wf0, wf1 = _make_b_pair_gfx11(raw8, half)
                                acc_row[nt].store(
                                    _wmma_bf16_gfx11(wf0, xf0, acc_row[nt].load())
                                )
                                acc_row[nt].store(
                                    _wmma_bf16_gfx11(wf1, xf1, acc_row[nt].load())
                                )
                    else:
                        for kb in range(KB_PER_BK):
                            xf0 = load_x_frag(x_lds_row, kb * 2)
                            xf1 = load_x_frag(x_lds_row, kb * 2 + 1)
                            hi_sw = (fx.Int32(kb) >> 2) != 0
                            shift = (kb & 3) * 8
                            for nt in range_constexpr(NT):
                                sw = fx.Int32(hi_sw.select(sw1_l[nt], sw0_l[nt]))
                                sb = (sw >> shift) & 255
                                ht0, ht1, lt0, lt1 = _make_mxfp4_perm_tables(sb)
                                w_off = (
                                    w_wave_lds + nt * W_TILE_DW + cc * W_ROW_DW + kb * 4
                                )
                                w_a = smem[w_off + half * 2]
                                w_b = smem[w_off + half * 2 + 1]
                                raw8 = _decode_mxfp4_word_fast(
                                    w_a, ht0, ht1, lt0, lt1
                                ) + _decode_mxfp4_word_fast(w_b, ht0, ht1, lt0, lt1)
                                wf0, wf1 = _make_b_pair_gfx11(raw8, half)
                                acc_row[nt].store(
                                    _wmma_bf16_gfx11(wf0, xf0, acc_row[nt].load())
                                )
                                acc_row[nt].store(
                                    _wmma_bf16_gfx11(wf1, xf1, acc_row[nt].load())
                                )

                def store_epilogue(accs_grid, active_mt):
                    # Pack even and odd WMMA columns across wave halves
                    # so each lane writes eight consecutive values.
                    for mt in range_constexpr(active_mt):
                        m_idx = mt * 16 + cc
                        rt = smem[RT_BASE_DW + m_idx]
                        for nt in range_constexpr(NT):
                            acc_m = accs_grid[mt][nt]
                            act_bf = [
                                _activate_hw(
                                    acc_m[j],
                                    clamp,
                                    inv_clamp,
                                    neg_2log2e_inv_clamp,
                                )
                                for j in range_constexpr(8)
                            ]
                            q0 = _pack_bf16_pair(act_bf[0], act_bf[1])
                            q1 = _pack_bf16_pair(act_bf[2], act_bf[3])
                            q2 = _pack_bf16_pair(act_bf[4], act_bf[5])
                            q3 = _pack_bf16_pair(act_bf[6], act_bf[7])
                            r0 = ((half == 0).select(q2, q0)).shuffle_xor(16, 32)
                            r1 = ((half == 0).select(q3, q1)).shuffle_xor(16, 32)
                            ev0 = (half == 0).select(q0, r0)
                            ev1 = (half == 0).select(q1, r1)
                            od0 = (half == 0).select(r0, q2)
                            od1 = (half == 0).select(r1, q3)
                            v_out = fx.Vector.from_elements(
                                [
                                    _perm(od0, ev0, 0x05040100),
                                    _perm(od0, ev0, 0x07060302),
                                    _perm(od1, ev1, 0x05040100),
                                    _perm(od1, ev1, 0x07060302),
                                ],
                                fx.Int32,
                            )
                            if m_idx < t_cnt:
                                n_col = n_wave_base + nt * 16 + half * 8
                                _raw_store_v4i32(
                                    op, (rt * N + n_col) * 2, v_out, OUT_AUX
                                )

                def run_tier(active_mt):
                    accs = [
                        [fx.make_rmem_tensor(8, fx.Float32) for _ in range(NT)]
                        for _ in range(active_mt)
                    ]
                    for mt in range_constexpr(active_mt):
                        for nt in range_constexpr(NT):
                            accs[mt][nt].fill(0)

                    mt_rows_list = []
                    for mt in range_constexpr(active_mt):
                        rem = t_cnt - fx.Int32(mt * 16)
                        clamped = (rem > fx.Int32(16)).select(fx.Int32(16), rem)
                        mt_rows_list.append(clamped)

                    for step in range(STEPS):
                        k_cur = step
                        w_c_reg = issue_w(k_cur)
                        s_c_reg = issue_s(k_cur)
                        load_x_mt(k_cur, 0, mt_rows_list[0])
                        store_w_lds(w_c_reg)
                        store_s_lds(s_c_reg)
                        fx.barrier(
                            address_spaces=lds_spaces,
                            scope=gpu.BarrierScope.Workgroup,
                        )
                        sw0, sw1, is_e = read_scales_lds()
                        compute_mt(sw0, sw1, is_e, accs[0], mt_rows_list[0])
                        for mt in range_constexpr(1, active_mt):
                            fx.barrier(
                                address_spaces=lds_spaces,
                                scope=gpu.BarrierScope.Workgroup,
                            )
                            load_x_mt(k_cur, mt, mt_rows_list[mt])
                            fx.barrier(
                                address_spaces=lds_spaces,
                                scope=gpu.BarrierScope.Workgroup,
                            )
                            compute_mt(sw0, sw1, is_e, accs[mt], mt_rows_list[mt])
                        if step + 1 < STEPS:
                            fx.barrier(
                                address_spaces=lds_spaces,
                                scope=gpu.BarrierScope.Workgroup,
                            )

                    store_epilogue(accs, active_mt)

                if const_expr(MAX_MT == 1):
                    run_tier(1)
                else:
                    if t_cnt <= 16:
                        run_tier(1)
                    elif t_cnt <= 32:
                        run_tier(2)
                    else:
                        run_tier(3)

        tile_idx = fx.block_idx.y
        bx = fx.block_idx.x
        if tile_idx < ntiles:
            run_task(bx, tile_idx)

    @flyc.jit
    def go(
        a: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        out: fx.Tensor,
        tile_meta: fx.Tensor,
        tile_off: fx.Tensor,
        sorted_routes: fx.Tensor,
        num_tiles: fx.Tensor,
        clamp: fx.Float32,
        inv_clamp: fx.Float32,
        neg_2log2e_inv_clamp: fx.Float32,
        max_tiles: fx.Int32,
        stream: fx.Stream,
    ):
        grid = (GRID_X, max_tiles)
        mxfp4_w1_wmma_gfx1151(
            a,
            w,
            s,
            out,
            tile_meta,
            tile_off,
            sorted_routes,
            num_tiles,
            clamp,
            inv_clamp,
            neg_2log2e_inv_clamp,
        ).launch(grid=grid, block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, go)


def w1_wmma(
    x: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    out: torch.Tensor,
    tiles: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    max_mt: int,
    waves: int,
    clamp: float,
) -> None:
    """`w1_gemv` for routes sorted into tiles by `flydsl_compact_sort` with
    `tile_m = 16 * max_mt`."""
    inv_clamp = 1.0 / clamp
    _build_w1_wmma(waves, max_mt)(
        x.view(-1).view(torch.int32),
        w1.view(-1).view(torch.int32),
        s1.view(-1).view(torch.int32),
        out.view(-1),
        *tiles,
        clamp,
        inv_clamp,
        _NEG_2_LOG2E * inv_clamp,
        out.shape[0],
        torch.cuda.current_stream(),
    )
