# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W2 of NemoChonk-Nano's MXFP4 experts at TP2 on gfx1201, on K-major codes.

The W2 codes and scales are repacked once so that one K row of 768 output
columns is contiguous. Decode then loads only the rows of nonzero activations
(most are zero after the clamped ReLU²) and prefill runs WMMA on the same
bytes, so the layer keeps a single copy of W2.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import math as fmath

from vllm.models.mistral.mistral5.amd.flydsl_moe_gfx1151 import (
    _perm,
    _raw_load_i32,
    _raw_load_v4i32,
    _raw_store_v4i32,
    _wave32_any,
)
from vllm.models.mistral.mistral5.amd.flydsl_moe_gfx1201 import (
    NT_AUX,
    _wmma_bf16,
    decode_pair,
    scale_f32,
)
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

HIDDEN, INTERMEDIATE = 768, 2048
_SIGN_MASK = 0x80808080 - (1 << 32)
_LO_TAB0 = 0xC0804000 - (1 << 32)
_LO_TAB1 = 0xC0800000 - (1 << 32)


def repack_w2_k_major(
    w2: torch.Tensor, s2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Repack W2 and its scales while retaining the original parameter shapes."""
    E, N, K2 = w2.shape
    K = K2 * 2
    assert N % 2 == 0 and K % 32 == 0
    assert s2.shape == (E, N, K // 32)
    w2_km = torch.empty((E, K, N // 2), dtype=torch.uint8, device=w2.device)
    chunk = 16
    for start in range(0, E, chunk):
        end = min(start + chunk, E)
        wc = w2[start:end]  # [C, N, K//2]
        unp = torch.empty((end - start, N, K), dtype=torch.uint8, device=w2.device)
        unp[:, :, 0::2] = wc & 0x0F
        unp[:, :, 1::2] = wc >> 4
        unp_t = unp.transpose(1, 2)
        w2_km[start:end] = unp_t[:, :, 0::2] | (unp_t[:, :, 1::2] << 4)
    s2_km = s2.transpose(1, 2).contiguous()
    return w2_km.view_as(w2), s2_km.view_as(s2)


def _ballot32(cond):
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(
            i32, "llvm.amdgcn.ballot.i32", [fx.Boolean(cond).ir_value()], [], []
        )
    )


def _ctz32(val):
    i32 = ir.IntegerType.get_signless(32)
    i1 = ir.IntegerType.get_signless(1)
    zero_i1 = llvm.mlir_constant(ir.IntegerAttr.get(i1, 0))
    return fx.Int32(
        llvm.call_intrinsic(
            i32, "llvm.cttz.i32", [fx.Int32(val).ir_value(), zero_i1], [], []
        )
    )


def _popcnt32(val):
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(i32, "llvm.ctpop.i32", [fx.Int32(val).ir_value()], [], [])
    )


def _readlane_i32(val, lane_idx):
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(
            i32,
            "llvm.amdgcn.readlane",
            [fx.Int32(val).ir_value(), fx.Int32(lane_idx).ir_value()],
            [],
            [],
        )
    )


def _raw_load_u16_as_i32(ptr, voff_bytes, imm_bytes=0, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i16 = ir.IntegerType.get_signless(16)
    vo = (fx.Int32(voff_bytes) + fx.Int32(imm_bytes)).ir_value()
    res = llvm.call_intrinsic(
        i16,
        "llvm.amdgcn.raw.ptr.buffer.load.i16",
        [rsrc, vo, fx.Int32(0).ir_value(), fx.Int32(aux).ir_value()],
        [],
        [],
    )
    return fx.Int32(llvm.zext(ir.IntegerType.get_signless(32), res))


def _raw_load_u8_as_i32(ptr, voff_bytes, imm_bytes=0, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i8 = ir.IntegerType.get_signless(8)
    vo = (fx.Int32(voff_bytes) + fx.Int32(imm_bytes)).ir_value()
    res = llvm.call_intrinsic(
        i8,
        "llvm.amdgcn.raw.ptr.buffer.load.i8",
        [rsrc, vo, fx.Int32(0).ir_value(), fx.Int32(aux).ir_value()],
        [],
        [],
    )
    return fx.Int32(llvm.zext(ir.IntegerType.get_signless(32), res))


def _decode_ch8_f32(w_word):
    """Decode 1 i32 (8 E2M1 nibbles for 8 consecutive N channels) -> 8 FP32s."""
    mag0 = w_word & 0x07070707
    sign0 = (w_word << 4) & _SIGN_MASK
    hi0 = _perm(0x40404040, 0x3F3F3F00, mag0) | sign0
    lo0 = _perm(_LO_TAB0, _LO_TAB1, mag0)

    mag1 = (w_word >> 4) & 0x07070707
    sign1 = w_word & _SIGN_MASK
    hi1 = _perm(0x40404040, 0x3F3F3F00, mag1) | sign1
    lo1 = _perm(_LO_TAB0, _LO_TAB1, mag1)

    vals = []
    for j in range_constexpr(4):
        sel = 0x04000C0C + 0x01010000 * j
        vals.append(_perm(hi0, lo0, sel).bitcast(fx.Float32))
        vals.append(_perm(hi1, lo1, sel).bitcast(fx.Float32))
    return vals


@functools.cache
def _build_w2_prefill():
    """WMMA W2 on the K-major codes for 64-route blocks of one expert.

    Each 128-column block starts its K loop at the 256-element offset
    `(n // 128) % 8`, the first partial the decode kernel adds.
    """
    N, K = HIDDEN, INTERMEDIATE
    BM = 64
    BK = 128
    WAVES_N = 8
    BN = 128
    MT = 4
    N_TILES_GRID = N // BN
    STEPS = K // BK
    THREADS = WAVES_N * 32
    KB_PER_BK = BK // 32

    X_ROW_DW = 68
    X_STAGE_DW = BM * X_ROW_DW
    # 128 columns of codes: 64 bytes, 16 dwords per K row.
    W_ROW_DW = 16
    W_STAGE_DW = BK * W_ROW_DW
    TOTAL_LDS_DW = X_STAGE_DW + W_STAGE_DW

    X_CHUNKS_PER_ROW = BK // 8
    X_LD_ITERS = (BM * X_CHUNKS_PER_ROW) // THREADS
    W_LD_ITERS = (BK * (BN // 32)) // THREADS

    @flyc.kernel
    def w2_prefill_gfx1201(
        a: fx.Tensor,
        w_km: fx.Tensor,
        s_km: fx.Tensor,
        out: fx.Tensor,
        route_ids: fx.Tensor,
        weights: fx.Tensor,
        sorted_ids: fx.Tensor,
        expert_ids: fx.Tensor,
        num_padded: fx.Tensor,
        num_routes: fx.Int32,
    ):
        ap, wp, sp, op, rdp, wtp, sidp, eidp, npadp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (
                a,
                w_km,
                s_km,
                out,
                route_ids,
                weights,
                sorted_ids,
                expert_ids,
                num_padded,
            )
        ]

        block = fx.block_idx.y
        pid_n = fx.block_idx.x
        npad = fx.rocdl.s_buffer_load(npadp, 0)

        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_arr = shared.allocate(fx.Array[fx.Int32, TOTAL_LDS_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((TOTAL_LDS_DW,), (1,)))

        if block * BM < npad:
            tid = fx.thread_idx.x
            wk = tid // 32
            lane = tid % 32
            cc = lane % 16
            half = lane // 16

            expert = fx.rocdl.s_buffer_load(eidp, block)
            n_wave_base = pid_n * BN + wk * 16
            s_base = block * BM

            x_row_byte_offs = []
            for it in range_constexpr(X_LD_ITERS):
                cid = it * THREADS + tid
                xr = cid // X_CHUNKS_PER_ROW
                xc = cid % X_CHUNKS_PER_ROW
                rt = fx.rocdl.s_buffer_load(sidp, s_base + xr)
                row_safe = (rt < num_routes).select(rt, fx.Int32(0))
                x_row_byte_offs.append(row_safe * (K * 2) + xc * 16)

            e_w_base = expert * (K * (N // 2)) + pid_n * (BN // 2)
            w_ld_offs = []
            for it in range_constexpr(W_LD_ITERS):
                cid = it * THREADS + tid
                wk_row = cid // 4
                wc = cid % 4
                w_ld_offs.append(e_w_base + wk_row * (N // 2) + wc * 16)

            e_s_base = expert * ((K // 32) * N) + n_wave_base + cc
            x_lds_rows = [(mt * 16 + cc) * X_ROW_DW for mt in range_constexpr(MT)]
            dw_col = wk * 2 + (cc >> 3)
            b_in_dw = (cc >> 1) & 3
            byte_sh = b_in_dw * 8
            is_odd_cc = cc & 1
            nib_sh = is_odd_cc * 4

            accs = [fx.make_rmem_tensor(8, fx.Float32) for _ in range(MT)]
            for mt in range_constexpr(MT):
                accs[mt].fill(0)

            def issue_x(step_idx, active_mt):
                k_bytes = step_idx * (BK * 2)
                return [
                    _raw_load_v4i32(ap, x_row_byte_offs[it] + k_bytes, 0, 0)
                    for it in range_constexpr(active_mt)
                ]

            def store_x(x_regs, active_mt):
                for it in range_constexpr(active_mt):
                    cid = it * THREADS + tid
                    xr = cid // X_CHUNKS_PER_ROW
                    xc = cid % X_CHUNKS_PER_ROW
                    fx.ptr_store(x_regs[it], smem_ptr + (xr * X_ROW_DW + xc * 4))

            def issue_w(step_idx):
                k_bytes = step_idx * (BK * (N // 2))
                return [
                    _raw_load_v4i32(wp, w_ld_offs[it] + k_bytes, 0, 0)
                    for it in range_constexpr(W_LD_ITERS)
                ]

            def store_w(w_regs):
                for it in range_constexpr(W_LD_ITERS):
                    cid = it * THREADS + tid
                    wk_row = cid // 4
                    wc = cid % 4
                    fx.ptr_store(
                        w_regs[it],
                        smem_ptr + (X_STAGE_DW + wk_row * W_ROW_DW + wc * 4),
                    )

            def issue_s(step_idx):
                g_base = step_idx * KB_PER_BK
                return [
                    _raw_load_u8_as_i32(sp, e_s_base + (g_base + kb) * N, 0, 0)
                    for kb in range_constexpr(KB_PER_BK)
                ]

            def load_x_frag(mt, k16_idx):
                off = x_lds_rows[mt] + k16_idx * 8 + half * 4
                return fx.Vector.from_elements(
                    [smem[off + i] for i in range_constexpr(4)], fx.Int32
                )

            def unpack_w_pair_from_lds(kb):
                k_base = kb * 32 + half * 8 + is_odd_cc * 16
                b = [
                    (smem[X_STAGE_DW + (k_base + i) * W_ROW_DW + dw_col] >> byte_sh)
                    & fx.Int32(255)
                    for i in range_constexpr(8)
                ]
                p_lo = b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24)
                p_hi = b[4] | (b[5] << 8) | (b[6] << 16) | (b[7] << 24)
                p_lo_o = p_lo.shuffle_xor(1, 32)
                p_hi_o = p_hi.shuffle_xor(1, 32)

                q00 = (is_odd_cc == 0).select(p_lo, p_lo_o)
                q01 = (is_odd_cc == 0).select(p_hi, p_hi_o)
                q10 = (is_odd_cc == 0).select(p_lo_o, p_lo)
                q11 = (is_odd_cc == 0).select(p_hi_o, p_hi)

                a0 = (q00 >> nib_sh) & 0x0F0F0F0F
                u0 = (a0 & 0x000F000F) | ((a0 >> 4) & 0x00F000F0)
                a1 = (q01 >> nib_sh) & 0x0F0F0F0F
                v0 = (a1 & 0x000F000F) | ((a1 >> 4) & 0x00F000F0)
                w0 = _perm(v0, u0, 0x06040200)

                b0 = (q10 >> nib_sh) & 0x0F0F0F0F
                u1 = (b0 & 0x000F000F) | ((b0 >> 4) & 0x00F000F0)
                b1 = (q11 >> nib_sh) & 0x0F0F0F0F
                v1 = (b1 & 0x000F000F) | ((b1 >> 4) & 0x00F000F0)
                w1 = _perm(v1, u1, 0x06040200)
                return w0, w1

            def has_any_edge(s_list):
                any_e = fx.Boolean(False)
                for kb in range_constexpr(KB_PER_BK):
                    sb = s_list[kb]
                    any_e = any_e | (sb < 2) | (sb > 252)
                return _wave32_any(any_e)

            def compute_bk(s_list, active_mt):
                def accumulate(edge):
                    for kb in range_constexpr(KB_PER_BK):
                        w0, w1 = unpack_w_pair_from_lds(kb)
                        wf0, wf1 = decode_pair(w0, w1, s_list[kb], edge)
                        for mt in range_constexpr(active_mt):
                            accs[mt].store(
                                _wmma_bf16(
                                    wf0, load_x_frag(mt, kb * 2), accs[mt].load()
                                )
                            )
                        for mt in range_constexpr(active_mt):
                            accs[mt].store(
                                _wmma_bf16(
                                    wf1, load_x_frag(mt, kb * 2 + 1), accs[mt].load()
                                )
                            )

                if has_any_edge(s_list):
                    accumulate(True)
                else:
                    accumulate(False)

            def run_k_loop(active_mt):
                s_buf = fx.make_rmem_tensor(KB_PER_BK, fx.Int32)
                start = (pid_n * (BN // 128) * (256 // BK)) % STEPS
                x0 = issue_x(start, active_mt)
                w0 = issue_w(start)
                s0 = issue_s(start)
                store_x(x0, active_mt)
                store_w(w0)
                for kb in range_constexpr(KB_PER_BK):
                    s_buf[kb] = s0[kb]
                fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

                for step in range(STEPS):
                    has_nxt = step + 1 < STEPS
                    nxt = fx.Boolean(has_nxt).select(step + 1, fx.Int32(STEPS - 1))
                    nxt = (start + nxt) % STEPS
                    x_nxt = issue_x(nxt, active_mt)
                    w_nxt = issue_w(nxt)
                    s_nxt = issue_s(nxt)
                    fx.rocdl.sched_barrier(0)
                    compute_bk(
                        [s_buf[kb] for kb in range_constexpr(KB_PER_BK)], active_mt
                    )
                    if has_nxt:
                        fx.barrier(
                            address_spaces=lds_spaces,
                            scope=gpu.BarrierScope.Workgroup,
                        )
                        store_x(x_nxt, active_mt)
                        store_w(w_nxt)
                        for kb in range_constexpr(KB_PER_BK):
                            s_buf[kb] = s_nxt[kb]
                        fx.barrier(
                            address_spaces=lds_spaces,
                            scope=gpu.BarrierScope.Workgroup,
                        )

            r16 = fx.rocdl.s_buffer_load(sidp, s_base + 16)
            r32 = fx.rocdl.s_buffer_load(sidp, s_base + 32)
            r48 = fx.rocdl.s_buffer_load(sidp, s_base + 48)
            if r16 >= num_routes:
                run_k_loop(1)
            elif r32 >= num_routes:
                run_k_loop(2)
            elif r48 >= num_routes:
                run_k_loop(3)
            else:
                run_k_loop(4)

            n_col = n_wave_base + half * 8
            for mt in range_constexpr(MT):
                rt = fx.rocdl.s_buffer_load(sidp, s_base + mt * 16 + cc)
                if rt < num_routes:
                    wt = _raw_load_i32(wtp, rt * 4, 0, 0).bitcast(fx.Float32)
                    valid = fx.rocdl.s_buffer_load(rdp, rt) >= 0
                    acc_m = accs[mt]
                    v_lo = fx.Vector.from_elements(
                        [
                            valid.select(acc_m[j] * wt, fx.Float32(0.0)).bitcast(
                                fx.Int32
                            )
                            for j in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                    v_hi = fx.Vector.from_elements(
                        [
                            valid.select(acc_m[j + 4] * wt, fx.Float32(0.0)).bitcast(
                                fx.Int32
                            )
                            for j in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                    _raw_store_v4i32(op, (rt * N + n_col) * 4, v_lo, NT_AUX)
                    _raw_store_v4i32(op, (rt * N + n_col + 4) * 4, v_hi, NT_AUX)

    @flyc.jit
    def go(
        a: fx.Tensor,
        w_km: fx.Tensor,
        s_km: fx.Tensor,
        out: fx.Tensor,
        route_ids: fx.Tensor,
        weights: fx.Tensor,
        sorted_ids: fx.Tensor,
        expert_ids: fx.Tensor,
        num_padded: fx.Tensor,
        num_routes: fx.Int32,
        blocks: fx.Int32,
        stream: fx.Stream,
    ):
        w2_prefill_gfx1201(
            a,
            w_km,
            s_km,
            out,
            route_ids,
            weights,
            sorted_ids,
            expert_ids,
            num_padded,
            num_routes,
        ).launch(grid=(N_TILES_GRID, blocks), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, go)


@functools.cache
def _build_w2_decode(DIRECT: bool):
    """W2 with scalar FP32 FMAs that loads weights only for nonzero activations.

    Each lane owns eight consecutive output columns, so a nonzero K row costs
    one 128-byte line per wave. Wave `wk` accumulates the eight MX groups of K
    elements `256 * wk .. 256 * wk + 255`; wave 0 then adds the eight partials
    starting at partial `(n // 128) % 8`, the order of the prefill kernel.
    `DIRECT` reads route `i` for grid row `i` (one token); otherwise grid row
    `i` reads the `i`-th route of `flydsl_compact_sort`.
    """
    N, K = HIDDEN, INTERMEDIATE
    CH = 8
    GROUPS = K // 32
    BATCH_K = 8
    BN_WG = 32 * CH
    GRID_X = N // BN_WG
    WAVES = 8
    THREADS = WAVES * 32
    W_AUX = NT_AUX if DIRECT else 0
    PART_DW = WAVES * BN_WG

    @flyc.kernel
    def w2_decode_gfx1201(
        a: fx.Tensor,
        w_km: fx.Tensor,
        s_km: fx.Tensor,
        out: fx.Tensor,
        ids: fx.Tensor,
        sorted_routes: fx.Tensor,
        weights: fx.Tensor,
    ):
        ap, wp, sp, op, idp, srtp, wtp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (a, w_km, s_km, out, ids, sorted_routes, weights)
        ]

        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_arr = shared.allocate(fx.Array[fx.Int32, PART_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((PART_DW,), (1,)))

        bx = fx.block_idx.x
        tile_idx = fx.block_idx.y
        tid = fx.thread_idx.x
        wk = tid // 32
        lane = tid % 32

        if const_expr(DIRECT):
            rt = tile_idx
            e = fx.rocdl.s_buffer_load(idp, tile_idx)
        else:
            rt = fx.rocdl.s_buffer_load(srtp, tile_idx)
            e = fx.rocdl.s_buffer_load(idp, rt)

        n_wg_base = bx * BN_WG
        n_lane_base = n_wg_base + lane * CH
        w_n_byte = bx * (BN_WG // 2) + lane * (CH // 2)
        s_n_byte = n_lane_base

        if e < 0:
            if wk == 0:
                z4 = fx.Vector.from_elements([fx.Int32(0)] * 4, fx.Int32)
                dst_b = (rt * N + n_lane_base) * 4
                _raw_store_v4i32(op, dst_b, z4, NT_AUX)
                _raw_store_v4i32(op, dst_b + 16, z4, NT_AUX)
        else:
            e_w_base = e * (K * (N // 2)) + w_n_byte
            e_s_base = e * (GROUPS * N) + s_n_byte
            a_base = rt * (K * 2)

            def load_w_col(k_global):
                return _raw_load_i32(wp, e_w_base + k_global * (N // 2), 0, W_AUX)

            def extract_sf(s_lo, s_hi, r: int):
                if const_expr(r < 4):
                    return scale_f32((s_lo >> (8 * r)) & 255)
                return scale_f32((s_hi >> (8 * (r - 4))) & 255)

            acc_w = fx.make_rmem_tensor(CH, fx.Float32)
            acc_w.fill(0)
            ev = fx.make_rmem_tensor(CH, fx.Float32)
            od = fx.make_rmem_tensor(CH, fx.Float32)
            d8_0 = fx.make_rmem_tensor(CH, fx.Float32)
            d8_1 = fx.make_rmem_tensor(CH, fx.Float32)

            g_start = wk * 8

            for kb in range(8):
                g_idx = g_start + kb
                s_off = e_s_base + g_idx * N
                s_lo = _raw_load_i32(sp, s_off, 0, 0)
                s_hi = _raw_load_i32(sp, s_off, 4, 0)

                xu = _raw_load_u16_as_i32(ap, a_base + (g_idx * 32 + lane) * 2, 0, 0)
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

                    def flush_and_accum(x_bits, bi, wi, cq_r, ev_t, od_t, d0_t, d1_t):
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
                        xv = _readlane_i32(x_bits, bi).bitcast(fx.Float32)
                        if (bi & 1) == 0:
                            for r in range_constexpr(CH):
                                ev_t[r] = fx.Float32(
                                    fmath.fma(
                                        wv[r].ir_value(),
                                        xv.ir_value(),
                                        ev_t[r].ir_value(),
                                    )
                                )
                        else:
                            for r in range_constexpr(CH):
                                od_t[r] = fx.Float32(
                                    fmath.fma(
                                        wv[r].ir_value(),
                                        xv.ir_value(),
                                        od_t[r].ir_value(),
                                    )
                                )

                    def run_tail3(k_g, x_bits, mask_v, cq_r, ev_t, od_t, d0_t, d1_t):
                        if mask_v != fx.Int32(0):
                            u0 = _ctz32(mask_v)
                            um1 = mask_v & (mask_v - fx.Int32(1))
                            uh1 = um1 != fx.Int32(0)
                            u1 = _ctz32(um1)
                            um2 = um1 & (um1 - fx.Int32(1))
                            uh2 = uh1 & (um2 != fx.Int32(0))
                            u2 = _ctz32(um2)
                            uw0 = load_w_col(k_g + u0)
                            uw1_r = fx.make_rmem_tensor(1, fx.Int32)
                            uw2_r = fx.make_rmem_tensor(1, fx.Int32)
                            if uh1:
                                uw1_r[0] = load_w_col(k_g + u1)
                            if uh2:
                                uw2_r[0] = load_w_col(k_g + u2)
                            fx.rocdl.sched_barrier(0)
                            flush_and_accum(
                                x_bits, u0, uw0, cq_r, ev_t, od_t, d0_t, d1_t
                            )
                            if uh1:
                                flush_and_accum(
                                    x_bits, u1, uw1_r[0], cq_r, ev_t, od_t, d0_t, d1_t
                                )
                            if uh2:
                                flush_and_accum(
                                    x_bits, u2, uw2_r[0], cq_r, ev_t, od_t, d0_t, d1_t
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
                                x_bits, b_buf[j], w_buf[j], cur_q_r, ev, od, d8_0, d8_1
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
                            flush_and_accum(
                                x_bits, qb0, qw0, cur_q_r, ev, od, d8_0, d8_1
                            )
                            flush_and_accum(
                                x_bits, qb1, qw1, cur_q_r, ev, od, d8_0, d8_1
                            )
                            flush_and_accum(
                                x_bits, qb2, qw2, cur_q_r, ev, od, d8_0, d8_1
                            )
                            flush_and_accum(
                                x_bits, qb3, qw3, cur_q_r, ev, od, d8_0, d8_1
                            )
                        run_tail3(k_g, x_bits, rem_r[0], cur_q_r, ev, od, d8_0, d8_1)

                    cq_f = cur_q_r[0]
                    if cq_f >= fx.Int32(0):
                        if cq_f < fx.Int32(2):
                            for r in range_constexpr(CH):
                                d8_0[r] = d8_0[r] + (ev[r] + od[r])
                        else:
                            for r in range_constexpr(CH):
                                d8_1[r] = d8_1[r] + (ev[r] + od[r])

                for r in range_constexpr(CH):
                    tg = d8_0[r] + d8_1[r]
                    sf = extract_sf(s_lo, s_hi, r)
                    acc_w[r] = fx.Float32(
                        fmath.fma(tg.ir_value(), sf.ir_value(), acc_w[r].ir_value())
                    )

            lds_w_off = wk * BN_WG + lane * CH
            for r in range_constexpr(CH):
                fx.ptr_store(acc_w[r].bitcast(fx.Int32), smem_ptr + (lds_w_off + r))
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

            if wk == 0:
                wt = fx.rocdl.s_buffer_load(wtp, rt).bitcast(fx.Float32)
                st0 = (n_lane_base >> 7) & fx.Int32(7)
                out_i32 = []
                for r in range_constexpr(CH):
                    base_r = lane * CH + r
                    s_acc = fx.make_rmem_tensor(1, fx.Float32)
                    s_acc[0] = fx.Float32(0.0)
                    for si in range_constexpr(8):
                        w_rot = (st0 + fx.Int32(si)) & fx.Int32(7)
                        p_val = smem[w_rot * BN_WG + base_r].bitcast(fx.Float32)
                        s_acc[0] = s_acc[0] + p_val
                    out_i32.append((s_acc[0] * wt).bitcast(fx.Int32))
                dst_b = (rt * N + n_lane_base) * 4
                _raw_store_v4i32(
                    op,
                    dst_b,
                    fx.Vector.from_elements(out_i32[0:4], fx.Int32),
                    NT_AUX,
                )
                _raw_store_v4i32(
                    op,
                    dst_b + 16,
                    fx.Vector.from_elements(out_i32[4:8], fx.Int32),
                    NT_AUX,
                )

    @flyc.jit
    def go(
        a: fx.Tensor,
        w_km: fx.Tensor,
        s_km: fx.Tensor,
        out: fx.Tensor,
        ids: fx.Tensor,
        sorted_routes: fx.Tensor,
        weights: fx.Tensor,
        routes: fx.Int32,
        stream: fx.Stream,
    ):
        w2_decode_gfx1201(a, w_km, s_km, out, ids, sorted_routes, weights).launch(
            grid=(GRID_X, routes), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, go)


def w2_decode(
    act: torch.Tensor,
    w2_km: torch.Tensor,
    s2_km: torch.Tensor,
    down: torch.Tensor,
    topk_ids: torch.Tensor,
    sorted_routes: torch.Tensor,
    topk_weights: torch.Tensor,
) -> None:
    """Write the weighted FP32 W2 output of every route to `down`."""
    routes = act.shape[0]
    _build_w2_decode(routes == topk_ids.shape[1])(
        act.view(-1).view(torch.int32),
        w2_km.view(-1).view(torch.int32),
        s2_km.view(-1),
        down.view(-1),
        topk_ids.view(-1),
        sorted_routes,
        topk_weights.view(-1),
        routes,
        torch.cuda.current_stream(act.device),
    )


def w2_prefill(
    act: torch.Tensor,
    w2_km: torch.Tensor,
    s2_km: torch.Tensor,
    down: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_padded: torch.Tensor,
) -> None:
    """Write the weighted FP32 W2 output of every route to `down`."""
    _build_w2_prefill()(
        act.view(-1).view(torch.int32),
        w2_km.view(-1).view(torch.int32),
        s2_km.view(-1),
        down.view(-1),
        topk_ids.view(-1),
        topk_weights.view(-1).view(torch.int32),
        sorted_ids.view(-1),
        expert_ids.view(-1),
        num_padded.view(-1),
        act.shape[0],
        expert_ids.numel(),
        torch.cuda.current_stream(act.device),
    )
