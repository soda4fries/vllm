# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W1 and the clamped ReLU² activation for MXFP4 experts on gfx1201.

Both kernels take BF16 activations and write the BF16 activation of every
route, computing `W @ X^T` on 16x16x16 BF16 WMMA tiles so that each lane owns
eight contiguous output columns of one route. `w1_decode` runs on the compact
expert tiles of `flydsl_compact_sort`; `w1_prefill` runs on the 64-row blocks of
`moe_align_block_size`.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu
from flydsl.expr import const_expr, range_constexpr

from vllm.models.mistral.mistral5.amd.flydsl_moe_gfx1151 import (
    _NEG_2_LOG2E,
    _activate_hw,
    _load_i32,
    _pack_bf16_pair,
    _raw_load_i32,
    _raw_load_v4i32,
    _raw_store_v4i32,
    _wave32_any,
)
from vllm.models.mistral.mistral5.amd.flydsl_moe_gfx1201 import (
    NT_AUX,
    _wmma_bf16,
    decode_pair,
)
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

TOPK = 10


@functools.cache
def _build_w1_decode(N: int, K: int, MAX_MT: int):
    WAVES = 4
    BK = 256
    assert K % BK == 0 and K >= BK
    assert MAX_MT in (1, 2, 3)
    TILE_M = MAX_MT * 16
    BN_WG = WAVES * 16
    assert N % BN_WG == 0
    GRID_X = N // BN_WG
    STEPS = K // BK
    THREADS = WAVES * 32
    KB_PER_BK = BK // 32

    # LDS (dwords): W tile and scales per wave, one 16-row X tile, the staged
    # route slots and their input rows.
    W_ROW_DW = 36
    W_TILE_DW = 16 * W_ROW_DW
    S_TILE_DW = 32
    X_ROW_DW = 132
    S_BASE_DW = WAVES * W_TILE_DW
    X_BASE_DW = S_BASE_DW + WAVES * S_TILE_DW
    RT_BASE_DW = X_BASE_DW + 16 * X_ROW_DW
    ROW_BASE_DW = RT_BASE_DW + 48
    TOTAL_LDS_DW = ROW_BASE_DW + 48

    X_CHUNKS_PER_ROW = BK // 8

    @flyc.kernel
    def w1_decode_gfx1201(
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
            for t in (a, w, s, out, tile_meta, tile_off, sorted_routes, num_tiles)
        ]

        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_arr = shared.allocate(fx.Array[fx.Int32, TOTAL_LDS_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((TOTAL_LDS_DW,), (1,)))

        def barrier():
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        tid = fx.thread_idx.x
        wk = tid // 32
        lane = tid % 32
        cc = lane % 16
        half = lane // 16

        ntiles = fx.rocdl.s_buffer_load(ntiles_p, 0)

        w_wave_lds = wk * W_TILE_DW
        s_wave_lds = S_BASE_DW + wk * S_TILE_DW

        # Each W load covers four 128-byte rows with eight lanes per row.
        w_r = lane // 8
        w_c = lane % 8
        s_r = lane // 2
        s_c = lane % 2

        def run_task(bx, tile_idx):
            meta = fx.rocdl.s_buffer_load(tmeta, tile_idx)
            e = meta >> 16
            t_cnt = meta & 65535
            base_off = fx.rocdl.s_buffer_load(toff, tile_idx)
            n_wave_base = (bx * WAVES + wk) * 16

            # Stage the tile's route slots and input rows.
            for r_it in range(tid, TILE_M, THREADS):
                if r_it < t_cnt:
                    rt_i = _raw_load_i32(sroutes, (base_off + r_it) * 4, 0, 0)
                    fx.ptr_store(rt_i, smem_ptr + (RT_BASE_DW + r_it))
                    # route // 10 for the at most 480 decode routes.
                    fx.ptr_store((rt_i * 52429) >> 19, smem_ptr + (ROW_BASE_DW + r_it))
                else:
                    fx.ptr_store(fx.Int32(0), smem_ptr + (RT_BASE_DW + r_it))
                    fx.ptr_store(fx.Int32(0), smem_ptr + (ROW_BASE_DW + r_it))
            barrier()

            if e < 0:
                z4 = fx.Vector.from_elements([fx.Int32(0)] * 4, fx.Int32)
                n_col = n_wave_base + half * 8
                for mt in range_constexpr(MAX_MT):
                    m_idx = mt * 16 + cc
                    if m_idx < t_cnt:
                        rt = smem[RT_BASE_DW + m_idx]
                        _raw_store_v4i32(op, (rt * N + n_col) * 2, z4, 0)
            else:
                e_n_wave = e * N + n_wave_base
                w_row_stride_b = K // 2
                s_row_stride_b = K // 32
                w_g_base = (e_n_wave + w_r) * w_row_stride_b + w_c * 16
                s_g_base = (e_n_wave + s_r) * s_row_stride_b + s_c * 4

                def issue_w(k_step):
                    k_b = k_step * (BK // 2)
                    return [
                        _raw_load_v4i32(
                            wp, w_g_base + k_b, (4 * g) * w_row_stride_b, NT_AUX
                        )
                        for g in range_constexpr(4)
                    ]

                def store_w_lds(w_regs):
                    for g in range_constexpr(4):
                        dst = w_wave_lds + (4 * g + w_r) * W_ROW_DW + w_c * 4
                        fx.ptr_store(w_regs[g], smem_ptr + dst)

                def issue_s(k_step):
                    return _raw_load_i32(sp, s_g_base + k_step * (BK // 32), 0, 0)

                def store_s_lds(s_reg):
                    fx.ptr_store(s_reg, smem_ptr + (s_wave_lds + s_r * 2 + s_c))

                def load_x_mt(k_step, mt_idx, mt_rows):
                    k_b = k_step * (BK * 2)
                    active_chunks = mt_rows * fx.Int32(X_CHUNKS_PER_ROW)
                    m_base = mt_idx * 16
                    for cid in range(tid, active_chunks, THREADS):
                        xr = cid // fx.Int32(X_CHUNKS_PER_ROW)
                        xc = cid % fx.Int32(X_CHUNKS_PER_ROW)
                        x_row = smem[ROW_BASE_DW + m_base + xr]
                        xv = _raw_load_v4i32(ap, x_row * (K * 2) + k_b + xc * 16, 0, 0)
                        fx.ptr_store(
                            xv, smem_ptr + (X_BASE_DW + xr * X_ROW_DW + xc * 4)
                        )

                def load_x_frag(x_lds_row, k16_idx):
                    off = x_lds_row + k16_idx * 8 + half * 4
                    return fx.Vector.from_elements(
                        [smem[off + i] for i in range_constexpr(4)], fx.Int32
                    )

                def read_scales_lds():
                    s_base = s_wave_lds + cc * 2
                    sw0 = smem[s_base]
                    sw1 = smem[s_base + 1]
                    any_e = fx.Boolean(False)
                    for bi in range_constexpr(4):
                        b0 = (sw0 >> (bi * 8)) & 255
                        b1 = (sw1 >> (bi * 8)) & 255
                        any_e = any_e | (b0 < 2) | (b0 > 252) | (b1 < 2) | (b1 > 252)
                    return sw0, sw1, _wave32_any(any_e)

                def compute_mt(sw0, sw1, is_edge, acc, mt_rows):
                    cc_safe = (cc < mt_rows).select(cc, fx.Int32(0))
                    x_lds_row = X_BASE_DW + cc_safe * X_ROW_DW
                    w_row_base = w_wave_lds + cc * W_ROW_DW

                    def accumulate(edge):
                        for kb in range(KB_PER_BK):
                            xf0 = load_x_frag(x_lds_row, kb * 2)
                            xf1 = load_x_frag(x_lds_row, kb * 2 + 1)
                            hi_sw = (fx.Int32(kb) >> 2) != 0
                            sw = fx.Int32(hi_sw.select(sw1, sw0))
                            sb = (sw >> ((kb & 3) * 8)) & 255
                            w_off = w_row_base + kb * 4
                            wf0, wf1 = decode_pair(
                                smem[w_off + half], smem[w_off + 2 + half], sb, edge
                            )
                            acc.store(_wmma_bf16(wf0, xf0, acc.load()))
                            acc.store(_wmma_bf16(wf1, xf1, acc.load()))

                    if is_edge:
                        accumulate(True)
                    else:
                        accumulate(False)

                def store_epilogue(accs_list, active_mt):
                    n_col = n_wave_base + half * 8
                    for mt in range_constexpr(active_mt):
                        m_idx = mt * 16 + cc
                        if m_idx < t_cnt:
                            rt = smem[RT_BASE_DW + m_idx]
                            acc_m = accs_list[mt]
                            act_pairs = []
                            for j in range_constexpr(4):
                                a0 = _activate_hw(
                                    acc_m[2 * j], clamp, inv_clamp, neg_2log2e_inv_clamp
                                )
                                a1 = _activate_hw(
                                    acc_m[2 * j + 1],
                                    clamp,
                                    inv_clamp,
                                    neg_2log2e_inv_clamp,
                                )
                                act_pairs.append(_pack_bf16_pair(a0, a1))
                            _raw_store_v4i32(
                                op,
                                (rt * N + n_col) * 2,
                                fx.Vector.from_elements(act_pairs, fx.Int32),
                                0,
                            )

                def run_tier(active_mt):
                    accs = [
                        fx.make_rmem_tensor(8, fx.Float32) for _ in range(active_mt)
                    ]
                    for mt in range_constexpr(active_mt):
                        accs[mt].fill(0)

                    mt_rows_list = []
                    for mt in range_constexpr(active_mt):
                        rem = t_cnt - fx.Int32(mt * 16)
                        mt_rows_list.append(
                            (rem > fx.Int32(16)).select(fx.Int32(16), rem)
                        )

                    for step in range(STEPS):
                        w_c_reg = issue_w(step)
                        s_c_reg = issue_s(step)
                        load_x_mt(step, 0, mt_rows_list[0])
                        store_w_lds(w_c_reg)
                        store_s_lds(s_c_reg)
                        barrier()
                        sw0, sw1, is_e = read_scales_lds()
                        compute_mt(sw0, sw1, is_e, accs[0], mt_rows_list[0])
                        for mt in range_constexpr(1, active_mt):
                            barrier()
                            load_x_mt(step, mt, mt_rows_list[mt])
                            barrier()
                            compute_mt(sw0, sw1, is_e, accs[mt], mt_rows_list[mt])
                        if step + 1 < STEPS:
                            barrier()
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
        w1_decode_gfx1201(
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
        ).launch(grid=(GRID_X, max_tiles), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, go)


def w1_decode(
    x: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    act: torch.Tensor,
    tiles: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    max_mt: int,
    clamp: float,
) -> None:
    """Write the activation of every route of up to 48 tokens to `act`."""
    inv = 1.0 / clamp
    routes = act.shape[0]
    _build_w1_decode(w1.shape[1], x.shape[1], max_mt)(
        x.view(-1).view(torch.int32),
        w1.view(-1).view(torch.int32),
        s1.view(-1).view(torch.int32),
        act.view(-1),
        *tiles,
        float(clamp),
        inv,
        _NEG_2_LOG2E * inv,
        routes,
        torch.cuda.current_stream(x.device),
    )


@functools.cache
def _build_w1_prefill(N: int, K: int):
    BM = 64
    BK = 128
    WAVES_N = 8
    NT = 2
    MT = BM // 16
    BN = WAVES_N * NT * 16
    assert K % BK == 0 and K >= 2 * BK
    assert N % BN == 0
    N_TILES_GRID = N // BN
    STEPS = K // BK
    THREADS = WAVES_N * 32
    N_Q = BK // 64
    KB_PER_BK = BK // 32
    S_WORDS = BK // 128
    NW_V = NT * N_Q
    NS_V = NT * S_WORDS

    # Two LDS stages of padded 64 x BK BF16 input rows.
    X_ROW_DW = 68
    X_STAGE_DW = ((BM * X_ROW_DW + 3) // 4) * 4
    TOTAL_LDS_DW = 2 * X_STAGE_DW

    X_CHUNKS_PER_ROW = BK // 8
    X_LD_ITERS = (BM * X_CHUNKS_PER_ROW + THREADS - 1) // THREADS

    @flyc.kernel
    def w1_prefill_gfx1201(
        a: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        out: fx.Tensor,
        sorted_ids: fx.Tensor,
        expert_ids: fx.Tensor,
        num_padded: fx.Tensor,
        num_routes: fx.Int32,
        clamp: fx.Float32,
        inv_clamp: fx.Float32,
        neg_2log2e_inv_clamp: fx.Float32,
    ):
        ap, wp, sp, op, sidp, eidp, npadp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (a, w, s, out, sorted_ids, expert_ids, num_padded)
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

        def barrier():
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        if block * BM < npad:
            tid = fx.thread_idx.x
            wk = tid // 32
            lane = tid % 32
            cc = lane % 16
            half = lane // 16

            expert = fx.rocdl.s_buffer_load(eidp, block)
            n_wave_base = (pid_n * WAVES_N + wk) * (NT * 16)
            s_base = block * BM

            x_row_byte_offs = []
            x_lds_dsts = []
            x_chunk_rows = []
            for it in range_constexpr(X_LD_ITERS):
                cid = it * THREADS + tid
                xr = cid // X_CHUNKS_PER_ROW
                xc = cid % X_CHUNKS_PER_ROW
                xr_c = (xr < BM).select(xr, fx.Int32(0))
                rt = fx.rocdl.s_buffer_load(sidp, s_base + xr_c)
                row_safe = ((xr < BM) & (rt < num_routes)).select(
                    rt // TOPK, fx.Int32(0)
                )
                x_row_byte_offs.append(row_safe * (K * 2) + xc * 16)
                x_lds_dsts.append(xr_c * X_ROW_DW + xc * 4)
                x_chunk_rows.append(xr)

            # Half 0 loads k 0..31 and half 1 loads k 32..63 of each 64-wide
            # quarter directly into registers.
            e_n_wave = expert * N + n_wave_base
            w_dir_bases = [
                (e_n_wave + nt * 16 + cc) * (K // 2) + half * 16
                for nt in range_constexpr(NT)
            ]
            s_ld_bases = [
                (e_n_wave + nt * 16 + cc) * (K // 128) for nt in range_constexpr(NT)
            ]
            x_lds_rows = [(mt * 16 + cc) * X_ROW_DW for mt in range_constexpr(MT)]

            accs = [
                [fx.make_rmem_tensor(8, fx.Float32) for _ in range(NT)]
                for _ in range(MT)
            ]
            for mt in range_constexpr(MT):
                for nt in range_constexpr(NT):
                    accs[mt][nt].fill(0)

            def issue_x(step_idx, active_mt):
                k_bytes = step_idx * (BK * 2)
                n_it = (active_mt * 16 * X_CHUNKS_PER_ROW + THREADS - 1) // THREADS
                return [
                    _raw_load_v4i32(ap, x_row_byte_offs[it] + k_bytes, 0, 0)
                    for it in range_constexpr(n_it)
                ]

            def store_x(x_regs, stage_off, active_mt):
                active_chunks = active_mt * 16 * X_CHUNKS_PER_ROW
                n_it = (active_chunks + THREADS - 1) // THREADS
                for it in range_constexpr(n_it):
                    if const_expr((it + 1) * THREADS <= active_chunks):
                        fx.ptr_store(
                            x_regs[it], smem_ptr + (stage_off + x_lds_dsts[it])
                        )
                    else:
                        if x_chunk_rows[it] < active_mt * 16:
                            fx.ptr_store(
                                x_regs[it], smem_ptr + (stage_off + x_lds_dsts[it])
                            )

            def issue_w(step_idx):
                k_bytes = step_idx * (BK // 2)
                return [
                    _raw_load_v4i32(wp, w_dir_bases[nt] + k_bytes, q * 32, 0)
                    for nt in range_constexpr(NT)
                    for q in range_constexpr(N_Q)
                ]

            def issue_s(step_idx):
                return [
                    _load_i32(sp, s_ld_bases[nt] + step_idx * S_WORDS + sw)
                    for nt in range_constexpr(NT)
                    for sw in range_constexpr(S_WORDS)
                ]

            def load_x_frag(stage_off, mt, k16_idx):
                # One ds_load_b128: eight BF16 at k = half * 8 + 0..7.
                off = stage_off + x_lds_rows[mt] + k16_idx * 8 + half * fx.Int32(4)
                return fx.Vector.from_elements(
                    [smem[off + fx.Int32(i)] for i in range_constexpr(4)], fx.Int32
                )

            def get_w_pair_for_kb(w_regs, nt, kb):
                """Words of group `kb`: half 0 gets (k0..7, k16..23) and half 1
                gets (k8..15, k24..31)."""
                wv = w_regs[nt * N_Q + (kb // 2)]
                if const_expr(kb % 2 == 0):
                    w1_s = wv[1].shuffle_xor(16, 32)
                    w3_s = wv[3].shuffle_xor(16, 32)
                    return (
                        (half == 0).select(wv[0], w1_s),
                        (half == 0).select(wv[2], w3_s),
                    )
                w0_s = wv[0].shuffle_xor(16, 32)
                w2_s = wv[2].shuffle_xor(16, 32)
                return (
                    (half == 0).select(w0_s, wv[1]),
                    (half == 0).select(w2_s, wv[3]),
                )

            def get_sb(s_list, nt, kb):
                sw = s_list[nt * S_WORDS + (kb // 4)]
                return (sw >> ((kb % 4) * 8)) & 255

            def has_any_edge(s_list):
                any_e = fx.Boolean(False)
                for nt in range_constexpr(NT):
                    for kb in range_constexpr(KB_PER_BK):
                        sb = get_sb(s_list, nt, kb)
                        any_e = any_e | (sb < 2) | (sb > 252)
                return _wave32_any(any_e)

            def compute_bk(stage_off, w_regs, s_list, active_mt):
                def accumulate(edge):
                    for kb in range_constexpr(KB_PER_BK):
                        for nt in range_constexpr(NT):
                            w0, w1 = get_w_pair_for_kb(w_regs, nt, kb)
                            wf0, wf1 = decode_pair(w0, w1, get_sb(s_list, nt, kb), edge)
                            for mt in range_constexpr(active_mt):
                                accs[mt][nt].store(
                                    _wmma_bf16(
                                        wf0,
                                        load_x_frag(stage_off, mt, kb * 2),
                                        accs[mt][nt].load(),
                                    )
                                )
                            for mt in range_constexpr(active_mt):
                                accs[mt][nt].store(
                                    _wmma_bf16(
                                        wf1,
                                        load_x_frag(stage_off, mt, kb * 2 + 1),
                                        accs[mt][nt].load(),
                                    )
                                )

                if has_any_edge(s_list):
                    accumulate(True)
                else:
                    accumulate(False)

            def run_k_loop(active_mt):
                s_buf = fx.make_rmem_tensor(NS_V, fx.Int32)
                w_buf = [fx.make_rmem_tensor(4, fx.Int32) for _ in range(NW_V)]

                x0 = issue_x(fx.Int32(0), active_mt)
                w0 = issue_w(fx.Int32(0))
                s0 = issue_s(fx.Int32(0))
                store_x(x0, fx.Int32(0), active_mt)
                for vi in range_constexpr(NW_V):
                    w_buf[vi].store(w0[vi])
                for si in range_constexpr(NS_V):
                    s_buf[si] = s0[si]
                barrier()

                for step in range(STEPS):
                    has_nxt = step + 1 < STEPS
                    nxt = fx.Boolean(has_nxt).select(step + 1, fx.Int32(STEPS - 1))
                    cur_off = (step & 1) * X_STAGE_DW
                    nxt_off = ((step + 1) & 1) * X_STAGE_DW
                    x_nxt = issue_x(nxt, active_mt)
                    w_nxt = issue_w(nxt)
                    s_nxt = issue_s(nxt)
                    fx.rocdl.sched_barrier(0)
                    compute_bk(
                        cur_off,
                        [w_buf[vi].load() for vi in range_constexpr(NW_V)],
                        [s_buf[si] for si in range_constexpr(NS_V)],
                        active_mt,
                    )
                    if has_nxt:
                        store_x(x_nxt, nxt_off, active_mt)
                        for vi in range_constexpr(NW_V):
                            w_buf[vi].store(w_nxt[vi])
                        for si in range_constexpr(NS_V):
                            s_buf[si] = s_nxt[si]
                        barrier()

            # Skip the 16-row tiles past the block's last live route.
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

            # Lane (half, cc) owns route `mt * 16 + cc` and eight contiguous
            # columns `n_wave_base + nt * 16 + half * 8 + 0..7`.
            for mt in range_constexpr(MT):
                rt = _raw_load_i32(
                    sidp, (s_base + fx.Int32(mt * 16) + cc) * fx.Int32(4), 0, 0
                )
                if rt < num_routes:
                    for nt in range_constexpr(NT):
                        n_col = n_wave_base + fx.Int32(nt * 16) + half * fx.Int32(8)
                        av = accs[mt][nt].load()
                        act_pairs = []
                        for j in range_constexpr(4):
                            a0 = _activate_hw(
                                av[2 * j], clamp, inv_clamp, neg_2log2e_inv_clamp
                            )
                            a1 = _activate_hw(
                                av[2 * j + 1], clamp, inv_clamp, neg_2log2e_inv_clamp
                            )
                            act_pairs.append(_pack_bf16_pair(a0, a1))
                        _raw_store_v4i32(
                            op,
                            (rt * fx.Int32(N) + n_col) * fx.Int32(2),
                            fx.Vector.from_elements(act_pairs, fx.Int32),
                            NT_AUX,
                        )

    @flyc.jit
    def go(
        a: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        out: fx.Tensor,
        sorted_ids: fx.Tensor,
        expert_ids: fx.Tensor,
        num_padded: fx.Tensor,
        num_routes: fx.Int32,
        clamp: fx.Float32,
        inv_clamp: fx.Float32,
        neg_2log2e_inv_clamp: fx.Float32,
        blocks: fx.Int32,
        stream: fx.Stream,
    ):
        w1_prefill_gfx1201(
            a,
            w,
            s,
            out,
            sorted_ids,
            expert_ids,
            num_padded,
            num_routes,
            clamp,
            inv_clamp,
            neg_2log2e_inv_clamp,
        ).launch(grid=(N_TILES_GRID, blocks), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, go)


def w1_prefill(
    x: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    act: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_padded: torch.Tensor,
    clamp: float,
) -> None:
    """Write the activation of every route to `act`, 64 sorted routes a block."""
    inv = 1.0 / clamp
    _build_w1_prefill(w1.shape[1], x.shape[1])(
        x.view(-1).view(torch.int32),
        w1.view(-1).view(torch.int32),
        s1.view(-1).view(torch.int32),
        act.view(-1),
        sorted_ids.view(-1),
        expert_ids.view(-1),
        num_padded.view(-1),
        act.shape[0],
        float(clamp),
        inv,
        _NEG_2_LOG2E * inv,
        expert_ids.numel(),
        torch.cuda.current_stream(x.device),
    )
