# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill for NemoChonk-Nano's packed MXFP4 experts on gfx1151.

Two FlyDSL WMMA GEMMs over `moe_align_block_size` blocks of 64 routes run on
BF16 activations: W1 with the clamped ReLU² epilogue, then W2 with the route
weights. The ten routed outputs are summed in torch.sum's order. Batches of
`SORTED_MIN_TOKENS` or more run the compact sorted-route kernels instead.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl.expr import const_expr, range_constexpr

from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.models.mistral.mistral5.amd.flydsl_moe_gfx1151 import (
    _NEG_2_LOG2E,
    _activate_hw,
    _decode_mxfp4_word_fast,
    _decode_mxfp4_word_slow,
    _load_i32,
    _make_b_pair_gfx11,
    _make_mxfp4_perm_tables,
    _raw_load_v4i32,
    _wave32_any,
    _wmma_bf16_gfx11,
    flydsl_sum_top10,
)
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

BLOCK_M = 64
_WAVES_N = 8
_NT_AUX = 6  # slc | dlc: stream outputs past the last-level cache


def _decode_fast(w0, w1, sb):
    """Decode 16 E2M1 nibbles for an E8M0 scale byte in 2..252."""
    tables = _make_mxfp4_perm_tables(sb)
    return _decode_mxfp4_word_fast(w0, *tables) + _decode_mxfp4_word_fast(w1, *tables)


def _decode_slow(w0, w1, sb):
    """Decode with FP32 scaling, exact for every E8M0 byte."""
    scale = (sb == 0).select(fx.Int32(0x00400000), sb << 23).bitcast(fx.Float32)
    return _decode_mxfp4_word_slow(w0, scale) + _decode_mxfp4_word_slow(w1, scale)


def _store_raw(ptr, off_bytes, val_i32, intrinsic):
    llvm.call_intrinsic(
        None,
        intrinsic,
        [
            val_i32.ir_value(),
            fx.rocdl.get_buffer_rsrc(ptr),
            fx.Int32(off_bytes).ir_value(),
            fx.Int32(0).ir_value(),
            fx.Int32(_NT_AUX).ir_value(),
        ],
        [],
        [],
    )


def _store_raw_bf16(ptr, off_elems, val_bf16):
    _store_raw(
        ptr,
        fx.Int32(off_elems) * fx.Int32(2),
        val_bf16.bitcast(fx.Int16),
        "llvm.amdgcn.raw.ptr.buffer.store.i16",
    )


def _store_raw_f32(ptr, off_elems, val_f32):
    _store_raw(
        ptr,
        fx.Int32(off_elems) * fx.Int32(4),
        val_f32.bitcast(fx.Int32),
        "llvm.amdgcn.raw.ptr.buffer.store.i32",
    )


@functools.cache
def _build_prefill_matmul(N: int, K: int, TOPK: int, DOWN: bool):
    # W2 (K = intermediate) takes 256-wide K steps from a single LDS stage;
    # W1 takes 128-wide steps, double-buffered, two 16-column tiles per wave.
    BM, WAVES_N = BLOCK_M, _WAVES_N
    BK, NT, STAGES = (256, 1, 1) if DOWN else (128, 2, 2)
    assert K % BK == 0 and K >= 2 * BK
    MT = BM // 16
    BN = WAVES_N * NT * 16
    assert N % BN == 0
    N_TILES_GRID = N // BN
    STEPS = K // BK
    THREADS = WAVES_N * 32
    N_Q = BK // 64
    KB_PER_BK = BK // 32
    S_WORDS = BK // 128
    NW_V = NT * N_Q
    NS_V = NT * S_WORDS

    # Padding LDS rows by 16 B avoids bank conflicts on 8-dword WMMA reads.
    X_ROW_DW = 68 if BK == 128 else 132
    X_STAGE_DW = ((BM * X_ROW_DW + 3) // 4) * 4
    TOTAL_LDS_DW = STAGES * X_STAGE_DW

    X_CHUNKS_PER_ROW = BK // 8  # 16 B (8 BF16) per v4i32 load
    X_TOTAL_CHUNKS = BM * X_CHUNKS_PER_ROW
    X_LD_ITERS = (X_TOTAL_CHUNKS + THREADS - 1) // THREADS

    @flyc.kernel
    def grouped_mxfp4_prefill_gfx11(
        a: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        out: fx.Tensor,
        route_ids: fx.Tensor,
        weights: fx.Tensor,
        sorted_ids: fx.Tensor,
        expert_ids: fx.Tensor,
        num_padded: fx.Tensor,
        num_routes: fx.Int32,
        clamp: fx.Float32,
        inv_clamp: fx.Float32,
        neg_2log2e_inv_clamp: fx.Float32,
    ):
        ap, wp, sp, op, rdp, wtp, sidp, eidp, npadp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (
                a,
                w,
                s,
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
            n_wave_base = (pid_n * WAVES_N + wk) * (NT * 16)
            s_base = block * BM

            # Activation gather offsets and LDS destinations. Rows past the
            # expert's routes read row 0 and are dropped in the epilogue.
            x_row_byte_offs = []
            x_lds_dsts = []
            x_chunk_rows = []
            for it in range_constexpr(X_LD_ITERS):
                cid = it * THREADS + tid
                xr = cid // X_CHUNKS_PER_ROW
                xc = cid % X_CHUNKS_PER_ROW
                xr_c = (xr < BM).select(xr, fx.Int32(0))
                rt = fx.rocdl.s_buffer_load(sidp, s_base + xr_c)
                row_in = rt if const_expr(DOWN) else (rt // TOPK)
                row_safe = ((xr < BM) & (rt < num_routes)).select(row_in, fx.Int32(0))
                x_row_byte_offs.append(row_safe * (K * 2) + xc * 16)
                x_lds_dsts.append(xr_c * X_ROW_DW + xc * 4)
                x_chunk_rows.append(xr)

            # Half 0 of the wave loads k 0..31 of each 64, half 1 loads k 32..63.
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
                active_chunks = active_mt * 16 * X_CHUNKS_PER_ROW
                n_it = (active_chunks + THREADS - 1) // THREADS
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
                out_w = []
                for nt in range_constexpr(NT):
                    for q in range_constexpr(N_Q):
                        out_w.append(
                            _raw_load_v4i32(wp, w_dir_bases[nt] + k_bytes, q * 32, 0)
                        )
                return out_w

            def issue_s(step_idx):
                out_s = []
                for nt in range_constexpr(NT):
                    for sw in range_constexpr(S_WORDS):
                        out_s.append(
                            _load_i32(sp, s_ld_bases[nt] + step_idx * S_WORDS + sw)
                        )
                return out_s

            def load_x_a(stage_off, mt, k16_idx):
                off = stage_off + x_lds_rows[mt] + k16_idx * 8
                return fx.Vector.from_elements(
                    [smem[off + i] for i in range_constexpr(8)], fx.Int32
                )

            def get_w_pair(w_regs, nt, kb):
                wv = w_regs[nt * N_Q + (kb // 2)]
                if const_expr(kb % 2 == 0):
                    w2_s = wv[2].shuffle_xor(16, 32)
                    w3_s = wv[3].shuffle_xor(16, 32)
                    return (
                        (half == 0).select(wv[0], w2_s),
                        (half == 0).select(wv[1], w3_s),
                    )
                w0_s = wv[0].shuffle_xor(16, 32)
                w1_s = wv[1].shuffle_xor(16, 32)
                return (
                    (half == 0).select(w0_s, wv[2]),
                    (half == 0).select(w1_s, wv[3]),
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
                if has_any_edge(s_list):
                    for kb in range_constexpr(KB_PER_BK):
                        for nt in range_constexpr(NT):
                            sb = get_sb(s_list, nt, kb)
                            w0, w1 = get_w_pair(w_regs, nt, kb)
                            b0, b1 = _make_b_pair_gfx11(_decode_slow(w0, w1, sb), half)
                            for mt in range_constexpr(active_mt):
                                accs[mt][nt].store(
                                    _wmma_bf16_gfx11(
                                        load_x_a(stage_off, mt, kb * 2),
                                        b0,
                                        accs[mt][nt].load(),
                                    )
                                )
                            for mt in range_constexpr(active_mt):
                                accs[mt][nt].store(
                                    _wmma_bf16_gfx11(
                                        load_x_a(stage_off, mt, kb * 2 + 1),
                                        b1,
                                        accs[mt][nt].load(),
                                    )
                                )
                else:
                    for kb in range_constexpr(KB_PER_BK):
                        for nt in range_constexpr(NT):
                            sb = get_sb(s_list, nt, kb)
                            w0, w1 = get_w_pair(w_regs, nt, kb)
                            b0, b1 = _make_b_pair_gfx11(_decode_fast(w0, w1, sb), half)
                            for mt in range_constexpr(active_mt):
                                accs[mt][nt].store(
                                    _wmma_bf16_gfx11(
                                        load_x_a(stage_off, mt, kb * 2),
                                        b0,
                                        accs[mt][nt].load(),
                                    )
                                )
                            for mt in range_constexpr(active_mt):
                                accs[mt][nt].store(
                                    _wmma_bf16_gfx11(
                                        load_x_a(stage_off, mt, kb * 2 + 1),
                                        b1,
                                        accs[mt][nt].load(),
                                    )
                                )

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
                fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

                for step in range(STEPS):
                    has_nxt = step + 1 < STEPS
                    nxt = (has_nxt).select(step + 1, fx.Int32(STEPS - 1))
                    cur_off = (
                        (step & 1) * X_STAGE_DW
                        if const_expr(STAGES == 2)
                        else fx.Int32(0)
                    )
                    nxt_off = (
                        ((step + 1) & 1) * X_STAGE_DW
                        if const_expr(STAGES == 2)
                        else fx.Int32(0)
                    )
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
                        if const_expr(STAGES == 1):
                            fx.barrier(
                                address_spaces=lds_spaces,
                                scope=gpu.BarrierScope.Workgroup,
                            )
                        store_x(x_nxt, nxt_off, active_mt)
                        for vi in range_constexpr(NW_V):
                            w_buf[vi].store(w_nxt[vi])
                        for si in range_constexpr(NS_V):
                            s_buf[si] = s_nxt[si]
                        fx.barrier(
                            address_spaces=lds_spaces,
                            scope=gpu.BarrierScope.Workgroup,
                        )

            # A block's routes precede the `num_routes` padding, so the first
            # padded 16-row group bounds the M tiles that need computing.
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

            for mt in range_constexpr(MT):
                for j in range_constexpr(8):
                    r_even = fx.rocdl.s_buffer_load(sidp, s_base + mt * 16 + 2 * j)
                    r_odd = fx.rocdl.s_buffer_load(sidp, s_base + mt * 16 + 2 * j + 1)
                    rt = (half == 0).select(r_even, r_odd)
                    if rt < num_routes:
                        if const_expr(DOWN):
                            re_c = (r_even < num_routes).select(r_even, fx.Int32(0))
                            ro_c = (r_odd < num_routes).select(r_odd, fx.Int32(0))
                            wt_e = fx.rocdl.s_buffer_load(wtp, re_c).bitcast(fx.Float32)
                            wt_o = fx.rocdl.s_buffer_load(wtp, ro_c).bitcast(fx.Float32)
                            wt = (half == 0).select(wt_e, wt_o)
                            rid_e = fx.rocdl.s_buffer_load(rdp, re_c)
                            rid_o = fx.rocdl.s_buffer_load(rdp, ro_c)
                            valid = (half == 0).select(rid_e, rid_o) >= 0
                            for nt in range_constexpr(NT):
                                n_col = n_wave_base + nt * 16 + cc
                                val = valid.select(
                                    accs[mt][nt][j] * wt, fx.Float32(0.0)
                                )
                                _store_raw_f32(op, rt * N + n_col, val)
                        else:
                            for nt in range_constexpr(NT):
                                n_col = n_wave_base + nt * 16 + cc
                                res = _activate_hw(
                                    accs[mt][nt][j],
                                    clamp,
                                    inv_clamp,
                                    neg_2log2e_inv_clamp,
                                )
                                _store_raw_bf16(op, rt * N + n_col, res)

    @flyc.jit
    def go(
        a: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        out: fx.Tensor,
        route_ids: fx.Tensor,
        weights: fx.Tensor,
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
        grouped_mxfp4_prefill_gfx11(
            a,
            w,
            s,
            out,
            route_ids,
            weights,
            sorted_ids,
            expert_ids,
            num_padded,
            num_routes,
            clamp,
            inv_clamp,
            neg_2log2e_inv_clamp,
        ).launch(grid=(N_TILES_GRID, blocks), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, go)


def _prefill_matmul(
    a,
    w,
    scales,
    out,
    topk_ids,
    topk_weights,
    sorted_ids,
    expert_ids,
    num_padded,
    clamp: float,
    down: bool,
) -> None:
    n, k = w.shape[1], a.shape[1]
    fn = _build_prefill_matmul(n, k, topk_ids.shape[1], down)
    inv_clamp = 1.0 / clamp
    fn(
        a.view(-1).view(torch.int32),
        w.view(-1).view(torch.int32),
        scales.view(-1).view(torch.int32),
        out.view(-1),
        topk_ids.view(-1),
        topk_weights.view(-1).view(torch.int32),
        sorted_ids,
        expert_ids,
        num_padded,
        topk_ids.numel(),
        clamp,
        inv_clamp,
        _NEG_2_LOG2E * inv_clamp,
        expert_ids.numel(),
        torch.cuda.current_stream(),
    )


def grouped_prefill(
    x: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    clamp: float,
    act: torch.Tensor,
    down: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """W1, W2 and the top-10 sum over 64-route expert blocks."""
    # Masked routes go to expert zero; W2 writes zeros for them.
    sorted_ids, expert_ids, num_padded = moe_align_block_size(
        topk_ids.clamp_min(0), BLOCK_M, w1.shape[0], pad_sorted_ids=True
    )
    args = (topk_ids, topk_weights, sorted_ids, expert_ids, num_padded, clamp)
    _prefill_matmul(x, w1, s1, act, *args, down=False)
    _prefill_matmul(act, w2, s2, down, *args, down=True)
    flydsl_sum_top10(down, x.shape[0], output, aux=_NT_AUX)
