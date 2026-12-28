# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlyDSL MXFP4 routed experts for Mistral 5 decode on gfx950.

Routes are grouped by expert in blocks of 16 rows. GEMM1 runs scaled 16x16x128 MFMAs
on MXFP8 activations and preshuffled MXFP4 weights, then stores the clamped ReLU^2
as MXFP8 codes and scales. GEMM2 applies the route weights in FP32, and the top 10
are summed in the order of `mxfp4_prefill_gfx950`.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.qkv_chain_cooperative import _pin_accumulators
from aiter.ops.flydsl.kernels.qkv_front_common import (
    _maxnum,
    _pk_bf16,
    _xmax,
    _xor_lane,
)
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from vllm.models.mistral.mistral5.amd import mxfp4_w2_skip_gfx950
from vllm.models.mistral.mistral5.amd.mxfp4_prefill_gfx950 import (
    CM_NT,
    TOPK,
    E,
    H,
    _ds_bpermute_i32,
    _e4m3_pair,
    _e8m0_and_rescale_from_amax,
    _lds_ptr,
    compile_sum_top10,
)
from vllm.models.mistral.mistral5.amd.mxfp4_sum_norm_gfx950 import (
    sum_top10_rms_norm,
)

# Scale rows per block of 16 routes, followed by the tables of `mxfp4_w2_skip_gfx950`.
PACK_ROWS = 16 + 96


def _round_bf16_f32(x):
    pk = _pk_bf16(x, fx.Float32(0.0))
    return (pk << fx.Int32(16)).bitcast(fx.Float32)


def _clamped_relu2_exact(acc, clamp=16.0):
    """Exact match to Triton `_activate(acc, clamp)` + BF16 intermediate rounding."""
    gate = _round_bf16_f32(acc)
    zero = fx.Float32(0.0)
    pos = gate > zero
    g_pos = pos.select(gate, zero)
    t = fx.math.tanh(g_pos * fx.Float32(1.0 / clamp))
    clamped_bf16 = _round_bf16_f32(fx.Float32(clamp) * t)
    relu = _maxnum(clamped_bf16, zero)
    sq = _round_bf16_f32(relu * relu)
    return pos.select(sq, zero)


def _mfma_fp8_fp4(a_vec, w_vec, acc, sa, sw, opsel_b, opsel_hi_b):
    """Scaled 16x16x128 MFMA with FP8 activations and FP4 weights."""
    src2 = "$0" if acc is not None else "0"
    asm = (
        f"v_mfma_scale_f32_16x16x128_f8f6f4 $0, $1, $2, {src2}, $3, $4 "
        f"op_sel:[0,{opsel_b},0] op_sel_hi:[0,{opsel_hi_b},0] cbsz:0 blgp:4"
    )
    ops = [
        fx.as_ir_value(a_vec),
        fx.as_ir_value(w_vec),
        fx.as_ir_value(sa),
        fx.as_ir_value(sw),
    ]
    cons = "=a,v,v,v,v"
    if acc is not None:
        ops.append(fx.as_ir_value(acc))
        cons += ",0"
    return llvm.inline_asm(
        Vec.make_type(4, fx.Float32), ops, asm, cons, has_side_effects=True
    )


def _ones(v):
    return fx.Int32(
        llvm.call_intrinsic(T.i32, "llvm.ctpop.i32", [fx.as_ir_value(v)], [], [])
    )


def _columns(codes):
    """Bit l: some lane l of the four lane groups holds a nonzero FP8 code."""
    mask = fx.rocdl.ballot(T.i64, ((codes & fx.Int32(0x7F)) != fx.Int32(0)).ir_value())
    halves = Vec(llvm.bitcast(T.vec(2, T.i32), mask))
    half = fx.Int32(halves[0]) | fx.Int32(halves[1])
    return (half | half.shrui(fx.Int32(16))) & fx.Int32(0xFFFF)


def _pack_slots(words, wave, lane):
    """Pack the live columns of one 128-column step for `mxfp4_w2_skip_gfx950`.

    `words` holds the live bits of the step's four waves. A live column takes the next
    of 128 slots. Returns the lane's column, its LDS position in W2, a slot, the
    slot's entry and whether to write it. Lanes 0-31 write the column of its slot. The
    others mark the free slots with -1, which W2 turns into an out-of-range load.
    """
    i32 = fx.Int32
    words = [i32(fx.rocdl.readfirstlane(T.i32, words[i])) for i in range(4)]
    ones = [_ones(word) for word in words]
    used = ones[0] + ones[1] + ones[2] + ones[3]
    before, word = i32(0), words[0]
    for i in range(3):
        before = before + (wave > i32(i)).select(ones[i], i32(0))
        word = (wave > i32(i)).select(words[i + 1], word)
    bit = lane % i32(32)
    live = (word.shrui(bit) & i32(1)) != i32(0)
    slot = before + _ones(word & ((i32(1) << bit) - i32(1)))
    position = (slot << i32(6)) | ((slot << i32(2)) & i32(0x30))
    first = lane < i32(32)
    column = wave * i32(32) + bit
    return (
        column,
        live.select(position, i32(0)),
        first.select(slot, column),
        first.select(column, i32(-1)),
        first.select(live, column >= used),
    )


@functools.cache
def compile_prep_quant_sort(MAX_ITERS: int):
    """Pack routes in workgroup zero. Quantize one input per remaining group."""
    # Top-10 IDs are distinct within a token, so at most 160 rows select any expert.
    BM, MAX_BLKS_PER_E = 16, 10
    LDS_BYTES = 4160

    @fx.struct
    class PrepSmem:
        raw: fx.Array[fx.Uint8, LDS_BYTES, 16]

    @flyc.kernel(
        name=f"ml5_prep_mi{MAX_ITERS}",
        known_block_size=[512, 1, 1],
    )
    def kernel(
        arg_x: fx.Int64,
        arg_xq: fx.Int64,
        arg_xs: fx.Int64,
        arg_ids: fx.Int64,
        arg_blk_expert: fx.Int64,
        arg_blk_count: fx.Int64,
        arg_blk_routes: fx.Int64,
        arg_total_blks: fx.Int64,
        routes: fx.Int32,
        m_tokens: fx.Int32,
        max_blks: fx.Int32,
    ):
        bx = fx.block_idx.x
        tid = fx.thread_idx.x
        lds_raw = fx.SharedAllocator().allocate(PrepSmem).peek().raw.ptr
        lds_base = fx.Int32(fx.ptrtoint(lds_raw))

        if bx == fx.Int32(0):
            wave = tid // 64
            lane = tid % 64
            cnt_ptr_tid = _lds_ptr(lds_base, T.i32, tid * fx.Int32(4), align=4)
            fx.ptr_store(fx.Int32(0), cnt_ptr_tid)
            fx.gpu.barrier()

            ids_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_ids, num_records_bytes=routes * 4
            )
            my_e = []
            my_pos = []
            for it in range_constexpr(MAX_ITERS):
                r = tid + fx.Int32(it * 512)
                ev = fx.Int32(-1)
                pv = fx.Int32(0)
                if r < routes:
                    ev = fx.Int32(
                        buffer_ops.buffer_load(ids_rsrc, r, vec_width=1, dtype=fx.Int32)
                    )
                    if ev >= fx.Int32(0):
                        p_e = _lds_ptr(lds_base, T.i32, ev * fx.Int32(4), align=4)
                        pv = fx.Int32(
                            fx.atomic_add(
                                p_e, fx.Int32(1), syncscope=fx.rocdl.SyncScope.Workgroup
                            )
                        )
                my_e.append(ev)
                my_pos.append(pv)

            fx.gpu.barrier()

            c_e = fx.Int32(fx.ptr_load(cnt_ptr_tid, result_type=T.i32))
            n_blk = (c_e + fx.Int32(BM - 1)) // fx.Int32(BM)

            # Wave64 inclusive scan using llvm.amdgcn.ds.bpermute.
            val = n_blk
            for step in range_constexpr(6):
                d = 1 << step
                src_lane = (lane >= fx.Int32(d)).select(lane - fx.Int32(d), fx.Int32(0))
                prev = _ds_bpermute_i32(src_lane, val)
                val = val + (lane >= fx.Int32(d)).select(prev, fx.Int32(0))

            if lane == fx.Int32(63):
                fx.ptr_store(
                    val,
                    _lds_ptr(
                        lds_base, T.i32, fx.Int32(4096) + wave * fx.Int32(4), align=4
                    ),
                )
            fx.gpu.barrier()

            wave_off = fx.Int32(0)
            for w in range_constexpr(7):
                ws_v = fx.Int32(
                    fx.ptr_load(
                        _lds_ptr(
                            lds_base, T.i32, fx.Int32(4096) + fx.Int32(w * 4), align=4
                        ),
                        result_type=T.i32,
                    )
                )
                wave_off = wave_off + (fx.Int32(w) < wave).select(ws_v, fx.Int32(0))

            blk_off = wave_off + val - n_blk
            off_ptr_tid = _lds_ptr(
                lds_base, T.i32, fx.Int32(2048) + tid * fx.Int32(4), align=4
            )
            fx.ptr_store(blk_off, off_ptr_tid)

            if tid == fx.Int32(511):
                tot_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    arg_total_blks, num_records_bytes=4
                )
                buffer_ops.buffer_store(wave_off + val, tot_rsrc, fx.Int32(0))

            be_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_blk_expert, num_records_bytes=max_blks * 4
            )
            bc_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_blk_count, num_records_bytes=max_blks * 4
            )
            if c_e > fx.Int32(0):
                for b in range_constexpr(MAX_BLKS_PER_E):
                    rem = c_e - fx.Int32(b * BM)
                    if rem > fx.Int32(0):
                        cnt_b = (rem > fx.Int32(BM)).select(fx.Int32(BM), rem)
                        buffer_ops.buffer_store(tid, be_rsrc, blk_off + fx.Int32(b))
                        buffer_ops.buffer_store(cnt_b, bc_rsrc, blk_off + fx.Int32(b))

            fx.gpu.barrier()

            br_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_blk_routes, num_records_bytes=max_blks * BM * 4
            )
            for it in range_constexpr(MAX_ITERS):
                ev = my_e[it]
                if ev >= fx.Int32(0):
                    r = tid + fx.Int32(it * 512)
                    e_blk_off = fx.Int32(
                        fx.ptr_load(
                            _lds_ptr(
                                lds_base,
                                T.i32,
                                fx.Int32(2048) + ev * fx.Int32(4),
                                align=4,
                            ),
                            result_type=T.i32,
                        )
                    )
                    pv = my_pos[it]
                    buffer_ops.buffer_store(
                        r,
                        br_rsrc,
                        (e_blk_off + pv // fx.Int32(BM)) * fx.Int32(BM)
                        + (pv % fx.Int32(BM)),
                    )
        else:
            if tid < fx.Int32(384):
                tok = bx - fx.Int32(1)
                blk = tid // 16
                k16 = tid % 16
                x_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    arg_x, num_records_bytes=m_tokens * H * 2
                )
                xq_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    arg_xq, num_records_bytes=m_tokens * H
                )
                xs_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    arg_xs, num_records_bytes=m_tokens * (H // 32)
                )
                dw_idx = (
                    tok * fx.Int32(H) + blk * fx.Int32(32) + k16 * fx.Int32(2)
                ) // fx.Int32(2)
                pk = fx.Int32(
                    buffer_ops.buffer_load(x_rsrc, dw_idx, vec_width=1, dtype=fx.Int32)
                )
                x0 = (pk << fx.Int32(16)).bitcast(fx.Float32)
                x1 = (pk & fx.Int32(-65536)).bitcast(fx.Float32)
                ax0 = fx.Float32(
                    llvm.call_intrinsic(
                        T.f32, "llvm.fabs.f32", [fx.as_ir_value(x0)], [], []
                    )
                )
                ax1 = fx.Float32(
                    llvm.call_intrinsic(
                        T.f32, "llvm.fabs.f32", [fx.as_ir_value(x1)], [], []
                    )
                )
                am = _maxnum(ax0, ax1)
                am = _xmax(am, 1)
                am = _xmax(am, 2)
                am = _xmax(am, 4)
                am = _xmax(am, 8)
                sb, rescale = _e8m0_and_rescale_from_amax(am)
                pair16 = _e4m3_pair(x0 * rescale, x1 * rescale).to(fx.Int16)
                buffer_ops.buffer_store(pair16, xq_rsrc, dw_idx)
                if k16 == fx.Int32(0):
                    buffer_ops.buffer_store(
                        sb.to(fx.Int8), xs_rsrc, tok * fx.Int32(H // 32) + blk
                    )

    @flyc.jit
    def launch(
        arg_x: fx.Int64,
        arg_xq: fx.Int64,
        arg_xs: fx.Int64,
        arg_ids: fx.Int64,
        arg_blk_expert: fx.Int64,
        arg_blk_count: fx.Int64,
        arg_blk_routes: fx.Int64,
        arg_total_blks: fx.Int64,
        routes: fx.Int32,
        m_tokens: fx.Int32,
        max_blks: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_x,
            arg_xq,
            arg_xs,
            arg_ids,
            arg_blk_expert,
            arg_blk_count,
            arg_blk_routes,
            arg_total_blks,
            routes,
            m_tokens,
            max_blks,
        ).launch(grid=(m_tokens + 1, 1, 1), block=(512, 1, 1), stream=stream)

    return launch


@functools.cache
def compile_stage1_w1_act_quant(
    INTER: int, WAVES: int, LA: int, STRIDED: bool, PACK: bool
):
    """Compute W1, clamped ReLU squared and per-32 MXFP8 quantization.

    PACK also stores the tables of `mxfp4_w2_skip_gfx950` after the scales.
    """
    BN_PER_WAVE, CLAMP = 32, 16.0
    BN_WG = WAVES * BN_PER_WAVE
    assert INTER % BN_WG == 0
    N_TILES = INTER // BN_WG
    N_TILES16 = BN_PER_WAVE // 16
    N_PAIRS = BN_PER_WAVE // 32
    K_STEPS = H // 128
    K_SCB = H // 256
    THREADS = WAVES * 64
    assert not PACK or BN_WG == 128
    ACTS_ROWS = PACK_ROWS if PACK else 16
    W1_EXPERT_BYTES = (INTER // 16) * K_STEPS * 1024
    S1_EXPERT_BYTES = (INTER // 32) * K_SCB * 256

    name = f"ml5_s1_i{INTER}_w{WAVES}_la{LA}_st{int(STRIDED)}"
    name += "_pack" if PACK else ""

    @fx.struct
    class PackSmem:
        raw: fx.Array[fx.Uint8, 384 + 16, 16]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        arg_xq: fx.Int64,
        arg_xs: fx.Int64,
        arg_w1: fx.Int64,
        arg_s1: fx.Int64,
        arg_blk_expert: fx.Int64,
        arg_blk_count: fx.Int64,
        arg_blk_routes: fx.Int64,
        arg_total_blks: fx.Int64,
        arg_actq: fx.Int64,
        arg_acts: fx.Int64,
        m_tokens: fx.Int32,
        max_blks: fx.Int32,
        gy: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave = tid // 64 if const_expr(WAVES > 1) else fx.Int32(0)
        lane = tid % 64 if const_expr(WAVES > 1) else tid
        l16 = lane % 16
        q16 = lane // 16
        n_blk = fx.block_idx.x

        tot_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_total_blks, num_records_bytes=4
        )
        total_blks = fx.Int32(
            buffer_ops.buffer_load(
                tot_rsrc, fx.Int32(0), vec_width=1, dtype=fx.Int32, is_scalar=True
            )
        )

        be_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_blk_expert, num_records_bytes=max_blks * 4
        )
        bc_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_blk_count, num_records_bytes=max_blks * 4
        )
        br_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_blk_routes, num_records_bytes=max_blks * 16 * 4
        )
        xq_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_xq, num_records_bytes=m_tokens * H
        )
        xs_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_xs, num_records_bytes=m_tokens * (H // 32)
        )
        actq_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_actq, num_records_bytes=max_blks * 16 * INTER
        )
        acts_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_acts, num_records_bytes=max_blks * ACTS_ROWS * (INTER // 32)
        )

        sc_lane = q16 * fx.Int32(16) + l16
        w_lane_dw = (q16 * fx.Int32(256) + l16 * fx.Int32(16)) // fx.Int32(4)
        n_base32 = (n_blk * fx.Int32(WAVES) + wave) * fx.Int32(N_PAIRS)
        n_base16 = (n_blk * fx.Int32(WAVES) + wave) * fx.Int32(N_TILES16)

        if const_expr(PACK):
            shared = fx.Int32(
                fx.ptrtoint(fx.SharedAllocator().allocate(PackSmem).peek().raw.ptr)
            )

        def do_blk(blk):
            e = fx.Int32(
                buffer_ops.buffer_load(
                    be_rsrc, blk, vec_width=1, dtype=fx.Int32, is_scalar=True
                )
            )
            cnt = fx.Int32(
                buffer_ops.buffer_load(
                    bc_rsrc, blk, vec_width=1, dtype=fx.Int32, is_scalar=True
                )
            )

            w1_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_w1 + fx.Int64(e) * fx.Int64(W1_EXPERT_BYTES),
                num_records_bytes=W1_EXPERT_BYTES,
            )
            s1_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_s1 + fx.Int64(e) * fx.Int64(S1_EXPERT_BYTES),
                num_records_bytes=S1_EXPERT_BYTES,
            )

            s1_vals = [
                [
                    fx.Int32(
                        buffer_ops.buffer_load(
                            s1_rsrc,
                            ((n_base32 + fx.Int32(cp)) * fx.Int32(K_SCB) + fx.Int32(kb))
                            * fx.Int32(64)
                            + sc_lane,
                            vec_width=1,
                            dtype=fx.Int32,
                            cache_modifier=CM_NT,
                        )
                    )
                    for kb in range_constexpr(K_SCB)
                ]
                for cp in range_constexpr(N_PAIRS)
            ]

            def load_w1_k(ks):
                return [
                    Vec(
                        buffer_ops.buffer_load(
                            w1_rsrc,
                            (
                                (n_base16 + fx.Int32(ni)) * fx.Int32(K_STEPS)
                                + fx.Int32(ks)
                            )
                            * fx.Int32(256)
                            + w_lane_dw,
                            vec_width=4,
                            dtype=fx.Int32,
                            cache_modifier=CM_NT,
                        )
                    )
                    for ni in range_constexpr(N_TILES16)
                ]

            w1_q = {ks: load_w1_k(ks) for ks in range_constexpr(min(LA, K_STEPS))}

            valid_m = l16 < cnt
            r_m = fx.Int32(
                buffer_ops.buffer_load(
                    br_rsrc,
                    blk * fx.Int32(16) + l16,
                    vec_width=1,
                    dtype=fx.Int32,
                    mask=valid_m,
                )
            )
            tok_m = valid_m.select(r_m // fx.Int32(TOPK), fx.Int32(0))

            xs_dw_base = tok_m * fx.Int32(6)
            xs_v4 = Vec(
                buffer_ops.buffer_load(
                    xs_rsrc, xs_dw_base, vec_width=4, dtype=fx.Int32, mask=valid_m
                )
            )
            xs_v2 = Vec(
                buffer_ops.buffer_load(
                    xs_rsrc,
                    xs_dw_base + fx.Int32(4),
                    vec_width=2,
                    dtype=fx.Int32,
                    mask=valid_m,
                )
            )
            xs_dws = [
                fx.Int32(xs_v4[0]),
                fx.Int32(xs_v4[1]),
                fx.Int32(xs_v4[2]),
                fx.Int32(xs_v4[3]),
                fx.Int32(xs_v2[0]),
                fx.Int32(xs_v2[1]),
            ]

            a_row_dw = (tok_m * fx.Int32(H) + q16 * fx.Int32(16)) // fx.Int32(4)

            def load_a_k(ks):
                a0 = Vec(
                    buffer_ops.buffer_load(
                        xq_rsrc,
                        a_row_dw + fx.Int32(ks * 32),
                        vec_width=4,
                        dtype=fx.Int32,
                        mask=valid_m,
                    )
                )
                a1 = Vec(
                    buffer_ops.buffer_load(
                        xq_rsrc,
                        a_row_dw + fx.Int32(ks * 32 + 16),
                        vec_width=4,
                        dtype=fx.Int32,
                        mask=valid_m,
                    )
                )
                return Vec.from_elements(
                    [a0[j] for j in range(4)] + [a1[j] for j in range(4)], fx.Int32
                )

            a_q = {0: load_a_k(0), 1: load_a_k(1)}
            accs = [None] * N_TILES16
            for ks in range_constexpr(K_STEPS):
                if const_expr(ks + LA < K_STEPS):
                    w1_q[ks + LA] = load_w1_k(ks + LA)
                if const_expr(ks + 2 < K_STEPS):
                    a_q[ks + 2] = load_a_k(ks + 2)
                sa = valid_m.select(
                    (xs_dws[ks].shrui(q16 * fx.Int32(8))) & fx.Int32(0xFF),
                    fx.Int32(127),
                )
                w_cur = w1_q[ks]
                a_cur = a_q[ks]
                kb = ks // 2
                k_hi = ks % 2
                for ni in range_constexpr(N_TILES16):
                    accs[ni] = _mfma_fp8_fp4(
                        a_cur,
                        w_cur[ni],
                        accs[ni],
                        sa,
                        s1_vals[ni // 2][kb],
                        ni % 2,
                        k_hi,
                    )

            accs = _pin_accumulators(accs)

            row_base = q16 * fx.Int32(4)
            seen0 = seen1 = fx.Int32(0)
            if row_base < cnt:
                for ri in range_constexpr(4):
                    row = row_base + fx.Int32(ri)
                    if row < cnt:
                        out_row = blk * fx.Int32(16) + row
                        for cp in range_constexpr(N_PAIRS):
                            v0 = _clamped_relu2_exact(
                                fx.Float32(Vec(accs[2 * cp])[ri]), CLAMP
                            )
                            v1 = _clamped_relu2_exact(
                                fx.Float32(Vec(accs[2 * cp + 1])[ri]), CLAMP
                            )
                            am = _maxnum(v0, v1)
                            am = _xmax(am, 1)
                            am = _xmax(am, 2)
                            am = _xmax(am, 4)
                            am = _xmax(am, 8)
                            sb, rescale = _e8m0_and_rescale_from_amax(am)
                            q01 = _e4m3_pair(v0 * rescale, v1 * rescale)
                            q0 = q01 & fx.Int32(0xFF)
                            q1 = q01.shrui(fx.Int32(8))
                            if const_expr(PACK):
                                seen0, seen1 = seen0 | q0, seen1 | q1
                            col_base = (n_base32 + fx.Int32(cp)) * fx.Int32(32)
                            p0_16 = q0 | (_xor_lane(q0, 1, None) << fx.Int32(8))
                            dw0 = p0_16 | (_xor_lane(p0_16, 2, None) << fx.Int32(16))
                            p1_16 = q1 | (_xor_lane(q1, 1, None) << fx.Int32(8))
                            dw1 = p1_16 | (_xor_lane(p1_16, 2, None) << fx.Int32(16))
                            if (l16 & fx.Int32(3)) == fx.Int32(0):
                                dw_base = (
                                    out_row * fx.Int32(INTER) + col_base + l16
                                ) // fx.Int32(4)
                                buffer_ops.buffer_store(dw0, actq_rsrc, dw_base)
                                buffer_ops.buffer_store(
                                    dw1, actq_rsrc, dw_base + fx.Int32(4)
                                )
                            if l16 == fx.Int32(0):
                                scale_col = n_base32 + fx.Int32(cp)
                                if const_expr(PACK):
                                    # W2 reads the steps of one lane group at once.
                                    scale_col = wave * fx.Int32(INTER // 128) + n_blk
                                buffer_ops.buffer_store(
                                    sb.to(fx.Int8),
                                    acts_rsrc,
                                    out_row * fx.Int32(INTER // 32) + scale_col,
                                )
            if const_expr(PACK):
                word = _columns(seen0) | (_columns(seen1) << fx.Int32(16))
                live_ptr = shared + fx.Int32(384)
                if lane == fx.Int32(0):
                    fx.ptr_store(word, _lds_ptr(live_ptr, T.i32, wave * fx.Int32(4)))
                fx.gpu.barrier()
                live = [
                    fx.ptr_load(_lds_ptr(live_ptr, T.i32, fx.Int32(i * 4)))
                    for i in range(4)
                ]
                column, position, slot, entry, write = _pack_slots(live, wave, lane)
                # Lane l of W2 reads columns 32q+r and 32q+r+16, l = 16q+r.
                at = column // fx.Int32(32) * fx.Int32(64)
                at = at + column % fx.Int32(16) * fx.Int32(4)
                at = at + column // fx.Int32(16) % fx.Int32(2) * fx.Int32(2)
                if lane < fx.Int32(32):
                    fx.ptr_store(
                        position.to(fx.Int16), _lds_ptr(shared, T.i16, at, align=2)
                    )
                if write:
                    at = fx.Int32(256) + slot
                    fx.ptr_store(entry.to(fx.Int8), _lds_ptr(shared, T.i8, at, align=1))
                fx.gpu.barrier()
                # Three waves write one whole 128-byte line each.
                line = (wave * fx.Int32(8) + lane % fx.Int32(8)) * fx.Int32(16)
                table = (max_blks + blk * fx.Int32(6)) * fx.Int32(INTER // 2)
                buffer_ops.buffer_store(
                    llvm.load(
                        T.vec(4, T.i32),
                        llvm.inttoptr(
                            ir.Type.parse("!llvm.ptr<3>"),
                            fx.as_ir_value(shared + line),
                        ),
                        alignment=16,
                    ),
                    acts_rsrc,
                    table + n_blk * fx.Int32(384) + line,
                    mask=(lane < fx.Int32(8)) & (wave < fx.Int32(3)),
                    offset_is_bytes=True,
                )

        if const_expr(not STRIDED):
            blk = fx.block_idx.y
            if blk < total_blks:
                do_blk(blk)
        else:
            for it in range_constexpr(4):
                blk = fx.block_idx.y + fx.Int32(it) * gy
                if blk < total_blks:
                    do_blk(blk)

    @flyc.jit
    def launch(
        arg_xq: fx.Int64,
        arg_xs: fx.Int64,
        arg_w1: fx.Int64,
        arg_s1: fx.Int64,
        arg_blk_expert: fx.Int64,
        arg_blk_count: fx.Int64,
        arg_blk_routes: fx.Int64,
        arg_total_blks: fx.Int64,
        arg_actq: fx.Int64,
        arg_acts: fx.Int64,
        m_tokens: fx.Int32,
        max_blks: fx.Int32,
        gy: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_xq,
            arg_xs,
            arg_w1,
            arg_s1,
            arg_blk_expert,
            arg_blk_count,
            arg_blk_routes,
            arg_total_blks,
            arg_actq,
            arg_acts,
            m_tokens,
            max_blks,
            gy,
        ).launch(grid=(N_TILES, gy, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


@functools.cache
def compile_stage2_w2(INTER: int, LA: int, A_LA: int, STRIDED: bool):
    """Compute W2 and apply route weights in FP32."""
    WAVES, BN_PER_WAVE = 1, 32
    BN_WG = WAVES * BN_PER_WAVE
    K_STEPS = INTER // 128
    K_SCB = INTER // 256
    assert K_STEPS % 4 == 0
    N_TILES = H // BN_WG
    N_TILES16 = BN_PER_WAVE // 16
    N_PAIRS = BN_PER_WAVE // 32
    THREADS = WAVES * 64
    W2_EXPERT_BYTES = (H // 16) * K_STEPS * 1024
    S2_EXPERT_BYTES = (H // 32) * K_SCB * 256

    name = f"ml5_s2_i{INTER}_la{LA}_ala{A_LA}_st{int(STRIDED)}"

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        arg_actq: fx.Int64,
        arg_acts: fx.Int64,
        arg_w2: fx.Int64,
        arg_s2: fx.Int64,
        arg_blk_expert: fx.Int64,
        arg_blk_count: fx.Int64,
        arg_blk_routes: fx.Int64,
        arg_total_blks: fx.Int64,
        arg_wts: fx.Int64,
        arg_down: fx.Int64,
        routes: fx.Int32,
        m_tokens: fx.Int32,
        max_blks: fx.Int32,
        gy: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave = tid // 64 if const_expr(WAVES > 1) else fx.Int32(0)
        lane = tid % 64 if const_expr(WAVES > 1) else tid
        l16 = lane % 16
        q16 = lane // 16
        n_blk = fx.block_idx.x

        tot_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_total_blks, num_records_bytes=4
        )
        total_blks = fx.Int32(
            buffer_ops.buffer_load(
                tot_rsrc, fx.Int32(0), vec_width=1, dtype=fx.Int32, is_scalar=True
            )
        )

        be_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_blk_expert, num_records_bytes=max_blks * 4
        )
        bc_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_blk_count, num_records_bytes=max_blks * 4
        )
        actq_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_actq, num_records_bytes=max_blks * 16 * INTER
        )
        acts_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_acts, num_records_bytes=max_blks * 16 * (INTER // 32)
        )
        wts_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_wts, num_records_bytes=routes * 4
        )
        br_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_blk_routes, num_records_bytes=max_blks * 16 * 4
        )
        down_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_down, num_records_bytes=routes * H * 4
        )

        sc_lane = q16 * fx.Int32(16) + l16
        w_lane_dw = (q16 * fx.Int32(256) + l16 * fx.Int32(16)) // fx.Int32(4)
        n_base32 = (n_blk * fx.Int32(WAVES) + wave) * fx.Int32(N_PAIRS)
        n_base16 = (n_blk * fx.Int32(WAVES) + wave) * fx.Int32(N_TILES16)

        def do_blk(blk):
            e = fx.Int32(
                buffer_ops.buffer_load(
                    be_rsrc, blk, vec_width=1, dtype=fx.Int32, is_scalar=True
                )
            )
            cnt = fx.Int32(
                buffer_ops.buffer_load(
                    bc_rsrc, blk, vec_width=1, dtype=fx.Int32, is_scalar=True
                )
            )

            w2_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_w2 + fx.Int64(e) * fx.Int64(W2_EXPERT_BYTES),
                num_records_bytes=W2_EXPERT_BYTES,
            )
            s2_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_s2 + fx.Int64(e) * fx.Int64(S2_EXPERT_BYTES),
                num_records_bytes=S2_EXPERT_BYTES,
            )

            def load_w2_k(ks):
                return [
                    Vec(
                        buffer_ops.buffer_load(
                            w2_rsrc,
                            (
                                (n_base16 + fx.Int32(ni)) * fx.Int32(K_STEPS)
                                + fx.Int32(ks)
                            )
                            * fx.Int32(256)
                            + w_lane_dw,
                            vec_width=4,
                            dtype=fx.Int32,
                            cache_modifier=CM_NT,
                        )
                    )
                    for ni in range_constexpr(N_TILES16)
                ]

            def load_s2_kb(kb):
                return [
                    fx.Int32(
                        buffer_ops.buffer_load(
                            s2_rsrc,
                            ((n_base32 + fx.Int32(cp)) * fx.Int32(K_SCB) + fx.Int32(kb))
                            * fx.Int32(64)
                            + sc_lane,
                            vec_width=1,
                            dtype=fx.Int32,
                            cache_modifier=CM_NT,
                        )
                    )
                    for cp in range_constexpr(N_PAIRS)
                ]

            S2_LA = (LA + 1) // 2 + 1
            w2_q = {ks: load_w2_k(ks) for ks in range_constexpr(min(LA, K_STEPS))}
            s2_q = {kb: load_s2_kb(kb) for kb in range_constexpr(min(S2_LA, K_SCB))}

            valid_m = l16 < cnt
            in_row = blk * fx.Int32(16) + l16
            a_row_dw = (in_row * fx.Int32(INTER) + q16 * fx.Int32(16)) // fx.Int32(4)
            as_row_dw = (in_row * fx.Int32(INTER // 32)) // fx.Int32(4)

            row_base = q16 * fx.Int32(4)
            r_ids_v4 = Vec(
                buffer_ops.buffer_load(
                    br_rsrc,
                    blk * fx.Int32(16) + row_base,
                    vec_width=4,
                    dtype=fx.Int32,
                    mask=(row_base < cnt),
                )
            )
            pre_rids = [fx.Int32(r_ids_v4[ri]) for ri in range_constexpr(4)]
            pre_wts = None

            def load_a_k(ks):
                a0 = Vec(
                    buffer_ops.buffer_load(
                        actq_rsrc,
                        a_row_dw + fx.Int32(ks * 32),
                        vec_width=4,
                        dtype=fx.Int32,
                        mask=valid_m,
                    )
                )
                a1 = Vec(
                    buffer_ops.buffer_load(
                        actq_rsrc,
                        a_row_dw + fx.Int32(ks * 32 + 16),
                        vec_width=4,
                        dtype=fx.Int32,
                        mask=valid_m,
                    )
                )
                return Vec.from_elements(
                    [a0[j] for j in range(4)] + [a1[j] for j in range(4)], fx.Int32
                )

            def load_as_g4(g4):
                v4 = Vec(
                    buffer_ops.buffer_load(
                        acts_rsrc,
                        as_row_dw + fx.Int32(g4 * 4),
                        vec_width=4,
                        dtype=fx.Int32,
                        mask=valid_m,
                    )
                )
                return [fx.Int32(v4[j]) for j in range(4)]

            a_q = {ks: load_a_k(ks) for ks in range_constexpr(min(A_LA, K_STEPS))}
            as_q = {0: load_as_g4(0)}
            if const_expr(K_STEPS > 4):
                as_q[1] = load_as_g4(1)

            accs = [None] * N_TILES16
            for ks in range_constexpr(K_STEPS):
                if const_expr(ks + LA < K_STEPS):
                    w2_q[ks + LA] = load_w2_k(ks + LA)
                if const_expr(ks + A_LA < K_STEPS):
                    a_q[ks + A_LA] = load_a_k(ks + A_LA)
                kb = ks // 2
                k_hi = ks % 2
                if const_expr(k_hi == 0 and kb + S2_LA < K_SCB):
                    s2_q[kb + S2_LA] = load_s2_kb(kb + S2_LA)
                g4 = ks // 4
                if const_expr(ks % 4 == 0 and g4 + 2 < K_STEPS // 4):
                    as_q[g4 + 2] = load_as_g4(g4 + 2)
                if const_expr(ks == K_STEPS - 4):
                    pre_wts = [
                        fx.Float32(
                            buffer_ops.buffer_load(
                                wts_rsrc,
                                pre_rids[ri],
                                vec_width=1,
                                dtype=fx.Float32,
                                mask=((row_base + fx.Int32(ri)) < cnt),
                            )
                        )
                        for ri in range_constexpr(4)
                    ]

                as_dw = as_q[g4][ks % 4]
                sa = valid_m.select(
                    (as_dw.shrui(q16 * fx.Int32(8))) & fx.Int32(0xFF), fx.Int32(127)
                )
                a_cur = a_q[ks]
                w_cur = w2_q[ks]
                s_cur = s2_q[kb]
                for ni in range_constexpr(N_TILES16):
                    accs[ni] = _mfma_fp8_fp4(
                        a_cur, w_cur[ni], accs[ni], sa, s_cur[ni // 2], ni % 2, k_hi
                    )

            accs = _pin_accumulators(accs)

            if row_base < cnt:
                for ri in range_constexpr(4):
                    row = row_base + fx.Int32(ri)
                    if row < cnt:
                        r_id = pre_rids[ri]
                        wt = pre_wts[ri]
                        for ni in range_constexpr(N_TILES16):
                            val = fx.Float32(Vec(accs[ni])[ri]) * wt
                            col = (n_base16 + fx.Int32(ni)) * fx.Int32(16) + l16
                            buffer_ops.buffer_store(
                                val, down_rsrc, r_id * fx.Int32(H) + col
                            )

        if const_expr(not STRIDED):
            blk = fx.block_idx.y
            if blk < total_blks:
                do_blk(blk)
        else:
            for it in range_constexpr(4):
                blk = fx.block_idx.y + fx.Int32(it) * gy
                if blk < total_blks:
                    do_blk(blk)

    @flyc.jit
    def launch(
        arg_actq: fx.Int64,
        arg_acts: fx.Int64,
        arg_w2: fx.Int64,
        arg_s2: fx.Int64,
        arg_blk_expert: fx.Int64,
        arg_blk_count: fx.Int64,
        arg_blk_routes: fx.Int64,
        arg_total_blks: fx.Int64,
        arg_wts: fx.Int64,
        arg_down: fx.Int64,
        routes: fx.Int32,
        m_tokens: fx.Int32,
        max_blks: fx.Int32,
        gy: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_actq,
            arg_acts,
            arg_w2,
            arg_s2,
            arg_blk_expert,
            arg_blk_count,
            arg_blk_routes,
            arg_total_blks,
            arg_wts,
            arg_down,
            routes,
            m_tokens,
            max_blks,
            gy,
        ).launch(grid=(N_TILES, gy, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


def fused_mxfp4_experts_decode(
    output: torch.Tensor,
    x: torch.Tensor,
    w1_sh: torch.Tensor,
    s1_sh: torch.Tensor,
    w2_sh: torch.Tensor,
    s2_sh: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w2_rows: torch.Tensor | None = None,
    norm: tuple[torch.Tensor, float] | None = None,
) -> None:
    """Run one TP shard of at most 160 tokens on preshuffled weights.

    For two tokens or more, `w2_rows` (`mxfp4_w2_skip_gfx950.w2_to_rows`) serves W2
    and the rows that meet zero activations are skipped. The result is the same bits.
    With `norm` (weight, eps) the route sum is RMS-normalized in the same launch.
    """
    M = x.shape[0]
    INTER = w1_sh.shape[1]
    routes = M * TOPK
    assert w1_sh.shape[0] == E and x.shape[1] == H and topk_ids.shape[1] == TOPK
    assert M <= 160 and INTER == 4096 and x.dtype == torch.bfloat16
    assert x.is_contiguous() and output.is_contiguous()
    assert topk_ids.dtype == torch.int32 and topk_weights.dtype == torch.float32
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.contiguous()
    st = torch.cuda.current_stream(x.device)

    max_blks = min(routes, E) + routes // 16 + 4
    xq = x.new_empty((M, H), dtype=torch.uint8)
    xs = x.new_empty((M, H // 32), dtype=torch.uint8)
    blk_expert, blk_count = topk_ids.new_empty(max_blks), topk_ids.new_empty(max_blks)
    blk_routes = topk_ids.new_empty(max_blks * 16)
    total_blks = topk_ids.new_empty(1)
    skip = w2_rows is not None and M > 1
    actq = xq.new_empty((max_blks * 16, INTER))
    acts = xs.new_empty((max_blks * (PACK_ROWS if skip else 16), INTER // 32))
    down = topk_weights.new_empty((routes, H))

    if routes <= 160:
        # Limit idle workgroups when many routes share experts.
        w1_waves, w1_ahead, w2_ahead = 2, 4, 4
        strided = max_blks > 128
        gy = min(max_blks, 128)
    elif routes <= 320:
        w1_waves, w1_ahead, w2_ahead = 4, 6, 5
        strided = True
        gy = min(max_blks, 128)
    else:
        w1_waves, w1_ahead, w2_ahead = 4, 6, 4
        strided = False
        gy = max_blks
    if skip:
        w1_waves = 4  # `PACK` needs whole 128-column steps

    compile_prep_quant_sort((routes + 511) // 512)(
        *(t.data_ptr() for t in (x, xq, xs, topk_ids)),
        *(t.data_ptr() for t in (blk_expert, blk_count, blk_routes, total_blks)),
        routes, M, max_blks, st,
    )  # fmt: skip
    compile_stage1_w1_act_quant(INTER, w1_waves, w1_ahead, strided, skip)(
        *(t.data_ptr() for t in (xq, xs, w1_sh, s1_sh)),
        *(t.data_ptr() for t in (blk_expert, blk_count, blk_routes, total_blks)),
        actq.data_ptr(), acts.data_ptr(), M, max_blks, gy, st,
    )  # fmt: skip
    if skip:
        mxfp4_w2_skip_gfx950.run(
            (total_blks, blk_expert, blk_count, blk_routes, acts),
            (actq, w2_rows, s2_sh, topk_weights, down),
            max_blks,
            routes,
            st,
        )
    else:
        compile_stage2_w2(INTER, w2_ahead, 2, strided)(
            *(t.data_ptr() for t in (actq, acts, w2_sh, s2_sh)),
            *(t.data_ptr() for t in (blk_expert, blk_count, blk_routes, total_blks)),
            topk_weights.data_ptr(), down.data_ptr(), routes, M, max_blks, gy, st,
        )  # fmt: skip
    if norm is not None:
        sum_top10_rms_norm(down, topk_ids, *norm, output)
        return
    compile_sum_top10()(down.data_ptr(), topk_ids.data_ptr(), output.data_ptr(), M, st)
