# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlyDSL sparse-MQA prefill over the FP8 (`fp8_ds_mla`) cache on gfx1151.

Computes the same outputs as `triton_sparse_mqa_fp8_fwd` with one split: the
selected rows, masking, FP32 online softmax and `(out, max_logits, lse)`.

Each workgroup has two waves and handles one token and up to 16 heads. Lane
`(half, cc)` owns head `cc`, so the softmax row max and sum need one lane
shuffle each and the probabilities pack into the WMMA B operand in registers.
Each wave owns one 128-dim half of the head, which is one FP8 scale group, and
keeps its part of Q and of the accumulator in registers. E4M3 values decode to
BF16 exactly because the cache scales are powers of two. LDS holds a
double-buffered dot product exchange (one barrier per 32 KV rows) and V.
"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl.expr import const_expr, range_constexpr

from vllm.models.mistral.mistral5.amd.sparse_mqa_fp8_cache import (
    FP8_ROW_BYTES,
    HEAD_SIZE,
)
from vllm.models.mistral.mistral5.amd.sparse_mqa_triton import (
    triton_sparse_mqa_fp8_fwd,
)
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

_LOG2E = math.log2(math.e)
_LOGE2 = math.log(2.0)
_NEG_INF_BITS = 0xFF800000 - (1 << 32)
_POS_INF_BITS = 0x7F800000
_SIGN_HI16 = 0x80008000 - (1 << 32)
_NT_STORE_AUX = 6  # slc | dlc
_MAX_BUF_BYTES = (1 << 31) - 1  # signed 32-bit raw-buffer byte offsets
# Shorter calls stay on the Triton kernel.
_MIN_PREFILL_TOKENS = 16


def _perm(hi, lo, sel):
    return fx.Int32(fx.rocdl.perm_b32(fx.Int32(hi), fx.Int32(lo), fx.Int32(sel)))


def _ballot32(cond):
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(
            i32, "llvm.amdgcn.ballot.i32", [fx.Boolean(cond).ir_value()], [], []
        )
    )


def _exp2_hw(x):
    """Single-instruction hardware v_exp_f32 (matches Triton tl.exp2 on AMDGPU)."""
    f32 = fx.Float32.ir_type
    return fx.Float32(
        llvm.inline_asm(
            f32,
            [fx.Float32(x).ir_value()],
            "v_exp_f32 $0, $1",
            "=v,v",
            has_side_effects=False,
        )
    )


def _log2_f32(x):
    f32 = fx.Float32.ir_type
    return fx.Float32(
        llvm.call_intrinsic(f32, "llvm.log2.f32", [fx.Float32(x).ir_value()], [], [])
    )


def _maxnum_f32(a, b):
    f32 = fx.Float32.ir_type
    return fx.Float32(
        llvm.call_intrinsic(
            f32,
            "llvm.maxnum.f32",
            [fx.Float32(a).ir_value(), fx.Float32(b).ir_value()],
            [],
            [],
        )
    )


def _wmma_bf16_gfx11(a, b, c):
    ty = ir.VectorType.get([16], ir.IntegerType.get_signless(16))
    out = ir.VectorType.get([8], fx.Float32.ir_type)
    left = llvm.bitcast(ty, a.ir_value())
    right = llvm.bitcast(ty, b.ir_value())
    return fx.Vector(
        fx.rocdl.wmma_f32_16x16x16_bf16_(out, left, right, c.ir_value()),
        shape=8,
        dtype=fx.Float32,
    )


def _raw_load_v4i32(ptr, voff_bytes, imm_bytes=0, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i32 = ir.IntegerType.get_signless(32)
    v4i32 = ir.VectorType.get([4], i32)
    vo = (fx.Int32(voff_bytes) + fx.Int32(imm_bytes)).ir_value()
    res = llvm.call_intrinsic(
        v4i32,
        "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
        [rsrc, vo, fx.Int32(0).ir_value(), fx.Int32(aux).ir_value()],
        [],
        [],
    )
    return fx.Vector(res, shape=4, dtype=fx.Int32)


def _kv_load(base, stride, row, offset):
    # The interleaved KV cache can span multiple GiB even for a short prompt.
    # Extend the row number before multiplication, and use a global load.
    addr = base + fx.Int64(row) * fx.Int64(stride) + fx.Int64(offset)
    ptr = llvm.inttoptr(ir.Type.parse("!llvm.ptr<1>"), addr.ir_value())
    ty = ir.VectorType.get([4], ir.IntegerType.get_signless(32))
    return fx.Vector(llvm.load(ty, ptr, alignment=1), shape=4, dtype=fx.Int32)


def _raw_load_i32(ptr, voff_bytes, imm_bytes=0, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i32 = ir.IntegerType.get_signless(32)
    vo = (fx.Int32(voff_bytes) + fx.Int32(imm_bytes)).ir_value()
    res = llvm.call_intrinsic(
        i32,
        "llvm.amdgcn.raw.ptr.buffer.load.i32",
        [rsrc, vo, fx.Int32(0).ir_value(), fx.Int32(aux).ir_value()],
        [],
        [],
    )
    return fx.Int32(res)


def _store_raw_bf16(ptr, off_elems, val_bf16, aux=_NT_STORE_AUX):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    vo = (fx.Int32(off_elems) * fx.Int32(2)).ir_value()
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.i16",
        [
            val_bf16.bitcast(fx.Int16).ir_value(),
            rsrc,
            vo,
            fx.Int32(0).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )


def _store_raw_f32(ptr, off_elems, val_f32, aux=_NT_STORE_AUX):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    vo = (fx.Int32(off_elems) * fx.Int32(4)).ir_value()
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.i32",
        [
            val_f32.bitcast(fx.Int32).ir_value(),
            rsrc,
            vo,
            fx.Int32(0).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )


def _decode_4fp8_fast(word, scale256):
    """Decode four OCP E4M3 bytes to two BF16 pairs.

    Bit-exact for all power-of-two scales written by `write_fp8_rows` because
    finite E4M3 values have <= 3 mantissa bits (FP32 bits[19:0] are all zero).
    """
    bits13 = ((word >> 1) & 0x3F803F80) | (word & _SIGN_HI16)
    bits02 = ((word << 7) & 0x3F803F80) | ((word << 8) & _SIGN_HI16)
    f0 = bits02.to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * scale256
    f1 = bits13.to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * scale256
    f2 = (bits02 >> 16).to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * scale256
    f3 = (bits13 >> 16).to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * scale256
    return (
        _perm(f1.bitcast(fx.Int32), f0.bitcast(fx.Int32), 0x07060302),
        _perm(f3.bitcast(fx.Int32), f2.bitcast(fx.Int32), 0x07060302),
    )


def _make_wmma_pair_gfx11(raw8, half):
    b0, b1 = [], []
    for t in range_constexpr(8):
        d = raw8[t]
        od = d.shuffle_xor(16, 32)
        b0.append((half == 0).select(d, od))
        b1.append((half == 0).select(od, d))
    return (
        fx.Vector.from_elements(b0, fx.Int32),
        fx.Vector.from_elements(b1, fx.Int32),
    )


def _pack_probs_fast(probs, sel_p):
    """Exact RNE FP32->BF16 + half-pair pack for non-negative finite probs in [0, 1]."""
    elems = []
    for j in range_constexpr(8):
        u = probs[j].bitcast(fx.Int32)
        rne = u + fx.Int32(0x7FFF) + ((u >> 16) & fx.Int32(1))
        rne_o = rne.shuffle_xor(16, 32)
        elems.append(_perm(rne_o, rne, sel_p))
    return fx.Vector.from_elements(elems, fx.Int32)


@functools.cache
def _build_wd2_bn32_1bar(HAS_COUNTS: bool = True):
    W_D = 2
    D_W = 128
    D_TILES = 8
    D_HALF = 64
    THREADS = 64

    DOT_STAGE_ELEMS = 2 * W_D * 8 * 32
    DOT_ELEMS = 2 * DOT_STAGE_ELEMS  # double-buffered
    V_WAVE_DW = 8 * 32  # 32-dim chunks
    V_TOTAL_DW = W_D * V_WAVE_DW

    @flyc.kernel
    def flydsl_sparse_mqa_wd2_bn32_kernel(
        q_t: fx.Tensor,
        kv_addr: fx.Int64,
        idx_t: fx.Tensor,
        cnt_t: fx.Tensor,
        out_t: fx.Tensor,
        max_t: fx.Tensor,
        lse_t: fx.Tensor,
        q_tok_stride: fx.Int32,
        q_head_stride: fx.Int32,
        kv_row_stride: fx.Int32,
        idx_tok_stride: fx.Int32,
        out_tok_stride: fx.Int32,
        out_head_stride: fx.Int32,
        num_tokens: fx.Int32,
        num_rows: fx.Int32,
        num_heads: fx.Int32,
        topk: fx.Int32,
        scale_log2: fx.Float32,
    ):
        qp, idxp, cntp, op, maxp, lsep = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (q_t, idx_t, cnt_t, out_t, max_t, lse_t)
        ]
        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_dot = (
            shared.allocate(fx.Array[fx.Float32, DOT_ELEMS, 16])
            .peek()
            .view(fx.make_layout((DOT_ELEMS,), (1,)))
        )
        smem_v = (
            shared.allocate(fx.Array[fx.Int32, V_TOTAL_DW, 16])
            .peek()
            .view(fx.make_layout((V_TOTAL_DW,), (1,)))
        )

        # Reverse token order: later tokens select more rows and start first.
        token = num_tokens - fx.Int32(1) - fx.block_idx.x
        h_grp = fx.block_idx.y
        tid = fx.thread_idx.x
        wk = tid // 32
        lane = tid % 32
        cc = lane % 16
        half = lane // 16

        d_wave = wk * D_W
        scale_grp = wk
        head = h_grp * 16 + cc
        head_valid = head < num_heads
        head_safe = head_valid.select(head, fx.Int32(0))

        is_odd_r = (cc & 1) != 0
        sel_v = is_odd_r.select(fx.Int32(0x03020706), fx.Int32(0x05040100))
        sel_p = (half == 0).select(fx.Int32(0x07060302), fx.Int32(0x03020706))

        # Q[16, 128] stays in registers.
        q_base_bytes = (token * q_tok_stride + head_safe * q_head_stride + d_wave) * 2
        q_reg = []
        for dt in range_constexpr(D_TILES):
            v0 = _raw_load_v4i32(qp, q_base_bytes, dt * 32, 0)
            v1 = _raw_load_v4i32(qp, q_base_bytes, dt * 32 + 16, 0)
            elems = [
                head_valid.select(e, fx.Int32(0))
                for e in (v0[0], v0[1], v0[2], v0[3], v1[0], v1[1], v1[2], v1[3])
            ]
            q_reg.append(fx.Vector.from_elements(elems, fx.Int32))

        neg_inf = fx.Int32(_NEG_INF_BITS).bitcast(fx.Float32)
        pos_inf = fx.Int32(_POS_INF_BITS).bitcast(fx.Float32)
        max_logit = fx.make_rmem_tensor(1, fx.Float32)
        max_logit[0] = neg_inf
        total = fx.make_rmem_tensor(1, fx.Float32)
        total[0] = fx.Float32(0.0)

        accs = [fx.make_rmem_tensor(8, fx.Float32) for _ in range(D_TILES)]
        for dt in range_constexpr(D_TILES):
            accs[dt].fill(0)

        hi = topk
        if const_expr(HAS_COUNTS):
            cnt = _raw_load_i32(cntp, token * 4, 0, 0)
            hi = (cnt < topk).select(cnt, topk)
            hi = (hi > fx.Int32(0)).select(hi, fx.Int32(0))

        idx_base_bytes = token * idx_tok_stride * 4
        v_wave_base = wk * V_WAVE_DW
        r_pair = cc >> 1
        swiz_mask = r_pair * 2
        k_off = d_wave + half * D_HALF
        v_off = HEAD_SIZE + d_wave + half * 16

        def issue_idx(step_i):
            offs = step_i * fx.Int32(32) + lane
            in_r = offs < hi
            raw = in_r.select(
                _raw_load_i32(idxp, idx_base_bytes + offs * 4, 0, 0), fx.Int32(-1)
            )
            val = in_r & (raw >= fx.Int32(0)) & (raw < num_rows)
            safe = val.select(raw, fx.Int32(0))
            vm32 = _ballot32(val)
            return val, vm32, safe

        def issue_scales(val32, rb32):
            sc_v4 = _kv_load(kv_addr, kv_row_stride, rb32, 2 * HEAD_SIZE)
            sk_my = val32.select(
                (scale_grp == 0).select(sc_v4[0], sc_v4[1]).bitcast(fx.Float32)
                * fx.Float32(256.0),
                fx.Float32(0.0),
            )
            sv_my = val32.select(
                (scale_grp == 0).select(sc_v4[2], sc_v4[3]).bitcast(fx.Float32)
                * fx.Float32(256.0),
                fx.Float32(0.0),
            )
            rb_o = rb32.shuffle_xor(16, 32)
            rb0 = (half == 0).select(rb32, rb_o)
            rb1 = (half == 0).select(rb_o, rb32)
            sk_o = sk_my.shuffle_xor(16, 32)
            sk0 = (half == 0).select(sk_my, sk_o)
            sk1 = (half == 0).select(sk_o, sk_my)
            sv_o = sv_my.shuffle_xor(16, 32)
            sv0 = (half == 0).select(sv_my, sv_o)
            sv1 = (half == 0).select(sv_o, sv_my)
            return rb0, rb1, sk0, sk1, sv0, sv1

        def compute_dot(rb, sk):
            dot = fx.Vector.from_elements([fx.Float32(0.0)] * 8, fx.Float32)
            k_a = _kv_load(kv_addr, kv_row_stride, rb, k_off)
            k_b = _kv_load(kv_addr, kv_row_stride, rb, k_off + 16)
            k_c = _kv_load(kv_addr, kv_row_stride, rb, k_off + 32)
            k_d = _kv_load(kv_addr, kv_row_stride, rb, k_off + 48)
            fx.rocdl.sched_barrier(0)
            for vi, kv4 in ((0, k_a), (1, k_b), (2, k_c), (3, k_d)):
                k_bf = []
                for wj in range_constexpr(4):
                    p0, p1 = _decode_4fp8_fast(kv4[wj], sk)
                    k_bf.append(p0)
                    k_bf.append(p1)
                ka0, ka1 = _make_wmma_pair_gfx11(k_bf, half)
                dot = _wmma_bf16_gfx11(ka0, q_reg[vi], dot)
                dot = _wmma_bf16_gfx11(ka1, q_reg[4 + vi], dot)
                fx.rocdl.sched_barrier(0)
            return dot

        def run_pv_chunk(ch, vv4, sv_row, p_b_vec, do_rescale, rescale_val):
            for wj in range_constexpr(4):
                p0, p1 = _decode_4fp8_fast(vv4[wj], sv_row)
                for sub, p in ((0, p0), (1, p1)):
                    ot = p.shuffle_xor(1, 32)
                    packed = _perm(ot, p, sel_v)
                    col_full = half * 16 + (wj * 2 + sub) * 2 + (cc & 1)
                    smem_v[v_wave_base + r_pair * 32 + (col_full ^ swiz_mask)] = packed
            fx.rocdl.sched_barrier(0)
            for ldt in range_constexpr(2):
                dt = ch * 2 + ldt
                cur_acc = accs[dt].load()
                if const_expr(do_rescale):
                    cur_acc = fx.Vector.from_elements(
                        [cur_acc[j] * rescale_val for j in range_constexpr(8)],
                        fx.Float32,
                    )
                d_col = ldt * 16 + cc
                v_a = fx.Vector.from_elements(
                    [
                        smem_v[v_wave_base + rp * 32 + (d_col ^ (rp * 2))]
                        for rp in range_constexpr(8)
                    ],
                    fx.Int32,
                )
                accs[dt].store(_wmma_bf16_gfx11(v_a, p_b_vec, cur_acc))
            fx.rocdl.sched_barrier(0)

        num_steps = (hi + fx.Int32(31)) // fx.Int32(32)
        if num_steps > fx.Int32(0):
            vm_b = fx.make_rmem_tensor(1, fx.Int32)
            rb0_b = fx.make_rmem_tensor(1, fx.Int32)
            rb1_b = fx.make_rmem_tensor(1, fx.Int32)
            sk0_b = fx.make_rmem_tensor(1, fx.Float32)
            sk1_b = fx.make_rmem_tensor(1, fx.Float32)
            sv0_b = fx.make_rmem_tensor(1, fx.Float32)
            sv1_b = fx.make_rmem_tensor(1, fx.Float32)

            v_i0, vm_i0, rb_i0 = issue_idx(fx.Int32(0))
            r0, r1, k0s, k1s, v0s, v1s = issue_scales(v_i0, rb_i0)
            vm_b[0] = vm_i0
            rb0_b[0] = r0
            rb1_b[0] = r1
            sk0_b[0] = k0s
            sk1_b[0] = k1s
            sv0_b[0] = v0s
            sv1_b[0] = v1s

            for step in range(num_steps):
                dot_stage_off = (step & fx.Int32(1)) * fx.Int32(DOT_STAGE_ELEMS)
                vm32 = vm_b[0]
                rb0 = rb0_b[0]
                rb1 = rb1_b[0]
                sk0 = sk0_b[0]
                sk1 = sk1_b[0]
                sv0 = sv0_b[0]
                sv1 = sv1_b[0]
                vmask0 = vm32 & fx.Int32(0xFFFF)
                vmask1 = (vm32 >> 16) & fx.Int32(0xFFFF)

                has_nxt = step + fx.Int32(1) < num_steps
                nxt_s = has_nxt.select(step + fx.Int32(1), fx.Int32(0))
                val_n, vm_n, rb32_n = issue_idx(nxt_s)

                dot0 = compute_dot(rb0, sk0)
                for j in range_constexpr(8):
                    smem_dot[dot_stage_off + (wk * 8 + j) * 32 + lane] = dot0[j]

                v0_c0 = _kv_load(kv_addr, kv_row_stride, rb0, v_off)
                v0_c1 = _kv_load(kv_addr, kv_row_stride, rb0, v_off + 32)

                dot1 = compute_dot(rb1, sk1)
                for j in range_constexpr(8):
                    smem_dot[dot_stage_off + ((W_D + wk) * 8 + j) * 32 + lane] = dot1[j]

                # One workgroup barrier per 32 KV rows.
                fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

                logits0, valids0 = [], []
                lmax = neg_inf
                for j in range_constexpr(8):
                    s0 = (
                        smem_dot[dot_stage_off + j * 32 + lane]
                        + smem_dot[dot_stage_off + (8 + j) * 32 + lane]
                    )
                    s1 = (
                        smem_dot[dot_stage_off + (16 + j) * 32 + lane]
                        + smem_dot[dot_stage_off + (24 + j) * 32 + lane]
                    )
                    iv0 = (((vmask0 >> (2 * j + half)) & 1) != 0) & head_valid
                    iv1 = (((vmask1 >> (2 * j + half)) & 1) != 0) & head_valid
                    lg0 = iv0.select(s0 * scale_log2, neg_inf)
                    lg1 = iv1.select(s1 * scale_log2, neg_inf)
                    valids0.append(iv0)
                    logits0.append(lg0)
                    lmax = _maxnum_f32(lmax, _maxnum_f32(lg0, lg1))

                tmax = _maxnum_f32(lmax, lmax.shuffle_xor(16, 32))
                cur_max = max_logit[0]
                next_max = _maxnum_f32(cur_max, tmax)
                safe_max = (next_max == neg_inf).select(fx.Float32(0.0), next_max)
                rescale = _exp2_hw(cur_max - safe_max)

                probs0 = [
                    valids0[j].select(_exp2_hw(logits0[j] - safe_max), fx.Float32(0.0))
                    for j in range_constexpr(8)
                ]
                lsum0 = ((probs0[0] + probs0[1]) + (probs0[2] + probs0[3])) + (
                    (probs0[4] + probs0[5]) + (probs0[6] + probs0[7])
                )
                tsum0 = lsum0 + lsum0.shuffle_xor(16, 32)
                p_b0 = _pack_probs_fast(probs0, sel_p)

                v0_c2 = _kv_load(kv_addr, kv_row_stride, rb0, v_off + 64)
                v0_c3 = _kv_load(kv_addr, kv_row_stride, rb0, v_off + 96)
                fx.rocdl.sched_barrier(0)
                run_pv_chunk(0, v0_c0, sv0, p_b0, True, rescale)
                run_pv_chunk(1, v0_c1, sv0, p_b0, True, rescale)

                v1_c0 = _kv_load(kv_addr, kv_row_stride, rb1, v_off)
                v1_c1 = _kv_load(kv_addr, kv_row_stride, rb1, v_off + 32)
                fx.rocdl.sched_barrier(0)
                run_pv_chunk(2, v0_c2, sv0, p_b0, True, rescale)
                run_pv_chunk(3, v0_c3, sv0, p_b0, True, rescale)

                sc_v4_n = _kv_load(kv_addr, kv_row_stride, rb32_n, 2 * HEAD_SIZE)

                if vmask1 != fx.Int32(0):
                    probs1 = []
                    for j in range_constexpr(8):
                        s1 = (
                            smem_dot[dot_stage_off + (16 + j) * 32 + lane]
                            + smem_dot[dot_stage_off + (24 + j) * 32 + lane]
                        )
                        iv1 = (((vmask1 >> (2 * j + half)) & 1) != 0) & head_valid
                        probs1.append(
                            iv1.select(
                                _exp2_hw(s1 * scale_log2 - safe_max), fx.Float32(0.0)
                            )
                        )
                    lsum1 = ((probs1[0] + probs1[1]) + (probs1[2] + probs1[3])) + (
                        (probs1[4] + probs1[5]) + (probs1[6] + probs1[7])
                    )
                    tsum1 = lsum1 + lsum1.shuffle_xor(16, 32)
                    total[0] = total[0] * rescale + (tsum0 + tsum1)
                    p_b1 = _pack_probs_fast(probs1, sel_p)
                    v1_c2 = _kv_load(kv_addr, kv_row_stride, rb1, v_off + 64)
                    v1_c3 = _kv_load(kv_addr, kv_row_stride, rb1, v_off + 96)
                    fx.rocdl.sched_barrier(0)
                    run_pv_chunk(0, v1_c0, sv1, p_b1, False, fx.Float32(1.0))
                    run_pv_chunk(1, v1_c1, sv1, p_b1, False, fx.Float32(1.0))
                    run_pv_chunk(2, v1_c2, sv1, p_b1, False, fx.Float32(1.0))
                    run_pv_chunk(3, v1_c3, sv1, p_b1, False, fx.Float32(1.0))
                else:
                    total[0] = total[0] * rescale + tsum0
                max_logit[0] = next_max

                sk_my_n = val_n.select(
                    (scale_grp == 0).select(sc_v4_n[0], sc_v4_n[1]).bitcast(fx.Float32)
                    * fx.Float32(256.0),
                    fx.Float32(0.0),
                )
                sv_my_n = val_n.select(
                    (scale_grp == 0).select(sc_v4_n[2], sc_v4_n[3]).bitcast(fx.Float32)
                    * fx.Float32(256.0),
                    fx.Float32(0.0),
                )
                rb_on = rb32_n.shuffle_xor(16, 32)
                sk_on = sk_my_n.shuffle_xor(16, 32)
                sv_on = sv_my_n.shuffle_xor(16, 32)
                vm_b[0] = vm_n
                rb0_b[0] = (half == 0).select(rb32_n, rb_on)
                rb1_b[0] = (half == 0).select(rb_on, rb32_n)
                sk0_b[0] = (half == 0).select(sk_my_n, sk_on)
                sk1_b[0] = (half == 0).select(sk_on, sk_my_n)
                sv0_b[0] = (half == 0).select(sv_my_n, sv_on)
                sv1_b[0] = (half == 0).select(sv_on, sv_my_n)

        if head_valid:
            tot = total[0]
            ml = max_logit[0]
            nonempty = tot > fx.Float32(0.0)
            denom = nonempty.select(tot, fx.Float32(1.0))
            inv_denom = fx.Float32(1.0) / denom
            out_row_base = token * out_tok_stride + head * out_head_stride + d_wave
            for dt in range_constexpr(D_TILES):
                av = accs[dt].load()
                for j in range_constexpr(8):
                    _store_raw_bf16(
                        op,
                        out_row_base + dt * 16 + 2 * j + half,
                        (av[j] * inv_denom).to(fx.BFloat16),
                    )
            if (wk == fx.Int32(0)) & (half == fx.Int32(0)):
                scalar_idx = token * num_heads + head
                _store_raw_f32(
                    lsep,
                    scalar_idx,
                    nonempty.select(
                        (ml + _log2_f32(denom)) * fx.Float32(_LOGE2), pos_inf
                    ),
                )
                _store_raw_f32(maxp, scalar_idx, ml * fx.Float32(_LOGE2))

    @flyc.jit
    def go(
        q_t: fx.Tensor,
        kv_addr: fx.Int64,
        idx_t: fx.Tensor,
        cnt_t: fx.Tensor,
        out_t: fx.Tensor,
        max_t: fx.Tensor,
        lse_t: fx.Tensor,
        q_tok_stride: fx.Int32,
        q_head_stride: fx.Int32,
        kv_row_stride: fx.Int32,
        idx_tok_stride: fx.Int32,
        out_tok_stride: fx.Int32,
        out_head_stride: fx.Int32,
        num_tokens: fx.Int32,
        num_rows: fx.Int32,
        num_heads: fx.Int32,
        topk: fx.Int32,
        scale_log2: fx.Float32,
        grid_x: fx.Int32,
        grid_y: fx.Int32,
        stream: fx.Stream,
    ):
        flydsl_sparse_mqa_wd2_bn32_kernel(
            q_t,
            kv_addr,
            idx_t,
            cnt_t,
            out_t,
            max_t,
            lse_t,
            q_tok_stride,
            q_head_stride,
            kv_row_stride,
            idx_tok_stride,
            out_tok_stride,
            out_head_stride,
            num_tokens,
            num_rows,
            num_heads,
            topk,
            scale_log2,
        ).launch(grid=[grid_x, grid_y, 1], block=[THREADS, 1, 1], stream=stream)

    return go


def can_use_gfx1151_fp8_prefill(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor | None,
    out: torch.Tensor | None,
    num_splits: int | None,
) -> bool:
    """Whether this call has the shapes and layouts the kernel handles."""
    if num_splits not in (None, 1):
        return False
    if (
        q.ndim != 3
        or q.dtype != torch.bfloat16
        or q.shape[-1] != HEAD_SIZE
        or q.stride(-1) != 1
    ):
        return False
    if (
        kv.device != q.device
        or kv.dtype != torch.uint8
        or kv.shape[1:] != (1, FP8_ROW_BYTES)
        or kv.stride(-1) != 1
    ):
        return False
    tokens, heads, _ = q.shape
    if tokens < _MIN_PREFILL_TOKENS or heads <= 0 or not kv.shape[0]:
        return False
    if out is not None and (
        out.shape != q.shape or out.dtype != q.dtype or out.stride(-1) != 1
    ):
        return False
    if (
        indices.ndim != 3
        or not indices.shape[-1]
        or indices.shape[:2] != (tokens, 1)
        or indices.stride(-1) != 1
        or indices.dtype != torch.int32
    ):
        return False
    if topk_length is not None and (
        topk_length.shape != (tokens,)
        or not topk_length.is_contiguous()
        or topk_length.dtype != torch.int32
    ):
        return False
    # The KV cache uses global loads. Other tensors use 32-bit raw buffers.
    if max(kv.shape[0], kv.stride(0)) >= (1 << 31):
        return False
    out_strides = q.stride() if out is None else out.stride()
    spans = (
        ((tokens - 1) * q.stride(0) + (heads - 1) * q.stride(1) + HEAD_SIZE) * 2,
        ((tokens - 1) * out_strides[0] + (heads - 1) * out_strides[1] + HEAD_SIZE) * 2,
        ((tokens - 1) * indices.stride(0) + indices.shape[-1]) * 4,
    )
    return max(spans) <= _MAX_BUF_BYTES


def _flat_span_view(t: torch.Tensor, span_elems: int) -> torch.Tensor:
    """1D view over the whole strided span, so the raw buffer descriptor covers
    every element of a non-contiguous slice."""
    return t.as_strided((span_elems,), (1,))


def flydsl_sparse_mqa_fp8_prefill_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-split prefill; see `can_use_gfx1151_fp8_prefill`."""
    tokens, heads, _ = q.shape
    if out is None:
        out = torch.empty_like(q)
    max_logits = torch.empty((tokens, heads), dtype=torch.float32, device=q.device)
    lse = torch.empty_like(max_logits)
    q_span = (tokens - 1) * q.stride(0) + (heads - 1) * q.stride(1) + HEAD_SIZE
    out_span = (tokens - 1) * out.stride(0) + (heads - 1) * out.stride(1) + HEAD_SIZE
    idx_span = (tokens - 1) * indices.stride(0) + indices.shape[-1]
    idx_arg = _flat_span_view(indices, idx_span)
    _run_compiled(
        _build_wd2_bn32_1bar(topk_length is not None),
        _flat_span_view(q, q_span),
        kv.data_ptr(),
        idx_arg,
        idx_arg if topk_length is None else topk_length,
        _flat_span_view(out, out_span),
        max_logits,
        lse,
        int(q.stride(0)),
        int(q.stride(1)),
        int(kv.stride(0)),
        int(indices.stride(0)),
        int(out.stride(0)),
        int(out.stride(1)),
        int(tokens),
        int(kv.shape[0]),
        int(heads),
        int(indices.shape[-1]),
        float(sm_scale * _LOG2E),
        int(tokens),
        int((heads + 15) // 16),
        torch.cuda.current_stream(q.device),
    )
    return out, max_logits, lse


def sparse_mqa_fp8_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Use the FlyDSL kernel where it applies, else the Triton kernel."""
    if attn_sink is None and can_use_gfx1151_fp8_prefill(
        q, kv, indices, topk_length, out, num_splits
    ):
        return flydsl_sparse_mqa_fp8_prefill_fwd(
            q, kv, indices, sm_scale, topk_length, out
        )
    return triton_sparse_mqa_fp8_fwd(
        q, kv, indices, sm_scale, attn_sink, topk_length, out, num_splits
    )
