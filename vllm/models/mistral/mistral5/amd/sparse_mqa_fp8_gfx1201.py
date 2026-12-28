# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse MQA over the FP8 [K | V] cache on gfx1201 with eight local heads.

Each workgroup attends two tokens: their eight heads form the 16 columns of
one BF16 WMMA tile, and two waves split the head dimension. KV rows
are gathered with 64-bit global loads and decoded with the hardware E4M3
conversion, exact for the power-of-two row scales of `write_fp8_rows`. The
same kernel runs every batch size, so a token's output does not depend on the
other tokens of the batch.
"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl.expr import range_constexpr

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
_MAX_BUF_BYTES = (1 << 31) - 1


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


def _wmma_bf16(a, b, c):
    """gfx12 16x16x16 BF16 WMMA with eight BF16 per lane in `a` and `b`."""
    ty = ir.VectorType.get([8], ir.IntegerType.get_signless(16))
    out = ir.VectorType.get([8], fx.Float32.ir_type)
    left = llvm.bitcast(ty, a.ir_value())
    right = llvm.bitcast(ty, b.ir_value())
    return fx.Vector(
        fx.rocdl.wmma_f32_16x16x16_bf16_(out, left, right, c.ir_value()),
        shape=8,
        dtype=fx.Float32,
    )


def _zext_i64(x):
    """Unsigned zero-extend Int32 -> Int64."""
    i64 = ir.IntegerType.get_signless(64)
    return fx.Int64(llvm.zext(i64, fx.Int32(x).ir_value()))


def _global_load_v4i32(base_i64, off_i64, imm_bytes: int = 0):
    """64-bit global_load_b128 for arbitrary >4 GiB / interleaved KV caches."""
    i32 = ir.IntegerType.get_signless(32)
    v4i32 = ir.VectorType.get([4], i32)
    addr = fx.Int64(base_i64) + fx.Int64(off_i64) + fx.Int64(imm_bytes)
    ptr_ty = ir.Type.parse("!llvm.ptr<1>")
    p = llvm.inttoptr(ptr_ty, addr.ir_value())
    res = llvm.load(v4i32, p, alignment=16)
    return fx.Vector(res, shape=4, dtype=fx.Int32)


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


def _store_raw_v4i32(ptr, voff_bytes, vec4, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v4i32",
        [
            vec4.ir_value(),
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(0).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )


def _store_raw_f32(ptr, off_elems, val_f32, aux=0):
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


def _pack_f32_pair_rtne(x0, x1):
    u0 = fx.Float32(x0).bitcast(fx.Int32)
    r0 = u0 + fx.Int32(0x7FFF) + ((u0 >> 16) & fx.Int32(1))
    u1 = fx.Float32(x1).bitcast(fx.Int32)
    r1 = u1 + fx.Int32(0x7FFF) + ((u1 >> 16) & fx.Int32(1))
    return _perm(r1, r0, 0x07060302)


def _decode_4fp8(word, scale_arg):
    """Four OCP E4M3 bytes times `scale_arg` as two BF16x2 words, keeping the
    high half of each FP32 product (exact for power-of-two scales)."""
    f32 = fx.Float32.ir_type
    w_ir = fx.Int32(word).ir_value()
    f0 = (
        fx.Float32(
            llvm.call_intrinsic(
                f32,
                "llvm.amdgcn.cvt.f32.fp8",
                [w_ir, fx.Int32(0).ir_value()],
                [],
                [],
            )
        )
        * scale_arg
    )
    f1 = (
        fx.Float32(
            llvm.call_intrinsic(
                f32,
                "llvm.amdgcn.cvt.f32.fp8",
                [w_ir, fx.Int32(1).ir_value()],
                [],
                [],
            )
        )
        * scale_arg
    )
    f2 = (
        fx.Float32(
            llvm.call_intrinsic(
                f32,
                "llvm.amdgcn.cvt.f32.fp8",
                [w_ir, fx.Int32(2).ir_value()],
                [],
                [],
            )
        )
        * scale_arg
    )
    f32_3 = (
        fx.Float32(
            llvm.call_intrinsic(
                f32,
                "llvm.amdgcn.cvt.f32.fp8",
                [w_ir, fx.Int32(3).ir_value()],
                [],
                [],
            )
        )
        * scale_arg
    )
    return (
        _perm(f1.bitcast(fx.Int32), f0.bitcast(fx.Int32), 0x07060302),
        _perm(f32_3.bitcast(fx.Int32), f2.bitcast(fx.Int32), 0x07060302),
    )


def _pack_probs(probs):
    """Round FP32 probabilities to BF16 (RNE) in the WMMA B layout: values 0..7
    of lane (half, cc) are rows k = half * 8 + 0..7 of head cc."""
    return fx.Vector.from_elements(
        [
            _pack_f32_pair_rtne(probs[2 * i], probs[2 * i + 1])
            for i in range_constexpr(4)
        ],
        fx.Int32,
    )


def _smem_v_addr(v_wave_base, rp, col):
    """Bank-conflict-free V tile address for wave stores and split reads."""
    return (
        v_wave_base
        + rp * fx.Int32(32)
        + (rp >> 2) * fx.Int32(16)
        + (col ^ (rp * fx.Int32(2)))
    )


@functools.cache
def _build_paired():
    """Two waves split the head dimension; each workgroup attends two tokens,
    whose eight heads fill the 16 columns of one WMMA tile."""
    W_D = 2
    D_W = HEAD_SIZE // W_D
    D_TILES = D_W // 16
    D_CHUNKS = D_W // 32
    THREADS = W_D * 32
    # gfx12 TH_STORE_NT.
    STORE_AUX = 1

    DOT_STAGE_ELEMS = W_D * 8 * 32
    DOT_ELEMS = 2 * DOT_STAGE_ELEMS
    V_WAVE_DW = 272
    V_TOTAL_DW = W_D * V_WAVE_DW

    @flyc.kernel
    def sparse_mqa_fp8_paired_gfx1201(
        q_t: fx.Tensor,
        kv_base: fx.Int64,
        idx_t: fx.Tensor,
        cnt_t: fx.Tensor,
        out_t: fx.Tensor,
        max_t: fx.Tensor,
        lse_t: fx.Tensor,
        q_tok_stride: fx.Int32,
        q_head_stride: fx.Int32,
        kv_row_stride: fx.Int64,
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
        smem_v = (
            shared.allocate(fx.Array[fx.Int32, V_TOTAL_DW, 16])
            .peek()
            .view(fx.make_layout((V_TOTAL_DW,), (1,)))
        )
        smem_dot = (
            shared.allocate(fx.Array[fx.Float32, DOT_ELEMS, 16])
            .peek()
            .view(fx.make_layout((DOT_ELEMS,), (1,)))
        )

        pair_idx = (
            (num_tokens + fx.Int32(1)) // fx.Int32(2) - fx.Int32(1) - fx.block_idx.x
        )
        t0 = pair_idx * fx.Int32(2)
        t1 = t0 + fx.Int32(1)
        has_t1 = t1 < num_tokens
        t1_safe = has_t1.select(t1, t0)

        tid = fx.thread_idx.x
        wk = tid // 32
        lane = tid % 32
        cc = lane % 16
        half = lane // 16

        d_wave = wk * fx.Int32(D_W)
        is_t1_col = cc >= fx.Int32(8)
        my_tok = is_t1_col.select(t1_safe, t0)
        my_head = cc & fx.Int32(7)
        col_valid = (my_head < num_heads) & ((~is_t1_col) | has_t1)
        head_safe = col_valid.select(my_head, fx.Int32(0))

        is_odd_r = (cc & 1) != 0
        sel_v = is_odd_r.select(fx.Int32(0x03020706), fx.Int32(0x05040100))

        q_base_bytes = (
            my_tok * q_tok_stride + head_safe * q_head_stride + d_wave
        ) * fx.Int32(2)
        q_frags = []
        for g in range_constexpr(D_CHUNKS):
            q_off = g * 64 + half * fx.Int32(32)
            v0 = _raw_load_v4i32(qp, q_base_bytes + q_off, 0, 0)
            v1 = _raw_load_v4i32(qp, q_base_bytes + q_off, 16, 0)
            q_frags.append(
                fx.Vector.from_elements(
                    [col_valid.select(v0[i], fx.Int32(0)) for i in range_constexpr(4)],
                    fx.Int32,
                )
            )
            q_frags.append(
                fx.Vector.from_elements(
                    [col_valid.select(v1[i], fx.Int32(0)) for i in range_constexpr(4)],
                    fx.Int32,
                )
            )
        neg_inf = fx.Int32(_NEG_INF_BITS).bitcast(fx.Float32)
        pos_inf = fx.Int32(_POS_INF_BITS).bitcast(fx.Float32)
        max_logit = fx.make_rmem_tensor(1, fx.Float32)
        max_logit[0] = neg_inf
        total = fx.make_rmem_tensor(1, fx.Float32)
        total[0] = fx.Float32(0.0)

        accs = [fx.make_rmem_tensor(8, fx.Float32) for _ in range(D_TILES)]
        for dt in range_constexpr(D_TILES):
            accs[dt].fill(0)

        hi0 = topk
        hi1 = has_t1.select(topk, fx.Int32(0))
        c0 = _raw_load_i32(cntp, t0 * 4, 0, 0)
        hi0 = (c0 < topk).select(c0, topk)
        hi0 = (hi0 > fx.Int32(0)).select(hi0, fx.Int32(0))
        c1 = has_t1.select(_raw_load_i32(cntp, t1_safe * 4, 0, 0), fx.Int32(0))
        hi1 = (c1 < topk).select(c1, topk)
        hi1 = (hi1 > fx.Int32(0)).select(hi1, fx.Int32(0))
        hi_max = (hi0 > hi1).select(hi0, hi1)

        idx0_bytes = t0 * idx_tok_stride * fx.Int32(4)
        idx1_bytes = t1_safe * idx_tok_stride * fx.Int32(4)
        v_wave_base = wk * fx.Int32(V_WAVE_DW)
        r_pair = cc >> 1
        k_off64 = _zext_i64(d_wave + half * fx.Int32(16))
        v_off64 = _zext_i64(fx.Int32(HEAD_SIZE) + d_wave + half * fx.Int32(16))

        def run_pv_chunk_bq2(ch, vv4, sv_row, p_b_vec, rescale_val):
            for wj in range_constexpr(4):
                p0, p1 = _decode_4fp8(vv4[wj], sv_row)
                for sub, p in ((0, p0), (1, p1)):
                    ot = p.shuffle_xor(1, 32)
                    packed = _perm(ot, p, sel_v)
                    col_full = (
                        half * fx.Int32(16) + fx.Int32((wj * 2 + sub) * 2) + (cc & 1)
                    )
                    smem_v[_smem_v_addr(v_wave_base, r_pair, col_full)] = packed
            fx.rocdl.sched_barrier(0)
            for ldt in range_constexpr(2):
                dt = ch * 2 + ldt
                ca = accs[dt].load()
                sa = fx.Vector.from_elements(
                    [ca[j] * rescale_val for j in range_constexpr(8)], fx.Float32
                )
                d_col = fx.Int32(ldt * 16) + cc
                rp_base = half * fx.Int32(4)
                va = fx.Vector.from_elements(
                    [
                        smem_v[_smem_v_addr(v_wave_base, rp_base + fx.Int32(i), d_col)]
                        for i in range_constexpr(4)
                    ],
                    fx.Int32,
                )
                accs[dt].store(_wmma_bf16(va, p_b_vec, sa))
            fx.rocdl.sched_barrier(0)

        def process_tile16(row_safe, row_valid, vmask_col, col_active, stage_bit):
            rb = _zext_i64(row_safe) * kv_row_stride
            sc_v4 = _global_load_v4i32(kv_base, rb, 2 * HEAD_SIZE)
            sk_a = row_valid.select(
                (wk == 0).select(sc_v4[0], sc_v4[1]).bitcast(fx.Float32),
                fx.Float32(0.0),
            )
            sv_a = row_valid.select(
                (wk == 0).select(sc_v4[2], sc_v4[3]).bitcast(fx.Float32),
                fx.Float32(0.0),
            )

            dot_t = fx.Vector.from_elements([fx.Float32(0.0)] * 8, fx.Float32)
            v_c0 = _global_load_v4i32(kv_base, rb + v_off64, 0)
            v_c1 = _global_load_v4i32(kv_base, rb + v_off64, 32)
            k_a = _global_load_v4i32(kv_base, rb + k_off64, 0)
            k_b = _global_load_v4i32(kv_base, rb + k_off64, 32)
            k_c = _global_load_v4i32(kv_base, rb + k_off64, 64)
            k_d = _global_load_v4i32(kv_base, rb + k_off64, 96)
            fx.rocdl.sched_barrier(0)
            for g, kv4 in ((0, k_a), (1, k_b), (2, k_c), (3, k_d)):
                p0, p1 = _decode_4fp8(kv4[0], sk_a)
                p2, p3 = _decode_4fp8(kv4[1], sk_a)
                p4, p5 = _decode_4fp8(kv4[2], sk_a)
                p6, p7 = _decode_4fp8(kv4[3], sk_a)
                dot_t = _wmma_bf16(
                    fx.Vector.from_elements([p0, p1, p2, p3], fx.Int32),
                    q_frags[2 * g],
                    dot_t,
                    True,
                )
                dot_t = _wmma_bf16(
                    fx.Vector.from_elements([p4, p5, p6, p7], fx.Int32),
                    q_frags[2 * g + 1],
                    dot_t,
                    True,
                )
                fx.rocdl.sched_barrier(0)
            dot_stage_off = stage_bit * fx.Int32(DOT_STAGE_ELEMS)
            for j in range_constexpr(8):
                smem_dot[dot_stage_off + (wk * 8 + j) * 32 + lane] = dot_t[j]
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

            logits, valids = [], []
            for j in range_constexpr(8):
                s_val = (
                    smem_dot[dot_stage_off + j * 32 + lane]
                    + smem_dot[dot_stage_off + (8 + j) * 32 + lane]
                )
                bit_idx = half * fx.Int32(8) + fx.Int32(j)
                iv = (((vmask_col >> bit_idx) & 1) != 0) & col_active
                valids.append(iv)
                logits.append(iv.select(s_val * scale_log2, neg_inf))

            m01 = _maxnum_f32(logits[0], logits[1])
            m23 = _maxnum_f32(logits[2], logits[3])
            m45 = _maxnum_f32(logits[4], logits[5])
            m67 = _maxnum_f32(logits[6], logits[7])
            lmax = _maxnum_f32(_maxnum_f32(m01, m23), _maxnum_f32(m45, m67))
            tmax = _maxnum_f32(lmax, lmax.shuffle_xor(16, 32))
            cur_max = max_logit[0]
            next_max = _maxnum_f32(cur_max, tmax)
            safe_max = (next_max == neg_inf).select(fx.Float32(0.0), next_max)
            rescale = col_active.select(_exp2_hw(cur_max - safe_max), fx.Float32(1.0))

            probs = [
                valids[j].select(_exp2_hw(logits[j] - safe_max), fx.Float32(0.0))
                for j in range_constexpr(8)
            ]
            lsum = ((probs[0] + probs[1]) + (probs[2] + probs[3])) + (
                (probs[4] + probs[5]) + (probs[6] + probs[7])
            )
            total[0] = col_active.select(
                total[0] * rescale + (lsum + lsum.shuffle_xor(16, 32)), total[0]
            )
            max_logit[0] = col_active.select(next_max, cur_max)
            p_b = _pack_probs(probs)

            v_c2 = _global_load_v4i32(kv_base, rb + v_off64, 64)
            v_c3 = _global_load_v4i32(kv_base, rb + v_off64, 96)
            fx.rocdl.sched_barrier(0)
            run_pv_chunk_bq2(0, v_c0, sv_a, p_b, rescale)
            run_pv_chunk_bq2(1, v_c1, sv_a, p_b, rescale)
            run_pv_chunk_bq2(2, v_c2, sv_a, p_b, rescale)
            run_pv_chunk_bq2(3, v_c3, sv_a, p_b, rescale)

        stage_ctr = fx.make_rmem_tensor(1, fx.Int32)
        stage_ctr[0] = fx.Int32(0)
        num_steps = (hi_max + fx.Int32(15)) // fx.Int32(16)
        for step in range(num_steps):
            pos = step * fx.Int32(16)
            offs = pos + cc
            in_r0 = offs < hi0
            in_r1 = offs < hi1
            raw0 = in_r0.select(
                _raw_load_i32(idxp, idx0_bytes + offs * 4, 0, 0), fx.Int32(-1)
            )
            raw1 = in_r1.select(
                _raw_load_i32(idxp, idx1_bytes + offs * 4, 0, 0), fx.Int32(-1)
            )
            val0 = in_r0 & (raw0 >= fx.Int32(0)) & (raw0 < num_rows)
            val1 = in_r1 & (raw1 >= fx.Int32(0)) & (raw1 < num_rows)
            safe0 = val0.select(raw0, fx.Int32(0))
            safe1 = val1.select(raw1, fx.Int32(0))
            vm0 = _ballot32(val0)
            vm1 = _ballot32(val1)
            mismatch = val0 & val1 & (safe0 != safe1)
            if (_ballot32(mismatch) & fx.Int32(0xFFFF)) == fx.Int32(0):
                st = stage_ctr[0]
                process_tile16(
                    val0.select(safe0, safe1),
                    val0 | val1,
                    is_t1_col.select(vm1, vm0),
                    col_valid,
                    st & fx.Int32(1),
                )
                stage_ctr[0] = st + fx.Int32(1)
            else:
                st = stage_ctr[0]
                if (vm0 & fx.Int32(0xFFFF)) != fx.Int32(0):
                    process_tile16(
                        safe0, val0, vm0, col_valid & (~is_t1_col), st & fx.Int32(1)
                    )
                    st = st + fx.Int32(1)
                if (vm1 & fx.Int32(0xFFFF)) != fx.Int32(0):
                    process_tile16(
                        safe1, val1, vm1, col_valid & is_t1_col, st & fx.Int32(1)
                    )
                    st = st + fx.Int32(1)
                stage_ctr[0] = st

        if col_valid:
            tot = total[0]
            ml = max_logit[0]
            nonempty = tot > fx.Float32(0.0)
            denom = nonempty.select(tot, fx.Float32(1.0))
            inv_denom = fx.Float32(1.0) / denom
            ob = my_tok * out_tok_stride + my_head * out_head_stride + d_wave
            for dt in range_constexpr(D_TILES):
                av = accs[dt].load()
                pk4 = fx.Vector.from_elements(
                    [
                        _pack_f32_pair_rtne(
                            av[2 * i] * inv_denom, av[2 * i + 1] * inv_denom
                        )
                        for i in range_constexpr(4)
                    ],
                    fx.Int32,
                )
                _store_raw_v4i32(
                    op,
                    (ob + fx.Int32(dt * 16) + half * fx.Int32(8)) * fx.Int32(2),
                    pk4,
                    STORE_AUX,
                )
            if (wk == fx.Int32(0)) & (half == fx.Int32(0)):
                sidx = my_tok * num_heads + my_head
                _store_raw_f32(
                    lsep,
                    sidx,
                    nonempty.select(
                        (ml + _log2_f32(denom)) * fx.Float32(_LOGE2), pos_inf
                    ),
                    STORE_AUX,
                )
                _store_raw_f32(maxp, sidx, ml * fx.Float32(_LOGE2), STORE_AUX)

    @flyc.jit
    def go(
        q_t: fx.Tensor,
        kv_base: fx.Int64,
        idx_t: fx.Tensor,
        cnt_t: fx.Tensor,
        out_t: fx.Tensor,
        max_t: fx.Tensor,
        lse_t: fx.Tensor,
        q_tok_stride: fx.Int32,
        q_head_stride: fx.Int32,
        kv_row_stride: fx.Int64,
        idx_tok_stride: fx.Int32,
        out_tok_stride: fx.Int32,
        out_head_stride: fx.Int32,
        num_tokens: fx.Int32,
        num_rows: fx.Int32,
        num_heads: fx.Int32,
        topk: fx.Int32,
        scale_log2: fx.Float32,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        sparse_mqa_fp8_paired_gfx1201(
            q_t,
            kv_base,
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
        ).launch(grid=[grid_x, 1, 1], block=[THREADS, 1, 1], stream=stream)

    return go


def _can_use(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    attn_sink: torch.Tensor | None,
    topk_length: torch.Tensor | None,
    out: torch.Tensor,
    num_splits: int | None,
) -> bool:
    if num_splits not in (None, 1) or attn_sink is not None or topk_length is None:
        return False
    if (
        q.ndim != 3
        or q.dtype != torch.bfloat16
        or q.shape[-1] != HEAD_SIZE
        or q.stride(-1) != 1
        or out.shape != q.shape
        or out.dtype != q.dtype
        or out.stride(-1) != 1
    ):
        return False
    if (
        kv.device != q.device
        or kv.dtype != torch.uint8
        or kv.shape[1:] != (1, FP8_ROW_BYTES)
        or kv.stride(-1) != 1
        or not kv.shape[0]
    ):
        return False
    tokens, heads, _ = q.shape
    if not tokens or heads != 8:
        return False
    if (
        indices.ndim != 3
        or not indices.shape[-1]
        or indices.shape[:2] != (tokens, 1)
        or indices.stride(-1) != 1
        or indices.dtype != torch.int32
    ):
        return False
    if (
        topk_length.shape != (tokens,)
        or not topk_length.is_contiguous()
        or topk_length.dtype != torch.int32
    ):
        return False
    # The KV cache uses 64-bit global loads. Other tensors use 32-bit buffers.
    if kv.shape[0] >= (1 << 31) or kv.data_ptr() % 16 or kv.stride(0) % 16:
        return False
    q_span = (tokens - 1) * q.stride(0) + (heads - 1) * q.stride(1) + HEAD_SIZE
    out_span = (tokens - 1) * out.stride(0) + (heads - 1) * out.stride(1) + HEAD_SIZE
    idx_span = (tokens - 1) * indices.stride(0) + indices.shape[-1]
    return max(2 * q_span, 2 * out_span, 4 * idx_span) <= _MAX_BUF_BYTES


def _flat_span_view(t: torch.Tensor, span_elems: int) -> torch.Tensor:
    """1D view over the strided span of `t`, so the buffer covers every element."""
    return t.as_strided((span_elems,), (1,))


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
    """Same contract as triton_sparse_mqa_fp8_fwd, which runs the calls this
    kernel does not handle (sinks, decode splits, missing per-token counts)."""
    if out is None:
        out = q.new_empty(q.shape)
    if not _can_use(q, kv, indices, attn_sink, topk_length, out, num_splits):
        return triton_sparse_mqa_fp8_fwd(
            q, kv, indices, sm_scale, attn_sink, topk_length, out, num_splits
        )
    assert topk_length is not None
    tokens, heads, _ = q.shape
    max_logits = torch.empty((tokens, heads), dtype=torch.float32, device=q.device)
    lse = torch.empty_like(max_logits)
    q_span = (tokens - 1) * q.stride(0) + (heads - 1) * q.stride(1) + HEAD_SIZE
    out_span = (tokens - 1) * out.stride(0) + (heads - 1) * out.stride(1) + HEAD_SIZE
    idx_span = (tokens - 1) * indices.stride(0) + indices.shape[-1]
    _run_compiled(
        _build_paired(),
        _flat_span_view(q, q_span),
        kv.data_ptr(),
        _flat_span_view(indices, idx_span),
        topk_length,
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
        (tokens + 1) // 2,
        torch.cuda.current_stream(q.device),
    )
    return out, max_logits, lse
