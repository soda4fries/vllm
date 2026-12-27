# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx950 packed MXFP8 W8A16 GDP-input and FP32 target-head kernels in FlyDSL.

Built directly from the released ``flydsl_exact_bf16`` kernel structures:
  - ``compile_mx8_wvsplitk_gemm``: DOT2 + 6-step DPP exact mirror of
    ``compile_exact_wvsplitk_gemm`` (and ``ops.wvSplitK``) for M=1..4.
    Weights are packed OCP E4M3FN ``[N, K]`` uint8 + E8M0 scales ``[N, K/32]``
    uint8; optional fused BF16 decay/beta rows ``[N2, K]`` stay BF16.
  - ``compile_mx8_coop_wide_gemm``: multi-wave cooperative MFMA ``16x16x32``
    exact mirror of ``compile_coop_wide_gemm`` (supporting ``seq`` and
    ``staggeru`` modes, fused BF16 decay/beta ``wvSplitKrc`` 6x512, and
    FP32 output for the target head).
  - ``compile_mx8_sk_lsu4_wide_gemm``: Stream-K + LSU=4 MFMA exact mirror of
    ``compile_sk_lsu4_wide_gemm`` (exact hipBLASLt 18675 at M=16 and 18689
    at M=48 for TP1 GDP, plus fused BF16 decay/beta 6x512).

For E8M0 scales in the exact BF16 range (10..245, plus zero blocks with s=0,
q=0), ``v_cvt_scalef32_pk_bf16_fp8`` decodes each E4M3FN byte * 2^(s-127)
to the exact BF16 value. Keeping the released K order, shards, Stream-K cuts,
StaggerU rotation and reductions makes the MXFP8 outputs bit-identical to
``flydsl_exact_bf16.try_gdp`` (and ``ops.wvSplitK``) run on the dequantized
BF16 weight wherever the released kernel covers that M.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.kernels_common import create_llvm_ptr
from aiter.ops.flydsl.kernels.tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    _run_compiled,
    ptr_arg,
)
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm, vector
from flydsl._mlir.dialects import rocdl as mlir_rocdl
from flydsl.expr import const_expr, gpu, ptrtoint, range_constexpr, rocdl
from flydsl.expr.typing import T

WAVE_SIZE = 64
DMA_VEC_A = 8  # 8 BF16 = 16 bytes per buffer_load_dwordx4
DMA_VEC_B = 16  # 16 FP8 uint8 = 16 bytes per buffer_load_dwordx4
MFMA_K = 32
MX_BLOCK = 32
GFX950_NUM_XCDS = 8
A_CHUNK = 8
K_STEP = WAVE_SIZE * A_CHUNK  # 512 elements per wvSplitK step
LDS_LIMIT_BYTES = 163840  # 160 KiB per CU on gfx950

GDP_SHAPES = {(18432, 96, 3072), (9216, 48, 3072)}
HEAD_SHAPES = {(262144, 3072), (131072, 3072)}


# ---------------------------------------------------------------------------
# Shared gfx950 ISA helpers
# ---------------------------------------------------------------------------


def _e8m0_from_packed_i32(s_dw_i32, bit_offset_i32):
    """Extract 1 E8M0 byte at ``bit_offset_i32`` from ``s_dw_i32`` -> FP32 scale bits.

    E8M0 decoding:
      s == 0       -> 0x00400000 (FP32 subnormal 2^-127)
      1 <= s <=254 -> s << 23    (FP32 normal 2^(s-127))
    Since (1 << 23) = 0x00800000 > 0x00400000 > (0 << 23) = 0,
    ``max_u32(ubfe(s_dw, off, 8) << 23, 0x00400000)`` is exact for all 0..254.
    """
    sc_u8 = llvm.call_intrinsic(
        T.i32,
        "llvm.amdgcn.ubfe.i32",
        [fx.as_ir_value(s_dw_i32), fx.as_ir_value(bit_offset_i32), fx.Int32(8).ir_value()],
        [],
        [],
    )
    sc_shifted = (fx.Int32(sc_u8) << fx.Int32(23)).ir_value()
    return std_arith.MaxUIOp(sc_shifted, fx.Int32(0x00400000).ir_value()).result


def _cvt_fp8x4_to_bf16x2x2(q4_i32, sc_f32_i32):
    """Convert 4 packed OCP E4M3FN bytes * FP32 scale -> two packed BF16x2 dwords.

    Uses the native ROCDL ``cvt_scalef32_pk_bf16_fp8`` intrinsic so LLVM's
    AMDGPU hazard recognizer tracks MFMA<->VALU register hazards and inserts
    required ``s_nop`` delays automatically.
    """
    sc_f32 = std_arith.BitcastOp(T.f32, sc_f32_i32).result
    v2bf16_ty = ir.VectorType.get([2], T.bf16)
    lo_v = mlir_rocdl.cvt_scalef32_pk_bf16_fp8(v2bf16_ty, q4_i32, sc_f32, False)
    hi_v = mlir_rocdl.cvt_scalef32_pk_bf16_fp8(v2bf16_ty, q4_i32, sc_f32, True)
    lo = llvm.BitcastOp(T.i32, lo_v).result
    hi = llvm.BitcastOp(T.i32, hi_v).result
    return lo, hi


def _cvt_fp8x8_to_bf16x8(q_v2i32, sc_f32_i32):
    """Convert vector<2xi32> (8 E4M3FN bytes) * FP32 scale -> vector<8xbf16>."""
    qv = fx.Vector(q_v2i32)
    q0 = fx.as_ir_value(qv[0])
    q1 = fx.as_ir_value(qv[1])
    d0, d1 = _cvt_fp8x4_to_bf16x2x2(q0, sc_f32_i32)
    d2, d3 = _cvt_fp8x4_to_bf16x2x2(q1, sc_f32_i32)
    v4i32_ty = ir.VectorType.get([4], T.i32)
    v8bf16_ty = ir.VectorType.get([8], T.bf16)
    v4 = vector.from_elements(v4i32_ty, [d0, d1, d2, d3])
    return vector.bitcast(v8bf16_ty, v4)


def _dot2_bf16(acc_f32, a_i32, b_i32):
    """Native ROCDL ``v_dot2c_f32_bf16`` / ``v_dot2_f32_bf16`` intrinsic."""
    v2bf16_ty = ir.VectorType.get([2], T.bf16)
    a_v = llvm.BitcastOp(v2bf16_ty, a_i32).result
    b_v = llvm.BitcastOp(v2bf16_ty, b_i32).result
    return mlir_rocdl.fdot2_f32_bf16_(T.f32, a_v, b_v, acc_f32, clamp=False)


def _dpp_reduce64(val_f32):
    """Exact 6-step DPP reduction matching wvSplitK_hf_sml_."""
    return llvm.InlineAsmOp(
        T.f32,
        [val_f32],
        (
            "v_mov_b32 $0, $1\n\t"
            "s_nop 1\n\t"
            "v_add_f32_dpp $0, $0, $0 row_shr:8 "
            "row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
            "s_nop 1\n\t"
            "v_add_f32_dpp $0, $0, $0 row_shr:4 "
            "row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
            "s_nop 1\n\t"
            "v_add_f32_dpp $0, $0, $0 row_shr:2 "
            "row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
            "s_nop 1\n\t"
            "v_add_f32_dpp $0, $0, $0 row_shr:1 "
            "row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
            "s_nop 1\n\t"
            "v_add_f32_dpp $0, $0, $0 row_bcast:15 "
            "row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
            "s_nop 1\n\t"
            "v_add_f32_dpp $0, $0, $0 row_bcast:31 "
            "row_mask:0xf bank_mask:0xf bound_ctrl:1"
        ),
        "=&v,v",
        has_side_effects=True,
    ).result


def _dpp_reduce64_group(vals):
    """Atomic interleaved 6-step DPP reduction for 3..5 independent accumulators.

    Emitting a single InlineAsmOp with a leading ``s_nop 2`` guarantees that
    LLVM cannot hoist ``s_nop`` away from the preceding ``v_dot2c_f32_bf16``
    or reorder dependent DPP stages across the group. With ``len(vals) >= 3``,
    every dependent DPP stage is separated by at least 2 independent VALU
    instructions (>= 2 wait states).
    """
    k = len(vals)
    assert k >= 3
    ops = (
        "row_shr:8",
        "row_shr:4",
        "row_shr:2",
        "row_shr:1",
        "row_bcast:15",
        "row_bcast:31",
    )
    lines = ["s_nop 2"]
    for op in ops:
        for i in range(k):
            lines.append(
                f"v_add_f32_dpp ${i}, ${i}, ${i} {op} "
                "row_mask:0xf bank_mask:0xf bound_ctrl:1"
            )
    asm = "\n\t".join(lines)
    cons = ",".join(["=v"] * k + [str(i) for i in range(k)])
    res_ty = llvm.StructType.get_literal([T.f32] * k)
    st_val = llvm.InlineAsmOp(
        res_ty, list(vals), asm, cons, has_side_effects=True
    ).result
    return [llvm.extractvalue(T.f32, st_val, [i]) for i in range(k)]


def _dpp_reduce64_batch(vals):
    """Interleaved 6-step DPP reduction across multiple independent accumulators.

    Matches wvSplitK_hf_sml_ bit-for-bit while eliminating per-accumulator
    ``s_nop 1`` stalls by packing groups of 3..5 accumulators into single
    atomic inline-asm blocks.
    """
    out = []
    i = 0
    n = len(vals)
    while i < n:
        rem = n - i
        if rem == 5:
            out.extend(_dpp_reduce64_group(vals[i : i + 5]))
            i += 5
        elif rem >= 6 or rem == 4:
            # Split 6 as 3+3, 7 as 4+3, 8 as 4+4, 9 as 4+5, 10 as 5+5, etc.
            if rem == 6:
                g = 3
            elif rem == 10:
                g = 5
            else:
                g = 4
            out.extend(_dpp_reduce64_group(vals[i : i + g]))
            i += g
        elif rem == 3:
            out.extend(_dpp_reduce64_group(vals[i : i + 3]))
            i += 3
        else:
            out.append(_dpp_reduce64(vals[i]))
            i += 1
    return out


def _mfma(b_fr, a_fr, acc):
    return rocdl.mfma_f32_16x16x32_bf16(T.f32x4, [b_fr, a_fr, acc, 0, 0, 0])


# ---------------------------------------------------------------------------
# Kernel 1: Exact wvSplitK MXFP8 (+ optional fused BF16 decay/beta) for M=1..4
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=128)
def compile_mx8_wvsplitk_gemm(
    m_static: int,
    n1: int,
    k: int,
    ytile: int = 4,
    n_waves: int = 2,
    fused_n2: int = 0,
    out_fp32: bool = False,
    use_xcd: bool = True,
    b_prefetch: int = 2,
    b_cache_mod: int = 2,
    a_prefetch: int = 1,
):
    """Compile bit-exact DOT2C + DPP MXFP8 W8A16 GEMM matching wvSplitK on gfx950."""
    assert 1 <= m_static <= 4
    assert k % K_STEP == 0
    s_bytes = k // MX_BLOCK
    assert s_bytes % 4 == 0 and (s_bytes // 4) <= WAVE_SIZE
    assert ytile >= 1 and n_waves >= 1
    assert not (out_fp32 and fused_n2 > 0), "FP32 head does not fuse BF16 decay"

    TN = ytile * n_waves
    N_BLOCKS1 = (n1 + TN - 1) // TN
    N_BLOCKS2 = (fused_n2 + TN - 1) // TN if fused_n2 > 0 else 0
    TOTAL_BLOCKS = N_BLOCKS1 + N_BLOCKS2
    BLOCK_THREADS = n_waves * WAVE_SIZE
    K_ITERS = k // K_STEP
    B_PREF = min(max(1, b_prefetch), K_ITERS)
    A_PREF = 1 if a_prefetch else 0
    C1_ELEM_BYTES = 4 if out_fp32 else 2
    XCD = (
        GFX950_NUM_XCDS
        if (
            use_xcd
            and N_BLOCKS1 >= GFX950_NUM_XCDS
            and N_BLOCKS1 % GFX950_NUM_XCDS == 0
        )
        else 0
    )

    out_tag = "f32" if out_fp32 else "bf16"
    KERNEL_NAME = (
        f"mx8_wvsk_{out_tag}_m{m_static}_n{n1}_f{fused_n2}_k{k}"
        f"_yt{ytile}_w{n_waves}_p{B_PREF}_a{A_PREF}_c{b_cache_mod}_x{XCD}"
    )

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def kernel(
        C1: fx.Pointer,
        A: fx.Pointer,
        B1: fx.Pointer,
        S1: fx.Pointer,
        C2: fx.Pointer,
        B2: fx.Pointer,
    ):
        tid = fx.Index(fx.thread_idx.x)
        wid = fx.Int32(
            rocdl.readfirstlane(T.i32, fx.Int32(tid // WAVE_SIZE).ir_value())
        )
        lane = fx.Int32(tid % WAVE_SIZE)
        bid = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(fx.block_idx.x).ir_value()))

        a_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(ptrtoint(A)),
            num_records_bytes=fx.Int64(m_static * k * 2),
        )

        lane_off_a = lane * fx.Int32(4)

        def load_a_step(ki):
            return [
                buffer_ops.buffer_load(
                    a_rsrc,
                    lane_off_a,
                    vec_width=4,
                    dtype=fx.Int32,
                    cache_modifier=0,
                    soffset_bytes=r * k * 2 + ki * K_STEP * 2,
                )
                for r in range_constexpr(m_static)
            ]

        def run_mx8():
            b1_lin = bid - fx.Int32(N_BLOCKS2) if const_expr(N_BLOCKS2 > 0) else bid
            if const_expr(XCD > 0):
                b1_swz = (b1_lin % fx.Int32(XCD)) * fx.Int32(
                    N_BLOCKS1 // XCD
                ) + b1_lin // fx.Int32(XCD)
            else:
                b1_swz = b1_lin
            col0 = fx.Int32(
                rocdl.readfirstlane(
                    T.i32,
                    ((b1_swz * fx.Int32(n_waves) + wid) * fx.Int32(ytile)).ir_value(),
                )
            )
            rem_y = fx.Int32(n1) - col0
            rem_y = (rem_y < fx.Int32(0)).select(fx.Int32(0), rem_y)
            rem_y = (rem_y > fx.Int32(ytile)).select(fx.Int32(ytile), rem_y)
            rem_y = fx.Int32(rocdl.readfirstlane(T.i32, rem_y.ir_value()))
            col0_safe = fx.Int32(
                rocdl.readfirstlane(
                    T.i32, (rem_y > fx.Int32(0)).select(col0, fx.Int32(0)).ir_value()
                )
            )

            b_rsrc = buffer_ops.create_buffer_resource_from_addr(
                fx.Int64(ptrtoint(B1)) + fx.Int64(col0_safe) * k,
                num_records_bytes=fx.Int64(rem_y) * k,
            )
            s_rsrc = buffer_ops.create_buffer_resource_from_addr(
                fx.Int64(ptrtoint(S1)) + fx.Int64(col0_safe) * s_bytes,
                num_records_bytes=fx.Int64(rem_y) * s_bytes,
            )
            c_rsrc = buffer_ops.create_buffer_resource_from_addr(
                fx.Int64(ptrtoint(C1)),
                num_records_bytes=fx.Int64(m_static * n1 * C1_ELEM_BYTES),
            )

            # Load ALL ytile * (s_bytes/4) scale dwords densely across all 64 lanes ONCE.
            s_dws_per_row = s_bytes // 4  # 24 for K=3072
            n_s_loads = (ytile * s_dws_per_row + WAVE_SIZE - 1) // WAVE_SIZE
            s_packed = [
                buffer_ops.buffer_load(
                    s_rsrc,
                    lane,
                    vec_width=1,
                    dtype=fx.Int32,
                    cache_modifier=0,
                    soffset_bytes=si * WAVE_SIZE * 4,
                )
                for si in range_constexpr(n_s_loads)
            ]

            lane_off_b = lane * fx.Int32(2)  # 2 i32 = 8 FP8 bytes per lane

            def load_b_step(ki):
                return [
                    buffer_ops.buffer_load(
                        b_rsrc,
                        lane_off_b,
                        vec_width=2,
                        dtype=fx.Int32,
                        cache_modifier=b_cache_mod,
                        soffset_bytes=y * k + ki * K_STEP,
                    )
                    for y in range_constexpr(ytile)
                ]

            byte_shift = (((lane >> fx.Int32(2)) & fx.Int32(3)) << fx.Int32(3)).ir_value()
            base_bperm_addr = (lane >> fx.Int32(4)) << fx.Int32(2)

            zero_f = fx.Float32(0.0).ir_value()
            accs = [[zero_f] * ytile for _ in range_constexpr(m_static)]

            # Software-pipelined B ring (depth B_PREF) + optional A prefetch
            b_ring = [load_b_step(p) for p in range_constexpr(B_PREF)]
            if const_expr(A_PREF > 0):
                a_cur = load_a_step(0)
            rocdl.sched_barrier(0)

            for ki in range_constexpr(K_ITERS):
                b_cur = b_ring[ki % B_PREF]
                if const_expr(A_PREF == 0):
                    a_cur = load_a_step(ki)
                if const_expr(ki + B_PREF < K_ITERS):
                    b_ring[ki % B_PREF] = load_b_step(ki + B_PREF)
                if const_expr(A_PREF > 0 and ki + 1 < K_ITERS):
                    a_nxt = load_a_step(ki + 1)
                rocdl.sched_barrier(0)

                s_dws = []
                for y in range_constexpr(ytile):
                    dw_base = y * s_dws_per_row + ki * 4
                    s_reg = dw_base // WAVE_SIZE
                    lane_base = dw_base % WAVE_SIZE
                    bperm_addr = (base_bperm_addr + fx.Int32(lane_base * 4)).ir_value()
                    s_dws.append(rocdl.ds_bpermute(T.i32, bperm_addr, s_packed[s_reg]))

                sc_list = [
                    _e8m0_from_packed_i32(s_dws[y], byte_shift)
                    for y in range_constexpr(ytile)
                ]

                for half in range_constexpr(2):
                    b_lo = []
                    b_hi = []
                    for y in range_constexpr(ytile):
                        qv = fx.Vector(b_cur[y])
                        lo, hi = _cvt_fp8x4_to_bf16x2x2(
                            fx.as_ir_value(qv[half]), sc_list[y]
                        )
                        b_lo.append(lo)
                        b_hi.append(hi)
                    for r in range_constexpr(m_static):
                        av = fx.Vector(a_cur[r])
                        a_lo = fx.as_ir_value(av[2 * half])
                        for y in range_constexpr(ytile):
                            accs[r][y] = _dot2_bf16(accs[r][y], a_lo, b_lo[y])
                    for r in range_constexpr(m_static):
                        av = fx.Vector(a_cur[r])
                        a_hi = fx.as_ir_value(av[2 * half + 1])
                        for y in range_constexpr(ytile):
                            accs[r][y] = _dot2_bf16(accs[r][y], a_hi, b_hi[y])

                rocdl.sched_barrier(0)
                if const_expr(A_PREF > 0 and ki + 1 < K_ITERS):
                    a_cur = a_nxt

            flat_in = [
                accs[r][y]
                for r in range_constexpr(m_static)
                for y in range_constexpr(ytile)
            ]
            flat_out = _dpp_reduce64_batch(flat_in)
            rocdl.sched_barrier(0)

            if lane == fx.Int32(WAVE_SIZE - 1):
                for r in range_constexpr(m_static):
                    for y in range_constexpr(ytile):
                        val_f32 = flat_out[r * ytile + y]
                        c_y = col0 + fx.Int32(y)
                        c_off = fx.Int32(r * n1) + c_y
                        if const_expr(out_fp32):
                            buffer_ops.buffer_store(
                                fx.Float32(val_f32),
                                c_rsrc,
                                c_off,
                                mask=(c_y < fx.Int32(n1)),
                            )
                        else:
                            val_bf16 = fx.Float32(val_f32).to(fx.BFloat16)
                            buffer_ops.buffer_store(
                                val_bf16,
                                c_rsrc,
                                c_off,
                                mask=(c_y < fx.Int32(n1)),
                            )

        def run_bf16_f2():
            col0 = fx.Int32(
                rocdl.readfirstlane(
                    T.i32,
                    ((bid * fx.Int32(n_waves) + wid) * fx.Int32(ytile)).ir_value(),
                )
            )
            rem_y = fx.Int32(fused_n2) - col0
            rem_y = (rem_y < fx.Int32(0)).select(fx.Int32(0), rem_y)
            rem_y = (rem_y > fx.Int32(ytile)).select(fx.Int32(ytile), rem_y)
            rem_y = fx.Int32(rocdl.readfirstlane(T.i32, rem_y.ir_value()))
            col0_safe = fx.Int32(
                rocdl.readfirstlane(
                    T.i32, (rem_y > fx.Int32(0)).select(col0, fx.Int32(0)).ir_value()
                )
            )

            b2_rsrc = buffer_ops.create_buffer_resource_from_addr(
                fx.Int64(ptrtoint(B2)) + fx.Int64(col0_safe) * (k * 2),
                num_records_bytes=fx.Int64(rem_y) * (k * 2),
            )
            c2_rsrc = buffer_ops.create_buffer_resource_from_addr(
                fx.Int64(ptrtoint(C2)),
                num_records_bytes=fx.Int64(m_static * fused_n2 * 2),
            )

            def load_b2_step(ki):
                return [
                    buffer_ops.buffer_load(
                        b2_rsrc,
                        lane_off_a,
                        vec_width=4,
                        dtype=fx.Int32,
                        cache_modifier=2,
                        soffset_bytes=y * k * 2 + ki * K_STEP * 2,
                    )
                    for y in range_constexpr(ytile)
                ]

            zero_f = fx.Float32(0.0).ir_value()
            accs = [[zero_f] * ytile for _ in range_constexpr(m_static)]

            for ki in range_constexpr(K_ITERS):
                a_cur = load_a_step(ki)
                b_cur = load_b2_step(ki)
                for p in range_constexpr(4):
                    for r in range_constexpr(m_static):
                        av = fx.Vector(a_cur[r])
                        a_p = fx.as_ir_value(av[p])
                        for y in range_constexpr(ytile):
                            bv = fx.Vector(b_cur[y])
                            accs[r][y] = _dot2_bf16(
                                accs[r][y], a_p, fx.as_ir_value(bv[p])
                            )

            flat_in = [
                accs[r][y]
                for r in range_constexpr(m_static)
                for y in range_constexpr(ytile)
            ]
            flat_out = _dpp_reduce64_batch(flat_in)
            rocdl.sched_barrier(0)

            if lane == fx.Int32(WAVE_SIZE - 1):
                for r in range_constexpr(m_static):
                    for y in range_constexpr(ytile):
                        val_bf16 = fx.Float32(flat_out[r * ytile + y]).to(fx.BFloat16)
                        c_y = col0 + fx.Int32(y)
                        c_off = fx.Int32(r * fused_n2) + c_y
                        buffer_ops.buffer_store(
                            val_bf16,
                            c2_rsrc,
                            c_off,
                            mask=(c_y < fx.Int32(fused_n2)),
                        )

        if const_expr(fused_n2 > 0):
            is_f2 = bid < fx.Int32(N_BLOCKS2)
            if is_f2:
                run_bf16_f2()
            else:
                run_mx8()
        else:
            run_mx8()

    @flyc.jit
    def launch(
        C1: fx.Pointer,
        A: fx.Pointer,
        B1: fx.Pointer,
        S1: fx.Pointer,
        C2: fx.Pointer,
        B2: fx.Pointer,
        stream: fx.Stream,
    ):
        kernel._func.__name__ = KERNEL_NAME
        kernel(C1, A, B1, S1, C2, B2).launch(
            grid=(TOTAL_BLOCKS, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    launch.compile_hints = {
        "llvm_options": {
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        },
    }
    return launch


# ---------------------------------------------------------------------------
# Kernel 2: Multi-wave cooperative LSU=1 MXFP8 MFMA GEMM (+ optional BF16 decay)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=128)
def compile_mx8_coop_wide_gemm(
    n: int,
    k: int,
    block_m: int,
    block_n: int,
    block_k: int,
    stages: int,
    m_waves: int,
    n_waves: int,
    mode: str,
    stagger_mt_n: int = 0,
    stagger_du: int = 0,
    stagger_mask: int = 0,
    fused_n2: int = 0,
    out_fp32: bool = False,
    use_xcd: bool = True,
    lds_prefetch: bool = False,
):
    """Multi-wave cooperative LSU=1 MXFP8 W8A16 GEMM (BF16 GDP or FP32 head)."""
    assert block_m % (16 * m_waves) == 0
    assert block_n % (16 * n_waves) == 0
    assert n % block_n == 0
    assert k % block_k == 0
    assert block_k in (64, 128)
    assert fused_n2 in (0, 48, 96)
    assert not (out_fp32 and fused_n2 > 0)
    if mode == "staggeru":
        assert stagger_mt_n % block_n == 0 and stagger_du % block_k == 0
    else:
        assert mode == "seq"
    if fused_n2 > 0:
        assert k % 512 == 0 and 512 % block_k == 0

    TA, TN, KC = block_m, block_n, block_k
    NW_TOTAL = m_waves * n_waves
    BLOCK_THREADS = NW_TOTAL * WAVE_SIZE
    MF_W = (TA // m_waves) // 16
    NF_W = (TN // n_waves) // 16
    N_BLOCKS = n // TN
    N_BLOCKS2 = (fused_n2 + TN - 1) // TN if fused_n2 > 0 else 0
    TOTAL_BLOCKS = N_BLOCKS + N_BLOCKS2
    S_ROW_BYTES = k // MX_BLOCK  # 96 for K=3072
    assert S_ROW_BYTES % 4 == 0

    # DMA geometry for A (BF16) and B (MXFP8 uint8)
    CPR_A = KC // DMA_VEC_A
    ROWS_PER_INST_A = WAVE_SIZE // CPR_A
    assert TA % ROWS_PER_INST_A == 0
    A_INSTS = TA // ROWS_PER_INST_A

    CPR_B = KC // DMA_VEC_B
    ROWS_PER_INST_B = WAVE_SIZE // CPR_B
    assert TN % ROWS_PER_INST_B == 0
    B_INSTS = TN // ROWS_PER_INST_B

    A_PER_W = (A_INSTS + NW_TOTAL - 1) // NW_TOTAL
    B_PER_W = (B_INSTS + NW_TOTAL - 1) // NW_TOTAL
    MAX_WAVE_INSTS = A_PER_W + B_PER_W
    MIN_WAVE_INSTS = (A_INSTS // NW_TOTAL) + (B_INSTS // NW_TOTAL)

    # Prologue scales DMA: load all TN * S_ROW_BYTES into LDS once
    S_TOTAL_BYTES = TN * S_ROW_BYTES
    S_INSTS = (S_TOTAL_BYTES + 1023) // 1024
    S_LDS_ALLOC = S_INSTS * 1024
    S_PER_W = (S_INSTS + NW_TOTAL - 1) // NW_TOTAL

    STEPS = KC // MFMA_K
    A_STAGE_BYTES = TA * KC * 2
    B_STAGE_BYTES = TN * KC * 1
    STAGE_BYTES = A_STAGE_BYTES + B_STAGE_BYTES
    CHUNKS = k // KC

    max_lds_st = max(1, (LDS_LIMIT_BYTES - S_LDS_ALLOC) // STAGE_BYTES)
    max_vmcnt_st = max(1, (63 - S_PER_W) // max(1, MAX_WAVE_INSTS) + 1)
    ST = min(stages, CHUNKS, max_lds_st, max_vmcnt_st)
    assert S_PER_W + (ST - 1) * MAX_WAVE_INSTS <= 63

    S_LDS_OFF = ST * STAGE_BYTES
    HOT_LDS_BYTES = S_LDS_OFF + S_LDS_ALLOC

    # Fused BF16 decay/beta (wvSplitKrc 6x512) reuses the same LDS
    F2_STAGE_BYTES = (TA + TN) * KC * 2
    LDS_BYTES = max(HOT_LDS_BYTES, F2_STAGE_BYTES if fused_n2 > 0 else 0)
    assert LDS_BYTES <= LDS_LIMIT_BYTES, f"LDS overflow: {LDS_BYTES} B"
    LDS_ELEMS_BF16 = LDS_BYTES // 2

    ST_F2 = (
        min(stages, 512 // KC, max(1, LDS_BYTES // F2_STAGE_BYTES))
        if fused_n2 > 0
        else 1
    )
    B2_INSTS = TN // ROWS_PER_INST_A if fused_n2 > 0 else 0
    B2_PER_W = (B2_INSTS + NW_TOTAL - 1) // NW_TOTAL if fused_n2 > 0 else 0
    MIN_F2_INSTS = (A_INSTS // NW_TOTAL) + (B2_INSTS // NW_TOTAL)

    ROW_GROUP_A = max(1, 16 // CPR_A)
    ROW_GROUP_B = max(1, 8 // CPR_B)
    C1_ELEM_BYTES = 4 if out_fp32 else 2
    XCD = (
        GFX950_NUM_XCDS
        if (
            use_xcd
            and N_BLOCKS >= GFX950_NUM_XCDS
            and N_BLOCKS % GFX950_NUM_XCDS == 0
        )
        else 0
    )

    def swz_a(r, c):
        return c ^ ((r // ROW_GROUP_A) % CPR_A)

    def swz_b(r, c16):
        return c16 ^ ((r // ROW_GROUP_B) % CPR_B)

    @fx.struct
    class Mx8CoopSmem:
        buf: fx.Array[fx.BFloat16, LDS_ELEMS_BF16, 16]

    out_tag = "f32" if out_fp32 else "bf16"
    lp_tag = "_lp" if lds_prefetch else ""
    KERNEL_NAME = (
        f"mx8_coop_{out_tag}_{mode}_n{n}_f{fused_n2}_k{k}_t{TA}x{TN}x{KC}x{ST}"
        f"_w{m_waves}x{n_waves}_x{XCD}{lp_tag}"
    )

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def kernel(
        C1: fx.Pointer,
        A: fx.Pointer,
        B1: fx.Pointer,
        S1: fx.Pointer,
        C2: fx.Pointer,
        B2: fx.Pointer,
        m: fx.Int32,
    ):
        acc_init = fx.Vector.filled(4, 0.0, fx.Float32)

        lds = fx.SharedAllocator().allocate(Mx8CoopSmem).peek()
        buf_ptr = lds.buf.ptr
        buf_i32_ptr = fx.recast_iter(fx.Int32, buf_ptr)
        buf_i16_ptr = fx.recast_iter(fx.Int16, buf_ptr)
        buf_i64 = fx.Int64(fx.ptrtoint(buf_ptr))
        lds_base = create_llvm_ptr(buf_i64, fx.AddressSpace.Shared)

        tid = fx.Index(fx.thread_idx.x)
        wid = tid // WAVE_SIZE
        lane = tid % WAVE_SIZE
        ln = lane % 16
        lg = lane // 16
        wm = wid // n_waves
        wn = wid % n_waves

        bid = fx.Index(fx.block_idx.x)
        bid_i32 = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(bid).ir_value()))
        bid_y = fx.Index(fx.block_idx.y)
        m0_i32 = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(bid_y * TA).ir_value()))
        rem_m = m - m0_i32
        rem_m = (rem_m < fx.Int32(0)).select(fx.Int32(0), rem_m)
        rem_m = (rem_m > fx.Int32(TA)).select(fx.Int32(TA), rem_m)
        rem_m = fx.Int32(rocdl.readfirstlane(T.i32, rem_m.ir_value()))

        a_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(ptrtoint(A)) + fx.Int64(m0_i32) * (k * 2),
            num_records_bytes=fx.Int64(rem_m) * (k * 2),
        )

        # Precompute A DMA voffsets and LDS offsets (shared between hot and f2)
        a_vofs = []
        a_lds_offs = []
        for ai in range_constexpr(A_PER_W):
            inst = wid + ai * NW_TOTAL
            p = lane + inst * WAVE_SIZE
            r = p // CPR_A
            c = swz_a(r, p % CPR_A)
            a_vofs.append(fx.Int32((r * k + c * DMA_VEC_A) * 2))
            a_lds_offs.append(
                rocdl.readfirstlane(T.i64, fx.Int64(inst * WAVE_SIZE * 16).ir_value())
            )

        wm_row0 = wm * (MF_W * 16)
        wn_row0 = wn * (NF_W * 16)

        def run_mx8_hot():
            if const_expr(XCD > 0):
                n0_i32 = fx.Int32(
                    rocdl.readfirstlane(
                        T.i32,
                        (
                            (
                                (bid_i32 % fx.Int32(XCD)) * fx.Int32(N_BLOCKS // XCD)
                                + bid_i32 // fx.Int32(XCD)
                            )
                            * fx.Int32(TN)
                        ).ir_value(),
                    )
                )
            else:
                n0_i32 = fx.Int32(
                    rocdl.readfirstlane(T.i32, (bid_i32 * fx.Int32(TN)).ir_value())
                )

            b_rsrc = buffer_ops.create_buffer_resource_from_addr(
                fx.Int64(ptrtoint(B1)) + fx.Int64(n0_i32) * k,
                num_records_bytes=fx.Int64(TN * k),
            )
            s_rsrc = buffer_ops.create_buffer_resource_from_addr(
                fx.Int64(ptrtoint(S1)) + fx.Int64(n0_i32) * S_ROW_BYTES,
                num_records_bytes=fx.Int64(TN * S_ROW_BYTES),
            )
            c_rsrc = buffer_ops.create_buffer_resource_from_addr(
                fx.Int64(ptrtoint(C1)) + fx.Int64(m0_i32) * (n * C1_ELEM_BYTES),
                num_records_bytes=fx.Int64(rem_m) * (n * C1_ELEM_BYTES),
            )

            # Build per-chunk K offsets (A in BF16 bytes, B in FP8 bytes, S in block index)
            if const_expr(mode == "staggeru"):
                num_du = k // stagger_du
                chunks_per_du = stagger_du // KC
                tile_idx = n0_i32 // fx.Int32(stagger_mt_n)
                start_du = fx.Int32(
                    rocdl.readfirstlane(
                        T.i32,
                        ((tile_idx & fx.Int32(stagger_mask)) % fx.Int32(num_du)).ir_value(),
                    )
                )
                chunk_soff_a = []
                chunk_soff_b = []
                chunk_s_blk0 = []
                for d_i in range_constexpr(num_du):
                    du_idx = (start_du + fx.Int32(d_i)) % fx.Int32(num_du)
                    for c_i in range_constexpr(chunks_per_du):
                        k_chunk = du_idx * fx.Int32(stagger_du) + fx.Int32(c_i * KC)
                        k_chunk = fx.Int32(rocdl.readfirstlane(T.i32, k_chunk.ir_value()))
                        chunk_soff_a.append(
                            fx.Int32(
                                rocdl.readfirstlane(
                                    T.i32, (k_chunk * fx.Int32(2)).ir_value()
                                )
                            )
                        )
                        chunk_soff_b.append(k_chunk)
                        chunk_s_blk0.append(
                            fx.Int32(
                                rocdl.readfirstlane(
                                    T.i32, (k_chunk >> fx.Int32(5)).ir_value()
                                )
                            )
                        )
            else:
                chunk_soff_a = [fx.Int32(j * KC * 2) for j in range_constexpr(CHUNKS)]
                chunk_soff_b = [fx.Int32(j * KC) for j in range_constexpr(CHUNKS)]
                chunk_s_blk0 = [
                    fx.Int32((j * KC) // MX_BLOCK) for j in range_constexpr(CHUNKS)
                ]

            # Precompute B (FP8) DMA voffsets and LDS offsets
            b_vofs = []
            b_lds_offs = []
            for bi in range_constexpr(B_PER_W):
                inst = wid + bi * NW_TOTAL
                p = lane + inst * WAVE_SIZE
                r = p // CPR_B
                c16 = swz_b(r, p % CPR_B)
                b_vofs.append(fx.Int32(r * k + c16 * DMA_VEC_B))
                b_lds_offs.append(
                    rocdl.readfirstlane(
                        T.i64,
                        fx.Int64(A_STAGE_BYTES + inst * WAVE_SIZE * 16).ir_value(),
                    )
                )

            # Prologue: DMA all scales S[n0 : n0+TN, 0 : K/32] into LDS at S_LDS_OFF
            s_zero_soff = fx.Int32(0).ir_value()
            for si in range_constexpr(S_PER_W):
                inst = wid + si * NW_TOTAL
                s_vof = fx.Int32(lane * 16 + inst * (WAVE_SIZE * 16))
                s_lds_off = rocdl.readfirstlane(
                    T.i64, fx.Int64(S_LDS_OFF + inst * (WAVE_SIZE * 16)).ir_value()
                )
                if const_expr((si + 1) * NW_TOTAL <= S_INSTS):
                    llvm.InlineAsmOp(
                        None,
                        [
                            buffer_ops.get_element_ptr(lds_base, s_lds_off),
                            s_vof.ir_value(),
                            s_rsrc,
                            s_zero_soff,
                        ],
                        "s_mov_b32 m0, $0\n\t"
                        "buffer_load_dwordx4 $1, $2, $3 offen nt lds",
                        "s,v,s,s",
                        has_side_effects=True,
                    )
                else:
                    if inst < S_INSTS:
                        llvm.InlineAsmOp(
                            None,
                            [
                                buffer_ops.get_element_ptr(lds_base, s_lds_off),
                                s_vof.ir_value(),
                                s_rsrc,
                                s_zero_soff,
                            ],
                            "s_mov_b32 m0, $0\n\t"
                            "buffer_load_dwordx4 $1, $2, $3 offen nt lds",
                            "s,v,s,s",
                            has_side_effects=True,
                        )

            def issue_chunk(j):
                stage = j % ST
                stage_byte = stage * STAGE_BYTES
                for ai in range_constexpr(A_PER_W):
                    if const_expr((ai + 1) * NW_TOTAL <= A_INSTS):
                        llvm.InlineAsmOp(
                            None,
                            [
                                buffer_ops.get_element_ptr(
                                    lds_base,
                                    a_lds_offs[ai],
                                    static_byte_offset=stage_byte,
                                ),
                                a_vofs[ai].ir_value(),
                                a_rsrc,
                                chunk_soff_a[j].ir_value(),
                            ],
                            "s_mov_b32 m0, $0\n\t"
                            "buffer_load_dwordx4 $1, $2, $3 offen lds",
                            "s,v,s,s",
                            has_side_effects=True,
                        )
                    else:
                        if wid + ai * NW_TOTAL < A_INSTS:
                            llvm.InlineAsmOp(
                                None,
                                [
                                    buffer_ops.get_element_ptr(
                                        lds_base,
                                        a_lds_offs[ai],
                                        static_byte_offset=stage_byte,
                                    ),
                                    a_vofs[ai].ir_value(),
                                    a_rsrc,
                                    chunk_soff_a[j].ir_value(),
                                ],
                                "s_mov_b32 m0, $0\n\t"
                                "buffer_load_dwordx4 $1, $2, $3 offen lds",
                                "s,v,s,s",
                                has_side_effects=True,
                            )
                for bi in range_constexpr(B_PER_W):
                    if const_expr((bi + 1) * NW_TOTAL <= B_INSTS):
                        llvm.InlineAsmOp(
                            None,
                            [
                                buffer_ops.get_element_ptr(
                                    lds_base,
                                    b_lds_offs[bi],
                                    static_byte_offset=stage_byte,
                                ),
                                b_vofs[bi].ir_value(),
                                b_rsrc,
                                chunk_soff_b[j].ir_value(),
                            ],
                            "s_mov_b32 m0, $0\n\t"
                            "buffer_load_dwordx4 $1, $2, $3 offen nt lds",
                            "s,v,s,s",
                            has_side_effects=True,
                        )
                    else:
                        if wid + bi * NW_TOTAL < B_INSTS:
                            llvm.InlineAsmOp(
                                None,
                                [
                                    buffer_ops.get_element_ptr(
                                        lds_base,
                                        b_lds_offs[bi],
                                        static_byte_offset=stage_byte,
                                    ),
                                    b_vofs[bi].ir_value(),
                                    b_rsrc,
                                    chunk_soff_b[j].ir_value(),
                                ],
                                "s_mov_b32 m0, $0\n\t"
                                "buffer_load_dwordx4 $1, $2, $3 offen nt lds",
                                "s,v,s,s",
                                has_side_effects=True,
                            )

            def read_a_frag(stage, row, s):
                c = s * 4 + lg
                slot = row * CPR_A + swz_a(row, c)
                return fx.ptr_load(
                    buf_ptr
                    + fx.Int64((stage * STAGE_BYTES) // 2 + slot * DMA_VEC_A),
                    result_type=fx.Vector.make_type(DMA_VEC_A, fx.BFloat16),
                )

            def read_b_fp8(stage, row_b, s):
                c16 = s * 2 + (lg // 2)
                half = lg % 2
                slot16 = row_b * CPR_B + swz_b(row_b, c16)
                dw_off = (
                    (stage * STAGE_BYTES + A_STAGE_BYTES) // 4
                    + slot16 * 4
                    + half * 2
                )
                return fx.ptr_load(
                    buf_i32_ptr + fx.Int64(dw_off),
                    result_type=fx.Vector.make_type(2, fx.Int32),
                )

            def read_s_packed(row_b, s_blk0):
                if const_expr(KC == 128):
                    dw_idx = (
                        fx.Int64(S_LDS_OFF // 4)
                        + fx.Int64(row_b * (S_ROW_BYTES // 4))
                        + fx.Int64(s_blk0 >> fx.Int32(2))
                    )
                    return fx.ptr_load(buf_i32_ptr + dw_idx, result_type=T.i32)
                else:
                    # KC == 64: 2 scale bytes per chunk (16-bit aligned)
                    hw_idx = (
                        fx.Int64(S_LDS_OFF // 2)
                        + fx.Int64(row_b * (S_ROW_BYTES // 2))
                        + fx.Int64(s_blk0 >> fx.Int32(1))
                    )
                    val_i16 = fx.ptr_load(buf_i16_ptr + hw_idx, result_type=T.i16)
                    return std_arith.ExtUIOp(T.i32, fx.as_ir_value(val_i16)).result

            # Prefetch ST stages right behind S prologue DMAs
            for j in range_constexpr(ST):
                issue_chunk(j)

            accs = [[acc_init] * NF_W for _ in range_constexpr(MF_W)]

            for j in range_constexpr(CHUNKS):
                stage = j % ST
                younger = min(CHUNKS, j + ST) - 1 - j

                llvm.InlineAsmOp(
                    None,
                    [],
                    f"s_waitcnt vmcnt({younger * MIN_WAVE_INSTS})",
                    "",
                    has_side_effects=True,
                )
                if const_expr(NW_TOTAL > 1):
                    gpu.barrier()
                else:
                    rocdl.sched_barrier(0)

                s_words = [
                    read_s_packed(wn_row0 + ln + nf * 16, chunk_s_blk0[j])
                    for nf in range_constexpr(NF_W)
                ]

                if const_expr(lds_prefetch):
                    a_cur = [
                        read_a_frag(stage, wm_row0 + ln + mf * 16, 0)
                        for mf in range_constexpr(MF_W)
                    ]
                    b_cur = [
                        read_b_fp8(stage, wn_row0 + ln + nf * 16, 0)
                        for nf in range_constexpr(NF_W)
                    ]
                    for s in range_constexpr(STEPS):
                        if const_expr(s + 1 < STEPS):
                            a_nxt = [
                                read_a_frag(stage, wm_row0 + ln + mf * 16, s + 1)
                                for mf in range_constexpr(MF_W)
                            ]
                            b_nxt = [
                                read_b_fp8(stage, wn_row0 + ln + nf * 16, s + 1)
                                for nf in range_constexpr(NF_W)
                            ]
                        if const_expr(s == STEPS - 2 and j + ST < CHUNKS):
                            llvm.InlineAsmOp(
                                None, [], "s_waitcnt lgkmcnt(0)", "", has_side_effects=True
                            )
                            if const_expr(NW_TOTAL > 1):
                                gpu.barrier()
                            issue_chunk(j + ST)
                        rocdl.sched_barrier(0)
                        s_off_i32 = fx.Int32(s * 8).ir_value()
                        for nf in range_constexpr(NF_W):
                            sc_f32 = _e8m0_from_packed_i32(s_words[nf], s_off_i32)
                            b_fr = _cvt_fp8x8_to_bf16x8(b_cur[nf], sc_f32)
                            for mf in range_constexpr(MF_W):
                                accs[mf][nf] = _mfma(b_fr, a_cur[mf], accs[mf][nf])
                        rocdl.sched_barrier(0)
                        if const_expr(s + 1 < STEPS):
                            a_cur = a_nxt
                            b_cur = b_nxt
                else:
                    for s in range_constexpr(STEPS):
                        a_fr = [
                            read_a_frag(stage, wm_row0 + ln + mf * 16, s)
                            for mf in range_constexpr(MF_W)
                        ]
                        b_q = [
                            read_b_fp8(stage, wn_row0 + ln + nf * 16, s)
                            for nf in range_constexpr(NF_W)
                        ]
                        if const_expr(s == STEPS - 1 and j + ST < CHUNKS):
                            llvm.InlineAsmOp(
                                None, [], "s_waitcnt lgkmcnt(0)", "", has_side_effects=True
                            )
                            if const_expr(NW_TOTAL > 1):
                                gpu.barrier()
                            issue_chunk(j + ST)
                        rocdl.sched_barrier(0)
                        s_off_i32 = fx.Int32(s * 8).ir_value()
                        for nf in range_constexpr(NF_W):
                            sc_f32 = _e8m0_from_packed_i32(s_words[nf], s_off_i32)
                            b_fr = _cvt_fp8x8_to_bf16x8(b_q[nf], sc_f32)
                            for mf in range_constexpr(MF_W):
                                accs[mf][nf] = _mfma(b_fr, a_fr[mf], accs[mf][nf])
                        rocdl.sched_barrier(0)

            for mf in range_constexpr(MF_W):
                for nf in range_constexpr(NF_W):
                    row = fx.Int32(wm_row0 + mf * 16 + ln)
                    col = n0_i32 + fx.Int32(wn_row0 + nf * 16 + lg * 4)
                    c_off = row * fx.Int32(n) + col
                    if const_expr(out_fp32):
                        buffer_ops.buffer_store(
                            fx.Vector(accs[mf][nf]), c_rsrc, c_off
                        )
                    else:
                        out_v = fx.Vector(accs[mf][nf]).to(fx.BFloat16)
                        buffer_ops.buffer_store(out_v, c_rsrc, c_off)

        def run_bf16_f2():
            # Exact wvSplitKrc 6x512 BF16 decay/beta path matching flydsl_exact_bf16
            n0_2 = (bid_i32 - fx.Int32(N_BLOCKS)) * fx.Int32(TN)
            n0_2 = fx.Int32(rocdl.readfirstlane(T.i32, n0_2.ir_value()))
            rn2 = fx.Int32(fused_n2) - n0_2
            rn2 = (rn2 < fx.Int32(0)).select(fx.Int32(0), rn2)
            rn2 = (rn2 > fx.Int32(TN)).select(fx.Int32(TN), rn2)
            rem_n2 = fx.Int32(rocdl.readfirstlane(T.i32, rn2.ir_value()))

            b2_rsrc = buffer_ops.create_buffer_resource_from_addr(
                fx.Int64(ptrtoint(B2)) + fx.Int64(n0_2) * (k * 2),
                num_records_bytes=fx.Int64(rem_n2) * (k * 2),
            )
            c2_rsrc = buffer_ops.create_buffer_resource_from_addr(
                fx.Int64(ptrtoint(C2)) + fx.Int64(m0_i32) * (fused_n2 * 2),
                num_records_bytes=fx.Int64(rem_m) * (fused_n2 * 2),
            )

            b2_vofs = []
            b2_lds_offs = []
            for bi in range_constexpr(B2_PER_W):
                inst = wid + bi * NW_TOTAL
                p = lane + inst * WAVE_SIZE
                r = p // CPR_A
                c = swz_a(r, p % CPR_A)
                b2_vofs.append(fx.Int32((r * k + c * DMA_VEC_A) * 2))
                b2_lds_offs.append(
                    rocdl.readfirstlane(
                        T.i64, fx.Int64((A_INSTS + inst) * WAVE_SIZE * 16).ir_value()
                    )
                )

            f2_stage_elems = (TA + TN) * KC

            def issue_f2(j):
                stage = j % ST_F2
                stage_byte = stage * F2_STAGE_BYTES
                soff = fx.Int32(j * KC * 2).ir_value()
                for ai in range_constexpr(A_PER_W):
                    if const_expr((ai + 1) * NW_TOTAL <= A_INSTS):
                        llvm.InlineAsmOp(
                            None,
                            [
                                buffer_ops.get_element_ptr(
                                    lds_base,
                                    a_lds_offs[ai],
                                    static_byte_offset=stage_byte,
                                ),
                                a_vofs[ai].ir_value(),
                                a_rsrc,
                                soff,
                            ],
                            "s_mov_b32 m0, $0\n\t"
                            "buffer_load_dwordx4 $1, $2, $3 offen lds",
                            "s,v,s,s",
                            has_side_effects=True,
                        )
                    else:
                        if wid + ai * NW_TOTAL < A_INSTS:
                            llvm.InlineAsmOp(
                                None,
                                [
                                    buffer_ops.get_element_ptr(
                                        lds_base,
                                        a_lds_offs[ai],
                                        static_byte_offset=stage_byte,
                                    ),
                                    a_vofs[ai].ir_value(),
                                    a_rsrc,
                                    soff,
                                ],
                                "s_mov_b32 m0, $0\n\t"
                                "buffer_load_dwordx4 $1, $2, $3 offen lds",
                                "s,v,s,s",
                                has_side_effects=True,
                            )
                for bi in range_constexpr(B2_PER_W):
                    if const_expr((bi + 1) * NW_TOTAL <= B2_INSTS):
                        llvm.InlineAsmOp(
                            None,
                            [
                                buffer_ops.get_element_ptr(
                                    lds_base,
                                    b2_lds_offs[bi],
                                    static_byte_offset=stage_byte,
                                ),
                                b2_vofs[bi].ir_value(),
                                b2_rsrc,
                                soff,
                            ],
                            "s_mov_b32 m0, $0\n\t"
                            "buffer_load_dwordx4 $1, $2, $3 offen nt lds",
                            "s,v,s,s",
                            has_side_effects=True,
                        )
                    else:
                        if wid + bi * NW_TOTAL < B2_INSTS:
                            llvm.InlineAsmOp(
                                None,
                                [
                                    buffer_ops.get_element_ptr(
                                        lds_base,
                                        b2_lds_offs[bi],
                                        static_byte_offset=stage_byte,
                                    ),
                                    b2_vofs[bi].ir_value(),
                                    b2_rsrc,
                                    soff,
                                ],
                                "s_mov_b32 m0, $0\n\t"
                                "buffer_load_dwordx4 $1, $2, $3 offen nt lds",
                                "s,v,s,s",
                                has_side_effects=True,
                            )

            def read_f2_frag(stage, row, s):
                c = s * 4 + lg
                slot = row * CPR_A + swz_a(row, c)
                return fx.ptr_load(
                    buf_ptr + fx.Int64(stage * f2_stage_elems + slot * DMA_VEC_A),
                    result_type=fx.Vector.make_type(DMA_VEC_A, fx.BFloat16),
                )

            for j in range_constexpr(ST_F2):
                issue_f2(j)

            c512 = 512 // KC
            accs = [[acc_init] * NF_W for _ in range_constexpr(MF_W)]
            totals = [[acc_init] * NF_W for _ in range_constexpr(MF_W)]

            for j in range_constexpr(CHUNKS):
                stage = j % ST_F2
                younger = min(CHUNKS, j + ST_F2) - 1 - j
                llvm.InlineAsmOp(
                    None,
                    [],
                    f"s_waitcnt vmcnt({younger * MIN_F2_INSTS})",
                    "",
                    has_side_effects=True,
                )
                if const_expr(NW_TOTAL > 1):
                    gpu.barrier()
                else:
                    rocdl.sched_barrier(0)
                for s in range_constexpr(STEPS):
                    a_fr = [
                        read_f2_frag(stage, wm_row0 + ln + mf * 16, s)
                        for mf in range_constexpr(MF_W)
                    ]
                    b_fr = [
                        read_f2_frag(stage, TA + wn_row0 + ln + nf * 16, s)
                        for nf in range_constexpr(NF_W)
                    ]
                    if const_expr(s == STEPS - 1 and j + ST_F2 < CHUNKS):
                        llvm.InlineAsmOp(
                            None, [], "s_waitcnt lgkmcnt(0)", "", has_side_effects=True
                        )
                        if const_expr(NW_TOTAL > 1):
                            gpu.barrier()
                        issue_f2(j + ST_F2)
                    rocdl.sched_barrier(0)
                    for mf in range_constexpr(MF_W):
                        for nf in range_constexpr(NF_W):
                            accs[mf][nf] = _mfma(b_fr[nf], a_fr[mf], accs[mf][nf])
                    rocdl.sched_barrier(0)
                if const_expr((j + 1) % c512 == 0):
                    for mf in range_constexpr(MF_W):
                        for nf in range_constexpr(NF_W):
                            totals[mf][nf] = fx.as_ir_value(
                                fx.Vector(totals[mf][nf]) + fx.Vector(accs[mf][nf])
                            )
                            accs[mf][nf] = acc_init

            for mf in range_constexpr(MF_W):
                for nf in range_constexpr(NF_W):
                    out_v = fx.Vector(totals[mf][nf]).to(fx.BFloat16)
                    row = fx.Int32(wm_row0 + mf * 16 + ln)
                    col = n0_2 + fx.Int32(wn_row0 + nf * 16 + lg * 4)
                    c_off = row * fx.Int32(fused_n2) + col
                    buffer_ops.buffer_store(
                        out_v, c2_rsrc, c_off, mask=(col < fx.Int32(fused_n2))
                    )

        if const_expr(fused_n2 > 0):
            is_f2 = bid_i32 >= fx.Int32(N_BLOCKS)
            if is_f2:
                run_bf16_f2()
            else:
                run_mx8_hot()
        else:
            run_mx8_hot()

    @flyc.jit
    def launch(
        C1: fx.Pointer,
        A: fx.Pointer,
        B1: fx.Pointer,
        S1: fx.Pointer,
        C2: fx.Pointer,
        B2: fx.Pointer,
        m: fx.Int32,
        gy: fx.Int32,
        stream: fx.Stream,
    ):
        kernel._func.__name__ = KERNEL_NAME
        kernel(C1, A, B1, S1, C2, B2, m).launch(
            grid=(TOTAL_BLOCKS, gy, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    launch.compile_hints = {
        "llvm_options": {
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        },
    }
    return launch


# ---------------------------------------------------------------------------
# Kernel 3: Exact Stream-K + LSU=4 MXFP8 MFMA GEMM (+ fused BF16 decay 6x512)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=64)
def compile_mx8_sk_lsu4_wide_gemm(
    n: int,
    k: int,
    block_m: int,
    block_n: int,
    block_k: int,
    stages: int,
    du: int,
    n_dp: int,
    fused_n2: int = 96,
):
    """Exact Stream-K + LSU=4 in-WG MXFP8 GEMM matching flydsl_exact_bf16."""
    assert block_m % 16 == 0 and block_n % 16 == 0 and n % block_n == 0
    assert k % du == 0 and (du // 4) % block_k == 0
    assert block_k in (64, 128)
    assert fused_n2 == 96 and k == 3072 and 512 % block_k == 0

    TA, TN, KC = block_m, block_n, block_k
    K_WAVES = 4
    BLOCK_THREADS = K_WAVES * WAVE_SIZE
    MF = TA // 16
    NF = TN // 16
    N_BLOCKS = n // TN
    N_BLOCKS2 = (fused_n2 + TN - 1) // TN
    TOTAL_BLOCKS = N_BLOCKS + N_BLOCKS2
    S_ROW_BYTES = k // MX_BLOCK  # 96

    NUM_DU = k // du
    per_group, rem = divmod((N_BLOCKS - n_dp) * NUM_DU, n_dp)
    assert per_group >= NUM_DU
    first = rem * (per_group + 1)
    su_mask = (1 << (NUM_DU.bit_length() - 1)) - 1
    STEP_W = du // 4
    CHUNKS_PER_DU = STEP_W // KC
    CHUNKS = NUM_DU * CHUNKS_PER_DU

    CPR_A = KC // DMA_VEC_A
    ROWS_PER_INST_A = WAVE_SIZE // CPR_A
    assert TA % ROWS_PER_INST_A == 0
    A_INSTS = TA // ROWS_PER_INST_A

    CPR_B = KC // DMA_VEC_B
    ROWS_PER_INST_B = WAVE_SIZE // CPR_B
    assert TN % ROWS_PER_INST_B == 0
    B_INSTS = TN // ROWS_PER_INST_B

    IPC_HOT = A_INSTS + B_INSTS
    STEPS = KC // MFMA_K
    A_STAGE_BYTES = TA * KC * 2
    B_STAGE_BYTES = TN * KC * 1
    # Align stage stride to 4096 B so every per-wave LDS stage emits single
    # 8-byte ds_read_b64 (never split ds_read2_b32) with clean power-of-2 offsets.
    STAGE_BYTES = ((A_STAGE_BYTES + B_STAGE_BYTES + 4095) // 4096) * 4096

    S_TOTAL_BYTES = TN * S_ROW_BYTES
    S_INSTS = (S_TOTAL_BYTES + 1023) // 1024
    S_LDS_ALLOC = S_INSTS * 1024
    S_PER_W = (S_INSTS + K_WAVES - 1) // K_WAVES

    max_lds_st = max(1, (LDS_LIMIT_BYTES - S_LDS_ALLOC) // (K_WAVES * STAGE_BYTES))
    max_vmcnt_st = max(1, (63 - S_PER_W) // max(1, IPC_HOT) + 1)
    ST = min(stages, CHUNKS, max_lds_st, max_vmcnt_st)
    assert S_PER_W + (ST - 1) * IPC_HOT <= 63

    WAVE_RING_BYTES = ST * STAGE_BYTES
    S_LDS_OFF = K_WAVES * WAVE_RING_BYTES
    RING_AND_S_BYTES = S_LDS_OFF + S_LDS_ALLOC

    RED_SLOT_F32 = MF * NF * WAVE_SIZE * 4
    RED_TOTAL_BYTES = 2 * K_WAVES * RED_SLOT_F32 * 4

    # BF16 decay/beta 6x512 uses ST_F2=1 to keep LDS footprint compact
    F2_STAGE_ELEMS = (TA + TN) * KC
    F2_STAGE_BYTES = F2_STAGE_ELEMS * 2
    F2_RING_BYTES = K_WAVES * F2_STAGE_BYTES
    IPC_F2 = (TA + TN) // ROWS_PER_INST_A

    LDS_BYTES = max(RING_AND_S_BYTES, RED_TOTAL_BYTES, F2_RING_BYTES)
    assert LDS_BYTES <= LDS_LIMIT_BYTES, f"LDS overflow: {LDS_BYTES} B"
    LDS_ELEMS_BF16 = LDS_BYTES // 2

    ST_F2 = min(ST, 512 // KC, max(1, LDS_BYTES // F2_RING_BYTES))
    WAVE_RING_F2_ELEMS = ST_F2 * F2_STAGE_ELEMS

    EPI_SLOTS = MF * (TN // 4) * 16
    ROW_GROUP_A = max(1, 16 // CPR_A)
    ROW_GROUP_B = max(1, 8 // CPR_B)
    XCD = (
        GFX950_NUM_XCDS
        if (N_BLOCKS >= GFX950_NUM_XCDS and N_BLOCKS % GFX950_NUM_XCDS == 0)
        else 0
    )

    def swz_a(r, c):
        return c ^ ((r // ROW_GROUP_A) % CPR_A)

    def swz_b(r, c16):
        return c16 ^ ((r // ROW_GROUP_B) % CPR_B)

    @fx.struct
    class Mx8SkLsu4Smem:
        buf: fx.Array[fx.BFloat16, LDS_ELEMS_BF16, 16]

    KERNEL_NAME = (
        f"mx8_sklsu4_n{n}_f{fused_n2}_k{k}_du{du}_t{TA}x{TN}x{KC}x{ST}"
    )

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def kernel(
        C1: fx.Pointer,
        A: fx.Pointer,
        B1: fx.Pointer,
        S1: fx.Pointer,
        C2: fx.Pointer,
        B2: fx.Pointer,
        m: fx.Int32,
    ):
        acc_init = fx.Vector.filled(4, 0.0, fx.Float32)

        lds = fx.SharedAllocator().allocate(Mx8SkLsu4Smem).peek()
        buf_ptr = lds.buf.ptr
        buf_i32_ptr = fx.recast_iter(fx.Int32, buf_ptr)
        buf_i16_ptr = fx.recast_iter(fx.Int16, buf_ptr)
        red_ptr = fx.recast_iter(fx.Float32, buf_ptr)
        buf_i64 = fx.Int64(fx.ptrtoint(buf_ptr))
        lds_base = create_llvm_ptr(buf_i64, fx.AddressSpace.Shared)

        tid = fx.Index(fx.thread_idx.x)
        wid = tid // WAVE_SIZE
        wid_i32 = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(wid).ir_value()))
        lane = tid % WAVE_SIZE
        ln = lane % 16
        lg = lane // 16

        bid = fx.Index(fx.block_idx.x)
        bid_i32 = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(bid).ir_value()))
        is_f2 = bid_i32 >= fx.Int32(N_BLOCKS)

        a_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(ptrtoint(A)), num_records_bytes=fx.Int64(m) * (k * 2)
        )

        def run_hot_sk():
            if const_expr(XCD > 0):
                tile_n = (bid_i32 % fx.Int32(XCD)) * fx.Int32(
                    N_BLOCKS // XCD
                ) + bid_i32 // fx.Int32(XCD)
            else:
                tile_n = bid_i32
            tile_n = fx.Int32(rocdl.readfirstlane(T.i32, tile_n.ir_value()))
            n0_i32 = fx.Int32(
                rocdl.readfirstlane(T.i32, (tile_n * fx.Int32(TN)).ir_value())
            )

            # Exact Stream-K split formula matching flydsl_exact_bf16
            start = (tile_n - fx.Int32(n_dp)) * fx.Int32(NUM_DU)
            long_cut = fx.Int32(per_group + 1) - start % fx.Int32(per_group + 1)
            short_cut = fx.Int32(per_group) - (start - fx.Int32(first)) % fx.Int32(
                per_group
            )
            cut_val = (start < fx.Int32(first)).select(long_cut, short_cut)
            is_split = (start >= fx.Int32(0)) & (cut_val < fx.Int32(NUM_DU))
            stag_val = tile_n & fx.Int32(su_mask)

            b_rsrc = buffer_ops.create_buffer_resource_from_addr(
                fx.Int64(ptrtoint(B1)) + fx.Int64(n0_i32) * k,
                num_records_bytes=fx.Int64(TN * k),
            )
            s_rsrc = buffer_ops.create_buffer_resource_from_addr(
                fx.Int64(ptrtoint(S1)) + fx.Int64(n0_i32) * S_ROW_BYTES,
                num_records_bytes=fx.Int64(TN * S_ROW_BYTES),
            )
            c_rsrc = buffer_ops.create_buffer_resource_from_addr(
                fx.Int64(ptrtoint(C1)),
                num_records_bytes=fx.Int64(m) * (n * 2),
            )

            wave_off = rocdl.readfirstlane(
                T.i64, fx.Int64(wid * WAVE_RING_BYTES).ir_value()
            )
            wave_lds = buffer_ops.get_element_ptr(lds_base, wave_off)

            a_vofs = []
            for i in range_constexpr(A_INSTS):
                p = lane + i * WAVE_SIZE
                r = p // CPR_A
                c = swz_a(r, p % CPR_A)
                a_vofs.append(fx.Int32((r * k + c * DMA_VEC_A) * 2))

            b_vofs = []
            for i in range_constexpr(B_INSTS):
                p = lane + i * WAVE_SIZE
                r = p // CPR_B
                c16 = swz_b(r, p % CPR_B)
                b_vofs.append(fx.Int32(r * k + c16 * DMA_VEC_B))

            # Prologue: DMA all TN * S_ROW_BYTES scales into shared LDS at S_LDS_OFF
            s_zero_soff = fx.Int32(0).ir_value()
            for si in range_constexpr(S_PER_W):
                inst = wid + si * K_WAVES
                s_vof = fx.Int32(lane * 16 + inst * (WAVE_SIZE * 16))
                s_lds_off = rocdl.readfirstlane(
                    T.i64, fx.Int64(S_LDS_OFF + inst * (WAVE_SIZE * 16)).ir_value()
                )
                if const_expr((si + 1) * K_WAVES <= S_INSTS):
                    llvm.InlineAsmOp(
                        None,
                        [
                            buffer_ops.get_element_ptr(lds_base, s_lds_off),
                            s_vof.ir_value(),
                            s_rsrc,
                            s_zero_soff,
                        ],
                        "s_mov_b32 m0, $0\n\t"
                        "buffer_load_dwordx4 $1, $2, $3 offen nt lds",
                        "s,v,s,s",
                        has_side_effects=True,
                    )
                else:
                    if inst < S_INSTS:
                        llvm.InlineAsmOp(
                            None,
                            [
                                buffer_ops.get_element_ptr(lds_base, s_lds_off),
                                s_vof.ir_value(),
                                s_rsrc,
                                s_zero_soff,
                            ],
                            "s_mov_b32 m0, $0\n\t"
                            "buffer_load_dwordx4 $1, $2, $3 offen nt lds",
                            "s,v,s,s",
                            has_side_effects=True,
                        )

            chunk_soff_a = []
            chunk_soff_b = []
            chunk_s_blk0 = []
            for d_i in range_constexpr(NUM_DU):
                du_unsplit = (stag_val + fx.Int32(d_i)) % fx.Int32(NUM_DU)
                du_idx = is_split.select(fx.Int32(d_i), du_unsplit)
                for c_i in range_constexpr(CHUNKS_PER_DU):
                    k_chunk = (
                        du_idx * fx.Int32(du)
                        + wid_i32 * fx.Int32(STEP_W)
                        + fx.Int32(c_i * KC)
                    )
                    k_chunk = fx.Int32(rocdl.readfirstlane(T.i32, k_chunk.ir_value()))
                    chunk_soff_a.append(
                        fx.Int32(
                            rocdl.readfirstlane(
                                T.i32, (k_chunk * fx.Int32(2)).ir_value()
                            )
                        )
                    )
                    chunk_soff_b.append(k_chunk)
                    chunk_s_blk0.append(
                        fx.Int32(
                            rocdl.readfirstlane(
                                T.i32, (k_chunk >> fx.Int32(5)).ir_value()
                            )
                        )
                    )

            def run_dma(stage, soff_a, soff_b):
                stage_byte = stage * STAGE_BYTES
                for i in range_constexpr(A_INSTS):
                    lds_p = buffer_ops.get_element_ptr(
                        wave_lds,
                        static_byte_offset=stage_byte + i * WAVE_SIZE * 16,
                    )
                    llvm.InlineAsmOp(
                        None,
                        [lds_p, a_vofs[i].ir_value(), a_rsrc, soff_a.ir_value()],
                        "s_mov_b32 m0, $0\n\t"
                        "buffer_load_dwordx4 $1, $2, $3 offen lds",
                        "s,v,s,s",
                        has_side_effects=True,
                    )
                for i in range_constexpr(B_INSTS):
                    lds_p = buffer_ops.get_element_ptr(
                        wave_lds,
                        static_byte_offset=stage_byte
                        + A_STAGE_BYTES
                        + i * WAVE_SIZE * 16,
                    )
                    llvm.InlineAsmOp(
                        None,
                        [lds_p, b_vofs[i].ir_value(), b_rsrc, soff_b.ir_value()],
                        "s_mov_b32 m0, $0\n\t"
                        "buffer_load_dwordx4 $1, $2, $3 offen nt lds",
                        "s,v,s,s",
                        has_side_effects=True,
                    )

            def read_a_frag(stage, row, s):
                c = s * 4 + lg
                slot = row * CPR_A + swz_a(row, c)
                return fx.ptr_load(
                    buf_ptr
                    + fx.Int64(
                        (wid * WAVE_RING_BYTES + stage * STAGE_BYTES) // 2
                        + slot * DMA_VEC_A
                    ),
                    result_type=fx.Vector.make_type(DMA_VEC_A, fx.BFloat16),
                )

            def read_b_fp8(stage, row_b, s):
                c16 = s * 2 + (lg // 2)
                half = lg % 2
                slot16 = row_b * CPR_B + swz_b(row_b, c16)
                dw_off = (
                    (wid * WAVE_RING_BYTES + stage * STAGE_BYTES + A_STAGE_BYTES) // 4
                    + slot16 * 4
                    + half * 2
                )
                return fx.ptr_load(
                    buf_i32_ptr + fx.Int64(dw_off),
                    result_type=fx.Vector.make_type(2, fx.Int32),
                )

            def read_s_packed(row_b, s_blk0):
                if const_expr(KC == 128):
                    dw_idx = (
                        fx.Int64(S_LDS_OFF // 4)
                        + fx.Int64(row_b * (S_ROW_BYTES // 4))
                        + fx.Int64(s_blk0 >> fx.Int32(2))
                    )
                    return fx.ptr_load(buf_i32_ptr + dw_idx, result_type=T.i32)
                else:
                    hw_idx = (
                        fx.Int64(S_LDS_OFF // 2)
                        + fx.Int64(row_b * (S_ROW_BYTES // 2))
                        + fx.Int64(s_blk0 >> fx.Int32(1))
                    )
                    val_i16 = fx.ptr_load(buf_i16_ptr + hw_idx, result_type=T.i16)
                    return std_arith.ExtUIOp(T.i32, fx.as_ir_value(val_i16)).result

            for j in range_constexpr(ST):
                run_dma(j % ST, chunk_soff_a[j], chunk_soff_b[j])
            rocdl.sched_barrier(0)

            accs = [[acc_init] * NF for _ in range_constexpr(MF)]
            p0 = [[acc_init] * NF for _ in range_constexpr(MF)]

            for j in range_constexpr(CHUNKS):
                stg = j % ST
                yng = min(CHUNKS, j + ST) - 1 - j
                llvm.InlineAsmOp(
                    None,
                    [],
                    f"s_waitcnt vmcnt({yng * IPC_HOT})",
                    "",
                    has_side_effects=True,
                )
                if const_expr(j == 0):
                    # Ensure all waves' S prologue DMAs are visible in LDS
                    gpu.barrier()
                else:
                    rocdl.sched_barrier(0)

                s_words = [
                    read_s_packed(ln + nf * 16, chunk_s_blk0[j])
                    for nf in range_constexpr(NF)
                ]

                for s in range_constexpr(STEPS):
                    a_fr = [
                        read_a_frag(stg, ln + mf * 16, s) for mf in range_constexpr(MF)
                    ]
                    b_q = [
                        read_b_fp8(stg, ln + nf * 16, s) for nf in range_constexpr(NF)
                    ]
                    if const_expr(s == STEPS - 1 and j + ST < CHUNKS):
                        llvm.InlineAsmOp(
                            None, [], "s_waitcnt lgkmcnt(0)", "", has_side_effects=True
                        )
                        run_dma(stg, chunk_soff_a[j + ST], chunk_soff_b[j + ST])
                    rocdl.sched_barrier(0)
                    s_off_i32 = fx.Int32(s * 8).ir_value()
                    for nf in range_constexpr(NF):
                        sc_f32 = _e8m0_from_packed_i32(s_words[nf], s_off_i32)
                        b_fr = _cvt_fp8x8_to_bf16x8(b_q[nf], sc_f32)
                        for mf in range_constexpr(MF):
                            accs[mf][nf] = _mfma(b_fr, a_fr[mf], accs[mf][nf])
                    rocdl.sched_barrier(0)

                if const_expr((j + 1) % CHUNKS_PER_DU == 0 and (j + 1) < CHUNKS):
                    du_done = (j + 1) // CHUNKS_PER_DU
                    do_cut = is_split & (cut_val == fx.Int32(du_done))
                    for mf in range_constexpr(MF):
                        for nf in range_constexpr(NF):
                            p0[mf][nf] = fx.as_ir_value(
                                do_cut.select(
                                    fx.Vector(accs[mf][nf]), fx.Vector(p0[mf][nf])
                                )
                            )
                            accs[mf][nf] = fx.as_ir_value(
                                do_cut.select(
                                    fx.Vector(acc_init), fx.Vector(accs[mf][nf])
                                )
                            )

            gpu.barrier()
            for mf in range_constexpr(MF):
                for nf in range_constexpr(NF):
                    out_p0 = is_split.select(
                        fx.Vector(p0[mf][nf]), fx.Vector(accs[mf][nf])
                    )
                    fx.ptr_store(
                        fx.as_ir_value(out_p0),
                        red_ptr
                        + fx.Int64(
                            wid * RED_SLOT_F32 + (mf * NF + nf) * 256 + lane * 4
                        ),
                    )
                    fx.ptr_store(
                        accs[mf][nf],
                        red_ptr
                        + fx.Int64(
                            (4 + wid) * RED_SLOT_F32 + (mf * NF + nf) * 256 + lane * 4
                        ),
                    )
            gpu.barrier()

            for base in range_constexpr(0, EPI_SLOTS, BLOCK_THREADS):
                sl = tid + base
                mf_s = sl // ((TN // 4) * 16)
                rem = sl % ((TN // 4) * 16)
                cg = rem // 16
                rr = rem % 16

                def red_sk(mf_s, cg, rr):
                    src = (mf_s * NF + cg // 4) * 256 + ((cg % 4) * 16 + rr) * 4
                    s0 = fx.Vector.filled(4, 0.0, fx.Float32)
                    s1 = fx.Vector.filled(4, 0.0, fx.Float32)
                    for w in range_constexpr(4):
                        v0 = fx.ptr_load(
                            red_ptr + fx.Int64(w * RED_SLOT_F32 + src),
                            result_type=fx.Vector.make_type(4, fx.Float32),
                        )
                        v1 = fx.ptr_load(
                            red_ptr + fx.Int64((4 + w) * RED_SLOT_F32 + src),
                            result_type=fx.Vector.make_type(4, fx.Float32),
                        )
                        s0 = v0 if const_expr(w == 0) else s0 + v0
                        s1 = v1 if const_expr(w == 0) else s1 + v1
                    tot = is_split.select(s0 + s1, s0)
                    out_v = tot.to(fx.BFloat16)
                    col = n0_i32 + fx.Int32(cg * 4)
                    c_off = fx.Int32(mf_s * 16 + rr) * fx.Int32(n) + col
                    buffer_ops.buffer_store(out_v, c_rsrc, c_off)

                if const_expr(base + BLOCK_THREADS <= EPI_SLOTS):
                    red_sk(mf_s, cg, rr)
                else:
                    if sl < EPI_SLOTS:
                        red_sk(mf_s, cg, rr)

        def run_bf16_f2():
            # Exact wvSplitKrc 6x512 BF16 decay/beta path matching flydsl_exact_bf16
            n0_2 = (bid_i32 - fx.Int32(N_BLOCKS)) * fx.Int32(TN)
            n0_2 = fx.Int32(rocdl.readfirstlane(T.i32, n0_2.ir_value()))
            rn2 = fx.Int32(fused_n2) - n0_2
            rn2 = (rn2 < fx.Int32(0)).select(fx.Int32(0), rn2)
            rn2 = (rn2 > fx.Int32(TN)).select(fx.Int32(TN), rn2)
            rem_n2 = fx.Int32(rocdl.readfirstlane(T.i32, rn2.ir_value()))

            b2_rsrc = buffer_ops.create_buffer_resource_from_addr(
                fx.Int64(ptrtoint(B2)) + fx.Int64(n0_2) * (k * 2),
                num_records_bytes=fx.Int64(rem_n2) * (k * 2),
            )
            c2_rsrc = buffer_ops.create_buffer_resource_from_addr(
                fx.Int64(ptrtoint(C2)),
                num_records_bytes=fx.Int64(m) * (fused_n2 * 2),
            )

            wave_off_f2 = rocdl.readfirstlane(
                T.i64, fx.Int64(wid * WAVE_RING_F2_ELEMS * 2).ir_value()
            )
            wave_lds_f2 = buffer_ops.get_element_ptr(lds_base, wave_off_f2)

            vofs_f2 = []
            for i in range_constexpr(IPC_F2):
                p = lane + i * WAVE_SIZE
                r = p // CPR_A
                c = swz_a(r, p % CPR_A)
                if const_expr(i < A_INSTS):
                    g = (r * k + c * DMA_VEC_A) * 2
                else:
                    g = ((r - TA) * k + c * DMA_VEC_A) * 2
                vofs_f2.append(fx.Int32(g))

            def run_dma_f2(stage, soff_i32):
                for i in range_constexpr(IPC_F2):
                    lds_p = buffer_ops.get_element_ptr(
                        wave_lds_f2,
                        static_byte_offset=stage * F2_STAGE_BYTES + i * WAVE_SIZE * 16,
                    )
                    rsrc = a_rsrc if const_expr(i < A_INSTS) else b2_rsrc
                    cpol = "" if const_expr(i < A_INSTS) else " nt"
                    llvm.InlineAsmOp(
                        None,
                        [lds_p, vofs_f2[i].ir_value(), rsrc, soff_i32.ir_value()],
                        "s_mov_b32 m0, $0\n\t"
                        "buffer_load_dwordx4 $1, $2, $3 offen" + cpol + " lds",
                        "s,v,s,s",
                        has_side_effects=True,
                    )

            def read_f2(stage, row, s):
                c = s * 4 + lg
                slot = row * CPR_A + swz_a(row, c)
                return fx.ptr_load(
                    buf_ptr
                    + fx.Int64(
                        wid * WAVE_RING_F2_ELEMS
                        + stage * F2_STAGE_ELEMS
                        + slot * DMA_VEC_A
                    ),
                    result_type=fx.Vector.make_type(DMA_VEC_A, fx.BFloat16),
                )

            c512 = 512 // KC
            p0_f2 = [[acc_init] * NF for _ in range_constexpr(MF)]
            p1_f2 = [[acc_init] * NF for _ in range_constexpr(MF)]
            soffs1 = [
                fx.Int32(
                    rocdl.readfirstlane(
                        T.i32,
                        (
                            (wid_i32 * fx.Int32(512) + fx.Int32(j * KC)) * fx.Int32(2)
                        ).ir_value(),
                    )
                )
                for j in range_constexpr(c512)
            ]
            for j in range_constexpr(ST_F2):
                run_dma_f2(j % ST_F2, soffs1[j])
            rocdl.sched_barrier(0)
            for j in range_constexpr(c512):
                stg = j % ST_F2
                yng = min(c512, j + ST_F2) - 1 - j
                llvm.InlineAsmOp(
                    None,
                    [],
                    f"s_waitcnt vmcnt({yng * IPC_F2})",
                    "",
                    has_side_effects=True,
                )
                rocdl.sched_barrier(0)
                for s in range_constexpr(STEPS):
                    a_fr = [read_f2(stg, ln + mf * 16, s) for mf in range_constexpr(MF)]
                    b_fr = [
                        read_f2(stg, ln + (TA + nf * 16), s)
                        for nf in range_constexpr(NF)
                    ]
                    if const_expr(s == STEPS - 1 and j + ST_F2 < c512):
                        llvm.InlineAsmOp(
                            None, [], "s_waitcnt lgkmcnt(0)", "", has_side_effects=True
                        )
                        run_dma_f2(stg, soffs1[j + ST_F2])
                    rocdl.sched_barrier(0)
                    for mf in range_constexpr(MF):
                        for nf in range_constexpr(NF):
                            p0_f2[mf][nf] = _mfma(b_fr[nf], a_fr[mf], p0_f2[mf][nf])
                    rocdl.sched_barrier(0)

            sh2 = fx.Int32(
                rocdl.readfirstlane(
                    T.i32,
                    (
                        (wid_i32 < fx.Int32(2)).select(
                            wid_i32 + fx.Int32(4), fx.Int32(4)
                        )
                    ).ir_value(),
                )
            )
            soffs2 = [
                fx.Int32(
                    rocdl.readfirstlane(
                        T.i32,
                        (
                            (sh2 * fx.Int32(512) + fx.Int32(j * KC)) * fx.Int32(2)
                        ).ir_value(),
                    )
                )
                for j in range_constexpr(c512)
            ]
            for j in range_constexpr(ST_F2):
                run_dma_f2(j % ST_F2, soffs2[j])
            rocdl.sched_barrier(0)
            for j in range_constexpr(c512):
                stg = j % ST_F2
                yng = min(c512, j + ST_F2) - 1 - j
                llvm.InlineAsmOp(
                    None,
                    [],
                    f"s_waitcnt vmcnt({yng * IPC_F2})",
                    "",
                    has_side_effects=True,
                )
                rocdl.sched_barrier(0)
                for s in range_constexpr(STEPS):
                    a_fr = [read_f2(stg, ln + mf * 16, s) for mf in range_constexpr(MF)]
                    b_fr = [
                        read_f2(stg, ln + (TA + nf * 16), s)
                        for nf in range_constexpr(NF)
                    ]
                    if const_expr(s == STEPS - 1 and j + ST_F2 < c512):
                        llvm.InlineAsmOp(
                            None, [], "s_waitcnt lgkmcnt(0)", "", has_side_effects=True
                        )
                        run_dma_f2(stg, soffs2[j + ST_F2])
                    rocdl.sched_barrier(0)
                    for mf in range_constexpr(MF):
                        for nf in range_constexpr(NF):
                            p1_f2[mf][nf] = _mfma(b_fr[nf], a_fr[mf], p1_f2[mf][nf])
                    rocdl.sched_barrier(0)

            gpu.barrier()
            for mf in range_constexpr(MF):
                for nf in range_constexpr(NF):
                    fx.ptr_store(
                        p0_f2[mf][nf],
                        red_ptr
                        + fx.Int64(
                            wid * RED_SLOT_F32 + (mf * NF + nf) * 256 + lane * 4
                        ),
                    )
                    fx.ptr_store(
                        p1_f2[mf][nf],
                        red_ptr
                        + fx.Int64(
                            (4 + wid) * RED_SLOT_F32 + (mf * NF + nf) * 256 + lane * 4
                        ),
                    )
            gpu.barrier()
            for base in range_constexpr(0, EPI_SLOTS, BLOCK_THREADS):
                sl = tid + base
                mf_s = sl // ((TN // 4) * 16)
                rem = sl % ((TN // 4) * 16)
                cg = rem // 16
                rr = rem % 16

                def red6(mf_s, cg, rr):
                    src = (mf_s * NF + cg // 4) * 256 + ((cg % 4) * 16 + rr) * 4
                    tot = fx.Vector.filled(4, 0.0, fx.Float32)
                    for sw in range_constexpr(6):
                        v = fx.ptr_load(
                            red_ptr + fx.Int64(sw * RED_SLOT_F32 + src),
                            result_type=fx.Vector.make_type(4, fx.Float32),
                        )
                        tot = v if const_expr(sw == 0) else tot + v
                    out_v = tot.to(fx.BFloat16)
                    col = n0_2 + fx.Int32(cg * 4)
                    c_off = fx.Int32(mf_s * 16 + rr) * fx.Int32(fused_n2) + col
                    buffer_ops.buffer_store(
                        out_v, c2_rsrc, c_off, mask=(col < fx.Int32(fused_n2))
                    )

                if const_expr(base + BLOCK_THREADS <= EPI_SLOTS):
                    red6(mf_s, cg, rr)
                else:
                    if sl < EPI_SLOTS:
                        red6(mf_s, cg, rr)

        if is_f2:
            run_bf16_f2()
        else:
            run_hot_sk()

    @flyc.jit
    def launch(
        C1: fx.Pointer,
        A: fx.Pointer,
        B1: fx.Pointer,
        S1: fx.Pointer,
        C2: fx.Pointer,
        B2: fx.Pointer,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        kernel._func.__name__ = KERNEL_NAME
        kernel(C1, A, B1, S1, C2, B2, m).launch(
            grid=(TOTAL_BLOCKS, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    launch.compile_hints = {
        "llvm_options": {
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        },
    }
    return launch


# ---------------------------------------------------------------------------
# Validation & public entry points
# ---------------------------------------------------------------------------


def validate_packed(w: torch.Tensor, s: torch.Tensor) -> None:
    """Load-time check: finite E4M3FN bytes and valid E8M0 scales (no 255)."""
    wu = w.view(torch.uint8)
    if bool(((wu & 0x7F) == 0x7F).any()):
        raise ValueError("E4M3FN NaN code (0x7F/0xFF) in packed weight")
    if bool((s == 255).any()):
        raise ValueError("reserved E8M0 byte 255 in scales")


def _check_packed(w: torch.Tensor, s: torch.Tensor, n: int, k: int) -> None:
    if w.dtype not in (torch.uint8, torch.float8_e4m3fn) or tuple(w.shape) != (n, k):
        raise ValueError(f"packed MXFP8 weight must be [{n}, {k}] e4m3fn/uint8")
    if s.dtype != torch.uint8 or tuple(s.shape) != (n, k // MX_BLOCK):
        raise ValueError(f"E8M0 scale must be uint8 [{n}, {k // MX_BLOCK}]")
    if not (w.is_contiguous() and s.is_contiguous()):
        raise ValueError("packed MXFP8 weight and scale must be contiguous")


def _stream(t: torch.Tensor):
    if t.is_cuda:
        return fx.Stream(torch.cuda.current_stream(t.device))
    return fx.Stream(0)


# Fixed launch configs per shape for M=1..4 (never per M -> row invariant).
# Tuple: (ytile, n_waves, use_xcd, b_prefetch, b_cache_mod, a_prefetch)
WVSPLITK_CONFIGS = {
    (18432, 96): (5, 1, False, 1, 2, 1),  # GDP TP1: 3707 1-wave blocks, bit-exact
    (9216, 48): (4, 1, False, 1, 2, 1),  # GDP TP2: 2316 1-wave blocks, bit-exact
    (262144, 0): (8, 4, True, 2, 2, 1),  # Head TP1 (optional wvsplitk mode)
    (131072, 0): (8, 4, True, 2, 2, 1),  # Head TP2 (optional wvsplitk mode)
}

# Fixed sequential-K MFMA configs for Head (one fixed reduction order for all M,
# or optional wvsplitk for M=1..4 via HEAD_M14_MODE).
HEAD_M14_MODE = "coop"  # "coop" (1 fixed order for M=1..128) or "wvsplitk"


def mx8_gdp_input(
    x: torch.Tensor,
    w: torch.Tensor,
    s: torch.Tensor,
    decay: torch.Tensor,
    *,
    config_override: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GDP input pair in one launch: packed MXFP8 wqkv_gate + BF16 w_decay_beta."""
    m, k = x.shape
    n, d = w.shape[0], decay.shape[0]
    if (n, d, k) not in GDP_SHAPES:
        raise ValueError(f"unqualified GDP shape {(n, d, k)}")
    if x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("x must be contiguous BF16 [M, 3072]")
    if decay.dtype != torch.bfloat16 or not decay.is_contiguous():
        raise ValueError("decay/beta weight must be contiguous BF16")
    _check_packed(w, s, n, k)

    wu = w.view(torch.uint8)
    out = x.new_empty((m, n))
    gate = x.new_empty((m, d))
    st = _stream(x)

    if config_override is not None:
        kind = config_override["kind"]
        if kind == "wvsplitk":
            exe = compile_mx8_wvsplitk_gemm(
                m, n, k, config_override["ytile"], config_override["n_waves"], d, False,
                use_xcd=config_override.get("use_xcd", True),
                b_prefetch=config_override.get("b_prefetch", 2),
                b_cache_mod=config_override.get("b_cache_mod", 2),
                a_prefetch=config_override.get("a_prefetch", 1),
            )
            _run_compiled(
                exe, ptr_arg(out), ptr_arg(x), ptr_arg(wu), ptr_arg(s),
                ptr_arg(gate), ptr_arg(decay), st,
            )
            return out, gate
        if kind == "sk_lsu4":
            exe = compile_mx8_sk_lsu4_wide_gemm(
                n, k, config_override["bm"], config_override["bn"],
                config_override["bk"], config_override["st"],
                config_override["du"], config_override["n_dp"], d,
            )
            _run_compiled(
                exe, ptr_arg(out), ptr_arg(x), ptr_arg(wu), ptr_arg(s),
                ptr_arg(gate), ptr_arg(decay), m, st,
            )
            return out, gate
        bm = config_override["bm"]
        exe = compile_mx8_coop_wide_gemm(
            n, k, bm, config_override["bn"], config_override["bk"],
            config_override["st"], config_override["mw"], config_override["nw"],
            config_override.get("mode", "seq"),
            config_override.get("smt", 0), config_override.get("sdu", 0),
            config_override.get("smask", 0), d, False,
            use_xcd=config_override.get("use_xcd", True),
            lds_prefetch=config_override.get("lds_prefetch", False),
        )
        gy = (m + bm - 1) // bm
        _run_compiled(
            exe, ptr_arg(out), ptr_arg(x), ptr_arg(wu), ptr_arg(s),
            ptr_arg(gate), ptr_arg(decay), m, gy, st,
        )
        return out, gate

    # M = 1..4: fixed per-shape wvSplitK config -> bit-exact to ops.wvSplitK / try_gdp
    if 1 <= m <= 4:
        yt, nw, use_xcd, b_pref, b_cmod, a_pref = WVSPLITK_CONFIGS[(n, d)]
        exe = compile_mx8_wvsplitk_gemm(
            m, n, k, yt, nw, d, False,
            use_xcd=use_xcd,
            b_prefetch=b_pref,
            b_cache_mod=b_cmod,
            a_prefetch=a_pref,
        )
        _run_compiled(
            exe, ptr_arg(out), ptr_arg(x), ptr_arg(wu), ptr_arg(s),
            ptr_arg(gate), ptr_arg(decay), st,
        )
        return out, gate

    # TP1 exact-match widths covered by flydsl_exact_bf16.try_gdp
    if d == 96:
        if m == 16:  # exact hipBLASLt 18675
            exe = compile_mx8_sk_lsu4_wide_gemm(n, k, 16, 16, 128, 2, 1024, 461, d)
            _run_compiled(
                exe, ptr_arg(out), ptr_arg(x), ptr_arg(wu), ptr_arg(s),
                ptr_arg(gate), ptr_arg(decay), m, st,
            )
            return out, gate
        if m in (24, 32):  # exact hipBLASLt 18653
            exe = compile_mx8_coop_wide_gemm(
                n, k, 32, 96, 128, 3, 2, 2, "staggeru", 96, 256, 7, d, False,
                lds_prefetch=True,
            )
            _run_compiled(
                exe, ptr_arg(out), ptr_arg(x), ptr_arg(wu), ptr_arg(s),
                ptr_arg(gate), ptr_arg(decay), m, 1, st,
            )
            return out, gate
        if m == 48:  # exact hipBLASLt 18689
            exe = compile_mx8_sk_lsu4_wide_gemm(n, k, 48, 32, 64, 2, 512, 230, d)
            _run_compiled(
                exe, ptr_arg(out), ptr_arg(x), ptr_arg(wu), ptr_arg(s),
                ptr_arg(gate), ptr_arg(decay), m, st,
            )
            return out, gate
        if m == 64:  # exact hipBLASLt 20872
            exe = compile_mx8_coop_wide_gemm(
                n, k, 64, 96, 128, 3, 1, 6, "seq", fused_n2=d, out_fp32=False,
                lds_prefetch=False,
            )
            _run_compiled(
                exe, ptr_arg(out), ptr_arg(x), ptr_arg(wu), ptr_arg(s),
                ptr_arg(gate), ptr_arg(decay), m, 1, st,
            )
            return out, gate
        # TP1 widths outside flydsl_exact_bf16.try_gdp (e.g. M=12, M=128):
        # fixed sequential-K MFMA order + exact BF16 6x512 decay
        if m <= 16:
            bm, bn, bk, stages, mw, nw = 16, 96, 128, 3, 1, 3
        elif m <= 64:
            bm, bn, bk, stages, mw, nw = 64, 96, 128, 3, 1, 6
        else:
            bm, bn, bk, stages, mw, nw = 128, 96, 128, 3, 2, 3
        exe = compile_mx8_coop_wide_gemm(
            n, k, bm, bn, bk, stages, mw, nw, "seq", fused_n2=d, out_fp32=False,
            lds_prefetch=False,
        )
        gy = (m + bm - 1) // bm
        _run_compiled(
            exe, ptr_arg(out), ptr_arg(x), ptr_arg(wu), ptr_arg(s),
            ptr_arg(gate), ptr_arg(decay), m, gy, st,
        )
        return out, gate

    # TP2 M > 4 (outside flydsl_exact_bf16.try_gdp): fixed sequential-K MFMA order
    if m <= 16:
        bm, bn, bk, stages, mw, nw = 16, 48, 128, 3, 1, 3
    elif m <= 32:
        bm, bn, bk, stages, mw, nw = 32, 64, 128, 3, 1, 4
    elif m <= 64:
        bm, bn, bk, stages, mw, nw = 64, 64, 128, 3, 1, 4
    else:
        bm, bn, bk, stages, mw, nw = 64, 96, 128, 3, 1, 6
    exe = compile_mx8_coop_wide_gemm(
        n, k, bm, bn, bk, stages, mw, nw, "seq", fused_n2=d, out_fp32=False,
        lds_prefetch=True,
    )
    gy = (m + bm - 1) // bm
    _run_compiled(
        exe, ptr_arg(out), ptr_arg(x), ptr_arg(wu), ptr_arg(s),
        ptr_arg(gate), ptr_arg(decay), m, gy, st,
    )
    return out, gate


def mx8_lm_head(
    x: torch.Tensor,
    w: torch.Tensor,
    s: torch.Tensor,
    *,
    config_override: dict | None = None,
) -> torch.Tensor:
    """Target head: packed MXFP8 weight, BF16 input, FP32 logits for every row."""
    m, k = x.shape
    n = w.shape[0]
    if (n, k) not in HEAD_SHAPES:
        raise ValueError(f"unqualified head shape {(n, k)}")
    if x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("x must be contiguous BF16 [M, 3072]")
    _check_packed(w, s, n, k)

    wu = w.view(torch.uint8)
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    st = _stream(x)

    if config_override is not None:
        kind = config_override["kind"]
        if kind == "wvsplitk":
            exe = compile_mx8_wvsplitk_gemm(
                m, n, k, config_override["ytile"], config_override["n_waves"], 0, True
            )
            _run_compiled(
                exe, ptr_arg(out), ptr_arg(x), ptr_arg(wu), ptr_arg(s),
                ptr_arg(out), ptr_arg(wu), st,
            )
            return out
        bm = config_override["bm"]
        exe = compile_mx8_coop_wide_gemm(
            n, k, bm, config_override["bn"], config_override["bk"],
            config_override["st"], config_override["mw"], config_override["nw"],
            "seq", fused_n2=0, out_fp32=True,
            use_xcd=config_override.get("use_xcd", True),
            lds_prefetch=config_override.get("lds_prefetch", False),
        )
        gy = (m + bm - 1) // bm
        _run_compiled(
            exe, ptr_arg(out), ptr_arg(x), ptr_arg(wu), ptr_arg(s),
            ptr_arg(out), ptr_arg(wu), m, gy, st,
        )
        return out

    if 1 <= m <= 4 and HEAD_M14_MODE == "wvsplitk":
        yt, nw, use_xcd, b_pref, b_cmod, a_pref = WVSPLITK_CONFIGS[(n, 0)]
        exe = compile_mx8_wvsplitk_gemm(
            m, n, k, yt, nw, 0, True,
            use_xcd=use_xcd,
            b_prefetch=b_pref,
            b_cache_mod=b_cmod,
            a_prefetch=a_pref,
        )
        _run_compiled(
            exe, ptr_arg(out), ptr_arg(x), ptr_arg(wu), ptr_arg(s),
            ptr_arg(out), ptr_arg(wu), st,
        )
        return out

    # Sequential-K MFMA FP32 head: one fixed reduction order per row across all M!
    use_xcd = True
    if m <= 16:
        if n == 262144:
            bm, bn, bk, stages, mw, nw = 16, 128, 128, 3, 1, 8
        else:
            bm, bn, bk, stages, mw, nw = 16, 64, 128, 3, 1, 4
    elif m <= 32:
        bm, bn, bk, stages, mw, nw = 32, 128, 128, 2, 1, 4
    elif m <= 64:
        if n == 262144:
            bm, bn, bk, stages, mw, nw = 64, 128, 128, 2, 1, 4
        else:
            bm, bn, bk, stages, mw, nw = 64, 128, 128, 2, 1, 8
    else:
        bm, bn, bk, stages, mw, nw = 128, 128, 128, 2, 2, 4
        use_xcd = False
    exe = compile_mx8_coop_wide_gemm(
        n, k, bm, bn, bk, stages, mw, nw, "seq", fused_n2=0, out_fp32=True,
        use_xcd=use_xcd,
        lds_prefetch=True,
    )
    gy = (m + bm - 1) // bm
    _run_compiled(
        exe, ptr_arg(out), ptr_arg(x), ptr_arg(wu), ptr_arg(s),
        ptr_arg(out), ptr_arg(wu), m, gy, st,
    )
    return out
