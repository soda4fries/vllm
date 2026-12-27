# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlyDSL MXFP8 W8A16 skinny GEMM for gfx950 (M <= 4), wvSplitK structure.

Same structure as ``flydsl_exact_bf16.compile_exact_wvsplitk_gemm``: a wave
owns ``ytile`` output rows, each lane streams 16 consecutive K per step, the
lane partial is a v_dot2_f32_bf16 chain in K order and the 64 lanes are
reduced with the same 6-step DPP tree. Only the weight load and decode
differ: one dwordx4 of E4M3 bytes per row and step, turned into exact BF16
pairs with the row's E8M0 scale (v_cvt_scalef32_pk_bf16_fp8). Optional fused
BF16 rows (GDP decay/beta) use the BF16 load in the same launch.

The per-row arithmetic does not depend on M, so a token's row has the same
bits at every M for a fixed (ytile, n_waves).
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    _run_compiled,
    ptr_arg,
)
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, ptrtoint, range_constexpr, rocdl
from flydsl.expr.typing import T

WAVE_SIZE = 64
K_STEP = WAVE_SIZE * 16
GFX950_NUM_XCDS = 8


def _pkfma2(acc, a, b):
    # (unused placeholder for an FP32 FMA variant)
    return _asm(T.f32, [a, b, acc], "v_dot2_f32_bf16 $0, $1, $2, $3", "=v,v,v,0")


def _asm(ret, args, text, cons, side=False):
    return llvm.InlineAsmOp(ret, args, text, cons, has_side_effects=side).result


@functools.lru_cache(maxsize=128)
def compile_mx8_wvsplitk(
    m_static: int,
    n1: int,
    k: int,
    ytile: int,
    n_waves: int,
    fused_n2: int = 0,
    out_fp32: bool = False,
    use_xcd: bool = True,
    depth: int = 1,
    dbg: str = "",
):
    """depth = K steps loaded ahead of use (1 = classic double buffering).
    dbg (profiling only, wrong results): "nos" skips scale loads, "nox" reuses
    the first x load for every step and row."""
    assert 1 <= m_static <= 4 and k % K_STEP == 0
    assert not (out_fp32 and fused_n2)
    TN = ytile * n_waves
    assert n1 % TN == 0 and fused_n2 % TN == 0
    N_BLOCKS1 = n1 // TN
    N_BLOCKS2 = fused_n2 // TN
    TOTAL_BLOCKS = N_BLOCKS1 + N_BLOCKS2
    BLOCK_THREADS = n_waves * WAVE_SIZE
    K_ITERS = k // K_STEP
    KS = k // 32  # scale bytes per row
    XCD = (
        GFX950_NUM_XCDS
        if use_xcd
        and "noxcd" not in dbg
        and N_BLOCKS1 >= GFX950_NUM_XCDS
        and N_BLOCKS1 % GFX950_NUM_XCDS == 0
        else 0
    )
    KERNEL_NAME = (
        f"mx8_wvsk_m{m_static}_n{n1}_f{fused_n2}_k{k}_yt{ytile}_w{n_waves}"
        f"{'_f32' if out_fp32 else ''}_d{depth}{dbg}"
    )

    def dot2(acc, a, b):
        if const_expr("dot2c" in dbg):
            return _asm(T.f32, [a, b, acc], "v_dot2c_f32_bf16 $0, $1, $2", "=v,v,v,0")
        if const_expr("pkfma" in dbg):
            return _pkfma2(acc, a, b)
        return _asm(T.f32, [a, b, acc], "v_dot2_f32_bf16 $0, $1, $2, $3", "=v,v,v,0")

    def cvt_lo(q, sc):
        return _asm(T.i32, [q, sc], "v_cvt_scalef32_pk_bf16_fp8 $0, $1, $2", "=v,v,v")

    def cvt_hi(q, sc):
        return _asm(
            T.i32,
            [q, sc],
            "v_cvt_scalef32_pk_bf16_fp8 $0, $1, $2 op_sel:[1,0,0]",
            "=v,v,v",
        )

    def or32(a, b):
        return _asm(T.i32, [a, b], "v_or_b32 $0, $1, $2", "=v,v,v")

    PKF = "pkfma" in dbg

    def cvtf_lo(q, sc):
        return _asm(
            T.vec(2, T.f32), [q, sc], "v_cvt_scalef32_pk_f32_fp8 $0, $1, $2", "=v,v,v"
        )

    def cvtf_hi(q, sc):
        return _asm(
            T.vec(2, T.f32),
            [q, sc],
            "v_cvt_scalef32_pk_f32_fp8 $0, $1, $2 op_sel:[1,0,0]",
            "=v,v,v",
        )

    def pkfma(acc, w, x):
        return _asm(
            T.vec(2, T.f32), [w, x, acc], "v_pk_fma_f32 $0, $1, $2, $3", "=v,v,v,0"
        )

    def e8m0(word, bitoff):
        # byte at bitoff -> 2^(byte-127) (byte 0 -> 2^-127, denormals on)
        return _asm(
            T.f32,
            [word, bitoff],
            "v_bfe_u32 $0, $1, $2, 8\n\tv_subrev_u32 $0, 127, $0\n\t"
            "v_ldexp_f32 $0, 1.0, $0",
            "=&v,v,v",
        )

    def dpp_reduce64(val_f32):
        return _asm(
            T.f32,
            [val_f32],
            (
                "v_mov_b32 $0, $1\n\ts_nop 1\n\t"
                "v_add_f32_dpp $0, $0, $0 row_shr:8 row_mask:0xf bank_mask:0xf "
                "bound_ctrl:1\n\ts_nop 1\n\t"
                "v_add_f32_dpp $0, $0, $0 row_shr:4 row_mask:0xf bank_mask:0xf "
                "bound_ctrl:1\n\ts_nop 1\n\t"
                "v_add_f32_dpp $0, $0, $0 row_shr:2 row_mask:0xf bank_mask:0xf "
                "bound_ctrl:1\n\ts_nop 1\n\t"
                "v_add_f32_dpp $0, $0, $0 row_shr:1 row_mask:0xf bank_mask:0xf "
                "bound_ctrl:1\n\ts_nop 1\n\t"
                "v_add_f32_dpp $0, $0, $0 row_bcast:15 row_mask:0xf bank_mask:0xf "
                "bound_ctrl:1\n\ts_nop 1\n\t"
                "v_add_f32_dpp $0, $0, $0 row_bcast:31 row_mask:0xf bank_mask:0xf "
                "bound_ctrl:1"
            ),
            "=&v,v",
            side=True,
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

        def rows(lane, col0, cur_n, c_base, A, W, S1, bf16):
            a_rsrcs = [
                buffer_ops.create_buffer_resource_from_addr(
                    fx.Int64(ptrtoint(A)) + fx.Int64(r * k * 2),
                    num_records_bytes=fx.Int64(k * 2),
                )
                for r in range_constexpr(m_static)
            ]
            wb = 2 * k if bf16 else k
            w_rsrcs = [
                buffer_ops.create_buffer_resource_from_addr(
                    fx.Int64(ptrtoint(W)) + fx.Int64(col0 + fx.Int32(y)) * wb,
                    num_records_bytes=fx.Int64(wb),
                )
                for y in range_constexpr(ytile)
            ]
            if const_expr(not bf16):
                s_rsrcs = [
                    buffer_ops.create_buffer_resource_from_addr(
                        fx.Int64(ptrtoint(S1)) + fx.Int64(col0 + fx.Int32(y)) * KS,
                        num_records_bytes=fx.Int64(KS),
                    )
                    for y in range_constexpr(ytile)
                ]
            esz = 4 if out_fp32 else 2
            c_rsrc = buffer_ops.create_buffer_resource_from_addr(
                c_base, num_records_bytes=fx.Int64(m_static) * fx.Int64(cur_n) * esz
            )
            zero_f = fx.Float32(0.0).ir_value()
            accs = [[zero_f] * ytile for _ in range_constexpr(m_static)]
            zero2 = fx.Vector.filled(2, 0.0, fx.Float32).ir_value()
            acc2 = [[zero2] * ytile for _ in range_constexpr(m_static)]
            q_off = lane * fx.Int32(4)  # i32 units: 16 E4M3 bytes per lane
            a_off = lane * fx.Int32(8)  # i32 units: 16 BF16 per lane
            s_word = lane // fx.Int32(8)
            s_bit = ((lane % fx.Int32(8)) // fx.Int32(2)) * fx.Int32(8)

            def ld4(rsrc, off, soff, cm):
                return buffer_ops.buffer_load(
                    rsrc,
                    off,
                    vec_width=4,
                    dtype=fx.Int32,
                    cache_modifier=cm,
                    soffset_bytes=soff,
                )

            def load_step(ki):
                if const_expr(bf16):
                    q = [
                        [
                            ld4(w_rsrcs[y], a_off + fx.Int32(4 * h), ki * K_STEP * 2, 2)
                            for h in range_constexpr(2)
                        ]
                        for y in range_constexpr(ytile)
                    ]
                    s = []
                else:
                    q = [
                        ld4(w_rsrcs[y], q_off, ki * K_STEP, 2)
                        for y in range_constexpr(ytile)
                    ]
                    s = [
                        buffer_ops.buffer_load(
                            s_rsrcs[y],
                            s_word,
                            vec_width=1,
                            dtype=fx.Int32,
                            cache_modifier=2,
                            soffset_bytes=ki * (K_STEP // 32),
                        )
                        for y in range_constexpr(ytile)
                    ]
                a = [
                    [
                        ld4(a_rsrcs[r], a_off + fx.Int32(4 * h), ki * K_STEP * 2, 0)
                        for h in range_constexpr(2)
                    ]
                    for r in range_constexpr(m_static)
                ]
                return q, s, a

            steps = [load_step(ki) for ki in range_constexpr(min(depth, K_ITERS))]
            for ki in range_constexpr(K_ITERS):
                if const_expr(ki + depth < K_ITERS):
                    steps.append(load_step(ki + depth))
                q, s, a = steps[ki]
                if const_expr(PKF and not bf16):
                    # x as FP32 pairs once per step, shared by every row
                    xf = []
                    for r in range_constexpr(m_static):
                        row = []
                        for h in range_constexpr(2):
                            av = fx.Vector(a[r][h])
                            for p in range_constexpr(4):
                                ai = fx.Int32(av[p])
                                row.append(
                                    fx.Vector.from_elements(
                                        [ai << fx.Int32(16), ai & fx.Int32(-65536)],
                                        dtype=fx.Int32,
                                    )
                                    .bitcast(fx.Float32)
                                    .ir_value()
                                )
                        xf.append(row)
                    for y in range_constexpr(ytile):
                        sc = e8m0(s[y], fx.as_ir_value(s_bit))
                        qv = fx.Vector(q[y])
                        wf = []
                        for wd in range_constexpr(4):
                            qw = fx.as_ir_value(qv[wd])
                            wf.append(cvtf_lo(qw, sc))
                            wf.append(cvtf_hi(qw, sc))
                        for r in range_constexpr(m_static):
                            for p in range_constexpr(8):
                                acc2[r][y] = pkfma(acc2[r][y], wf[p], xf[r][p])
                for y in range_constexpr(ytile if not (PKF and not bf16) else 0):
                    pairs = []
                    if const_expr(bf16):
                        for h in range_constexpr(2):
                            wv = fx.Vector(q[y][h])
                            for p in range_constexpr(4):
                                pairs.append(fx.as_ir_value(wv[p]))
                    else:
                        sc = e8m0(s[y], fx.as_ir_value(s_bit))
                        qv = fx.Vector(q[y])
                        for wd in range_constexpr(4):
                            qw = fx.as_ir_value(qv[wd])
                            pairs.append(cvt_lo(qw, sc))
                            pairs.append(cvt_hi(qw, sc))
                    for r in range_constexpr(m_static):
                        for h in range_constexpr(2):
                            av = fx.Vector(a[r][h])
                            for p in range_constexpr(4):
                                accs[r][y] = dot2(
                                    accs[r][y], fx.as_ir_value(av[p]), pairs[4 * h + p]
                                )

            if const_expr(PKF and not bf16):
                for r in range_constexpr(m_static):
                    for y in range_constexpr(ytile):
                        v2 = fx.Vector(acc2[r][y])
                        accs[r][y] = fx.as_ir_value(
                            fx.Float32(v2[0]) + fx.Float32(v2[1])
                        )
            rocdl.sched_barrier(0)
            for r in range_constexpr(m_static):
                for y in range_constexpr(ytile):
                    accs[r][y] = dpp_reduce64(accs[r][y])
            rocdl.sched_barrier(0)

            if lane == fx.Int32(WAVE_SIZE - 1):
                for r in range_constexpr(m_static):
                    for y in range_constexpr(ytile):
                        c_y = col0 + fx.Int32(y)
                        c_off = fx.Int32(r) * cur_n + c_y
                        if const_expr(out_fp32 and not bf16):
                            val = fx.Float32(accs[r][y])
                        else:
                            val = fx.Float32(accs[r][y]).to(fx.BFloat16)
                        buffer_ops.buffer_store(val, c_rsrc, c_off)

        bid = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(fx.block_idx.x).ir_value()))
        # BF16 decay/beta blocks (if any) come first; uniform branch per block
        bm = bid - fx.Int32(N_BLOCKS2)
        if const_expr(XCD > 0):
            b1 = (bm % fx.Int32(XCD)) * fx.Int32(N_BLOCKS1 // XCD) + bm // fx.Int32(XCD)
        else:
            b1 = bm
        n0_1 = fx.Int32(
            rocdl.readfirstlane(
                T.i32, ((b1 * fx.Int32(n_waves) + wid) * fx.Int32(ytile)).ir_value()
            )
        )
        if const_expr(fused_n2 > 0):
            n0_2 = fx.Int32(
                rocdl.readfirstlane(
                    T.i32,
                    ((bid * fx.Int32(n_waves) + wid) * fx.Int32(ytile)).ir_value(),
                )
            )
            if bid < fx.Int32(N_BLOCKS2):
                rows(
                    lane,
                    n0_2,
                    fx.Int32(fused_n2),
                    fx.Int64(ptrtoint(C2)),
                    A,
                    B2,
                    S1,
                    True,
                )
            if bid >= fx.Int32(N_BLOCKS2):
                rows(lane, n0_1, fx.Int32(n1), fx.Int64(ptrtoint(C1)), A, B1, S1, False)
        else:
            rows(lane, n0_1, fx.Int32(n1), fx.Int64(ptrtoint(C1)), A, B1, S1, False)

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
            grid=(TOTAL_BLOCKS, 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream
        )

    launch.compile_hints = {
        "llvm_options": {
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        },
    }
    return launch


def mx8_wvsplitk(
    x, w_u8, s_u8, out, decay=None, out2=None, *, ytile, n_waves, depth=1, dbg=""
):
    m, k = x.shape
    n1 = w_u8.shape[0]
    n2 = 0 if decay is None else decay.shape[0]
    exe = compile_mx8_wvsplitk(
        m, n1, k, ytile, n_waves, n2, out.dtype == torch.float32, True, depth, dbg
    )
    _run_compiled(
        exe,
        ptr_arg(out),
        ptr_arg(x),
        ptr_arg(w_u8),
        ptr_arg(s_u8),
        ptr_arg(out2 if out2 is not None else out),
        ptr_arg(decay if decay is not None else x),
        fx.Stream(torch.cuda.current_stream(x.device)),
    )


MFMA_KSTEP = 128  # 4 MFMA 16x16x32 per step; a lane owns one 32-wide MX block


@functools.lru_cache(maxsize=256)
def compile_mx8_mfma(
    n1: int,
    k: int,
    mf: int,
    nf: int,
    n_waves: int,
    fused_n2: int = 0,
    out_fp32: bool = False,
    depth: int = 2,
    use_xcd: bool = True,
):
    """Register-direct MFMA MXFP8 W8A16 GEMM for any M (rows padded to 16).

    Lane (ln, lg) = (lane % 16, lane // 16) owns K block t*128 + lg*32 of row
    ln of every A/B fragment: 32 E4M3 bytes + 1 E8M0 byte for B, 32 BF16 for
    A. MFMA j uses elements j*8..j*8+7 of that block, so A and B always pair
    the same physical K. Output (m, n) accumulates over t then j in a fixed
    order that does not depend on M, the grid or the tile shape.
    """
    assert k % MFMA_KSTEP == 0 and not (out_fp32 and fused_n2)
    TN = 16 * nf * n_waves
    TM = 16 * mf
    assert n1 % TN == 0 and fused_n2 % TN == 0
    N_BLOCKS1 = n1 // TN
    N_BLOCKS2 = fused_n2 // TN
    BLOCK_THREADS = n_waves * WAVE_SIZE
    STEPS = k // MFMA_KSTEP
    KS = k // 32
    XCD = (
        GFX950_NUM_XCDS
        if use_xcd and N_BLOCKS1 >= GFX950_NUM_XCDS and N_BLOCKS1 % GFX950_NUM_XCDS == 0
        else 0
    )
    esz = 4 if out_fp32 else 2
    KERNEL_NAME = (
        f"mx8_mfma_n{n1}_f{fused_n2}_k{k}_m{mf}_n{nf}_w{n_waves}_d{depth}"
        f"{'_f32' if out_fp32 else ''}"
    )

    def cvt(q, sc, hi):
        # compiler intrinsic, so MFMA read-after-write hazards are tracked
        v = rocdl.cvt_scalef32_pk_bf16_fp8(T.bf16x2, q, sc, hi)
        return fx.as_ir_value(fx.Vector(v).bitcast(fx.Int32)[0])

    def or32(a, b):
        return fx.as_ir_value(fx.Int32(a) | fx.Int32(b))

    def e8m0(word, bitoff):
        return _asm(
            T.f32,
            [word, bitoff],
            "v_bfe_u32 $0, $1, $2, 8\n\tv_subrev_u32 $0, 127, $0\n\t"
            "v_ldexp_f32 $0, 1.0, $0",
            "=&v,v,v",
        )

    def mfma(a, b, acc):
        return rocdl.mfma_f32_16x16x32_bf16(T.f32x4, [a, b, acc, 0, 0, 0])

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
        tid = fx.Index(fx.thread_idx.x)
        wid = fx.Int32(
            rocdl.readfirstlane(T.i32, fx.Int32(tid // WAVE_SIZE).ir_value())
        )
        lane = fx.Int32(tid % WAVE_SIZE)
        ln = lane % fx.Int32(16)
        lg = lane // fx.Int32(16)
        bid = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(fx.block_idx.x).ir_value()))
        m0 = fx.Int32(
            rocdl.readfirstlane(
                T.i32, (fx.Int32(fx.block_idx.y) * fx.Int32(TM)).ir_value()
            )
        )
        if const_expr(XCD > 0):
            b1 = (bid % fx.Int32(XCD)) * fx.Int32(N_BLOCKS1 // XCD) + bid // fx.Int32(
                XCD
            )
        else:
            b1 = bid
        n0_1 = (b1 * fx.Int32(n_waves) + wid) * fx.Int32(16 * nf)
        if const_expr(fused_n2 > 0):
            is_f2 = bid >= fx.Int32(N_BLOCKS1)
            n0_2 = ((bid - fx.Int32(N_BLOCKS1)) * fx.Int32(n_waves) + wid) * fx.Int32(
                16 * nf
            )
            col0 = fx.Int32(
                rocdl.readfirstlane(T.i32, is_f2.select(n0_2, n0_1).ir_value())
            )
            cur_n = fx.Int32(
                rocdl.readfirstlane(
                    T.i32, is_f2.select(fx.Int32(fused_n2), fx.Int32(n1)).ir_value()
                )
            )
            c_base = fx.Int64(
                rocdl.readfirstlane(
                    T.i64,
                    is_f2.select(
                        fx.Int64(ptrtoint(C2)), fx.Int64(ptrtoint(C1))
                    ).ir_value(),
                )
            )

            def pick(f2_val, mx_val):
                return fx.Int64(
                    rocdl.readfirstlane(
                        T.i64,
                        is_f2.select(fx.Int64(f2_val), fx.Int64(mx_val)).ir_value(),
                    )
                )

            q_bytes = pick(0, n1 * k)
            s_bytes = pick(0, n1 * KS)
            w_bytes = pick(fused_n2 * k * 2, 0)
        else:
            col0 = fx.Int32(rocdl.readfirstlane(T.i32, n0_1.ir_value()))
            cur_n = fx.Int32(n1)
            c_base = fx.Int64(ptrtoint(C1))
            q_bytes = fx.Int64(n1 * k)
            s_bytes = fx.Int64(n1 * KS)

        a_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(ptrtoint(A)), num_records_bytes=fx.Int64(m) * fx.Int64(k * 2)
        )
        q_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(ptrtoint(B1)), num_records_bytes=q_bytes
        )
        s_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(ptrtoint(S1)), num_records_bytes=s_bytes
        )
        if const_expr(fused_n2 > 0):
            w_rsrc = buffer_ops.create_buffer_resource_from_addr(
                fx.Int64(ptrtoint(B2)), num_records_bytes=w_bytes
            )
        c_rsrc = buffer_ops.create_buffer_resource_from_addr(
            c_base, num_records_bytes=fx.Int64(m) * fx.Int64(cur_n) * esz
        )

        # per-lane element offsets (i32 units) at step 0
        a_off = [
            (m0 + fx.Int32(f * 16) + ln) * fx.Int32(k // 2) + lg * fx.Int32(16)
            for f in range_constexpr(mf)
        ]
        rows = [col0 + fx.Int32(g * 16) + ln for g in range_constexpr(nf)]
        q_off = [r * fx.Int32(k // 4) + lg * fx.Int32(8) for r in rows]
        s_byte = [r * fx.Int32(KS) + lg for r in rows]
        s_word = [b // fx.Int32(4) for b in s_byte]
        s_bit = [(b % fx.Int32(4)) * fx.Int32(8) for b in s_byte]
        w_off = [r * fx.Int32(k // 2) + lg * fx.Int32(16) for r in rows]

        def ld(rsrc, off, soff, cm=0):
            return buffer_ops.buffer_load(
                rsrc,
                off,
                vec_width=4,
                dtype=fx.Int32,
                cache_modifier=cm,
                soffset_bytes=soff,
            )

        def load_step(t):
            a = [
                [
                    ld(a_rsrc, a_off[f] + fx.Int32(4 * h), t * MFMA_KSTEP * 2)
                    for h in range_constexpr(4)
                ]
                for f in range_constexpr(mf)
            ]
            q = [
                [
                    ld(q_rsrc, q_off[g] + fx.Int32(4 * h), t * MFMA_KSTEP, 2)
                    for h in range_constexpr(2)
                ]
                for g in range_constexpr(nf)
            ]
            s = [
                buffer_ops.buffer_load(
                    s_rsrc,
                    s_word[g] + fx.Int32(t),
                    vec_width=1,
                    dtype=fx.Int32,
                    cache_modifier=2,
                )
                for g in range_constexpr(nf)
            ]
            w = []
            if const_expr(fused_n2 > 0):
                w = [
                    [
                        ld(w_rsrc, w_off[g] + fx.Int32(4 * h), t * MFMA_KSTEP * 2, 2)
                        for h in range_constexpr(4)
                    ]
                    for g in range_constexpr(nf)
                ]
            return a, q, s, w

        acc0 = fx.Vector.filled(4, 0.0, fx.Float32)
        accs = [[acc0] * nf for _ in range_constexpr(mf)]
        steps = [load_step(t) for t in range_constexpr(min(depth, STEPS))]
        for t in range_constexpr(STEPS):
            if const_expr(t + depth < STEPS):
                steps.append(load_step(t + depth))
            a, q, s, w = steps[t]
            bfr = []
            for g in range_constexpr(nf):
                sc = e8m0(s[g], fx.as_ir_value(s_bit[g]))
                pairs = []
                for h in range_constexpr(2):
                    qv = fx.Vector(q[g][h])
                    for wd in range_constexpr(4):
                        qw = fx.as_ir_value(qv[wd])
                        pairs.append(cvt(qw, sc, False))
                        pairs.append(cvt(qw, sc, True))
                if const_expr(fused_n2 > 0):
                    for h in range_constexpr(4):
                        wv = fx.Vector(w[g][h])
                        for p in range_constexpr(4):
                            pairs[4 * h + p] = or32(
                                pairs[4 * h + p], fx.as_ir_value(wv[p])
                            )
                bfr.append(
                    [
                        fx.Vector.from_elements(
                            pairs[4 * j : 4 * j + 4], dtype=fx.Int32
                        )
                        .bitcast(fx.BFloat16)
                        .ir_value()
                        for j in range_constexpr(4)
                    ]
                )
            for j in range_constexpr(4):
                for f in range_constexpr(mf):
                    afr = fx.Vector(a[f][j]).bitcast(fx.BFloat16).ir_value()
                    for g in range_constexpr(nf):
                        accs[f][g] = mfma(afr, bfr[g][j], accs[f][g])

        for f in range_constexpr(mf):
            for g in range_constexpr(nf):
                av = fx.Vector(accs[f][g])
                n_g = col0 + fx.Int32(g * 16) + ln
                for v in range_constexpr(4):
                    m_g = m0 + fx.Int32(f * 16) + lg * fx.Int32(4) + fx.Int32(v)
                    if const_expr(out_fp32):
                        val = fx.Float32(av[v])
                    else:
                        val = fx.Float32(av[v]).to(fx.BFloat16)
                    buffer_ops.buffer_store(
                        val, c_rsrc, m_g * cur_n + n_g, mask=(m_g < m)
                    )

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
            grid=(N_BLOCKS1 + N_BLOCKS2, (m + TM - 1) // TM, 1),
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


def mx8_mfma(x, w_u8, s_u8, out, decay=None, out2=None, *, mf, nf, n_waves, depth):
    m, k = x.shape
    n1 = w_u8.shape[0]
    n2 = 0 if decay is None else decay.shape[0]
    exe = compile_mx8_mfma(
        n1, k, mf, nf, n_waves, n2, out.dtype == torch.float32, depth
    )
    _run_compiled(
        exe,
        ptr_arg(out),
        ptr_arg(x),
        ptr_arg(w_u8),
        ptr_arg(s_u8),
        ptr_arg(out2 if out2 is not None else out),
        ptr_arg(decay if decay is not None else x),
        m,
        fx.Stream(torch.cuda.current_stream(x.device)),
    )


@functools.lru_cache(maxsize=256)
def compile_mx8_lds_gemm(
    n1: int,
    k: int,
    ta: int,
    tn: int,
    m_waves: int,
    n_waves: int,
    fused_n2: int = 0,
    out_fp32: bool = False,
    depth: int = 1,
    kc: int = 128,
):
    """Wide-M MXFP8 W8A16 GEMM: register-staged decode into LDS, then MFMA.

    Per 128-wide K chunk every thread loads 16 E4M3 bytes (one MX half
    block) and its E8M0 byte, converts them to exact BF16 with the scale and
    writes them to a double-buffered LDS tile; x is staged the same way. Waves
    then run MFMA 16x16x32 from LDS in the incumbent's operand order. Fixed K
    order and no split-K: deterministic for any grid. Optional BF16 rows
    (GDP decay/beta) take a uniform per-block branch in the same launch.
    """
    KC = kc
    PITCH = KC + 8  # BF16 elements per LDS row (conflict-free b128 reads)
    NWT = m_waves * n_waves
    NT = NWT * WAVE_SIZE
    assert ta % (16 * m_waves) == 0 and tn % (16 * n_waves) == 0
    assert n1 % tn == 0 and k % KC == 0
    assert KC in (64, 128)
    AL, QL = KC // 8, KC // 16  # 16-byte loads per row per chunk (x, E4M3)
    assert (ta * AL) % NT == 0 and (tn * QL) % NT == 0 and (tn * AL) % NT == 0
    assert not (out_fp32 and fused_n2)
    MF_W = ta // m_waves // 16
    NF_W = tn // n_waves // 16
    N_BLOCKS1 = n1 // tn
    N_BLOCKS2 = (fused_n2 + tn - 1) // tn
    CHUNKS = k // KC
    KS = k // 32
    A_LD = ta * AL // NT  # 16-byte loads per thread per chunk
    Q_LD = tn * QL // NT
    W_LD = tn * AL // NT  # BF16 rows: 16-byte loads (8 elements)
    STAGE = (ta + tn) * PITCH
    XCD = (
        GFX950_NUM_XCDS
        if N_BLOCKS1 >= GFX950_NUM_XCDS and N_BLOCKS1 % GFX950_NUM_XCDS == 0
        else 0
    )
    KERNEL_NAME = (
        f"mx8_lds_n{n1}_f{fused_n2}_k{k}_t{ta}x{tn}x{KC}_w{m_waves}x{n_waves}_d{depth}"
        f"{'_f32' if out_fp32 else ''}"
    )

    @fx.struct
    class Smem:
        buf: fx.Array[fx.BFloat16, 2 * STAGE, 16]

    def e8m0(word, bitoff):
        return _asm(
            T.f32,
            [word, bitoff],
            "v_bfe_u32 $0, $1, $2, 8\n\tv_subrev_u32 $0, 127, $0\n\t"
            "v_ldexp_f32 $0, 1.0, $0",
            "=&v,v,v",
        )

    def cvt(q, sc, hi):
        v = rocdl.cvt_scalef32_pk_bf16_fp8(T.bf16x2, q, sc, hi)
        return fx.as_ir_value(fx.Vector(v).bitcast(fx.Int32)[0])

    def mfma(b, a, acc):
        return rocdl.mfma_f32_16x16x32_bf16(T.f32x4, [b, a, acc, 0, 0, 0])

    @flyc.kernel(known_block_size=[NT, 1, 1])
    def kernel(
        C1: fx.Pointer,
        A: fx.Pointer,
        B1: fx.Pointer,
        S1: fx.Pointer,
        C2: fx.Pointer,
        B2: fx.Pointer,
        m: fx.Int32,
    ):
        lds = fx.SharedAllocator().allocate(Smem).peek()
        buf_ptr = lds.buf.ptr
        tid = fx.Int32(fx.Index(fx.thread_idx.x))
        wid = tid // fx.Int32(WAVE_SIZE)
        lane = tid % fx.Int32(WAVE_SIZE)
        ln = lane % fx.Int32(16)
        lg = lane // fx.Int32(16)
        wm = wid // fx.Int32(n_waves)
        wn = wid % fx.Int32(n_waves)
        bid = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(fx.block_idx.x).ir_value()))
        m0 = fx.Int32(
            rocdl.readfirstlane(
                T.i32, (fx.Int32(fx.block_idx.y) * fx.Int32(ta)).ir_value()
            )
        )
        a_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(ptrtoint(A)), num_records_bytes=fx.Int64(m) * (k * 2)
        )

        def body(col0, cur_n, c_base, W, bf16):
            wb = 2 * k if bf16 else k
            w_rsrc = buffer_ops.create_buffer_resource_from_addr(
                fx.Int64(ptrtoint(W)) + fx.Int64(col0) * wb,
                num_records_bytes=fx.Int64(cur_n - col0) * wb,
            )
            if const_expr(not bf16):
                s_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    fx.Int64(ptrtoint(S1)) + fx.Int64(col0) * KS,
                    num_records_bytes=fx.Int64(tn * KS),
                )
            esz = 4 if (out_fp32 and not bf16) else 2
            c_rsrc = buffer_ops.create_buffer_resource_from_addr(
                c_base, num_records_bytes=fx.Int64(m) * fx.Int64(cur_n) * esz
            )

            def ld4(rsrc, off):
                return buffer_ops.buffer_load(
                    rsrc, off, vec_width=4, dtype=fx.Int32, cache_modifier=0
                )

            def load_chunk(j):
                a = []
                for i in range_constexpr(A_LD):
                    p = tid + fx.Int32(i * NT)
                    r = p // fx.Int32(AL)
                    c8 = p % fx.Int32(AL)
                    a.append(
                        ld4(
                            a_rsrc,
                            (m0 + r) * fx.Int32(k // 2)
                            + fx.Int32(j * KC // 2)
                            + c8 * fx.Int32(4),
                        )
                    )
                b = []
                if const_expr(bf16):
                    for i in range_constexpr(W_LD):
                        p = tid + fx.Int32(i * NT)
                        r = p // fx.Int32(AL)
                        c8 = p % fx.Int32(AL)
                        b.append(
                            ld4(
                                w_rsrc,
                                r * fx.Int32(k // 2)
                                + fx.Int32(j * KC // 2)
                                + c8 * fx.Int32(4),
                            )
                        )
                    s = []
                else:
                    s = []
                    for i in range_constexpr(Q_LD):
                        p = tid + fx.Int32(i * NT)
                        r = p // fx.Int32(QL)
                        c16 = p % fx.Int32(QL)
                        b.append(
                            ld4(
                                w_rsrc,
                                r * fx.Int32(k // 4)
                                + fx.Int32(j * KC // 4)
                                + c16 * fx.Int32(4),
                            )
                        )
                        s.append(
                            buffer_ops.buffer_load(
                                s_rsrc,
                                r * fx.Int32(KS // 4)
                                + (fx.Int32(j * (KC // 32)) + c16 // fx.Int32(2))
                                // fx.Int32(4),
                                vec_width=1,
                                dtype=fx.Int32,
                                cache_modifier=0,
                            )
                        )
                return a, b, s

            def store_chunk(stage, regs, j):
                a, b, s = regs
                base = stage * STAGE
                for i in range_constexpr(A_LD):
                    p = tid + fx.Int32(i * NT)
                    r = p // fx.Int32(AL)
                    c8 = p % fx.Int32(AL)
                    off = fx.Int64(r * fx.Int32(PITCH) + c8 * fx.Int32(8) + base)
                    fx.ptr_store(fx.Vector(a[i]).bitcast(fx.BFloat16), buf_ptr + off)
                if const_expr(bf16):
                    for i in range_constexpr(W_LD):
                        p = tid + fx.Int32(i * NT)
                        r = p // fx.Int32(AL)
                        c8 = p % fx.Int32(AL)
                        off = fx.Int64(
                            (r + fx.Int32(ta)) * fx.Int32(PITCH)
                            + c8 * fx.Int32(8)
                            + base
                        )
                        fx.ptr_store(
                            fx.Vector(b[i]).bitcast(fx.BFloat16), buf_ptr + off
                        )
                else:
                    for i in range_constexpr(Q_LD):
                        p = tid + fx.Int32(i * NT)
                        r = p // fx.Int32(QL)
                        c16 = p % fx.Int32(QL)
                        sc = e8m0(
                            s[i],
                            fx.as_ir_value(
                                (
                                    (fx.Int32(j * (KC // 32)) + c16 // fx.Int32(2))
                                    % fx.Int32(4)
                                )
                                * fx.Int32(8)
                            ),
                        )
                        qv = fx.Vector(b[i])
                        pr = []
                        for wd in range_constexpr(4):
                            qw = fx.as_ir_value(qv[wd])
                            pr.append(cvt(qw, sc, False))
                            pr.append(cvt(qw, sc, True))
                        for h in range_constexpr(2):
                            off = fx.Int64(
                                (r + fx.Int32(ta)) * fx.Int32(PITCH)
                                + c16 * fx.Int32(16)
                                + fx.Int32(8 * h)
                                + base
                            )
                            v = fx.Vector.from_elements(
                                pr[4 * h : 4 * h + 4], dtype=fx.Int32
                            ).bitcast(fx.BFloat16)
                            fx.ptr_store(v, buf_ptr + off)

            def frag(stage, row, st):
                off = fx.Int64(
                    stage * STAGE
                    + row * fx.Int32(PITCH)
                    + fx.Int32(st * 32)
                    + lg * fx.Int32(8)
                )
                return fx.ptr_load(
                    buf_ptr + off, result_type=fx.Vector.make_type(8, fx.BFloat16)
                )

            acc0 = fx.Vector.filled(4, 0.0, fx.Float32)
            accs = [[acc0] * NF_W for _ in range_constexpr(MF_W)]
            regs = [load_chunk(j) for j in range_constexpr(min(depth, CHUNKS))]
            wm_row = wm * fx.Int32(MF_W * 16)
            wn_row = wn * fx.Int32(NF_W * 16) + fx.Int32(ta)
            for j in range_constexpr(CHUNKS):
                stage = j % 2
                store_chunk(stage, regs[j], j)
                if const_expr(j + depth < CHUNKS):
                    regs.append(load_chunk(j + depth))
                gpu.barrier()
                for st in range_constexpr(KC // 32):
                    af = [
                        frag(stage, wm_row + fx.Int32(f * 16) + ln, st)
                        for f in range_constexpr(MF_W)
                    ]
                    bf = [
                        frag(stage, wn_row + fx.Int32(g * 16) + ln, st)
                        for g in range_constexpr(NF_W)
                    ]
                    for f in range_constexpr(MF_W):
                        for g in range_constexpr(NF_W):
                            accs[f][g] = mfma(bf[g], af[f], accs[f][g])

            for f in range_constexpr(MF_W):
                for g in range_constexpr(NF_W):
                    v = fx.Vector(accs[f][g])
                    if const_expr(not (out_fp32 and not bf16)):
                        v = v.to(fx.BFloat16)
                    row = m0 + wm * fx.Int32(MF_W * 16) + fx.Int32(f * 16) + ln
                    col = (
                        col0
                        + wn * fx.Int32(NF_W * 16)
                        + fx.Int32(g * 16)
                        + lg * fx.Int32(4)
                    )
                    buffer_ops.buffer_store(
                        v, c_rsrc, row * cur_n + col, mask=(row < m) & (col < cur_n)
                    )

        bm = bid - fx.Int32(N_BLOCKS2)
        if const_expr(XCD > 0):
            b1 = (bm % fx.Int32(XCD)) * fx.Int32(N_BLOCKS1 // XCD) + bm // fx.Int32(XCD)
        else:
            b1 = bm
        col1 = fx.Int32(rocdl.readfirstlane(T.i32, (b1 * fx.Int32(tn)).ir_value()))
        if const_expr(fused_n2 > 0):
            col2 = fx.Int32(rocdl.readfirstlane(T.i32, (bid * fx.Int32(tn)).ir_value()))
            if bid < fx.Int32(N_BLOCKS2):
                body(col2, fx.Int32(fused_n2), fx.Int64(ptrtoint(C2)), B2, True)
            if bid >= fx.Int32(N_BLOCKS2):
                body(col1, fx.Int32(n1), fx.Int64(ptrtoint(C1)), B1, False)
        else:
            body(col1, fx.Int32(n1), fx.Int64(ptrtoint(C1)), B1, False)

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
            grid=(N_BLOCKS1 + N_BLOCKS2, (m + ta - 1) // ta, 1),
            block=(NT, 1, 1),
            stream=stream,
        )

    launch.compile_hints = {
        "llvm_options": {
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        },
    }
    return launch


def mx8_lds_gemm(
    x, w_u8, s_u8, out, decay=None, out2=None, *, ta, tn, mw, nw, depth=1, kc=128
):
    m, k = x.shape
    n1 = w_u8.shape[0]
    n2 = 0 if decay is None else decay.shape[0]
    exe = compile_mx8_lds_gemm(
        n1, k, ta, tn, mw, nw, n2, out.dtype == torch.float32, depth, kc
    )
    _run_compiled(
        exe,
        ptr_arg(out),
        ptr_arg(x),
        ptr_arg(w_u8),
        ptr_arg(s_u8),
        ptr_arg(out2 if out2 is not None else out),
        ptr_arg(decay if decay is not None else x),
        m,
        fx.Stream(torch.cuda.current_stream(x.device)),
    )
