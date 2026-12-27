# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight-only MXFP4 (W4A16) GDP-input kernels for gfx1151 and gfx1201.

Starts from the bit-exact RDNA MX8 WMMA/GEMV traversals (`rdna_mx8_exact.py`):
same tiles, staggers, K order, WMMA/dot instructions and reductions, with only
the weight loader replaced by vectorized E2M1 unpacking + per-32 E8M0 scaling
to exact BF16.

Released BF16 order mirrored by each builder:
  gfx1151 M=1..5   _build_gemv_1151  -> lossless_pack/gemv.py (== wvSplitK)
  gfx1151 M=6..48  _build_wmma_1151  -> lossless_pack/flydsl_wmma.py (== hipBLASLt)
  gfx1151 M>48     _build_wide_1151  -> fixed K order 0..K (deterministic, row-invariant)
  gfx1201 M=1..48  _build_wmma_1201  -> rdna_bf16_wmma.py (BK=128, stagger=24, batch-invariant)
  gfx1201 M>48     _build_wide_1201  -> fixed K order 0..K (deterministic, row-invariant)

Canonical checkpoint layout (no repack, no extra weight copy):
  weight : [N, K // 2] uint8, low nibble = even k, high nibble = odd k
  scales : [N, K // 32] uint8 E8M0, multiplier 2^(s - 127), s == 0 for zero blocks
  x      : [..., K] bfloat16 (no activation quantization)
  out    : [..., N] bfloat16

For scales in [2, 252] and zero blocks (s == 0, all magnitudes 0), every
E2M1 x 2^(s - 127) product is an exact normal BF16 (or signed zero). The
`v_perm_b32` byte-LUT decoder constructs the exact BF16 pairs directly in
integer VALU without floating-point conversions or multiplies.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl.expr import const_expr, range_constexpr

from vllm.model_executor.kernels.linear.mxfp8.rdna_flydsl import (
    _NT_LOAD_AUX,
    _dot2_bf16,
    _load_elem,
    _raw_load_i32,
    _raw_load_v4i32,
    _store,
)
from vllm.model_executor.kernels.linear.mxfp8.rdna_mx4_dense import (
    _bf16x2,
    decode_mx,
    load_mx,
)
from vllm.model_executor.kernels.linear.mxfp8.rdna_wmma import (
    _cvt_f32_fp8,
)
from vllm.model_executor.kernels.linear.mxfp8.rdna_wmma import (
    _wmma_bf16 as _wmma_bf16_rdna,
)
from vllm.platforms.rocm import on_gfx1151, on_gfx1201
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled


def _i32(u: int) -> int:
    return u - (1 << 32) if u >= (1 << 31) else u


# Inclusive E8M0 range for which every nonzero E2M1 x 2^(s - 127) is an exact
# normal BF16: min = 0.5 * 2^(2-127) = 2^-126, max = 6.0 * 2^(252-127) = 1.5 * 2^127.
# Zero blocks (all nibbles 0 or 8) decode to signed zero for any s != 255.
SCALE_MIN = 2
SCALE_MAX = 252

# Secondary decoder bounds (for A/B ablation only):
# - "fp8" uses E4M3FN reinterpretation (x 2^-6) * 2^(s-121): exact for 2 <= s <= 248.
# - "f16" uses FP16 reinterpretation (x 2^-14) * 2^(s-113): exact for 2 <= s <= 240.
SCALE_MAX_FP8 = 248
SCALE_MAX_F16 = 240

_LO_LO_EVEN = _i32(0x40008000)
_LO_HI_EVEN = _i32(0x4000C080)
_LO_LO_ODD = _i32(0xC0800000)
_LO_HI_ODD = _i32(0xC0804000)
_MASK_07 = 0x07070707
_MASK_08 = 0x08080808
_MASK_1C = 0x1C1C1C1C
_MASK_80 = _i32(0x80808080)
_MASK_0E00 = 0x0E000E00
_MASK_8000 = _i32(0x80008000)
_HI16 = _i32(0xFFFF0000)

_GFX1201_CONFIG = {
    (9216, 3072): (128, 24, 1),
}
_GFX1151_GDP = (18432, 3072)


def _raw_load_u32(ptr, voff_bytes, imm_bytes=0, aux=0):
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


def _perm(src0, src1, sel):
    return fx.Int32(fx.rocdl.perm_b32(fx.Int32(src0), fx.Int32(src1), fx.Int32(sel)))


def _wmma_bf16_gfx11(a, b, c):
    ty = ir.VectorType.get([16], ir.IntegerType.get_signless(16))
    out = ir.VectorType.get([8], fx.Float32.ir_type)
    return fx.Vector(
        fx.rocdl.wmma_f32_16x16x16_bf16_(
            out,
            llvm.bitcast(ty, a.ir_value()),
            llvm.bitcast(ty, b.ir_value()),
            c.ir_value(),
        ),
        shape=8,
        dtype=fx.Float32,
    )


# ----------------------------------------------------------------------------
# Exact E2M1 x E8M0 -> packed BF16 decoders
# ----------------------------------------------------------------------------


def _e2m1_lut(sb):
    """Build 4-dword BF16 byte LUT for one E8M0 scale byte `sb`.

    For m in 0..7, BF16 magnitude bits (without sign):
      m=0: 0x0000          m=1: (s-1)<<7
      m=2: s<<7            m=3: (s<<7)|0x40
      m=4: (s+1)<<7        m=5: ((s+1)<<7)|0x40
      m=6: (s+2)<<7        m=7: ((s+2)<<7)|0x40

    Splits into high byte (exp >> 1) and low byte (((exp & 1) << 7) | (mant << 6))
    so `v_perm_b32` looks up 4 weights per cycle on both gfx1151 and gfx1201.
    """
    s = sb & 255
    q = s >> 1
    odd = (s & 1) != 0
    q3 = _perm(0, q, 0x00000004)  # [q, q, q, 0]
    q4 = _perm(0, q, 0x00000000)  # [q, q, q, q]
    hi_lo = q3 + odd.select(fx.Int32(0), fx.Int32(-0x100))
    hi_hi = q4 + odd.select(fx.Int32(0x01010101), fx.Int32(0x01010000))
    lo_lo = odd.select(fx.Int32(_LO_LO_ODD), fx.Int32(_LO_LO_EVEN))
    lo_hi = odd.select(fx.Int32(_LO_HI_ODD), fx.Int32(_LO_HI_EVEN))
    return hi_lo, hi_hi, lo_lo, lo_hi


def _decode_u32_lut(word, lut):
    """One uint32 (8 E2M1 nibbles k0..k7) -> four int32 packed BF16 pairs in K order."""
    hi_lo, hi_hi, lo_lo, lo_hi = lut
    w_hi4 = word >> 4
    raw_lo = _perm(w_hi4, word, 0x05010400)  # lo nibbles: k0, k1, k2, k3
    raw_hi = _perm(w_hi4, word, 0x07030602)  # lo nibbles: k4, k5, k6, k7
    sel_lo = raw_lo & _MASK_07
    sel_hi = raw_hi & _MASK_07
    hb_lo = _perm(hi_hi, hi_lo, sel_lo) | ((raw_lo & _MASK_08) << 4)
    lb_lo = _perm(lo_hi, lo_lo, sel_lo)
    hb_hi = _perm(hi_hi, hi_lo, sel_hi) | ((raw_hi & _MASK_08) << 4)
    lb_hi = _perm(lo_hi, lo_lo, sel_hi)
    p01 = _perm(hb_lo, lb_lo, 0x05010400)
    p23 = _perm(hb_lo, lb_lo, 0x07030602)
    p45 = _perm(hb_hi, lb_hi, 0x05010400)
    p67 = _perm(hb_hi, lb_hi, 0x07030602)
    return p01, p23, p45, p67


def _scale64(sb):
    """2^(s - 121) as FP32 for gfx12 E4M3FN reinterpretation (divides by 64)."""
    return (((sb & 255) + 6) << 23).bitcast(fx.Float32)


def _decode_u32_fp8(word, scale64):
    """gfx12 ablation: map E2M1 nibbles to E4M3FN bytes (x 2^-6), use v_cvt_f32_fp8."""
    fp8_even = ((word << 2) & _MASK_1C) | ((word << 4) & _MASK_80)
    fp8_odd = ((word >> 2) & _MASK_1C) | (word & _MASK_80)
    out = []
    for i in range_constexpr(4):
        v0 = (_cvt_f32_fp8(fp8_even, i) * scale64).bitcast(fx.Int32)
        v1 = (_cvt_f32_fp8(fp8_odd, i) * scale64).bitcast(fx.Int32)
        out.append(_perm(v1, v0, 0x07060302))
    return out[0], out[1], out[2], out[3]


def _scale14(sb):
    """2^(s - 113) as FP32 for FP16 reinterpretation (divides by 2^14)."""
    return (((sb & 255) + 14) << 23).bitcast(fx.Float32)


def _decode_u32_f16(word, scale14):
    """Portable FP16-reinterpret ablation: 2x FP16 per dword -> v_cvt_f32_f16 * scale14."""
    h04 = ((word << 9) & _MASK_0E00) | ((word << 12) & _MASK_8000)
    h15 = ((word << 5) & _MASK_0E00) | ((word << 8) & _MASK_8000)
    h26 = ((word << 1) & _MASK_0E00) | ((word << 4) & _MASK_8000)
    h37 = ((word >> 3) & _MASK_0E00) | (word & _MASK_8000)
    hs = [h04, h15, h26, h37]
    lo_f = [
        (h.to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * scale14).bitcast(fx.Int32)
        for h in hs
    ]
    hi_f = [
        ((h >> 16).to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * scale14).bitcast(
            fx.Int32
        )
        for h in hs
    ]
    p01 = _perm(lo_f[1], lo_f[0], 0x07060302)
    p23 = _perm(lo_f[3], lo_f[2], 0x07060302)
    p45 = _perm(hi_f[1], hi_f[0], 0x07060302)
    p67 = _perm(hi_f[3], hi_f[2], 0x07060302)
    return p01, p23, p45, p67


def _prep_scale(sb, decode: str):
    if decode == "lut":
        return _e2m1_lut(sb)
    if decode == "fp8":
        return _scale64(sb)
    if decode == "f16":
        return _scale14(sb)
    raise ValueError(f"unknown decode mode {decode!r}")


def _decode_u32(word, sc_state, decode: str):
    if decode == "lut":
        return _decode_u32_lut(word, sc_state)
    if decode == "fp8":
        return _decode_u32_fp8(word, sc_state)
    if decode == "f16":
        return _decode_u32_f16(word, sc_state)
    raise ValueError(f"unknown decode mode {decode!r}")


# ----------------------------------------------------------------------------
# gfx1151 GEMV: mirrors lossless_pack/gemv.py (wvSplitK bit-exact, M = 1..5)
# ----------------------------------------------------------------------------


@functools.cache
def _build_gemv_1151(
    M: int,
    N: int,
    K: int,
    DECODE: str = "lut",
    SCHED_STEP: bool = True,
    PIPE_LOAD: bool = False,
    LOOP_STEPS: bool = True,
    BITS: int = 4,
):
    WAVES = 4
    GROUPS = 2 if K >= 1024 else 1
    ROWS = WAVES
    STEPS = K // (256 * GROUPS)
    ROW_BYTES = K // 2
    SROW = K // 32
    W_DW = GROUPS + (BITS > 4)
    assert STEPS * 256 * GROUPS == K and N % ROWS == 0
    assert BITS == 4 or LOOP_STEPS

    @flyc.kernel
    def mx4_gemv_1151(a: fx.Tensor, q: fx.Tensor, s: fx.Tensor, y: fx.Tensor):
        xp, qp, sp, yp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (a, q, s, y)
        ]
        tid = fx.thread_idx.x
        lane = tid % 32
        wk = tid // 32
        row = fx.block_idx.x * ROWS + wk
        # Lane run index (8 values per run) at step 0. Each lane covers
        # GROUPS=2 consecutive runs (16 K values = 8 bytes = 2 int32) per step,
        # which always lie inside one 32-element E8M0 scale block (runs // 4).
        off = lane * GROUPS
        runs = [s_ * 32 * GROUPS + off for s_ in range_constexpr(STEPS)]
        accs = fx.make_rmem_tensor(M, fx.Float32)
        accs.fill(0)

        def load_w(run):
            if const_expr(BITS > 4):
                return load_mx(qp, row, run, K, GROUPS, BITS, _NT_LOAD_AUX)
            at = row * ROW_BYTES + run * 4
            if const_expr(GROUPS == 1):
                return [_raw_load_u32(qp, at, 0, _NT_LOAD_AUX)]
            return _raw_load_i32(qp, at, 0, _NT_LOAD_AUX, GROUPS)

        def decode_groups(w_buf, sb):
            if const_expr(BITS > 4):
                v = decode_mx(w_buf, _scale14(sb), GROUPS, BITS)
                ps = [_bf16x2(v[2 * j], v[2 * j + 1]) for j in range(4 * GROUPS)]
                return [ps[4 * g : 4 * g + 4] for g in range_constexpr(GROUPS)]
            sc_state = _prep_scale(sb, DECODE)
            return [
                _decode_u32(w_buf[g], sc_state, DECODE) for g in range_constexpr(GROUPS)
            ]

        if const_expr(LOOP_STEPS):
            # Runtime loop over STEPS with 2-deep W/S prefetch: prevents LLVM
            # from hoisting all M x STEPS activation loads simultaneously.
            w_buf = fx.make_rmem_tensor(W_DW, fx.Int32)
            s_buf = fx.make_rmem_tensor(1, fx.Int32)
            w0 = load_w(off)
            s0 = _load_elem(sp, row * SROW + off // 4, fx.Uint8).to(fx.Int32)
            for g in range_constexpr(W_DW):
                w_buf[g] = w0[g]
            s_buf[0] = s0
            for st in range(STEPS - 1):
                nxt_run = (st + 1) * (32 * GROUPS) + off
                w_nxt = load_w(nxt_run)
                s_nxt = _load_elem(sp, row * SROW + nxt_run // 4, fx.Uint8).to(fx.Int32)
                fx.rocdl.sched_barrier(0)
                for g, ps in enumerate(decode_groups(w_buf, s_buf[0])):
                    xvs = [
                        _raw_load_v4i32(
                            xp, off * 16 + st * (K * 2 // STEPS), m * K * 2 + g * 16
                        )
                        for m in range_constexpr(M)
                    ]
                    for j in range_constexpr(4):
                        for m in range_constexpr(M):
                            accs[m] = _dot2_bf16(ps[j], xvs[m][j], accs[m])
                fx.rocdl.sched_barrier(0)
                for g in range_constexpr(W_DW):
                    w_buf[g] = w_nxt[g]
                s_buf[0] = s_nxt
            for g, ps in enumerate(decode_groups(w_buf, s_buf[0])):
                xvs = [
                    _raw_load_v4i32(
                        xp,
                        off * 16 + (STEPS - 1) * (K * 2 // STEPS),
                        m * K * 2 + g * 16,
                    )
                    for m in range_constexpr(M)
                ]
                for j in range_constexpr(4):
                    for m in range_constexpr(M):
                        accs[m] = _dot2_bf16(ps[j], xvs[m][j], accs[m])
        elif const_expr(not PIPE_LOAD):
            words = [
                _raw_load_i32(
                    qp, row * ROW_BYTES + runs[s_] * 4, 0, _NT_LOAD_AUX, GROUPS
                )
                for s_ in range_constexpr(STEPS)
            ]
            scales = [
                _load_elem(sp, row * SROW + runs[s_] // 4, fx.Uint8)
                for s_ in range_constexpr(STEPS)
            ]
            fx.rocdl.sched_barrier(0)
            for s_ in range_constexpr(STEPS):
                sc_state = _prep_scale(scales[s_].to(fx.Int32), DECODE)
                for g in range_constexpr(GROUPS):
                    ps = _decode_u32(words[s_][g], sc_state, DECODE)
                    xvs = [
                        _raw_load_v4i32(
                            xp, off * 16, m * K * 2 + s_ * (K * 2 // STEPS) + g * 16
                        )
                        for m in range_constexpr(M)
                    ]
                    for j in range_constexpr(4):
                        for m in range_constexpr(M):
                            accs[m] = _dot2_bf16(ps[j], xvs[m][j], accs[m])
                if const_expr(SCHED_STEP):
                    fx.rocdl.sched_barrier(0)
        else:
            # 2-deep software pipeline: issue step s+1 while decoding/dotting step s.
            w_cur = _raw_load_i32(
                qp, row * ROW_BYTES + runs[0] * 4, 0, _NT_LOAD_AUX, GROUPS
            )
            s_cur = _load_elem(sp, row * SROW + runs[0] // 4, fx.Uint8)
            for s_ in range_constexpr(STEPS):
                if const_expr(s_ + 1 < STEPS):
                    w_nxt = _raw_load_i32(
                        qp, row * ROW_BYTES + runs[s_ + 1] * 4, 0, _NT_LOAD_AUX, GROUPS
                    )
                    s_nxt = _load_elem(sp, row * SROW + runs[s_ + 1] // 4, fx.Uint8)
                fx.rocdl.sched_barrier(0)
                sc_state = _prep_scale(s_cur.to(fx.Int32), DECODE)
                for g in range_constexpr(GROUPS):
                    ps = _decode_u32(w_cur[g], sc_state, DECODE)
                    xvs = [
                        _raw_load_v4i32(
                            xp, off * 16, m * K * 2 + s_ * (K * 2 // STEPS) + g * 16
                        )
                        for m in range_constexpr(M)
                    ]
                    for j in range_constexpr(4):
                        for m in range_constexpr(M):
                            accs[m] = _dot2_bf16(ps[j], xvs[m][j], accs[m])
                if const_expr(s_ + 1 < STEPS):
                    w_cur = w_nxt
                    s_cur = s_nxt

        for m in range_constexpr(M):
            v = accs[m]
            for j in range_constexpr(4):
                v = v + v.shuffle_xor(8 >> j, 32)
            v = v + v.shuffle_xor(16, 32)
            if lane == 0:
                _store(
                    yp,
                    m * N + row,
                    (v + fx.Float32(0.0)).to(fx.BFloat16),
                    fx.BFloat16,
                )

    @flyc.jit
    def run(a: fx.Tensor, q: fx.Tensor, s: fx.Tensor, y: fx.Tensor, stream: fx.Stream):
        mx4_gemv_1151(a, q, s, y).launch(
            grid=(N // ROWS,), block=(32 * WAVES,), stream=stream
        )

    return functools.partial(_run_compiled, run)


@functools.cache
def _build_gemv_1151_fused(
    M: int,
    N: int,
    N2: int,
    K: int,
    DECODE: str = "lut",
    SCHED_STEP: bool = True,
    LOOP_STEPS: bool = True,
    BITS: int = 4,
):
    """Fused gfx1151 GEMV: MX wqkv_gate (N rows) + BF16 w_decay_beta (N2 rows).

    Both branches use the exact wvSplitK K order, dot2_bf16 and shuffle_xor
    reduction, reading canonical row-major tensors with zero extra copies.
    """
    WAVES = 4
    GROUPS = 2 if K >= 1024 else 1
    ROWS = WAVES
    STEPS = K // (256 * GROUPS)
    ROW_BYTES = K // 2
    SROW = K // 32
    NB1 = N // ROWS
    NB2 = N2 // ROWS
    W_DW = GROUPS + (BITS > 4)
    assert BITS == 4 or LOOP_STEPS
    assert STEPS * 256 * GROUPS == K and N % ROWS == 0 and N2 % ROWS == 0

    @flyc.kernel
    def mx4_gemv_1151_fused(
        a: fx.Tensor,
        q: fx.Tensor,
        s: fx.Tensor,
        db: fx.Tensor,
        y: fx.Tensor,
        y2: fx.Tensor,
    ):
        xp, qp, sp, dbp, yp, y2p = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (a, q, s, db, y, y2)
        ]
        tid = fx.thread_idx.x
        lane = tid % 32
        wk = tid // 32
        bx = fx.block_idx.x
        off = lane * GROUPS
        runs = [s_ * 32 * GROUPS + off for s_ in range_constexpr(STEPS)]
        accs = fx.make_rmem_tensor(M, fx.Float32)
        accs.fill(0)

        def load_w(row, run):
            if const_expr(BITS > 4):
                return load_mx(qp, row, run, K, GROUPS, BITS, _NT_LOAD_AUX)
            return _raw_load_i32(
                qp, row * ROW_BYTES + run * 4, 0, _NT_LOAD_AUX, GROUPS
            )

        def decode_groups(w_buf, sb):
            if const_expr(BITS > 4):
                v = decode_mx(w_buf, _scale14(sb), GROUPS, BITS)
                ps = [_bf16x2(v[2 * j], v[2 * j + 1]) for j in range(4 * GROUPS)]
                return [ps[4 * g : 4 * g + 4] for g in range_constexpr(GROUPS)]
            sc_state = _prep_scale(sb, DECODE)
            return (
                _decode_u32(w_buf[g], sc_state, DECODE) for g in range_constexpr(GROUPS)
            )

        if bx < NB1:
            row = bx * ROWS + wk
            if const_expr(LOOP_STEPS):
                w_buf = fx.make_rmem_tensor(W_DW, fx.Int32)
                s_buf = fx.make_rmem_tensor(1, fx.Int32)
                w0 = load_w(row, off)
                s0 = _load_elem(sp, row * SROW + off // 4, fx.Uint8).to(fx.Int32)
                for g in range_constexpr(W_DW):
                    w_buf[g] = w0[g]
                s_buf[0] = s0
                for st in range(STEPS - 1):
                    nxt_run = (st + 1) * (32 * GROUPS) + off
                    w_nxt = load_w(row, nxt_run)
                    s_nxt = _load_elem(
                        sp, row * SROW + nxt_run // 4, fx.Uint8
                    ).to(fx.Int32)
                    fx.rocdl.sched_barrier(0)
                    for g, ps in enumerate(decode_groups(w_buf, s_buf[0])):
                        xvs = [
                            _raw_load_v4i32(
                                xp, off * 16 + st * (K * 2 // STEPS), m * K * 2 + g * 16
                            )
                            for m in range_constexpr(M)
                        ]
                        for j in range_constexpr(4):
                            for m in range_constexpr(M):
                                accs[m] = _dot2_bf16(ps[j], xvs[m][j], accs[m])
                    fx.rocdl.sched_barrier(0)
                    for g in range_constexpr(W_DW):
                        w_buf[g] = w_nxt[g]
                    s_buf[0] = s_nxt
                for g, ps in enumerate(decode_groups(w_buf, s_buf[0])):
                    xvs = [
                        _raw_load_v4i32(
                            xp,
                            off * 16 + (STEPS - 1) * (K * 2 // STEPS),
                            m * K * 2 + g * 16,
                        )
                        for m in range_constexpr(M)
                    ]
                    for j in range_constexpr(4):
                        for m in range_constexpr(M):
                            accs[m] = _dot2_bf16(ps[j], xvs[m][j], accs[m])
            else:
                words = [
                    _raw_load_i32(
                        qp, row * ROW_BYTES + runs[s_] * 4, 0, _NT_LOAD_AUX, GROUPS
                    )
                    for s_ in range_constexpr(STEPS)
                ]
                scales = [
                    _load_elem(sp, row * SROW + runs[s_] // 4, fx.Uint8)
                    for s_ in range_constexpr(STEPS)
                ]
                fx.rocdl.sched_barrier(0)
                for s_ in range_constexpr(STEPS):
                    sc_state = _prep_scale(scales[s_].to(fx.Int32), DECODE)
                    for g in range_constexpr(GROUPS):
                        ps = _decode_u32(words[s_][g], sc_state, DECODE)
                        xvs = [
                            _raw_load_v4i32(
                                xp, off * 16, m * K * 2 + s_ * (K * 2 // STEPS) + g * 16
                            )
                            for m in range_constexpr(M)
                        ]
                        for j in range_constexpr(4):
                            for m in range_constexpr(M):
                                accs[m] = _dot2_bf16(ps[j], xvs[m][j], accs[m])
                    if const_expr(SCHED_STEP):
                        fx.rocdl.sched_barrier(0)
            for m in range_constexpr(M):
                v = accs[m]
                for j in range_constexpr(4):
                    v = v + v.shuffle_xor(8 >> j, 32)
                v = v + v.shuffle_xor(16, 32)
                if lane == 0:
                    _store(
                        yp,
                        m * N + row,
                        (v + fx.Float32(0.0)).to(fx.BFloat16),
                        fx.BFloat16,
                    )
        else:
            row2 = (bx - NB1) * ROWS + wk
            for s_ in range_constexpr(STEPS):
                wv = [
                    _raw_load_v4i32(
                        dbp,
                        row2 * (K * 2) + (runs[s_] + g) * 16,
                        0,
                        _NT_LOAD_AUX,
                    )
                    for g in range_constexpr(GROUPS)
                ]
                fx.rocdl.sched_barrier(0)
                for m in range_constexpr(M):
                    v = accs[m]
                    for g in range_constexpr(GROUPS):
                        xv = _raw_load_v4i32(
                            xp, off * 16, m * K * 2 + s_ * (K * 2 // STEPS) + g * 16
                        )
                        for j in range_constexpr(4):
                            v = _dot2_bf16(wv[g][j], xv[j], v)
                    accs[m] = v
            for m in range_constexpr(M):
                v = accs[m]
                for j in range_constexpr(4):
                    v = v + v.shuffle_xor(8 >> j, 32)
                v = v + v.shuffle_xor(16, 32)
                if lane == 0:
                    _store(
                        y2p,
                        m * N2 + row2,
                        (v + fx.Float32(0.0)).to(fx.BFloat16),
                        fx.BFloat16,
                    )

    @flyc.jit
    def run(
        a: fx.Tensor,
        q: fx.Tensor,
        s: fx.Tensor,
        db: fx.Tensor,
        y: fx.Tensor,
        y2: fx.Tensor,
        stream: fx.Stream,
    ):
        mx4_gemv_1151_fused(a, q, s, db, y, y2).launch(
            grid=(NB1 + NB2,), block=(32 * WAVES,), stream=stream
        )

    return functools.partial(_run_compiled, run)


# ----------------------------------------------------------------------------
# gfx1151 WMMA: mirrors lossless_pack/flydsl_wmma.py (M = 6..48, bit-exact)
# ----------------------------------------------------------------------------


def stagger_tiles(k: int) -> int:
    return {768: 4, 1536: 8, 3072: 16}[k]


@functools.cache
def _build_wmma_1151(
    M: int,
    N: int,
    K: int,
    SERIAL: int = 2,
    ROW_DW: int = 36,
    DECODE: str = "lut",
    X_LDS: bool = True,
    X_PREFETCH: bool = True,
):
    assert 1 <= M <= 48 and N % 16 == 0 and K % 256 == 0
    STAGGER = stagger_tiles(K)
    BM = M
    MT = (BM + 15) // 16
    NTILES = N // 16
    large = NTILES >= 512 and NTILES % 4 == 0
    WAVES = 4 if large else 1
    SAME_STAGGER = STAGGER > 1 and WAVES > 1 and NTILES % (WAVES * STAGGER) == 0
    USE_X_LDS = bool(X_LDS and SAME_STAGGER)
    PIPE = K == 3072
    HAS_ODD = STAGGER > 1
    STEPS = K // 256
    # 256 E2M1 nibbles = 128 bytes = 32 dwords per row plus bank padding.
    assert ROW_DW >= 32
    WAVE_DW = 16 * ROW_DW
    X_ROW_DW = 68  # 128 BF16 = 64 dwords + 4 pad
    X_BASE = WAVES * WAVE_DW
    TOTAL_DW = X_BASE + (M * X_ROW_DW if USE_X_LDS else 0)
    assert TOTAL_DW * 4 <= 65536
    THREADS = WAVES * 32
    X_TOTAL_CHUNKS = M * 16  # 128 BF16 = 16 v4i32 chunks per row
    X_ITERS = (X_TOTAL_CHUNKS + THREADS - 1) // THREADS
    ROW_BYTES = K // 2
    SROW = K // 32

    @flyc.kernel
    def mx4_wmma_1151(x: fx.Tensor, w: fx.Tensor, s: fx.Tensor, y: fx.Tensor):
        xp, wp, sp, yp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (x, w, s, y)
        ]
        shared = fx.SharedAllocator()
        if const_expr(USE_X_LDS):
            lds_spaces = ir.ArrayAttr.get(
                [ir.Attribute.parse("#gpu.address_space<workgroup>")]
            )
        smem_arr = shared.allocate(fx.Array[fx.Int32, TOTAL_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((TOTAL_DW,), (1,)))

        tid = fx.thread_idx.x
        wk = tid // 32
        lane = tid % 32
        cc = lane % 16
        half = lane // 16

        if const_expr(SAME_STAGGER):
            stg = fx.block_idx.x % STAGGER
            grp = fx.block_idx.x // STAGGER
            tile = (grp * WAVES + wk) * STAGGER + stg
        else:
            tile = fx.block_idx.x * WAVES + wk

        n = tile * 16 + cc
        wbase_lds = wk * WAVE_DW

        accs = [fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(MT)]
        for mt in range_constexpr(MT):
            accs[mt].fill(0)

        if const_expr(USE_X_LDS):
            x_lds_rows = [
                ((mt * 16 + cc) % M) * X_ROW_DW for mt in range_constexpr(MT)
            ]
        else:
            x_row_bytes = [((mt * 16 + cc) % M) * K * 2 for mt in range_constexpr(MT)]
        s_row = n * SROW
        k_start0 = (tile % STAGGER) * 128

        # 16 rows x 128 bytes (256 K values): 4 v4i32 loads/lane, 4 rows per load.
        r4 = lane // 8
        c8 = lane % 8
        ld256 = (tile * 16 + r4) * ROW_BYTES + c8 * 16
        st256 = wbase_lds + r4 * ROW_DW + c8 * 4

        # 16 rows x 64 bytes (128 K values): 2 v4i32 loads/lane, 8 rows per load.
        r8 = lane // 4
        c4 = lane % 4
        ld128 = (tile * 16 + r8) * ROW_BYTES + c4 * 16
        st128 = wbase_lds + r8 * ROW_DW + c4 * 4

        rd_lds_base = wbase_lds + cc * ROW_DW + half

        def issue_w256(k_start):
            k_bytes = k_start >> 1
            return [
                _raw_load_v4i32(wp, ld256 + k_bytes, q * 4 * ROW_BYTES, _NT_LOAD_AUX)
                for q in range_constexpr(4)
            ]

        def issue_w128(k_start):
            k_bytes = k_start >> 1
            return [
                _raw_load_v4i32(wp, ld128 + k_bytes, q * 8 * ROW_BYTES, _NT_LOAD_AUX)
                for q in range_constexpr(2)
            ]

        def issue_s256(k_start):
            return _raw_load_i32(sp, s_row + (k_start >> 5), 0, 0, 2)

        def issue_s128(k_start):
            return [_raw_load_u32(sp, s_row + (k_start >> 5), 0, 0)]

        def store_lds256(w_regs):
            for q in range_constexpr(4):
                fx.ptr_store(w_regs[q], smem_ptr + (st256 + q * 4 * ROW_DW))

        def store_lds128(w_regs):
            for q in range_constexpr(2):
                fx.ptr_store(w_regs[q], smem_ptr + (st128 + q * 8 * ROW_DW))

        def load_x128(k_start):
            regs = []
            k_bytes = k_start * 2
            for it in range_constexpr(X_ITERS):
                cid = it * THREADS + tid
                xr = cid // 16
                xc = cid % 16
                if const_expr((it + 1) * THREADS > X_TOTAL_CHUNKS):
                    xr = (xr < M).select(xr, fx.Int32(0))
                regs.append(_raw_load_v4i32(xp, xr * (K * 2) + k_bytes + xc * 16))
            return regs

        def store_x128(regs):
            for it in range_constexpr(X_ITERS):
                cid = it * THREADS + tid
                xr = cid // 16
                xc = cid % 16
                if const_expr((it + 1) * THREADS > X_TOTAL_CHUNKS):
                    if cid < X_TOTAL_CHUNKS:
                        fx.ptr_store(
                            regs[it], smem_ptr + (X_BASE + xr * X_ROW_DW + xc * 4)
                        )
                else:
                    fx.ptr_store(
                        regs[it], smem_ptr + (X_BASE + xr * X_ROW_DW + xc * 4)
                    )

        def lds8(off):
            return fx.Vector.from_elements(
                [smem[off + i] for i in range_constexpr(8)], fx.Int32
            )

        def barrier():
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        def decode_and_mma_128(s_word, w_j_off):
            for b in range_constexpr(4):
                sb = (s_word >> (b * 8)) & 255
                sc_state = _prep_scale(sb, DECODE)
                for sub in range_constexpr(2):
                    jl = b * 2 + sub
                    j = w_j_off + jl
                    w32 = smem[rd_lds_base + j * 2]
                    raw4 = _decode_u32(w32, sc_state, DECODE)
                    p_lo = []
                    p_hi = []
                    for t in range_constexpr(4):
                        d = raw4[t]
                        od = d.shuffle_xor(16, 32)
                        p_lo.append((half == 0).select(d, od))
                        p_hi.append((half == 0).select(od, d))
                    pairs = fx.Vector.from_elements(p_lo + p_hi, fx.Int32)
                    for mt in range_constexpr(MT):
                        a = lds8(X_BASE + x_lds_rows[mt] + jl * 8)
                        accs[mt].store(_wmma_bf16_gfx11(a, pairs, accs[mt].load()))
                    if const_expr(SERIAL and (j + 1) % SERIAL == 0):
                        fx.rocdl.sched_barrier(0)

        def decode_and_mma(k_start, s_words, nblks):
            # Each scale block covers 32 K values = 2 WMMA K16 slices.
            for b in range_constexpr(nblks * 2):
                sb = (s_words[b // 4] >> ((b % 4) * 8)) & 255
                sc_state = _prep_scale(sb, DECODE)
                for sub in range_constexpr(2):
                    j = b * 2 + sub
                    # half=0 decodes K [16j, 16j+8); half=1 decodes K [16j+8, 16j+16).
                    w32 = smem[rd_lds_base + j * 2]
                    raw4 = _decode_u32(w32, sc_state, DECODE)
                    p_lo = []
                    p_hi = []
                    for t in range_constexpr(4):
                        d = raw4[t]
                        od = d.shuffle_xor(16, 32)
                        p_lo.append((half == 0).select(d, od))
                        p_hi.append((half == 0).select(od, d))
                    pairs = fx.Vector.from_elements(p_lo + p_hi, fx.Int32)
                    for mt in range_constexpr(MT):
                        xoff = x_row_bytes[mt] + k_start * 2 + j * 32
                        x0 = _raw_load_v4i32(xp, xoff)
                        x1 = _raw_load_v4i32(xp, xoff, 16)
                        a = fx.Vector.from_elements(
                            [x0[0], x0[1], x0[2], x0[3], x1[0], x1[1], x1[2], x1[3]],
                            fx.Int32,
                        )
                        accs[mt].store(_wmma_bf16_gfx11(a, pairs, accs[mt].load()))
                    if const_expr(SERIAL and (j + 1) % SERIAL == 0):
                        fx.rocdl.sched_barrier(0)

        if const_expr(HAS_ODD):
            odd = (k_start0 & 255) != 0
            aligned = odd.select((k_start0 + 128) % K, k_start0)
            steps = odd.select(fx.Int32(STEPS - 1), fx.Int32(STEPS))
        else:
            aligned = fx.Int32(0)
            steps = fx.Int32(STEPS)

        if const_expr(USE_X_LDS):
            s_buf = fx.make_rmem_tensor(2, fx.Int32)

            def _xlds_prologue_odd():
                w0 = issue_w128(k_start0)
                s0 = issue_s128(k_start0)
                x0 = load_x128(k_start0)
                store_lds128(w0)
                store_x128(x0)
                barrier()
                wf = issue_w256(aligned)
                sf = issue_s256(aligned)
                if const_expr(X_PREFETCH):
                    xf = load_x128(aligned)
                fx.rocdl.sched_barrier(0)
                decode_and_mma_128(s0[0], 0)
                fx.rocdl.sched_barrier(0)
                if const_expr(not X_PREFETCH):
                    xf = load_x128(aligned)
                barrier()
                store_lds256(wf)
                store_x128(xf)
                s_buf[0] = sf[0]
                s_buf[1] = sf[1]
                barrier()

            def _xlds_prologue_even():
                wf = issue_w256(aligned)
                sf = issue_s256(aligned)
                xf = load_x128(aligned)
                store_lds256(wf)
                store_x128(xf)
                s_buf[0] = sf[0]
                s_buf[1] = sf[1]
                barrier()

            def _xlds_epilogue_odd():
                end = k_start0 - 128
                last = issue_w128(end)
                s_last = issue_s128(end)
                x_last = load_x128(end)
                barrier()
                store_lds128(last)
                store_x128(x_last)
                barrier()
                decode_and_mma_128(s_last[0], 0)

            if const_expr(PIPE):
                if const_expr(HAS_ODD):
                    if odd:
                        _xlds_prologue_odd()
                    else:
                        _xlds_prologue_even()
                else:
                    _xlds_prologue_even()

                for ii in range(steps - 1):
                    cur = (ii * 256 + aligned) % K
                    nxt = ((ii + 1) * 256 + aligned) % K
                    w_next = issue_w256(nxt)
                    s_next = issue_s256(nxt)
                    if const_expr(X_PREFETCH):
                        x_h1 = load_x128(cur + 128)
                    fx.rocdl.sched_barrier(0)
                    decode_and_mma_128(s_buf[0], 0)
                    fx.rocdl.sched_barrier(0)
                    if const_expr(not X_PREFETCH):
                        x_h1 = load_x128(cur + 128)
                    barrier()
                    store_x128(x_h1)
                    barrier()
                    if const_expr(X_PREFETCH):
                        x_next0 = load_x128(nxt)
                    fx.rocdl.sched_barrier(0)
                    decode_and_mma_128(s_buf[1], 8)
                    fx.rocdl.sched_barrier(0)
                    if const_expr(not X_PREFETCH):
                        x_next0 = load_x128(nxt)
                    barrier()
                    store_lds256(w_next)
                    store_x128(x_next0)
                    s_buf[0] = s_next[0]
                    s_buf[1] = s_next[1]
                    barrier()

                cur_last = ((steps - 1) * 256 + aligned) % K
                if const_expr(X_PREFETCH):
                    x_h1_last = load_x128(cur_last + 128)
                fx.rocdl.sched_barrier(0)
                decode_and_mma_128(s_buf[0], 0)
                fx.rocdl.sched_barrier(0)
                if const_expr(not X_PREFETCH):
                    x_h1_last = load_x128(cur_last + 128)
                barrier()
                store_x128(x_h1_last)
                barrier()
                decode_and_mma_128(s_buf[1], 8)
            else:
                if const_expr(HAS_ODD):
                    if odd:
                        w0 = issue_w128(k_start0)
                        s0 = issue_s128(k_start0)
                        x0 = load_x128(k_start0)
                        store_lds128(w0)
                        store_x128(x0)
                        barrier()
                        decode_and_mma_128(s0[0], 0)
                for ii in range(steps):
                    cur = (ii * 256 + aligned) % K
                    wc = issue_w256(cur)
                    sc_ = issue_s256(cur)
                    x_h0 = load_x128(cur)
                    barrier()
                    store_lds256(wc)
                    store_x128(x_h0)
                    barrier()
                    decode_and_mma_128(sc_[0], 0)
                    x_h1_np = load_x128(cur + 128)
                    barrier()
                    store_x128(x_h1_np)
                    barrier()
                    decode_and_mma_128(sc_[1], 8)

            if const_expr(HAS_ODD):  # noqa: SIM102
                if odd:
                    _xlds_epilogue_odd()
        elif const_expr(PIPE):
            s_buf = fx.make_rmem_tensor(2, fx.Int32)

            def _dir_prologue_odd():
                w0 = issue_w128(k_start0)
                s0 = issue_s128(k_start0)
                store_lds128(w0)
                wf = issue_w256(aligned)
                sf = issue_s256(aligned)
                fx.rocdl.sched_barrier(0)
                decode_and_mma(k_start0, s0, 2)
                fx.rocdl.sched_barrier(0)
                store_lds256(wf)
                s_buf[0] = sf[0]
                s_buf[1] = sf[1]

            def _dir_prologue_even():
                wf = issue_w256(aligned)
                sf = issue_s256(aligned)
                store_lds256(wf)
                s_buf[0] = sf[0]
                s_buf[1] = sf[1]

            def _dir_epilogue_odd():
                end = k_start0 - 128
                last = issue_w128(end)
                s_last = issue_s128(end)
                store_lds128(last)
                fx.rocdl.sched_barrier(0)
                decode_and_mma(end, s_last, 2)

            if const_expr(HAS_ODD):
                if odd:
                    _dir_prologue_odd()
                else:
                    _dir_prologue_even()
            else:
                _dir_prologue_even()

            for ii in range(steps - 1):
                cur = (ii * 256 + aligned) % K
                nxt = ((ii + 1) * 256 + aligned) % K
                w_next = issue_w256(nxt)
                s_next = issue_s256(nxt)
                fx.rocdl.sched_barrier(0)
                decode_and_mma(cur, [s_buf[0], s_buf[1]], 4)
                fx.rocdl.sched_barrier(0)
                store_lds256(w_next)
                s_buf[0] = s_next[0]
                s_buf[1] = s_next[1]
            decode_and_mma(((steps - 1) * 256 + aligned) % K, [s_buf[0], s_buf[1]], 4)
            if const_expr(HAS_ODD):  # noqa: SIM102
                if odd:
                    _dir_epilogue_odd()
        else:
            if odd:
                w0 = issue_w128(k_start0)
                s0 = issue_s128(k_start0)
                store_lds128(w0)
                fx.rocdl.sched_barrier(0)
                decode_and_mma(k_start0, s0, 2)
            for ii in range(steps):
                cur = (ii * 256 + aligned) % K
                wc = issue_w256(cur)
                sc_ = issue_s256(cur)
                store_lds256(wc)
                fx.rocdl.sched_barrier(0)
                decode_and_mma(cur, sc_, 4)
            if const_expr(HAS_ODD):  # noqa: SIM102
                if odd:
                    end = k_start0 - 128
                    last = issue_w128(end)
                    s_last = issue_s128(end)
                    store_lds128(last)
                    fx.rocdl.sched_barrier(0)
                    decode_and_mma(end, s_last, 2)

        for mt in range_constexpr(MT):
            for j in range_constexpr(8):
                if const_expr(mt * 16 + 2 * j < BM):
                    row_out = mt * 16 + 2 * j + half
                    if row_out < M:
                        _store(
                            yp,
                            row_out * N + n,
                            accs[mt][j].to(fx.BFloat16),
                            fx.BFloat16,
                        )

    @flyc.jit
    def go(x: fx.Tensor, w: fx.Tensor, s: fx.Tensor, y: fx.Tensor, stream: fx.Stream):
        mx4_wmma_1151(x, w, s, y).launch(
            grid=(NTILES // WAVES, 1), block=(WAVES * 32,), stream=stream
        )

    return functools.partial(_run_compiled, go)


# ----------------------------------------------------------------------------
# gfx1151 wide batches (M > 48): fixed K order 0..K, shared LDS X, dynamic M
# ----------------------------------------------------------------------------


@functools.cache
def _build_wide_1151(
    N: int,
    K: int,
    BM: int = 64,
    WAVES: int = 4,
    NT: int = 1,
    W_ROW_DW: int = 20,
    PREFETCH_X: bool = True,
    SERIAL: int = 1,
    DECODE: str = "lut",
):
    """Wide gfx1151 WMMA for M > 48 (e.g. M=64, 128). Fixed K order 0..K in
    128-steps -> deterministic and strictly row-invariant across all M > 48."""
    BK = 128
    MT = BM // 16
    COLS = WAVES * NT * 16
    assert N % COLS == 0 and K % BK == 0 and BM % 16 == 0
    STEPS = K // BK
    assert W_ROW_DW >= 16
    W_TILE_DW = 16 * W_ROW_DW
    W_WAVE_DW = NT * W_TILE_DW
    X_ROW_DW = 68  # 128 BF16 = 64 dwords + 4 pad
    X_BASE = WAVES * W_WAVE_DW
    TOTAL_DW = X_BASE + BM * X_ROW_DW
    assert TOTAL_DW * 4 <= 65536
    THREADS = WAVES * 32
    X_CHUNKS = BM * (BK // 8)
    assert X_CHUNKS % THREADS == 0
    X_ITERS = X_CHUNKS // THREADS
    ROW_BYTES = K // 2
    SROW = K // 32

    @flyc.kernel
    def mx4_wide_1151(
        x: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        y: fx.Tensor,
        m_dyn: fx.Int32,
    ):
        xp, wp, sp, yp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (x, w, s, y)
        ]
        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_arr = shared.allocate(fx.Array[fx.Int32, TOTAL_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((TOTAL_DW,), (1,)))

        tid = fx.thread_idx.x
        wave = tid // 32
        lane = tid % 32
        cc = lane % 16
        half = lane // 16
        r8 = lane // 4
        c4 = lane % 4
        tile0 = (fx.block_idx.x * WAVES + wave) * NT
        m_base = fx.block_idx.y * BM
        wbase = wave * W_WAVE_DW

        accs = [
            [fx.make_rmem_tensor(8, fx.Float32) for _ in range(NT)] for _ in range(MT)
        ]
        for mt in range_constexpr(MT):
            for nt in range_constexpr(NT):
                accs[mt][nt].fill(0)

        def issue_w(k_start):
            k_bytes = k_start >> 1
            k_sc = k_start >> 5
            out = []
            for nt in range_constexpr(NT):
                row_ld = (tile0 + nt) * 16 + r8
                regs = [
                    _raw_load_v4i32(
                        wp,
                        row_ld * ROW_BYTES + c4 * 16 + k_bytes,
                        g * 8 * ROW_BYTES,
                        _NT_LOAD_AUX,
                    )
                    for g in range_constexpr(2)
                ]
                s_word = _raw_load_u32(
                    sp, ((tile0 + nt) * 16 + cc) * SROW + k_sc, 0, 0
                )
                out.append((regs, s_word))
            return out

        def store_w(loaded):
            s_out = []
            for nt in range_constexpr(NT):
                regs, s_word = loaded[nt]
                base = wbase + nt * W_TILE_DW + r8 * W_ROW_DW + c4 * 4
                for g in range_constexpr(2):
                    fx.ptr_store(regs[g], smem_ptr + (base + g * 8 * W_ROW_DW))
                s_out.append(s_word)
            return s_out

        def load_x(k_start):
            regs = []
            k_bytes = k_start * 2
            for it in range_constexpr(X_ITERS):
                cid = it * THREADS + tid
                xr = m_base + cid // 16
                xr = (xr < m_dyn).select(xr, fx.Int32(0))
                regs.append(
                    _raw_load_v4i32(xp, xr * (K * 2) + k_bytes + (cid % 16) * 16)
                )
            return regs

        def store_x(regs):
            for it in range_constexpr(X_ITERS):
                cid = it * THREADS + tid
                fx.ptr_store(
                    regs[it],
                    smem_ptr + (X_BASE + (cid // 16) * X_ROW_DW + (cid % 16) * 4),
                )

        def lds8(off):
            return fx.Vector.from_elements(
                [smem[off + i] for i in range_constexpr(8)], fx.Int32
            )

        def mma(s_words):
            for b in range_constexpr(4):
                luts = [
                    _prep_scale((s_words[nt] >> (b * 8)) & 255, DECODE)
                    for nt in range_constexpr(NT)
                ]
                for sub in range_constexpr(2):
                    k16 = b * 2 + sub
                    for nt in range_constexpr(NT):
                        w32 = smem[
                            wbase + nt * W_TILE_DW + cc * W_ROW_DW + k16 * 2 + half
                        ]
                        raw4 = _decode_u32(w32, luts[nt], DECODE)
                        p_lo = []
                        p_hi = []
                        for t in range_constexpr(4):
                            d = raw4[t]
                            od = d.shuffle_xor(16, 32)
                            p_lo.append((half == 0).select(d, od))
                            p_hi.append((half == 0).select(od, d))
                        b_vec = fx.Vector.from_elements(p_lo + p_hi, fx.Int32)
                        for mt in range_constexpr(MT):
                            a_vec = lds8(
                                X_BASE + (mt * 16 + cc) * X_ROW_DW + k16 * 8
                            )
                            accs[mt][nt].store(
                                _wmma_bf16_gfx11(a_vec, b_vec, accs[mt][nt].load())
                            )
                    if const_expr(SERIAL and (k16 + 1) % SERIAL == 0):
                        fx.rocdl.sched_barrier(0)

        def barrier():
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        s_buf = fx.make_rmem_tensor(NT, fx.Int32)
        if const_expr(PREFETCH_X):
            s0 = store_w(issue_w(fx.Int32(0)))
            for nt in range_constexpr(NT):
                s_buf[nt] = s0[nt]
            store_x(load_x(fx.Int32(0)))
            barrier()
            for ii in range(STEPS - 1):
                x_nxt = load_x((ii + 1) * BK)
                w_nxt = issue_w((ii + 1) * BK)
                fx.rocdl.sched_barrier(0)
                mma([s_buf[nt] for nt in range_constexpr(NT)])
                fx.rocdl.sched_barrier(0)
                barrier()
                store_x(x_nxt)
                s_cur = store_w(w_nxt)
                for nt in range_constexpr(NT):
                    s_buf[nt] = s_cur[nt]
                barrier()
            mma([s_buf[nt] for nt in range_constexpr(NT)])
        else:
            s0 = store_w(issue_w(fx.Int32(0)))
            for nt in range_constexpr(NT):
                s_buf[nt] = s0[nt]
            for ii in range(STEPS - 1):
                xr = load_x(ii * BK)
                w_nxt = issue_w((ii + 1) * BK)
                barrier()
                store_x(xr)
                barrier()
                mma([s_buf[nt] for nt in range_constexpr(NT)])
                fx.rocdl.sched_barrier(0)
                s_cur = store_w(w_nxt)
                for nt in range_constexpr(NT):
                    s_buf[nt] = s_cur[nt]
            xr = load_x(fx.Int32((STEPS - 1) * BK))
            barrier()
            store_x(xr)
            barrier()
            mma([s_buf[nt] for nt in range_constexpr(NT)])

        for mt in range_constexpr(MT):
            for nt in range_constexpr(NT):
                n = (tile0 + nt) * 16 + cc
                for j in range_constexpr(8):
                    row = m_base + mt * 16 + 2 * j + half
                    if row < m_dyn:
                        _store(
                            yp,
                            row * N + n,
                            accs[mt][nt][j].to(fx.BFloat16),
                            fx.BFloat16,
                        )

    @flyc.jit
    def go(
        x: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        y: fx.Tensor,
        m_dyn: fx.Int32,
        grid_y: fx.Int32,
        stream: fx.Stream,
    ):
        mx4_wide_1151(x, w, s, y, m_dyn).launch(
            grid=(N // COLS, grid_y), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, go)


# ----------------------------------------------------------------------------
# gfx1201 WMMA: mirrors rdna_bf16_wmma.py (BK=128, stagger=24, M = 1..48)
# ----------------------------------------------------------------------------


@functools.cache
def _build_wmma_1201(
    M: int,
    N: int,
    K: int,
    BK: int = 128,
    STAGGER: int = 24,
    X_LDS: bool = False,
    DECODE: str = "lut",
    RAW_LDS: bool = True,
    W_ROW_DW_RAW: int = 18,
    SERIAL: int = 0,
):
    """gfx1201 decode WMMA matching rdna_bf16_wmma.py bit-for-bit (M = 1..48).

    RAW_LDS=True (default): stores packed MXFP4 in LDS (1.15 KB vs 4.35 KB),
    loads one int32 of 4 scale bytes per 128-K step, and decodes 8 nibbles per
    k16 slice interleaved with WMMA.
    RAW_LDS=False (ablation): decodes to BF16 during store_w like rdna_mx8_exact.
    """
    assert BK == 128 and N % 16 == 0 and K % BK == 0 and 1 <= M <= 48
    MT = (M + 15) // 16
    NTILES = N // 16
    STEPS = K // BK
    assert STAGGER >= 1 and (STAGGER == 1 or STEPS >= STAGGER)
    STG_STEP = max(1, STEPS // STAGGER)
    W_ROW_DW = W_ROW_DW_RAW if RAW_LDS else 68
    W_WAVE_DW = 16 * W_ROW_DW
    X_ROW_DW = 68
    X_EXTRA = M * X_ROW_DW if X_LDS else 0
    TOTAL_LDS_DW = W_WAVE_DW + X_EXTRA
    assert TOTAL_LDS_DW * 4 <= 65536
    THREADS_X = 32
    X_CHUNKS_PER_ROW = BK // 8
    X_TOTAL_CHUNKS = M * X_CHUNKS_PER_ROW
    X_LD_ITERS = (X_TOTAL_CHUNKS + THREADS_X - 1) // THREADS_X
    K16_SUBS = BK // 16
    X_ROW_BYTES = K * 2
    ROW_BYTES = K // 2
    SROW = K // 32

    @flyc.kernel
    def mx4_wmma_1201(x: fx.Tensor, w: fx.Tensor, s: fx.Tensor, y: fx.Tensor):
        xp, wp, sp, yp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (x, w, s, y)
        ]
        shared = fx.SharedAllocator()
        smem_arr = shared.allocate(fx.Array[fx.Int32, TOTAL_LDS_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((TOTAL_LDS_DW,), (1,)))

        lane = fx.thread_idx.x % 32
        cc = lane % 16
        half = lane // 16
        tile = fx.block_idx.x
        n = tile * 16 + cc
        xbase_lds = W_WAVE_DW

        accs = [fx.make_rmem_tensor(8, fx.Float32) for _ in range(MT)]
        for mt in range_constexpr(MT):
            accs[mt].fill(0)

        # 16 rows x 64 bytes (128 MXFP4 elements): 2 v4i32 loads/lane.
        # Each v4i32 load is 16 bytes = 32 nibbles = exactly 1 E8M0 scale block.
        r8 = lane // 4
        c4 = lane % 4
        w_ld_base = (tile * 16 + r8) * ROW_BYTES + c4 * 16
        if const_expr(RAW_LDS):
            w_st_base = r8 * W_ROW_DW + c4 * 4
            s_row = n * SROW
            rd_w_base = cc * W_ROW_DW + half
        else:
            w_st_base = r8 * W_ROW_DW + c4 * 16
            s_ld_base = (tile * 16 + r8) * SROW + c4
            rd_w_base = cc * W_ROW_DW + half * 4

        if const_expr(X_LDS):
            x_lds_rows = [
                (xbase_lds + ((mt * 16 + cc) % M) * X_ROW_DW)
                for mt in range_constexpr(MT)
            ]
        else:
            x_gmem_rows = [
                (((mt * 16 + cc) % M) * X_ROW_BYTES + (half * 16))
                for mt in range_constexpr(MT)
            ]

        if const_expr(STAGGER > 1):
            st0 = ((tile % STAGGER) * STG_STEP) % STEPS
        else:
            st0 = fx.Int32(0)

        def step_k(ii):
            if const_expr(STAGGER > 1):
                si = ii + st0
                si = (si >= STEPS).select(si - STEPS, si)
                return si * BK
            return ii * BK

        def issue_w(k_start):
            k_bytes = k_start >> 1
            k_sc = k_start >> 5
            regs = [
                _raw_load_v4i32(wp, w_ld_base + k_bytes, g * 8 * ROW_BYTES, _NT_LOAD_AUX)
                for g in range_constexpr(2)
            ]
            if const_expr(RAW_LDS):
                s_word = _raw_load_u32(sp, s_row + k_sc, 0, 0)
                return regs, s_word
            scales = [
                _load_elem(sp, s_ld_base + g * 8 * SROW + k_sc, fx.Uint8)
                for g in range_constexpr(2)
            ]
            return regs, scales

        def store_w(loaded):
            if const_expr(RAW_LDS):
                regs, s_word = loaded
                for g in range_constexpr(2):
                    fx.ptr_store(regs[g], smem_ptr + (w_st_base + g * 8 * W_ROW_DW))
                return s_word
            regs, scales = loaded
            for g in range_constexpr(2):
                sc_state = _prep_scale(scales[g].to(fx.Int32), DECODE)
                for i in range_constexpr(4):
                    p01, p23, p45, p67 = _decode_u32(regs[g][i], sc_state, DECODE)
                    fx.ptr_store(
                        fx.Vector.from_elements([p01, p23, p45, p67], fx.Int32),
                        smem_ptr + (w_st_base + g * 8 * W_ROW_DW + i * 4),
                    )
            return fx.Int32(0)

        def load_x_to_lds(k_col):
            k_bytes = k_col * 2
            for b_start in range_constexpr(0, X_LD_ITERS, 4):
                b_end = min(b_start + 4, X_LD_ITERS)
                x_regs = []
                for it in range_constexpr(b_start, b_end):
                    cid = it * THREADS_X + lane
                    xr = cid // X_CHUNKS_PER_ROW
                    xc = cid % X_CHUNKS_PER_ROW
                    xr_c = (xr < M).select(xr, fx.Int32(0))
                    x_regs.append(
                        _raw_load_v4i32(
                            xp, xr_c * X_ROW_BYTES + k_bytes + xc * 16, 0, 0
                        )
                    )
                for j, it in enumerate(range(b_start, b_end)):
                    cid = it * THREADS_X + lane
                    xr = cid // X_CHUNKS_PER_ROW
                    xc = cid % X_CHUNKS_PER_ROW
                    if cid < X_TOTAL_CHUNKS:
                        fx.ptr_store(
                            x_regs[j],
                            smem_ptr + (xbase_lds + xr * X_ROW_DW + xc * 4),
                        )

        def load_x_direct(k_col):
            k_bytes = k_col * 2
            x_cur = []
            for k16 in range_constexpr(K16_SUBS):
                x_sub = []
                for mt in range_constexpr(MT):
                    x_sub.append(
                        _raw_load_v4i32(xp, x_gmem_rows[mt] + k_bytes, k16 * 32, 0)
                    )
                x_cur.append(x_sub)
            return x_cur

        def load_a_lds(mt, k16):
            off = x_lds_rows[mt] + k16 * 8 + half * 4
            return fx.Vector.from_elements(
                [smem[off + i] for i in range_constexpr(4)], fx.Int32
            )

        def load_b_bf16_lds(k16):
            off = rd_w_base + k16 * 8
            return fx.Vector.from_elements(
                [smem[off + i] for i in range_constexpr(4)], fx.Int32
            )

        def mma_step_lds(s_word):
            if const_expr(RAW_LDS):
                for b in range_constexpr(4):
                    sc_state = _prep_scale((s_word >> (b * 8)) & 255, DECODE)
                    for sub in range_constexpr(2):
                        k16 = b * 2 + sub
                        w32 = smem[rd_w_base + k16 * 2]
                        p01, p23, p45, p67 = _decode_u32(w32, sc_state, DECODE)
                        b_vec = fx.Vector.from_elements([p01, p23, p45, p67], fx.Int32)
                        for mt in range_constexpr(MT):
                            a_vec = load_a_lds(mt, k16)
                            accs[mt].store(
                                _wmma_bf16_rdna(a_vec, b_vec, accs[mt].load())
                            )
                        if const_expr(SERIAL and (k16 + 1) % SERIAL == 0):
                            fx.rocdl.sched_barrier(0)
            else:
                for k16 in range_constexpr(K16_SUBS):
                    b_vec = load_b_bf16_lds(k16)
                    for mt in range_constexpr(MT):
                        a_vec = load_a_lds(mt, k16)
                        accs[mt].store(_wmma_bf16_rdna(a_vec, b_vec, accs[mt].load()))

        def mma_step_direct(x_cur, s_word):
            if const_expr(RAW_LDS):
                for b in range_constexpr(4):
                    sc_state = _prep_scale((s_word >> (b * 8)) & 255, DECODE)
                    for sub in range_constexpr(2):
                        k16 = b * 2 + sub
                        w32 = smem[rd_w_base + k16 * 2]
                        p01, p23, p45, p67 = _decode_u32(w32, sc_state, DECODE)
                        b_vec = fx.Vector.from_elements([p01, p23, p45, p67], fx.Int32)
                        for mt in range_constexpr(MT):
                            accs[mt].store(
                                _wmma_bf16_rdna(x_cur[k16][mt], b_vec, accs[mt].load())
                            )
                        if const_expr(SERIAL and (k16 + 1) % SERIAL == 0):
                            fx.rocdl.sched_barrier(0)
            else:
                for k16 in range_constexpr(K16_SUBS):
                    b_vec = load_b_bf16_lds(k16)
                    for mt in range_constexpr(MT):
                        accs[mt].store(
                            _wmma_bf16_rdna(x_cur[k16][mt], b_vec, accs[mt].load())
                        )

        s_buf = fx.make_rmem_tensor(1, fx.Int32)
        k0 = step_k(fx.Int32(0))
        s_buf[0] = store_w(issue_w(k0))

        for ii in range(STEPS - 1):
            k_cur = step_k(ii)
            k_nxt = step_k(ii + 1)
            if const_expr(X_LDS):
                load_x_to_lds(k_cur)
                fx.rocdl.sched_barrier(0)
                w_nxt = issue_w(k_nxt)
                fx.rocdl.sched_barrier(0)
                mma_step_lds(s_buf[0])
                fx.rocdl.sched_barrier(0)
                s_buf[0] = store_w(w_nxt)
                fx.rocdl.sched_barrier(0)
            else:
                x_cur = load_x_direct(k_cur)
                fx.rocdl.sched_barrier(0)
                w_nxt = issue_w(k_nxt)
                fx.rocdl.sched_barrier(0)
                mma_step_direct(x_cur, s_buf[0])
                fx.rocdl.sched_barrier(0)
                s_buf[0] = store_w(w_nxt)

        k_last = step_k(fx.Int32(STEPS - 1))
        if const_expr(X_LDS):
            load_x_to_lds(k_last)
            fx.rocdl.sched_barrier(0)
            mma_step_lds(s_buf[0])
        else:
            x_last = load_x_direct(k_last)
            fx.rocdl.sched_barrier(0)
            mma_step_direct(x_last, s_buf[0])

        for mt in range_constexpr(MT):
            for j in range_constexpr(8):
                row_out = mt * 16 + half * 8 + j
                if row_out < M:
                    _store(
                        yp,
                        row_out * N + n,
                        accs[mt][j].to(fx.BFloat16),
                        fx.BFloat16,
                    )

    @flyc.jit
    def go(x: fx.Tensor, w: fx.Tensor, s: fx.Tensor, y: fx.Tensor, stream: fx.Stream):
        mx4_wmma_1201(x, w, s, y).launch(grid=(NTILES,), block=(32,), stream=stream)

    return functools.partial(_run_compiled, go)


# ----------------------------------------------------------------------------
# gfx1201 wide batches (M > 48): fixed K order 0..K, shared LDS X, dynamic M
# ----------------------------------------------------------------------------


@functools.cache
def _build_wide_1201(
    N: int,
    K: int,
    BM: int = 64,
    WAVES: int = 8,
    NT: int = 1,
    W_ROW_DW: int = 18,
    PREFETCH_X: bool = True,
    DECODE: str = "lut",
    SERIAL: int = 0,
):
    """Wide gfx1201 WMMA for M > 48 (e.g. M=64, 128). Fixed K order 0..K in
    128-steps -> deterministic and strictly row-invariant across all M > 48.
    Stores packed MXFP4 in LDS so WAVES=8 uses only 26.6 KB LDS (2 WGs/WGP)."""
    BK = 128
    MT = BM // 16
    COLS = WAVES * NT * 16
    assert N % COLS == 0 and K % BK == 0 and BM % 16 == 0
    STEPS = K // BK
    assert W_ROW_DW >= 16
    W_TILE_DW = 16 * W_ROW_DW
    W_WAVE_DW = NT * W_TILE_DW
    X_ROW_DW = 68
    X_BASE = WAVES * W_WAVE_DW
    TOTAL_DW = X_BASE + BM * X_ROW_DW
    assert TOTAL_DW * 4 <= 65536
    THREADS = WAVES * 32
    X_CHUNKS = BM * (BK // 8)
    assert X_CHUNKS % THREADS == 0
    X_ITERS = X_CHUNKS // THREADS
    ROW_BYTES = K // 2
    SROW = K // 32

    @flyc.kernel
    def mx4_wide_1201(
        x: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        y: fx.Tensor,
        m_dyn: fx.Int32,
    ):
        xp, wp, sp, yp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (x, w, s, y)
        ]
        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_arr = shared.allocate(fx.Array[fx.Int32, TOTAL_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((TOTAL_DW,), (1,)))

        tid = fx.thread_idx.x
        wave = tid // 32
        lane = tid % 32
        cc = lane % 16
        half = lane // 16
        r8 = lane // 4
        c4 = lane % 4
        tile0 = (fx.block_idx.x * WAVES + wave) * NT
        m_base = fx.block_idx.y * BM
        wbase = wave * W_WAVE_DW

        accs = [
            [fx.make_rmem_tensor(8, fx.Float32) for _ in range(NT)] for _ in range(MT)
        ]
        for mt in range_constexpr(MT):
            for nt in range_constexpr(NT):
                accs[mt][nt].fill(0)

        def issue_w(k_start):
            k_bytes = k_start >> 1
            k_sc = k_start >> 5
            out = []
            for nt in range_constexpr(NT):
                row_ld = (tile0 + nt) * 16 + r8
                regs = [
                    _raw_load_v4i32(
                        wp,
                        row_ld * ROW_BYTES + c4 * 16 + k_bytes,
                        g * 8 * ROW_BYTES,
                        _NT_LOAD_AUX,
                    )
                    for g in range_constexpr(2)
                ]
                s_word = _raw_load_u32(
                    sp, ((tile0 + nt) * 16 + cc) * SROW + k_sc, 0, 0
                )
                out.append((regs, s_word))
            return out

        def store_w(loaded):
            s_out = []
            for nt in range_constexpr(NT):
                regs, s_word = loaded[nt]
                base = wbase + nt * W_TILE_DW + r8 * W_ROW_DW + c4 * 4
                for g in range_constexpr(2):
                    fx.ptr_store(regs[g], smem_ptr + (base + g * 8 * W_ROW_DW))
                s_out.append(s_word)
            return s_out

        def load_x(k_start):
            regs = []
            k_bytes = k_start * 2
            for it in range_constexpr(X_ITERS):
                cid = it * THREADS + tid
                xr = m_base + cid // 16
                xr = (xr < m_dyn).select(xr, fx.Int32(0))
                regs.append(
                    _raw_load_v4i32(xp, xr * (K * 2) + k_bytes + (cid % 16) * 16)
                )
            return regs

        def store_x(regs):
            for it in range_constexpr(X_ITERS):
                cid = it * THREADS + tid
                fx.ptr_store(
                    regs[it],
                    smem_ptr + (X_BASE + (cid // 16) * X_ROW_DW + (cid % 16) * 4),
                )

        def lds4(off):
            return fx.Vector.from_elements(
                [smem[off + i] for i in range_constexpr(4)], fx.Int32
            )

        def mma(s_words):
            for b in range_constexpr(4):
                luts = [
                    _prep_scale((s_words[nt] >> (b * 8)) & 255, DECODE)
                    for nt in range_constexpr(NT)
                ]
                for sub in range_constexpr(2):
                    k16 = b * 2 + sub
                    bs = []
                    for nt in range_constexpr(NT):
                        w32 = smem[
                            wbase + nt * W_TILE_DW + cc * W_ROW_DW + k16 * 2 + half
                        ]
                        p01, p23, p45, p67 = _decode_u32(w32, luts[nt], DECODE)
                        bs.append(
                            fx.Vector.from_elements([p01, p23, p45, p67], fx.Int32)
                        )
                    for mt in range_constexpr(MT):
                        a = lds4(X_BASE + (mt * 16 + cc) * X_ROW_DW + k16 * 8 + half * 4)
                        for nt in range_constexpr(NT):
                            accs[mt][nt].store(
                                _wmma_bf16_rdna(a, bs[nt], accs[mt][nt].load())
                            )
                    if const_expr(SERIAL and (k16 + 1) % SERIAL == 0):
                        fx.rocdl.sched_barrier(0)

        def barrier():
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        s_buf = fx.make_rmem_tensor(NT, fx.Int32)
        if const_expr(PREFETCH_X):
            s0 = store_w(issue_w(fx.Int32(0)))
            for nt in range_constexpr(NT):
                s_buf[nt] = s0[nt]
            store_x(load_x(fx.Int32(0)))
            barrier()
            for ii in range(STEPS - 1):
                x_nxt = load_x((ii + 1) * BK)
                w_nxt = issue_w((ii + 1) * BK)
                fx.rocdl.sched_barrier(0)
                mma([s_buf[nt] for nt in range_constexpr(NT)])
                fx.rocdl.sched_barrier(0)
                barrier()
                store_x(x_nxt)
                s_cur = store_w(w_nxt)
                for nt in range_constexpr(NT):
                    s_buf[nt] = s_cur[nt]
                barrier()
            mma([s_buf[nt] for nt in range_constexpr(NT)])
        else:
            s0 = store_w(issue_w(fx.Int32(0)))
            for nt in range_constexpr(NT):
                s_buf[nt] = s0[nt]
            for ii in range(STEPS - 1):
                xr = load_x(ii * BK)
                w_nxt = issue_w((ii + 1) * BK)
                barrier()
                store_x(xr)
                barrier()
                mma([s_buf[nt] for nt in range_constexpr(NT)])
                fx.rocdl.sched_barrier(0)
                s_cur = store_w(w_nxt)
                for nt in range_constexpr(NT):
                    s_buf[nt] = s_cur[nt]
            xr = load_x(fx.Int32((STEPS - 1) * BK))
            barrier()
            store_x(xr)
            barrier()
            mma([s_buf[nt] for nt in range_constexpr(NT)])

        for mt in range_constexpr(MT):
            for nt in range_constexpr(NT):
                n = (tile0 + nt) * 16 + cc
                for j in range_constexpr(8):
                    row = m_base + mt * 16 + half * 8 + j
                    if row < m_dyn:
                        _store(
                            yp,
                            row * N + n,
                            accs[mt][nt][j].to(fx.BFloat16),
                            fx.BFloat16,
                        )

    @flyc.jit
    def go(
        x: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        y: fx.Tensor,
        m_dyn: fx.Int32,
        grid_y: fx.Int32,
        stream: fx.Stream,
    ):
        mx4_wide_1201(x, w, s, y, m_dyn).launch(
            grid=(N // COLS, grid_y), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, go)


# ----------------------------------------------------------------------------
# Host entry points
# ----------------------------------------------------------------------------


def _args(x, weight, scales, y):
    return (
        x.contiguous().view(-1).view(torch.int32),
        weight.view(torch.uint8).view(-1).view(torch.int32),
        scales.view(-1),
        y.view(-1),
        torch.cuda.current_stream(),
    )


def _wide_args(x, weight, scales, y, m, bm):
    return (
        x.contiguous().view(-1).view(torch.int32),
        weight.view(torch.uint8).view(-1).view(torch.int32),
        scales.view(-1),
        y.view(-1),
        int(m),
        (int(m) + bm - 1) // bm,
        torch.cuda.current_stream(),
    )


def operands_ok(x: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor) -> bool:
    if weight.ndim != 2 or scales.ndim != 2:
        return False
    n, k_half = weight.shape
    k = 2 * k_half
    return (
        k % 1024 == 0
        and n % 16 == 0
        and x.dtype == torch.bfloat16
        and x.shape[-1] == k
        and weight.dtype == torch.uint8
        and weight.is_contiguous()
        and scales.dtype == torch.uint8
        and scales.is_contiguous()
        and scales.shape == (n, k // 32)
        and n * k_half < 2**31
    )


def rdna_mx4_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    *,
    decode_graph: bool | None = None,
) -> torch.Tensor | None:
    """MXFP4 W4A16 GDP-input projection (BF16 output) for gfx1151 and gfx1201.

    Returns None outside the covered GDP shapes. The caller must check
    `scales_exact(weight, scales)` once per weight at load time.
    """
    if not operands_ok(x, weight, scales):
        return None
    n, k_half = weight.shape
    k = 2 * k_half
    m = x.numel() // k
    if m <= 0:
        return None
    if on_gfx1201():
        config = _GFX1201_CONFIG.get((n, k))
        if config is None:
            return None
        bk, stagger, _waves_k = config
        if decode_graph is None:
            from vllm.model_executor.kernels.linear.mxfp8.rdna import _use_decode_wmma

            decode_graph = _use_decode_wmma(m)
        y = x.new_empty((m, n), dtype=torch.bfloat16)
        if m > 48 or not decode_graph:
            bm = 64
            kernel = _build_wide_1201(n, k, bm, 4, 1, 18, True)
            kernel(*_wide_args(x, weight, scales, y, m, bm))
            return y.view(*x.shape[:-1], n)
        kernel = _build_wmma_1201(m, n, k, bk, stagger, bk == 128 and m > 32)
        kernel(*_args(x, weight, scales, y))
        return y.view(*x.shape[:-1], n)
    if on_gfx1151():
        if (n, k) != _GFX1151_GDP:
            return None
        y = x.new_empty((m, n), dtype=torch.bfloat16)
        if m <= 5:
            _build_gemv_1151(m, n, k)(*_args(x, weight, scales, y))
        elif m <= 48:
            _build_wmma_1151(m, n, k)(*_args(x, weight, scales, y))
        else:
            bm = 64
            _build_wide_1151(n, k, bm)(*_wide_args(x, weight, scales, y, m, bm))
        return y.view(*x.shape[:-1], n)
    return None


def rdna_mx4_gdp_fused_1151(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    db: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Optional fused gfx1151 M=1..5 GDP + BF16 decay/beta pair (wvSplitK order)."""
    if (
        not on_gfx1151()
        or not operands_ok(x, weight, scales)
        or db.ndim != 2
        or db.dtype != torch.bfloat16
        or not db.is_contiguous()
    ):
        return None
    n, k_half = weight.shape
    k = 2 * k_half
    n2 = db.shape[0]
    m = x.numel() // k
    if (n, k) != _GFX1151_GDP or db.shape[1] != k or n2 % 4 != 0 or not (1 <= m <= 5):
        return None
    y = x.new_empty((m, n), dtype=torch.bfloat16)
    y2 = x.new_empty((m, n2), dtype=torch.bfloat16)
    _build_gemv_1151_fused(m, n, n2, k)(
        x.contiguous().view(-1).view(torch.int32),
        weight.view(torch.uint8).view(-1).view(torch.int32),
        scales.view(-1),
        db.view(-1).view(torch.int32),
        y.view(-1),
        y2.view(-1),
        torch.cuda.current_stream(),
    )
    return y.view(*x.shape[:-1], n), y2.view(*x.shape[:-1], n2)


@torch.no_grad()
def scales_exact(
    weight: torch.Tensor, scales: torch.Tensor, *, scale_max: int = SCALE_MAX
) -> bool:
    """True when every block decodes bit-exact to normal BF16 (or signed zero)."""
    n, k_half = weight.shape
    k = 2 * k_half
    q = weight.view(torch.uint8).view(n, k // 32, 16)
    zero = (((q & 0x07) == 0) & ((q & 0x70) == 0)).all(-1)
    ok_nz = (scales >= SCALE_MIN) & (scales <= scale_max)
    ok_z = zero & (scales != 255)
    return bool((ok_nz | ok_z).all())
