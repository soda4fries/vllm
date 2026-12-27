# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight-only MXFP4 dense FFN (W1, W2) for gfx1151 and gfx1201.

Each kernel is the released RDNA MXFP8 kernel for the same shape and batch
width with only its weight loader replaced. E2M1 times an E8M0 scale in
[SCALE_MIN, SCALE_MAX] is exact in BF16 and FP32, so the FMA or WMMA operands
are the bits the released MXFP8 kernel reads from the same values stored as
E4M3FN. Tiles, K order, staggers, split-K and reductions are unchanged, so
the output equals the released dispatch on the dequantized weight bit for bit.

Released dispatch mirrored (rdna._rdna_mxfp8_linear with the locked profiles):

  gfx1201 (invariant) M<=48 graph   rdna_wmma._build_mxfp8_wmma
  gfx1201 M>48 or eager             rdna._skinny_gemm via rdna._wide_wmma
                                    (same K order as the decode WMMA)
  gfx1151 M<=7                      rdna_flydsl._build_mxfp8 (GEMV)
  gfx1151 W1 (N>=12288) M8-16       rdna._skinny_gemm panel path (FlyDSL rot32)
  gfx1151 W1 M17-48, W2 M8-48       rdna_wmma._build_mxfp8_wmma (W2 panel config)
  gfx1151 M>48                      expand to BF16, then F.linear

Weights stay in the canonical MXFP4 layout: uint8 [N, K/2] (even K in the low
nibble) and uint8 E8M0 scales [N, K/32]. No repack and no extra copy.

W1's ReLU^2 is fused through a 65536-entry BF16 table that the released
`clamped_relu2` fills once per device, so the fused output equals the
released W1 -> clamped_relu2 sequence by construction.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl.expr import const_expr, range_constexpr

from vllm import envs
from vllm.model_executor.kernels.linear.mxfp8.rdna_flydsl import (
    _NT_LOAD_AUX,
    _fma_x16,
    _load_elem,
    _raw_load_i32,
    _raw_load_v4i32,
    _store,
)
from vllm.model_executor.kernels.linear.mxfp8.rdna_wmma import (
    _build_splitk_reduce,
    _select_config,
    _wmma_bf16,
)
from vllm.platforms.rocm import on_gfx1151, on_gfx1201
from vllm.triton_utils import tl, triton
from vllm.triton_utils import tldevice as libdevice
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

_GFX12 = on_gfx1201()
# Nonzero blocks: E2M1 x 2^(s-127) stays a normal FP32/BF16 number and the
# 2^(s-113) decode scale stays finite. Zero blocks may use any scale <= MAX.
SCALE_MIN = 8
SCALE_MAX = 240
_SIGN2 = 0x80008000 - (1 << 32)
_SIGN4 = 0x80808080 - (1 << 32)
# E2M1 code -> E4M3FN byte with the same value (tests and the bench reference).
E2M1_TO_E4M3 = (0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C,
                0x80, 0xB0, 0xB8, 0xBC, 0xC0, 0xC4, 0xC8, 0xCC)  # fmt: skip


def scales_exact(weight: torch.Tensor, scales: torch.Tensor) -> bool:
    """Check the exact-decode precondition once at load time."""
    n, k_half = weight.shape
    nz = ((weight & 0x77) != 0).view(n, k_half // 16, 16).any(-1)
    s = scales.to(torch.int32)
    return bool((s <= SCALE_MAX).all() and ((s >= SCALE_MIN) | ~nz).all())


# ----------------------------------------------------------------------------
# Exact E2M1 x E8M0 decode
# ----------------------------------------------------------------------------


def _scale14(sb):
    """2^(s - 113): rescales the E2M1 x 2^-14 decode to E2M1 x 2^(s - 127)."""
    return (((sb & 255) + 14) << 23).bitcast(fx.Float32)


def _cvt_f32_bf8(word, sel: int):
    return fx.Float32(
        llvm.call_intrinsic(
            fx.Float32.ir_type,
            "llvm.amdgcn.cvt.f32.bf8",
            [fx.Int32(word).ir_value(), fx.Int32(sel).ir_value()],
            [],
            [],
        )
    )


def _nibbles_f32(w, scale, portable=False):
    """Eight E2M1 nibbles of one dword (K order, low nibble first) -> FP32.

    gfx12: each nibble becomes an E5M2 byte (sign | magnitude << 1) whose
    hardware conversion is E2M1 x 2^-14. gfx11: the magnitude goes to F16
    bits 9-11 and the sign to bit 15, the same value as an F16. Both exact.
    """
    if const_expr(_GFX12 and not portable):
        ev = ((w & 0x07070707) << 1) | ((w & 0x08080808) << 4)
        od = ((w >> 3) & 0x0E0E0E0E) | (w & _SIGN4)
        out = []
        for j in range_constexpr(4):
            out.append(_cvt_f32_bf8(ev, j) * scale)
            out.append(_cvt_f32_bf8(od, j) * scale)
        return out
    pairs = (
        ((w << 9) & 0x0E000E00) | ((w << 12) & _SIGN2),
        ((w << 5) & 0x0E000E00) | ((w << 8) & _SIGN2),
        ((w << 1) & 0x0E000E00) | ((w << 4) & _SIGN2),
        ((w >> 3) & 0x0E000E00) | (w & _SIGN2),
    )
    lo = [p.to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * scale for p in pairs]
    hi = [
        (p >> 16).to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * scale for p in pairs
    ]
    return lo + hi


def _e2mx_half(low, top, scale, bits: int):
    """Eight E2M2 (bits 5) or E2M3 (bits 6) weights -> FP32 in K order, exact.

    The magnitude lands below F16 bit 12 and the sign in bit 15, so the F16 value
    is the weight x 2^-14, subnormals included. `load_mx` aligns `top`.
    """
    lo, hi = [], []
    for q in range_constexpr(4):
        left = (8 if bits == 5 else 7) - 4 * q
        mag = (low << left if left > 0 else low >> -left) & (
            0x0F000F00 if bits == 5 else 0x07800780
        )
        d = mag | ((top << q) & ((0x80008000 if bits == 5 else 0x88008800) - (1 << 32)))
        lo.append(d.to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * scale)
        hi.append((d >> 16).to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * scale)
    if const_expr(bits == 5):
        return lo + hi
    return [v for pair in zip(lo, hi) for v in pair]


def load_mx(ptr, row, run, K: int, RUNS: int, bits: int, aux):
    """Low words of RUNS runs of 8 weights from `pack_mx`, then their top bits."""
    if const_expr(bits == 6):
        rec = _raw_load_i32(ptr, (row * (K // 16) + run // 2) * 12, 0, aux, 3)
        if const_expr(RUNS == 2):
            return [rec[0], rec[1], rec[2]]
        odd = run % 2
        return [(odd == 0).select(rec[0], rec[1]), rec[2] << (8 * odd)]
    half = (run // 2) % 2
    first = half == 0
    rec = _raw_load_i32(ptr, (row * (K // 32) + run // 4) * 20 + 8 * half, 0, aux, 3)
    if const_expr(RUNS == 2):
        low = [fx.Int32(first.select(rec[g], rec[g + 1])) for g in range_constexpr(2)]
    else:
        at = half + run % 2
        low = [(at == 0).select(rec[0], (at == 1).select(rec[1], rec[2]))]
    sign = fx.Int32(first.select(rec[2], rec[0]))
    return low + [sign << (8 * half + 4 * (run % 2))]


def decode_mx(words, scale, RUNS: int, bits: int):
    out = []
    for g in range_constexpr(RUNS):
        out += _e2mx_half(words[g], words[RUNS] << (4 * bits - 16) * g, scale, bits)
    return out


def pack_mx(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """uint8 codes [N, K] with the sign on top -> packed rows.

    4 bits: nibbles, even K low. 5 bits (E2M2): records of 32 weights, one word of
    signs between two pairs of magnitude words, so 16 weights and their signs are
    one load. 6 bits (E2M3): records of 16 weights, two words of low nibbles and one
    of sign and top exponent bits.
    """
    n, k = codes.shape
    if bits < 6:
        low = codes & 15
        low = low[:, ::2] | (low[:, 1::2] << 4)
        if bits == 4:
            return low
        i = torch.arange(32, device=codes.device)
        at = 15 + 16 * (i // 4 % 2) - (i // 8 % 2 * 4 + i % 4) - 8 * (i // 16)
        sign = ((codes >> 4).view(n, -1, 32).long() << at).sum(-1)
    else:
        c = codes.view(n, -1, 2, 4, 2).long()  # half, q, pair
        q = torch.arange(4, device=c.device)[:, None]
        odd = 16 * torch.arange(2, device=c.device)
        low = ((c & 15) << (4 * q + odd)).sum((-1, -2))
        half = torch.tensor([8, 0], device=c.device)[:, None, None]
        top = ((c >> 5) << (7 - q)) | (((c >> 4) & 1) << (3 - q))
        top = (top << (half + odd)).sum((-1, -2, -3))
        sign = torch.cat((low, top[..., None]), -1)
    word = torch.where(sign >= 1 << 31, sign - (1 << 32), sign).int()
    word = word.contiguous().view(torch.uint8).view(n, -1)
    if bits == 6:
        return word
    low, word = low.contiguous().view(n, -1, 16), word.view(n, -1, 4)
    return torch.cat((low[..., :8], word, low[..., 8:]), -1).view(n, -1)


def _perm(src0, src1, sel):
    return fx.rocdl.perm_b32(src0, src1, sel)


def _byte_tables(sb):
    """Per-block BF16 low and high bytes of E2M1 magnitude 0..7 times 2^(s-127).

    Magnitude 1 is 2^(s-128); magnitude m >= 2 adds m * 0x40 to its BF16 bits.
    """
    b = ((sb & 255) - 1) << 7
    d01 = b << 16
    bb = b | d01
    d23, d45, d67 = bb + 0x00C00080, bb + 0x01400100, bb + 0x01C00180
    return (
        _perm(d23, d01, 0x06040200),
        _perm(d23, d01, 0x07050301),
        _perm(d67, d45, 0x06040200),
        _perm(d67, d45, 0x07050301),
    )


def _nibbles_bf16x2(w, tabs):
    """Eight E2M1 nibbles -> four dwords of BF16 pairs in K order (exact)."""
    lo, hi, lo2, hi2 = tabs
    se = w & 0x07070707
    so = (w >> 4) & 0x07070707
    le = _perm(lo2, lo, se)
    he = _perm(hi2, hi, se) | ((w & 0x08080808) << 4)
    lo_ = _perm(lo2, lo, so)
    ho = _perm(hi2, hi, so) | (w & _SIGN4)
    e01, e23 = _perm(he, le, 0x05010400), _perm(he, le, 0x07030602)
    o01, o23 = _perm(ho, lo_, 0x05010400), _perm(ho, lo_, 0x07030602)
    return [
        _perm(o01, e01, 0x05040100),
        _perm(o01, e01, 0x07060302),
        _perm(o23, e23, 0x05040100),
        _perm(o23, e23, 0x07060302),
    ]


def _bf16x2(v0, v1):
    """Two exact FP32 values -> one dword of BF16 (v0 low). Truncation is exact."""
    return fx.rocdl.perm_b32(v1.bitcast(fx.Int32), v0.bitcast(fx.Int32), 0x07060302)


def _relu2_lut(lp, v):
    """BF16(v) -> released clamped_relu2(BF16(v)) through the device table."""
    idx = v.to(fx.BFloat16).bitcast(fx.Int16).to(fx.Int32) & 0xFFFF
    return _load_elem(lp, idx, fx.BFloat16)


# ----------------------------------------------------------------------------
# gfx1151 M<=16 GEMV: rdna_flydsl._build_mxfp8 with an MXFP4 loader
# ----------------------------------------------------------------------------


def _gemv_config(N: int, K: int) -> tuple[int, int]:
    # Copied from rdna_flydsl._build_mxfp8.
    if _GFX12 and K % 1536 == 0:
        return 3, 1
    if K % 1024 != 0:
        return 1, (4 if N % 4 == 0 else (2 if N % 2 == 0 else 1))
    if N <= 512:
        return (4 if K % 2048 == 0 else 2), 1
    if K % 4096 == 0:
        return 4, 1
    return 2, (2 if N % 2 == 0 else 1)


GEMV_NT = True  # each wave reads whole 256-byte spans; streaming hint kept


@functools.cache
def _build_gemv(
    M: int,
    N: int,
    K: int,
    RELU2: bool,
    PRELOAD_W: bool,
    NT: bool = True,
    BITS: int = 4,
):
    wk, wn = _gemv_config(N, K)
    WAVES = wk * wn
    THREADS_K = 32 * wk
    STEP_K = THREADS_K * 16
    STEPS = K // STEP_K
    SW = (K % 2048 == 0) and STEPS > 1
    POW2_STEPS = (STEPS & (STEPS - 1)) == 0
    PRELOAD_X = M <= 4 or (_GFX12 and M <= 8)

    @flyc.kernel
    def rdna_mx4_gemv(
        a_t: fx.Tensor,
        w_t: fx.Tensor,
        s_t: fx.Tensor,
        l_t: fx.Tensor,
        o_t: fx.Tensor,
    ):
        xp, qp, sp, lp, yp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (a_t, w_t, s_t, l_t, o_t)
        ]
        if const_expr(wk > 1):
            shared = fx.SharedAllocator()
            lds_spaces = ir.ArrayAttr.get(
                [ir.Attribute.parse("#gpu.address_space<workgroup>")]
            )
            partials = (
                shared.allocate(fx.Array[fx.Float32, wn * M * wk, 16])
                .peek()
                .view(fx.make_layout((wn * M, wk), (wk, 1)))
            )

        bx = fx.block_idx.x
        tid = fx.thread_idx.x
        wave = tid // 32
        lane = tid % 32
        w_k = wave % wk
        w_n = wave // wk
        tk = w_k * 32 + lane
        rn = bx * wn + w_n

        accs = fx.make_rmem_tensor(M, fx.Float32)
        accs.fill(0)
        st0 = (
            (rn & (STEPS - 1))
            if (SW and POW2_STEPS)
            else ((rn % STEPS) if SW else fx.Int32(0))
        )

        def k_off(st):
            if const_expr(SW):
                si = (
                    ((st0 + st) & (STEPS - 1))
                    if POW2_STEPS
                    else (st0 + st >= STEPS).select(st0 + st - STEPS, st0 + st)
                )
            else:
                si = st
            return si * STEP_K + tk * 16

        def load_w(off):
            aux = _NT_LOAD_AUX if NT else 0
            if const_expr(BITS > 4):
                w2 = load_mx(qp, rn, off // 8, K, 2, BITS, aux)
            else:
                w2 = _raw_load_i32(qp, rn * (K // 2) + off // 2, 0, aux, 2)
            sb = _load_elem(sp, rn * (K // 32) + off // 32, fx.Uint8)
            return w2, sb

        def step(off, w2, sb_u8):
            if const_expr(PRELOAD_X):
                xl_m = [
                    _raw_load_v4i32(xp, (m * K + off) * 2, 0, 0)
                    for m in range_constexpr(M)
                ]
                xh_m = [
                    _raw_load_v4i32(xp, (m * K + off) * 2, 16, 0)
                    for m in range_constexpr(M)
                ]
            fx.rocdl.sched_barrier(0)
            scale = _scale14(sb_u8.to(fx.Int32))
            if const_expr(BITS > 4):
                wv = decode_mx(w2, scale, 2, BITS)
            else:
                wv = _nibbles_f32(w2[0], scale) + _nibbles_f32(w2[1], scale)
            for m in range_constexpr(M):
                if const_expr(PRELOAD_X):
                    xl, xh = xl_m[m], xh_m[m]
                else:
                    xl = _raw_load_v4i32(xp, (m * K + off) * 2, 0, 0)
                    xh = _raw_load_v4i32(xp, (m * K + off) * 2, 16, 0)
                accs[m] = _fma_x16(wv, xl, xh, accs[m])

        if const_expr(PRELOAD_W):
            # Same arithmetic; all weight loads of the row are issued first.
            offs = [k_off(fx.Int32(st)) for st in range_constexpr(STEPS)]
            ws = [load_w(o) for o in offs]
            for st in range_constexpr(STEPS):
                step(offs[st], *ws[st])
        else:
            for st in range(STEPS):
                off = k_off(st)
                step(off, *load_w(off))

        for m in range_constexpr(M):
            v = accs[m]
            for j in range_constexpr(5):
                v = v + v.shuffle_xor(1 << j, 32)
            if lane == 0:
                if const_expr(wk == 1):
                    if const_expr(RELU2):
                        _store(yp, m * N + rn, _relu2_lut(lp, v), fx.BFloat16)
                    else:
                        _store(yp, m * N + rn, v.to(fx.BFloat16), fx.BFloat16)
                else:
                    partials[w_n * M + m, w_k] = v

        if const_expr(wk > 1):
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
            if tid < wn * M:
                wn_i = tid // M
                m_i = tid % M
                rn_out = bx * wn + wn_i
                tot = partials[tid, 0]
                for p_i in range_constexpr(wk - 1):
                    tot = tot + partials[tid, p_i + 1]
                if const_expr(RELU2):
                    _store(yp, m_i * N + rn_out, _relu2_lut(lp, tot), fx.BFloat16)
                else:
                    _store(yp, m_i * N + rn_out, tot.to(fx.BFloat16), fx.BFloat16)

    @flyc.jit
    def run(
        a_t: fx.Tensor,
        w_t: fx.Tensor,
        s_t: fx.Tensor,
        l_t: fx.Tensor,
        o_t: fx.Tensor,
        stream: fx.Stream,
    ):
        rdna_mx4_gemv(a_t, w_t, s_t, l_t, o_t).launch(
            grid=(N // wn,), block=(32 * WAVES,), stream=stream
        )

    return functools.partial(_run_compiled, run)


# ----------------------------------------------------------------------------
# WMMA: rdna_wmma._build_mxfp8_wmma with an MXFP4 loader
# ----------------------------------------------------------------------------


WMMA_DECODE = "auto"  # "lut" (gfx11 default), "bf8" (gfx12 default), "f16"
# Weight loads read half of each 128-byte row line per step. On gfx1151 a
# non-temporal hint evicts the other half before the next step reads it
# (1.4-1.6x slower); on gfx1201 the hint is 2-6% faster.
WMMA_NT = _GFX12


@functools.cache
def _build_wmma(
    M: int,
    N: int,
    K: int,
    PANEL: bool,
    RELU2: bool,
    DEC: str = "auto",
    NT: bool = False,
):
    # PANEL selects the released panel configuration only. MXFP4 stays row-major.
    if DEC == "auto":
        DEC = "bf8" if _GFX12 else "lut"
    assert DEC in ("lut", "f16") or (DEC == "bf8" and _GFX12)
    WAVES, STAGGER, HALF_X, SPLIT_K = _select_config(M, N, K, PANEL)
    assert not (RELU2 and SPLIT_K > 1)
    MT = (M + 15) // 16
    NTILES = N // 16
    K_PART = K // SPLIT_K
    STEPS = K_PART // 128
    STG_STEP = STEPS // STAGGER
    GROUP = WAVES * STAGGER if WAVES > 1 else 1
    GRID = ((NTILES + GROUP - 1) // GROUP) * GROUP // WAVES
    PAD = NTILES % GROUP != 0

    W_ROW_DW = 18 if _GFX12 else 20  # 16 data dwords (128 nibbles) plus padding
    W_WAVE_DW = 16 * W_ROW_DW
    X_ROW_DW = 36 if HALF_X else 68
    X_TOTAL_DW = M * X_ROW_DW
    TOTAL_LDS_DW = WAVES * W_WAVE_DW + X_TOTAL_DW

    THREADS = WAVES * 32
    X_CHUNKS_PER_ROW = 8 if HALF_X else 16
    X_TOTAL_CHUNKS = M * X_CHUNKS_PER_ROW
    X_LD_ITERS = (X_TOTAL_CHUNKS + THREADS - 1) // THREADS
    ROW_B = K // 2

    @flyc.kernel
    def mx4_wmma_kernel(
        x: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        lut: fx.Tensor,
        y: fx.Tensor,
    ):
        xp, wp, sp, lp, yp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (x, w, s, lut, y)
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

        if const_expr(WAVES > 1):
            stg = fx.block_idx.x % STAGGER
            grp = fx.block_idx.x // STAGGER
            tile = (grp * WAVES + wk) * STAGGER + stg
        else:
            tile = fx.block_idx.x * WAVES + wk

        sk = fx.block_idx.y if const_expr(SPLIT_K > 1) else fx.Int32(0)
        k_base = sk * K_PART
        if const_expr(PAD):
            valid = tile < NTILES
            tile = valid.select(tile, tile % STAGGER)
        n = tile * 16 + cc
        wbase_lds = wk * W_WAVE_DW
        xbase_lds = WAVES * W_WAVE_DW

        accs = [fx.make_rmem_tensor(8, fx.Float32) for _ in range(MT)]
        for mt in range_constexpr(MT):
            accs[mt].fill(0)

        x_lds_rows = [
            (xbase_lds + ((mt * 16 + cc) % M) * X_ROW_DW) for mt in range_constexpr(MT)
        ]
        s_row_i32 = n * (K // 128)
        # gfx12 half h owns K [8h, 8h+8) and [16+8h, 24+8h) of each 32-K block;
        # gfx11 half h owns K [16h, 16h+16).
        rd_lds_base = wbase_lds + cc * W_ROW_DW + half * (1 if _GFX12 else 2)
        SECOND = 2 if _GFX12 else 1

        # 16 rows x 64 bytes per 128-K step: lane -> row lane // 4 (+8), chunk lane % 4.
        r8 = lane // 4
        c4 = lane % 4
        w_ld_base = (tile * 16 + r8) * ROW_B + c4 * 16
        w_st_base = wbase_lds + r8 * W_ROW_DW + c4 * 4

        if const_expr(STAGGER > 1):
            st0 = ((tile % STAGGER) * STG_STEP) % STEPS
        else:
            st0 = fx.Int32(0)

        def step_k(ii):
            if const_expr(STAGGER > 1):
                si = ii + st0
                si = (si >= STEPS).select(si - STEPS, si)
                return k_base + si * 128
            return k_base + ii * 128

        def load_x_to_lds(k_col):
            k_bytes = k_col * 2
            if const_expr(HALF_X and not _GFX12):
                for it in range(X_LD_ITERS):
                    cid = it * THREADS + tid
                    xr = cid // X_CHUNKS_PER_ROW
                    xc = cid % X_CHUNKS_PER_ROW
                    if cid < X_TOTAL_CHUNKS:
                        xv = _raw_load_v4i32(xp, xr * K * 2 + k_bytes + xc * 16, 0, 0)
                        fx.ptr_store(
                            xv, smem_ptr + (xbase_lds + xr * X_ROW_DW + xc * 4)
                        )
            else:
                for b_start in range_constexpr(0, X_LD_ITERS, 4):
                    b_end = min(b_start + 4, X_LD_ITERS)
                    x_regs = []
                    for it in range_constexpr(b_start, b_end):
                        cid = it * THREADS + tid
                        xr = cid // X_CHUNKS_PER_ROW
                        xc = cid % X_CHUNKS_PER_ROW
                        xr_c = (xr < M).select(xr, fx.Int32(0))
                        x_regs.append(
                            _raw_load_v4i32(xp, xr_c * K * 2 + k_bytes + xc * 16, 0, 0)
                        )
                    for j, it in enumerate(range(b_start, b_end)):
                        cid = it * THREADS + tid
                        xr = cid // X_CHUNKS_PER_ROW
                        xc = cid % X_CHUNKS_PER_ROW
                        if cid < X_TOTAL_CHUNKS:
                            fx.ptr_store(
                                x_regs[j],
                                smem_ptr + (xbase_lds + xr * X_ROW_DW + xc * 4),
                            )

        def issue_w128(k_start):
            return [
                _raw_load_v4i32(
                    wp,
                    w_ld_base + k_start // 2,
                    g * 8 * ROW_B,
                    _NT_LOAD_AUX if NT else 0,
                )
                for g in range_constexpr(2)
            ]

        def store_w128(w_regs):
            for g in range_constexpr(2):
                fx.ptr_store(w_regs[g], smem_ptr + (w_st_base + g * 8 * W_ROW_DW))

        def load_x_a(mt, x_blk, k16_sub):
            off = x_lds_rows[mt] + x_blk * 16 + k16_sub * 8
            if const_expr(_GFX12):
                off = off + half * 4
            return fx.Vector.from_elements(
                [smem[off + i] for i in range_constexpr(4 if _GFX12 else 8)], fx.Int32
            )

        def decode_blks(blk_base, n_blks, s_word):
            for sub in range(n_blks):
                blk = blk_base + sub
                sb = (s_word >> (blk * 8)) & 255
                lds_off = rd_lds_base + blk * 4
                if const_expr(DEC == "lut"):
                    tabs = _byte_tables(sb)
                    raw8 = _nibbles_bf16x2(smem[lds_off], tabs) + _nibbles_bf16x2(
                        smem[lds_off + SECOND], tabs
                    )
                else:
                    scale = _scale14(sb)
                    pt = DEC == "f16"
                    v = _nibbles_f32(smem[lds_off], scale, pt) + _nibbles_f32(
                        smem[lds_off + SECOND], scale, pt
                    )
                    raw8 = [_bf16x2(v[2 * t], v[2 * t + 1]) for t in range_constexpr(8)]

                if const_expr(_GFX12):
                    b0_elems = raw8[:4]
                    b1_elems = raw8[4:]
                else:
                    b0_elems = []
                    b1_elems = []
                    for t in range_constexpr(8):
                        d = raw8[t]
                        od = d.shuffle_xor(16, 32)
                        b0_elems.append((half == 0).select(d, od))
                        b1_elems.append((half == 0).select(od, d))
                b_k0 = fx.Vector.from_elements(b0_elems, fx.Int32)
                b_k1 = fx.Vector.from_elements(b1_elems, fx.Int32)

                for mt in range_constexpr(MT):
                    a0 = load_x_a(mt, sub, 0)
                    accs[mt].store(_wmma_bf16(a0, b_k0, accs[mt].load()))
                for mt in range_constexpr(MT):
                    a1 = load_x_a(mt, sub, 1)
                    accs[mt].store(_wmma_bf16(a1, b_k1, accs[mt].load()))

        s_buf = fx.make_rmem_tensor(1, fx.Int32)
        k0 = step_k(fx.Int32(0))
        w_f0 = issue_w128(k0)
        s_buf[0] = _load_elem(sp, s_row_i32 + k0 // 128, fx.Int32)
        store_w128(w_f0)

        def sync_x():
            if const_expr(WAVES > 1):
                fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        def stage_x(k_cur):
            load_x_to_lds(k_cur)
            sync_x()
            if const_expr(HALF_X):
                fx.rocdl.sched_barrier(0)
                decode_blks(fx.Int32(0), 2, s_buf[0])
                sync_x()
                load_x_to_lds(k_cur + 64)
                sync_x()

        for ii in range(STEPS - 1):
            k_cur = step_k(ii)
            k_nxt = step_k(ii + 1)
            stage_x(k_cur)
            w_nxt = issue_w128(k_nxt)
            s_nxt = _load_elem(sp, s_row_i32 + k_nxt // 128, fx.Int32)
            fx.rocdl.sched_barrier(0)
            decode_blks(fx.Int32(2 if HALF_X else 0), 2 if HALF_X else 4, s_buf[0])
            fx.rocdl.sched_barrier(0)
            store_w128(w_nxt)
            s_buf[0] = s_nxt
            sync_x()
        stage_x(step_k(fx.Int32(STEPS - 1)))
        decode_blks(fx.Int32(2 if HALF_X else 0), 2 if HALF_X else 4, s_buf[0])

        for mt in range_constexpr(MT):
            for j in range_constexpr(8):
                if const_expr(_GFX12):
                    row_out = mt * 16 + half * 8 + j
                else:
                    row_out = mt * 16 + 2 * j + half
                write = row_out < M
                if const_expr(PAD):
                    write = write & valid
                if write:
                    v = accs[mt][j]
                    if const_expr(SPLIT_K > 1):
                        _store(yp, (sk * M + row_out) * N + n, v, fx.Float32)
                    elif const_expr(RELU2):
                        _store(yp, row_out * N + n, _relu2_lut(lp, v), fx.BFloat16)
                    else:
                        _store(yp, row_out * N + n, v.to(fx.BFloat16), fx.BFloat16)

    @flyc.jit
    def go(
        x: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        lut: fx.Tensor,
        y: fx.Tensor,
        stream: fx.Stream,
    ):
        mx4_wmma_kernel(x, w, s, lut, y).launch(
            grid=(GRID, SPLIT_K), block=(WAVES * 32,), stream=stream
        )

    return functools.partial(_run_compiled, go)


# ----------------------------------------------------------------------------
# gfx1151 W1 M8-16: FlyDSL twin of the released Triton panel path
# ----------------------------------------------------------------------------


@functools.cache
def _build_rot32(M: int, N: int, K: int, RELU2: bool, WAVES: int = 4):
    """rdna._skinny_gemm(PANEL, BN 16, BK 32) order with WMMA in FlyDSL.

    The released panel kernel gives each 16-column tile t the K chunks of 32
    in the order (i + t) % (K/32) and issues two k16 WMMAs per chunk. Here a
    workgroup holds the WAVES tiles that share t % (K/32), so they share the
    staged activations, and walks that order four chunks per step.
    """
    assert not _GFX12 and M <= 16
    NB = K // 32
    NTILES = N // 16
    assert NB % 4 == 0 and NTILES % (NB * WAVES) == 0
    STEPS = NB // 4
    GRID = NTILES // WAVES
    W_ROW_DW = 20
    W_WAVE_DW = 16 * W_ROW_DW
    X_ROW_DW = 68
    TOTAL_LDS_DW = WAVES * W_WAVE_DW + M * X_ROW_DW
    THREADS = WAVES * 32
    X_TOTAL_CHUNKS = M * 16
    X_LD_ITERS = (X_TOTAL_CHUNKS + THREADS - 1) // THREADS
    ROW_B = K // 2

    @flyc.kernel
    def mx4_rot32_kernel(
        x: fx.Tensor, w: fx.Tensor, s: fx.Tensor, lut: fx.Tensor, y: fx.Tensor
    ):
        xp, wp, sp, lp, yp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (x, w, s, lut, y)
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
        rot = fx.block_idx.x % NB
        tile = rot + NB * ((fx.block_idx.x // NB) * WAVES + wk)
        n = tile * 16 + cc
        wbase_lds = wk * W_WAVE_DW
        xbase_lds = WAVES * W_WAVE_DW

        accs = [fx.make_rmem_tensor(8, fx.Float32)]
        accs[0].fill(0)
        x_lds_row = xbase_lds + (cc % M) * X_ROW_DW
        rd_lds_base = wbase_lds + cc * W_ROW_DW + half * 2
        r8 = lane // 4
        c4 = lane % 4
        w_row = (tile * 16 + r8) * ROW_B
        w_st_base = wbase_lds + r8 * W_ROW_DW + c4 * 4

        def blk(ii, j):
            v = rot + ii * 4 + j
            return (v >= NB).select(v - NB, v)

        def load_x_to_lds(ii):
            for b_start in range_constexpr(0, X_LD_ITERS, 4):
                b_end = min(b_start + 4, X_LD_ITERS)
                x_regs = []
                for it in range_constexpr(b_start, b_end):
                    cid = it * THREADS + tid
                    xr = cid // 16
                    xc = cid % 16
                    xr_c = (xr < M).select(xr, fx.Int32(0))
                    kc = blk(ii, xc // 4) * 32 + (xc % 4) * 8
                    x_regs.append(_raw_load_v4i32(xp, (xr_c * K + kc) * 2, 0, 0))
                for j, it in enumerate(range(b_start, b_end)):
                    cid = it * THREADS + tid
                    if cid < X_TOTAL_CHUNKS:
                        fx.ptr_store(
                            x_regs[j],
                            smem_ptr
                            + (xbase_lds + (cid // 16) * X_ROW_DW + (cid % 16) * 4),
                        )

        def issue_w(ii):
            off = w_row + blk(ii, c4) * 16
            return [
                _raw_load_v4i32(wp, off, g * 8 * ROW_B, 0) for g in range_constexpr(2)
            ]

        def store_w(w_regs):
            for g in range_constexpr(2):
                fx.ptr_store(w_regs[g], smem_ptr + (w_st_base + g * 8 * W_ROW_DW))

        def load_s(ii):
            word = fx.Int32(0)
            for j in range_constexpr(4):
                b = _load_elem(sp, n * NB + blk(ii, j), fx.Uint8).to(fx.Int32) & 255
                word = word | (b << (8 * j))
            return word

        def decode_blks(s_word):
            for sub in range(4):
                sb = (s_word >> (sub * 8)) & 255
                lds_off = rd_lds_base + sub * 4
                tabs = _byte_tables(sb)
                raw8 = _nibbles_bf16x2(smem[lds_off], tabs) + _nibbles_bf16x2(
                    smem[lds_off + 1], tabs
                )
                b0, b1 = [], []
                for t in range_constexpr(8):
                    d = raw8[t]
                    od = d.shuffle_xor(16, 32)
                    b0.append((half == 0).select(d, od))
                    b1.append((half == 0).select(od, d))
                for kk, bk in ((0, b0), (1, b1)):
                    off = x_lds_row + sub * 16 + kk * 8
                    a = fx.Vector.from_elements(
                        [smem[off + i] for i in range_constexpr(8)], fx.Int32
                    )
                    bvec = fx.Vector.from_elements(bk, fx.Int32)
                    accs[0].store(_wmma_bf16(a, bvec, accs[0].load()))

        def sync():
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        s_buf = fx.make_rmem_tensor(1, fx.Int32)
        store_w(issue_w(fx.Int32(0)))
        s_buf[0] = load_s(fx.Int32(0))
        for ii in range(STEPS - 1):
            load_x_to_lds(ii)
            sync()
            w_nxt = issue_w(ii + 1)
            s_nxt = load_s(ii + 1)
            fx.rocdl.sched_barrier(0)
            decode_blks(s_buf[0])
            fx.rocdl.sched_barrier(0)
            sync()
            store_w(w_nxt)
            s_buf[0] = s_nxt
        load_x_to_lds(fx.Int32(STEPS - 1))
        sync()
        decode_blks(s_buf[0])

        for j in range_constexpr(8):
            row_out = 2 * j + half
            if row_out < M:
                v = accs[0][j]
                if const_expr(RELU2):
                    _store(yp, row_out * N + n, _relu2_lut(lp, v), fx.BFloat16)
                else:
                    _store(yp, row_out * N + n, v.to(fx.BFloat16), fx.BFloat16)

    @flyc.jit
    def go(x: fx.Tensor, w: fx.Tensor, s: fx.Tensor, lut: fx.Tensor, y: fx.Tensor,
           stream: fx.Stream):  # fmt: skip
        mx4_rot32_kernel(x, w, s, lut, y).launch(
            grid=(GRID, 1), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, go)


# ----------------------------------------------------------------------------
# Triton twins of rdna._skinny_gemm (gfx1151 panel path, gfx1201 wide path)
# ----------------------------------------------------------------------------


@triton.jit
def _e2m1_f32(c):
    c = c.to(tl.uint32)
    e = (c >> 1) & 3
    f_exp = tl.where((c & 7) != 0, e + 126, 0)
    f_mant = tl.where(e > 0, c & 1, 0)
    bits = ((c >> 3) << 31) | (f_exp << 23) | (f_mant << 22)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _mx4_tile(
    W, S, cols, start, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GATHER: tl.constexpr,
):  # fmt: skip
    """[BN, BK] BF16 tile of rows `cols`, K columns start..start+BK (exact)."""
    if GATHER:
        k = start + tl.arange(0, BK)
        b = tl.load(W + cols[:, None] * (K // 2) + (k // 2)[None, :])
        c = (b >> ((k % 2) * 4).to(tl.uint8)[None, :]) & 15
        s = tl.load(S + cols[:, None] * (K // 32) + (k // 32)[None, :])
        scale = tl.where(s == 0, 0x00400000, s.to(tl.int32) << 23)
        return (_e2m1_f32(c) * scale.to(tl.float32, bitcast=True)).to(tl.bfloat16)
    b = tl.load(
        W + cols[:, None] * (K // 2) + start // 2 + tl.arange(0, BK // 2)[None, :]
    )
    w = tl.reshape(tl.join(_e2m1_f32(b & 15), _e2m1_f32(b >> 4)), (BN, BK))
    s = tl.load(
        S + cols[:, None] * (K // 32) + start // 32 + tl.arange(0, BK // 32)[None, :]
    )
    scale = tl.where(s == 0, 0x00400000, s.to(tl.int32) << 23).to(
        tl.float32, bitcast=True
    )
    w = tl.reshape(w, (BN, BK // 32, 32)) * tl.reshape(scale, (BN, BK // 32, 1))
    return tl.reshape(w, (BN, BK)).to(tl.bfloat16)


@triton.jit
def _skinny_mx4(
    X,
    W,
    S,
    LUT,
    Out,
    m,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLIT_K: tl.constexpr,
    STAGGER: tl.constexpr,
    RELU2: tl.constexpr,
    GATHER: tl.constexpr,
):
    # rdna._skinny_gemm with S set and PANEL only changing the weight address.
    pid = tl.program_id(0)
    rows = tl.arange(0, BM)
    if STAGGER:
        col = tl.arange(0, BN)
        cols = (
            pid // STAGGER * (STAGGER * BN)
            + pid % STAGGER * 16
            + col // 16 * (STAGGER * 16)
            + col % 16
        )
        rows += tl.program_id(2) * BM
    else:
        cols = pid * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(K // BK // SPLIT_K):
        if STAGGER:
            steps: tl.constexpr = K // BK // SPLIT_K
            step = (i + (pid % STAGGER) * (steps // STAGGER)) % steps
            start = tl.program_id(1) * (K // SPLIT_K) + step * BK
        elif SPLIT_K > 1:
            start = (i * SPLIT_K + tl.program_id(1)) * BK
        else:
            start = ((i + pid) % (K // BK)) * BK
        k = start + tl.arange(0, BK)
        x = tl.load(X + rows[:, None] * K + k[None, :], rows[:, None] < m, 0)
        w = _mx4_tile(W, S, cols, start, K, BN, BK, GATHER)
        acc = tl.dot(x, tl.trans(w), acc)
    if SPLIT_K > 1:
        Out += tl.program_id(1) * m * N
    mask = (rows[:, None] < m) & (cols[None, :] < N)
    if RELU2:
        idx = acc.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
        acc = tl.load(LUT + idx, mask, 0)
    tl.store(Out + rows[:, None] * N + cols[None, :], acc, mask)


@triton.jit
def _reduce_splits(Partial, Out, m, N: tl.constexpr, SPLITS: tl.constexpr):
    # rdna._reduce_splits without bias.
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    acc = tl.full((256,), 0.0, tl.float32)
    for t in tl.static_range(SPLITS):
        acc += tl.load(Partial + t * m * N + i, i < m * N, 0.0)
    tl.store(Out + i, acc, i < m * N)


@triton.jit
def _expand_mx4(W, S, Out, BLOCK_K: tl.constexpr):
    block = tl.program_id(0).to(tl.int64)
    b = tl.load(W + block * (BLOCK_K // 2) + tl.arange(0, BLOCK_K // 2))
    w = tl.reshape(tl.join(_e2m1_f32(b & 15), _e2m1_f32(b >> 4)), (BLOCK_K,))
    s = tl.load(S + block * (BLOCK_K // 32) + tl.arange(0, BLOCK_K // 32))
    scale = tl.where(s == 0, 0x00400000, s.to(tl.int32) << 23).to(
        tl.float32, bitcast=True
    )
    w = tl.reshape(w, (BLOCK_K // 32, 32)) * tl.reshape(scale, (BLOCK_K // 32, 1))
    tl.store(
        Out + block * BLOCK_K + tl.arange(0, BLOCK_K),
        tl.reshape(w, (BLOCK_K,)).to(tl.bfloat16),
    )


def expand_mx4(weight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Exact BF16 dequantization [N, K] (prefill path and tests)."""
    n, k = weight.shape[0], 2 * weight.shape[1]
    out = torch.empty((n, k), dtype=torch.bfloat16, device=weight.device)
    _expand_mx4[(n * k // 1024,)](weight, scales, out, 1024)
    return out


# ----------------------------------------------------------------------------
# ReLU^2 table and dispatch
# ----------------------------------------------------------------------------

_LUTS: dict[tuple[torch.device, float], torch.Tensor] = {}


def relu2_table(device: torch.device, clamp: float = 16.0) -> torch.Tensor:
    """clamped_relu2 of every BF16 bit pattern, from the released function."""
    lut = _LUTS.get((device, clamp))
    if lut is None:
        from vllm.models.mistral.mistral_large5.amd.mlp import clamped_relu2

        x = torch.arange(65536, dtype=torch.int32, device=device).to(torch.int16)
        lut = clamped_relu2(x.view(torch.bfloat16), clamp).contiguous()
        _LUTS[device, clamp] = lut
    return lut


@triton.jit
def _relu2_bf16(Y, count, clamp: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    y = tl.load(Y + offsets, offsets < count, other=0.0).to(tl.float32)
    y = clamp * libdevice.tanh(y / clamp)
    y = tl.where(y < 0, 0.0, y)  # keeps NaN, unlike tl.maximum
    tl.store(Y + offsets, (y * y).to(tl.bfloat16), offsets < count)


def apply_relu2(y: torch.Tensor, clamp: float) -> torch.Tensor:
    """clamped_relu2 of a fresh projection output, which may be overwritten."""
    if not (envs.VLLM_ROCM_ML5_MX4_FUSED_RELU2 and on_gfx1151()):
        from vllm.models.mistral.mistral_large5.amd.mlp import clamped_relu2

        return clamped_relu2(y, clamp)
    # Custom ops run eagerly, so the released expression is one pass per operator.
    block = 2048
    _relu2_bf16[(triton.cdiv(y.numel(), block),)](
        y, y.numel(), clamp, block, num_warps=4
    )
    return y


PANEL_GATHER = False


def _skinny(x, weight, scales, lut, m, n, k, bm, bn, bk, splits, stagger, warps):
    y = x.new_empty((*x.shape[:-1], n))
    out = x.new_empty((splits, m, n), dtype=torch.float32) if splits > 1 else y
    blocks = triton.cdiv(n, bn * max(stagger, 1)) * max(stagger, 1)
    _skinny_mx4[(blocks, splits, triton.cdiv(m, bm))](
        x.contiguous(), weight, scales, lut, out, m, n, k, bm, bn, bk, splits,
        stagger, lut is not None and splits == 1, PANEL_GATHER,
        num_warps=warps, num_stages=2,
    )  # fmt: skip
    if splits > 1:
        _reduce_splits[(triton.cdiv(m * n, 256),)](out, y, m, n, splits, num_warps=2)
    return y


def path(m: int, n: int, k: int, decode_graph: bool = True) -> str:
    """Released dispatch for this shape and batch width (see module docstring)."""
    if _GFX12:
        # The released wide path (M > 48 or eager) walks the same per-tile K
        # order as the decode WMMA; only its split-K sum starts from +0.0.
        if m <= 48 and decode_graph:
            return "wmma"
        return "wmma_wide" if m <= 128 else "wide"
    if m <= 7:
        return "gemv"
    if m > 48:
        return "expand"
    if n >= 12288 and m > 16:
        return "wmma"
    if n >= 12288:
        # Released Triton panel order (BK 32); rot32 needs whole rotation groups.
        return "rot32" if n // 16 % (k // 32 * 4) == 0 else "panel"
    return "wmma_panel"


def rdna_mx4_dense_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    *,
    relu2: bool = False,
    clamp: float = 16.0,
    decode_graph: bool = True,
    preload_w: bool = False,
    force_path: str | None = None,
) -> torch.Tensor | None:
    """BF16 x [M, K] times MXFP4 [N, K] -> BF16 [M, N], optionally ReLU^2'd.

    Returns None outside the covered shapes. Call `scales_exact` at load.
    """
    n, k = weight.shape[0], 2 * weight.shape[1]
    m = x.numel() // k if k else 0
    if (
        not (on_gfx1151() or on_gfx1201())
        or not m
        or x.dtype != torch.bfloat16
        or x.shape[-1] != k
        or weight.dtype != torch.uint8
        or scales.dtype != torch.uint8
        or scales.shape != (n, k // 32)
        or not weight.is_contiguous()
        or not scales.is_contiguous()
        or n % 16
        or k % 1024
        or n * k >= 2**31
    ):
        return None
    lut = relu2_table(x.device, clamp) if relu2 else None
    kind = force_path or path(m, n, k, decode_graph)
    x_c = x.contiguous()
    stream = torch.cuda.current_stream()
    w32 = weight.view(-1).view(torch.int32)
    lut_arg = lut if lut is not None else x_c.view(-1)
    if kind == "gemv":
        y = x.new_empty((*x.shape[:-1], n))
        _build_gemv(m, n, k, relu2, preload_w, GEMV_NT)(
            x_c.view(-1).view(torch.int32), w32, scales.view(-1), lut_arg, y.view(-1),
            stream,
        )  # fmt: skip
        return y
    if kind in ("wmma", "wmma_panel", "wmma_wide"):
        if m > (128 if kind == "wmma_wide" else 48):
            return None
        panel = kind == "wmma_panel"
        split_k = _select_config(m, n, k, panel)[-1]
        y = x.new_empty((*x.shape[:-1], n))
        out = y if split_k == 1 else x.new_empty((split_k, m, n), dtype=torch.float32)
        _build_wmma(m, n, k, panel, relu2 and split_k == 1, WMMA_DECODE, WMMA_NT)(
            x_c.view(-1).view(torch.int32), w32, scales.view(-1).view(torch.int32),
            lut_arg, out.view(-1), stream,
        )  # fmt: skip
        if split_k > 1 and kind == "wmma_wide":
            _reduce_splits[(triton.cdiv(m * n, 256),)](
                out, y, m, n, split_k, num_warps=2
            )
        elif split_k > 1:
            _build_splitk_reduce(m, n, split_k, False, True)(
                out.view(-1).view(torch.int32), x_c.view(-1), y.view(-1), stream
            )
        if split_k > 1 and lut is not None:
            y = lut[y.view(torch.int16).to(torch.int32) & 0xFFFF]
        return y
    if kind == "rot32":
        y = x.new_empty((*x.shape[:-1], n))
        _build_rot32(m, n, k, relu2)(
            x_c.view(-1).view(torch.int32), w32, scales.view(-1), lut_arg, y.view(-1),
            stream,
        )  # fmt: skip
        return y
    if kind == "panel":
        # rdna.rdna_gemv(panel=True): BN 16, one warp, BK 32 for N >= 12288.
        bm = max(16, triton.next_power_of_2(m))
        bk = 32 if n >= 12288 and bm <= 32 else (128 if bm == 16 else 64)
        return _skinny(x_c, weight, scales, lut, m, n, k, bm, 16, bk, 1, 0, 1)
    if kind == "wide":
        # rdna._wide_wmma with MXFP8 scales: BM 128, BN 32, BK 64.
        _, stagger, _, splits = _select_config(m, n, k, False)
        y = _skinny(x_c, weight, scales, None, m, n, k, 128, 32, 64, splits, stagger, 4)
    elif kind == "expand":
        y = torch.nn.functional.linear(x_c, expand_mx4(weight, scales))
    else:
        raise ValueError(kind)
    return apply_relu2(y, clamp) if relu2 else y
