# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight-only MXFP8 GDP input and FP32 target head for gfx1151 and gfx1201.

Each kernel is a released BF16 decode kernel with only its weight decoder
replaced. E4M3FN times an E8M0 scale in [10, 245] is exact in BF16, so the
WMMA or dot operands are the same bits the BF16 kernel would read from the
dequantized weight. The K order, tiles, staggers and reductions are copied
unchanged, so on silicon each output must equal the released BF16 dispatch
applied to the dequantized weight, bit for bit and at every batch width.

Released order mirrored by each builder:

  gfx1151 M<=5 GDP, M<=4 head   lossless_pack/gemv.py (wvSplitK, rdna_gemv)
  gfx1151 GDP M<=48, head M<=32 lossless_pack/flydsl_wmma.py (hipBLASLt order)
  gfx1151 head M33-48           rdna_gemv dense (same WMMA, one row tile)
  gfx1201 decode graph M<=48    rdna_bf16_wmma.py (invariant TP2 traversal)
  gfx1201 eager M<=48           rdna._skinny_gemm with the BF16 wide tiles

gfx1201 above M48 is the exception: _build_wide_1201 has its own fixed K
order. It is deterministic and row invariant for M>48, but not equal to the
released wide path and not invariant across the M48 boundary.

Weights are row-major float8_e4m3fn [N, K] with uint8 E8M0 scales
[N, K/32]. K must be a multiple of 1024 (RdnaMxfp8LinearKernel rule). The
GDP input (K=3072) and the target head (K=3072) both qualify.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu
from flydsl.expr import const_expr, range_constexpr

from vllm.model_executor.kernels.linear.mxfp8.rdna_flydsl import (
    _NT_LOAD_AUX,
    _dot2_bf16,
    _load_elem,
    _raw_load_i32,
    _raw_load_v4i32,
    _store,
)
from vllm.model_executor.kernels.linear.mxfp8.rdna_wmma import (
    _cvt_f32_fp8,
)
from vllm.model_executor.kernels.linear.mxfp8.rdna_wmma import (
    _wmma_bf16 as _wmma_bf16_rdna,
)
from vllm.platforms.rocm import on_gfx1151, on_gfx1201
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

_HI16 = 0xFFFF0000 - (1 << 32)
# Inclusive E8M0 range for which E4M3FN x 2^(s-127) is an exact normal BF16
# and the scale-by-2^(s-119) trick below stays finite. Zero blocks (the
# quantizer writes s=0) decode to signed zero for any s <= SCALE_MAX.
SCALE_MIN = 10
SCALE_MAX = 245
# Released BF16 decode configurations mirrored here, (N, K) -> (BK, stagger,
# K waves). Copied from rdna_bf16_wmma._CONFIG for the two MX8 targets.
_GFX1201_CONFIG = {
    (131072, 3072): (128, 24, 1),
    (9216, 3072): (128, 24, 1),
}
_GFX1151_HEAD = (262144, 3072)
_GFX1151_GDP = (18432, 3072)


# ----------------------------------------------------------------------------
# Exact E4M3FN x E8M0 -> BF16 decode
# ----------------------------------------------------------------------------


def _scale256(sb):
    """2^(s - 119) as FP32. The E4M3 -> F16 reinterpretation divides by 256."""
    return ((sb & 255) + 8 << 23).bitcast(fx.Float32)


def _byte_f32(word, byte: int, scale256):
    b = (word >> (8 * byte)) & 255
    bits = ((b & 127) << 7) | ((b & 128) << 8)
    return bits.to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * scale256


def _bf16_pairs(word, scale256):
    """Four E4M3FN bytes -> two dwords, each holding two BF16 in K order.

    The FP32 product is exact, so its upper 16 bits are the BF16 value.
    """
    u = [_byte_f32(word, i, scale256).bitcast(fx.Int32) for i in range_constexpr(4)]
    lo = ((u[0] >> 16) & 0xFFFF) | (u[1] & _HI16)
    hi = ((u[2] >> 16) & 0xFFFF) | (u[3] & _HI16)
    return lo, hi


def _bf16_pairs_cvt(word, scale):
    """gfx12: hardware E4M3FN -> FP32, then the exact power-of-two scale."""
    u = [(_cvt_f32_fp8(word, i) * scale).bitcast(fx.Int32) for i in range_constexpr(4)]
    lo = ((u[0] >> 16) & 0xFFFF) | (u[1] & _HI16)
    hi = ((u[2] >> 16) & 0xFFFF) | (u[3] & _HI16)
    return lo, hi


def _pair(u, v):
    # Same expression as lossless_pack/gemv.py, which matches rdna_gemv.
    x0 = (u << 16).bitcast(fx.Float32)
    x1 = (u & -65536).bitcast(fx.Float32)
    y0 = (v << 16).bitcast(fx.Float32)
    y1 = (v & -65536).bitcast(fx.Float32)
    return x0 * y0 + x1 * y1


# ----------------------------------------------------------------------------
# gfx1151 GEMV: lossless_pack/gemv.py with an MX8 record
# ----------------------------------------------------------------------------


@functools.cache
def _build_gemv_1151(M: int, N: int, K: int, HEAD: bool):
    WAVES = 4
    GROUPS = 2 if not HEAD and K >= 1024 else 1
    PARTS = WAVES if HEAD else 1
    ROWS = WAVES // PARTS
    STEPS = K // (256 * GROUPS * PARTS)
    assert STEPS * 256 * GROUPS * PARTS == K and N % ROWS == 0

    @flyc.kernel
    def mx8_gemv_1151(a: fx.Tensor, q: fx.Tensor, s: fx.Tensor, y: fx.Tensor):
        xp, qp, sp, yp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (a, q, s, y)
        ]
        tid = fx.thread_idx.x
        lane = tid % 32
        wk = tid // 32
        row = fx.block_idx.x * ROWS + wk // PARTS
        part = wk % PARTS
        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        partials = (
            shared.allocate(fx.Array[fx.Float32, M * PARTS, 16])
            .peek()
            .view(fx.make_layout((M, PARTS), (PARTS, 1)))
        )
        # Lane run index (8 values per run) at step 0. The released record
        # for run r holds K values [8r, 8r + 8).
        off = (part * 32 + lane) * GROUPS
        runs = [s_ * PARTS * 32 * GROUPS + off for s_ in range_constexpr(STEPS)]
        words = [
            _raw_load_i32(qp, row * K + runs[s_] * 8, 0, _NT_LOAD_AUX, 2 * GROUPS)
            for s_ in range_constexpr(STEPS)
        ]
        scales = [
            _load_elem(sp, row * (K // 32) + runs[s_] // 4, fx.Uint8)
            for s_ in range_constexpr(STEPS)
        ]
        fx.rocdl.sched_barrier(0)
        accs = fx.make_rmem_tensor(M, fx.Float32)
        accs.fill(0)
        for s_ in range_constexpr(STEPS):
            sc = _scale256(scales[s_].to(fx.Int32))
            pairs = fx.make_rmem_tensor(4 * GROUPS, fx.Int32)
            for g in range_constexpr(GROUPS):
                for h in range_constexpr(2):
                    lo, hi = _bf16_pairs(words[s_][2 * g + h], sc)
                    pairs[g * 4 + 2 * h] = lo
                    pairs[g * 4 + 2 * h + 1] = hi
            for m in range_constexpr(M):
                v = accs[m]
                for g in range_constexpr(GROUPS):
                    xv = _raw_load_v4i32(
                        xp, off * 16, m * K * 2 + s_ * (K * 2 // STEPS) + g * 16
                    )
                    if const_expr(HEAD):
                        vs = [_pair(pairs[j], xv[j]) for j in range_constexpr(4)]
                        v = v + ((vs[0] + vs[1]) + (vs[2] + vs[3]))
                    else:
                        for j in range_constexpr(4):
                            v = _dot2_bf16(pairs[g * 4 + j], xv[j], v)
                accs[m] = v
        for m in range_constexpr(M):
            v = accs[m]
            for j in range_constexpr(4):
                v = v + v.shuffle_xor(8 >> j, 32)
            v = v + v.shuffle_xor(16, 32)
            if lane == 0:
                if const_expr(HEAD):
                    partials[m, wk] = v
                else:
                    _store(
                        yp,
                        m * N + row,
                        (v + fx.Float32(0.0)).to(fx.BFloat16),
                        fx.BFloat16,
                    )
        if const_expr(HEAD):
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
            if tid < M:
                result = (partials[tid, 0] + partials[tid, 2]) + (
                    partials[tid, 1] + partials[tid, 3]
                )
                _store(yp, tid * N + row, result, fx.Float32)

    @flyc.jit
    def run(a: fx.Tensor, q: fx.Tensor, s: fx.Tensor, y: fx.Tensor, stream: fx.Stream):
        mx8_gemv_1151(a, q, s, y).launch(
            grid=(N // ROWS,), block=(32 * WAVES,), stream=stream
        )

    return functools.partial(_run_compiled, run)


# ----------------------------------------------------------------------------
# gfx1151 WMMA: lossless_pack/flydsl_wmma.py with MX8 rows in LDS
# ----------------------------------------------------------------------------


def _wmma_bf16_gfx11(a, b, c):
    from flydsl._mlir.dialects import llvm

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


def stagger_tiles(k: int, head: bool) -> int:
    # lossless_pack/wmma.py
    return 1 if head else {768: 4, 1536: 8, 3072: 16}[k]


@functools.cache
def _build_wmma_1151(
    M: int, N: int, K: int, HEAD: bool, SERIAL: int = 2, DENSE_ORDER: bool = False
):
    assert 1 <= M <= 48 and N % 16 == 0 and K % 256 == 0
    STAGGER = stagger_tiles(K, HEAD)
    # DENSE_ORDER keeps every head row in one tile with K from 0, the order of
    # the released dense head (rdna_gemv) used above M32. Bit-equal on gfx1151.
    BM = min(M, 32) if HEAD and not DENSE_ORDER else M
    MT = (BM + 15) // 16
    GRID_Y = (M + BM - 1) // BM
    NTILES = N // 16
    large = NTILES >= 512 and NTILES % 4 == 0
    WAVES = 4 if large and not (HEAD and MT == 1) else 1
    SAME_STAGGER = STAGGER > 1 and WAVES > 1 and NTILES % (WAVES * STAGGER) == 0
    PIPE = HEAD or K == 3072
    HAS_ODD = STAGGER > 1 or GRID_Y > 1
    STEPS = K // 256
    ROW_DW = 68  # 256 E4M3 bytes plus four dwords of padding.
    WAVE_DW = 16 * ROW_DW
    SROW = K // 32

    @flyc.kernel
    def mx8_wmma_1151(x: fx.Tensor, w: fx.Tensor, s: fx.Tensor, y: fx.Tensor):
        xp, wp, sp, yp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (x, w, s, y)
        ]
        shared = fx.SharedAllocator()
        smem_arr = shared.allocate(fx.Array[fx.Int32, WAVES * WAVE_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((WAVES * WAVE_DW,), (1,)))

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

        pid_y = fx.block_idx.y
        m_base = pid_y * BM
        n = tile * 16 + cc
        wbase_lds = wk * WAVE_DW

        accs = [fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(MT)]
        for mt in range_constexpr(MT):
            accs[mt].fill(0)

        x_row_bytes = [
            (((m_base + mt * 16 + cc) % M) * K * 2) for mt in range_constexpr(MT)
        ]
        s_row = n * SROW
        if const_expr(HEAD):
            k_start0 = (pid_y * 128) % K if const_expr(GRID_Y > 1) else fx.Int32(0)
        else:
            k_start0 = (tile % STAGGER) * 128

        # 16 rows x 256 bytes: eight v4i32 per lane, two rows per load.
        ld256 = (tile * 16 + half) * K + cc * 16
        st256 = wbase_lds + half * ROW_DW + cc * 4
        rd_lds_base = wbase_lds + cc * ROW_DW + half * 2

        def issue_w256(k_start):
            return [
                _raw_load_v4i32(wp, ld256 + k_start, q * 2 * K, _NT_LOAD_AUX)
                for q in range_constexpr(8)
            ]

        def issue_w128(k_start):
            out = []
            for q in range_constexpr(4):
                idx = q * 32 + lane
                r = idx // 8
                c = idx % 8
                out.append(_raw_load_v4i32(wp, (tile * 16 + r) * K + c * 16 + k_start))
            return out

        def issue_s(k_start):
            # Eight E8M0 bytes for this lane's row cover 256 K values.
            return _raw_load_i32(sp, s_row + k_start // 32, 0, 0, 2)

        def store_lds256(w_regs):
            for q in range_constexpr(8):
                fx.ptr_store(w_regs[q], smem_ptr + (st256 + q * 2 * ROW_DW))

        def store_lds128(w_regs):
            for q in range_constexpr(4):
                idx = q * 32 + lane
                r = idx // 8
                c = idx % 8
                fx.ptr_store(w_regs[q], smem_ptr + (wbase_lds + r * ROW_DW + c * 4))

        def decode_and_mma(k_start, s_words, nblks):
            for blk in range_constexpr(nblks):
                for jj in range_constexpr(4):
                    j = blk * 4 + jj
                    # This half decodes run 2j + half, K [16j + 8 half, + 8).
                    sb = (s_words[j // 8] >> (((j // 2) % 4) * 8)) & 255
                    sc = _scale256(sb)
                    off = rd_lds_base + j * 4
                    lo0, hi0 = _bf16_pairs(smem[off], sc)
                    lo1, hi1 = _bf16_pairs(smem[off + 1], sc)
                    raw4 = [lo0, hi0, lo1, hi1]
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
                        # Bound how many 16-K slices of decode are live at once.
                        fx.rocdl.sched_barrier(0)

        if const_expr(HAS_ODD):
            odd = (k_start0 & 255) != 0
            aligned = odd.select((k_start0 + 128) % K, k_start0)
            steps = odd.select(fx.Int32(STEPS - 1), fx.Int32(STEPS))
        else:
            aligned = fx.Int32(0)
            steps = fx.Int32(STEPS)

        if const_expr(PIPE):
            s_buf = fx.make_rmem_tensor(2, fx.Int32)
            if const_expr(HAS_ODD):
                if odd:
                    w0 = issue_w128(k_start0)
                    s0 = issue_s(k_start0)
                    store_lds128(w0)
                    first = issue_w256(aligned)
                    s_first = issue_s(aligned)
                    fx.rocdl.sched_barrier(0)
                    decode_and_mma(k_start0, s0, 2)
                    fx.rocdl.sched_barrier(0)
                    store_lds256(first)
                    s_buf[0] = s_first[0]
                    s_buf[1] = s_first[1]
                else:
                    first = issue_w256(aligned)
                    s_first = issue_s(aligned)
                    store_lds256(first)
                    s_buf[0] = s_first[0]
                    s_buf[1] = s_first[1]
            else:
                first = issue_w256(aligned)
                s_first = issue_s(aligned)
                store_lds256(first)
                s_buf[0] = s_first[0]
                s_buf[1] = s_first[1]

            for ii in range(steps - 1):
                cur = (ii * 256 + aligned) % K
                nxt = ((ii + 1) * 256 + aligned) % K
                w_next = issue_w256(nxt)
                s_next = issue_s(nxt)
                fx.rocdl.sched_barrier(0)
                decode_and_mma(cur, [s_buf[0], s_buf[1]], 4)
                fx.rocdl.sched_barrier(0)
                store_lds256(w_next)
                s_buf[0] = s_next[0]
                s_buf[1] = s_next[1]
            decode_and_mma(((steps - 1) * 256 + aligned) % K, [s_buf[0], s_buf[1]], 4)
        else:
            if odd:
                w0 = issue_w128(k_start0)
                s0 = issue_s(k_start0)
                store_lds128(w0)
                fx.rocdl.sched_barrier(0)
                decode_and_mma(k_start0, s0, 2)
            for ii in range(steps):
                cur = (ii * 256 + aligned) % K
                wc = issue_w256(cur)
                sc_ = issue_s(cur)
                store_lds256(wc)
                fx.rocdl.sched_barrier(0)
                decode_and_mma(cur, sc_, 4)

        if const_expr(HAS_ODD):  # noqa: SIM102
            if odd:
                end = k_start0 - 128
                last = issue_w128(end)
                s_last = issue_s(end)
                store_lds128(last)
                fx.rocdl.sched_barrier(0)
                decode_and_mma(end, s_last, 2)

        for mt in range_constexpr(MT):
            for j in range_constexpr(8):
                if const_expr(mt * 16 + 2 * j < BM):
                    row_out = m_base + mt * 16 + 2 * j + half
                    if row_out < M:
                        if const_expr(HEAD):
                            _store(yp, row_out * N + n, accs[mt][j], fx.Float32)
                        else:
                            _store(
                                yp,
                                row_out * N + n,
                                accs[mt][j].to(fx.BFloat16),
                                fx.BFloat16,
                            )

    @flyc.jit
    def go(x: fx.Tensor, w: fx.Tensor, s: fx.Tensor, y: fx.Tensor, stream: fx.Stream):
        mx8_wmma_1151(x, w, s, y).launch(
            grid=(NTILES // WAVES, GRID_Y), block=(WAVES * 32,), stream=stream
        )

    return functools.partial(_run_compiled, go)


# ----------------------------------------------------------------------------
# gfx1201 WMMA: rdna_bf16_wmma.py (one K wave, BK=128) with an MX8 W tile
# ----------------------------------------------------------------------------


@functools.cache
def _build_wmma_1201(
    M: int,
    N: int,
    K: int,
    HEAD: bool,
    BK: int,
    STAGGER: int,
    X_LDS: bool,
    CVT: bool = True,
):
    assert BK == 128 and N % 16 == 0 and K % BK == 0 and 1 <= M <= 48
    MT = (M + 15) // 16
    NTILES = N // 16
    STEPS = K // BK
    assert STAGGER >= 1 and (STAGGER == 1 or STEPS >= STAGGER)
    STG_STEP = max(1, STEPS // STAGGER)
    W_ROW_DW = 68
    W_WAVE_DW = 16 * W_ROW_DW
    X_ROW_DW = W_ROW_DW
    X_EXTRA = M * X_ROW_DW if X_LDS else 0
    TOTAL_LDS_DW = W_WAVE_DW + X_EXTRA
    assert TOTAL_LDS_DW * 4 <= 65536
    THREADS_X = 32
    X_CHUNKS_PER_ROW = BK // 8
    X_TOTAL_CHUNKS = M * X_CHUNKS_PER_ROW
    X_LD_ITERS = (X_TOTAL_CHUNKS + THREADS_X - 1) // THREADS_X
    K16_SUBS = BK // 16
    X_ROW_BYTES = K * 2
    SROW = K // 32

    @flyc.kernel
    def mx8_wmma_1201(x: fx.Tensor, w: fx.Tensor, s: fx.Tensor, y: fx.Tensor):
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

        # Each lane owns 16 E4M3 bytes of one row per load: K [16 c8, + 16).
        r4 = lane // 8
        c8 = lane % 8
        w_ld_base = (tile * 16 + r4) * K + c8 * 16
        s_ld_base = (tile * 16 + r4) * SROW + c8 // 2
        w_st_base = r4 * W_ROW_DW + c8 * 8

        rd_w_base = cc * W_ROW_DW + (half * 4)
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
            regs = [
                _raw_load_v4i32(wp, w_ld_base + k_start, g * 4 * K, _NT_LOAD_AUX)
                for g in range_constexpr(4)
            ]
            scales = [
                _load_elem(sp, s_ld_base + g * 4 * SROW + k_start // 32, fx.Uint8)
                for g in range_constexpr(4)
            ]
            return regs, scales

        def store_w(loaded):
            regs, scales = loaded
            for g in range_constexpr(4):
                sb = scales[g].to(fx.Int32) & 255
                sc = (sb << 23).bitcast(fx.Float32) if CVT else _scale256(sb)
                decode = _bf16_pairs_cvt if CVT else _bf16_pairs
                out = []
                for i in range_constexpr(4):
                    lo, hi = decode(regs[g][i], sc)
                    out.append(lo)
                    out.append(hi)
                for v in range_constexpr(2):
                    fx.ptr_store(
                        fx.Vector.from_elements(out[4 * v : 4 * v + 4], fx.Int32),
                        smem_ptr + (w_st_base + g * 4 * W_ROW_DW + v * 4),
                    )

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

        def load_b_lds(k16):
            off = rd_w_base + k16 * 8
            return fx.Vector.from_elements(
                [smem[off + i] for i in range_constexpr(4)], fx.Int32
            )

        def load_a_lds(mt, k16):
            off = x_lds_rows[mt] + k16 * 8 + (half * 4)
            return fx.Vector.from_elements(
                [smem[off + i] for i in range_constexpr(4)], fx.Int32
            )

        def mma_step_lds():
            for k16 in range_constexpr(K16_SUBS):
                b_vec = load_b_lds(k16)
                for mt in range_constexpr(MT):
                    a_vec = load_a_lds(mt, k16)
                    accs[mt].store(_wmma_bf16_rdna(a_vec, b_vec, accs[mt].load()))

        def mma_step_direct(x_cur):
            for k16 in range_constexpr(K16_SUBS):
                b_vec = load_b_lds(k16)
                for mt in range_constexpr(MT):
                    accs[mt].store(
                        _wmma_bf16_rdna(x_cur[k16][mt], b_vec, accs[mt].load())
                    )

        k0 = step_k(fx.Int32(0))
        store_w(issue_w(k0))

        for ii in range(STEPS - 1):
            k_cur = step_k(ii)
            k_nxt = step_k(ii + 1)
            if const_expr(X_LDS):
                load_x_to_lds(k_cur)
                fx.rocdl.sched_barrier(0)
                w_nxt = issue_w(k_nxt)
                fx.rocdl.sched_barrier(0)
                mma_step_lds()
                fx.rocdl.sched_barrier(0)
                store_w(w_nxt)
                fx.rocdl.sched_barrier(0)
            else:
                x_cur = load_x_direct(k_cur)
                fx.rocdl.sched_barrier(0)
                w_nxt = issue_w(k_nxt)
                fx.rocdl.sched_barrier(0)
                mma_step_direct(x_cur)
                fx.rocdl.sched_barrier(0)
                store_w(w_nxt)

        k_last = step_k(fx.Int32(STEPS - 1))
        if const_expr(X_LDS):
            load_x_to_lds(k_last)
            fx.rocdl.sched_barrier(0)
            mma_step_lds()
        else:
            x_last = load_x_direct(k_last)
            fx.rocdl.sched_barrier(0)
            mma_step_direct(x_last)

        for mt in range_constexpr(MT):
            for j in range_constexpr(8):
                row_out = mt * 16 + half * 8 + j
                if row_out < M:
                    v = accs[mt][j]
                    if const_expr(HEAD):
                        _store(yp, row_out * N + n, v, fx.Float32)
                    else:
                        _store(yp, row_out * N + n, v.to(fx.BFloat16), fx.BFloat16)

    @flyc.jit
    def go(x: fx.Tensor, w: fx.Tensor, s: fx.Tensor, y: fx.Tensor, stream: fx.Stream):
        mx8_wmma_1201(x, w, s, y).launch(grid=(NTILES,), block=(32,), stream=stream)

    return functools.partial(_run_compiled, go)


# ----------------------------------------------------------------------------
# gfx1201 wide batches (M > 48): four waves share one LDS activation tile
# ----------------------------------------------------------------------------


@functools.cache
def _build_wide_1201(
    M: int,
    N: int,
    K: int,
    HEAD: bool,
    BM: int = 64,
    WAVES: int = 8,
    PREFETCH_X: bool = False,
):
    """Each column's K order is fixed (0..K in 128-steps), so a row's result
    does not depend on M or on the other rows within this kernel."""
    BK, NT = 128, 1
    MT = BM // 16
    COLS = WAVES * NT * 16
    assert N % COLS == 0 and K % BK == 0
    STEPS = K // BK
    ROW_DW = 68
    W_DW = NT * 16 * ROW_DW
    X_BASE = WAVES * W_DW
    TOTAL_DW = X_BASE + BM * ROW_DW
    assert TOTAL_DW * 4 <= 65536
    THREADS = WAVES * 32
    X_ITERS = BM * (BK // 8) // THREADS
    SROW = K // 32

    @flyc.kernel
    def mx8_wide_1201(x: fx.Tensor, w: fx.Tensor, s: fx.Tensor, y: fx.Tensor):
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
        r4 = lane // 8
        c8 = lane % 8
        tile0 = (fx.block_idx.x * WAVES + wave) * NT
        m_base = fx.block_idx.y * BM
        wbase = wave * W_DW

        accs = [
            [fx.make_rmem_tensor(8, fx.Float32) for _ in range(NT)] for _ in range(MT)
        ]
        for mt in range_constexpr(MT):
            for nt in range_constexpr(NT):
                accs[mt][nt].fill(0)

        def issue_w(k_start):
            out = []
            for nt in range_constexpr(NT):
                row = (tile0 + nt) * 16 + r4
                regs = [
                    _raw_load_v4i32(
                        wp, row * K + c8 * 16 + k_start, g * 4 * K, _NT_LOAD_AUX
                    )
                    for g in range_constexpr(4)
                ]
                scales = [
                    _load_elem(
                        sp,
                        (row + g * 4) * SROW + k_start // 32 + c8 // 2,
                        fx.Uint8,
                    )
                    for g in range_constexpr(4)
                ]
                out.append((regs, scales))
            return out

        def store_w(loaded):
            for nt in range_constexpr(NT):
                regs, scales = loaded[nt]
                for g in range_constexpr(4):
                    sc = ((scales[g].to(fx.Int32) & 255) << 23).bitcast(fx.Float32)
                    vals = []
                    for i in range_constexpr(4):
                        lo, hi = _bf16_pairs_cvt(regs[g][i], sc)
                        vals.append(lo)
                        vals.append(hi)
                    base = wbase + nt * 16 * ROW_DW + (g * 4 + r4) * ROW_DW + c8 * 8
                    for v in range_constexpr(2):
                        fx.ptr_store(
                            fx.Vector.from_elements(vals[4 * v : 4 * v + 4], fx.Int32),
                            smem_ptr + (base + v * 4),
                        )

        def load_x(k_start):
            regs = []
            for it in range_constexpr(X_ITERS):
                cid = it * THREADS + tid
                xr = m_base + cid // 16
                xr = (xr < M).select(xr, fx.Int32(0))
                regs.append(
                    _raw_load_v4i32(xp, xr * (K * 2) + k_start * 2 + (cid % 16) * 16)
                )
            return regs

        def store_x(regs):
            for it in range_constexpr(X_ITERS):
                cid = it * THREADS + tid
                fx.ptr_store(
                    regs[it],
                    smem_ptr + (X_BASE + (cid // 16) * ROW_DW + (cid % 16) * 4),
                )

        def lds4(off):
            return fx.Vector.from_elements(
                [smem[off + i] for i in range_constexpr(4)], fx.Int32
            )

        def mma():
            for k16 in range_constexpr(BK // 16):
                b = [
                    lds4(wbase + nt * 16 * ROW_DW + cc * ROW_DW + half * 4 + k16 * 8)
                    for nt in range_constexpr(NT)
                ]
                for mt in range_constexpr(MT):
                    a = lds4(X_BASE + (mt * 16 + cc) * ROW_DW + k16 * 8 + half * 4)
                    for nt in range_constexpr(NT):
                        accs[mt][nt].store(
                            _wmma_bf16_rdna(a, b[nt], accs[mt][nt].load())
                        )

        def barrier():
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        if const_expr(PREFETCH_X):
            # Load step ii+1 into registers while step ii multiplies.
            store_w(issue_w(fx.Int32(0)))
            store_x(load_x(fx.Int32(0)))
            barrier()
            for ii in range(STEPS - 1):
                x_nxt = load_x((ii + 1) * BK)
                w_nxt = issue_w((ii + 1) * BK)
                fx.rocdl.sched_barrier(0)
                mma()
                fx.rocdl.sched_barrier(0)
                barrier()
                store_x(x_nxt)
                store_w(w_nxt)
                barrier()
            mma()
        else:
            store_w(issue_w(fx.Int32(0)))
            for ii in range(STEPS - 1):
                xr = load_x(ii * BK)
                w_nxt = issue_w((ii + 1) * BK)
                barrier()
                store_x(xr)
                barrier()
                mma()
                fx.rocdl.sched_barrier(0)
                store_w(w_nxt)
            xr = load_x(fx.Int32((STEPS - 1) * BK))
            barrier()
            store_x(xr)
            barrier()
            mma()

        for mt in range_constexpr(MT):
            for nt in range_constexpr(NT):
                n = (tile0 + nt) * 16 + cc
                for j in range_constexpr(8):
                    row = m_base + mt * 16 + half * 8 + j
                    if row < M:
                        v = accs[mt][nt][j]
                        if const_expr(HEAD):
                            _store(yp, row * N + n, v, fx.Float32)
                        else:
                            _store(yp, row * N + n, v.to(fx.BFloat16), fx.BFloat16)

    @flyc.jit
    def go(x: fx.Tensor, w: fx.Tensor, s: fx.Tensor, y: fx.Tensor, stream: fx.Stream):
        mx8_wide_1201(x, w, s, y).launch(
            grid=(N // COLS, (M + BM - 1) // BM), block=(THREADS,), stream=stream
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


def _wide_1201(x, weight, scales, head, stagger):
    """rdna._wide_wmma's BF16 tile shape with MX8 operands, any M."""
    from vllm.triton_utils import triton

    from .rdna import _skinny_gemm

    n, k = weight.shape
    m = x.numel() // k
    y = x.new_empty((*x.shape[:-1], n), dtype=torch.float32 if head else torch.bfloat16)
    bm, bn = 64, 128
    _skinny_gemm[(triton.cdiv(n, bn * stagger) * stagger, 1, triton.cdiv(m, bm))](
        x.contiguous(),
        weight.view(torch.uint8),
        scales,
        None,
        y,
        m,
        n,
        k,
        weight.stride(0),
        bm,
        bn,
        64,
        False,
        1,
        stagger,
        num_warps=4,
        num_stages=2,
    )
    return y


def operands_ok(x: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor) -> bool:
    n, k = weight.shape
    return (
        k % 1024 == 0
        and n % 16 == 0
        and x.dtype == torch.bfloat16
        and x.shape[-1] == k
        and weight.dtype in (torch.float8_e4m3fn, torch.uint8)
        and weight.is_contiguous()
        and scales.dtype == torch.uint8
        and scales.is_contiguous()
        and scales.shape == (n, k // 32)
        and n * k < 2**31
    )


def rdna_mx8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    *,
    head: bool,
    decode_graph: bool | None = None,
) -> torch.Tensor | None:
    """GDP input (BF16 out) or target head (FP32 out), see the module table.

    Returns None when no kernel covers the shape or width.
    The caller must check scales_exact() once per weight at load time.
    """
    if not operands_ok(x, weight, scales):
        return None
    n, k = weight.shape
    m = x.numel() // k
    if m <= 0:
        return None
    if on_gfx1201():
        config = _GFX1201_CONFIG.get((n, k))
        if config is None or head != (n == 131072):
            return None
        bk, stagger, waves_k = config
        if decode_graph is None:
            from .rdna import _use_decode_wmma

            decode_graph = _use_decode_wmma(m)
        y = x.new_empty((m, n), dtype=torch.float32 if head else torch.bfloat16)
        if m > 48:
            # Not the released wide order; fixed K order, row invariant above M48.
            kernel = _build_wide_1201(m, n, k, head, 64, 8 if head else 4, True)
            kernel(*_args(x, weight, scales, y))
            return y.view(*x.shape[:-1], n)
        if not decode_graph:
            return _wide_1201(x, weight, scales, head, stagger)
        kernel = _build_wmma_1201(m, n, k, head, bk, stagger, bk == 128 and m > 32)
        kernel(*_args(x, weight, scales, y))
        return y.view(*x.shape[:-1], n)
    if on_gfx1151():
        if (n, k) != (_GFX1151_HEAD if head else _GFX1151_GDP) or m > 48:
            return None
        y = x.new_empty((m, n), dtype=torch.float32 if head else torch.bfloat16)
        if m <= (4 if head else 5):
            _build_gemv_1151(m, n, k, head)(*_args(x, weight, scales, y))
        else:
            # Above M32 the released head is dense rdna_gemv (the lossless
            # WMMA fails its load check there): one row tile, K from 0.
            kernel = _build_wmma_1151(m, n, k, head, DENSE_ORDER=head and m > 32)
            kernel(*_args(x, weight, scales, y))
        return y.view(*x.shape[:-1], n)
    return None


@torch.no_grad()
def scales_exact(weight: torch.Tensor, scales: torch.Tensor) -> bool:
    """True when every block decodes exactly to BF16 in these kernels."""
    n, k = weight.shape
    q = weight.view(torch.uint8).view(n, k // 32, 32)
    zero = ((q & 127) == 0).all(-1)
    nan = ((q & 127) == 127).any(-1)
    ok = (scales >= SCALE_MIN) | zero
    return bool((ok & (scales <= SCALE_MAX) & ~nan).all())


@functools.cache
def build_selected_head_1151(M: int, N: int, K: int, SEL: int):
    """`_build_gemv_1151(M, N, K, True)` with the same per-row arithmetic.
    SEL 1: block b scores row ids[b] into column b while b < ctl[0].
    SEL 2: every row, only if ctl[1] != 0."""
    PARTS = 4
    STEPS = K // (256 * PARTS)

    @flyc.kernel
    def selected_mx8_gemv(
        a: fx.Tensor,
        q: fx.Tensor,
        s: fx.Tensor,
        y: fx.Tensor,
        ids: fx.Tensor,
        ctl: fx.Tensor,
    ):
        xp, qp, sp, yp, ip, cp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (a, q, s, y, ids, ctl)
        ]
        tid = fx.thread_idx.x
        lane = tid % 32
        wk = tid // 32
        col = fx.block_idx.x
        part = wk % PARTS
        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        partials = (
            shared.allocate(fx.Array[fx.Float32, M * PARTS, 16])
            .peek()
            .view(fx.make_layout((M, PARTS), (PARTS, 1)))
        )
        if const_expr(SEL == 1):
            live = fx.Int32(col) < _load_elem(cp, 0, fx.Int32)
            row = _load_elem(ip, live.select(fx.Int32(col), fx.Int32(0)), fx.Int32)
        else:
            live = _load_elem(cp, 1, fx.Int32) != 0
            row = fx.Int32(col)
        if live:
            off = part * 32 + lane
            runs = [s_ * PARTS * 32 + off for s_ in range_constexpr(STEPS)]
            words = [
                _raw_load_i32(qp, row * K + runs[s_] * 8, 0, _NT_LOAD_AUX, 2)
                for s_ in range_constexpr(STEPS)
            ]
            scales = [
                _load_elem(sp, row * (K // 32) + runs[s_] // 4, fx.Uint8)
                for s_ in range_constexpr(STEPS)
            ]
            fx.rocdl.sched_barrier(0)
            accs = fx.make_rmem_tensor(M, fx.Float32)
            accs.fill(0)
            for s_ in range_constexpr(STEPS):
                sc = _scale256(scales[s_].to(fx.Int32))
                pairs = fx.make_rmem_tensor(4, fx.Int32)
                for h in range_constexpr(2):
                    lo, hi = _bf16_pairs(words[s_][h], sc)
                    pairs[2 * h] = lo
                    pairs[2 * h + 1] = hi
                for m in range_constexpr(M):
                    v = accs[m]
                    xv = _raw_load_v4i32(
                        xp, off * 16, m * K * 2 + s_ * (K * 2 // STEPS)
                    )
                    vs = [_pair(pairs[j], xv[j]) for j in range_constexpr(4)]
                    v = v + ((vs[0] + vs[1]) + (vs[2] + vs[3]))
                    accs[m] = v
            for m in range_constexpr(M):
                v = accs[m]
                for j in range_constexpr(4):
                    v = v + v.shuffle_xor(8 >> j, 32)
                v = v + v.shuffle_xor(16, 32)
                if lane == 0:
                    partials[m, wk] = v
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
            if tid < M:
                result = (partials[tid, 0] + partials[tid, 2]) + (
                    partials[tid, 1] + partials[tid, 3]
                )
                _store(yp, tid * N + col, result, fx.Float32)

    @flyc.jit
    def run(
        a: fx.Tensor,
        q: fx.Tensor,
        s: fx.Tensor,
        y: fx.Tensor,
        ids: fx.Tensor,
        ctl: fx.Tensor,
        stream: fx.Stream,
    ):
        selected_mx8_gemv(a, q, s, y, ids, ctl).launch(
            grid=(N,), block=(32 * PARTS,), stream=stream
        )

    return functools.partial(_run_compiled, run)
