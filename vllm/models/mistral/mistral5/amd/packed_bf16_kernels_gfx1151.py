# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1151 FlyDSL GEMMs that read BF16 weights in the bf16x12 format.

Both kernels decode the 12-bit records of `packed_bf16_gfx1151` to the exact
BF16 weights and reproduce the reduction order of the GEMM that
`rocm_unquantized_gemm_impl` picks for the same shape, so outputs are
bit-identical to it:
    gemv  1 to 5 rows, wvSplitK: per-lane DOT2 chains over 8-value groups
          (two groups per step when K >= 1024), then a DPP and row tree
    wmma  more rows, hipBLASLt: 16x16x16 BF16 WMMA tiles whose K loop starts
          at 128 * (column tile % STAGGER) and wraps around
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

_NT_LOAD_AUX = 6  # slc | dlc: each weight byte is read once per call
# hipBLASLt's K stagger, in 128-element steps, by K.
_STAGGER = {768: 4, 1536: 8, 3072: 16}


def _load_elem(ptr, off, dtype):
    view = fx.make_view(ptr + off, fx.make_layout(1, 1))
    frag = fx.make_rmem_tensor(1, dtype)
    fx.copy(fx.make_copy_atom(fx.rocdl.BufferCopy(dtype.width), dtype), view, frag)
    return frag.load()[0]


def _raw_load(ptr, voff_bytes, imm_bytes=0, aux=0, width=4):
    i32 = ir.IntegerType.get_signless(32)
    vo = (fx.Int32(voff_bytes) + fx.Int32(imm_bytes)).ir_value()
    res = llvm.call_intrinsic(
        ir.VectorType.get([width], i32),
        f"llvm.amdgcn.raw.ptr.buffer.load.v{width}i32",
        [fx.rocdl.get_buffer_rsrc(ptr), vo, fx.Int32(0).ir_value()]
        + [fx.Int32(aux).ir_value()],
        [],
        [],
    )
    return fx.Vector(res, shape=width, dtype=fx.Int32)


def _raw_load_v4i32(ptr, voff_bytes, imm_bytes=0, aux=0):
    return _raw_load(ptr, voff_bytes, imm_bytes, aux)


def _store(ptr, off, val, dtype):
    view = fx.make_view(ptr + off, fx.make_layout(1, 1))
    frag = fx.make_rmem_tensor(1, dtype)
    frag.store(fx.Vector.from_elements([val], dtype))
    fx.copy(fx.make_copy_atom(fx.rocdl.BufferCopy(dtype.width), dtype), frag, view)


def _dot2_bf16(a_i32, b_i32, acc):
    pair_ty = ir.VectorType.get([2], fx.BFloat16.ir_type)
    la = llvm.bitcast(pair_ty, fx.Int32(a_i32).ir_value())
    lb = llvm.bitcast(pair_ty, fx.Int32(b_i32).ir_value())
    return fx.Float32(
        fx.rocdl.fdot2_f32_bf16_(fx.Float32.ir_type, la, lb, acc.ir_value())
    )


def _wmma_bf16(a, b, c):
    ty = ir.VectorType.get([16], ir.IntegerType.get_signless(16))
    out = ir.VectorType.get([8], fx.Float32.ir_type)
    left = llvm.bitcast(ty, a.ir_value())
    right = llvm.bitcast(ty, b.ir_value())
    return fx.Vector(
        fx.rocdl.wmma_f32_16x16x16_bf16_(out, left, right, c.ir_value()),
        shape=8,
        dtype=fx.Float32,
    )


def _smd_dword(s, d, e2, j):
    """BF16 pair j of a record: sign and mantissa bytes of `s` duplicated into
    their positions, exponents `e2` minus the offsets in `d`."""
    b = (2 * j) & 3
    sel = b | (b << 8) | ((b + 1) << 16) | ((b + 1) << 24)
    t = fx.Int32(fx.rocdl.perm_b32(fx.Int32(0), s, fx.Int32(sel)))
    shift = 7 - 4 * j
    offsets = (d << shift if shift > 0 else d >> -shift) & 0x07800780
    return (t & (0x807F807F - (1 << 32))) | (e2 - offsets)


@functools.cache
def _build_gemv(M: int, N: int, K: int):
    # wvSplitK reads two 8-value groups per lane and step from K = 1024.
    GROUPS = 2 if K >= 1024 else 1
    WAVES = 4  # one output row per wave
    STEPS = K // (256 * GROUPS)

    @flyc.kernel
    def packed_gemv(
        a: fx.Tensor, p0: fx.Tensor, e: fx.Tensor, esc: fx.Tensor, y: fx.Tensor
    ):
        xp, wp, ep, rp, yp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (a, p0, e, esc, y)
        ]
        tid = fx.thread_idx.x
        lane = tid % 32
        row = fx.block_idx.x * WAVES + tid // 32
        # Four adjacent 64-value bases in each wave-uniform word.
        bases = [
            _load_elem(ep, row * (K // 256) + s * GROUPS + g, fx.Int32)
            for s in range_constexpr(STEPS)
            for g in range_constexpr(GROUPS)
        ]
        off = lane * GROUPS
        records = [
            _raw_load(
                wp,
                (row * (K // 8) + off) * 12,
                (s * 32 * GROUPS + g) * 12,
                _NT_LOAD_AUX,
                3,
            )
            for s in range_constexpr(STEPS)
            for g in range_constexpr(GROUPS)
        ]
        fx.rocdl.sched_barrier(0)
        accs = fx.make_rmem_tensor(M, fx.Float32)
        accs.fill(0)
        for s in range_constexpr(STEPS):
            word = bases[s * GROUPS]
            if const_expr(GROUPS == 2):
                word = (lane < 16).select(word, bases[s * GROUPS + 1])
            base = (word >> (((lane * GROUPS // 8) % 4) * 8)) & 255
            e2 = base * 0x00800080
            pairs = fx.make_rmem_tensor(4 * GROUPS, fx.Int32)
            if base == 255:
                # Escaped block: read the raw BF16 values from the dense weight.
                for g in range_constexpr(GROUPS):
                    idx = records[s * GROUPS + g][2]
                    raw = _raw_load_v4i32(rp, idx * 128 + ((off + g) % 8) * 16)
                    for j in range_constexpr(4):
                        pairs[g * 4 + j] = raw[j]
            else:
                for g in range_constexpr(GROUPS):
                    rec = records[s * GROUPS + g]
                    for j in range_constexpr(4):
                        pairs[g * 4 + j] = _smd_dword(rec[j // 2], rec[2], e2, j)
            for m in range_constexpr(M):
                v = accs[m]
                for g in range_constexpr(GROUPS):
                    xv = _raw_load_v4i32(
                        xp, off * 16, m * K * 2 + s * (K * 2 // STEPS) + g * 16
                    )
                    for j in range_constexpr(4):
                        v = _dot2_bf16(pairs[g * 4 + j], xv[j], v)
                accs[m] = v
        for m in range_constexpr(M):
            v = accs[m]
            for j in range_constexpr(4):
                v = v + v.shuffle_xor(8 >> j, 32)
            v = v + v.shuffle_xor(16, 32)
            if lane == 0:
                _store(
                    yp, m * N + row, (v + fx.Float32(0.0)).to(fx.BFloat16), fx.BFloat16
                )

    @flyc.jit
    def run(
        a: fx.Tensor,
        p0: fx.Tensor,
        e: fx.Tensor,
        esc: fx.Tensor,
        y: fx.Tensor,
        stream: fx.Stream,
    ):
        packed_gemv(a, p0, e, esc, y).launch(
            grid=(N // WAVES,), block=(32 * WAVES,), stream=stream
        )

    return functools.partial(_run_compiled, run)


@functools.cache
def _build_wmma(M: int, N: int, K: int):
    assert 1 <= M <= 48 and N % 16 == 0 and K % 256 == 0
    # hipBLASLt starts each output column tile's K loop at 128 * (tile % STAGGER).
    STAGGER = _STAGGER[K]
    # Each wave shares the decoded weights across up to three WMMA tiles.
    MT = (M + 15) // 16
    NTILES = N // 16
    WAVES = 4 if NTILES >= 512 and NTILES % 4 == 0 else 1
    # Map waves to the same K slice to share activation loads through L0.
    SAME_STAGGER = WAVES > 1 and NTILES % (WAVES * STAGGER) == 0
    PIPE = K == 3072
    STEPS = K // 256
    ROW_DW = 100  # 256 packed weights plus four dwords of padding.
    WAVE_DW = 16 * ROW_DW

    @flyc.kernel
    def packed_wmma(
        x: fx.Tensor,
        w: fx.Tensor,
        e: fx.Tensor,
        esc: fx.Tensor,
        y: fx.Tensor,
    ):
        xp, wp, ep, rp, yp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (x, w, e, esc, y)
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

        n = tile * 16 + cc
        wbase_lds = wk * WAVE_DW

        accs = [fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(MT)]
        for mt in range_constexpr(MT):
            accs[mt].fill(0)

        x_row_bytes = [(((mt * 16 + cc) % M) * K * 2) for mt in range_constexpr(MT)]
        e_row_off = n * (K // 256)
        k_start0 = (tile % STAGGER) * 128
        row_stride_bytes = K * 3 // 2

        # Period-3 base offsets for BK=256 (12 v4i32 loads/wave, only 6 addr VGPRs).
        ld256_q = []
        st256_q = []
        for q in range_constexpr(3):
            idx = q * 32 + lane
            r = idx // 24
            c = idx % 24
            ld256_q.append((tile * 16 + r) * row_stride_bytes + c * 16)
            st256_q.append(wbase_lds + r * ROW_DW + c * 4)

        rd_lds_base = wbase_lds + cc * ROW_DW + half * 3

        def issue_w256(k_start):
            k_bytes = (k_start // 2) * 3
            out = []
            for g in range_constexpr(4):
                row_add = g * 4 * row_stride_bytes
                for q in range_constexpr(3):
                    out.append(
                        _raw_load_v4i32(wp, ld256_q[q] + k_bytes, row_add, _NT_LOAD_AUX)
                    )
            return out

        def issue_w128(k_start):
            k_bytes = (k_start // 2) * 3
            out = []
            for s in range_constexpr(6):
                idx = s * 32 + lane
                r = idx // 12
                c = idx % 12
                out.append(
                    _raw_load_v4i32(
                        wp, (tile * 16 + r) * row_stride_bytes + c * 16 + k_bytes
                    )
                )
            return out

        def issue_e(k_start):
            return _load_elem(ep, e_row_off + k_start // 256, fx.Int32)

        def store_lds256(w_regs):
            for g in range_constexpr(4):
                lds_add = g * 4 * ROW_DW
                for q in range_constexpr(3):
                    fx.ptr_store(w_regs[g * 3 + q], smem_ptr + (st256_q[q] + lds_add))

        def store_lds128(w_regs):
            for s in range_constexpr(6):
                idx = s * 32 + lane
                r = idx // 12
                c = idx % 12
                fx.ptr_store(w_regs[s], smem_ptr + (wbase_lds + r * ROW_DW + c * 4))

        def decode_and_mma(k_start, base_word, nblks):
            for blk in range_constexpr(nblks):
                b = (base_word >> ((((k_start // 64) + blk) % 4) * 8)) & 255
                e2 = b * 0x00800080
                is_esc = b == 255
                for jj in range_constexpr(4):
                    j = blk * 4 + jj
                    raw4 = fx.make_rmem_tensor(4, fx.Int32)
                    if is_esc:
                        esc_idx = smem[rd_lds_base + (blk * 8) * 3 + 2]
                        vals = _raw_load_v4i32(rp, esc_idx * 128 + (jj * 2 + half) * 16)
                        for t in range_constexpr(4):
                            raw4[t] = vals[t]
                    else:
                        lo_off = rd_lds_base + j * 6
                        v0 = smem[lo_off]
                        v1 = smem[lo_off + 1]
                        v2 = smem[lo_off + 2]
                        for t in range_constexpr(4):
                            raw4[t] = _smd_dword(v0 if t < 2 else v1, v2, e2, t)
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
                        accs[mt].store(_wmma_bf16(a, pairs, accs[mt].load()))

        # An odd K stagger needs one half tile at each end.
        odd = (k_start0 & 255) != 0
        aligned = odd.select((k_start0 + 128) % K, k_start0)
        steps = odd.select(fx.Int32(STEPS - 1), fx.Int32(STEPS))

        if const_expr(PIPE):
            e_buf = fx.make_rmem_tensor(1, fx.Int32)
            if odd:
                w0 = issue_w128(k_start0)
                e0 = issue_e(k_start0)
                store_lds128(w0)
                first = issue_w256(aligned)
                e_first = issue_e(aligned)
                fx.rocdl.sched_barrier(0)
                decode_and_mma(k_start0, e0, 2)
                fx.rocdl.sched_barrier(0)
                store_lds256(first)
                e_buf[0] = e_first
            else:
                first = issue_w256(aligned)
                e_buf[0] = issue_e(aligned)
                store_lds256(first)

            for ii in range(steps - 1):
                cur = (ii * 256 + aligned) % K
                nxt = ((ii + 1) * 256 + aligned) % K
                w_next = issue_w256(nxt)
                e_next = issue_e(nxt)
                fx.rocdl.sched_barrier(0)
                decode_and_mma(cur, e_buf[0], 4)
                fx.rocdl.sched_barrier(0)
                store_lds256(w_next)
                e_buf[0] = e_next
            decode_and_mma(((steps - 1) * 256 + aligned) % K, e_buf[0], 4)
        else:
            # Short K projections favor occupancy over prefetching the next tile.
            if odd:
                w0 = issue_w128(k_start0)
                e0 = issue_e(k_start0)
                store_lds128(w0)
                fx.rocdl.sched_barrier(0)
                decode_and_mma(k_start0, e0, 2)
            for ii in range(steps):
                cur = (ii * 256 + aligned) % K
                wc = issue_w256(cur)
                ec = issue_e(cur)
                store_lds256(wc)
                fx.rocdl.sched_barrier(0)
                decode_and_mma(cur, ec, 4)

        if odd:
            end = k_start0 - 128
            last = issue_w128(end)
            e_last = issue_e(end)
            store_lds128(last)
            fx.rocdl.sched_barrier(0)
            decode_and_mma(end, e_last, 2)

        for mt in range_constexpr(MT):
            for j in range_constexpr(8):
                if const_expr(mt * 16 + 2 * j < M):
                    row_out = mt * 16 + 2 * j + half
                    if row_out < M:
                        _store(
                            yp,
                            row_out * N + n,
                            accs[mt][j].to(fx.BFloat16),
                            fx.BFloat16,
                        )

    @flyc.jit
    def go(
        x: fx.Tensor,
        w: fx.Tensor,
        e: fx.Tensor,
        esc: fx.Tensor,
        y: fx.Tensor,
        stream: fx.Stream,
    ):
        packed_wmma(x, w, e, esc, y).launch(
            grid=(NTILES // WAVES, 1), block=(WAVES * 32,), stream=stream
        )

    return functools.partial(_run_compiled, go)


def packed_gemm(
    x: torch.Tensor,
    p0: torch.Tensor,
    e: torch.Tensor,
    esc: torch.Tensor,
    *,
    split_k: bool,
) -> torch.Tensor:
    """BF16 x [M, K] times the packed weight, as wvSplitK (`split_k`, M <= 5) or
    hipBLASLt (M <= 48) computes it with the dense weight. `esc` holds the
    dense weight's rows in int16 blocks of 64."""
    n, blocks = e.shape
    k = blocks * 64
    m = x.numel() // k
    build = _build_gemv if split_k else _build_wmma
    y = x.new_empty((m, n))
    build(m, n, k)(
        x.contiguous().view(-1).view(torch.int32),
        p0.view(-1).view(torch.int32),
        e.view(-1).view(torch.int32),
        esc.view(-1).view(torch.int32),
        y.view(-1),
        torch.cuda.current_stream(),
    )
    return y
