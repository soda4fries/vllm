# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1151 W4A16 GEMM for 9-16 BF16 rows on asymmetric INT4 weights, group 32.

Bit-exact with `_triton_w4a16_skinny_fmt_kernel` at these widths: the same BF16
weights `round((q - zp) * scale)` go through one 16x16x16 BF16 WMMA chain in
ascending K, starting from zero. The Triton kernel expands every nibble with
scalar integer ops, a generic FP32 to BF16 conversion and a 32-row tile. Here

* nibbles convert four at a time through `v_cvt_f32_ubyte`, and `q - zp` stays
  in FP32, whose high half is already the BF16 operand of the scale multiply.
* eight waves share one staged tile of activation rows, and weights stream past
  the MALL one 256-wide K step ahead of the arithmetic.

Weights are read in the layout of `RDNAHybridW4A16LinearKernel`: codes
`[N, K / 8]` int32 (ExLlama shuffle), scales `[N, K / 32]` BF16 and zero points
`[N / 8, K / 32]` int32.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl.expr import const_expr, range_constexpr

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

MIN_ROWS, MAX_ROWS = 9, 16


def _raw_load(ptr, voff_bytes, width: int, aux: int = 0):
    i32 = ir.IntegerType.get_signless(32)
    ty = i32 if width == 1 else ir.VectorType.get([width], i32)
    name = "i32" if width == 1 else f"v{width}i32"
    res = llvm.call_intrinsic(
        ty,
        f"llvm.amdgcn.raw.ptr.buffer.load.{name}",
        [
            fx.rocdl.get_buffer_rsrc(ptr),
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(0).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )
    return fx.Int32(res) if width == 1 else fx.Vector(res, shape=width, dtype=fx.Int32)


def _raw_store_v4i32(ptr, voff_bytes, vec4):
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v4i32",
        [
            vec4.ir_value(),
            fx.rocdl.get_buffer_rsrc(ptr),
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(0).ir_value(),
            fx.Int32(0).ir_value(),
        ],
        [],
        [],
    )


def _perm(hi, lo, sel):
    return fx.Int32(fx.rocdl.perm_b32(fx.Int32(hi), fx.Int32(lo), fx.Int32(sel)))


def _ubyte_f32(word, i: int):
    """FP32 value of byte i (one v_cvt_f32_ubyte)."""
    f32 = fx.Float32.ir_type
    byte = (word >> (8 * i)) & 255
    return fx.Float32(llvm.uitofp(f32, fx.Int32(byte).ir_value()))


def _mul_bf16(a_f32, b_i32):
    """BF16 product of two high halves, in the low half of the result.

    LLVM lowers the BF16 multiply of the Triton kernel to `v_dot2_bf16_bf16`,
    whose rounding differs from an IEEE FP32 product rounded to nearest BF16.
    The low halves of both operands must be zero.
    """
    pair = ir.VectorType.get([2], fx.BFloat16.ir_type)
    zero = llvm.mlir_constant(ir.FloatAttr.get(fx.BFloat16.ir_type, 0.0))
    res = llvm.call_intrinsic(
        fx.BFloat16.ir_type,
        "llvm.amdgcn.fdot2.bf16.bf16",
        [
            llvm.bitcast(pair, a_f32.bitcast(fx.Int32).ir_value()),
            llvm.bitcast(pair, fx.Int32(b_i32).ir_value()),
            zero,
        ],
        [],
        [],
    )
    bits = llvm.bitcast(ir.IntegerType.get_signless(16), res)
    return fx.Int32(llvm.zext(ir.IntegerType.get_signless(32), bits))


def _pack_bf16(lo, hi):
    a = lo.bitcast(fx.Int16).to(fx.Int32) & 0xFFFF
    return a | (hi.bitcast(fx.Int16).to(fx.Int32) << 16)


def _wmma_bf16(a, b, c):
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


@functools.cache
def _build(K: int):
    BK = 256
    assert K % BK == 0
    WAVES, W_AUX = 8, 6  # slc | dlc: stream weights past the MALL
    STEPS = K // BK
    THREADS = 32 * WAVES
    ROW_B, S_ROW_B = K // 2, K // 16
    # LDS dwords. Rows carry padding dwords to spread them over the banks.
    W_ROW_DW, X_ROW_DW = 36, 132
    W_TILE_DW = 16 * W_ROW_DW
    X_BASE_DW = WAVES * W_TILE_DW
    TOTAL_DW = X_BASE_DW + 16 * X_ROW_DW

    @flyc.kernel
    def int4_wmma_gfx1151(
        a: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        zp: fx.Tensor,
        out: fx.Tensor,
        rows: fx.Int32,
        a_row_b: fx.Int32,
        N: fx.Int32,
    ):
        ap, wp, sp, zpp, op = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (a, w, s, zp, out)
        ]
        shared = fx.SharedAllocator()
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
        n_base = (fx.block_idx.x * WAVES + wk) * 16
        n = n_base + cc
        w_lds = wk * W_TILE_DW
        # Four rows per load, eight lanes (128 bytes) per row.
        w_r = lane // 8
        w_c = lane % 8
        w_off = (n_base + w_r) * ROW_B + w_c * 16
        zp_off = (n >> 3) * (4 * (K // 32))
        zp_shift = (n & 7) * 4

        def barrier():
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        def issue_w(step):
            return [
                _raw_load(wp, w_off + step * (BK // 2) + 4 * g * ROW_B, 4, W_AUX)
                for g in range_constexpr(4)
            ]

        def issue_q(step):
            """Scales and zero points of this step's eight groups."""
            zs = zp_off + step * 32
            return [
                _raw_load(sp, n * S_ROW_B + step * 16, 4),
                _raw_load(zpp, zs, 4),
                _raw_load(zpp, zs + 16, 4),
            ]

        def stage_x(step):
            # 16 rows x 512 bytes, 16 bytes per thread and iteration.
            for cid in range(tid, rows << 5, THREADS):
                xr = cid >> 5
                xc = cid & 31
                xv = _raw_load(ap, xr * a_row_b + step * (BK * 2) + (xc << 4), 4)
                fx.ptr_store(xv, smem_ptr + (X_BASE_DW + xr * X_ROW_DW + (xc << 2)))

        def x_frag(off):
            return fx.Vector.from_elements(
                [smem[off + i] for i in range_constexpr(8)], fx.Int32
            )

        def decode(word, scale, zero):
            """Eight ExLlama nibbles -> four BF16 pairs in K order."""
            n04 = word & 0x0F0F0F0F  # bytes k0, k4, k1, k5
            n26 = (word >> 4) & 0x0F0F0F0F  # bytes k2, k6, k3, k7
            pairs = []
            for src, lo in ((n04, 0), (n26, 0), (n04, 1), (n26, 1)):
                # A small integer fits the high (BF16) half of its FP32 value.
                even = _mul_bf16(_ubyte_f32(src, lo) - zero, scale)
                odd = _mul_bf16(_ubyte_f32(src, lo + 2) - zero, scale)
                pairs.append(_perm(odd, even, 0x05040100))
            return pairs

        x_row = X_BASE_DW + (cc < rows).select(cc, fx.Int32(0)) * X_ROW_DW
        acc = fx.make_rmem_tensor(8, fx.Float32)
        acc.fill(0)
        w_buf = fx.make_rmem_tensor(16, fx.Int32)
        q_buf = fx.make_rmem_tensor(12, fx.Int32)

        def hold(w_regs, q_regs, w_dst, q_dst):
            for g in range_constexpr(4):
                for i in range_constexpr(4):
                    w_dst[4 * g + i] = w_regs[g][i]
            for g in range_constexpr(3):
                for i in range_constexpr(4):
                    q_dst[4 * g + i] = q_regs[g][i]

        def run_step(step, w_src, q_src, acc_t):
            stage_x(step)
            for g in range_constexpr(4):
                dst = w_lds + (4 * g + w_r) * W_ROW_DW + w_c * 4
                vec = fx.Vector.from_elements(
                    [w_src[4 * g + i] for i in range_constexpr(4)], fx.Int32
                )
                fx.ptr_store(vec, smem_ptr + dst)
            q_now = [q_src[i] for i in range_constexpr(12)]
            if step + 1 < STEPS:
                hold(issue_w(step + 1), issue_q(step + 1), w_src, q_src)
            barrier()
            for g in range_constexpr(BK // 32):
                sw = q_now[g // 2]
                scale = (sw & -65536) if const_expr(g % 2) else sw << 16
                zero = (q_now[4 + g] >> zp_shift) & 15
                zero = fx.Float32(llvm.uitofp(fx.Float32.ir_type, zero.ir_value()))
                off = w_lds + cc * W_ROW_DW + g * 4 + half * 2
                raw = decode(smem[off], scale, zero) + decode(
                    smem[off + 1], scale, zero
                )
                # Each half decoded 16 of the 32 columns: k 0-15 and k 16-31.
                first = half == 0
                b0, b1 = [], []
                for d in raw:
                    o = d.shuffle_xor(16, 32)
                    b0.append(first.select(d, o))
                    b1.append(first.select(o, d))
                acc_t.store(
                    _wmma_bf16(
                        fx.Vector.from_elements(b0, fx.Int32),
                        x_frag(x_row + g * 16),
                        acc_t.load(),
                    )
                )
                acc_t.store(
                    _wmma_bf16(
                        fx.Vector.from_elements(b1, fx.Int32),
                        x_frag(x_row + g * 16 + 8),
                        acc_t.load(),
                    )
                )
            barrier()

        hold(issue_w(fx.Int32(0)), issue_q(fx.Int32(0)), w_buf, q_buf)
        for step in range(STEPS):
            run_step(step, w_buf, q_buf, acc)

        # WMMA columns are split over the wave halves. Swap them so that each
        # lane writes eight consecutive logits of row cc.
        v = [acc[j].to(fx.BFloat16) for j in range_constexpr(8)]
        q = [_pack_bf16(v[2 * j], v[2 * j + 1]) for j in range_constexpr(4)]
        first = half == 0
        r0 = first.select(q[2], q[0]).shuffle_xor(16, 32)
        r1 = first.select(q[3], q[1]).shuffle_xor(16, 32)
        ev0, ev1 = first.select(q[0], r0), first.select(q[1], r1)
        od0, od1 = first.select(r0, q[2]), first.select(r1, q[3])
        logits = fx.Vector.from_elements(
            [
                _perm(od0, ev0, 0x05040100),
                _perm(od0, ev0, 0x07060302),
                _perm(od1, ev1, 0x05040100),
                _perm(od1, ev1, 0x07060302),
            ],
            fx.Int32,
        )
        if cc < rows:
            _raw_store_v4i32(op, (cc * N + n_base + half * 8) * 2, logits)

    @flyc.jit
    def go(
        a: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        zp: fx.Tensor,
        out: fx.Tensor,
        rows: fx.Int32,
        a_row_b: fx.Int32,
        N: fx.Int32,
        groups: fx.Int32,
        stream: fx.Stream,
    ):
        int4_wmma_gfx1151(a, w, s, zp, out, rows, a_row_b, N).launch(
            grid=(groups,), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, go)


def supports(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    w_zp: torch.Tensor | None,
    group_size: int,
) -> bool:
    rows, k = x.shape
    n = w_q.shape[0]
    return (
        MIN_ROWS <= rows <= MAX_ROWS
        and group_size == 32
        and k % 256 == 0
        and n % 128 == 0
        and w_zp is not None
        and x.dtype == w_s.dtype == torch.bfloat16
        and x.stride(1) == 1
        and x.stride(0) % 2 == 0
        and all(t.is_contiguous() for t in (w_q, w_s, w_zp))
        and w_q.nbytes < 1 << 31
    )


def int4_wmma(
    x: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor, w_zp: torch.Tensor
) -> torch.Tensor:
    """`x @ dequant(W).T` as BF16 for inputs accepted by `supports`."""
    rows, k = x.shape
    n = w_q.shape[0]
    out = x.new_empty((rows, n))
    flat = x.as_strided(((rows - 1) * x.stride(0) + k,), (1,))
    _build(k)(
        flat.view(torch.int32),
        w_q.view(-1).view(torch.int32),
        w_s.view(-1).view(torch.int32),
        w_zp.view(-1),
        out.view(-1).view(torch.int32),
        rows,
        x.stride(0) * 2,
        n,
        n // 128,
        torch.cuda.current_stream(),
    )
    return out
