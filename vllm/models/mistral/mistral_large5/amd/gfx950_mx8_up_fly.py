# SPDX-License-Identifier: Apache-2.0
"""One wave per 16x32 output. Stream W directly and swizzle X in LDS."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T, Vector

from .gfx950_gdp_fused import _bpermute_f32

K, N = 3072, 4096
DEPTH = 5


def _pointer(addr, ty, alignment):
    return fx.inttoptr(fx.PointerType.get(ty, fx.AddressSpace.Global, alignment), addr)


def _load8(src, lo, hi):
    a = Vector(fx.ptr_load(src + lo, result_type=T.vec(4, T.i32)))
    b = Vector(fx.ptr_load(src + hi, result_type=T.vec(4, T.i32)))
    return a.shuffle(b, list(range(8)))


def _dot(w, a, acc, sw, sa):
    return Vector(
        fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4(
            T.vec(4, T.f32),
            [
                fx.as_ir_value(w),
                fx.as_ir_value(a),
                fx.as_ir_value(acc),
                0,
                0,
                0,
                fx.as_ir_value(sw),
                0,
                fx.as_ir_value(sa),
            ],
        )
    )


def _pack(a, b):
    return fx.Int32(
        fx.rocdl.cvt_pk_fp8_f32(
            T.i32, fx.as_ir_value(a), fx.as_ir_value(b), fx.Int32(0).ir_value(), False
        )
    )


def _bf16_pair(a, b):
    """Two floats rounded to BF16 in one word: v_cvt_pk_bf16_f32.

    FlyDSL's cvt_pk_bf16_f32 is inline assembly. LLVM cannot see that it reads
    an MFMA result and leaves out the wait states.
    """
    pair = Vector.from_elements([a, b], fx.Float32)
    pair = llvm.FPTruncOp(T.vec(2, T.bf16), fx.as_ir_value(pair)).result
    return fx.Int32(llvm.bitcast(T.i32, pair))


def _quant(acc, lut, lane):
    vals = []
    for vec in acc:
        for i in (0, 2):
            code = _bf16_pair(vec[i], vec[i + 1])
            for index in (code & 65535, code.shrui(fx.Int32(16))):
                vals.append(fx.Float32(fx.ptr_load(lut + index)))
    v = vals[0]
    for other in vals[1:]:
        v = (v > other).select(v, other)
    for delta in (16, 32):
        u = _bpermute_f32(lane ^ delta, v)
        v = (v > u).select(v, u)
    # BF16 mantissas are multiples of 2^-7. Carry above 1.75 and
    # subtract log2(256) to implement ceil(log2(amax / 448)).
    code = (v.bitcast(fx.Int32) + 0x1F0000).shrui(fx.Int32(23)) - 8
    code = (code > 0).select(code, fx.Int32(0))
    scale = ((fx.Int32(254) - code) << 23).bitcast(fx.Float32)
    vals = [v * scale for v in vals]
    words = [
        (_pack(vals[i], vals[i + 1]) & 65535) | (_pack(vals[i + 2], vals[i + 3]) << 16)
        for i in (0, 4)
    ]
    return words, code


@functools.cache
def build():
    @fx.struct
    class Ring:
        data: fx.Array[fx.Int32, (DEPTH + 1) * 512, 16]

    @flyc.kernel(name="ml5_mx8_up_relu2", known_block_size=[64, 1, 1])
    def kernel(
        x: fx.Int64,
        w: fx.Int64,
        xs: fx.Int64,
        ws: fx.Int64,
        lut: fx.Int64,
        q: fx.Int64,
        s: fx.Int64,
    ):
        lane = fx.Int32(fx.thread_idx.x)
        mb = fx.Int32(fx.block_idx.x)
        nb = fx.Int32(fx.block_idx.y)
        row = mb * 16 + lane % 16
        part = lane // 16
        group = nb * 2
        ring = fx.SharedAllocator().allocate(Ring).peek().data.ptr
        src = _pointer(w, T.i32, 16)
        scales_a = _pointer(xs, T.i32, 4) + row * (K // 128)
        scales_b = _pointer(ws, T.i32, 4) + (nb * 32 + lane % 16) * (K // 128)
        acc = [Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
        arow = mb * 16 + lane // 8
        ac = ((lane % 8) ^ (lane // 8)) * 16
        frag = (lane % 16) * 32
        shift = part * 8
        pending = []
        for z in range_constexpr(K // 128 + DEPTH):
            if const_expr(z < K // 128):
                words = [
                    _load8(
                        src + (group + j) * (K * 4) + lane * 4, z * 512, z * 512 + 256
                    )
                    for j in range(2)
                ]
                sa = fx.Int32(fx.ptr_load(scales_a + z)).shrui(shift)
                sw = [
                    fx.Int32(fx.ptr_load(scales_b + j * (K // 8) + z)).shrui(shift)
                    for j in range(2)
                ]
                pending.append((words, sa, sw))
                for half in range_constexpr(2):
                    ptr = _pointer(x, T.i8, 16) + (arow + half * 8) * K + ac + z * 128
                    dst = ring + (z % (DEPTH + 1)) * 512 + half * 256
                    fx.rocdl.global_load_async_lds(
                        fx.to_llvm_ptr(ptr), fx.to_llvm_ptr(dst), 16, 0
                    )
                fx.rocdl.asyncmark()
            if const_expr(z >= DEPTH):
                step = z - DEPTH
                fx.rocdl.wait_asyncmark(min(DEPTH, K // 128 - 1 - step))
                slot = ring + (step % (DEPTH + 1)) * 512 + frag
                a = _load8(slot, (part ^ (lane % 8)) * 4, ((part + 4) ^ (lane % 8)) * 4)
                # The next step's DMA refills this slot. It counts on vmcnt, so LLVM
                # does not order it after these ds_reads.
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                ww, ax, bw = pending[step]
                acc = [_dot(ww[i], a, acc[i], bw[i], ax) for i in range(2)]
        packed, sb = _quant(acc, _pointer(lut, T.f32, 4), lane)
        dest = _pointer(q, T.i32, 4) + row * (N // 4) + nb * 8 + part
        fx.ptr_store(packed[0], dest)
        fx.ptr_store(packed[1], dest + 4)
        if part == 0:
            fx.ptr_store(sb.to(fx.Int8), _pointer(s, T.i8, 1) + row * (N // 32) + nb)

    @flyc.jit
    def launch(
        x: fx.Int64,
        w: fx.Int64,
        xs: fx.Int64,
        ws: fx.Int64,
        lut: fx.Int64,
        q: fx.Int64,
        s: fx.Int64,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(x, w, xs, ws, lut, q, s).launch(
            grid=(rows // 16, N // 32), block=(64,), stream=stream
        )

    return launch
