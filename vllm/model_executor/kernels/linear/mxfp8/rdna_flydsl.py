# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlyDSL MXFP8 GEMV for gfx1151 with BF16 activations.

Each wave reads 16 E4M3 weights per lane, expands them to FP32 with their
E8M0 block scale and accumulates against BF16 activations in FP32.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import math as fmath

from vllm.platforms.rocm import on_gfx1201
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

_SIGN_BYTES = 0x80808080 - (1 << 32)
_HI16_MASK = 0xFFFF0000 - (1 << 32)
_NT_LOAD_AUX = 1 if on_gfx1201() else 6  # gfx12 TH_LOAD_NT, gfx11 slc | dlc


def _load_elem(ptr, off, dtype):
    view = fx.make_view(ptr + off, fx.make_layout(1, 1))
    frag = fx.make_rmem_tensor(1, dtype)
    fx.copy(fx.make_copy_atom(fx.rocdl.BufferCopy(dtype.width), dtype), view, frag)
    return frag.load()[0]


def _raw_load_v4i32(ptr, voff_bytes, imm_bytes=0, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i32 = ir.IntegerType.get_signless(32)
    vec = ir.VectorType.get([4], i32)
    vo = (fx.Int32(voff_bytes) + fx.Int32(imm_bytes)).ir_value()
    res = llvm.call_intrinsic(
        vec,
        "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
        [rsrc, vo, fx.Int32(0).ir_value(), fx.Int32(aux).ir_value()],
        [],
        [],
    )
    return fx.Vector(res, shape=4, dtype=fx.Int32)


def _store(ptr, off, val, dtype):
    view = fx.make_view(ptr + off, fx.make_layout(1, 1))
    frag = fx.make_rmem_tensor(1, dtype)
    frag.store(fx.Vector.from_elements([val], dtype))
    fx.copy(fx.make_copy_atom(fx.rocdl.BufferCopy(dtype.width), dtype), frag, view)


def _load_bias(bp, idx):
    return _load_elem(bp, idx, fx.BFloat16).to(fx.Float32)


def _decode_byte_slow(b, scale):
    """E4M3 byte times an E8M0 scale, rounded to BF16, for any scale or NaN."""
    bits = ((b & 127) << 7) | ((b & 128) << 8)
    f = bits.to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * 256.0
    val = ((b & 127) == 127).select(fx.Int32(0x7FC00000).bitcast(fx.Float32), f)
    return (val * scale).to(fx.BFloat16).to(fx.Float32)


def _decode_byte_fast(b, scale256):
    """E4M3 byte times an E8M0 scale when the product is a normal BF16."""
    bits = ((b & 127) << 7) | ((b & 128) << 8)
    return bits.to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * scale256


def _fma_x16(wv, xl, xh, acc):
    for j in range_constexpr(4):
        x0 = (xl[j] << 16).bitcast(fx.Float32)
        x1 = (xl[j] & _HI16_MASK).bitcast(fx.Float32)
        acc = fx.Float32(fmath.fma(wv[2 * j].ir_value(), x0.ir_value(), acc.ir_value()))
        acc = fx.Float32(
            fmath.fma(wv[2 * j + 1].ir_value(), x1.ir_value(), acc.ir_value())
        )
    for j in range_constexpr(4):
        x0 = (xh[j] << 16).bitcast(fx.Float32)
        x1 = (xh[j] & _HI16_MASK).bitcast(fx.Float32)
        acc = fx.Float32(
            fmath.fma(wv[8 + 2 * j].ir_value(), x0.ir_value(), acc.ir_value())
        )
        acc = fx.Float32(
            fmath.fma(wv[8 + 2 * j + 1].ir_value(), x1.ir_value(), acc.ir_value())
        )
    return acc


@functools.cache
def _build_mxfp8(M: int, N: int, K: int, HAS_BIAS: bool):
    # wk waves split K for one output row, wn waves cover adjacent rows.
    if N <= 512:
        wk, wn = (4 if K % 2048 == 0 else 2), 1
    elif K % 4096 == 0:
        wk, wn = 4, 1
    else:
        wk, wn = 2, (2 if N % 2 == 0 else 1)

    WAVES = wk * wn
    THREADS_K = 32 * wk
    STEP_K = THREADS_K * 16
    STEPS = K // STEP_K
    # Rows start at different K steps to spread loads over memory channels.
    SW = (K % 2048 == 0) and STEPS > 1
    POW2_STEPS = (STEPS & (STEPS - 1)) == 0
    PRELOAD_X = M <= 4

    @flyc.kernel
    def rdna_mxfp8_gemv(
        a_t: fx.Tensor,
        w_t: fx.Tensor,
        s_t: fx.Tensor,
        b_t: fx.Tensor,
        o_t: fx.Tensor,
    ):
        xp, qp, sp, bp, yp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (a_t, w_t, s_t, b_t, o_t)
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

        for st in range(STEPS):
            if const_expr(SW):
                si = (
                    ((st0 + st) & (STEPS - 1))
                    if POW2_STEPS
                    else (st0 + st >= STEPS).select(st0 + st - STEPS, st0 + st)
                )
            else:
                si = st
            off = si * STEP_K + tk * 16
            if const_expr(PRELOAD_X):
                xl_m = [
                    _raw_load_v4i32(xp, (m * K + off) * 2, 0, 0)
                    for m in range_constexpr(M)
                ]
                xh_m = [
                    _raw_load_v4i32(xp, (m * K + off) * 2, 16, 0)
                    for m in range_constexpr(M)
                ]
            w4 = _raw_load_v4i32(qp, rn * K + off, 0, _NT_LOAD_AUX)
            sb_u8 = _load_elem(sp, rn * (K // 32) + off // 32, fx.Uint8)
            fx.rocdl.sched_barrier(0)

            sb = sb_u8.to(fx.Int32) & 255
            m0 = (w4[0] & 0x7F7F7F7F) + 0x01010101
            m1 = (w4[1] & 0x7F7F7F7F) + 0x01010101
            m2 = (w4[2] & 0x7F7F7F7F) + 0x01010101
            m3 = (w4[3] & 0x7F7F7F7F) + 0x01010101
            has_nan = (((m0 | m1) | (m2 | m3)) & _SIGN_BYTES) != 0
            vals = fx.make_rmem_tensor(16, fx.Float32)
            # Scales near the ends of the E8M0 range or NaN bytes take the
            # exact path. Otherwise every product is a normal BF16 value.
            if (sb < 10) | (sb > 246) | has_nan:
                scale = (
                    (sb == 0).select(fx.Int32(0x400000), sb << 23).bitcast(fx.Float32)
                )
                for wi in range_constexpr(4):
                    wd = w4[wi]
                    for bi in range_constexpr(4):
                        vals[wi * 4 + bi] = _decode_byte_slow(
                            (wd >> (8 * bi)) & 255, scale
                        )
            else:
                scale256 = ((sb + 8) << 23).bitcast(fx.Float32)
                for wi in range_constexpr(4):
                    wd = w4[wi]
                    for bi in range_constexpr(4):
                        vals[wi * 4 + bi] = _decode_byte_fast(
                            (wd >> (8 * bi)) & 255, scale256
                        )
            wv = vals.load()
            for m in range_constexpr(M):
                if const_expr(PRELOAD_X):
                    xl, xh = xl_m[m], xh_m[m]
                else:
                    xl = _raw_load_v4i32(xp, (m * K + off) * 2, 0, 0)
                    xh = _raw_load_v4i32(xp, (m * K + off) * 2, 16, 0)
                accs[m] = _fma_x16(wv, xl, xh, accs[m])

        for m in range_constexpr(M):
            v = accs[m]
            for j in range_constexpr(5):
                v = v + v.shuffle_xor(1 << j, 32)
            if lane == 0:
                if const_expr(wk == 1):
                    if const_expr(HAS_BIAS):
                        v = v + _load_bias(bp, rn)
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
                if const_expr(HAS_BIAS):
                    tot = tot + _load_bias(bp, rn_out)
                _store(yp, m_i * N + rn_out, tot.to(fx.BFloat16), fx.BFloat16)

    @flyc.jit
    def run(
        a_t: fx.Tensor,
        w_t: fx.Tensor,
        s_t: fx.Tensor,
        b_t: fx.Tensor,
        o_t: fx.Tensor,
        stream: fx.Stream,
    ):
        rdna_mxfp8_gemv(a_t, w_t, s_t, b_t, o_t).launch(
            grid=(N // wn,), block=(32 * WAVES,), stream=stream
        )

    return functools.partial(_run_compiled, run)


def flydsl_mxfp8_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """BF16 `x` [..., K] times contiguous E4M3 `weight` [N, K] with E8M0
    `scales` [N, K / 32], plus an optional contiguous BF16 `bias` [N].

    K must be a multiple of 512 and both `x` and `weight` must stay below
    2 GiB.
    """
    n, k = weight.shape
    m = x.numel() // k
    x_c = x.contiguous()
    b_arg = (bias if bias is not None else x_c).view(-1)
    out = torch.empty((*x.shape[:-1], n), dtype=torch.bfloat16, device=x.device)
    _build_mxfp8(m, n, k, bias is not None)(
        x_c.view(-1).view(torch.int32),
        weight.view(torch.uint8).view(-1).view(torch.int32),
        scales.view(-1),
        b_arg,
        out.view(-1),
        torch.cuda.current_stream(),
    )
    return out
