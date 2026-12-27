# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused wide-residual write, read, RMSNorm and MXFP8 quantization for gfx950.

One workgroup per token row writes a sublayer update into the three residual
streams, mixes them with the reader's sigmoid gates, applies RMSNorm and, when
the consumer linear takes MXFP8 input, quantizes the result in the consumer's
row-major E8M0 layout.

Arithmetic differs from `WideResidualConnection.write` followed by
`WideResidualReadout.read_normed` in these places:
- Write and retention gates stay in FP32 instead of rounding to the stream
  dtype, and `streams * retention + update * write` is one FP32 FMA with a
  single rounding.
- A routed and a shared update are summed in FP32 before the write.
- The attention write keeps its streams in FP32 for the FFN read and the FFN
  write; only the streams passed between layers are rounded to BF16.
- The single-reader kernel mixes with FP32 read gates; the reader pair kernel
  rounds them to BF16. The mixed value is rounded to BF16 before RMSNorm in
  both, as in `read_normed`.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr
from flydsl.expr import rocdl as fx_rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

HIDDEN_SIZE = 3072
MXFP8_BLOCK = 32
_NEG_LOG2E = -1.4426950408889634
# The first 16 kernel-argument dwords arrive preloaded in SGPRs.
_HINTS = {
    "llvm_options": {
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 16,
    },
    "waves_per_eu": 1,
}


def _bits(x):
    return fx.Float32(x).bitcast(fx.Int32)


def _maxnum(a, b):
    return fx.Float32(
        _llvm.call_intrinsic(
            T.f32,
            "llvm.maxnum.f32",
            [fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b))],
            [],
            [],
        )
    )


def _pk_bf16(a, b):
    """Two FP32 values to one dword of two BF16 (RNE), `a` in the low half."""
    return fx.Int32(
        fx.rocdl.cvt_pk_bf16_f32(
            fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b))
        )
    )


def _f32_intr(name: str, x):
    return fx.Float32(
        _llvm.call_intrinsic(T.f32, name, [fx.as_ir_value(fx.Float32(x))], [], [])
    )


def _fabs_f32(x):
    return _f32_intr("llvm.fabs.f32", x)


def _rcp_f32(x):
    return _f32_intr("llvm.amdgcn.rcp.f32", x)


def _rsq_f32(x):
    return _f32_intr("llvm.amdgcn.rsq.f32", x)


def _exp2_mul(x, c: float):
    """exp2(x * c) with v_exp_f32, scaling arguments below -126 by 2**64."""
    cf = fx.Float32(c)
    need = (fx.Float32(x) * cf) < fx.Float32(-126.0)
    a = fmath.fma(fx.Float32(x), cf, need.select(fx.Float32(64.0), fx.Float32(0.0)))
    e = _f32_intr("llvm.amdgcn.exp2.f32", a)
    sh = need.select(fx.Int32(-64), fx.Int32(0))
    return fx.Float32(
        _llvm.call_intrinsic(
            T.f32, "llvm.ldexp.f32.i32", [fx.as_ir_value(e), fx.as_ir_value(sh)], [], []
        )
    )


def _sigmoid(x):
    """1 / (1 + exp(-x)) with an IEEE FP32 division."""
    return fx.Float32(1.0) / (fx.Float32(1.0) + _exp2_mul(x, _NEG_LOG2E))


def _round_bf16_scalar(x):
    """Round a single FP32 to BF16 (RNE) and unpack back to FP32."""
    pk = _pk_bf16(x, fx.Float32(0.0))
    return (pk << fx.Int32(16)).bitcast(fx.Float32)


def _unpack_bf16x8(v_i32x4):
    """Unpack 4 dwords (8 BF16) -> list of 8 fx.Float32."""
    out = []
    for i in range(4):
        w = fx.Int32(v_i32x4[i])
        out.append((w << fx.Int32(16)).bitcast(fx.Float32))
        out.append((w & fx.Int32(-65536)).bitcast(fx.Float32))
    return out


def _load_stream(rsrc, offset, fp32):
    if not fp32:
        return _unpack_bf16x8(
            buffer_ops.buffer_load(rsrc, offset, vec_width=4, dtype=fx.Int32)
        )
    base = offset * fx.Int32(2)
    lo = buffer_ops.buffer_load(rsrc, base, vec_width=4, dtype=fx.Int32)
    hi = buffer_ops.buffer_load(rsrc, base + fx.Int32(4), vec_width=4, dtype=fx.Int32)
    return [fx.Int32(v[i]).bitcast(fx.Float32) for v in (lo, hi) for i in range(4)]


def _store_stream(rsrc, offset, xs, fp32):
    if not fp32:
        packed, rounded = _round_bf16x8(xs)
        buffer_ops.buffer_store(packed, rsrc, offset)
        return rounded
    for j in (0, 4):
        v = Vec.from_elements([xs[j + i].bitcast(fx.Int32) for i in range(4)], fx.Int32)
        buffer_ops.buffer_store(v, rsrc, offset * fx.Int32(2) + fx.Int32(j))
    return xs


def _mix(vals, gates, parity):
    # With parity, even lanes accumulate streams 1 and 0 in the opposite order.
    m = []
    for i in range(8):
        a, b = (1, 0) if parity and i % 2 == 0 else (0, 1)
        t = fmath.fma(vals[a][i], gates[a], vals[b][i] * gates[b])
        m.append(fmath.fma(vals[2][i], gates[2], t))
    return m


def _pack_bf16x8(xs):
    """Pack 8 fx.Float32 -> Vec(4, i32) via v_cvt_pk_bf16_f32 (RNE)."""
    words = [_pk_bf16(xs[2 * i], xs[2 * i + 1]) for i in range(4)]
    return Vec.from_elements(words, fx.Int32)


def _round_bf16x8(xs):
    """Return both packed and unpacked BF16 values."""
    words = []
    out = []
    for i in range(4):
        pk = _pk_bf16(xs[2 * i], xs[2 * i + 1])
        words.append(pk)
        out.append((pk << fx.Int32(16)).bitcast(fx.Float32))
        out.append((pk & fx.Int32(-65536)).bitcast(fx.Float32))
    return Vec.from_elements(words, fx.Int32), out


def _e4m3_pair(a, b):
    """Pack two scaled FP32 values into E4M3FN in the low 16 bits (gfx950)."""
    pk = _rocdl_ops.cvt_scalef32_pk_fp8_f32(
        T.vec(2, T.i16),
        fx.as_ir_value(Vec.filled(2, 0, fx.Int16)),
        fx.as_ir_value(fx.Float32(a)),
        fx.as_ir_value(fx.Float32(b)),
        fx.as_ir_value(fx.Float32(1.0)),
        False,
    )
    return Vec(pk).bitcast(fx.Int32)[0] & fx.Int32(0xFFFF)


def _pack_fp8x8(xs, rescale):
    """Scale and pack eight FP8 values into two words."""
    p0 = _e4m3_pair(xs[0] * rescale, xs[1] * rescale)
    p1 = _e4m3_pair(xs[2] * rescale, xs[3] * rescale)
    p2 = _e4m3_pair(xs[4] * rescale, xs[5] * rescale)
    p3 = _e4m3_pair(xs[6] * rescale, xs[7] * rescale)
    w0 = p0 | (p1 << fx.Int32(16))
    w1 = p2 | (p3 << fx.Int32(16))
    return Vec.from_elements([w0, w1], fx.Int32)


def _dpp_i32(
    src,
    ctrl: int,
    row_mask: int = 0xF,
    bank_mask: int = 0xF,
    bound_ctrl: bool = False,
    old=None,
):
    o = _llvm.mlir_undef(T.i32) if old is None else fx.as_ir_value(old)
    return fx.Int32(
        _rocdl_ops.update_dpp(
            T.i32, o, fx.as_ir_value(src), ctrl, row_mask, bank_mask, bound_ctrl
        )
    )


def _dpp_f32(
    v,
    ctrl: int,
    row_mask: int = 0xF,
    bank_mask: int = 0xF,
    bound_ctrl: bool = False,
    old=None,
):
    o = None if old is None else _bits(old)
    return _dpp_i32(_bits(v), ctrl, row_mask, bank_mask, bound_ctrl, o).bitcast(
        fx.Float32
    )


def _readlane_f32(v, lane: int):
    r = _rocdl_ops.readlane(
        T.i32, fx.as_ir_value(_bits(v)), fx.as_ir_value(fx.Int32(lane))
    )
    return fx.Int32(r).bitcast(fx.Float32)


def _wave_reduce_sum_xor(v):
    """Wave64 sum by DPP quad permutes, row mirrors and row broadcasts."""
    for ctrl in (0xB1, 0x4E, 0x141, 0x140, 0x142, 0x143):
        peer = _dpp_f32(v, ctrl, row_mask=0xF, bank_mask=0xF, bound_ctrl=False)
        v = peer + v
    return v


def _wave_reduce_sum_shr(v):
    """Wave64 sum by DPP row shifts and row broadcasts, read from lane 63."""
    for ctrl in (0x118, 0x114, 0x112, 0x111):  # row_shr 8, 4, 2, 1
        peer = _dpp_f32(v, ctrl, row_mask=0xF, bank_mask=0xF, bound_ctrl=True)
        v = v + peer
    # Preserve the masked rows during the broadcast.
    b15 = _dpp_f32(v, 0x142, row_mask=0xA, bank_mask=0xF, bound_ctrl=True, old=v)
    v = b15 + v
    b31 = _dpp_f32(v, 0x143, row_mask=0xF, bank_mask=0xF, bound_ctrl=True)
    v = v + b31
    return _readlane_f32(v, 63)


def _sload_f32_3(p_i64):
    """Uniform SMEM load of 3 float32 logits (exact 12 bytes, no OOB)."""
    bty = fx.PointerType.get(T.i8, fx.AddressSpace.Global, 4)
    fty = fx.PointerType.get(T.f32, fx.AddressSpace.Global, 4)
    base = fx.inttoptr(bty, fx.Int64(p_i64))
    p0 = fx.recast_iter(fty, base)
    p1 = fx.recast_iter(fty, fx.add_offset(base, fx.Int32(4)))
    p2 = fx.recast_iter(fty, fx.add_offset(base, fx.Int32(8)))
    return (
        fx.Float32(fx.ptr_load(p0, result_type=T.f32)),
        fx.Float32(fx.ptr_load(p1, result_type=T.f32)),
        fx.Float32(fx.ptr_load(p2, result_type=T.f32)),
    )


def _batch_sigmoid(vals, lane):
    """Evaluate the gates in parallel and broadcast their values."""
    my_x = fx.Float32(0.0)
    for idx in range_constexpr(len(vals)):
        my_x = (lane == fx.Int32(idx)).select(vals[idx], my_x)
    my_sig = _sigmoid(my_x)
    return [_readlane_f32(my_sig, idx) for idx in range_constexpr(len(vals))]


def _quantize_chunk8_quad_mxfp8(ys8):
    """Quantize a block of 32 BF16 values shared by four adjacent lanes."""
    am = _maxnum(_fabs_f32(ys8[0]), _fabs_f32(ys8[1]))
    for i in range(2, 8):
        am = _maxnum(am, _fabs_f32(ys8[i]))
    # Quad reduce max across 4 consecutive lanes (0xb1, 0x4e)
    am = _maxnum(am, _dpp_f32(am, 0xB1))
    am = _maxnum(am, _dpp_f32(am, 0x4E))

    # Adding 0x1f0000 carries into the exponent above a mantissa of 1.75.
    b32 = _bits(am)
    sb = ((b32 + fx.Int32(0x001F0000)).shrui(fx.Int32(23))) - fx.Int32(8)
    sb = (sb < fx.Int32(0)).select(fx.Int32(0), sb)
    sb = (sb > fx.Int32(254)).select(fx.Int32(254), sb)
    sb = (b32 >= fx.Int32(0x7F800000)).select(fx.Int32(254), sb)
    rescale = ((fx.Int32(254) - sb) << fx.Int32(23)).bitcast(fx.Float32)
    q_vec2 = _pack_fp8x8(ys8, rescale)
    return q_vec2, sb


def _lds_load_f32(base_i32, byte_off: int):
    ptr = _lds_ptr(base_i32, T.f32, fx.Int32(byte_off), align=4)
    return fx.Float32(fx.ptr_load(ptr, result_type=T.f32))


def _lds_ptr(base_i32, elem_ty, byte_off=None, align=4):
    ptr_ty = fx.PointerType.get(elem_ty, fx.AddressSpace.Shared, align)
    if byte_off is not None:
        bty = fx.PointerType.get(T.i8, fx.AddressSpace.Shared, align)
        base = fx.inttoptr(bty, fx.Int32(base_i32))
        return fx.recast_iter(ptr_ty, fx.add_offset(base, fx.Int32(byte_off)))
    return fx.inttoptr(ptr_ty, fx.Int32(base_i32))


@functools.lru_cache(maxsize=64)
def _build_single_kernel(
    init: bool,
    extra_update: bool = False,
    quant: bool = False,
    ffn: bool = False,
    fp32_input: bool = False,
    final: bool = False,
):
    """Write (or, with `init`, replicate one row into the streams) and read once.

    `ffn` stores the written streams in FP32, `fp32_input` reads them, `final`
    skips the stream store. The normed row is stored unless `quant` is set.
    """
    BLOCK = 192  # 3 waves x 64 lanes x 16 elements = 3072

    @fx.struct
    class Smem:
        wsum: fx.Array[fx.Float32, 4, 16]

    kname = (
        f"mistral5_wide_init{int(init)}_ex{int(extra_update)}_q{int(quant)}"
        f"_p{int(ffn)}_in{int(fp32_input)}_end{int(final)}"
    )
    in_size = 4 if fp32_input else 2
    out_size = 4 if ffn else 2

    with CompilationContext.compile_hints(_HINTS):

        @flyc.kernel(name=kname, known_block_size=[BLOCK, 1, 1])
        def kernel(
            p_streams: fx.Int64,
            p_update: fx.Int64,  # [M, H] bf16
            p_extra: fx.Int64,
            p_wlogit: fx.Int64,  # [3] f32
            p_rlogit: fx.Int64,  # [3] f32
            p_rdlogit: fx.Int64,  # [3] f32
            p_weight: fx.Int64,  # [H] bf16
            p_new_streams: fx.Int64,
            p_out: fx.Int64,  # [M, H] bf16
            p_q: fx.Int64,  # [M, H] fp8
            p_scale: fx.Int64,  # [M, H//32] uint8
            max_forget: fx.Float32,
            eps: fx.Float64,
            m_tokens: fx.Int32,
        ):
            row = fx.block_idx.x
            tid = fx.thread_idx.x
            wave = tid // fx.Int32(64)
            lane = tid % fx.Int32(64)

            lds_ptr_base = fx.Int32(
                fx.ptrtoint(fx.SharedAllocator().allocate(Smem).peek().wsum.ptr)
            )

            # Each lane owns columns wave * 1024 + lane * 8 and 512 past them.
            col0 = wave * fx.Int32(1024) + lane * fx.Int32(8)
            col1 = col0 + fx.Int32(512)
            # In dwords (2 bf16 per dword):
            dw_h = fx.Int32(HIDDEN_SIZE // 2)  # 1536
            dw_3h = fx.Int32(3 * HIDDEN_SIZE // 2)  # 4608
            dw_col0 = col0 >> fx.Int32(1)
            dw_col1 = col1 >> fx.Int32(1)
            row_dw_h = row * dw_h
            row_dw_3h = row * dw_3h

            w_rsrc = buffer_ops.create_buffer_resource_from_addr(
                p_weight, num_records_bytes=HIDDEN_SIZE * 2
            )
            w_raw0 = buffer_ops.buffer_load(
                w_rsrc, dw_col0, vec_width=4, dtype=fx.Int32
            )
            w_raw1 = buffer_ops.buffer_load(
                w_rsrc, dw_col1, vec_width=4, dtype=fx.Int32
            )

            x_norm0 = [fx.Float32(0.0) for _ in range(8)]
            x_norm1 = [fx.Float32(0.0) for _ in range(8)]
            if fx.const_expr(not init):
                st_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    p_streams, num_records_bytes=m_tokens * (3 * HIDDEN_SIZE * in_size)
                )
                nst_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    p_new_streams,
                    num_records_bytes=m_tokens * (3 * HIDDEN_SIZE * out_size),
                )
                u_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    p_update, num_records_bytes=m_tokens * (HIDDEN_SIZE * 2)
                )

                wl0, wl1, wl2 = _sload_f32_3(p_wlogit)
                rl0, rl1, rl2 = _sload_f32_3(p_rlogit)
                rd0, rd1, rd2 = _sload_f32_3(p_rdlogit)

                u_raw0 = buffer_ops.buffer_load(
                    u_rsrc, row_dw_h + dw_col0, vec_width=4, dtype=fx.Int32
                )
                u_raw1 = buffer_ops.buffer_load(
                    u_rsrc, row_dw_h + dw_col1, vec_width=4, dtype=fx.Int32
                )
                e_raw0 = u_raw0
                e_raw1 = u_raw1
                if fx.const_expr(extra_update):
                    ex_rsrc = buffer_ops.create_buffer_resource_from_addr(
                        p_extra, num_records_bytes=m_tokens * (HIDDEN_SIZE * 2)
                    )
                    e_raw0 = buffer_ops.buffer_load(
                        ex_rsrc, row_dw_h + dw_col0, vec_width=4, dtype=fx.Int32
                    )
                    e_raw1 = buffer_ops.buffer_load(
                        ex_rsrc, row_dw_h + dw_col1, vec_width=4, dtype=fx.Int32
                    )

                s0_off = fx.Int32(0)
                s1_off = fx.Int32(HIDDEN_SIZE // 2)
                s2_off = fx.Int32(HIDDEN_SIZE)
                s_offs = [s0_off, s1_off, s2_off]
                x_raws0 = [
                    _load_stream(st_rsrc, row_dw_3h + off + dw_col0, fp32_input)
                    for off in s_offs
                ]
                x_raws1 = [
                    _load_stream(st_rsrc, row_dw_3h + off + dw_col1, fp32_input)
                    for off in s_offs
                ]
                fx_rocdl.sched_barrier(0)

                sigs = _batch_sigmoid(
                    [wl0, wl1, wl2, -rl0, -rl1, -rl2, rd0, rd1, rd2], lane
                )
                w_vals = [
                    sigs[0] * fx.Float32(2.0),
                    sigs[1] * fx.Float32(2.0),
                    sigs[2] * fx.Float32(2.0),
                ]
                ret_vals = [
                    fmath.fma(sigs[3], -max_forget, fx.Float32(1.0)),
                    fmath.fma(sigs[4], -max_forget, fx.Float32(1.0)),
                    fmath.fma(sigs[5], -max_forget, fx.Float32(1.0)),
                ]
                f_vals = [sigs[6], sigs[7], sigs[8]]

                u0 = _unpack_bf16x8(u_raw0)
                u1 = _unpack_bf16x8(u_raw1)
                if fx.const_expr(extra_update):
                    e0 = _unpack_bf16x8(e_raw0)
                    e1 = _unpack_bf16x8(e_raw1)
                    u0 = [u0[i] + e0[i] for i in range(8)]
                    u1 = [u1[i] + e1[i] for i in range(8)]

                vals0 = []
                vals1 = []
                for s in range_constexpr(3):
                    nx0 = [
                        fmath.fma(u0[i], w_vals[s], x_raws0[s][i] * ret_vals[s])
                        for i in range(8)
                    ]
                    nx1 = [
                        fmath.fma(u1[i], w_vals[s], x_raws1[s][i] * ret_vals[s])
                        for i in range(8)
                    ]
                    if fx.const_expr(not final):
                        nx0 = _store_stream(
                            nst_rsrc, row_dw_3h + s_offs[s] + dw_col0, nx0, ffn
                        )
                        nx1 = _store_stream(
                            nst_rsrc, row_dw_3h + s_offs[s] + dw_col1, nx1, ffn
                        )
                    vals0.append(nx0)
                    vals1.append(nx1)
                mix0 = _mix(vals0, f_vals, not final)
                mix1 = _mix(vals1, f_vals, not final)
                # Round the mixed read to BF16 before RMSNorm.
                _, x_norm0 = _round_bf16x8(mix0)
                _, x_norm1 = _round_bf16x8(mix1)

            else:
                x_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    p_streams, num_records_bytes=m_tokens * (HIDDEN_SIZE * 2)
                )
                nst_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    p_new_streams, num_records_bytes=m_tokens * (3 * HIDDEN_SIZE * 2)
                )

                rd0, rd1, rd2 = _sload_f32_3(p_rdlogit)
                raw0 = buffer_ops.buffer_load(
                    x_rsrc, row_dw_h + dw_col0, vec_width=4, dtype=fx.Int32
                )
                raw1 = buffer_ops.buffer_load(
                    x_rsrc, row_dw_h + dw_col1, vec_width=4, dtype=fx.Int32
                )
                f_vals = _batch_sigmoid([rd0, rd1, rd2], lane)

                for s in range_constexpr(3):
                    s_off = fx.Int32(s * (HIDDEN_SIZE // 2))
                    buffer_ops.buffer_store(raw0, nst_rsrc, row_dw_3h + s_off + dw_col0)
                    buffer_ops.buffer_store(raw1, nst_rsrc, row_dw_3h + s_off + dw_col1)

                x0 = _unpack_bf16x8(raw0)
                x1 = _unpack_bf16x8(raw1)
                mix0 = _mix([x0, x0, x0], f_vals, True)
                mix1 = _mix([x1, x1, x1], f_vals, True)
                _, x_norm0 = _round_bf16x8(mix0)
                _, x_norm1 = _round_bf16x8(mix1)

            # Unfused squares summed left to right, then across the wave and
            # the three waves.
            sq = [x_norm0[i] * x_norm0[i] for i in range(8)] + [
                x_norm1[i] * x_norm1[i] for i in range(8)
            ]
            s_acc = sq[0] + sq[1]
            for i in range_constexpr(2, 16):
                s_acc = s_acc + sq[i]

            w_sum = _wave_reduce_sum_xor(s_acc)
            if lane == fx.Int32(63):
                fx.ptr_store(
                    w_sum, _lds_ptr(lds_ptr_base, T.f32, wave * fx.Int32(4), align=4)
                )
            fx.gpu.barrier()

            ws0 = _lds_load_f32(lds_ptr_base, 0)
            ws1 = _lds_load_f32(lds_ptr_base, 4)
            ws2 = _lds_load_f32(lds_ptr_base, 8)
            total_sq = (ws0 + ws1) + ws2

            # Variance times rcp(3072), epsilon added in FP64, then v_rsq_f32.
            inv_n = _rcp_f32(fx.Float32(float(HIDDEN_SIZE)))
            var_f32 = total_sq * inv_n
            var_f64 = fx.Float64(var_f32) + eps
            rsq = _rsq_f32(fx.Float32(var_f64))

            w0 = _unpack_bf16x8(w_raw0)
            w1 = _unpack_bf16x8(w_raw1)
            y0 = [(x_norm0[i] * rsq) * w0[i] for i in range(8)]
            y1 = [(x_norm1[i] * rsq) * w1[i] for i in range(8)]

            y0_pk, y0_bf = _round_bf16x8(y0)
            y1_pk, y1_bf = _round_bf16x8(y1)

            if fx.const_expr(not quant):
                o_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    p_out, num_records_bytes=m_tokens * (HIDDEN_SIZE * 2)
                )
                buffer_ops.buffer_store(y0_pk, o_rsrc, row_dw_h + dw_col0)
                buffer_ops.buffer_store(y1_pk, o_rsrc, row_dw_h + dw_col1)

            if fx.const_expr(quant):
                q_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    p_q, num_records_bytes=m_tokens * HIDDEN_SIZE
                )
                sc_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    p_scale, num_records_bytes=m_tokens * (HIDDEN_SIZE // MXFP8_BLOCK)
                )
                q0_v2, sb0 = _quantize_chunk8_quad_mxfp8(y0_bf)
                q1_v2, sb1 = _quantize_chunk8_quad_mxfp8(y1_bf)
                # 8 FP8 bytes = 2 dwords; offset in dwords = (row * 3072 + col) // 4
                q_dw_h = fx.Int32(HIDDEN_SIZE // 4)  # 768
                q_row_dw = row * q_dw_h
                buffer_ops.buffer_store(q0_v2, q_rsrc, q_row_dw + (col0 >> fx.Int32(2)))
                buffer_ops.buffer_store(q1_v2, q_rsrc, q_row_dw + (col1 >> fx.Int32(2)))
                if (lane & fx.Int32(3)) == fx.Int32(0):
                    sc_base = (
                        row * fx.Int32(HIDDEN_SIZE // MXFP8_BLOCK)
                        + wave * fx.Int32(32)
                        + (lane >> fx.Int32(2))
                    )
                    buffer_ops.buffer_store(sb0.to(fx.Int8), sc_rsrc, sc_base)
                    buffer_ops.buffer_store(
                        sb1.to(fx.Int8), sc_rsrc, sc_base + fx.Int32(16)
                    )

        @flyc.jit
        def launch(
            p_streams: fx.Int64,
            p_update: fx.Int64,
            p_extra: fx.Int64,
            p_wlogit: fx.Int64,
            p_rlogit: fx.Int64,
            p_rdlogit: fx.Int64,
            p_weight: fx.Int64,
            p_new_streams: fx.Int64,
            p_out: fx.Int64,
            p_q: fx.Int64,
            p_scale: fx.Int64,
            max_forget: fx.Float32,
            eps: fx.Float64,
            m_tokens: fx.Int32,
            stream: fx.Stream,
        ):
            kernel(
                p_streams,
                p_update,
                p_extra,
                p_wlogit,
                p_rlogit,
                p_rdlogit,
                p_weight,
                p_new_streams,
                p_out,
                p_q,
                p_scale,
                max_forget,
                eps,
                m_tokens,
            ).launch(grid=(m_tokens, 1, 1), block=(BLOCK, 1, 1), stream=stream)

    return launch


def _pair_sq_sum(a8, b8):
    """Sum of squares of 16 values as packed FMAs over element pairs:
    v[i:i+1] = fma(x[i:i+1], x[i:i+1], x[i+2:i+3] ** 2) for i in 0, 4 of a and b,
    then ((v2 + v4) + (v6 + v8)) + ((v3 + v5) + (v7 + v9)).
    """
    p0 = fmath.fma(a8[0], a8[0], a8[2] * a8[2])
    p1 = fmath.fma(a8[1], a8[1], a8[3] * a8[3])
    p2 = fmath.fma(a8[4], a8[4], a8[6] * a8[6])
    p3 = fmath.fma(a8[5], a8[5], a8[7] * a8[7])
    p4 = fmath.fma(b8[0], b8[0], b8[2] * b8[2])
    p5 = fmath.fma(b8[1], b8[1], b8[3] * b8[3])
    p6 = fmath.fma(b8[4], b8[4], b8[6] * b8[6])
    p7 = fmath.fma(b8[5], b8[5], b8[7] * b8[7])
    s_lo = (p0 + p2) + (p4 + p6)
    s_hi = (p1 + p3) + (p5 + p7)
    return s_lo + s_hi


@functools.lru_cache(maxsize=32)
def _build_pair_kernel(extra_update: bool, quant0: bool, fp32_input: bool):
    """Write, then read with two readers (the mixer and the MoE shortcut).

    Streams are stored and read in BF16. Only the first reader is quantized.
    """
    in_size = 4 if fp32_input else 2
    BLOCK = 256  # 4 waves x 64 lanes

    @fx.struct
    class DualSmem:
        wsum: fx.Array[fx.Float32, 8, 16]  # [0..3] branch 0, [4..7] branch 1

    kname = f"mistral5_wide_pair_ex{int(extra_update)}_q0{int(quant0)}_in{in_size}"

    with CompilationContext.compile_hints(_HINTS):

        @flyc.kernel(name=kname, known_block_size=[BLOCK, 1, 1])
        def kernel(
            p_streams: fx.Int64,
            p_update: fx.Int64,  # [M, H] bf16
            p_extra: fx.Int64,  # [M, H] bf16
            p_wlogit: fx.Int64,  # [3] f32
            p_rlogit: fx.Int64,  # [3] f32
            p_g0: fx.Int64,  # [3] f32 (branch 0 read_logit)
            p_g1: fx.Int64,  # [3] f32 (branch 1 read_logit)
            p_w0: fx.Int64,  # [H] bf16 (branch 0 weight)
            p_w1: fx.Int64,  # [H] bf16 (branch 1 weight)
            p_new_streams: fx.Int64,
            p_out0: fx.Int64,  # [M, H] bf16
            p_out1: fx.Int64,  # [M, H] bf16
            p_q0: fx.Int64,  # [M, H] fp8
            p_s0: fx.Int64,  # [M, H//32] uint8
            max_forget: fx.Float32,
            eps: fx.Float32,
            m_tokens: fx.Int32,
        ):
            row = fx.block_idx.x
            tid = fx.thread_idx.x
            wave = tid // fx.Int32(64)
            lane = tid % fx.Int32(64)
            has_c1 = tid < fx.Int32(128)  # tid 0..127 -> col1 in [2048..3071]

            lds_ptr_base = fx.Int32(
                fx.ptrtoint(fx.SharedAllocator().allocate(DualSmem).peek().wsum.ptr)
            )

            # Chunk 0 covers columns 0..2047; chunk 1 covers 2048..3071 on
            # threads 0..127 and is out of bounds (reads zero) on the rest.
            col0 = tid * fx.Int32(8)
            col1 = col0 + fx.Int32(2048)
            dw_h = fx.Int32(HIDDEN_SIZE // 2)  # 1536
            dw_3h = fx.Int32(3 * HIDDEN_SIZE // 2)  # 4608
            dw_col0 = col0 >> fx.Int32(1)
            dw_col1 = col1 >> fx.Int32(1)
            row_dw_h = row * dw_h
            row_dw_3h = row * dw_3h

            st_rsrc = buffer_ops.create_buffer_resource_from_addr(
                p_streams, num_records_bytes=m_tokens * (3 * HIDDEN_SIZE * in_size)
            )
            nst_rsrc = buffer_ops.create_buffer_resource_from_addr(
                p_new_streams, num_records_bytes=m_tokens * (3 * HIDDEN_SIZE * 2)
            )
            u_rsrc = buffer_ops.create_buffer_resource_from_addr(
                p_update, num_records_bytes=m_tokens * (HIDDEN_SIZE * 2)
            )
            w0_rsrc = buffer_ops.create_buffer_resource_from_addr(
                p_w0, num_records_bytes=HIDDEN_SIZE * 2
            )
            w1_rsrc = buffer_ops.create_buffer_resource_from_addr(
                p_w1, num_records_bytes=HIDDEN_SIZE * 2
            )

            wl0, wl1, wl2 = _sload_f32_3(p_wlogit)
            rl0, rl1, rl2 = _sload_f32_3(p_rlogit)
            g0_0, g0_1, g0_2 = _sload_f32_3(p_g0)
            g1_0, g1_1, g1_2 = _sload_f32_3(p_g1)

            w0_raw0 = buffer_ops.buffer_load(
                w0_rsrc, dw_col0, vec_width=4, dtype=fx.Int32
            )
            w0_raw1 = buffer_ops.buffer_load(
                w0_rsrc, dw_col1, vec_width=4, dtype=fx.Int32
            )
            w1_raw0 = buffer_ops.buffer_load(
                w1_rsrc, dw_col0, vec_width=4, dtype=fx.Int32
            )
            w1_raw1 = buffer_ops.buffer_load(
                w1_rsrc, dw_col1, vec_width=4, dtype=fx.Int32
            )

            u1_off = has_c1.select(row_dw_h + dw_col1, fx.Int32(-1))
            u_raw0 = buffer_ops.buffer_load(
                u_rsrc, row_dw_h + dw_col0, vec_width=4, dtype=fx.Int32
            )
            u_raw1 = buffer_ops.buffer_load(u_rsrc, u1_off, vec_width=4, dtype=fx.Int32)
            e_raw0 = u_raw0
            e_raw1 = u_raw1
            if fx.const_expr(extra_update):
                ex_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    p_extra, num_records_bytes=m_tokens * (HIDDEN_SIZE * 2)
                )
                e_raw0 = buffer_ops.buffer_load(
                    ex_rsrc, row_dw_h + dw_col0, vec_width=4, dtype=fx.Int32
                )
                e_raw1 = buffer_ops.buffer_load(
                    ex_rsrc, u1_off, vec_width=4, dtype=fx.Int32
                )

            s0_off = fx.Int32(0)
            s1_off = fx.Int32(HIDDEN_SIZE // 2)
            s2_off = fx.Int32(HIDDEN_SIZE)
            st1_off0 = has_c1.select(row_dw_3h + s0_off + dw_col1, fx.Int32(-1))
            st1_off1 = has_c1.select(row_dw_3h + s1_off + dw_col1, fx.Int32(-1))
            st1_off2 = has_c1.select(row_dw_3h + s2_off + dw_col1, fx.Int32(-1))

            s_offs = [s0_off, s1_off, s2_off]
            st1_offs = [st1_off0, st1_off1, st1_off2]
            x_raws0 = [
                _load_stream(st_rsrc, row_dw_3h + off + dw_col0, fp32_input)
                for off in s_offs
            ]
            x_raws1 = [_load_stream(st_rsrc, off, fp32_input) for off in st1_offs]
            fx_rocdl.sched_barrier(0)

            sigs = _batch_sigmoid(
                [wl0, wl1, wl2, -rl0, -rl1, -rl2, g0_0, g0_1, g0_2, g1_0, g1_1, g1_2],
                lane,
            )
            w_vals = [
                sigs[0] * fx.Float32(2.0),
                sigs[1] * fx.Float32(2.0),
                sigs[2] * fx.Float32(2.0),
            ]
            ret_vals = [
                fmath.fma(sigs[3], -max_forget, fx.Float32(1.0)),
                fmath.fma(sigs[4], -max_forget, fx.Float32(1.0)),
                fmath.fma(sigs[5], -max_forget, fx.Float32(1.0)),
            ]
            # Read gates are rounded to BF16.
            g0_vals = [
                _round_bf16_scalar(sigs[6]),
                _round_bf16_scalar(sigs[7]),
                _round_bf16_scalar(sigs[8]),
            ]
            g1_vals = [
                _round_bf16_scalar(sigs[9]),
                _round_bf16_scalar(sigs[10]),
                _round_bf16_scalar(sigs[11]),
            ]

            u0 = _unpack_bf16x8(u_raw0)
            u1 = _unpack_bf16x8(u_raw1)
            if fx.const_expr(extra_update):
                e0 = _unpack_bf16x8(e_raw0)
                e1 = _unpack_bf16x8(e_raw1)
                u0 = [u0[i] + e0[i] for i in range(8)]
                u1 = [u1[i] + e1[i] for i in range(8)]

            mix0_c0 = [fx.Float32(0.0) for _ in range(8)]
            mix0_c1 = [fx.Float32(0.0) for _ in range(8)]
            mix1_c0 = [fx.Float32(0.0) for _ in range(8)]
            mix1_c1 = [fx.Float32(0.0) for _ in range(8)]

            z = fx.Float32(0.0)

            for s in range_constexpr(3):
                x0 = x_raws0[s]
                x1 = x_raws1[s]

                nx0 = [
                    fmath.fma(u0[i], w_vals[s], x0[i] * ret_vals[s]) for i in range(8)
                ]
                nx1 = [
                    fmath.fma(u1[i], w_vals[s], x1[i] * ret_vals[s]) for i in range(8)
                ]

                pk0, nx0_bf = _round_bf16x8(nx0)
                pk1, nx1_bf = _round_bf16x8(nx1)

                buffer_ops.buffer_store(pk0, nst_rsrc, row_dw_3h + s_offs[s] + dw_col0)
                buffer_ops.buffer_store(pk1, nst_rsrc, st1_offs[s])

                # Zero the out-of-bounds chunk 1 lanes before mixing.
                nx1_m = [has_c1.select(nx1_bf[i], z) for i in range(8)]

                if fx.const_expr(s == 0):
                    mix0_c0 = [nx0_bf[i] * g0_vals[s] for i in range(8)]
                    mix0_c1 = [nx1_m[i] * g0_vals[s] for i in range(8)]
                    mix1_c0 = [nx0_bf[i] * g1_vals[s] for i in range(8)]
                    mix1_c1 = [nx1_m[i] * g1_vals[s] for i in range(8)]
                else:
                    mix0_c0 = [
                        fmath.fma(nx0_bf[i], g0_vals[s], mix0_c0[i]) for i in range(8)
                    ]
                    mix0_c1 = [
                        fmath.fma(nx1_m[i], g0_vals[s], mix0_c1[i]) for i in range(8)
                    ]
                    mix1_c0 = [
                        fmath.fma(nx0_bf[i], g1_vals[s], mix1_c0[i]) for i in range(8)
                    ]
                    mix1_c1 = [
                        fmath.fma(nx1_m[i], g1_vals[s], mix1_c1[i]) for i in range(8)
                    ]

            # Round the mixed reads to BF16 before RMSNorm.
            _, x0_c0 = _round_bf16x8(mix0_c0)
            _, x0_c1 = _round_bf16x8(mix0_c1)
            _, x1_c0 = _round_bf16x8(mix1_c0)
            _, x1_c1 = _round_bf16x8(mix1_c1)

            # Both readers share one barrier.
            wsum0 = _wave_reduce_sum_shr(_pair_sq_sum(x0_c0, x0_c1))
            wsum1 = _wave_reduce_sum_shr(_pair_sq_sum(x1_c0, x1_c1))

            if lane == fx.Int32(0):
                fx.ptr_store(
                    wsum0, _lds_ptr(lds_ptr_base, T.f32, wave * fx.Int32(4), align=4)
                )
                fx.ptr_store(
                    wsum1,
                    _lds_ptr(
                        lds_ptr_base, T.f32, (wave + fx.Int32(4)) * fx.Int32(4), align=4
                    ),
                )
            fx.gpu.barrier()

            # Cross-wave order: (w0 + w2) + (w1 + w3).
            b0_w0 = _lds_load_f32(lds_ptr_base, 0)
            b0_w1 = _lds_load_f32(lds_ptr_base, 4)
            b0_w2 = _lds_load_f32(lds_ptr_base, 8)
            b0_w3 = _lds_load_f32(lds_ptr_base, 12)
            tot0 = (b0_w0 + b0_w2) + (b0_w1 + b0_w3)

            b1_w0 = _lds_load_f32(lds_ptr_base, 16)
            b1_w1 = _lds_load_f32(lds_ptr_base, 20)
            b1_w2 = _lds_load_f32(lds_ptr_base, 24)
            b1_w3 = _lds_load_f32(lds_ptr_base, 28)
            tot1 = (b1_w0 + b1_w2) + (b1_w1 + b1_w3)

            # Divide by 3072 and add epsilon in FP32.
            h_f32 = fx.Float32(float(HIDDEN_SIZE))
            my_tot = (lane == fx.Int32(0)).select(tot0, tot1)
            my_rsq = _rsq_f32((my_tot / h_f32) + eps)
            rsq0 = _readlane_f32(my_rsq, 0)
            rsq1 = _readlane_f32(my_rsq, 1)

            w0_c0 = _unpack_bf16x8(w0_raw0)
            w0_c1 = _unpack_bf16x8(w0_raw1)
            w1_c0 = _unpack_bf16x8(w1_raw0)
            w1_c1 = _unpack_bf16x8(w1_raw1)

            y0_c0 = [(x0_c0[i] * rsq0) * w0_c0[i] for i in range(8)]
            y0_c1 = [(x0_c1[i] * rsq0) * w0_c1[i] for i in range(8)]
            y1_c0 = [(x1_c0[i] * rsq1) * w1_c0[i] for i in range(8)]
            y1_c1 = [(x1_c1[i] * rsq1) * w1_c1[i] for i in range(8)]

            y0_pk0, y0_bf0 = _round_bf16x8(y0_c0)
            y0_pk1, y0_bf1 = _round_bf16x8(y0_c1)
            y1_pk0 = _pack_bf16x8(y1_c0)
            y1_pk1 = _pack_bf16x8(y1_c1)

            o0_rsrc = buffer_ops.create_buffer_resource_from_addr(
                p_out0, num_records_bytes=m_tokens * (HIDDEN_SIZE * 2)
            )
            o1_rsrc = buffer_ops.create_buffer_resource_from_addr(
                p_out1, num_records_bytes=m_tokens * (HIDDEN_SIZE * 2)
            )
            o1_off = has_c1.select(row_dw_h + dw_col1, fx.Int32(-1))

            buffer_ops.buffer_store(y0_pk0, o0_rsrc, row_dw_h + dw_col0)
            buffer_ops.buffer_store(y0_pk1, o0_rsrc, o1_off)
            buffer_ops.buffer_store(y1_pk0, o1_rsrc, row_dw_h + dw_col0)
            buffer_ops.buffer_store(y1_pk1, o1_rsrc, o1_off)

            if fx.const_expr(quant0):
                q_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    p_q0, num_records_bytes=m_tokens * HIDDEN_SIZE
                )
                sc_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    p_s0, num_records_bytes=m_tokens * (HIDDEN_SIZE // MXFP8_BLOCK)
                )
                q0_v2, sb0 = _quantize_chunk8_quad_mxfp8(y0_bf0)
                q1_v2, sb1 = _quantize_chunk8_quad_mxfp8(y0_bf1)

                q_row_dw = row * fx.Int32(HIDDEN_SIZE // 4)
                buffer_ops.buffer_store(q0_v2, q_rsrc, q_row_dw + (col0 >> fx.Int32(2)))
                q1_off = has_c1.select(q_row_dw + (col1 >> fx.Int32(2)), fx.Int32(-1))
                buffer_ops.buffer_store(q1_v2, q_rsrc, q1_off)
                if (lane & fx.Int32(3)) == fx.Int32(0):
                    sc_row = row * fx.Int32(HIDDEN_SIZE // MXFP8_BLOCK)
                    buffer_ops.buffer_store(
                        sb0.to(fx.Int8), sc_rsrc, sc_row + (tid >> fx.Int32(2))
                    )
                    if has_c1:
                        buffer_ops.buffer_store(
                            sb1.to(fx.Int8),
                            sc_rsrc,
                            sc_row + fx.Int32(64) + (tid >> fx.Int32(2)),
                        )

        @flyc.jit
        def launch(
            p_streams: fx.Int64,
            p_update: fx.Int64,
            p_extra: fx.Int64,
            p_wlogit: fx.Int64,
            p_rlogit: fx.Int64,
            p_g0: fx.Int64,
            p_g1: fx.Int64,
            p_w0: fx.Int64,
            p_w1: fx.Int64,
            p_new_streams: fx.Int64,
            p_out0: fx.Int64,
            p_out1: fx.Int64,
            p_q0: fx.Int64,
            p_s0: fx.Int64,
            max_forget: fx.Float32,
            eps: fx.Float32,
            m_tokens: fx.Int32,
            stream: fx.Stream,
        ):
            kernel(
                p_streams,
                p_update,
                p_extra,
                p_wlogit,
                p_rlogit,
                p_g0,
                p_g1,
                p_w0,
                p_w1,
                p_new_streams,
                p_out0,
                p_out1,
                p_q0,
                p_s0,
                max_forget,
                eps,
                m_tokens,
            ).launch(grid=(m_tokens, 1, 1), block=(BLOCK, 1, 1), stream=stream)

    return launch


def _ptr(x: torch.Tensor | None):
    return fx.Int64(0 if x is None else x.data_ptr())


def _launch(fn, x, operands, max_forget, eps):
    if x.shape[0]:
        assert x.is_contiguous()
        assert all(t is None or t.is_contiguous() for t in operands)
        _run_compiled(
            fn,
            _ptr(x),
            *map(_ptr, operands),
            fx.Float32(max_forget),
            eps,
            fx.Int32(x.shape[0]),
            fx.Stream(torch.cuda.current_stream(x.device)),
        )


def _init_fake(x, read, weight, eps):
    return x.new_empty((x.shape[0], 3 * HIDDEN_SIZE)), torch.empty_like(x)


def _init(
    x: torch.Tensor, read: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    streams, out = _init_fake(x, read, weight, eps)
    fn = _build_single_kernel(init=True)
    _launch(
        fn,
        x,
        (None, None, None, None, read, weight, streams, out, None, None),
        0.0,
        fx.Float64(eps),
    )
    return streams, out


def _quant_buffers(x):
    return (
        x.new_empty((x.shape[0], HIDDEN_SIZE), dtype=torch.float8_e4m3fn),
        x.new_empty((x.shape[0], HIDDEN_SIZE // MXFP8_BLOCK), dtype=torch.uint8),
    )


def _write_fake(
    x,
    update,
    extra,
    write,
    retention,
    read,
    weight,
    max_forget,
    eps,
    shortcut,
    shortcut_weight,
    quant,
    ffn,
    final,
):
    outputs = [
        x.new_empty(
            (0,) if final else x.shape, dtype=torch.float32 if ffn else torch.bfloat16
        )
    ]
    if not quant or shortcut is not None:
        outputs.append(torch.empty_like(update))
    if shortcut is not None:
        outputs.append(torch.empty_like(update))
    if quant:
        outputs.extend(_quant_buffers(x))
    return outputs


def _write(
    x: torch.Tensor,
    update: torch.Tensor,
    extra: torch.Tensor | None,
    write: torch.Tensor,
    retention: torch.Tensor,
    read: torch.Tensor,
    weight: torch.Tensor,
    max_forget: float,
    eps: float,
    shortcut: torch.Tensor | None,
    shortcut_weight: torch.Tensor | None,
    quant: bool,
    ffn: bool,
    final: bool,
) -> list[torch.Tensor]:
    assert x.shape == (update.shape[0], 3 * HIDDEN_SIZE)
    assert update.shape[1] == HIDDEN_SIZE and update.dtype == torch.bfloat16
    assert extra is None or (
        extra.shape == update.shape and extra.dtype == update.dtype
    )
    assert weight.dtype == torch.bfloat16
    assert shortcut is None or not (ffn or final)
    outputs = _write_fake(
        x,
        update,
        extra,
        write,
        retention,
        read,
        weight,
        max_forget,
        eps,
        shortcut,
        shortcut_weight,
        quant,
        ffn,
        final,
    )
    q, scale = outputs[-2:] if quant else (None, None)
    operands = (update, extra, write, retention, read)
    if shortcut is None:
        fn = _build_single_kernel(
            False, extra is not None, quant, ffn, x.dtype == torch.float32, final
        )
        out = None if quant else outputs[1]
        _launch(
            fn,
            x,
            (*operands, weight, outputs[0], out, q, scale),
            max_forget,
            fx.Float64(eps),
        )
    else:
        fn = _build_pair_kernel(extra is not None, quant, x.dtype == torch.float32)
        _launch(
            fn,
            x,
            (*operands, shortcut, weight, shortcut_weight, *outputs[:3], q, scale),
            max_forget,
            fx.Float32(eps),
        )
    return outputs


direct_register_custom_op("mistral5_wide_init_read_norm", _init, fake_impl=_init_fake)
direct_register_custom_op(
    "mistral5_wide_write_read_norm", _write, fake_impl=_write_fake
)
