# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Wide residual reads for gfx950 without the FP32 streams between two writes.

`mistral5_wide_write_read_norm` can store the FP32 streams of the attention
write for the next read. Here the FFN read stores no streams, and the next read
repeats that write from the BF16 streams and the attention update. Every
operation, its order and its rounding match `wide_residual_flydsl_gfx950`.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.qkv_front_common import (
    PRELOAD_HINTS,
    _bits,
    _maxnum,
    _pk_bf16,
)
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr
from flydsl.expr import rocdl as fx_rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from vllm.models.mistral.mistral5.amd.wide_residual_flydsl_gfx950 import (
    HIDDEN_SIZE,
    MXFP8_BLOCK,
    _dpp_f32,
    _e4m3_pair,
    _fabs_f32,
    _lds_ptr,
    _quant_buffers,
    _rcp_f32,
    _readlane_f32,
    _round_bf16_scalar,
    _rsq_f32,
    _sigmoid,
    _sload_f32_3,
    _wave_reduce_sum_shr,
    _wave_reduce_sum_xor,
)
from vllm.utils.torch_utils import direct_register_custom_op

ROW = HIDDEN_SIZE * 2  # Bytes of one BF16 row.
_RECORDS = 1 << 30  # Bounds check for the unused half of waves 2 and 3 only.


# The first 14 argument dwords are preloaded into SGPRs, so these pointers are packed
# as offsets from the streams and from the first logits, in allocator units.
_ALIGN = 512
_NEAR = ("u0", "u1", "extra", "r0", "w1", "r1", "g0", "g1")
_PACKED = (*_NEAR, "x", "w0")
_FAR = ("n0", "n1", "streams", "out0", "out1", "q", "scale")


def _writelane(value, lane: int, old):
    args = [value, fx.Int32(lane), old]
    return fx.Int32(
        _llvm.call_intrinsic(
            T.i32,
            "llvm.amdgcn.writelane.i32",
            [fx.as_ir_value(a) for a in args],
            [],
            [],
        )
    )


def _pair(low, high):
    """Two BF16 values as packed FP32, from the low half of one word and the high half
    of another."""
    lo = (fx.Int32(low) << fx.Int32(16)).bitcast(fx.Float32)
    hi = (fx.Int32(high) & fx.Int32(-65536)).bitcast(fx.Float32)
    return Vec.from_elements([lo, hi], fx.Float32)


def _two(a, b=None):
    return Vec.from_elements([a, a if b is None else b], fx.Float32)


def _round(pairs):
    """BF16 words of FP32 pairs (RNE)."""
    return [_pk_bf16(v[0], v[1]) for v in pairs]


def _unpack(words):
    return [_pair(w, w) for w in words]


def _quantize(pairs):
    """`_quantize_chunk8_quad_mxfp8` on FP32 pairs."""
    values = [_fabs_f32(v[i]) for v in pairs for i in range(2)]
    top = functools.reduce(_maxnum, values)
    for ctrl in (0xB1, 0x4E):  # The maximum of four adjacent lanes.
        top = _maxnum(top, _dpp_f32(top, ctrl))
    b32 = _bits(top)
    e = (b32 + fx.Int32(0x001F0000)).shrui(fx.Int32(23)) - fx.Int32(8)
    e = (e < fx.Int32(0)).select(fx.Int32(0), e)
    e = (e > fx.Int32(254)).select(fx.Int32(254), e)
    e = (b32 >= fx.Int32(0x7F800000)).select(fx.Int32(254), e)
    rescale = _two(((fx.Int32(254) - e) << fx.Int32(23)).bitcast(fx.Float32))
    q = [_e4m3_pair(v[0], v[1]) for v in (p * rescale for p in pairs)]
    words = [q[i] | (q[i + 1] << fx.Int32(16)) for i in (0, 2)]
    return Vec.from_elements(words, fx.Int32), e


def _gates(writes, reads, max_forget, lane, bf16_reads):
    """Scalar [write, retention] per write and the read gates, one logit per lane."""
    logits = [x for w, r in writes for x in (*w, *r)]
    first_read = len(logits)
    logits += [x for g in reads for x in g]
    packed = fx.Int32(0)
    for i, x in enumerate(logits):
        retention = i < first_read and i % 6 >= 3
        bits = _bits(x) ^ fx.Int32(-(1 << 31)) if retention else _bits(x)
        packed = _writelane(bits, i, packed)
    sig = _sigmoid(packed.bitcast(fx.Float32))
    write = (lane % fx.Int32(6)) < fx.Int32(3)
    gate = write.select(
        sig * fx.Float32(2.0), fmath.fma(sig, -max_forget, fx.Float32(1.0))
    )
    read = _round_bf16_scalar(sig) if bf16_reads else sig
    gate = (lane < fx.Int32(first_read)).select(gate, read)
    out = [_readlane_f32(gate, i) for i in range(len(logits))]
    triples = [out[i : i + 3] for i in range(0, len(out), 3)]
    n = len(writes)
    return [(triples[2 * i], triples[2 * i + 1]) for i in range(n)], triples[2 * n :]


@functools.lru_cache(maxsize=32)
def _build(dual: bool, prior: bool, extra: bool, quant: bool, peek: bool, final: bool):
    """`prior` repeats the deferred write, `peek` and `final` store no streams."""
    block = 256 if dual else 192
    name = "mistral5_wide_defer_" + "".join(
        f"{k}{int(v)}"
        for k, v in zip("dpxqkf", (dual, prior, extra, quant, peek, final))
    )

    @fx.struct
    class Smem:
        wsum: fx.Array[fx.Float32, 8, 16]

    @flyc.kernel(name=name, known_block_size=[block, 1, 1])
    def kernel(
        p_x: fx.Int64,
        d_u0: fx.Int32,
        d_u1: fx.Int32,
        d_extra: fx.Int32,
        eps: fx.Float32,
        p_w0: fx.Int64,
        d_r0: fx.Int32,
        d_w1: fx.Int32,
        d_r1: fx.Int32,
        d_g0: fx.Int32,
        d_g1: fx.Int32,
        max_forget: fx.Float32,
        p_n0: fx.Int64,
        p_n1: fx.Int64,
        p_streams: fx.Int64,
        p_out0: fx.Int64,
        p_out1: fx.Int64,
        p_q: fx.Int64,
        p_scale: fx.Int64,
        eps64: fx.Float64,
    ):
        def near(base, offset):
            return base + fx.Int64(offset) * fx.Int64(_ALIGN)

        p_u0, p_u1, p_extra = [near(p_x, d) for d in (d_u0, d_u1, d_extra)]
        p_r0, p_w1, p_r1, p_g0, p_g1 = [
            near(p_w0, d) for d in (d_r0, d_w1, d_r1, d_g0, d_g1)
        ]
        row = fx.block_idx.x
        tid = fx.thread_idx.x
        wave = tid // fx.Int32(64)
        lane = tid % fx.Int32(64)
        lds = fx.Int32(fx.ptrtoint(fx.SharedAllocator().allocate(Smem).peek().wsum.ptr))

        def rows(p, row_bytes):
            base = p + fx.Int64(row) * fx.Int64(row_bytes)
            return buffer_ops.create_buffer_resource_from_addr(
                base, num_records_bytes=_RECORDS
            )

        # Two chunks of eight columns per lane, as byte offsets / 16.
        if fx.const_expr(dual):
            has_c1 = tid < fx.Int32(128)
            unit0, unit1 = tid, has_c1.select(tid + fx.Int32(256), fx.Int32(1 << 27))
            block1 = has_c1.select(unit1.shrui(fx.Int32(2)), fx.Int32(_RECORDS))
        else:
            unit0 = wave * fx.Int32(128) + lane
            unit1 = unit0 + fx.Int32(64)
            block1 = unit1.shrui(fx.Int32(2))
        units = (unit0, unit1)
        blocks = (unit0.shrui(fx.Int32(2)), block1)
        dwords = [u * fx.Int32(4) for u in units]

        def load(rsrc, offset=0):
            return [
                buffer_ops.buffer_load(
                    rsrc, d, vec_width=4, dtype=fx.Int32, soffset_bytes=offset
                )
                for d in dwords
            ]

        def store(rsrc, chunks, offset=0):
            for d, words in zip(dwords, chunks):
                value = Vec.from_elements(words, fx.Int32)
                buffer_ops.buffer_store(value, rsrc, d, soffset_bytes=offset)

        rx = rows(p_x, 3 * ROW)
        raw_x = [load(rx, s * ROW) for s in range(3)]
        raw_u = [load(rows(p_u0, ROW))]
        if fx.const_expr(prior):
            raw_u.append(load(rows(p_u1, ROW)))
        if fx.const_expr(extra):
            raw_e = load(rows(p_extra, ROW))
        logits = [(_sload_f32_3(p_w0), _sload_f32_3(p_r0))]
        if fx.const_expr(prior):
            logits.append((_sload_f32_3(p_w1), _sload_f32_3(p_r1)))
        reads = [_sload_f32_3(p_g0)]
        raw_n = [load(rows(p_n0, 0))]
        if fx.const_expr(dual):
            reads.append(_sload_f32_3(p_g1))
            raw_n.append(load(rows(p_n1, 0)))
        fx_rocdl.sched_barrier(0)

        writes, reads = _gates(logits, reads, max_forget, lane, dual)
        updates = [[_unpack(c) for c in r] for r in raw_u]
        if fx.const_expr(extra):
            updates[-1] = [
                [a + b for a, b in zip(u, _unpack(e))]
                for u, e in zip(updates[-1], raw_e)
            ]

        def written(chunk, low, high):
            """Pairs of streams `low` and `high` after the writes."""
            y = [_pair(a, b) for a, b in zip(raw_x[low][chunk], raw_x[high][chunk])]
            for (w, r), u in zip(writes, updates):
                w, r = _two(w[low], w[high]), _two(r[low], r[high])
                y = [fmath.fma(a, w, b * r) for a, b in zip(u[chunk], y)]
            return y

        chunks = range(2)
        if fx.const_expr(not peek and not final):
            words = []
            for s in range_constexpr(3):
                words.append([_round(written(c, s, s)) for c in chunks])
                store(rows(p_streams, 3 * ROW), words[s], s * ROW)

            def written(chunk, low, high):
                pairs = zip(words[low][chunk], words[high][chunk])
                return [_pair(a, b) for a, b in pairs]

        def reduce(sums, order):
            """Sum each wave's total in `order` after one barrier."""
            if lane == fx.Int32(0 if dual else 63):
                for b, x in enumerate(sums):
                    slot = (wave + fx.Int32(4 * b)) * fx.Int32(4)
                    fx.ptr_store(x, _lds_ptr(lds, T.f32, slot))
            fx.gpu.barrier()
            totals = []
            for b in range_constexpr(len(sums)):
                v = [
                    fx.Float32(
                        fx.ptr_load(
                            _lds_ptr(lds, T.f32, fx.Int32(4 * (4 * b + i))),
                            result_type=T.f32,
                        )
                    )
                    for i in range(block // 64)
                ]
                totals.append(order(v))
            return totals

        if fx.const_expr(dual):
            streams = [[written(c, s, s) for s in range(3)] for c in chunks]
            normed, sums = [], []
            for g in reads:
                g = [_two(v) for v in g]
                x = [
                    _unpack(
                        _round(
                            fmath.fma(y2, g[2], fmath.fma(y1, g[1], y0 * g[0]))
                            for y0, y1, y2 in zip(*streams[c])
                        )
                    )
                    for c in chunks
                ]
                # Triton's order: pairs within a chunk, then chunks, then halves.
                a, b = [
                    fmath.fma(v[0], v[0], v[1] * v[1])
                    + fmath.fma(v[2], v[2], v[3] * v[3])
                    for v in x
                ]
                normed.append(x)
                sums.append(_wave_reduce_sum_shr((a + b)[0] + (a + b)[1]))
            totals = reduce(sums, lambda v: (v[0] + v[2]) + (v[1] + v[3]))
            total = (lane == fx.Int32(0)).select(*totals)
            rsq = _rsq_f32(total / fx.Float32(float(HIDDEN_SIZE)) + eps)
            scales = [_readlane_f32(rsq, i) for i in range(2)]
        else:
            # Inductor swaps the first two gates in even columns, except in the last
            # read.
            first, second = ((0, 0), (1, 1)) if final else ((1, 0), (0, 1))
            g = reads[0]
            ga, gb = [_two(g[low], g[high]) for low, high in (first, second)]
            x = [
                _unpack(
                    _round(
                        fmath.fma(y2, _two(g[2]), fmath.fma(ya, ga, yb * gb))
                        for ya, yb, y2 in zip(
                            written(c, *first), written(c, *second), written(c, 2, 2)
                        )
                    )
                )
                for c in chunks
            ]
            normed = [x]
            squares = [v * v for c in x for v in c]
            acc = functools.reduce(
                lambda a, b: a + b, [v[i] for v in squares for i in range(2)]
            )
            (total,) = reduce(
                [_wave_reduce_sum_xor(acc)], lambda v: (v[0] + v[1]) + v[2]
            )
            var = total * _rcp_f32(fx.Float32(float(HIDDEN_SIZE)))
            scales = [_rsq_f32(fx.Float32(fx.Float64(var) + eps64))]

        outputs = (p_out0, p_out1)
        for b, (x, scale, p_out) in enumerate(zip(normed, scales, outputs)):
            words = [
                _round((v * _two(scale)) * w for v, w in zip(xc, _unpack(wc)))
                for xc, wc in zip(x, raw_n[b])
            ]
            if fx.const_expr(dual or not quant):
                store(rows(p_out, ROW), words)
            if fx.const_expr(quant and b == 0):
                rq = rows(p_q, HIDDEN_SIZE)
                rs = rows(p_scale, HIDDEN_SIZE // MXFP8_BLOCK)
                quantized = [_quantize(_unpack(c)) for c in words]
                for (q, _), u in zip(quantized, units):
                    buffer_ops.buffer_store(q, rq, u * fx.Int32(2))
                if (lane & fx.Int32(3)) == fx.Int32(0):
                    for (_, e), b32 in zip(quantized, blocks):
                        buffer_ops.buffer_store(e.to(fx.Int8), rs, b32)

    @flyc.jit
    def launch(
        p_x: fx.Int64,
        d_u0: fx.Int32,
        d_u1: fx.Int32,
        d_extra: fx.Int32,
        eps: fx.Float32,
        p_w0: fx.Int64,
        d_r0: fx.Int32,
        d_w1: fx.Int32,
        d_r1: fx.Int32,
        d_g0: fx.Int32,
        d_g1: fx.Int32,
        max_forget: fx.Float32,
        p_n0: fx.Int64,
        p_n1: fx.Int64,
        p_streams: fx.Int64,
        p_out0: fx.Int64,
        p_out1: fx.Int64,
        p_q: fx.Int64,
        p_scale: fx.Int64,
        eps64: fx.Float64,
        tokens: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_x,
            d_u0,
            d_u1,
            d_extra,
            eps,
            p_w0,
            d_r0,
            d_w1,
            d_r1,
            d_g0,
            d_g1,
            max_forget,
            p_n0,
            p_n1,
            p_streams,
            p_out0,
            p_out1,
            p_q,
            p_scale,
            eps64,
        ).launch(grid=(tokens, 1, 1), block=(block, 1, 1), stream=stream)

    # The hints apply when the launcher compiles, not when the kernel is declared.
    launch.compile_hints = {**PRELOAD_HINTS, "waves_per_eu": 1}
    return launch


def _launch(key, x, tensors, max_forget, eps):
    if not x.shape[0]:
        return
    assert x.is_contiguous() and x.dtype == torch.bfloat16
    assert all(t is None or t.is_contiguous() for t in tensors.values())
    # Unaligned tensors go through an aligned copy, which a graph replays too.
    tensors = {
        k: t.clone() if k in _PACKED and t.data_ptr() % _ALIGN else t
        for k, t in (tensors | {"x": x}).items()
        if t is not None
    }
    address = {k: t.data_ptr() for k, t in tensors.items()}
    near = []
    for name in _NEAR:
        base = address["x" if name in ("u0", "u1", "extra") else "w0"]
        offset = (address.get(name, base) - base) // _ALIGN
        assert -(1 << 31) <= offset < 1 << 31, "Allocations over 1 TiB apart"
        near.append(fx.Int32(offset))
    _run_compiled(
        _build(*key),
        fx.Int64(address["x"]),
        *near[:3],
        fx.Float32(eps),
        fx.Int64(address["w0"]),
        *near[3:],
        fx.Float32(max_forget),
        *(fx.Int64(address.get(name, 0)) for name in _FAR),
        fx.Float64(eps),
        fx.Int32(x.shape[0]),
        fx.Stream(torch.cuda.current_stream(x.device)),
    )


def _peek_fake(x, update, write, retention, read, weight, max_forget, eps, quant):
    return list(_quant_buffers(x)) if quant else [torch.empty_like(update)]


def _peek(
    x: torch.Tensor,
    update: torch.Tensor,
    write: torch.Tensor,
    retention: torch.Tensor,
    read: torch.Tensor,
    weight: torch.Tensor,
    max_forget: float,
    eps: float,
    quant: bool,
) -> list[torch.Tensor]:
    """Read and normalize the streams after `update` without storing them."""
    out = _peek_fake(x, update, write, retention, read, weight, max_forget, eps, quant)
    tensors = dict(u0=update, w0=write, r0=retention, g0=read, n0=weight)
    tensors |= dict(zip(("q", "scale") if quant else ("out0",), out))
    _launch((False, False, False, quant, True, False), x, tensors, max_forget, eps)
    return out


def _read_fake(
    x,
    prior,
    prior_write,
    prior_retention,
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
    final,
):
    dual = shortcut is not None
    out = [x.new_empty((0,) if final else x.shape)]
    out += [torch.empty_like(update) for _ in range(dual + (dual or not quant))]
    return out + (list(_quant_buffers(x)) if quant else [])


def _read(
    x: torch.Tensor,
    prior: torch.Tensor | None,
    prior_write: torch.Tensor | None,
    prior_retention: torch.Tensor | None,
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
    final: bool,
) -> list[torch.Tensor]:
    """`mistral5_wide_write_read_norm` after the write the peek deferred."""
    dual = shortcut is not None
    out = _read_fake(
        x,
        prior,
        prior_write,
        prior_retention,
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
        final,
    )
    tensors = dict(extra=extra, g0=read, n0=weight, g1=shortcut, n1=shortcut_weight)
    if prior is None:
        tensors |= dict(u0=update, w0=write, r0=retention)
    else:
        tensors |= dict(u0=prior, w0=prior_write, r0=prior_retention)
        tensors |= dict(u1=update, w1=write, r1=retention)
    tensors["streams"] = out[0]
    if quant:
        tensors |= dict(q=out[-2], scale=out[-1])
    if dual or not quant:
        tensors |= dict(zip(("out0", "out1"), out[1 : 2 + dual]))
    key = (dual, prior is not None, extra is not None, quant, False, final)
    _launch(key, x, tensors, max_forget, eps)
    return out


direct_register_custom_op("mistral5_wide_peek_norm", _peek, fake_impl=_peek_fake)
direct_register_custom_op(
    "mistral5_wide_prior_write_read_norm", _read, fake_impl=_read_fake
)
