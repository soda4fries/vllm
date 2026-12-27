# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx950 ML5 MXFP4 prefill experts that share activations through LDS.

Same result, bit for bit, as gfx950_experts_fragment and the release path: the
32x32x64 MFMA, its K order, the scales, the FP8 codes and the top-10 sum are the
same. What changes is how operands reach the MFMAs and how ReLU^2 is computed.

GEMM1. A workgroup copies the activations of its 64-row block from the token rows
into LDS once, so there is no gather pass. It then runs several column tiles. The
weights go straight to registers and their queue runs on across tiles, so the
loads of the next tile are in flight during the epilogue of this one.

GEMM2. The waves of a workgroup share the block's activations through a ring of K
steps in LDS. Each activation byte is loaded once per workgroup, not once per wave.

A block of at most 32 rows runs half-height tiles in both GEMMs.

Activation. An MFMA and VALU instructions do not overlap on a SIMD, not even from
different waves, so every epilogue instruction adds to the time. Only the FP8 codes
and block scales of ``bf16(c * c)``, ``c = bf16(16 * tanh(g / 16))``, are stored. Up
to g = 1.453125, which covers more than 99% of real values, they are those of
``g * g``. A lane with a larger value evaluates a polynomial with the same codes.

The LDS ring with one barrier per stage follows Inferact/amd-kernels (Apache-2.0),
moe/mxfp4_relu2_norm_h8192_i4096_e32_top8.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, rocdl, scf
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .gfx950_experts_fragment import (
    ONE_SCALE,
    _block,
    _load,
    _rsrc,
    _scalar,
)
from .mxfp4_prefill_flydsl_gfx950 import (
    _ds_bpermute_i32,
    _lds_ptr,
    _mfma32_fp4_fp8,
    _v_perm_b32,
    compile_prefill_quant_hist,
    compile_prefill_sum_top10,
)

E = 512
H = 768
BM = 64
NUM_PARTS = 64
OUT_OF_RANGE = 0x40000000
SC1 = 16  # cache policy: agent scope
WAVES = 4  # per workgroup of both GEMMs. They split the columns.


# 16 * tanh(4 * y) / 16 = y * P(y) for y = x / 64 in [0, 1], lowest power first. Fitted
# so that bf16(16 * y * P(y)) squared gives the reference FP8 code for every BF16 x.
RELU2_POLY = (
    4.000946044921875,
    -0.06274762004613876,
    -19.690202713012695,
    -22.374765396118164,
    314.7196960449219,
    -824.3003540039062,
    1043.781005859375,
    -667.7176513671875,
    172.66763305664062,
)


# Bits of g^2 / 4 at g = 1.453125 and g = 2^-54. In between, g * g has the right codes.
IDENTITY_MAX = 0x3F072400
IDENTITY_MIN = (127 - 110) << 23


def _raw(x):
    return fx.as_ir_value(x)


def _uniform(x):
    return fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(fx.Int32(x))))


def _pair(v, i):
    return Vec.from_elements([fx.Float32(v[i]), fx.Float32(v[i + 1])], fx.Float32)


def _splat(x):
    return Vec.filled(2, x, fx.Float32)


def _fma(a, b, c):
    return Vec(fmath.fma(_raw(a), _raw(b), _raw(c)))


def _asm_v2(asm, constraints, *args):
    ty = T.vec(2, T.f32)
    return Vec(llvm.inline_asm(ty, [_raw(a) for a in args], asm, constraints))


def _round8(v, scale=1.0, clamp=False):
    """``bf16(v) * scale`` for two FP32 values, in FP32 and without a conversion.

    ``65536 v - fl(65535 v)`` is v rounded to 8 significant bits, ties to even, for
    every normal v. NaN and an overflow clamp to 0.
    """
    p = v * _splat(65535.0 * scale)
    if not clamp:
        return _fma(v, _splat(65536.0 * scale), Vec(-p))
    # The clamp bit has no builtin for packed FP32. ``p`` reads v first with a native
    # instruction, so LLVM has already placed the wait states after an MFMA.
    return _asm_v2(
        "v_pk_fma_f32 $0, $1, $2, $3 neg_lo:[0,0,1] neg_hi:[0,0,1] clamp",
        "=v,v,s,v",
        v,
        _splat(65536.0 * scale),
        p,
    )


def _relu2_bf16(v):
    """Two FP32 products -> clamped ReLU^2 as packed BF16 with the reference codes."""
    y = _round8(v, 1.0 / 64.0, clamp=True)
    r = _fma(y, _splat(RELU2_POLY[-1]), _splat(RELU2_POLY[-2]))
    for a in RELU2_POLY[-3::-1]:
        r = _fma(r, y, _splat(a))
    c = _asm_v2("v_pk_mul_f32 $0, $1, $2 clamp", "=v,v,v", r, y)
    c = _round8(c, 16.0)
    return Vec(c * c).to(fx.BFloat16).bitcast(fx.Int32)[0]


def _pk_max_u16(a, b):
    ty = T.vec(2, T.i16)
    r = llvm.intr_umax(llvm.bitcast(ty, _raw(a)), llvm.bitcast(ty, _raw(b)))
    return fx.Int32(llvm.bitcast(T.i32, r))


def _amax_u16(v):
    """Largest of packed non-negative BF16 values. Their bits order like integers."""
    while len(v) > 1:
        v = [_pk_max_u16(v[i], v[i + 1]) for i in range(0, len(v), 2)]
    return _pk_max_u16(v[0], v[0].shrui(fx.Int32(16)))


def _i32(x):
    return _raw(fx.Int32(x))


def _relu2_tile(v):
    """Clamped ReLU^2 of a lane's 16 products.

    Returns eight packed BF16 pairs, the bits of their FP32 maximum, and the exponent by
    which the pairs are scaled down.

    Up to 1.453125 the clamp changes no FP8 code, so the value is just squared, at a
    quarter scale. A lane with a larger value, or with a maximum so small that BF16
    denormals could matter, takes the full formula.
    """
    quarter = []
    for i in range(0, 16, 2):
        y = _round8(_pair(v, i), 0.5, clamp=True)
        quarter.append(Vec(y * y))
    peak = [_i32(fx.Float32(q[j]).bitcast(fx.Int32)) for q in quarter for j in (0, 1)]
    while len(peak) > 1:
        peak = [arith.maxsi(*peak[i : i + 2]) for i in range(0, len(peak), 2)]
    peak = fx.Int32(peak[0])
    tiny = (peak > fx.Int32(0)) & (peak < fx.Int32(IDENTITY_MIN))
    full = (peak > fx.Int32(IDENTITY_MAX)) | tiny
    op = scf.IfOp(_raw(full), [T.i32] * 10, has_else=True)
    with ir.InsertionPoint(op.then_block):
        words = [_relu2_bf16(_pair(v, i)) for i in range(0, 16, 2)]
        top = _amax_u16(words) << fx.Int32(16)
        scf.YieldOp([_i32(w) for w in words] + [_i32(top), _i32(0)])
    with ir.InsertionPoint(op.else_block):
        words = [q.to(fx.BFloat16).bitcast(fx.Int32)[0] for q in quarter]
        two = 2 << 23
        scf.YieldOp([_i32(w) for w in words] + [_i32(peak + fx.Int32(two)), _i32(two)])
    *words, top, down = [fx.Int32(r) for r in op.results]
    return words, top, down


def _sub_sat(a, b):
    return fx.Int32(llvm.intr_usub_sat(_i32(a), _i32(b)))


def _scale_bits(top):
    """FP32 bits whose exponent is the E8M0 byte of a block: amax / 224, rounded up.

    ``top`` holds the bits of amax before its rounding to BF16.
    """
    return _sub_sat(top, (8 << 23) - 0x1F7FFF)


def _fp8_word(lo, hi, scale):
    """Four packed BF16 values / 2^(scale exponent - 127) -> four E4M3 codes."""
    ty = T.vec(2, T.i16)
    word = _raw(Vec.filled(2, 0, fx.Int16))
    for pk, high in ((lo, False), (hi, True)):
        word = llvm.call_intrinsic(
            ty,
            "llvm.amdgcn.cvt.scalef32.pk.fp8.bf16",
            [
                word,
                llvm.bitcast(T.vec(2, T.bf16), _raw(pk)),
                _raw(scale),
                _raw(fx.Boolean(high)),
            ],
            [],
            [],
        )
    return fx.Int32(llvm.bitcast(T.i32, word))


def _dma(rsrc, dst, voffset, soffset):
    """Copy 16 bytes per lane into LDS at the uniform ``dst`` + 16 * lane."""
    space = ir.Type.parse("!llvm.ptr<3>")
    rocdl.raw_ptr_buffer_load_async_lds(
        rsrc,
        llvm.inttoptr(space, _raw(_uniform(dst))),
        _raw(fx.Int32(16)),
        _raw(fx.Int32(voffset)),
        _raw(fx.Int32(soffset)),
        _raw(fx.Int32(0)),
        aux=ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 0),
    )


def _read16(base, var, const):
    """16 bytes per lane from LDS. ``const`` folds into the instruction."""
    i8 = fx.PointerType.get(T.i8, fx.AddressSpace.Shared, 16)
    p = fx.add_offset(fx.inttoptr(i8, fx.Int32(base) + var), fx.Int32(const))
    return Vec(llvm.load(T.vec(4, T.i32), _raw(fx.to_llvm_ptr(p)), alignment=16))


def _cat8(lo, hi):
    return Vec.from_elements(
        [lo[j] for j in range(4)] + [hi[j] for j in range(4)], fx.Int32
    )


def _limit(huge, accs):
    """In rows with huge scales, bring every product into [0, 2^60] first."""
    types = [a.type for a in accs]
    op = scf.IfOp(_raw(huge), types, has_else=True)
    with ir.InsertionPoint(op.then_block):
        out = []
        for a in accs:
            v = Vec(a)
            vals = [
                llvm.call_intrinsic(
                    T.f32,
                    "llvm.amdgcn.fmed3.f32",
                    [
                        _raw(fx.Float32(v[i])),
                        _raw(fx.Float32(0.0)),
                        _raw(fx.Float32(2.0**60)),
                    ],
                    [],
                    [],
                )
                for i in range(16)
            ]
            out.append(
                _raw(Vec.from_elements([fx.Float32(x) for x in vals], fx.Float32))
            )
        scf.YieldOp(out)
    with ir.InsertionPoint(op.else_block):
        scf.YieldOp(accs)
    return list(op.results)


def _global_i32(addr):
    ptr = fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4)
    return fx.to_llvm_ptr(fx.inttoptr(ptr, fx.Int64(addr)))


def _atomic_load(addr):
    """A load that sees other workgroups' agent-scope stores and stays in its loop."""
    op = llvm.LoadOp(
        T.i32,
        _global_i32(addr),
        ordering=llvm.AtomicOrdering.monotonic,
        syncscope="agent",
        alignment=4,
    )
    return fx.Int32(op.result)


@functools.cache
def compile_sort():
    """Block table and expert-sorted routes in one launch.

    Workgroup 0 turns the route counts of each part into the part's first sorted row per
    expert. It tags these words with the sign bit. Workgroup 1 + p polls the words of
    part p, which therefore are their own flag, and then places the part's routes.
    """
    tag = -(2**31)

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, E * 4, 16]

    @flyc.jit
    def table(lds, parts, blk_expert, blk_start, blk_count, total, max_blks):
        tid = fx.Int32(fx.thread_idx.x)
        wave, lane = tid // 64, tid % 64
        # All 64 loads are in flight before the first is used.
        counts = [_load(parts, tid, soffset_bytes=g * E * 4) for g in range(NUM_PARTS)]
        fx.rocdl.sched_barrier(0)
        rows = fx.Int32(0)
        before = []
        for g in range_constexpr(NUM_PARTS):
            before.append(rows)
            rows = rows + counts[g]
        blocks = (rows + fx.Int32(BM - 1)) // fx.Int32(BM)
        # Inclusive sums over the wave, then over the waves before it.
        sums = [rows, blocks]
        for step in range_constexpr(6):
            d = fx.Int32(1 << step)
            src = (lane >= d).select(lane - d, fx.Int32(0))
            prev = [_ds_bpermute_i32(src, v) for v in sums]
            sums = [v + (lane >= d).select(q, fx.Int32(0)) for v, q in zip(sums, prev)]
        if lane == fx.Int32(63):
            for i in range_constexpr(2):
                at = wave * fx.Int32(4) + fx.Int32(i * 32)
                fx.ptr_store(sums[i], _lds_ptr(lds, T.i32, at))
        fx.gpu.barrier()
        for i in range_constexpr(2):
            for w in range_constexpr(7):
                v = fx.ptr_load(
                    _lds_ptr(lds, T.i32, fx.Int32(w * 4 + i * 32)), result_type=T.i32
                )
                sums[i] = sums[i] + (fx.Int32(w) < wave).select(
                    fx.Int32(v), fx.Int32(0)
                )
        row0, blk0 = sums[0] - rows, sums[1] - blocks
        for g in range_constexpr(NUM_PARTS):
            buffer_ops.buffer_store(
                (row0 + before[g]) | fx.Int32(tag),
                parts,
                tid,
                soffset_bytes=g * E * 4,
                cache_modifier=SC1,
            )
        if tid == fx.Int32(E - 1):
            buffer_ops.buffer_store(sums[1], _rsrc(total, 4), fx.Int32(0))
        n = max_blks * fx.Int32(4)
        i = fx.Int32(0)
        while i < blocks:
            left = rows - i * fx.Int32(BM)
            left = (left > fx.Int32(BM)).select(fx.Int32(BM), left)
            at, row = blk0 + i, row0 + i * fx.Int32(BM)
            buffer_ops.buffer_store(tid, _rsrc(blk_expert, n), at)
            buffer_ops.buffer_store(row, _rsrc(blk_start, n), at)
            buffer_ops.buffer_store(left, _rsrc(blk_count, n), at)
            i = i + fx.Int32(1)

    @flyc.jit
    def place(lds, part, parts, ids, wts, s_routes, s_tok, s_wt, routes):
        tid = fx.Int32(fx.thread_idx.x)
        word = parts + fx.Int64(part * fx.Int32(E) + tid) * fx.Int64(4)
        row = _atomic_load(word)
        while row >= fx.Int32(0):
            fx.rocdl.s_sleep(1)
            row = _atomic_load(word)
        slot = _lds_ptr(lds, T.i32, tid * fx.Int32(4))
        fx.ptr_store(row & fx.Int32(~tag), slot)
        fx.gpu.barrier()
        n = routes * fx.Int32(4)
        chunk = (routes + fx.Int32(NUM_PARTS - 1)) // fx.Int32(NUM_PARTS)
        end = (part + fx.Int32(1)) * chunk
        end = (end < routes).select(end, routes)
        r = part * chunk + tid
        while r < end:
            e, wt = _load(_rsrc(ids, n), r), _load(_rsrc(wts, n), r)
            if e >= fx.Int32(0):
                at = _lds_ptr(lds, T.i32, e * fx.Int32(4))
                at = fx.atomic_add(
                    at, fx.Int32(1), syncscope=fx.rocdl.SyncScope.Workgroup
                )
                at = fx.Int32(at)
                buffer_ops.buffer_store(r, _rsrc(s_routes, n), at)
                buffer_ops.buffer_store(r // fx.Int32(10), _rsrc(s_tok, n), at)
                buffer_ops.buffer_store(wt, _rsrc(s_wt, n), at)
            r = r + fx.Int32(E)

    @flyc.kernel(name="ml5_pfr_sort", known_block_size=[E, 1, 1])
    def kernel(
        ids: fx.Int64,
        wts: fx.Int64,
        partials: fx.Int64,
        blk_expert: fx.Int64,
        blk_start: fx.Int64,
        blk_count: fx.Int64,
        total: fx.Int64,
        s_routes: fx.Int64,
        s_tok: fx.Int64,
        s_wt: fx.Int64,
        routes: fx.Int32,
        max_blks: fx.Int32,
    ):
        lds = fx.Int32(fx.ptrtoint(fx.SharedAllocator().allocate(Smem).peek().raw.ptr))
        parts = _rsrc(partials, NUM_PARTS * E * 4)
        wg = fx.Int32(fx.block_idx.x)
        if wg == fx.Int32(0):
            table(lds, parts, blk_expert, blk_start, blk_count, total, max_blks)
        else:
            part = wg - fx.Int32(1)
            place(lds, part, partials, ids, wts, s_routes, s_tok, s_wt, routes)

    @flyc.jit
    def launch(
        a0: fx.Int64,
        a1: fx.Int64,
        a2: fx.Int64,
        a3: fx.Int64,
        a4: fx.Int64,
        a5: fx.Int64,
        a6: fx.Int64,
        a7: fx.Int64,
        a8: fx.Int64,
        a9: fx.Int64,
        routes: fx.Int32,
        max_blks: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, routes, max_blks
        ).launch(
            grid=(1 + NUM_PARTS, 1, 1), block=(E, 1, 1), stream=stream
        )  # fmt: skip

    return flyc.compile(
        launch,
        *([fx.Int64(0)] * 10),
        *([fx.Int32(1)] * 2),
        fx.Stream(0),
        compile_only=True,
    )


@functools.cache
def compile_w1(inter: int, tiles: int):
    """GEMM1, clamped ReLU^2 and MXFP8 quantization, stored for GEMM2.

    A workgroup runs ``tiles`` tiles of 64 rows x 512 columns one after the other.
    """
    n_subs, la = 4, 2  # 32-column MFMAs per wave, K steps of weights in flight
    groups = inter // (WAVES * n_subs * 32 * tiles)  # workgroups per block
    steps, segs = H // 64, H // 128
    w_bytes, s_bytes = inter * (H // 2), inter * (H // 32)

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, BM * H, 16]

    @flyc.kernel(name=f"ml5_pfs1_i{inter}_t{tiles}", known_block_size=[256, 1, 1])
    def kernel(
        arg_xq: fx.Int64,
        arg_xs: fx.Int64,
        arg_w1: fx.Int64,
        arg_s1: fx.Int64,
        arg_blk_expert: fx.Int64,
        arg_blk_start: fx.Int64,
        arg_blk_count: fx.Int64,
        arg_total_blks: fx.Int64,
        arg_sorted_tok: fx.Int64,
        arg_actg: fx.Int64,
        arg_asg: fx.Int64,
        m_tokens: fx.Int32,
        max_blks: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        wave, lane = _uniform(tid // 64), tid % 64
        base = fx.Int32(fx.ptrtoint(fx.SharedAllocator().allocate(Smem).peek().raw.ptr))
        total = _scalar(arg_total_blks, fx.Int32(0), 4)
        blk, group, ok = _block(total, groups)

        def run(m_subs):
            nb = max_blks * fx.Int32(4)
            e = _scalar(arg_blk_expert, blk, nb)
            start = _scalar(arg_blk_start, blk, nb)
            cnt = _scalar(arg_blk_count, blk, nb)
            l32, h32 = lane % 32, lane // 32
            n_hi, n16 = l32 // 16, l32 % 16
            w1 = _rsrc(arg_w1 + fx.Int64(e) * fx.Int64(w_bytes), w_bytes)
            s1 = _rsrc(arg_s1 + fx.Int64(e) * fx.Int64(s_bytes), s_bytes)
            xq = _rsrc(arg_xq, m_tokens * fx.Int32(H))
            xs = _rsrc(arg_xs, m_tokens * fx.Int32(H // 32))
            st = _rsrc(arg_sorted_tok + fx.Int64(start) * fx.Int64(4), BM * 4)

            # Eight rows x 128 bytes per copy: whole cache lines. The 16-byte pieces of
            # row r are XORed with r % 8, so eight lanes of an MFMA read hit eight
            # different bank groups.
            parts = m_subs * 4
            dma_rows = []
            for j in range_constexpr(m_subs):
                part = wave + fx.Int32(WAVES * j)
                row = part * fx.Int32(8) + lane // 8
                dma_rows.append((part, row, _load(st, row, mask=row < cnt)))
            valid = [fx.Int32(ms * 32) + l32 < cnt for ms in range(m_subs)]
            toks = [
                _load(st, fx.Int32(ms * 32) + l32, mask=valid[ms])
                for ms in range(m_subs)
            ]
            tile0 = group * fx.Int32(tiles)

            def offsets(t):
                """Weight and scale offsets of tile ``t``, out of range past the end."""
                n32 = ((tile0 + t) * fx.Int32(WAVES) + wave) * fx.Int32(n_subs)
                w = (n32 * fx.Int32(2) + n_hi) * fx.Int32(H * 2)
                w = w + h32 * fx.Int32(64) + n16 * fx.Int32(4)
                s = n32 * fx.Int32(192) + h32 * fx.Int32(16) + n16
                live = t < fx.Int32(tiles)
                far = fx.Int32(OUT_OF_RANGE // 4)
                return live.select(w, far), live.select(s, far)

            def load_w(off, k64):
                return [
                    _raw(_load(w1, off, 4, soffset_bytes=ns * H * 16 + k64 * 512))
                    for ns in range(n_subs)
                ]

            def load_s(off):
                return [
                    _raw(_load(s1, off, soffset_bytes=ns * 768 + kb * 256 + half * 128))
                    for ns in range(n_subs)
                    for kb in range(3)
                    for half in range(2)
                ]

            w_off, s_off = offsets(fx.Int32(0))
            first = [load_w(w_off, k) for k in range(la)]
            first_s = load_s(s_off)
            for part, row, tok in dma_rows:
                in_range = row < cnt
                src = tok * fx.Int32(H) + ((lane % 8) ^ (lane // 8)) * fx.Int32(16)
                src = in_range.select(src, fx.Int32(OUT_OF_RANGE))
                for seg in range_constexpr(segs):
                    slot = part + fx.Int32(seg * parts)
                    _dma(xq, base + slot * fx.Int32(1024), src, fx.Int32(seg * 128))
            fx.rocdl.asyncmark()
            sel_a = fx.Int32(0x06040200) + h32 * fx.Int32(0x01010101)
            raw_a = []
            for ms in range_constexpr(m_subs):
                off = toks[ms] * fx.Int32(6)
                lo = _load(xs, off, 4, mask=valid[ms])
                hi = _load(xs, off + fx.Int32(4), 2, mask=valid[ms])
                raw_a.append(
                    [fx.Int32(lo[i]) for i in range(4)]
                    + [fx.Int32(hi[i]) for i in range(2)]
                )
            fx.rocdl.wait_asyncmark(0)
            fx.gpu.barrier()
            sa = [
                [
                    valid[ms].select(
                        _v_perm_b32(d[2 * kb + 1], d[2 * kb], sel_a),
                        fx.Int32(ONE_SCALE),
                    )
                    for kb in range(3)
                ]
                for ms, d in enumerate(raw_a)
            ]
            # A row whose scale reaches 2^65 may overflow the rounding step.
            big = fx.Int32(0)
            for d in raw_a:
                for x in d:
                    big = big | (x & (x << fx.Int32(1)))
            huge = (big & fx.Int32(-0x7F7F7F80)) != fx.Int32(0)

            row_off = l32 * fx.Int32(128)
            piece = [
                row_off + ((fx.Int32(2 * q) + h32) ^ (l32 % 8)) * fx.Int32(16)
                for q in range(4)
            ]

            def frag(k64, ms):
                at = (k64 // 2) * parts * 1024 + ms * 4096
                q = 2 * (k64 % 2)
                return _cat8(
                    _read16(base, piece[q], at), _read16(base, piece[q + 1], at)
                )

            sel_w = fx.Int32(0x06020400) + n_hi * fx.Int32(0x01010101)
            actg = _rsrc(arg_actg + fx.Int64(blk) * fx.Int64(BM * inter), BM * inter)
            asg = _rsrc(
                arg_asg + fx.Int64(blk) * fx.Int64(BM * inter // 32),
                BM * inter // 32,
            )
            peer = lane ^ fx.Int32(32)
            is_h0 = h32 == fx.Int32(0)
            init = [v for step in first for v in step] + first_s
            for t, carry in range(0, tiles, 1, init=init):
                t = fx.Int32(t)
                n32 = ((tile0 + t) * fx.Int32(WAVES) + wave) * fx.Int32(n_subs)
                w_off, s_off = offsets(t)
                w_nxt, s_nxt = offsets(t + fx.Int32(1))
                carry = [_raw(c) for c in carry]
                queue = [carry[k * n_subs : (k + 1) * n_subs] for k in range(la)]
                raw_s = [fx.Int32(c) for c in carry[la * n_subs :]]
                fx.rocdl.sched_barrier(0)
                sw = [
                    [
                        _v_perm_b32(
                            raw_s[ns * 6 + kb * 2 + 1], raw_s[ns * 6 + kb * 2], sel_w
                        )
                        for kb in range(3)
                    ]
                    for ns in range(n_subs)
                ]
                accs = [[None] * n_subs for _ in range(m_subs)]
                nxt = frag(0, 0)
                next_s = None
                for k64 in range_constexpr(steps):
                    if const_expr(k64 + la < steps):
                        queue.append(load_w(w_off, k64 + la))
                    else:
                        queue.append(load_w(w_nxt, k64 + la - steps))
                    w_now = queue.pop(0)
                    if const_expr(k64 == steps - 1):
                        next_s = load_s(s_nxt)
                    for ms in range_constexpr(m_subs):
                        cur = nxt
                        if const_expr(ms + 1 < m_subs):
                            nxt = frag(k64, ms + 1)
                        elif const_expr(k64 + 1 < steps):
                            nxt = frag(k64 + 1, 0)
                        fx.rocdl.sched_barrier(0)
                        for ns in range_constexpr(n_subs):
                            accs[ms][ns] = _mfma32_fp4_fp8(
                                w_now[ns],
                                cur,
                                accs[ms][ns],
                                sw[ns][k64 // 4],
                                sa[ms][k64 // 4],
                                k64 % 4,
                            )
                        fx.rocdl.sched_barrier(0)
                flat = [
                    _raw(accs[ms][ns]) for ms in range(m_subs) for ns in range(n_subs)
                ]
                flat = _limit(huge, flat)
                for ms in range_constexpr(m_subs):
                    row0 = fx.Int32(ms * 32)
                    o_off = (
                        row0 * fx.Int32(inter // 4)
                        + n32 * fx.Int32(256)
                        + lane * fx.Int32(4)
                    )
                    sbs = []
                    for ns in range_constexpr(n_subs):
                        v = Vec(flat[ms * n_subs + ns])
                        act, top, down = _relu2_tile(v)
                        other = _ds_bpermute_i32(peer, top)
                        top = fx.Int32(arith.maxsi(_i32(top), _i32(other)))
                        bits = _scale_bits(top)
                        sbs.append(bits.shrui(fx.Int32(23)))
                        # The conversion reads only the exponent of its scale.
                        scale = _sub_sat(bits, down).bitcast(fx.Float32)
                        d = [
                            _fp8_word(act[2 * g], act[2 * g + 1], scale)
                            for g in range(4)
                        ]
                        # Lane pair (row, h32) holds dwords 0,2,4,6 and 1,3,5,7 of the
                        # row's 32 bytes. Swap so each lane owns 16 bytes.
                        p0 = _ds_bpermute_i32(peer, is_h0.select(d[2], d[0]))
                        p1 = _ds_bpermute_i32(peer, is_h0.select(d[3], d[1]))
                        buffer_ops.buffer_store(
                            Vec.from_elements(
                                [
                                    is_h0.select(d[0], p0),
                                    is_h0.select(p0, d[2]),
                                    is_h0.select(d[1], p1),
                                    is_h0.select(p1, d[3]),
                                ],
                                fx.Int32,
                            ),
                            actg,
                            o_off + fx.Int32(ns * 256),
                            mask=valid[ms],
                        )
                        fx.rocdl.sched_barrier(0)
                    sb4 = (
                        sbs[0]
                        | (sbs[1] << fx.Int32(8))
                        | (sbs[2] << fx.Int32(16))
                        | (sbs[3] << fx.Int32(24))
                    )
                    # [kb, row, 8 scales]. This wave has four of the eight.
                    buffer_ops.buffer_store(
                        sb4,
                        asg,
                        row0 * fx.Int32(inter // 128)
                        + (n32 // fx.Int32(8)) * fx.Int32(64)
                        + l32 * fx.Int32(2)
                        + (n32 // fx.Int32(4)) % fx.Int32(2),
                        mask=valid[ms] & is_h0,
                    )
                yield [v for step in queue for v in step] + next_s

        if ok:
            if _scalar(arg_blk_count, blk, max_blks * fx.Int32(4)) > fx.Int32(32):
                run(2)
            else:
                run(1)

    @flyc.jit
    def launch(
        a0: fx.Int64,
        a1: fx.Int64,
        a2: fx.Int64,
        a3: fx.Int64,
        a4: fx.Int64,
        a5: fx.Int64,
        a6: fx.Int64,
        a7: fx.Int64,
        a8: fx.Int64,
        a9: fx.Int64,
        a10: fx.Int64,
        m_tokens: fx.Int32,
        max_blks: fx.Int32,
        per_xcd: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, m_tokens, max_blks).launch(
            grid=(8 * groups * per_xcd, 1, 1), block=(64 * WAVES, 1, 1), stream=stream
        )

    return flyc.compile(
        launch,
        *([fx.Int64(0)] * 11),
        *([fx.Int32(1)] * 3),
        fx.Stream(0),
        compile_only=True,
    )


@functools.cache
def compile_w2(inter: int):
    """GEMM2 on a shared activation ring and the weighted FP32 route scatter.

    A workgroup runs a tile of 64 rows x 384 columns.
    """
    n_subs, la = 3, 2  # 32-column MFMAs per wave, K steps of weights in flight
    ring_stages, roll = 4, 8  # K steps per loop iteration
    stage = WAVES * 1024  # one copy per wave
    groups = H // (WAVES * n_subs * 32)  # workgroups per block
    steps, k_scb = inter // 64, inter // 256
    w_bytes, s_bytes = H * (inter // 2), H * (inter // 32)
    # One 32x32 FP32 tile with a padding word per row, then 32 route ids.
    row_f = 33
    wave_lds = 32 * row_f * 4 + 128

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, ring_stages * stage + WAVES * wave_lds, 16]

    @flyc.kernel(name=f"ml5_pfs2_i{inter}", known_block_size=[256, 1, 1])
    def kernel(
        arg_actg: fx.Int64,
        arg_asg: fx.Int64,
        arg_w2: fx.Int64,
        arg_s2: fx.Int64,
        arg_blk_expert: fx.Int64,
        arg_blk_start: fx.Int64,
        arg_blk_count: fx.Int64,
        arg_total_blks: fx.Int64,
        arg_sorted_routes: fx.Int64,
        arg_sorted_wt: fx.Int64,
        arg_down: fx.Int64,
        m_tokens: fx.Int32,
        max_blks: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        wave, lane = _uniform(tid // 64), tid % 64
        ring = fx.Int32(fx.ptrtoint(fx.SharedAllocator().allocate(Smem).peek().raw.ptr))
        lds = ring + fx.Int32(ring_stages * stage) + wave * fx.Int32(wave_lds)
        lds_rid = lds + fx.Int32(32 * row_f * 4)
        total = _scalar(arg_total_blks, fx.Int32(0), 4)
        blk, group, ok = _block(total, groups)

        def run(m_subs):
            nbytes = max_blks * fx.Int32(4)
            e = _scalar(arg_blk_expert, blk, nbytes)
            start = _scalar(arg_blk_start, blk, nbytes)
            cnt = _scalar(arg_blk_count, blk, nbytes)
            l32, h32 = lane % 32, lane // 32
            n_hi, n16 = l32 // 16, l32 % 16
            w2 = _rsrc(arg_w2 + fx.Int64(e) * fx.Int64(w_bytes), w_bytes)
            s2 = _rsrc(arg_s2 + fx.Int64(e) * fx.Int64(s_bytes), s_bytes)
            actg = _rsrc(arg_actg + fx.Int64(blk) * fx.Int64(BM * inter), BM * inter)
            asg = _rsrc(
                arg_asg + fx.Int64(blk) * fx.Int64(BM * inter // 32),
                BM * inter // 32,
            )
            at = fx.Int64(start) * fx.Int64(4)
            sr = _rsrc(arg_sorted_routes + at, BM * 4)
            swt = _rsrc(arg_sorted_wt + at, BM * 4)
            down = _rsrc(arg_down, m_tokens * fx.Int32(10 * H * 4))
            n32 = (group * fx.Int32(WAVES) + wave) * fx.Int32(n_subs)
            sel_w = fx.Int32(0x06020400) + n_hi * fx.Int32(0x01010101)
            sel_a = fx.Int32(0x06040200) + h32 * fx.Int32(0x01010101)
            valid = [fx.Int32(ms * 32) + l32 < cnt for ms in range(m_subs)]
            as_off = [
                fx.Int32(ms * 32 * (inter // 128)) + l32 * fx.Int32(2)
                for ms in range(m_subs)
            ]
            w_off = (n32 * fx.Int32(2) + n_hi) * fx.Int32(inter * 2)
            w_off = w_off + h32 * fx.Int32(64) + n16 * fx.Int32(4)
            s_off = n32 * fx.Int32(k_scb * 64) + h32 * fx.Int32(16) + n16

            # A stage is stage_k K steps of [row tile, half] kilobytes, one per wave.
            stage_k = stage // (m_subs * 2048)
            copies = 2 * m_subs
            s_ms = (wave % fx.Int32(copies)) // fx.Int32(2)
            row = s_ms * fx.Int32(32) + l32
            src = (
                s_ms * fx.Int32(32 * inter)
                + (wave // fx.Int32(copies)) * fx.Int32(2048)
                + (wave % fx.Int32(2)) * fx.Int32(1024)
                + lane * fx.Int32(16)
            )
            src = (row < cnt).select(src, fx.Int32(OUT_OF_RANGE))

            # Offsets past the last K step load nothing.
            far = fx.Int32(OUT_OF_RANGE)

            def issue(t, k0, past):
                _dma(
                    actg,
                    ring + fx.Int32((t % ring_stages) * stage) + wave * fx.Int32(1024),
                    past.select(far, src) if const_expr(t * stage_k >= roll) else src,
                    k0 * fx.Int32(2048) + fx.Int32(t * stage_k * 2048),
                )
                fx.rocdl.asyncmark()

            def frag(k64, ms):
                at = (k64 // stage_k % ring_stages) * stage + (
                    k64 % stage_k
                ) * copies * 1024
                at += ms * 2048
                var = lane * fx.Int32(16)
                return _cat8(_read16(ring, var, at), _read16(ring, var, at + 1024))

            def load_w(k64, k0, past):
                off = past.select(far // 4, w_off) if const_expr(k64 >= roll) else w_off
                return [
                    _load(
                        w2,
                        off + fx.Int32(k64 * 128),
                        4,
                        soffset_bytes=_i32(
                            k0 * fx.Int32(512) + fx.Int32(ns * inter * 16)
                        ),
                    )
                    for ns in range(n_subs)
                ]

            def load_scales(kb, k0, past):
                at_w, at_a = s_off, as_off
                if const_expr(kb * 4 >= roll):
                    at_w = past.select(far // 4, s_off)
                    at_a = [past.select(far // 4, o) for o in as_off]
                step = k0 * fx.Int32(64) + fx.Int32(kb * 256)
                sw = [
                    _load(
                        s2,
                        at_w + half * 32,
                        soffset_bytes=_i32(step + ns * k_scb * 256),
                    )
                    for ns in range(n_subs)
                    for half in range(2)
                ]
                sa = [
                    _load(asg, at_a[ms], 2, mask=valid[ms], soffset_bytes=_i32(step))
                    for ms in range(m_subs)
                ]
                return sw + sa

            assert (
                roll % 4 == 0
                and roll % (ring_stages * stage_k) == 0
                and steps % roll == 0
            )
            zero, never = fx.Int32(0), fx.Int32(0) != fx.Int32(0)
            first = [load_w(k, zero, never) for k in range(la)]
            for t in range_constexpr(ring_stages - 1):
                issue(t, zero, never)
            first_s = load_scales(0, zero, never)
            rows = [fx.Int32(ms * 32) + l32 for ms in range(m_subs)]
            rid = [_load(sr, r, mask=ok) for r, ok in zip(rows, valid)]
            wt = [
                _load(swt, r, dtype=fx.Float32, mask=ok) for r, ok in zip(rows, valid)
            ]
            fx.rocdl.wait_asyncmark(ring_stages - 2)
            fx.gpu.barrier()
            first_a = frag(0, 0)
            issue(ring_stages - 1, zero, never)
            # Carried: products, weights of the next steps, scales, next activations.
            n_acc = m_subs * n_subs
            init = [_raw(Vec.filled(16, 0.0, fx.Float32))] * n_acc
            init += [_raw(v) for step in first for v in step]
            init += [_raw(v) for v in first_s] + [_raw(first_a)]
            for i, st in range(0, steps // roll, 1, init=init):
                k0 = fx.Int32(i) * fx.Int32(roll)
                past = k0 == fx.Int32(steps - roll)
                st = [_raw(v) for v in st]
                accs = [st[ms * n_subs : (ms + 1) * n_subs] for ms in range(m_subs)]
                st = st[n_acc:]
                queue = [
                    [Vec(v) for v in st[k * n_subs : (k + 1) * n_subs]]
                    for k in range(la)
                ]
                raw_s, nxt = st[la * n_subs : -1], Vec(st[-1])
                sw, sa = [], []
                for k64 in range_constexpr(roll):
                    queue.append(load_w(k64 + la, k0, past))
                    if const_expr(k64 % 4 == 0):
                        now_s, raw_s = raw_s, load_scales(k64 // 4 + 1, k0, past)
                    fx.rocdl.sched_barrier(0)
                    if const_expr(k64 % 4 == 0):
                        sw = [
                            _v_perm_b32(
                                fx.Int32(now_s[2 * ns + 1]),
                                fx.Int32(now_s[2 * ns]),
                                sel_w,
                            )
                            for ns in range(n_subs)
                        ]
                        pairs = [Vec(v) for v in now_s[2 * n_subs :]]
                        sa = [
                            valid[ms].select(
                                _v_perm_b32(fx.Int32(d[1]), fx.Int32(d[0]), sel_a),
                                fx.Int32(ONE_SCALE),
                            )
                            for ms, d in enumerate(pairs)
                        ]
                    w_now = queue.pop(0)
                    for ms in range_constexpr(m_subs):
                        cur = nxt
                        if const_expr(ms + 1 < m_subs):
                            nxt = frag(k64, ms + 1)
                        elif const_expr((k64 + 1) % stage_k):
                            nxt = frag(k64 + 1, 0)
                        else:
                            # Stage u has landed. Every wave has read stage u - 1
                            # into registers, so its slot can be filled again.
                            u = (k64 + 1) // stage_k
                            fx.rocdl.wait_asyncmark(ring_stages - 2)
                            fx.rocdl.s_waitcnt(lgkmcnt=0)
                            fx.gpu.barrier()
                            nxt = frag(k64 + 1, 0)
                            issue(u + ring_stages - 1, k0, past)
                        fx.rocdl.sched_barrier(0)
                        for ns in range_constexpr(n_subs):
                            accs[ms][ns] = _mfma32_fp4_fp8(
                                w_now[ns], cur, accs[ms][ns], sw[ns], sa[ms], k64 % 4
                            )
                        fx.rocdl.sched_barrier(0)
                flat = [_raw(a) for row_ in accs for a in row_]
                flat += [_raw(v) for step in queue for v in step]
                last = yield flat + [_raw(v) for v in raw_s] + [_raw(nxt)]
            accs = [last[ms * n_subs : (ms + 1) * n_subs] for ms in range(m_subs)]

            r_loc, c_loc = lane // 8, lane % 8
            for ms in range_constexpr(m_subs):
                if h32 == fx.Int32(0):
                    fx.ptr_store(rid[ms], _lds_ptr(lds_rid, T.i32, l32 * fx.Int32(4)))
                for ns in range_constexpr(n_subs):
                    v = Vec(accs[ms][ns])
                    for g in range_constexpr(4):
                        at4 = l32 * fx.Int32(row_f * 4) + (
                            fx.Int32(g * 8) + h32 * fx.Int32(4)
                        ) * fx.Int32(4)
                        for r in range_constexpr(4):
                            fx.ptr_store(
                                fx.Float32(v[4 * g + r]) * wt[ms],
                                _lds_ptr(lds, T.f32, at4 + fx.Int32(r * 4)),
                            )
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    col = (n32 + fx.Int32(ns)) * fx.Int32(32)
                    for it in range_constexpr(4):
                        rr = fx.Int32(it * 8) + r_loc
                        if fx.Int32(ms * 32) + rr < cnt:
                            to = fx.Int32(
                                fx.ptr_load(
                                    _lds_ptr(lds_rid, T.i32, rr * fx.Int32(4)),
                                    result_type=T.i32,
                                )
                            )
                            at4 = rr * fx.Int32(row_f * 4) + c_loc * fx.Int32(16)
                            f = [
                                fx.Float32(
                                    fx.ptr_load(
                                        _lds_ptr(lds, T.f32, at4 + fx.Int32(j * 4)),
                                        result_type=T.f32,
                                    )
                                )
                                for j in range_constexpr(4)
                            ]
                            buffer_ops.buffer_store(
                                Vec.from_elements(f, fx.Float32),
                                down,
                                to * fx.Int32(H) + col + c_loc * fx.Int32(4),
                            )
                    fx.rocdl.s_waitcnt(lgkmcnt=0)

        if ok:
            if _scalar(arg_blk_count, blk, max_blks * fx.Int32(4)) > fx.Int32(32):
                run(2)
            else:
                run(1)

    @flyc.jit
    def launch(
        a0: fx.Int64,
        a1: fx.Int64,
        a2: fx.Int64,
        a3: fx.Int64,
        a4: fx.Int64,
        a5: fx.Int64,
        a6: fx.Int64,
        a7: fx.Int64,
        a8: fx.Int64,
        a9: fx.Int64,
        a10: fx.Int64,
        m_tokens: fx.Int32,
        max_blks: fx.Int32,
        per_xcd: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, m_tokens, max_blks).launch(
            grid=(8 * groups * per_xcd, 1, 1), block=(64 * WAVES, 1, 1), stream=stream
        )

    return flyc.compile(
        launch,
        *([fx.Int64(0)] * 11),
        *([fx.Int32(1)] * 3),
        fx.Stream(0),
        compile_only=True,
    )


def fused_mxfp4_experts_stream(
    x: torch.Tensor,
    w1_sh: torch.Tensor,
    s1_sh: torch.Tensor,
    w2_sh: torch.Tensor,
    s2_sh: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    clamp_scale: float = 16.0,
    *,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Drop-in for fused_mxfp4_experts_prefill_flydsl."""
    tokens = x.shape[0]
    inter = w1_sh.shape[1]
    routes = tokens * topk_ids.shape[1]
    assert w1_sh.shape[0] == E and x.shape[1] == H and topk_ids.shape[1] == 10
    assert x.dtype == torch.bfloat16 and clamp_scale == 16.0
    assert topk_ids.dtype == torch.int32 and topk_weights.dtype == torch.float32
    x = x.contiguous()
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.contiguous()
    if output is None:
        output = torch.empty_like(x)
    assert output.shape == x.shape and output.is_contiguous()
    if not tokens:
        return output

    st = torch.cuda.current_stream(x.device)
    max_blks = (routes + BM - 1) // BM + E
    chunk = (routes + NUM_PARTS - 1) // NUM_PARTS
    per_xcd = (max_blks + 7) // 8

    def u8(*shape):
        return x.new_empty(shape, dtype=torch.uint8)

    def i32(n):
        return topk_ids.new_empty(n)

    xq, xs = u8(tokens, H), u8(tokens, H // 32)
    actg, asg = u8(max_blks, BM * inter), u8(max_blks, BM * inter // 32)
    partials = i32(NUM_PARTS * E)
    b_expert, b_start, b_count = i32(max_blks), i32(max_blks), i32(max_blks)
    total = i32(1)
    s_routes, s_tok = i32(routes), i32(routes)
    s_wt = topk_weights.new_empty(routes)
    down = topk_weights.new_empty((routes, H))

    def ptrs(*ts):
        return [t.data_ptr() for t in ts]

    compile_prefill_quant_hist(E=E, H=H, NUM_PARTS=NUM_PARTS)(
        *ptrs(x, xq, xs, topk_ids, partials),
        routes, tokens, chunk, NUM_PARTS + (tokens + 1) // 2, st,
    )  # fmt: skip
    compile_sort()(
        *ptrs(topk_ids, topk_weights, partials, b_expert, b_start, b_count, total),
        *ptrs(s_routes, s_tok, s_wt),
        routes, max_blks, st,
    )  # fmt: skip
    # Compile both GEMM1 shapes on the first call, whatever its size.
    gemm1 = {tiles: compile_w1(inter, tiles) for tiles in (2, 4)}
    gemm1[4 if tokens > 4096 else 2](
        *ptrs(xq, xs, w1_sh, s1_sh, b_expert, b_start, b_count, total),
        *ptrs(s_tok, actg, asg),
        tokens, max_blks, per_xcd, st,
    )  # fmt: skip
    compile_w2(inter)(
        *ptrs(actg, asg, w2_sh, s2_sh, b_expert, b_start, b_count, total),
        *ptrs(s_routes, s_wt, down),
        tokens, max_blks, per_xcd, st,
    )  # fmt: skip
    compile_prefill_sum_top10(H=H)(*ptrs(down, topk_ids, output), tokens, st)
    return output
