# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Greedy pick of a compact INT4 draft head on gfx1151: shortlist, then rescore.

A two-bit copy of the strongest columns ranks all rows, and the INT4 head itself
rescores the best few of every chunk. The copy is derived at load. A row that the
shortlist misses costs a draft and never changes the output.

Layout. Row r of the compact head sits in chunk r % CHUNKS at slot r // CHUNKS.
Frequent tokens have neighbouring IDs, so this spreads the strong rows over the
chunks. Codes are word-major, `codes[w][chunk * SLOTS + slot]`, and word w holds
kept columns 16 w to 16 w + 15, two bits each: bit 0 selects level 3 over
level 1, bit 1 is the sign.
"""

import functools
import math

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

SHAPE = (65536, 3072)
SLOTS = 2048  # rows per chunk, one workgroup each
TOP = 32  # rows of each chunk that the INT4 head rescores
COLUMNS = 1536
UNROLL = 2  # code words that a wave loads before it ranks them
# Threshold between the levels over the mean absolute weight. This is the best
# uniform four-level quantizer of a Gaussian (0.996 sigma).
SPLIT = 1.24


def unpack_int4_rows(w_q: torch.Tensor, rows: slice) -> torch.Tensor:
    """Codes [n, K] of the ExLlama-shuffled rows (nibbles 0 2 4 6 1 3 5 7)."""
    b = w_q[rows].contiguous().view(torch.uint8)
    n = b.shape[0]
    nib = torch.stack((b & 15, b >> 4), -1).view(n, -1, 2, 4)
    return nib.transpose(2, 3).reshape(n, -1)


def dequantize_rows(w_q, w_s, w_zp, rows: slice) -> torch.Tensor:
    q = unpack_int4_rows(w_q, rows).float()
    n, k = q.shape
    idx = torch.arange(rows.start, rows.start + n, device=w_q.device)
    zp = (w_zp[idx >> 3] >> (4 * (idx & 7))[:, None]) & 15
    q = q.view(n, k // 32, 32) - zp.float()[..., None]
    return (q * w_s[rows].float()[..., None]).view(n, k)


@torch.no_grad()
def build_codes(
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    w_zp: torch.Tensor,
    columns: int = COLUMNS,
    step: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Kept columns [columns], codes [columns / 16, N] and row scales [N]."""
    n, k = w_q.shape[0], w_q.shape[1] * 2
    chunks = n // SLOTS
    assert n % SLOTS == 0 and columns % 128 == 0
    energy = torch.zeros(k, dtype=torch.float32, device=w_q.device)
    for start in range(0, n, step):
        energy += (
            dequantize_rows(w_q, w_s, w_zp, slice(start, start + step)).square().sum(0)
        )
    dims = energy.topk(columns).indices.sort().values
    codes = torch.empty(columns // 16, n, dtype=torch.int32, device=w_q.device)
    scale = torch.empty(n, dtype=torch.float32, device=w_q.device)
    shift = 2 * torch.arange(16, device=w_q.device)
    for start in range(0, n, step):
        w = dequantize_rows(w_q, w_s, w_zp, slice(start, start + step))[:, dims]
        big = w.abs() > SPLIT * w.abs().mean(1, keepdim=True)
        neg = w < 0
        level = torch.where(big, 3.0, 1.0) * torch.where(neg, -1.0, 1.0)
        s = (w * level).sum(1) / level.square().sum(1)
        word = (big.long() | (neg.long() << 1)).view(-1, columns // 16, 16) << shift
        r = torch.arange(start, start + w.shape[0], device=w_q.device)
        pos = r % chunks * SLOTS + r // chunks
        codes[:, pos] = word.sum(-1).to(torch.int32).t()
        scale[pos] = s
    return dims.to(torch.int32), codes, scale


@functools.cache
def _build(N: int, K: int, COLS: int, UNROLL: int, ROW_WORDS: int, TOP2: bool):
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import fly, gpu, llvm
    from flydsl.expr import const_expr, range_constexpr

    from vllm.model_executor.kernels.linear.mxfp8.rdna_flydsl import (
        _NT_LOAD_AUX,
        _load_elem,
        _store,
    )
    from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

    CHUNKS = N // SLOTS
    WORDS = COLS // 16
    GROUPS = COLS // 2  # one table of 16 sums for every two columns
    WAVES = 32
    LOCAL = 4  # candidates that each wave offers to its chunk
    CAND = WAVES * LOCAL
    FILL = GROUPS * 16 // (32 * WAVES)
    NEG_INF = float("-inf")
    assert GROUPS * 16 % (32 * WAVES) == 0 and WORDS % UNROLL == 0 and TOP == WAVES
    VAL, IDX = GROUPS * 16, GROUPS * 16 + CAND  # candidates, after the tables

    def load(ptr, voff, width, soff=0, aux=0):
        rsrc = fx.rocdl.get_buffer_rsrc(ptr)
        i32 = ir.IntegerType.get_signless(32)
        vec = i32 if width == 1 else ir.VectorType.get([width], i32)
        name = "i32" if width == 1 else f"v{width}i32"
        res = llvm.call_intrinsic(
            vec,
            f"llvm.amdgcn.raw.ptr.buffer.load.{name}",
            [
                rsrc,
                fx.Int32(voff).ir_value(),
                fx.Int32(soff).ir_value(),
                fx.Int32(aux).ir_value(),
            ],
            [],
            [],
        )
        if width == 1:
            return fx.Int32(res)
        return fx.Vector(res, shape=width, dtype=fx.Int32)

    def finite_or_low(v):
        nan = (v.bitcast(fx.Int32) & 0x7FFFFFFF) > 0x7F800000
        return nan.select(fx.Float32(NEG_INF), v)

    def best_of_wave(v, i, steps):
        for off in steps:
            ov, oi = v.shuffle_xor(off, 32), i.shuffle_xor(off, 32)
            take = (ov > v) | ((ov == v) & (oi < i))
            v, i = take.select(ov, v), take.select(oi, i)
        return v, i

    def exp2(v):
        name, f32 = "llvm.exp2.f32", fx.Float32.ir_type
        return fx.Float32(llvm.call_intrinsic(f32, name, [v.ir_value()], [], []))

    def rmw(op, ptr, val):
        p = fly.to_llvm_ptr(ptr + 0, 1)
        return llvm.atomicrmw(
            op, p, val.ir_value(), llvm.AtomicOrdering.acq_rel, syncscope="agent"
        )

    @flyc.kernel
    def shortlist(
        x: fx.Tensor,
        dims: fx.Tensor,
        codes: fx.Tensor,
        scale: fx.Tensor,
        w_q: fx.Tensor,
        w_s: fx.Tensor,
        w_zp: fx.Tensor,
        vocab: fx.Tensor,
        key: fx.Tensor,
        count: fx.Tensor,
        out: fx.Tensor,
    ):
        xp, dp, cp, sp, qp, gp, zp, tp, op = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (x, dims, codes, scale, w_q, w_s, w_zp, vocab, out)
        ]
        spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])

        def barrier():
            fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

        lds = (
            fx.SharedAllocator()
            .allocate(fx.Array[fx.Float32, GROUPS * 16 + 2 * CAND, 16])
            .peek()
            .view(fx.make_layout(GROUPS * 16 + 2 * CAND, 1))
        )
        tid = fx.thread_idx.x
        lane, wave = tid % 32, tid // 32
        chunk = fx.block_idx.x

        # 1. The signed sums of every column pair, for each of its 16 codes.
        pair = [
            load(dp, ((tid >> 4) + f * (2 * WAVES)) * 8, 2)
            for f in range_constexpr(FILL)
        ]
        vals = [
            [
                _load_elem(xp, pair[f][c], fx.BFloat16).to(fx.Float32)
                for c in range_constexpr(2)
            ]
            for f in range_constexpr(FILL)
        ]
        code = tid & 15
        l0 = ((code & 1) != 0).select(fx.Float32(3.0), fx.Float32(1.0))
        l0 = ((code & 2) != 0).select(-l0, l0)
        l1 = ((code & 4) != 0).select(fx.Float32(3.0), fx.Float32(1.0))
        l1 = ((code & 8) != 0).select(-l1, l1)
        for f in range_constexpr(FILL):
            lds[tid + f * (32 * WAVES)] = l0 * vals[f][0] + l1 * vals[f][1]
        barrier()

        # 2. Rank slots 2 tid and 2 tid + 1 of this chunk.
        base = (chunk * SLOTS + tid * 2) * 4
        accs = fx.make_rmem_tensor(2, fx.Float32)
        accs.fill(0)
        for s in range(WORDS // UNROLL):
            words = [
                load(cp, base, 2, (s * UNROLL + u) * (N * 4), _NT_LOAD_AUX)
                for u in range_constexpr(UNROLL)
            ]
            tab = s * (UNROLL * 8 * 16)
            a0, a1 = accs[0], accs[1]
            for u in range_constexpr(UNROLL):
                for j in range_constexpr(8):
                    at = tab + (u * 8 + j) * 16
                    a0 = a0 + lds[((words[u][0] >> (4 * j)) & 15) + at]
                    a1 = a1 + lds[((words[u][1] >> (4 * j)) & 15) + at]
            accs[0], accs[1] = a0, a1
        sc = load(sp, base, 2)
        accs[0] = finite_or_low(accs[0] * sc[0].bitcast(fx.Float32))
        accs[1] = finite_or_low(accs[1] * sc[1].bitcast(fx.Float32))
        s0, s1 = tid * 2, tid * 2 + 1
        barrier()

        # 3. Each wave offers its best four slots. The chunk keeps the best TOP.
        for r in range_constexpr(LOCAL):
            v0, v1 = accs[0], accs[1]
            hi = v1 > v0
            v, i = best_of_wave(hi.select(v1, v0), hi.select(s1, s0), (16, 8, 4, 2, 1))
            if lane == 0:
                lds[VAL + wave * LOCAL + r] = v
                lds[IDX + wave * LOCAL + r] = i.bitcast(fx.Float32)
            accs[0] = (i == s0).select(fx.Float32(NEG_INF), v0)
            accs[1] = (i == s1).select(fx.Float32(NEG_INF), v1)
        barrier()
        c, part = tid >> 3, tid & 7
        mine = lds[VAL + c]
        rank = fx.Int32(0)
        for d in range_constexpr(CAND // 8):
            other, od = lds[VAL + part * (CAND // 8) + d], part * (CAND // 8) + d
            ahead = (other > mine) | ((other == mine) & (od < c))
            rank = rank + ahead.select(fx.Int32(1), fx.Int32(0))
        for off in (4, 2, 1):
            rank = rank + rank.shuffle_xor(off, 32)
        slot_bits = lds[IDX + c]
        barrier()
        if (part == 0) & (rank < TOP):
            lds[rank] = slot_bits
        barrier()

        # 4. One wave rescores one row with the INT4 head's own weights.
        row = chunk + lds[wave].bitcast(fx.Int32) * CHUNKS
        total = fx.Float32(0.0)
        blocks = K // 1024
        q = [
            load(qp, row * (ROW_WORDS * 4) + b * 512 + lane * 16, 4)
            for b in range_constexpr(blocks)
        ]
        grp = [
            _load_elem(gp, row * (K // 32) + b * 32 + lane, fx.BFloat16).to(fx.Float32)
            for b in range_constexpr(blocks)
        ]
        zero = [
            load(zp, ((row >> 3) * (K // 32) + b * 32 + lane) * 4, 1)
            for b in range_constexpr(blocks)
        ]
        xs = [
            [
                load(xp, (b * 1024 + lane * 32) * 2 + p * 16, 4)
                for p in range_constexpr(4)
            ]
            for b in range_constexpr(blocks)
        ]
        for b in range_constexpr(blocks):
            # 128 + q is exact in the high half of a float, and so is q - zp.
            off = (((zero[b] >> ((row & 7) * 4)) & 15) << 16 | 0x43000000).bitcast(
                fx.Float32
            )
            inner = fx.Float32(0.0)
            for p in range_constexpr(4):
                for j in range_constexpr(4):
                    two = q[b][p] >> (4 * j)
                    xv = xs[b][p][j]
                    w0 = ((two & 15) << 16 | 0x43000000).bitcast(fx.Float32) - off
                    w1 = ((two & 0x000F0000) | 0x43000000).bitcast(fx.Float32) - off
                    inner = inner + w0 * (xv << 16).bitcast(fx.Float32)
                    inner = inner + w1 * (xv & -65536).bitcast(fx.Float32)
            total = total + grp[b] * inner
        for off in (16, 8, 4, 2, 1):
            total = total + total.shuffle_xor(off, 32)
        total = finite_or_low(total + fx.Float32(0.0))
        if lane == 0:
            lds[VAL + wave] = total
            lds[IDX + wave] = row.bitcast(fx.Float32)
        barrier()

        # 5. The chunk's winner enters one device-wide maximum. The last chunk
        # writes the token and resets the state for the next replay. With TOP2,
        # `out` gets the chunk's two best rows, and `key` their values and the
        # sum of exp(value - best) over its rescored rows.
        if wave == 0:
            each, rows = lds[VAL + lane], lds[IDX + lane].bitcast(fx.Int32)
            v, i = best_of_wave(each, rows, (16, 8, 4, 2, 1))
            if const_expr(TOP2):
                rest = (rows == i).select(fx.Float32(NEG_INF), each)
                v2, i2 = best_of_wave(rest, rows, (16, 8, 4, 2, 1))
                mass = exp2((each - v) * fx.Float32(math.log2(math.e)))
                for off in (16, 8, 4, 2, 1):
                    mass = mass + mass.shuffle_xor(off, 32)
                if lane == 0:
                    stats = fx.get_iter(fx.rocdl.make_buffer_tensor(key))
                    _store(stats, chunk * 3, v, fx.Float32)
                    _store(stats, chunk * 3 + 1, v2, fx.Float32)
                    _store(stats, chunk * 3 + 2, mass, fx.Float32)
                    _store(op, chunk * 2, i, fx.Int32)
                    _store(op, chunk * 2 + 1, i2, fx.Int32)
            else:
                if lane == 0:
                    b = v.bitcast(fx.Int32)
                    order = (b < 0).select(b ^ -1, b ^ -(2**31))
                    low = fx.Int64(0xFFFFFFFF)
                    k64 = ((fx.Int64(order) & low) << 32) | (fx.Int64(i ^ -1) & low)
                    rmw(llvm.AtomicBinOp.umax, fx.get_iter(key), k64)
                    old = fx.Int32(
                        rmw(llvm.AtomicBinOp.add, fx.get_iter(count), fx.Int32(1))
                    )
                    if old == CHUNKS - 1:
                        won = fx.Int64(
                            rmw(llvm.AtomicBinOp.xchg, fx.get_iter(key), fx.Int64(0))
                        )
                        rmw(llvm.AtomicBinOp.xchg, fx.get_iter(count), fx.Int32(0))
                        r = fx.Int32(won & low) ^ -1
                        _store(op, 0, _load_elem(tp, r * 2, fx.Int32), fx.Int32)
                        _store(op, 1, fx.Int32(0), fx.Int32)

    @flyc.jit
    def run(
        x: fx.Tensor,
        dims: fx.Tensor,
        codes: fx.Tensor,
        scale: fx.Tensor,
        w_q: fx.Tensor,
        w_s: fx.Tensor,
        w_zp: fx.Tensor,
        vocab: fx.Tensor,
        key: fx.Tensor,
        count: fx.Tensor,
        out: fx.Tensor,
        stream: fx.Stream,
    ):
        shortlist(x, dims, codes, scale, w_q, w_s, w_zp, vocab, key, count, out).launch(
            grid=(CHUNKS,), block=(32 * WAVES,), stream=stream
        )

    return functools.partial(_run_compiled, run)


def attach(
    layer: torch.nn.Module,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    w_zp: torch.Tensor | None,
) -> None:
    """Register the shortlist of a supported head as buffers of `layer`.

    `refresh_quantized_lm_heads` copies buffers in place, so a weight reload
    updates the shortlist that captured graphs read.
    """
    if (
        (w_q.shape[0], w_q.shape[1] * 2) != SHAPE
        or w_zp is None
        or w_s.dtype != torch.bfloat16
        or not (w_s.is_contiguous() and w_zp.is_contiguous())
    ):
        return
    columns, codes, scales = build_codes(w_q, w_s, w_zp)
    tensors = {
        "columns": columns,
        "codes": codes,
        "scales": scales,
        "key": torch.zeros(1, dtype=torch.int64, device=w_q.device),
        "count": torch.zeros(1, dtype=torch.int32, device=w_q.device),
    }
    for name, tensor in tensors.items():
        layer.register_buffer(f"shortlist_{name}", tensor, persistent=False)
    logger.info_once(
        "gfx1151 draft shortlist: %d of %d columns in two bits, %.1f MiB",
        COLUMNS,
        SHAPE[1],
        (codes.nbytes + scales.nbytes) / 2**20,
    )


def _launch(
    layer: torch.nn.Module,
    x: torch.Tensor,
    vocab_ids: torch.Tensor,
    key: torch.Tensor,
    out: torch.Tensor,
    top2: bool,
) -> None:
    w_q, w_s, w_zp = layer.quant_method.kernel._get_weight_params(layer)
    # The rows of w_q may be padded, so pass the storage they live in.
    stride = w_q.stride(0) // 4
    rows = torch.empty(0, dtype=torch.int32, device=w_q.device).set_(
        w_q.untyped_storage(), w_q.storage_offset() // 4, (stride * SHAPE[0],)
    )
    _build(*SHAPE, COLUMNS, UNROLL, stride, top2)(
        x.contiguous().view(-1),
        layer.shortlist_columns,
        layer.shortlist_codes.view(-1),
        layer.shortlist_scales.view(torch.int32),
        rows,
        w_s.view(-1),
        w_zp.view(-1),
        vocab_ids.view(torch.int32),
        key,
        layer.shortlist_count,
        out,
        torch.cuda.current_stream(),
    )


def _supports(layer: torch.nn.Module, x: torch.Tensor) -> bool:
    return (
        getattr(layer, "shortlist_codes", None) is not None
        and x.shape == (1, SHAPE[1])
        and x.dtype == torch.bfloat16
    )


def greedy_ids(
    layer: torch.nn.Module, x: torch.Tensor, vocab_ids: torch.Tensor
) -> torch.Tensor | None:
    """`vocab_ids` of the best row for one hidden state [1, K], or None when the
    head has no shortlist or `x` is another shape."""
    if not _supports(layer, x):
        return None
    out = torch.empty(1, dtype=torch.int64, device=x.device)
    _launch(layer, x, vocab_ids, layer.shortlist_key, out.view(torch.int32), False)
    return out


def top2_parts(
    layer: torch.nn.Module, x: torch.Tensor, vocab_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The two best rows of every chunk, as `tree4.top2_parts` returns them. The
    exp sums cover the rescored rows only."""
    if not _supports(layer, x):
        return None
    chunks = SHAPE[0] // SLOTS
    values = torch.empty((chunks, 3), dtype=torch.float32, device=x.device)
    index = torch.empty((chunks, 2), dtype=torch.int32, device=x.device)
    _launch(layer, x, vocab_ids, values.view(-1), index.view(-1), True)
    return values, index
