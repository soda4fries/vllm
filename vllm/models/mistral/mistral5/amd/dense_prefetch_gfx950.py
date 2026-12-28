# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dense GEMMs for 33 to 128 rows on gfx950, bit-identical to the kernels they replace.

`C[m, n] = A[m, k] @ B[n, k]^T`. At these row counts time goes to moving
operands from L2 into each compute unit, about `(tile_m + tile_n) * k` bytes.
The tiles below give each of the 256 compute units one nearly square workgroup,
fetch the workgroup's activations ahead of the K loop and keep only a few K
chunks of the weight in flight.

Every output keeps the summation order of the incumbent:

* `_ascending`: one FP32 accumulator over ascending K, as AITER's unsplit
  kernels and the hipBLASLt solution for the GDP output and latent up
  projections do. BF16, MXFP8, and MXFP8 with the fused ReLU2 output.
* `_quarters`: hipBLASLt's order for the 3072-wide latent down and indexer
  projections. Four partials each take a 256-wide quarter of every 1024-wide K
  unit and are added in quarter order. Odd 16-row tiles start at unit 1.

The orders belong to the installed hipBLASLt and AITER tuned tables. Repeat the
exactness gate after changing either.
"""

import functools
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.models.mistral.mistral5.amd.mxfp8_relu2_bmm_gfx950 import (
    quant_words,
    relu2,
)
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import direct_register_custom_op

WAVE = 64
MAX_ROWS = 128


class Tile(NamedTuple):
    m: int
    n: int
    waves: int  # split n
    depth: int  # 256-byte K chunks of B in flight
    group: int  # chunks per workgroup barrier
    ahead: int  # chunks between an LDS read and its MFMAs


# (format, n, k): tiles for 33 to 64 and for 65 to 128 rows. None keeps the incumbent.
_ASCENDING = {
    ("bf16", 3072, 1536): (Tile(32, 32, 2, 6, 1, 1), Tile(32, 48, 3, 5, 1, 1)),
    ("bf16", 3072, 768): (None, Tile(32, 48, 3, 4, 1, 1)),
    ("mxfp8", 3072, 4096): (Tile(32, 32, 2, 4, 2, 2), Tile(32, 48, 3, 4, 4, 1)),
    ("mxfp8", 4608, 3072): (Tile(32, 48, 3, 4, 4, 2), Tile(32, 96, 3, 3, 4, 1)),
    ("relu2", 4096, 3072): (Tile(32, 32, 2, 4, 2, 2), Tile(32, 64, 4, 3, 2, 2)),
    ("relu2", 12288, 3072): (Tile(32, 96, 3, 2, 2, 1), Tile(32, 192, 4, 2, 4, 1)),
}


def _lds_ptr(addr):
    space = fx.PointerType.get(T.i8, fx.AddressSpace.Shared)
    return fx.to_llvm_ptr(fx.inttoptr(space, fx.Int64(addr)))


def _read16(addr):
    return fx.Vector(llvm.load(T.vec(4, T.i32), _lds_ptr(addr), alignment=16))


def _uniform(value):
    return fx.Int32(fx.rocdl.readfirstlane(T.i32, value))


class _Copies:
    """Global to LDS copies of 16 bytes per lane, with a mark each to wait on.

    They retire in issue order, so waiting for a tag also waits for every copy
    issued before it.
    """

    def __init__(self):
        self.tags = []

    def issue(self, rsrc, dst, voffset, soffset, tag, nt=False):

        policy = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 2 if nt else 0)
        _rocdl_ops.raw_ptr_buffer_load_async_lds(
            rsrc,
            _lds_ptr(_uniform(dst)),
            fx.Int32(16).ir_value(),
            voffset.ir_value(),
            _uniform(soffset).ir_value(),
            fx.Int32(0).ir_value(),
            aux=policy,
        )
        fx.rocdl.asyncmark()
        self.tags.append(tag)

    def wait(self, wanted):

        last = max(i for i, tag in enumerate(self.tags) if tag in wanted)
        fx.rocdl.wait_asyncmark(len(self.tags) - 1 - last)


# LDS panels hold 256-byte row chunks. Rows are XOR-swizzled so that the 16 rows
# one MFMA fragment reads spread over the 64 banks.
def _swizzle(row, column):
    return row * 16 + (column ^ (row % 4 * 4))


@functools.cache
def _ascending(fmt: str, n: int, k: int, tile: Tile):
    mx, act = fmt != "bf16", fmt == "relu2"
    tm, tn, waves, depth, group, ahead = tile
    row_bytes = k if mx else 2 * k
    steps = 2 if mx else 4  # MFMA K steps per chunk
    chunks, copies = row_bytes // 256, tm // 4  # wave copies per chunk of A
    mf, nf = tm // 16, tn // waves // 16
    wave_n = tn // waves
    blocks = n // tn
    # Copies each wave must finish before A chunk j is complete.
    need = [-(-(j + 1) * copies // waves) for j in range(chunks)]
    # After A: 128-byte rows of E8M0 scales for A then B, or the ring of B chunks.
    scale_a, scale_b = (tm // 8, tn // 8) if mx else (0, 0)
    ring = 0 if mx else tn * 256
    extra = tm * row_bytes
    out_row = tn + 8
    lds = extra + (scale_a + scale_b) * 1024 + depth * ring
    assert lds <= 163840 and blocks % 8 == 0 and k <= 4096
    assert mx or (tn // 4 % waves == 0 and depth >= 2 * group)
    assert not act or tm * tn // 32 <= WAVE * waves

    @fx.struct
    class Smem:
        data: fx.Array[fx.Uint8, lds, 16]

    @flyc.kernel(
        name=f"mistral5_dense_{fmt}_n{n}_k{k}_" + "_".join(map(str, tile)),
        known_block_size=[WAVE * waves, 1, 1],
    )
    def kernel(
        p_out: fx.Int64,
        p_a: fx.Int64,
        p_b: fx.Int64,
        p_scale_a: fx.Int64,
        p_scale_b: fx.Int64,
        p_scale_out: fx.Int64,
        m: fx.Int32,
        m_tiles: fx.Int32,
    ):
        base = fx.Int32(
            fx.ptrtoint(fx.SharedAllocator().allocate(Smem).peek().data.ptr)
        )
        tid = fx.Int32(fx.thread_idx.x)
        wave = _uniform(tid // WAVE)
        lane = tid % WAVE
        lane16, quad = lane % 16, lane // 16
        # Each XCD (block % 8) owns a run of N blocks; an N block's M tiles are
        # neighbours, so they share its weight in L2.
        block = fx.block_idx.x
        t = block % 8 * (m_tiles * blocks // 8) + block // 8
        m0 = _uniform(t % m_tiles * tm)
        n0 = _uniform(t // m_tiles * tn)
        first = n0 + wave * wave_n
        rsrc = buffer_ops.create_buffer_resource_from_addr
        a_rsrc = rsrc(p_a, num_records_bytes=m * row_bytes)
        b_rsrc = rsrc(p_b, num_records_bytes=n * row_bytes)
        dma = _Copies()
        lane_offset = quad * row_bytes + (lane16 ^ (quad * 4)) * 16

        def fetch_a():
            for p in range_constexpr(need[-1]):
                i = wave + p * waves
                if const_expr((p + 1) * waves > chunks * copies):
                    i = (i < chunks * copies).select(i, fx.Int32(chunks * copies - 1))
                source = (m0 + i % copies * 4) * row_bytes + i // copies * 256
                dma.issue(a_rsrc, base + i * 1024, lane_offset, source, ("a", p))

        def fetch_scales():
            """Rows of 128 bytes; 16-byte columns are XORed with row // 2."""
            row8 = lane // 8
            pitch = k // 32
            offsets = [
                row8 * pitch + ((lane % 8) ^ (odd * 4 + row8 // 2)) * 16
                for odd in range(2)
            ]
            for ptr, rows, row0, count, dst in (
                (p_scale_a, m, m0, scale_a, 0),
                (p_scale_b, fx.Int32(n), n0, scale_b, scale_a),
            ):
                scales = rsrc(ptr, num_records_bytes=rows * pitch)
                for p in range_constexpr(-(-count // waves)):
                    q = wave + p * waves
                    q = (q < count).select(q, fx.Int32(count - 1))
                    dma.issue(
                        scales,
                        base + extra + (dst + q) * 1024,
                        (q % 2 == 0).select(offsets[0], offsets[1]),
                        (row0 + q * 8) * pitch,
                        "scales",
                    )

        frag_b = []  # [K step][N fragment], in registers

        def fetch_b(j):
            if const_expr(mx):
                # AITER's (16, 16) shuffle: 16 rows x 128 K are 2 KiB in a row.
                for s in range_constexpr(j * steps, (j + 1) * steps):
                    frag_b.append(
                        [
                            [
                                fx.Vector(
                                    buffer_ops.buffer_load(
                                        b_rsrc,
                                        (first + f * 16) * (k // 4)
                                        + quad * 64
                                        + lane16 * 4,
                                        vec_width=4,
                                        dtype=fx.Int32,
                                        cache_modifier=2,
                                        soffset_bytes=s * 2048 + half * 1024,
                                    )
                                )
                                for half in range_constexpr(2)
                            ]
                            for f in range_constexpr(nf)
                        ]
                    )
                return
            for p in range_constexpr(tn // 4 // waves):
                q = wave + p * waves
                dma.issue(
                    b_rsrc,
                    base + extra + j % depth * ring + q * 1024,
                    lane_offset,
                    (n0 + q * 4) * row_bytes + j * 256,
                    ("b", j),
                    nt=True,
                )

        for j in range_constexpr(depth):
            fetch_b(j)
        rocdl.sched_barrier(0)
        if const_expr(mx):
            fetch_scales()
        fetch_a()
        rocdl.sched_barrier(0)

        def read(offset):
            return _read16(base + offset)

        def scale_words(row, j):
            """Four K steps of scales for one fragment; byte `quad` is this lane's."""
            row = row + lane16
            return read(extra + row * 128 + (j ^ (row // 2 % 8)) * 16)

        scales = {}  # by four K steps

        def load_chunk(j):
            """Read chunk j's fragments once every wave's copies of it landed."""
            if const_expr(j % group == 0):
                last = min(j + group, chunks) - 1
                tags = {("b", c) for c in range(last + 1)}
                dma.wait({"scales", *tags, *(("a", p) for p in range(need[last]))})
                if const_expr(not mx and j):
                    # Past the barrier no wave still reads the chunks before j.
                    rocdl.s_waitcnt(lgkmcnt=0)
                llvm.inline_asm(
                    None, [], "s_barrier", "~{memory}", has_side_effects=True
                )
            frags = []
            for s in range_constexpr(steps):
                columns = (s * 8 + quad, s * 8 + 4 + quad) if mx else (s * 4 + quad,)
                frags.append(
                    [
                        [
                            read(
                                j * copies * 1024
                                + _swizzle(f * 16 + lane16, column) * 16
                            )
                            for column in columns
                        ]
                        for f in range_constexpr(mf)
                    ]
                )
                if const_expr(not mx):
                    at = extra + j % depth * ring
                    frag_b.append(
                        [
                            [
                                read(
                                    at
                                    + _swizzle(
                                        wave * wave_n + f * 16 + lane16, s * 4 + quad
                                    )
                                    * 16
                                )
                            ]
                            for f in range_constexpr(nf)
                        ]
                    )
            if const_expr(mx and j % 2 == 0):
                scales[j // 2] = (
                    [scale_words(f * 16, j // 2) for f in range_constexpr(mf)],
                    [
                        scale_words(tm + wave * wave_n + f * 16, j // 2)
                        for f in range_constexpr(nf)
                    ],
                )
            rocdl.sched_barrier(0)
            if const_expr(mx and j + depth < chunks):
                fetch_b(j + depth)
            elif const_expr(not mx and j and j % group == 0):
                for c in range_constexpr(j - group + depth, min(j + depth, chunks)):
                    fetch_b(c)
            rocdl.sched_barrier(0)
            return frags

        acc = [[Vec.filled(4, 0.0, fx.Float32) for _ in range(nf)] for _ in range(mf)]

        def multiply(ks, frag_a):
            def join(parts):
                if const_expr(mx):
                    return parts[0].shuffle(parts[1], list(range(8)))
                return parts[0].bitcast(fx.BFloat16)

            a, b = ([join(p) for p in side] for side in (frag_a, frag_b[ks]))
            if const_expr(mx):
                sa, sb = (
                    [fx.Int32(w[ks % 4]).shrui(quad * 8) for w in side]
                    for side in scales[ks // 4]
                )
            for x in range_constexpr(mf):
                for y in range_constexpr(nf):
                    if const_expr(mx):
                        total = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                            T.f32x4, [b[y], a[x], acc[x][y], 0, 0, 0, sb[y], 0, sa[x]]
                        )
                    else:
                        total = rocdl.mfma_f32_16x16x32_bf16(
                            T.f32x4, [b[y], a[x], acc[x][y], 0, 0, 0]
                        )
                    acc[x][y] = Vec(total)

        frags = [load_chunk(j) for j in range_constexpr(ahead)]
        for j in range_constexpr(chunks):
            if const_expr(j + ahead < chunks):
                frags.append(load_chunk(j + ahead))
            for s in range_constexpr(steps):
                multiply(j * steps + s, frags[j][s])
            rocdl.sched_barrier(0)

        if const_expr(not act):
            out = rsrc(p_out, num_records_bytes=m * (n * 2))
            for x in range_constexpr(mf):
                row = m0 + (x * 16 + lane16)
                for y in range_constexpr(nf):
                    buffer_ops.buffer_store(
                        acc[x][y].to(fx.BFloat16).bitcast(fx.Int32),
                        out,
                        row * (n // 2) + (first + (y * 16 + quad * 4)) // 2,
                        mask=row < m,
                    )
            return

        # Stage the activated tile so one thread sees each 32-column group.
        fx.gpu.barrier()
        for x in range_constexpr(mf):
            for y in range_constexpr(nf):
                at = (x * 16 + lane16) * out_row + wave * wave_n + y * 16 + quad * 4
                llvm.store(
                    relu2(acc[x][y]).to(fx.BFloat16).bitcast(fx.Int32).ir_value(),
                    _lds_ptr(base + at * 2),
                    alignment=8,
                )
        fx.gpu.barrier()
        groups = tn // 32
        codes_out = rsrc(p_out, num_records_bytes=m * n)
        scale_out = rsrc(p_scale_out, num_records_bytes=m * (n // 32))
        row, g = tid // groups, tid % groups
        if (row < tm) & (m0 + row < m):
            words = []
            for q in range_constexpr(4):
                v = _read16(base + (row * out_row + g * 32 + q * 8) * 2)
                words += [v[i] for i in range_constexpr(4)]
            codes, scale = quant_words(words)
            for h in range_constexpr(2):
                buffer_ops.buffer_store(
                    Vec.from_elements(codes[h * 4 : h * 4 + 4], fx.Int32),
                    codes_out,
                    (m0 + row) * (n // 4) + (n0 + g * 32 + h * 16) // 4,
                )
            buffer_ops.buffer_store(
                fx.Uint8(scale), scale_out, (m0 + row) * (n // 32) + n0 // 32 + g
            )

    @flyc.jit
    def launch(
        p_out: fx.Int64,
        p_a: fx.Int64,
        p_b: fx.Int64,
        p_scale_a: fx.Int64,
        p_scale_b: fx.Int64,
        p_scale_out: fx.Int64,
        m: fx.Int32,
        m_tiles: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(p_out, p_a, p_b, p_scale_a, p_scale_b, p_scale_out, m, m_tiles).launch(
            grid=(m_tiles * blocks, 1, 1), block=(WAVE * waves, 1, 1), stream=stream
        )

    return launch


@functools.cache
def _quarters(n: int, tn: int):
    """One 16-row tile per workgroup; each of its four waves owns one quarter of K."""
    row_bytes = 3072 * 2
    units, chunks = 3, 6  # K units; 256-byte chunks per row and wave
    depth = 3  # chunks in flight
    nf = tn // 16
    blocks = -(-n // tn)
    chunk_a, chunk_b = 16 * 256, tn * 256
    wave_lds = depth * (chunk_a + chunk_b)
    assert 4 * wave_lds <= 163840

    @fx.struct
    class Smem:
        data: fx.Array[fx.Uint8, 4 * wave_lds, 16]

    @flyc.kernel(
        name=f"mistral5_dense_quarters_n{n}_t16x{tn}", known_block_size=[4 * WAVE, 1, 1]
    )
    def kernel(
        p_out: fx.Int64,
        p_a: fx.Int64,
        p_b: fx.Int64,
        m: fx.Int32,
        m_tiles: fx.Int32,
    ):
        shared = fx.Int32(
            fx.ptrtoint(fx.SharedAllocator().allocate(Smem).peek().data.ptr)
        )
        tid = fx.Int32(fx.thread_idx.x)
        wave = _uniform(tid // WAVE)
        base = shared + wave * wave_lds
        lane = tid % WAVE
        lane16, quad = lane % 16, lane // 16
        t = fx.block_idx.x
        if const_expr(blocks % 8 == 0):
            t = t % 8 * (m_tiles * blocks // 8) + t // 8
        tile = _uniform(t % m_tiles)
        m0, n0 = tile * 16, _uniform(t // m_tiles * tn)
        rsrc = buffer_ops.create_buffer_resource_from_addr
        a_rsrc = rsrc(p_a, num_records_bytes=m * row_bytes)
        b_rsrc = rsrc(p_b, num_records_bytes=n * row_bytes)
        lane_offset = quad * row_bytes + (lane16 ^ (quad * 4)) * 16
        quarter = [
            _uniform((tile % 2 + d) % units * 2048 + wave * 512)
            for d in range_constexpr(units)
        ]
        dma = _Copies()

        def fetch(j):
            """Copy K chunk j of the tile's B then A rows into its ring slot."""
            slot = base + j % depth * (chunk_a + chunk_b)
            k_offset = quarter[j // 2] + j % 2 * 256
            for source, row0, rows, dst in (
                (b_rsrc, n0, tn, slot + chunk_a),
                (a_rsrc, m0, 16, slot),
            ):
                for q in range_constexpr(rows // 4):
                    offset = (row0 + q * 4) * row_bytes + k_offset
                    dma.issue(source, dst + q * 1024, lane_offset, offset, j)

        for j in range_constexpr(depth):
            fetch(j)
        rocdl.sched_barrier(0)

        def load_chunk(j):
            dma.wait({j})
            slot = base + j % depth * (chunk_a + chunk_b)

            def read(at, row, s):
                return _read16(at + _swizzle(row, s * 4 + quad) * 16).bitcast(
                    fx.BFloat16
                )

            frags = [
                (
                    read(slot, lane16, s),
                    [
                        read(slot + chunk_a, f * 16 + lane16, s)
                        for f in range_constexpr(nf)
                    ],
                )
                for s in range_constexpr(4)
            ]
            rocdl.sched_barrier(0)
            return frags

        acc = [Vec.filled(4, 0.0, fx.Float32) for _ in range(nf)]
        following = load_chunk(0)
        for j in range_constexpr(chunks):
            frags = following
            for s in range_constexpr(4):
                if const_expr(s == 2 and j + 1 < chunks):
                    rocdl.sched_barrier(0)
                    following = load_chunk(j + 1)
                    if const_expr(j + depth < chunks):
                        # Chunk j is in registers; its ring slot can be refilled.
                        rocdl.s_waitcnt(lgkmcnt=0)
                        fetch(j + depth)
                    rocdl.sched_barrier(0)
                a, b = frags[s]
                for f in range_constexpr(nf):
                    acc[f] = Vec(
                        rocdl.mfma_f32_16x16x32_bf16(
                            T.f32x4, [b[f], a, acc[f], 0, 0, 0]
                        )
                    )

        for f in range_constexpr(nf):
            llvm.store(
                acc[f].bitcast(fx.Int32).ir_value(),
                _lds_ptr(base + f * 1024 + lane * 16),
                alignment=16,
            )
        fx.gpu.barrier()
        if tid < fx.Int32(nf * WAVE):
            parts = [
                _read16(shared + w * wave_lds + tid * 16).bitcast(fx.Float32)
                for w in range_constexpr(4)
            ]
            total = ((parts[0] + parts[1]) + parts[2]) + parts[3]
            row, column = m0 + lane16, n0 + (wave * 16 + quad * 4)
            buffer_ops.buffer_store(
                total.to(fx.BFloat16).bitcast(fx.Int32),
                rsrc(p_out, num_records_bytes=m * (n * 2)),
                row * (n // 2) + column // 2,
                mask=(row < m) & (column < n),
            )

    @flyc.jit
    def launch(
        p_out: fx.Int64,
        p_a: fx.Int64,
        p_b: fx.Int64,
        m: fx.Int32,
        m_tiles: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(p_out, p_a, p_b, m, m_tiles).launch(
            grid=(m_tiles * blocks, 1, 1), block=(4 * WAVE, 1, 1), stream=stream
        )

    return launch


def _launch(launcher, tile_m: int, x: torch.Tensor, *tensors) -> None:
    m = x.shape[0]
    _run_compiled(
        launcher,
        *(fx.Int64(0 if t is None else t.data_ptr()) for t in tensors),
        fx.Int32(m),
        fx.Int32(-(-m // tile_m)),
        fx.Stream(torch.cuda.current_stream(x.device)),
        specialization_key=x.device,
    )


def _pick(pair, m: int):
    return pair[m > 64]


def _supported(x: torch.Tensor, *others: torch.Tensor) -> bool:
    return (
        x.ndim == 2
        and 32 < x.shape[0] <= MAX_ROWS
        and x.shape[0] % 8 == 0
        and all(t.is_contiguous() and t.device == x.device for t in (x, *others))
        and num_compute_units() == 256
    )


def try_bf16(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor | None:
    """Return x @ w.T, or None if this shape keeps its kernel."""
    m, (n, k) = x.shape[0], w.shape
    if not (_supported(x, w) and x.dtype == w.dtype == torch.bfloat16):
        return None
    if tile := _pick(_ASCENDING.get(("bf16", n, k), (None, None)), m):
        launcher, tile_m = _ascending("bf16", n, k, tile), tile.m
        rest = (None, None, None)
    elif k == 3072 and n in (132, 768):
        # 16 columns leave at most one workgroup per compute unit up to 80 rows.
        tn = 16 if n == 132 or m <= 80 else 32
        launcher, tile_m, rest = _quarters(n, tn), 16, ()
    else:
        return None
    out = x.new_empty((m, n))
    _launch(launcher, tile_m, x, out, x, w, *rest)
    return out


def _mxfp8(fmt, x, w, xs, ws):
    m, (n, k) = x.shape[0], w.shape
    tile = _pick(_ASCENDING.get((fmt, n, k), (None, None)), m)
    if (
        tile is None
        or not _supported(x, w, xs, ws)
        or xs.shape != (m, k // 32)
        or ws.shape != (n, k // 32)
    ):
        return None
    act = fmt == "relu2"
    out = x.new_empty((m, n), dtype=x.dtype if act else torch.bfloat16)
    scale = x.new_empty((m, n // 32), dtype=torch.uint8) if act else None
    _launch(_ascending(fmt, n, k, tile), tile.m, x, out, x, w, xs, ws, scale)
    return (out, scale) if act else out


def try_mxfp8(
    x: torch.Tensor, w: torch.Tensor, xs: torch.Tensor, ws: torch.Tensor
) -> torch.Tensor | None:
    """Return BF16 x @ w.T of MXFP8 operands, w (16, 16) shuffled, or None."""
    return _mxfp8("mxfp8", x, w, xs, ws)


def try_mxfp8_relu2(
    x: torch.Tensor, w: torch.Tensor, xs: torch.Tensor, ws: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return MXFP8 codes and scales of the clamped ReLU2 of x @ w.T, or None."""
    return _mxfp8("relu2", x, w, xs, ws)


# The MXFP8 W2 of the 3072-wide feed-forward layers at TP1.
_W2_SHAPE = (3072, 4096)


def _mxfp8_linear(
    x: torch.Tensor, w: torch.Tensor, xs: torch.Tensor, ws: torch.Tensor
) -> torch.Tensor:
    out = try_mxfp8(x, w, xs, ws)
    if out is None:
        out = rocm_aiter_ops.gemm_a8w8_blockscale_bpreshuffle(
            x, w, xs.view(torch.float8_e8m0fnu), ws, torch.bfloat16
        )
    return out


direct_register_custom_op(
    op_name="mistral5_dense_mxfp8_linear",
    op_func=_mxfp8_linear,
    fake_impl=lambda x, w, xs, ws: x.new_empty(
        (x.shape[0], w.shape[0]), dtype=torch.bfloat16
    ),
)


def down_proj(w2: torch.nn.Module, x: QuantizedActivation) -> torch.Tensor | None:
    """W2 of a TP1 feed-forward layer on quantized input, or None if not eligible.

    `w2` must run on AiterFlyDSLMxfp8LinearKernel: its GEMM is the fallback.
    """
    if w2.tp_size != 1 or w2.bias is not None or tuple(w2.weight.shape) != _W2_SHAPE:
        return None
    return torch.ops.vllm.mistral5_dense_mxfp8_linear(
        x.data, w2.weight, x.scale, w2.weight_scale
    )
