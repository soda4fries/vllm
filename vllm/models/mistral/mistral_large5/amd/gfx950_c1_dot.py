# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""M4 BF16 GDP pair with interleaved independent wave64 reduction chains.

Preserve every dot2 and DPP operation of the deployed wvSplitK path. Use
one resource per wave for each operand. Both projections have K=3072 and
are divisible by the tile width, so all 128-bit loads are in bounds.
"""

import functools
import os

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, ptrtoint, range_constexpr, rocdl
from flydsl.expr.typing import T

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

from .flydsl_exact_bf16 import _project, _valid

logger = init_logger(__name__)

# Each source register has three independent VALU instructions between uses.
_DPP = "s_nop 1\n\t" + "\n\t".join(
    f"v_add_f32_dpp ${r}, ${r}, ${r} {op} row_mask:0xf bank_mask:0xf bound_ctrl:1"
    for op in (
        "row_shr:8",
        "row_shr:4",
        "row_shr:2",
        "row_shr:1",
        "row_bcast:15",
        "row_bcast:31",
    )
    for r in range(4)
)


def _reduce(values):
    ty = llvm.StructType.get_literal([T.f32] * 4)
    bundle = llvm.InlineAsmOp(
        ty, values, _DPP, "=v,=v,=v,=v,0,1,2,3", has_side_effects=True
    ).result
    return [llvm.extractvalue(T.f32, bundle, [i]) for i in range(4)]


def _dot(acc, a, b):
    return llvm.InlineAsmOp(
        T.f32,
        [a, b, acc],
        "v_dot2_f32_bf16 $0, $1, $2, $3",
        "=v,v,v,0",
        has_side_effects=False,
    ).result


@functools.cache
def build(n, d, tile, waves, swizzle):
    k = 3072
    block = 64 * waves
    span = tile * waves
    assert n % span == 0 and d % span == 0 and (n // span) % 8 == 0
    grid = (n + d) // span
    main = n // span

    @flyc.kernel(known_block_size=[block, 1, 1])
    def c1_dot(
        c: fx.Pointer, x: fx.Pointer, w: fx.Pointer, g: fx.Pointer, v: fx.Pointer
    ):
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % 64
        wave = fx.Int32(rocdl.readfirstlane(T.i32, (tid // 64).ir_value()))
        pid = fx.Int32(fx.block_idx.x)
        small = pid >= fx.Int32(main)
        if const_expr(swizzle):  # noqa: SIM108 - static FlyDSL branch
            big = (pid % 8) * (main // 8) + pid // 8
        else:
            big = pid
        off = small.select(pid - main, big) * span + wave * tile
        col = fx.Int32(rocdl.readfirstlane(T.i32, off.ir_value()))
        width = small.select(fx.Int32(d), fx.Int32(n))
        weights = small.select(fx.Int64(ptrtoint(v)), fx.Int64(ptrtoint(w)))
        output = small.select(fx.Int64(ptrtoint(g)), fx.Int64(ptrtoint(c)))
        xr = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(ptrtoint(x)), num_records_bytes=fx.Int64(4 * k * 2)
        )
        wr = buffer_ops.create_buffer_resource_from_addr(
            weights + fx.Int64(col) * (k * 2), num_records_bytes=fx.Int64(tile * k * 2)
        )
        cr = buffer_ops.create_buffer_resource_from_addr(
            output, num_records_bytes=fx.Int64(width) * 8
        )

        def fetch(resource, row, step, mode):
            return fx.Vector(
                buffer_ops.buffer_load(
                    resource,
                    lane * 4,
                    vec_width=4,
                    dtype=fx.Int32,
                    cache_modifier=mode,
                    soffset_bytes=row * k * 2 + step * 1024,
                )
            )

        zero = fx.Float32(0.0).ir_value()
        acc = [[zero] * 4 for _ in range_constexpr(tile)]
        a = [fetch(xr, r, 0, 0) for r in range_constexpr(4)]
        b = [fetch(wr, y, 0, 2) for y in range_constexpr(tile)]
        for step in range_constexpr(6):
            if const_expr(step < 5):
                bn = [fetch(wr, y, step + 1, 2) for y in range_constexpr(tile)]
                an = [fetch(xr, r, step + 1, 0) for r in range_constexpr(4)]
            for y in range_constexpr(tile):
                for p in range_constexpr(4):
                    for r in range_constexpr(4):
                        acc[y][r] = _dot(
                            acc[y][r], fx.as_ir_value(a[r][p]), fx.as_ir_value(b[y][p])
                        )
            if const_expr(step < 5):
                a = an
                b = bn
        rocdl.sched_barrier(0)
        for y in range_constexpr(tile):
            acc[y] = _reduce(acc[y])
        rocdl.sched_barrier(0)
        if lane == 63:
            for r in range_constexpr(4):
                for y in range_constexpr(tile):
                    value = fx.Float32(acc[y][r]).to(fx.BFloat16)
                    buffer_ops.buffer_store(value, cr, fx.Int32(r) * width + col + y)

    @flyc.jit
    def launch(
        c: fx.Pointer,
        x: fx.Pointer,
        w: fx.Pointer,
        g: fx.Pointer,
        v: fx.Pointer,
        stream: fx.Stream,
    ):
        c1_dot(c, x, w, g, v).launch(
            grid=(grid, 1, 1), block=(block, 1, 1), stream=stream
        )

    return launch


@triton.jit
def _dot4(a, b, c):
    return tl.inline_asm_elementwise(
        "v_dot2_f32_bf16 $0, $1, $2, $3",
        constraints="=v,v,v,0",
        args=[a, b, c],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _four(ptr):
    pair0, pair1 = tl.split(tl.reshape(tl.load(ptr), (64, 2, 2)))
    a, c = tl.split(pair0)
    b, d = tl.split(pair1)
    return a, b, c, d


@triton.jit
def _twin(C, X, W, G, V, N: tl.constexpr, D: tl.constexpr, ASM: tl.constexpr):
    col = tl.program_id(0)
    small = col >= N
    index = tl.where(small, col - N, (col % 8) * (N // 8) + col // 8)
    width = tl.where(small, D, N)
    weights = tl.where(small, V, W) + index * 1536
    res = tl.where(small, G, C) + index
    lane = tl.arange(0, 64)
    a = tl.full((64,), 0, tl.float32)
    b = tl.full((64,), 0, tl.float32)
    c = tl.full((64,), 0, tl.float32)
    d = tl.full((64,), 0, tl.float32)
    for step in tl.static_range(6):
        off = step * 256 + tl.arange(0, 256)
        w = _four(weights + off)
        x0 = _four(X + off)
        x1 = _four(X + 1536 + off)
        x2 = _four(X + 3072 + off)
        x3 = _four(X + 4608 + off)
        for p in tl.static_range(4):
            a = _dot4(x0[p], w[p], a)
            b = _dot4(x1[p], w[p], b)
            c = _dot4(x2[p], w[p], c)
            d = _dot4(x3[p], w[p], d)
    a, b, c, d = tl.inline_asm_elementwise(
        ASM,
        constraints="=v,=v,=v,=v,0,1,2,3",
        args=[a, b, c, d],
        dtype=(tl.float32, tl.float32, tl.float32, tl.float32),
        is_pure=False,
        pack=1,
    )
    tl.store(res + lane - 63, a, mask=lane == 63)
    tl.store(res + width + lane - 63, b, mask=lane == 63)
    tl.store(res + 2 * width + lane - 63, c, mask=lane == 63)
    tl.store(res + 3 * width + lane - 63, d, mask=lane == 63)


def twin(x, w, v):
    n, d = w.shape[0], v.shape[0]
    c = x.new_empty(4, n)
    g = x.new_empty(4, d)
    _twin[(n + d,)](
        c,
        x.view(torch.int32),
        w.view(torch.int32),
        g,
        v.view(torch.int32),
        n,
        d,
        _DPP,
        num_warps=1,
        num_stages=1,
    )
    return c, g


def project(x, w, v, config):
    if config == "triton":
        return twin(x, w, v)
    tile, waves, xcd = map(int, config.split("-"))
    return _project(build(w.shape[0], v.shape[0], tile, waves, bool(xcd)), x, w, v)


def candidate(x, w, v):
    config = os.getenv("NC_A7_DOT")
    if (
        not config
        or x.shape != (4, 3072)
        or w.shape != (18432, 3072)
        or v.shape != (96, 3072)
        or not _valid(x, w)
        or not _valid(x, v)
    ):
        return None
    if torch.cuda.is_current_stream_capturing():
        logger.info_once("A7 GDP projection M=4 config=%s", config)
    return project(x, w, v, config)
