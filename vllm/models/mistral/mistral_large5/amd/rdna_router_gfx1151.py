# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nano's 512-expert router at 1-4 rows on gfx1151, reading BF16 weights.

The FP32 router weights are widened BF16, so a BF16 copy holds the same values in half
the bytes. The FP32 path runs hipBLASLt, one launch for a row and two for 2-4 rows. Its
kernels compute each logit as a single chain of FP32 multiply-adds over ascending K,
which starts at K = 128 * (expert // 16 % 16) and wraps around. `pack_router` stores the
copy in that order and the kernel here runs the same chain, so logits match bit for bit.

The copy is [64 groups of 8 experts, 96 steps, 8 experts, 32 K]. A step of a group is
512 contiguous bytes. Each wave serves one group: lane 4 * e + r computes row r of
expert e, and the four lanes of an expert each load a quarter of its 32 weights and
share them by DPP. The activations come from LDS, whose reads do not wait for the
weight loads in flight.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import math as fmath

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from .rdna_mxfp4_flydsl import _HI16_MASK, _raw_load_v4i32, _store

EXPERTS, HIDDEN, MAX_ROWS = 512, 3072, 4
_GROUPS, _STEPS = EXPERTS // 8, HIDDEN // 32


def _order(device: torch.device) -> torch.Tensor:
    """K indices of each expert's chain, [EXPERTS, HIDDEN]."""
    start = torch.arange(EXPERTS, device=device) // 16 % 16 * 128
    return (start[:, None] + torch.arange(HIDDEN, device=device)) % HIDDEN


def pack_router(weight: torch.Tensor) -> torch.Tensor | None:
    """BF16 copy of an FP32 router weight, or None if BF16 cannot hold it."""
    copy = weight.to(torch.bfloat16)
    if not torch.equal(copy.float().view(torch.int32), weight.view(torch.int32)):
        return None
    chains = copy.gather(1, _order(weight.device)).view(_GROUPS, 8, _STEPS, 32)
    return chains.transpose(1, 2).contiguous()


def _share_quad(x, src: int):
    """The value lane `src` of each group of four lanes holds."""
    i32, i1 = (ir.IntegerType.get_signless(bits) for bits in (32, 1))
    x = fx.Int32(x).ir_value()
    imm = [
        llvm.mlir_constant(ir.IntegerAttr.get(t, v))
        for t, v in ((i32, src * 0x55), (i32, 15), (i32, 15), (i1, 1))
    ]
    return fx.Int32(
        llvm.call_intrinsic(i32, "llvm.amdgcn.update.dpp.i32", [x, x, *imm], [], [])
    )


@functools.cache
def _build(rows: int, waves: int = 4, buffers: int = 3, unroll: int = 4, aux: int = 6):
    """`buffers` chunks of `unroll` steps are in flight in each wave.

    `aux` 6 (slc | dlc) streams the weights past the MALL.
    """
    THREADS, CHUNKS = waves * 32, _STEPS // unroll
    assert _GROUPS % waves == 0 and CHUNKS % buffers == 0
    # Rows start four banks apart, as the lanes of an expert read one K of each row.
    X_ROW_DW = HIDDEN // 2 + 4

    @flyc.kernel
    def ml5_router_gfx1151(x: fx.Tensor, w: fx.Tensor, out: fx.Tensor):
        xp, wp, op = [fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (x, w, out)]
        lds = fx.SharedAllocator().allocate(fx.Array[fx.Int32, rows * X_ROW_DW, 16])
        x_lds = lds.peek().ptr
        v4i32 = fx.Vector.make_type(4, fx.Int32)

        tid = fx.thread_idx.x
        lane = tid % 32
        quad = lane % 4
        group = fx.block_idx.x * waves + tid // 32
        row = fx.min(quad, fx.Int32(rows - 1))
        w_base = group * (_STEPS * 512) + lane * 16
        first = group // 2 % 16 * 4

        for cid in range(tid, rows * (HIDDEN // 8), THREADS):
            r, c = cid // (HIDDEN // 8), cid % (HIDDEN // 8)
            v = _raw_load_v4i32(xp, r * (HIDDEN * 2) + c * 16)
            fx.ptr_store(v, x_lds + (r * X_ROW_DW + c * 4))

        chunk = [fx.make_rmem_tensor(4 * unroll, fx.Int32) for _ in range(buffers)]
        acc = fx.make_rmem_tensor(1, fx.Float32)
        acc[0] = fx.Float32(0.0)

        def load_chunk(buf, index):
            for s in range_constexpr(unroll):
                v = _raw_load_v4i32(wp, w_base + index * (unroll * 512), s * 512, aux)
                for j in range_constexpr(4):
                    buf[4 * s + j] = v[j]

        def add_chunk(buf, index):
            xs = []
            for s in range_constexpr(unroll):
                step = first + index * unroll + s
                step = (step >= _STEPS).select(step - _STEPS, step)
                at = row * X_ROW_DW + step * 16
                xs.append(
                    [
                        fx.ptr_load(x_lds + (at + 4 * q), result_type=v4i32)
                        for q in range_constexpr(4)
                    ]
                )
            total = acc[0]
            for s in range_constexpr(unroll):
                for q in range_constexpr(4):
                    for j in range_constexpr(4):
                        a, b = xs[s][q][j], _share_quad(buf[4 * s + j], q)
                        for part in range_constexpr(2):
                            if const_expr(part == 0):
                                lhs, rhs = a << 16, b << 16
                            else:
                                lhs, rhs = a & _HI16_MASK, b & _HI16_MASK
                            total = fx.Float32(
                                fmath.fma(
                                    lhs.bitcast(fx.Float32).ir_value(),
                                    rhs.bitcast(fx.Float32).ir_value(),
                                    total.ir_value(),
                                )
                            )
            acc[0] = total

        for b in range_constexpr(buffers):
            load_chunk(chunk[b], fx.Int32(b))
        fx.barrier(
            address_spaces=ir.ArrayAttr.get(
                [ir.Attribute.parse("#gpu.address_space<workgroup>")]
            ),
            scope=gpu.BarrierScope.Workgroup,
        )
        for turn in range(CHUNKS // buffers - 1):
            for b in range_constexpr(buffers):
                add_chunk(chunk[b], turn * buffers + b)
                load_chunk(chunk[b], (turn + 1) * buffers + b)
        for b in range_constexpr(buffers):
            add_chunk(chunk[b], fx.Int32(CHUNKS - buffers + b))

        if quad < rows:
            _store(op, quad * EXPERTS + group * 8 + lane // 4, acc[0], fx.Float32)

    @flyc.jit
    def run(x: fx.Tensor, w: fx.Tensor, out: fx.Tensor, stream: fx.Stream):
        ml5_router_gfx1151(x, w, out).launch(
            grid=(_GROUPS // waves,), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, run)


def router_logits(x: torch.Tensor, packed: torch.Tensor) -> torch.Tensor:
    """`x @ weight.T` in FP32 for 1-4 BF16 rows and a `pack_router` copy."""
    out = x.new_empty((x.shape[0], EXPERTS), dtype=torch.float32)
    _build(x.shape[0])(
        x.contiguous().view(-1).view(torch.int32),
        packed.view(-1).view(torch.int32),
        out.view(-1),
        torch.cuda.current_stream(),
    )
    return out


def twin(x: torch.Tensor, packed: torch.Tensor) -> torch.Tensor | None:
    """`router_logits` for the batches it covers."""
    if 1 <= x.shape[0] <= MAX_ROWS and x.dtype == torch.bfloat16:
        return router_logits(x, packed)
    return None
