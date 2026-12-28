# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the MoE router and latent down projection of a decode batch in one launch.

The checkpoint stores the router in BF16, so terms two and three of its BF16x3
split are zero and the first term alone gives the same FP32 logits. Both GEMMs
keep the K order of the kernels they replace: AITER gemm_a16w32 for the router
and the hipBLASLt solution for the down projection.
"""

import functools
from typing import TYPE_CHECKING

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.kernels_common import create_llvm_ptr
from aiter.ops.flydsl.kernels.qkv_front_common import PRELOAD_HINTS
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from vllm.model_executor.layers.fused_moe.router.gate_linear import (
    rocm_bf16x3_router_gemm_dispatch_impl,
)
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
from vllm.model_executor.utils import refill_derived
from vllm.utils.torch_utils import direct_register_custom_op

if TYPE_CHECKING:
    from vllm.models.mistral.mistral5.amd.moe import MistralLatentMoE

K = 3072
GATE = 512
DOWN = 768
XCDS = 8
TILES = (GATE + DOWN) // 32 // XCDS  # 32-column tiles per XCD
CHUNKS = 6  # 128-column chunks of K per wave
AHEAD = 3  # chunks in flight
CHUNK = 32 * 256  # LDS bytes of 32 activation rows
# Other row counts reach BF16 kernels with another K order.
ROWS = range(40, 129, 8)


def has_plain_weights(moe: "MistralLatentMoE") -> bool:
    """Whether the router is BF16 in effect and the down projection plain BF16."""
    gate, down = moe.gate, moe.routed_expert_down_proj
    split = gate._bf16x3_weight
    return (
        gate.allow_rocm_bf16x3_router_gemm
        and split is not None
        and split.shape == (3, GATE, K)
        and not split[1:].any().item()
        and isinstance(down.quant_method, UnquantizedLinearMethod)
        and down.bias is None
        and down.weight.shape == (DOWN, K)
        and down.weight.dtype == torch.bfloat16
    )


def prepare(moe: "MistralLatentMoE") -> None:
    """Set moe.route_weight: the router and down weights packed for the kernel."""
    packed = None
    if has_plain_weights(moe):
        gate = moe.gate._bf16x3_weight[0]
        packed = pack_weights(gate, moe.routed_expert_down_proj.weight)
    refill_derived(moe, "route_weight", packed)


def _first(v):
    v = fx.as_ir_value(v)
    return rocdl.readfirstlane(v.type, v)


def _asm(text, *args, constraints="", result=None):
    op = llvm.InlineAsmOp(result, list(args), text, constraints, has_side_effects=True)
    return None if result is None else op.result


def pack_weights(gate, down):
    """[n / 16, k / 32, lane, 8]: each 1 KiB block is an MFMA operand in lane order."""
    w = torch.cat((gate, down)).view((GATE + DOWN) // 16, 16, K // 32, 4, 8)
    return w.permute(0, 2, 3, 1, 4).contiguous()


@functools.cache
def _gemm():
    """32 rows by 32 columns per workgroup. Each wave takes a quarter of K.

    Activation rows go through LDS. Weight blocks load straight into VGPRs.
    """

    @fx.struct
    class Smem:
        buf: fx.Array[fx.BFloat16, 2 * AHEAD * CHUNK, 16]

    @flyc.kernel(name="mistral5_route_gemm_h3072", known_block_size=[256, 1, 1])
    def kernel(
        p_x: fx.Int64,
        p_w: fx.Int64,
        p_logits: fx.Int64,
        p_latent: fx.Int64,
        m: fx.Int32,
    ):
        zero = fx.Vector.filled(4, 0.0, fx.Float32)
        buf = fx.SharedAllocator().allocate(Smem).peek().buf.ptr
        part = fx.recast_iter(fx.Float32, buf)
        tid = fx.Int32(fx.thread_idx.x)
        wid = fx.Int32(_first(tid // fx.Int32(64)))
        lane = tid % fx.Int32(64)
        ln, lg = lane % fx.Int32(16), lane // fx.Int32(16)
        base = wid * fx.Int32(AHEAD * CHUNK)
        lds = buffer_ops.get_element_ptr(
            create_llvm_ptr(fx.Int64(fx.ptrtoint(buf)), fx.AddressSpace.Shared),
            _first(fx.Int64(base)),
        )

        # Workgroups go to XCDs round robin. Each XCD owns whole weight columns.
        bid = fx.Int32(_first(fx.Int32(fx.block_idx.x)))
        nth = bid // fx.Int32(XCDS)
        tile = (bid % fx.Int32(XCDS)) * fx.Int32(TILES) + nth % fx.Int32(TILES)
        is_gate = tile < fx.Int32(GATE // 32)
        n0 = is_gate.select(tile, tile - fx.Int32(GATE // 32)) * fx.Int32(32)
        # Rows t and t + 2 of the 16-row tiles share the K order of the down GEMM.
        pair = nth // fx.Int32(TILES)
        odd = pair % fx.Int32(2)
        t0 = (pair // fx.Int32(2)) * fx.Int32(4) + odd
        a_rsrc = buffer_ops.create_buffer_resource_from_addr(
            p_x, num_records_bytes=fx.Int64(m) * (K * 2)
        )
        b_rsrc = buffer_ops.create_buffer_resource_from_addr(
            p_w + fx.Int64(tile) * (32 * K * 2), num_records_bytes=32 * K * 2
        )
        # Each activation load moves 256 bytes of four rows. The XOR avoids LDS
        # bank conflicts when a fragment reads one column group of 16 rows.
        a_off = []
        for i in range_constexpr(8):
            p = lane + fx.Int32(64 * i)
            r = p // fx.Int32(16)
            c = (p % fx.Int32(16)) ^ (r % fx.Int32(16))
            r = t0 * fx.Int32(16) + r + (r // fx.Int32(16)) * fx.Int32(16)
            a_off.append((r * fx.Int32(K) + c * fx.Int32(8)) * fx.Int32(2))
        b_off = [lane * fx.Int32(16) + fx.Int32(i * 16 * K * 2) for i in range(2)]

        def frag(chunk, row, s):
            c = (fx.Int32(s * 4) + lg) ^ (row % fx.Int32(16))
            slot = base // fx.Int32(16) + fx.Int32(chunk % AHEAD * CHUNK // 16)
            return fx.ptr_load(
                buf + fx.Int64((slot + row * fx.Int32(16) + c) * fx.Int32(8)),
                result_type=fx.Vector.make_type(8, fx.BFloat16),
            )

        def project(starts, flush):
            """One partial per `flush` chunks. Each start column covers two chunks."""
            cols = [starts[j // 2] + fx.Int32(j % 2 * 128) for j in range(CHUNKS)]
            a_col = [_first(c * fx.Int32(2)) for c in cols]
            b_col = [
                [
                    _first((c // fx.Int32(32) + fx.Int32(s)) * fx.Int32(1024))
                    for s in range(4)
                ]
                for c in cols
            ]

            def fetch(j):
                for i in range_constexpr(8):
                    _asm(
                        "s_mov_b32 m0, $0\n\t"
                        "buffer_load_dwordx4 $1, $2, $3 off"  # Offset enable
                        "en lds",
                        buffer_ops.get_element_ptr(
                            lds, static_byte_offset=j % AHEAD * CHUNK + i * 1024
                        ),
                        fx.as_ir_value(a_off[i]),
                        a_rsrc,
                        a_col[j],
                        constraints="s,v,s,s",
                    )
                return [
                    [
                        _asm(
                            "buffer_load_dwordx4 $0, $1, $2, $3 off"  # Offset enable
                            "en",
                            fx.as_ir_value(off),
                            b_rsrc,
                            b_col[j][s],
                            constraints="=v,v,s,s",
                            result=T.vec(4, T.i32),
                        )
                        for off in b_off
                    ]
                    for s in range(4)
                ]

            weights = {j: fetch(j) for j in range(AHEAD)}
            accs, done = [zero] * 4, []
            for j in range_constexpr(CHUNKS):
                younger = min(CHUNKS, j + AHEAD) - 1 - j
                _asm(f"s_waitcnt vmcnt({younger * 16})")
                rocdl.sched_barrier(0)
                a = [
                    [frag(j, fx.Int32(16 * i) + ln, s) for i in range(2)]
                    for s in range(4)
                ]
                b = weights.pop(j)
                if const_expr(j + AHEAD < CHUNKS):
                    _asm("s_waitcnt lgkmcnt(0)")
                    weights[j + AHEAD] = fetch(j + AHEAD)
                rocdl.sched_barrier(0)
                for s in range_constexpr(4):
                    for i in range_constexpr(4):
                        w = llvm.bitcast(T.bf16x8, b[s][i % 2])
                        accs[i] = rocdl.mfma_f32_16x16x32_bf16(
                            T.f32x4,
                            [w, a[s][i // 2], fx.as_ir_value(accs[i]), 0, 0, 0],
                        )
                rocdl.sched_barrier(0)
                if const_expr((j + 1) % flush == 0):
                    done.append(accs)
                    accs = [zero] * 4
            gpu.barrier()
            return done

        def at(q, i):
            return part + (q * fx.Int32(1024) + i * fx.Int32(256) + lane * fx.Int32(4))

        def reduce(done, count):
            """Add the partials in K order. Each wave finishes one 16x16 tile."""
            for j in range_constexpr(len(done)):
                q = wid * fx.Int32(len(done)) + fx.Int32(j)
                for i in range_constexpr(4):
                    fx.ptr_store(done[j][i], at(q, fx.Int32(i)))
            gpu.barrier()
            total = None
            for q in range_constexpr(count):
                v = fx.ptr_load(
                    at(fx.Int32(q), wid),
                    result_type=fx.Vector.make_type(4, fx.Float32),
                )
                total = v if const_expr(q == 0) else total + v
            return total

        row = (t0 + (wid // fx.Int32(2)) * fx.Int32(2)) * fx.Int32(16) + ln
        col = n0 + (wid % fx.Int32(2)) * fx.Int32(16) + lg * fx.Int32(4)
        if is_gate:
            # AITER gemm_a16w32: twelve partials of 256 columns.
            starts = [wid * fx.Int32(768) + fx.Int32(256 * i) for i in range(3)]
            out = reduce(project(starts, 2), 12)
            rsrc = buffer_ops.create_buffer_resource_from_addr(
                p_logits, num_records_bytes=fx.Int64(m) * (GATE * 4)
            )
            buffer_ops.buffer_store(out, rsrc, row * fx.Int32(GATE) + col)
        else:
            # hipBLASLt: K units of 1024 from unit `odd`, a quarter of each per wave.
            starts = [
                ((odd + fx.Int32(i)) % fx.Int32(3)) * fx.Int32(1024)
                + wid * fx.Int32(256)
                for i in range(3)
            ]
            out = reduce(project(starts, CHUNKS), 4).to(fx.BFloat16)
            rsrc = buffer_ops.create_buffer_resource_from_addr(
                p_latent, num_records_bytes=fx.Int64(m) * (DOWN * 2)
            )
            buffer_ops.buffer_store(out, rsrc, row * fx.Int32(DOWN) + col)

    @flyc.jit
    def launch(
        p_x: fx.Int64,
        p_w: fx.Int64,
        p_logits: fx.Int64,
        p_latent: fx.Int64,
        m: fx.Int32,
        groups: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(p_x, p_w, p_logits, p_latent, m).launch(
            grid=(groups, 1, 1), block=(256, 1, 1), stream=stream
        )

    launch.compile_hints = PRELOAD_HINTS
    return launch


def _route_gemm(x: torch.Tensor, packed: torch.Tensor):
    """(FP32 logits, BF16 latent) of `x` for the weights of pack_weights."""
    m = x.shape[0]
    tiles = -(-m // 16)
    pairs = tiles // 4 * 2 + min(tiles % 4, 2)
    logits = x.new_empty((m, GATE), dtype=torch.float32)
    latent = x.new_empty((m, DOWN))
    _run_compiled(
        _gemm(),
        *(fx.Int64(t.data_ptr()) for t in (x, packed, logits, latent)),
        fx.Int32(m),
        fx.Int32(pairs * XCDS * TILES),
        fx.Stream(torch.cuda.current_stream(x.device)),
    )
    return logits, latent


def _project(
    x: torch.Tensor,
    packed: torch.Tensor,
    gate: torch.Tensor,
    split: torch.Tensor,
    down: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.shape[0] not in ROWS or x.dtype != torch.bfloat16 or not x.is_contiguous():
        return (
            rocm_bf16x3_router_gemm_dispatch_impl(x, gate, split),
            rocm_unquantized_gemm_impl(x, down),
        )
    return _route_gemm(x, packed)


direct_register_custom_op(
    op_name="mistral5_route_gemm",
    op_func=_project,
    fake_impl=lambda x, packed, gate, split, down: (
        x.new_empty((x.shape[0], gate.shape[0]), dtype=torch.float32),
        x.new_empty((x.shape[0], down.shape[0])),
    ),
)


def route_gemm(
    moe: "MistralLatentMoE", x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """(FP32 router logits, BF16 latent) of `x`; needs moe.route_weight."""
    return torch.ops.vllm.mistral5_route_gemm(
        x,
        moe.route_weight,
        moe.gate.weight,
        moe.gate._bf16x3_weight,
        moe.routed_expert_down_proj.weight,
    )
