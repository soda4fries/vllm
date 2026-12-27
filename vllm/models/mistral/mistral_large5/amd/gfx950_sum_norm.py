# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sum a token's ten routes and RMS-normalize the latent in one launch (TP1).

Bit-identical to `ml5_sum_top10_h768` followed by AITER's
`add_rmsnorm_quant_kernel<bf16, bf16, 128, 8>`: the route sum keeps its order
and BF16 rounding, and the squared norm keeps AITER's eight-element chains and
balanced lane tree. With TP > 1 a reduction sits between the two steps.
"""

import contextlib
import functools

import torch

from vllm import envs

ENABLED = envs.VLLM_ROCM_ML5_SUM_NORM or envs.VLLM_ROCM_ML5_OP7_SUM_NORM == "fly"
H = 768
TOPK = 10
_pending: list = [None, None]


@functools.cache
def _build():
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops
    from flydsl.expr import range_constexpr
    from flydsl.expr.typing import T
    from flydsl.expr.typing import Vector as Vec

    from .wide_residual_flydsl_gfx950 import (
        _aiter_wave_reduce_sum,
        _lds_ptr,
        _rcp_f32,
        _round_bf16x8,
        _rsq_f32,
        _unpack_bf16x8,
    )

    @fx.struct
    class Smem:
        wsum: fx.Array[fx.Float32, 4, 16]

    @flyc.kernel(name="ml5_sum_top10_norm_h768", known_block_size=[128, 1, 1])
    def kernel(
        p_down: fx.Int64,
        p_ids: fx.Int64,
        p_weight: fx.Int64,
        p_out: fx.Int64,
        eps: fx.Float64,
        tokens: fx.Int32,
    ):
        row = fx.block_idx.x
        tid = fx.thread_idx.x
        wave = tid // fx.Int32(64)
        lane = tid % fx.Int32(64)
        # AITER gives thread t columns [8t, 8t + 8); threads 96-127 hold zeros.
        live = tid < fx.Int32(H // 8)
        base = fx.Int32(
            fx.ptrtoint(fx.SharedAllocator().allocate(Smem).peek().wsum.ptr)
        )
        down = buffer_ops.create_buffer_resource_from_addr(
            p_down, num_records_bytes=tokens * (TOPK * H * 4)
        )
        ids = buffer_ops.create_buffer_resource_from_addr(
            p_ids, num_records_bytes=tokens * (TOPK * 4)
        )
        weight = buffer_ops.create_buffer_resource_from_addr(
            p_weight, num_records_bytes=H * 2
        )
        out = buffer_ops.create_buffer_resource_from_addr(
            p_out, num_records_bytes=tokens * (H * 2)
        )
        first = row * fx.Int32(TOPK * H) + tid * fx.Int32(8)
        routes = []
        for i in range_constexpr(TOPK):
            route = buffer_ops.buffer_load(
                ids,
                row * fx.Int32(TOPK) + fx.Int32(i),
                vec_width=1,
                dtype=fx.Int32,
                is_scalar=True,
            )
            keep = (fx.Int32(route) >= fx.Int32(0)) & live
            halves = [
                Vec(
                    buffer_ops.buffer_load(
                        down,
                        first + fx.Int32(i * H + 4 * j),
                        vec_width=4,
                        dtype=fx.Float32,
                        mask=keep,
                    )
                )
                for j in range_constexpr(2)
            ]
            routes.append([fx.Float32(v[c]) for v in halves for c in range(4)])
        w = _unpack_bf16x8(
            buffer_ops.buffer_load(
                weight, tid * fx.Int32(4), vec_width=4, dtype=fx.Int32, mask=live
            )
        )
        total = []
        for c in range_constexpr(8):
            acc = fx.Float32(0.0)
            for i in range_constexpr(4):
                part = routes[i][c] + routes[i + 4][c]
                if fx.const_expr(i < 2):
                    part = part + routes[i + 8][c]
                acc = acc + part
            total.append(acc)
        _, x = _round_bf16x8(total)

        sq = x[0] * x[0]
        for c in range_constexpr(1, 8):
            sq = sq + x[c] * x[c]
        wsum = _aiter_wave_reduce_sum(sq)
        if lane == fx.Int32(63):
            fx.ptr_store(wsum, _lds_ptr(base, T.f32, wave * fx.Int32(4), align=4))
        fx.gpu.barrier()
        parts = [
            fx.Float32(
                fx.ptr_load(
                    _lds_ptr(base, T.f32, fx.Int32(4 * i), align=4), result_type=T.f32
                )
            )
            for i in range_constexpr(2)
        ]
        var = (parts[0] + parts[1]) * _rcp_f32(fx.Float32(float(H)))
        rsq = _rsq_f32(fx.Float32(fx.Float64(var) + eps))
        packed, _ = _round_bf16x8([(x[c] * rsq) * w[c] for c in range(8)])
        if live:
            buffer_ops.buffer_store(
                packed, out, row * fx.Int32(H // 2) + tid * fx.Int32(4)
            )

    @flyc.jit
    def launch(
        p_down: fx.Int64,
        p_ids: fx.Int64,
        p_weight: fx.Int64,
        p_out: fx.Int64,
        eps: fx.Float64,
        tokens: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(p_down, p_ids, p_weight, p_out, eps, tokens).launch(
            grid=(tokens, 1, 1), block=(128, 1, 1), stream=stream
        )

    return launch


def run(down, ids, weight, eps: float, out):
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    tokens = ids.shape[0]
    assert ids.shape == (tokens, TOPK) and ids.dtype == torch.int32
    assert down.shape == (tokens * TOPK, H) and down.dtype == torch.float32
    assert out.shape == (tokens, H) and weight.shape == (H,)
    assert out.dtype == weight.dtype == torch.bfloat16
    assert all(t.is_contiguous() for t in (down, ids, weight, out))
    _run_compiled(
        _build(),
        *(fx.Int64(t.data_ptr()) for t in (down, ids, weight, out)),
        fx.Float64(eps),
        fx.Int32(tokens),
        fx.Stream(torch.cuda.current_stream(out.device)),
        specialization_key=out.device,
    )
    return out


@contextlib.contextmanager
def pending(weight: torch.Tensor, eps: float):
    """Ask the expert sum inside this block to normalize; yields [fused]."""
    state = [False]
    _pending[:] = [(weight, eps), state]
    try:
        yield state
    finally:
        _pending[:] = [None, None]


def take_pending():
    """(weight, eps) if the caller asked the route sum to normalize, else None."""
    p, state = _pending
    if p is not None:
        _pending[0] = None
        state[0] = True
    return p
