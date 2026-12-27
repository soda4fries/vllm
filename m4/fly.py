# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed 8-wave gfx1201 twin of the M4 Triton residual kernel."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu
from flydsl.expr import range_constexpr

from vllm.model_executor.kernels.linear.mxfp8.rdna_flydsl import _load_elem, _store
from vllm.models.mistral.mistral_large5.amd.wide_residual_flydsl_gfx1201 import (
    _fdiv_ieee,
    _fma,
    _rsq_f32,
    _triton_sigmoid_f32,
    _wave32_inductor_reduce,
)
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled


def _bf(x):
    return x.to(fx.BFloat16).to(fx.Float32)


@functools.cache
def _build(pair):
    reads = 2 if pair else 1

    @flyc.kernel(known_block_size=[256, 1, 1])
    def step(
        s: fx.Tensor,
        u: fx.Tensor,
        w: fx.Tensor,
        k: fx.Tensor,
        r: fx.Tensor,
        n: fx.Tensor,
        r2: fx.Tensor,
        n2: fx.Tensor,
        dest: fx.Tensor,
        out: fx.Tensor,
        out2: fx.Tensor,
        forget: fx.Float32,
        eps: fx.Float32,
    ):
        sp, up, wp, kp, rp, np, rp2, np2, dp, op, op2 = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (s, u, w, k, r, n, r2, n2, dest, out, out2)
        ]
        shared = fx.SharedAllocator()
        space = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
        partial = shared.allocate(fx.Array[fx.Float32, 16, 16]).peek().ptr
        row, tid = fx.block_idx.x, fx.thread_idx.x
        write, keep = [], []
        gates = []
        for i in range_constexpr(3):
            a = _load_elem(wp, fx.Int32(i), fx.Float32)
            b = _load_elem(kp, fx.Int32(i), fx.Float32)
            write.append(_bf(fx.Float32(2.0) * _triton_sigmoid_f32(a)))
            keep.append(
                _bf(fx.Float32(1.0) - forget * _triton_sigmoid_f32(fx.Float32(0.0) - b))
            )
        for branch in range_constexpr(reads):
            for i in range_constexpr(3):
                g = _load_elem([rp, rp2][branch], fx.Int32(i), fx.Float32)
                gates.append(_bf(_triton_sigmoid_f32(g)))
        mix = []
        sums = [fx.Float32(0.0)] * (4 * reads)
        for j in range_constexpr(12):
            col = tid + j * 256
            v = _load_elem(up, row * 3072 + col, fx.BFloat16).to(fx.Float32)
            streams = []
            for i in range_constexpr(3):
                idx = (row * 3 + i) * 3072 + col
                old = _load_elem(sp, idx, fx.BFloat16).to(fx.Float32)
                z = _fma(v, write[i], _bf(old * keep[i])).to(fx.BFloat16)
                _store(dp, idx, z, fx.BFloat16)
                streams.append(z.to(fx.Float32))
            for branch in range_constexpr(reads):
                x = fx.Float32(0.0)
                for i in range_constexpr(3):
                    x = x + streams[i] * gates[3 * branch + i]
                x = _bf(x)
                mix.append(x)
                slot = branch * 4 + j % 4
                sums[slot] = sums[slot] + x * x
        for branch in range_constexpr(reads):
            p = branch * 4
            total = (sums[p] + sums[p + 1]) + (sums[p + 2] + sums[p + 3])
            total = _wave32_inductor_reduce(total)
            if tid % 32 == 0:
                fx.ptr_store(total, partial + (tid // 32 + 8 * branch))
        fx.barrier(address_spaces=space, scope=gpu.BarrierScope.Workgroup)
        for branch in range_constexpr(reads):
            h = [
                fx.ptr_load(partial + fx.Int32(8 * branch + i))
                for i in range_constexpr(8)
            ]
            a = (h[0] + h[4]) + (h[2] + h[6])
            b = (h[1] + h[5]) + (h[3] + h[7])
            inv = _rsq_f32(_fdiv_ieee(a + b, fx.Float32(3072.0)) + eps)
            for j in range_constexpr(12):
                col = tid + j * 256
                wt = _load_elem([np, np2][branch], col, fx.BFloat16).to(fx.Float32)
                y = _bf(mix[j * reads + branch] * inv) * wt
                _store(
                    [op, op2][branch], row * 3072 + col, y.to(fx.BFloat16), fx.BFloat16
                )

    @flyc.jit
    def go(
        s: fx.Tensor,
        u: fx.Tensor,
        w: fx.Tensor,
        k: fx.Tensor,
        r: fx.Tensor,
        n: fx.Tensor,
        r2: fx.Tensor,
        n2: fx.Tensor,
        dest: fx.Tensor,
        out: fx.Tensor,
        out2: fx.Tensor,
        forget: fx.Float32,
        eps: fx.Float32,
        stream: fx.Stream,
    ):
        step(s, u, w, k, r, n, r2, n2, dest, out, out2, forget, eps).launch(
            grid=(4, 1, 1), block=(256, 1, 1), stream=stream
        )

    return go


def launch(pair, *args):
    *tensors, forget, eps = args
    if not pair:
        tensors[-1] = tensors[-2]
    _run_compiled(
        _build(pair),
        *(x.view(-1) for x in tensors),
        forget,
        eps,
        torch.cuda.current_stream(),
    )
